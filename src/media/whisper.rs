//! Encoders of sound: Whisper's, as llama.cpp's `mmproj` files hold it, with
//! the projector of Ultravox, Qwen2-Audio or Voxtral after it.
//!
//! Whisper reads 30 seconds of a log-mel spectrogram (`audio/mel.rs`) at a
//! time, 3,000 frames. Two convolutions over time, the second of stride two,
//! make 1,500 rows of them, and learned positions are added. Blocks of
//! attention, every row to every row, and of a feed-forward network follow,
//! each behind a layer norm, and then a last layer norm:
//!
//! ```text
//! x = gelu(conv3(gelu(conv3(mel)), stride 2)) + positions
//! x += out(attention(norm(x)))          every block
//! x += down(gelu(up(norm(x))))
//! x = norm(x)                           after averaging pairs of rows, for
//!                                       Qwen2-Audio and Voxtral
//! ```
//!
//! The projector makes rows of the language model's width of those, as
//! llama.cpp's `mtmd` does:
//!
//! - Ultravox stacks eight rows into one, and has an RMS norm, a SwiGLU
//!   network whose second half is the gate, an RMS norm and a map: 187 rows
//!   for 30 seconds.
//! - Qwen2-Audio maps each row: 750 rows.
//! - Voxtral stacks four rows into one, and has a GELU network: 187 rows.
//!
//! The rows of every 30 seconds are media of their own, one after another.
//! What is stacked of the last rows of a chunk is left out, as llama.cpp
//! leaves it out.

use std::sync::{Arc, Mutex};

use super::{Kind, Piece, Projector};
use crate::audio::mel::{CHUNK_FRAMES, LogMel, SAMPLE_RATE};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::gguf::TensorInfo;
use crate::kernels::Rows;
use crate::model::{Layout, Linear, Matrix, Media, Norm, hash_bytes};
use crate::tensor::TensorType;
use crate::tensor::quant::dequantize_row;

/// The projectors that follow Whisper's encoder.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Projection {
    Ultravox,
    Qwen2Audio,
    Voxtral,
}

/// Rows that a piece of parallel work handles.
const PIECE_ROWS: usize = 16;

/// Rows whose surroundings are gathered at once for a convolution.
const GATHER_ROWS: usize = 256;

/// One block of the encoder.
struct Block {
    attention_norm: Norm,
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
    network_norm: Norm,
    up: Linear,
    down: Linear,
}

/// The encoder of a file, bound to its tensors.
struct Encoder {
    projection: Projection,
    bands: usize,
    width: usize,
    heads: usize,
    eps: f32,
    convolutions: [Linear; 2],
    /// A row for each of the encoder's positions.
    positions: Vec<f32>,
    blocks: Vec<Block>,
    last_norm: Norm,
    /// How many rows the projector stacks into one.
    stack: usize,
    /// The projector's RMS norms and maps, in order.
    norms: Vec<Vec<f32>>,
    maps: Vec<Linear>,
}

impl Projector {
    /// What the language model reads in the place of `sound`: rows of
    /// embeddings for every 30 seconds, between the text that the model
    /// expects around them. The sound is resampled to 16 kHz first.
    pub fn hear(&self, sound: &Sound) -> Result<Vec<Piece>> {
        let encoder = Encoder::bind(self)?;
        if sound.rate == 0 {
            return Err(Error::invalid("the sound has no rate"));
        }
        let resampled;
        let samples = match sound.rate {
            SAMPLE_RATE => &sound.samples,
            _ => {
                resampled = sound.at_rate(SAMPLE_RATE);
                &resampled.samples
            }
        };
        if samples.is_empty() {
            return Err(Error::invalid("the sound has no samples"));
        }
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let id = hash_bytes(&bytes);
        let (begin, end) = self.marks(Kind::Sound);
        let mut pieces = Vec::new();
        if !begin.is_empty() {
            pieces.push(Piece::Markup(begin.to_string()));
        }
        let mel = LogMel::new(encoder.bands);
        for (index, chunk) in mel.chunks(samples).iter().enumerate() {
            let rows = encoder.encode(self, chunk);
            // Each chunk is media of its own, told apart by its place.
            let id = id ^ (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let media = Media::new(rows, encoder.output(), Layout::Line, id)?;
            pieces.push(Piece::Media(Arc::new(media)));
        }
        if !end.is_empty() {
            pieces.push(Piece::Markup(end.to_string()));
        }
        Ok(pieces)
    }

    /// How many rows of media [`hear`](Self::hear) makes of `sound`,
    /// without making them, so that a sound too long for a context is
    /// refused before the work.
    pub fn heard_rows(&self, sound: &Sound) -> Result<usize> {
        let (projection, stack) = projection(self)?;
        if sound.rate == 0 {
            return Err(Error::invalid("the sound has no rate"));
        }
        // As many samples as the resampled sound has.
        let rate = SAMPLE_RATE as u64;
        let samples = (sound.samples.len() as u64 * rate).div_ceil(sound.rate as u64);
        let chunks = LogMel::chunk_count(samples.min(usize::MAX as u64) as usize);
        Ok(chunks.saturating_mul(projection.rows(stack)))
    }
}

impl Projection {
    /// The rows it makes of a chunk of 30 seconds when it stacks `stack`
    /// rows into one: the second convolution leaves 1,500, Qwen2-Audio and
    /// Voxtral average pairs of them, and a stack cut short is left out.
    fn rows(self, stack: usize) -> usize {
        let rows = CHUNK_FRAMES / 2;
        let rows = match self {
            Projection::Ultravox => rows,
            Projection::Qwen2Audio | Projection::Voxtral => rows / 2,
        };
        rows / stack.max(1)
    }
}

/// The projector after the encoder of sounds of `projector`'s file, and how
/// many rows it stacks into one.
fn projection(projector: &Projector) -> Result<(Projection, usize)> {
    let settings = projector
        .settings(Kind::Sound)
        .ok_or_else(|| Error::invalid("this file has no encoder of sounds"))?;
    let projection = match settings.projector.as_str() {
        "ultravox" => Projection::Ultravox,
        // Qwen2.5-Omni's sounds take Qwen2-Audio's encoder, as in llama.cpp.
        "qwen2a" | "qwen2.5o" => Projection::Qwen2Audio,
        "voxtral" => Projection::Voxtral,
        other => {
            return Err(Error::unsupported(format!(
                "the encoder of sounds of the '{other}' projector"
            )));
        }
    };
    let key = "clip.audio.projector.stack_factor";
    let stack = match projection {
        Projection::Qwen2Audio => 1,
        _ => projector
            .gguf()
            .get_usize(key)
            .filter(|stack| (1..=64).contains(stack))
            .ok_or_else(|| Error::format(format!("missing or invalid metadata: {key}")))?,
    };
    Ok((projection, stack))
}

impl Encoder {
    /// Binds the encoder of sounds of `projector`'s file.
    fn bind(projector: &Projector) -> Result<Encoder> {
        let (projection, stack) = projection(projector)?;
        let settings = projector
            .settings(Kind::Sound)
            .ok_or_else(|| Error::invalid("this file has no encoder of sounds"))?;
        let file = projector.gguf();
        let wrong = |key: &str| Error::format(format!("missing or invalid metadata: {key}"));
        // As llama.cpp, at most 256 bands.
        let key = "clip.audio.num_mel_bins";
        let bands = file
            .get_usize(key)
            .filter(|bands| (1..=256).contains(bands));
        let bands = bands.ok_or_else(|| wrong(key))?;
        let (d, ff, heads) = (settings.width, settings.n_ff, settings.heads);
        if d % heads != 0 {
            return Err(wrong("clip.audio.attention.head_count"));
        }
        let rows = |name: &str| -> Result<usize> {
            let tensor = file.tensor(&format!("{name}.weight"));
            let rows = tensor.map(TensorInfo::rows).filter(|&rows| rows > 0);
            rows.ok_or_else(|| Error::format(format!("missing tensor: {name}.weight")))
        };
        let table = "a.position_embd.weight";
        let length = file.tensor(table).map_or(0, TensorInfo::n_elements) / d;
        if length < CHUNK_FRAMES / 2 {
            return Err(Error::format(format!("{table} has too few positions")));
        }
        let block = |index: usize| -> Result<Block> {
            let name = |part: &str| format!("a.blk.{index}.{part}");
            Ok(Block {
                attention_norm: projector.norm(&name("ln1"), d)?,
                query: projector.linear(&name("attn_q"), d, d)?,
                key: projector.linear(&name("attn_k"), d, d)?,
                value: projector.linear(&name("attn_v"), d, d)?,
                out: projector.linear(&name("attn_out"), d, d)?,
                network_norm: projector.norm(&name("ln2"), d)?,
                up: projector.linear(&name("ffn_up"), ff, d)?,
                down: projector.linear(&name("ffn_down"), d, ff)?,
            })
        };
        let (mut norms, mut maps) = (Vec::new(), Vec::new());
        match projection {
            Projection::Ultravox => {
                let hidden = rows("mm.a.mlp.1")?;
                if hidden % 2 != 0 {
                    return Err(Error::format("mm.a.mlp.1 has an odd number of rows"));
                }
                norms.push(projector.vector("mm.a.norm_pre.weight", d * stack)?);
                maps.push(projector.linear("mm.a.mlp.1", hidden, d * stack)?);
                norms.push(projector.vector("mm.a.norm_mid.weight", hidden / 2)?);
                maps.push(projector.linear("mm.a.mlp.2", rows("mm.a.mlp.2")?, hidden / 2)?);
            }
            Projection::Qwen2Audio => {
                maps.push(projector.linear("mm.a.fc", rows("mm.a.fc")?, d)?)
            }
            Projection::Voxtral => {
                let hidden = rows("mm.a.mlp.1")?;
                maps.push(projector.linear("mm.a.mlp.1", hidden, d * stack)?);
                maps.push(projector.linear("mm.a.mlp.2", rows("mm.a.mlp.2")?, hidden)?);
            }
        }
        Ok(Encoder {
            projection,
            bands,
            width: d,
            heads,
            eps: settings.eps,
            convolutions: [
                convolution(projector, "a.conv1d.1", bands, d)?,
                convolution(projector, "a.conv1d.2", d, d)?,
            ],
            positions: projector.vector(table, length * d)?,
            blocks: (0..settings.layers).map(block).collect::<Result<_>>()?,
            last_norm: projector.norm("a.post_ln", d)?,
            stack,
            norms,
            maps,
        })
    }

    /// The width of the rows it makes.
    fn output(&self) -> usize {
        self.maps.last().map_or(0, |map| map.rows)
    }

    /// The rows of one chunk of a spectrogram, given band after band.
    fn encode(&self, projector: &Projector, mel: &[f32]) -> Vec<f32> {
        let (bands, d) = (self.bands, self.width);
        let mut frames = vec![0.0; mel.len()];
        for (band, row) in mel.chunks_exact(CHUNK_FRAMES).enumerate() {
            for (frame, &value) in row.iter().enumerate() {
                frames[frame * bands + band] = value;
            }
        }
        let mut x = convolve(projector, &self.convolutions[0], &frames, bands, 1);
        gelu(projector, &mut x);
        let mut x = convolve(projector, &self.convolutions[1], &x, d, 2);
        gelu(projector, &mut x);
        let n = x.len() / d;
        for (row, position) in x.chunks_exact_mut(d).zip(self.positions.chunks_exact(d)) {
            add(row, position);
        }
        for block in &self.blocks {
            self.block(projector, block, &mut x, n);
        }
        if self.projection != Projection::Ultravox {
            // Pairs of rows averaged, a last one without a pair left out.
            let pairs = x.chunks_exact(2 * d).map(|pair| {
                let (a, b) = pair.split_at(d);
                a.iter().zip(b).map(|(a, b)| (a + b) / 2.0)
            });
            x = pairs.flatten().collect();
        }
        layer_norms(projector, &mut x, &self.last_norm, self.eps, d);
        self.project(projector, x)
    }

    /// One block, on the `n` rows of `x`.
    fn block(&self, projector: &Projector, block: &Block, x: &mut [f32], n: usize) {
        let d = self.width;
        let mut h = x.to_vec();
        layer_norms(projector, &mut h, &block.attention_norm, self.eps, d);
        let (mut q, mut k, mut v) = (vec![0.0; n * d], vec![0.0; n * d], vec![0.0; n * d]);
        multiply(
            projector,
            &h,
            d,
            &mut [
                (&block.query, &mut q),
                (&block.key, &mut k),
                (&block.value, &mut v),
            ],
        );
        let attended = self.attend(projector, &q, &k, &v, n);
        multiply(projector, &attended, d, &mut [(&block.out, &mut h)]);
        add(x, &h);
        h.copy_from_slice(x);
        layer_norms(projector, &mut h, &block.network_norm, self.eps, d);
        let mut up = vec![0.0; n * block.up.rows];
        multiply(projector, &h, d, &mut [(&block.up, &mut up)]);
        gelu(projector, &mut up);
        multiply(projector, &up, block.up.rows, &mut [(&block.down, &mut h)]);
        add(x, &h);
    }

    /// Attention of every row to every row, head by head. Each piece of
    /// work takes some rows through every head.
    fn attend(&self, projector: &Projector, q: &[f32], k: &[f32], v: &[f32], n: usize) -> Vec<f32> {
        let (d, heads) = (self.width, self.heads);
        let size = d / heads;
        // The keys and the values of each head together.
        let by_head = |rows: &[f32]| {
            let mut out = vec![0.0; n * d];
            for (index, row) in rows.chunks_exact(d).enumerate() {
                for (head, part) in row.chunks_exact(size).enumerate() {
                    let at = (head * n + index) * size;
                    out[at..at + size].copy_from_slice(part);
                }
            }
            out
        };
        let (keys, values) = (by_head(k), by_head(v));
        let scale = 1.0 / (size as f32).sqrt();
        let kernels = projector.kernels();
        let mut out = vec![0.0; n * d];
        let pieces: Vec<Mutex<&mut [f32]>> =
            out.chunks_mut(PIECE_ROWS * d).map(Mutex::new).collect();
        projector.pool().run(pieces.len(), &|index| {
            let mut piece = pieces[index]
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (first, rows) = (index * PIECE_ROWS, piece.len() / d);
            let mut query = vec![0.0; rows * size];
            let mut scores = vec![0.0; rows * n];
            let mut mixed = vec![0.0; rows * size];
            for head in 0..heads {
                for (row, query) in query.chunks_exact_mut(size).enumerate() {
                    let at = (first + row) * d + head * size;
                    for (to, from) in query.iter_mut().zip(&q[at..at + size]) {
                        *to = from * scale;
                    }
                }
                let span = head * n * size..(head + 1) * n * size;
                kernels.dot_rows(&query, &keys[span.clone()], size, &mut scores, n);
                for row in scores.chunks_exact_mut(n) {
                    kernels.softmax(row);
                }
                mixed.fill(0.0);
                kernels.mix_rows(&scores, &values[span], size, &mut mixed, n);
                for (row, part) in piece.chunks_exact_mut(d).zip(mixed.chunks_exact(size)) {
                    row[head * size..(head + 1) * size].copy_from_slice(part);
                }
            }
        });
        drop(pieces);
        out
    }

    /// The projector, on rows of the encoder's width.
    fn project(&self, projector: &Projector, x: Vec<f32>) -> Vec<f32> {
        let width = self.width * self.stack;
        // Whole stacks of rows only.
        let rows = x.len() / width;
        let stacked = &x[..rows * width];
        let output = self.output();
        let mut y = vec![0.0; rows * output];
        match self.projection {
            Projection::Ultravox => {
                let mut stacked = stacked.to_vec();
                rms_norms(&mut stacked, &self.norms[0]);
                let hidden = self.maps[0].rows;
                let mut h = vec![0.0; rows * hidden];
                multiply(projector, &stacked, width, &mut [(&self.maps[0], &mut h)]);
                // SwiGLU with the gate in the second half.
                let half = hidden / 2;
                let mut gated = vec![0.0; rows * half];
                for (out, row) in gated.chunks_exact_mut(half).zip(h.chunks_exact(hidden)) {
                    out.copy_from_slice(&row[half..]);
                    projector.kernels().silu_mul(out, &row[..half]);
                }
                rms_norms(&mut gated, &self.norms[1]);
                multiply(projector, &gated, half, &mut [(&self.maps[1], &mut y)]);
            }
            Projection::Qwen2Audio => {
                multiply(projector, stacked, width, &mut [(&self.maps[0], &mut y)]);
            }
            Projection::Voxtral => {
                let hidden = self.maps[0].rows;
                let mut h = vec![0.0; rows * hidden];
                multiply(projector, stacked, width, &mut [(&self.maps[0], &mut h)]);
                gelu(projector, &mut h);
                multiply(projector, &h, hidden, &mut [(&self.maps[1], &mut y)]);
            }
        }
        y
    }
}

/// Binds the convolution `name` of three rows, from `from` channels to
/// `to`. Its tensor has the taps of every input channel for each output
/// channel, so it is a matrix of what is gathered around a row.
fn convolution(projector: &Projector, name: &str, from: usize, to: usize) -> Result<Linear> {
    let full = format!("{name}.weight");
    let bind = |tensor: &TensorInfo| {
        let (ty, cols) = (tensor.ty?, 3 * from);
        if tensor.dims != [3, from, to] {
            return None;
        }
        Some(Matrix {
            ty,
            rows: to,
            cols,
            offset: tensor.offset,
            row_bytes: ty.row_bytes(cols)?,
        })
    };
    let wrong = || Error::format(format!("tensor {full} is not a convolution of 3 rows"));
    Ok(Linear {
        matrix: projector
            .gguf()
            .tensor(&full)
            .and_then(bind)
            .ok_or_else(wrong)?,
        first_row: 0,
        rows: to,
        bias: Some(projector.vector(&format!("{name}.bias"), to)?),
    })
}

/// A convolution of three rows over the rows of `x`, `width` wide, with a
/// row of zeros before and after, every `stride` rows.
fn convolve(
    projector: &Projector,
    map: &Linear,
    x: &[f32],
    width: usize,
    stride: usize,
) -> Vec<f32> {
    let n = x.len() / width;
    let count = n.saturating_sub(1) / stride + 1;
    let cols = 3 * width;
    let mut out = vec![0.0; count * map.rows];
    let mut gathered = vec![0.0; GATHER_ROWS.min(count) * cols];
    for (piece, out) in out.chunks_mut(GATHER_ROWS * map.rows).enumerate() {
        let rows = out.len() / map.rows;
        let gathered = &mut gathered[..rows * cols];
        for (row, gathered) in gathered.chunks_exact_mut(cols).enumerate() {
            let center = (piece * GATHER_ROWS + row) * stride;
            for tap in 0..3 {
                let from = (center + tap).checked_sub(1).filter(|&from| from < n);
                let values = from.map(|from| &x[from * width..(from + 1) * width]);
                for (channel, place) in gathered[tap..].iter_mut().step_by(3).enumerate() {
                    *place = values.map_or(0.0, |values| values[channel]);
                }
            }
        }
        multiply(projector, gathered, cols, &mut [(map, out)]);
    }
    out
}

/// Rows of `x` that a piece of a multiply by float weights takes. With rows
/// of 1,280 floats, they stay in a core's own cache while every block of
/// weights passes by.
const INPUT_ROWS: usize = 64;

/// Rows of float weights multiplied at once: 160 KB of halves for rows of
/// 1,280, which stay in a core's own cache while the rows of `x` are read
/// against them, four at a time.
const WEIGHT_ROWS: usize = 64;

/// Multiplies the rows of `x`, `cols` floats each, by the maps of
/// `targets`, each into its output. Weights stored as floats are multiplied
/// by attention's kernel of scores, which reads each row of weights once
/// for four rows of `x`. The engine's multiply, which reads them once for
/// each row of `x`, takes the others, for which it has tiles.
fn multiply(projector: &Projector, x: &[f32], cols: usize, targets: &mut [(&Linear, &mut [f32])]) {
    let floats =
        |ty: TensorType| matches!(ty, TensorType::F32 | TensorType::F16 | TensorType::BF16);
    if !targets.iter().all(|(map, _)| floats(map.matrix.ty)) {
        return projector.multiply(x, cols, targets);
    }
    for (map, out) in targets.iter_mut() {
        multiply_floats(projector, x, cols, map, out);
    }
}

/// [`multiply`] by one map of float weights. Each piece of work takes some
/// rows of `x` through every block of weights, so that the weights come
/// from memory once for each piece, and writes its own rows of `out`.
fn multiply_floats(projector: &Projector, x: &[f32], cols: usize, map: &Linear, out: &mut [f32]) {
    let total = map.rows;
    let matrix = &map.matrix;
    let start = matrix.offset + map.first_row * matrix.row_bytes;
    let data = &projector.gguf().mapping().as_slice()[start..start + total * matrix.row_bytes];
    let kernels = projector.kernels();
    let pieces: Vec<Mutex<&mut [f32]>> =
        out.chunks_mut(INPUT_ROWS * total).map(Mutex::new).collect();
    projector.pool().run(pieces.len(), &|index| {
        let mut piece = pieces[index]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let rows = piece.len() / total;
        let input = &x[index * INPUT_ROWS * cols..][..rows * cols];
        let mut widened = Vec::new();
        for first in (0..total).step_by(WEIGHT_ROWS) {
            let count = WEIGHT_ROWS.min(total - first);
            let block = &data[first * matrix.row_bytes..(first + count) * matrix.row_bytes];
            let weights = match in_place(matrix.ty, block) {
                Some(weights) => weights,
                None => {
                    widened.resize(count * cols, 0.0);
                    let rows = block.chunks_exact(matrix.row_bytes);
                    for (row, bytes) in widened.chunks_exact_mut(cols).zip(rows) {
                        dequantize_row(matrix.ty, bytes, row);
                    }
                    Rows::F32(&widened)
                }
            };
            kernels.dot_rows_any(input, weights, cols, &mut piece[first..], total);
        }
        if let Some(bias) = &map.bias {
            for row in piece.chunks_exact_mut(total) {
                add(row, bias);
            }
        }
    });
}

/// Rows of weights stored as halves or floats, as the kernels read them
/// where they lie, if they lie where their type may be read.
fn in_place(ty: TensorType, bytes: &[u8]) -> Option<Rows<'_>> {
    let at = bytes.as_ptr() as usize;
    match ty {
        // SAFETY: the bytes are aligned for halves, which every pattern of
        // bits is, and the slice covers no more than they do.
        TensorType::F16 if at % 2 == 0 => Some(Rows::F16(unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len() / 2)
        })),
        // SAFETY: as above, for floats.
        TensorType::F32 if at % 4 == 0 => Some(Rows::F32(unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len() / 4)
        })),
        _ => None,
    }
}

/// `x += other`.
fn add(x: &mut [f32], other: &[f32]) {
    x.iter_mut().zip(other).for_each(|(a, b)| *a += b);
}

/// Splits `x` into pieces of `len` floats and calls `each` on every piece,
/// on the projector's threads.
fn in_pieces(projector: &Projector, x: &mut [f32], len: usize, each: &(dyn Fn(&mut [f32]) + Sync)) {
    let pieces: Vec<Mutex<&mut [f32]>> = x.chunks_mut(len.max(1)).map(Mutex::new).collect();
    projector.pool().run(pieces.len(), &|index| {
        let mut piece = pieces[index]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        each(&mut piece);
    });
}

/// GELU in its exact form, as Whisper has it, on every value.
fn gelu(projector: &Projector, x: &mut [f32]) {
    in_pieces(projector, x, 16 * 1024, &|piece| {
        piece
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
    });
}

/// GELU with the error function, by the approximation of Abramowitz and
/// Stegun, which is good to 1.5e-7, as the engine computes it elsewhere.
fn gelu_exact(x: f32) -> f32 {
    let z = (x as f64) / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z.abs());
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf = (1.0 - poly * (-z * z).exp()).copysign(z);
    (0.5 * x as f64 * (1.0 + erf)) as f32
}

/// A layer norm of every row of `x`, `width` wide.
fn layer_norms(projector: &Projector, x: &mut [f32], norm: &Norm, eps: f32, width: usize) {
    in_pieces(projector, x, PIECE_ROWS * width, &|piece| {
        for row in piece.chunks_exact_mut(width) {
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / width as f64;
            let variance =
                row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / width as f64;
            let scale = 1.0 / (variance + eps as f64).sqrt();
            for (index, value) in row.iter_mut().enumerate() {
                let unit = ((*value as f64 - mean) * scale) as f32;
                *value = unit * norm.gain[index] + norm.bias.get(index).copied().unwrap_or(0.0);
            }
        }
    });
}

/// An RMS norm of every row of `x`, as wide as `gain`, with Ultravox's
/// epsilon.
fn rms_norms(x: &mut [f32], gain: &[f32]) {
    for row in x.chunks_exact_mut(gain.len()) {
        let mean = row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / row.len() as f64;
        let scale = (1.0 / (mean + 1e-6).sqrt()) as f32;
        row.iter_mut().zip(gain).for_each(|(v, g)| *v *= scale * g);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::tensor::f16::{f16_to_f32, f32_to_f16};
    use crate::testing::Rng;

    const BANDS: usize = 4;
    const D: usize = 8;
    const HEADS: usize = 2;
    const FF: usize = 12;
    const HIDDEN: usize = 10;
    const OUT: usize = 6;

    type Values = HashMap<String, Vec<f64>>;

    /// A tiny encoder of sounds with the projector `kind`, as the bytes of
    /// its file, and the values of its tensors.
    fn build(kind: &str, stack: usize) -> (Vec<u8>, Values) {
        let mut rng = Rng(3);
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        builder.bool("clip.has_audio_encoder", true);
        builder.string("clip.projector_type", kind);
        for (key, value) in [
            ("embedding_length", D),
            ("feed_forward_length", FF),
            ("block_count", 2),
            ("attention.head_count", HEADS),
            ("projection_dim", OUT),
            ("num_mel_bins", BANDS),
            ("projector.stack_factor", stack),
        ] {
            builder.u32(&format!("clip.audio.{key}"), value as u32);
        }
        builder.f32("clip.audio.attention.layer_norm_epsilon", 1e-5);
        let mut values = Values::new();
        let mut tensor = |name: &str, dims: &[usize], middle: f32| {
            let data = rng.floats(dims.iter().product(), middle - 0.5, middle + 0.5);
            let shape: Vec<u64> = dims.iter().map(|&size| size as u64).collect();
            // The maps of the second block are halves, as in most files,
            // and the rest floats, so that both are read.
            let halves = name.starts_with("a.blk.1.") && name.ends_with(".weight") && dims[0] > 1;
            let data = match halves {
                true => {
                    let bits: Vec<u16> = data.iter().map(|&x| f32_to_f16(x)).collect();
                    let bytes = bits.iter().flat_map(|bits| bits.to_le_bytes()).collect();
                    builder.tensor(name, &shape, 1, bytes);
                    bits.into_iter().map(f16_to_f32).collect()
                }
                false => {
                    builder.tensor_f32(name, &shape, &data);
                    data
                }
            };
            values.insert(name.to_string(), data.iter().map(|&x| x as f64).collect());
        };
        tensor("a.conv1d.1.weight", &[3, BANDS, D], 0.0);
        tensor("a.conv1d.1.bias", &[1, D], 0.0);
        tensor("a.conv1d.2.weight", &[3, D, D], 0.0);
        tensor("a.conv1d.2.bias", &[1, D], 0.0);
        tensor("a.position_embd.weight", &[D, CHUNK_FRAMES / 2], 0.0);
        for block in 0..2 {
            for (part, rows, cols, bias) in [
                ("attn_q", D, D, true),
                ("attn_k", D, D, false),
                ("attn_v", D, D, true),
                ("attn_out", D, D, true),
                ("ffn_up", FF, D, true),
                ("ffn_down", D, FF, true),
            ] {
                tensor(&format!("a.blk.{block}.{part}.weight"), &[cols, rows], 0.0);
                if bias {
                    tensor(&format!("a.blk.{block}.{part}.bias"), &[rows], 0.0);
                }
            }
            for norm in ["ln1", "ln2"] {
                tensor(&format!("a.blk.{block}.{norm}.weight"), &[D], 1.0);
                tensor(&format!("a.blk.{block}.{norm}.bias"), &[D], 0.0);
            }
        }
        tensor("a.post_ln.weight", &[D], 1.0);
        tensor("a.post_ln.bias", &[D], 0.0);
        match kind {
            "ultravox" => {
                tensor("mm.a.norm_pre.weight", &[D * stack], 1.0);
                tensor("mm.a.mlp.1.weight", &[D * stack, 2 * HIDDEN], 0.0);
                tensor("mm.a.norm_mid.weight", &[HIDDEN], 1.0);
                tensor("mm.a.mlp.2.weight", &[HIDDEN, OUT], 0.0);
            }
            "qwen2a" | "qwen2.5o" => {
                tensor("mm.a.fc.weight", &[D, OUT], 0.0);
                tensor("mm.a.fc.bias", &[OUT], 0.0);
            }
            _ => {
                tensor("mm.a.mlp.1.weight", &[D * stack, HIDDEN], 0.0);
                tensor("mm.a.mlp.2.weight", &[HIDDEN, OUT], 0.0);
            }
        }
        (builder.build(), values)
    }

    type Rows = Vec<Vec<f64>>;

    fn gelu(x: f64) -> f64 {
        gelu_exact(x as f32) as f64
    }

    /// The map `name` of `values` on `x`, with its bias if it has one.
    fn apply(values: &Values, name: &str, x: &[f64]) -> Vec<f64> {
        let weights = &values[&format!("{name}.weight")];
        let bias = values.get(&format!("{name}.bias"));
        let rows = weights.chunks_exact(x.len());
        let dot = |row: &[f64]| row.iter().zip(x).map(|(w, x)| w * x).sum::<f64>();
        let out = rows.map(dot);
        out.enumerate()
            .map(|(r, value)| value + bias.map_or(0.0, |bias| bias[r]))
            .collect()
    }

    /// The layer norm `name` of `values` on `x`.
    fn norm(values: &Values, name: &str, x: &[f64]) -> Vec<f64> {
        let (gain, bias) = (
            &values[&format!("{name}.weight")],
            &values[&format!("{name}.bias")],
        );
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
        let scale = 1.0 / (variance + 1e-5).sqrt();
        let unit = x.iter().map(|v| (v - mean) * scale);
        unit.zip(gain)
            .zip(bias)
            .map(|((u, g), b)| u * g + b)
            .collect()
    }

    /// An RMS norm with the gains `name` of `values`.
    fn rms(values: &Values, name: &str, x: &[f64]) -> Vec<f64> {
        let scale = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-6).sqrt();
        let gain = &values[name];
        x.iter().zip(gain).map(|(v, g)| v * scale * g).collect()
    }

    /// A convolution of three rows, with zeros past the ends.
    fn conv(values: &Values, name: &str, x: &Rows, stride: usize) -> Rows {
        let weights = &values[&format!("{name}.weight")];
        let bias = &values[&format!("{name}.bias")];
        let (n, from) = (x.len(), x[0].len());
        let output = |at: usize, to: usize| {
            let mut sum = bias[to];
            for channel in 0..from {
                for tap in 0..3 {
                    let source = (at * stride + tap).checked_sub(1).filter(|&s| s < n);
                    if let Some(source) = source {
                        sum += weights[(to * from + channel) * 3 + tap] * x[source][channel];
                    }
                }
            }
            gelu(sum)
        };
        let count = (n - 1) / stride + 1;
        (0..count)
            .map(|at| (0..bias.len()).map(|to| output(at, to)).collect())
            .collect()
    }

    /// Attention of every row to every row, head by head.
    fn attend(q: &Rows, k: &Rows, v: &Rows) -> Rows {
        let size = D / HEADS;
        let row = |i: usize| {
            let mut out = vec![0.0; D];
            for head in 0..HEADS {
                let part = head * size..(head + 1) * size;
                let dot = |j: usize| -> f64 {
                    let pairs = q[i][part.clone()].iter().zip(&k[j][part.clone()]);
                    pairs.map(|(a, b)| a * b).sum::<f64>() / (size as f64).sqrt()
                };
                let scores: Vec<f64> = (0..k.len()).map(dot).collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f64 = weights.iter().sum();
                for (weight, value) in weights.iter().zip(v) {
                    for (o, x) in out[part.clone()].iter_mut().zip(&value[part.clone()]) {
                        *o += weight / total * x;
                    }
                }
            }
            out
        };
        (0..q.len()).map(row).collect()
    }

    /// What the encoder makes of a chunk of a spectrogram, computed plainly.
    fn plain(values: &Values, kind: &str, stack: usize, mel: &[f32]) -> Vec<f64> {
        let frames: Rows = (0..CHUNK_FRAMES)
            .map(|t| {
                (0..BANDS)
                    .map(|b| mel[b * CHUNK_FRAMES + t] as f64)
                    .collect()
            })
            .collect();
        let mut x = conv(values, "a.conv1d.1", &frames, 1);
        x = conv(values, "a.conv1d.2", &x, 2);
        let positions = &values["a.position_embd.weight"];
        for (row, position) in x.iter_mut().zip(positions.chunks_exact(D)) {
            row.iter_mut().zip(position).for_each(|(a, b)| *a += b);
        }
        for block in 0..2 {
            let name = |part: &str| format!("a.blk.{block}.{part}");
            let h: Rows = x
                .iter()
                .map(|row| norm(values, &name("ln1"), row))
                .collect();
            let [q, k, v] = ["attn_q", "attn_k", "attn_v"].map(|part| {
                h.iter()
                    .map(|row| apply(values, &name(part), row))
                    .collect()
            });
            for (row, attended) in x.iter_mut().zip(attend(&q, &k, &v)) {
                let out = apply(values, &name("attn_out"), &attended);
                row.iter_mut().zip(out).for_each(|(a, b)| *a += b);
            }
            for row in x.iter_mut() {
                let h = norm(values, &name("ln2"), row);
                let up: Vec<f64> = apply(values, &name("ffn_up"), &h)
                    .into_iter()
                    .map(gelu)
                    .collect();
                let down = apply(values, &name("ffn_down"), &up);
                row.iter_mut().zip(down).for_each(|(a, b)| *a += b);
            }
        }
        if kind != "ultravox" {
            let pair =
                |p: &[Vec<f64>]| p[0].iter().zip(&p[1]).map(|(a, b)| (a + b) / 2.0).collect();
            x = x.chunks_exact(2).map(pair).collect();
        }
        let x: Vec<Vec<f64>> = x.iter().map(|row| norm(values, "a.post_ln", row)).collect();
        let stacked: Rows = x.chunks_exact(stack).map(|rows| rows.concat()).collect();
        let project = |row: &Vec<f64>| -> Vec<f64> {
            match kind {
                "ultravox" => {
                    let h = apply(
                        values,
                        "mm.a.mlp.1",
                        &rms(values, "mm.a.norm_pre.weight", row),
                    );
                    let (first, gate) = h.split_at(HIDDEN);
                    let silu = gate.iter().map(|g| g / (1.0 + (-g).exp()));
                    let gated: Vec<f64> = first.iter().zip(silu).map(|(a, b)| a * b).collect();
                    apply(
                        values,
                        "mm.a.mlp.2",
                        &rms(values, "mm.a.norm_mid.weight", &gated),
                    )
                }
                "qwen2a" | "qwen2.5o" => apply(values, "mm.a.fc", row),
                _ => {
                    let h = apply(values, "mm.a.mlp.1", row);
                    let h: Vec<f64> = h.into_iter().map(gelu).collect();
                    apply(values, "mm.a.mlp.2", &h)
                }
            }
        };
        stacked.iter().flat_map(project).collect()
    }

    #[test]
    fn encoders_of_sounds_match_plain_ones() {
        let mel = Rng(9).floats(BANDS * CHUNK_FRAMES, -1.0, 1.0);
        for (kind, stack, rows) in [
            ("ultravox", 8, 187),
            ("qwen2a", 1, 750),
            ("qwen2.5o", 1, 750),
            ("voxtral", 4, 187),
        ] {
            let (bytes, values) = build(kind, stack);
            let projector = Projector::from_gguf(Gguf::from_bytes(bytes).unwrap(), 3).unwrap();
            let encoder = Encoder::bind(&projector).unwrap();
            let got = encoder.encode(&projector, &mel);
            assert_eq!(got.len(), rows * OUT, "{kind}");
            let want = plain(&values, kind, stack, &mel);
            let top = want.iter().fold(1e-9f64, |m, v| m.max(v.abs()));
            let error = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (*g as f64 - w).abs())
                .fold(0.0, f64::max);
            assert!(error / top < 1e-4, "{kind}: {}", error / top);
            // A sound of a few seconds makes one chunk, between the marks.
            let sound = Sound {
                samples: Rng(4).floats(40_000, -0.5, 0.5),
                rate: 16_000,
            };
            let pieces = projector.hear(&sound).unwrap();
            let media: Vec<usize> = pieces
                .iter()
                .filter_map(|piece| match piece {
                    Piece::Media(media) => Some(media.len()),
                    _ => None,
                })
                .collect();
            assert_eq!(media, [rows], "{kind}");
            assert_eq!(projector.heard_rows(&sound).unwrap(), rows, "{kind}");
            // 31 seconds at 8 kHz make two chunks.
            let long = Sound {
                samples: vec![0.0; 248_000],
                rate: 8_000,
            };
            assert_eq!(projector.heard_rows(&long).unwrap(), 2 * rows, "{kind}");
            let marks = projector.marks(Kind::Sound);
            assert_eq!(
                pieces.len(),
                1 + !marks.0.is_empty() as usize + !marks.1.is_empty() as usize
            );
        }
    }

    #[test]
    fn what_cannot_be_heard_is_refused() {
        let (bytes, _) = build("ultravox", 8);
        let projector = Projector::from_gguf(Gguf::from_bytes(bytes).unwrap(), 1).unwrap();
        let silence = Sound {
            samples: Vec::new(),
            rate: 16_000,
        };
        assert!(projector.hear(&silence).is_err());
        // Another projector, and a file without one of its tensors.
        let (bytes, _) = build("glma", 8);
        let projector = Projector::from_gguf(Gguf::from_bytes(bytes).unwrap(), 1).unwrap();
        assert!(Encoder::bind(&projector).is_err());
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        builder.bool("clip.has_audio_encoder", true);
        builder.string("clip.projector_type", "ultravox");
        for key in [
            "embedding_length",
            "feed_forward_length",
            "block_count",
            "attention.head_count",
            "projection_dim",
        ] {
            builder.u32(&format!("clip.audio.{key}"), 8);
        }
        let projector = Projector::from_gguf(Gguf::from_bytes(builder.build()).unwrap(), 1);
        assert!(Encoder::bind(&projector.unwrap()).is_err());
    }
}
