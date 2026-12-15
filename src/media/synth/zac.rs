//! ZONOS3's codec decoder (ZAC), the half of `zonos3_gen` that makes sound
//! of codes: frames of ten codes, 15 a second, become the spectra of a wave
//! at 44,160 Hz, 240 a second. `zacwave.rs` makes the wave of them.
//!
//! ```text
//! s  = table0[c0] + bias0                          the semantic code, 768 wide
//! s  = convnext(s) x 4, then a map to 1,024        the semantic head
//! z  = s + sum over c of (table[c][code c] + bias[c])  the nine residual codes
//! z  = stage(z), and the rows split in two, x 4    5 stages, 15 Hz to 240 Hz
//! y  = convnext(z) x 8, a layer norm, a map        2,948 values a row
//! ```
//!
//! The tables are those of the codec's quantizers, multiplied by their maps
//! out. Each stage maps its rows in, runs two layers, and maps them out.
//! A layer is a transformer's: a layer norm, attention, and a network of
//! GELU, each half scaled by learned gains before it is added. Attention is
//! causal and sees a window of the rows before: 150 at 15 Hz, 300 at 30 Hz
//! and 480 after. Its queries and keys turn by their places, as rotary
//! positions turn neighboring pairs. Between stages each row of `2C`
//! channels becomes two rows of `C`: channels `2c` and `2c + 1` go to the
//! first and the second row. A ConvNeXt block convolves each channel with
//! the six rows before (causal), norms the rows, and adds a network of
//! GELU. The head's row holds the logs of the magnitudes and the phases of
//! two spectra, of 369 and 1,105 bins.
//!
//! A [`ZacStream`] keeps what the next frames need: the place of the next
//! frame, the last six inputs of each ConvNeXt block, and the last keys and
//! values of each layer's attention. So frames decoded in pieces give the
//! spectra that all of them at once give, but for rounding.
//!
//! This follows Zyphra's code (`istft_head_a_20261002/model.py` and
//! `hybrid10_dual_encoding` in Zyphra/ZONOS3-Mini), the `keep2_plain`
//! decoder, and llama.cpp's graph (`tools/mtmd/models/zonos3-gen.cpp`). The
//! shape of the decoder is fixed by the codec's configuration, not written
//! in the file: llama.cpp has it built in, and so does this file.

use std::ops::Range;

use super::super::vision::read_row;
use super::super::vit::{self, layer_norm_rows};
use super::super::{Projector, SharedOut, gelu_exact};
use crate::error::{Error, Result};
use crate::model::{Linear, Matrix, Norm};

/// The codebooks of a frame: a semantic one and nine residual ones.
pub(crate) const CODEBOOKS: usize = 10;

/// The codes of each codebook.
pub(crate) const CODES: usize = 4096;

/// The rows of the decoder's head for each frame of codes: the stages
/// double the rows four times, from 15 Hz to 240 Hz.
pub(crate) const ROWS_PER_FRAME: usize = 16;

/// The points of the two transforms whose spectra the head makes.
pub(crate) const N_FFTS: [usize; 2] = [736, 2208];

/// The rows each stage's attention sees, its own among them: 10 seconds at
/// 15 and 30 Hz, and 2 to 8 seconds at the rest.
const WINDOWS: [usize; 5] = [150, 300, 480, 480, 480];

/// The width of a head of attention, in every stage.
const HEAD_DIM: usize = 64;

/// The epsilon of the layers' norms, and of the ConvNeXt blocks'.
const LAYER_EPS: f32 = 1e-5;
const BLOCK_EPS: f32 = 1e-6;

/// The base of the rotary positions.
const ROPE_BASE: f64 = 10_000.0;

/// The queries that the attention reads at a time, with the keys their
/// windows reach.
const QUERY_ROWS: usize = 128;

/// The tensors of the decoder, under `a.gen.wav.`.
const PREFIX: &str = "a.gen.wav";

/// A causal ConvNeXt block: a depthwise convolution over each row and the
/// rows before it, a layer norm, and a network of GELU added to the rows.
struct Block {
    /// The taps of the convolution, the oldest row's first: a tap's weight
    /// for every channel, a tap after another.
    kernel: Vec<f32>,
    taps: usize,
    bias: Vec<f32>,
    norm: Norm,
    up: Linear,
    down: Linear,
}

/// A layer of a stage: attention and a network, each scaled by its gains.
struct Layer {
    norm1: Norm,
    /// The queries, keys and values, one after another, each `width` wide.
    qkv: Linear,
    out: Linear,
    attention_scale: Vec<f32>,
    norm2: Norm,
    up: Linear,
    down: Linear,
    network_scale: Vec<f32>,
}

/// A stage: a map in, layers, and a map out but in the last.
struct Stage {
    input: Linear,
    layers: Vec<Layer>,
    output: Option<Linear>,
    /// The width of its layers.
    width: usize,
    /// The rows its attention sees.
    window: usize,
}

/// ZONOS3's codec decoder, bound to the weights of its file.
pub(crate) struct Zac {
    /// The semantic codes' rows and their bias, `semantic_width` wide.
    semantic: Matrix,
    semantic_bias: Vec<f32>,
    semantic_blocks: Vec<Block>,
    semantic_out: Linear,
    /// The residual codes' rows, every codebook's after another, and the
    /// bias of each codebook, `latent` wide.
    residual: Matrix,
    residual_bias: Vec<f32>,
    stages: Vec<Stage>,
    head_blocks: Vec<Block>,
    head_norm: Norm,
    head_out: Linear,
    semantic_width: usize,
    latent: usize,
    head_width: usize,
}

/// What a stream of frames keeps between calls: see the module's notes.
pub(crate) struct ZacStream {
    /// The frames decoded so far: the place of the next one.
    frames: usize,
    /// The last inputs of each ConvNeXt block, `taps - 1` rows, zeros at
    /// first.
    semantic: Vec<Vec<f32>>,
    head: Vec<Vec<f32>>,
    /// The last keys, turned, and values of each layer of each stage, at
    /// most a window less one row.
    keys: Vec<Vec<Vec<f32>>>,
    values: Vec<Vec<Vec<f32>>>,
}

impl Zac {
    /// Binds the decoder of `projector`, a file whose synthesizer is
    /// `zonos3_gen`. The widths come from the tensors, and they must make
    /// the codec's shape: five stages whose rows split in two between them,
    /// and a head with both spectra.
    pub(crate) fn bind(projector: &Projector) -> Result<Zac> {
        let name = |part: &str| format!("{PREFIX}.{part}");
        let file = projector.gguf();
        let dims = |name: &str| -> Result<Vec<usize>> {
            file.tensor(name)
                .map(|tensor| tensor.dims.clone())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let wrong = |what: &str| Error::format(format!("ZONOS3's codec decoder has {what}"));
        let semantic_width = match dims(&name("sem.table"))?[..] {
            [width, codes] if codes == CODES && width > 0 => width,
            _ => return Err(wrong("no table of 4,096 semantic codes")),
        };
        let latent = match dims(&name("res.table"))?[..] {
            [width, rows] if rows == (CODEBOOKS - 1) * CODES && width > 0 => width,
            _ => return Err(wrong("no table of nine codebooks of 4,096 residual codes")),
        };
        let semantic_blocks = blocks(projector, &name("sem"), semantic_width)?;
        let head_width = dims(&name("head.norm.weight"))?
            .first()
            .copied()
            .unwrap_or(0);
        let head_blocks = blocks(projector, &name("head"), head_width)?;
        if semantic_blocks.is_empty() || head_blocks.is_empty() {
            return Err(wrong("no ConvNeXt blocks in its semantic head or its head"));
        }
        let mut stages = Vec::with_capacity(WINDOWS.len());
        let mut inputs = latent;
        for (index, &window) in WINDOWS.iter().enumerate() {
            let stage = Stage::bind(projector, index, inputs, window)?;
            let last = index + 1 == WINDOWS.len();
            let outputs = stage
                .output
                .as_ref()
                .map_or(stage.width, |output| output.rows);
            if last != stage.output.is_none() || (!last && outputs % 2 != 0) {
                return Err(wrong("stages that do not fit together"));
            }
            inputs = if last { outputs } else { outputs / 2 };
            stages.push(stage);
        }
        if file
            .tensor(&name(&format!("stage.{}.in.weight", WINDOWS.len())))
            .is_some()
        {
            return Err(wrong("more than five stages"));
        }
        if inputs != head_width {
            return Err(wrong("a head of another width than its last stage"));
        }
        let head_rows = N_FFTS.iter().map(|n| n + 2).sum::<usize>();
        Ok(Zac {
            semantic: vit::matrix_of(projector, &name("sem.table"), CODES)?.matrix,
            semantic_bias: projector.vector(&name("sem.bias"), semantic_width)?,
            semantic_blocks,
            semantic_out: projector.linear(&name("sem.out"), latent, semantic_width)?,
            residual: vit::matrix_of(projector, &name("res.table"), (CODEBOOKS - 1) * CODES)?
                .matrix,
            residual_bias: projector.vector(&name("res.bias"), (CODEBOOKS - 1) * latent)?,
            stages,
            head_blocks,
            head_norm: projector.norm(&name("head.norm"), head_width)?,
            head_out: projector.linear(&name("head.out"), head_rows, head_width)?,
            semantic_width,
            latent,
            head_width,
        })
    }

    /// The values of each row of [`spectra`](Self::spectra): the logs of
    /// the magnitudes and the phases of each transform's bins.
    pub(crate) fn row_width(&self) -> usize {
        self.head_out.rows
    }

    /// A stream that starts at the first frame.
    pub(crate) fn stream(&self) -> ZacStream {
        let history = |blocks: &[Block]| {
            blocks
                .iter()
                .map(|block| vec![0.0; (block.taps - 1) * block.norm.gain.len()])
                .collect()
        };
        let empty = || {
            self.stages
                .iter()
                .map(|stage| vec![Vec::new(); stage.layers.len()])
                .collect()
        };
        ZacStream {
            frames: 0,
            semantic: history(&self.semantic_blocks),
            head: history(&self.head_blocks),
            keys: empty(),
            values: empty(),
        }
    }

    /// The spectra of the frames of `codes`, ten a frame, that follow those
    /// `stream` decoded: [`ROWS_PER_FRAME`] rows a frame, each
    /// [`row_width`](Self::row_width) values. `stream` then holds them too.
    pub(crate) fn spectra(
        &self,
        projector: &Projector,
        stream: &mut ZacStream,
        codes: &[u32],
    ) -> Result<Vec<f32>> {
        if codes.len() % CODEBOOKS != 0 {
            return Err(Error::invalid(format!(
                "ZONOS3's codec decodes whole frames of {CODEBOOKS} codes"
            )));
        }
        if let Some(code) = codes.iter().find(|&&code| code as usize >= CODES) {
            return Err(Error::invalid(format!(
                "code {code} is not one of the codec's {CODES}"
            )));
        }
        let n = codes.len() / CODEBOOKS;
        let mut x = self.latents(projector, stream, codes);
        let mut rows = n;
        for (index, stage) in self.stages.iter().enumerate() {
            let first = stream.frames << index;
            let (keys, values) = (&mut stream.keys[index], &mut stream.values[index]);
            x = stage.forward(projector, &x, first, keys, values);
            if index + 1 < self.stages.len() {
                x = split_rows(&x, rows);
                rows *= 2;
            }
        }
        for (block, history) in self.head_blocks.iter().zip(&mut stream.head) {
            block.forward(projector, &mut x, history);
        }
        let d = self.head_width;
        let mut normed = vec![0.0; x.len()];
        layer_norm_rows(projector, &x, &self.head_norm, BLOCK_EPS, &mut normed);
        let mut spectra = vec![0.0; rows * self.head_out.rows];
        vit::multiply(projector, &normed, d, &mut [(&self.head_out, &mut spectra)]);
        stream.frames += n;
        Ok(spectra)
    }

    /// The latents of the frames of `codes`, `latent` wide: the semantic
    /// code's row through the semantic head, plus each residual code's row
    /// and its codebook's bias.
    fn latents(&self, projector: &Projector, stream: &mut ZacStream, codes: &[u32]) -> Vec<f32> {
        let n = codes.len() / CODEBOOKS;
        let map = projector.gguf().mapping();
        let width = self.semantic_width;
        let mut x = vec![0.0; n * width];
        for (row, frame) in x.chunks_exact_mut(width).zip(codes.chunks_exact(CODEBOOKS)) {
            read_row(map, &self.semantic, frame[0] as usize, row);
            vit::add(row, &self.semantic_bias);
        }
        for (block, history) in self.semantic_blocks.iter().zip(&mut stream.semantic) {
            block.forward(projector, &mut x, history);
        }
        let mut z = vec![0.0; n * self.latent];
        let targets = &mut [(&self.semantic_out, &mut z[..])];
        vit::multiply(projector, &x, width, targets);
        let mut code_row = vec![0.0; self.latent];
        for (row, frame) in z
            .chunks_exact_mut(self.latent)
            .zip(codes.chunks_exact(CODEBOOKS))
        {
            for (book, &code) in frame.iter().enumerate().skip(1) {
                let at = (book - 1) * CODES + code as usize;
                read_row(map, &self.residual, at, &mut code_row);
                vit::add(row, &code_row);
                let bias = &self.residual_bias[(book - 1) * self.latent..book * self.latent];
                vit::add(row, bias);
            }
        }
        z
    }
}

/// The ConvNeXt blocks `{prefix}.0`, `{prefix}.1` and so on, as many as
/// the file has, of rows `width` wide.
fn blocks(projector: &Projector, prefix: &str, width: usize) -> Result<Vec<Block>> {
    let file = projector.gguf();
    let mut found = Vec::new();
    while let Some(tensor) = file.tensor(&format!("{prefix}.{}.dw.weight", found.len())) {
        let part = |part: &str| format!("{prefix}.{}.{part}", found.len());
        let taps = match tensor.dims[..] {
            [taps, channels] if channels == width && taps > 1 => taps,
            _ => {
                return Err(Error::format(format!(
                    "{} is no causal depthwise convolution of {width} channels",
                    part("dw.weight")
                )));
            }
        };
        let stored = projector.vector(&part("dw.weight"), taps * width)?;
        let hidden = file
            .tensor(&part("pw1.weight"))
            .map_or(0, |tensor| tensor.rows());
        if hidden == 0 {
            return Err(Error::format(format!(
                "missing tensor: {}",
                part("pw1.weight")
            )));
        }
        found.push(Block {
            kernel: taps_first(&stored, taps),
            taps,
            bias: projector.vector(&part("dw.bias"), width)?,
            norm: projector.norm(&part("norm"), width)?,
            up: projector.linear(&part("pw1"), hidden, width)?,
            down: projector.linear(&part("pw2"), width, hidden)?,
        });
    }
    Ok(found)
}

/// A depthwise kernel as the file keeps it, a channel's taps after another,
/// made a tap's weights for every channel after another.
fn taps_first(stored: &[f32], taps: usize) -> Vec<f32> {
    let channels = stored.len() / taps;
    let mut kernel = vec![0.0; stored.len()];
    for channel in 0..channels {
        for tap in 0..taps {
            kernel[tap * channels + channel] = stored[channel * taps + tap];
        }
    }
    kernel
}

impl Block {
    /// Runs the block over the rows of `x`, which follow `history`, the
    /// last `taps - 1` inputs. `history` then holds the last of `x`.
    fn forward(&self, projector: &Projector, x: &mut [f32], history: &mut Vec<f32>) {
        let width = self.bias.len();
        let n = x.len() / width;
        let kept = self.taps - 1;
        // The rows the convolution reads: the history, then `x`.
        let row = |at: usize| match at.checked_sub(kept) {
            Some(at) => &x[at * width..(at + 1) * width],
            None => &history[at * width..(at + 1) * width],
        };
        let mut convolved = vec![0.0; x.len()];
        let shared = SharedOut(convolved.as_mut_ptr());
        projector.pool().ranges(n, 16, &|range: Range<usize>| {
            for t in range {
                // SAFETY: each row is written by one thread, inside `convolved`.
                let out = unsafe { shared.slice(t * width, width) };
                out.copy_from_slice(&self.bias);
                for tap in 0..self.taps {
                    let weights = &self.kernel[tap * width..(tap + 1) * width];
                    for ((out, value), weight) in out.iter_mut().zip(row(t + tap)).zip(weights) {
                        *out += weight * value;
                    }
                }
            }
        });
        // The history is the last `kept` rows of what was read.
        let all = kept + n;
        let mut next = Vec::with_capacity(kept * width);
        for at in all - kept..all {
            next.extend_from_slice(row(at));
        }
        *history = next;
        let mut normed = vec![0.0; x.len()];
        layer_norm_rows(projector, &convolved, &self.norm, BLOCK_EPS, &mut normed);
        let mut up = vec![0.0; n * self.up.rows];
        vit::multiply(projector, &normed, width, &mut [(&self.up, &mut up)]);
        gelu(projector, &mut up);
        vit::multiply(
            projector,
            &up,
            self.up.rows,
            &mut [(&self.down, &mut convolved)],
        );
        vit::add(x, &convolved);
    }
}

impl Stage {
    /// Binds stage `index`, whose rows come in `inputs` wide and whose
    /// attention sees `window` rows.
    fn bind(projector: &Projector, index: usize, inputs: usize, window: usize) -> Result<Stage> {
        let name = |part: &str| format!("{PREFIX}.stage.{index}.{part}");
        let file = projector.gguf();
        let rows_of = |part: &str| file.tensor(&name(part)).map_or(0, |tensor| tensor.rows());
        let width = rows_of("in.weight");
        if width == 0 || width % HEAD_DIM != 0 {
            return Err(Error::format(format!(
                "stage {index} of ZONOS3's codec decoder has no input map to heads of {HEAD_DIM}"
            )));
        }
        let mut layers = Vec::new();
        while file
            .tensor(&name(&format!("blk.{}.qkv.weight", layers.len())))
            .is_some()
        {
            let part = |part: &str| name(&format!("blk.{}.{part}", layers.len()));
            let hidden = file
                .tensor(&part("ffn1.weight"))
                .map_or(0, |tensor| tensor.rows());
            layers.push(Layer {
                norm1: projector.norm(&part("norm1"), width)?,
                qkv: projector.linear(&part("qkv"), 3 * width, width)?,
                out: projector.linear(&part("wo"), width, width)?,
                attention_scale: projector.vector(&part("attn_scale"), width)?,
                norm2: projector.norm(&part("norm2"), width)?,
                up: projector.linear(&part("ffn1"), hidden, width)?,
                down: projector.linear(&part("ffn2"), width, hidden)?,
                network_scale: projector.vector(&part("ffn_scale"), width)?,
            });
        }
        let output = match rows_of("out.weight") {
            0 => None,
            rows => Some(projector.linear(&name("out"), rows, width)?),
        };
        Ok(Stage {
            input: projector.linear(&name("in"), width, inputs)?,
            layers,
            output,
            width,
            window,
        })
    }

    /// The stage's rows of `x`, whose first is in place `first`. `keys` and
    /// `values` hold each layer's last keys and values, and then this
    /// call's last.
    fn forward(
        &self,
        projector: &Projector,
        x: &[f32],
        first: usize,
        keys: &mut [Vec<f32>],
        values: &mut [Vec<f32>],
    ) -> Vec<f32> {
        let n = x.len() / self.input.matrix.cols;
        let d = self.width;
        let mut h = vec![0.0; n * d];
        vit::multiply(
            projector,
            x,
            self.input.matrix.cols,
            &mut [(&self.input, &mut h)],
        );
        for ((layer, keys), values) in self.layers.iter().zip(keys).zip(values) {
            layer.forward(projector, &mut h, d, first, self.window, (keys, values));
        }
        match &self.output {
            Some(output) => {
                let mut out = vec![0.0; n * output.rows];
                vit::multiply(projector, &h, d, &mut [(output, &mut out)]);
                out
            }
            None => h,
        }
    }
}

impl Layer {
    /// Runs the layer over the rows of `x`, `d` wide, the first in place
    /// `first`, whose attention sees `window` rows: those of `x` and the
    /// last of the calls before, whose keys and values `kept` holds. It
    /// then holds the last of this call's.
    fn forward(
        &self,
        projector: &Projector,
        x: &mut [f32],
        d: usize,
        first: usize,
        window: usize,
        kept: (&mut Vec<f32>, &mut Vec<f32>),
    ) {
        let (keys, values) = kept;
        let n = x.len() / d;
        let mut h = vec![0.0; x.len()];
        layer_norm_rows(projector, x, &self.norm1, LAYER_EPS, &mut h);
        let mut qkv = vec![0.0; n * 3 * d];
        vit::multiply(projector, &h, d, &mut [(&self.qkv, &mut qkv)]);
        let history = keys.len() / d;
        // Queries in the rows after the history, so that row `history + t`
        // of each is the place of row `t` of `x`.
        let mut q = vec![0.0; (history + n) * d];
        for (t, row) in qkv.chunks_exact(3 * d).enumerate() {
            let place = first + t;
            let at = (history + t) * d;
            q[at..at + d].copy_from_slice(&row[..d]);
            rotate(&mut q[at..at + d], place);
            let start = keys.len();
            keys.extend_from_slice(&row[d..2 * d]);
            rotate(&mut keys[start..], place);
            values.extend_from_slice(&row[2 * d..]);
        }
        let mut attended = vec![0.0; n * d];
        attend(
            projector,
            (&q, keys, values),
            d,
            history,
            window,
            &mut attended,
        );
        // The next call sees the last `window - 1` rows.
        let total = keys.len() / d;
        let dropped = total - total.min(window - 1);
        keys.drain(..dropped * d);
        values.drain(..dropped * d);
        vit::multiply(projector, &attended, d, &mut [(&self.out, &mut h)]);
        scale_add(x, &h, &self.attention_scale);
        layer_norm_rows(projector, x, &self.norm2, LAYER_EPS, &mut h);
        let mut up = vec![0.0; n * self.up.rows];
        vit::multiply(projector, &h, d, &mut [(&self.up, &mut up)]);
        gelu(projector, &mut up);
        vit::multiply(projector, &up, self.up.rows, &mut [(&self.down, &mut h)]);
        scale_add(x, &h, &self.network_scale);
    }
}

/// `x += gains * y`, row after row.
fn scale_add(x: &mut [f32], y: &[f32], gains: &[f32]) {
    for (x, y) in x
        .chunks_exact_mut(gains.len())
        .zip(y.chunks_exact(gains.len()))
    {
        for ((x, y), gain) in x.iter_mut().zip(y).zip(gains) {
            *x += gain * y;
        }
    }
}

/// Turns each head of a row of queries or keys in place `place`: each pair
/// of neighbors `(2i, 2i + 1)` by `place * 10000^(-2i / 64)`, as the
/// released MOSS layers turn them. The angles are computed in double
/// precision, so that late places turn as far as early ones.
fn rotate(row: &mut [f32], place: usize) {
    let mut turns = [(0.0f32, 0.0f32); HEAD_DIM / 2];
    for (i, turn) in turns.iter_mut().enumerate() {
        let angle = place as f64 * ROPE_BASE.powf(-2.0 * i as f64 / HEAD_DIM as f64);
        *turn = (angle.cos() as f32, angle.sin() as f32);
    }
    for head in row.chunks_exact_mut(HEAD_DIM) {
        for (pair, &(cos, sin)) in head.chunks_exact_mut(2).zip(&turns) {
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * cos - b * sin;
            pair[1] = a * sin + b * cos;
        }
    }
}

/// Causal attention in a window: the queries of the rows of `q` from row
/// `history` on, each to the keys of its own row and the `window - 1` rows
/// before it, those there are. `q`, `keys` and `values` hold the same rows,
/// `d` wide in heads of [`HEAD_DIM`], and the history's queries are not
/// read. The output has a row for each query.
fn attend(
    projector: &Projector,
    (q, keys, values): (&[f32], &[f32], &[f32]),
    d: usize,
    history: usize,
    window: usize,
    out: &mut [f32],
) {
    let heads = d / HEAD_DIM;
    let total = keys.len() / d;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let mut part = Vec::new();
    for start in (history..total).step_by(QUERY_ROWS) {
        let end = (start + QUERY_ROWS).min(total);
        let from = (start + 1).saturating_sub(window);
        let len = end - from;
        part.clear();
        part.resize(len * d, 0.0);
        // Key `from + key` is seen by query `from + row` where it is not
        // after it, nor a window or more before.
        let causal = |_: usize, _: usize, row: usize, scores: &mut [f32]| {
            for (key, score) in scores.iter_mut().enumerate() {
                if key > row || row - key >= window {
                    *score = f32::NEG_INFINITY;
                }
            }
        };
        let rows = from * d..end * d;
        vit::attend_after(
            projector,
            &q[rows.clone()],
            &keys[rows.clone()],
            &values[rows],
            heads,
            std::slice::from_ref(&(0..len)),
            start - from,
            scale,
            Some(&causal),
            &mut part,
        );
        out[(start - history) * d..(end - history) * d]
            .copy_from_slice(&part[(start - from) * d..(end - from) * d]);
    }
}

/// The rows of `x`, `n` of them, each made two rows of half the width: the
/// even channels and the odd ones, as the codec's patches go up.
fn split_rows(x: &[f32], n: usize) -> Vec<f32> {
    let width = x.len() / n.max(1);
    let half = width / 2;
    let mut out = vec![0.0; x.len()];
    for (row, two) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let (even, odd) = two.split_at_mut(half);
        for (channel, pair) in row.chunks_exact(2).enumerate() {
            even[channel] = pair[0];
            odd[channel] = pair[1];
        }
    }
    out
}

/// GELU in its exact form, as PyTorch's `nn.GELU()` and `F.gelu` have it,
/// on every value, on the projector's threads.
fn gelu(projector: &Projector, x: &mut [f32]) {
    let len = x.len();
    let shared = SharedOut(x.as_mut_ptr());
    projector
        .pool()
        .ranges(len, 16 * 1024, &|range: Range<usize>| {
            // SAFETY: the ranges are disjoint and lie inside `x`.
            let values = unsafe { shared.slice(range.start, range.len()) };
            values
                .iter_mut()
                .for_each(|value| *value = gelu_exact(*value));
        });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::tensor::TensorType;
    use crate::tensor::f16::f32_to_f16;
    use crate::tensor::quant::dequantize_row;
    use crate::testing::Rng;

    /// The widths of the tiny decoder: the semantic rows, the latents, the
    /// layers of every stage (one head), what a stage puts out before its
    /// rows split, the networks, and the head's ConvNeXt blocks.
    const SEMANTIC: usize = 8;
    const LATENT: usize = 16;
    const WIDTH: usize = HEAD_DIM;
    const STAGE_OUT: usize = 48;
    const HIDDEN: usize = 24;
    const LAYERS: usize = 2;

    /// The tensors of a tiny decoder, the head's two spectra and the
    /// wave's mixer and resampler with weights of their own. Its stage maps
    /// are half floats, as some of a real file's are.
    pub(crate) fn decoder_file(builder: &mut Builder, rng: &mut Rng) {
        decoder_file_without(builder, rng, "");
    }

    /// The tensors a test file is written with: the builder, the numbers,
    /// and the one tensor to leave out, if any.
    struct Writer<'a> {
        builder: &'a mut Builder,
        rng: &'a mut Rng,
        left_out: &'a str,
    }

    impl Writer<'_> {
        /// Floats around `middle`, no more than `spread` from it.
        fn floats(&mut self, name: &str, dims: &[usize], middle: f32, spread: f32) {
            let count = dims.iter().product::<usize>();
            let values = self.rng.floats(count, middle - spread, middle + spread);
            let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
            if name != self.left_out {
                self.builder
                    .tensor_f32(&format!("{PREFIX}.{name}"), &dims, &values);
            }
        }

        /// Half floats no more than `spread` from zero.
        fn halves(&mut self, name: &str, dims: &[usize], spread: f32) {
            let count = dims.iter().product::<usize>();
            let bytes: Vec<u8> = self
                .rng
                .floats(count, -spread, spread)
                .into_iter()
                .flat_map(|value| f32_to_f16(value).to_le_bytes())
                .collect();
            let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
            if name != self.left_out {
                let name = format!("{PREFIX}.{name}");
                self.builder
                    .tensor(&name, &dims, TensorType::F16 as u32, bytes);
            }
        }

        /// A causal ConvNeXt block of rows `width` wide.
        fn block(&mut self, prefix: &str, width: usize) {
            self.floats(&format!("{prefix}.dw.weight"), &[7, width], 0.0, 0.4);
            self.floats(&format!("{prefix}.dw.bias"), &[width], 0.0, 0.2);
            self.floats(&format!("{prefix}.norm.weight"), &[width], 1.0, 0.3);
            self.floats(&format!("{prefix}.norm.bias"), &[width], 0.0, 0.2);
            self.floats(&format!("{prefix}.pw1.weight"), &[width, HIDDEN], 0.0, 0.4);
            self.floats(&format!("{prefix}.pw1.bias"), &[HIDDEN], 0.0, 0.2);
            self.floats(&format!("{prefix}.pw2.weight"), &[HIDDEN, width], 0.0, 0.4);
            self.floats(&format!("{prefix}.pw2.bias"), &[width], 0.0, 0.2);
        }
    }

    /// [`decoder_file`] without the tensor `left_out`.
    fn decoder_file_without(builder: &mut Builder, rng: &mut Rng, left_out: &str) {
        let mut w = Writer {
            builder,
            rng,
            left_out,
        };
        w.floats("sem.table", &[SEMANTIC, CODES], 0.0, 1.0);
        w.floats("sem.bias", &[SEMANTIC], 0.0, 0.3);
        w.floats("res.table", &[LATENT, (CODEBOOKS - 1) * CODES], 0.0, 0.3);
        w.floats("res.bias", &[LATENT, CODEBOOKS - 1], 0.0, 0.1);
        for i in 0..2 {
            w.block(&format!("sem.{i}"), SEMANTIC);
        }
        w.floats("sem.out.weight", &[SEMANTIC, LATENT], 0.0, 0.5);
        w.floats("sem.out.bias", &[LATENT], 0.0, 0.2);
        for stage in 0..WINDOWS.len() {
            let inputs = if stage == 0 { LATENT } else { STAGE_OUT / 2 };
            w.halves(&format!("stage.{stage}.in.weight"), &[inputs, WIDTH], 0.4);
            if stage + 1 < WINDOWS.len() {
                w.halves(
                    &format!("stage.{stage}.out.weight"),
                    &[WIDTH, STAGE_OUT],
                    0.3,
                );
            }
            for layer in 0..LAYERS {
                let name = |part: &str| format!("stage.{stage}.blk.{layer}.{part}");
                w.floats(&name("norm1.weight"), &[WIDTH], 1.0, 0.3);
                w.floats(&name("norm1.bias"), &[WIDTH], 0.0, 0.2);
                w.floats(&name("qkv.weight"), &[WIDTH, 3 * WIDTH], 0.0, 0.3);
                w.floats(&name("wo.weight"), &[WIDTH, WIDTH], 0.0, 0.2);
                w.floats(&name("attn_scale"), &[WIDTH], 0.5, 0.3);
                w.floats(&name("norm2.weight"), &[WIDTH], 1.0, 0.3);
                w.floats(&name("norm2.bias"), &[WIDTH], 0.0, 0.2);
                w.floats(&name("ffn1.weight"), &[WIDTH, HIDDEN], 0.0, 0.3);
                w.floats(&name("ffn2.weight"), &[HIDDEN, WIDTH], 0.0, 0.3);
                w.floats(&name("ffn_scale"), &[WIDTH], 0.5, 0.3);
            }
        }
        for i in 0..2 {
            w.block(&format!("head.{i}"), WIDTH);
        }
        w.floats("head.norm.weight", &[WIDTH], 1.0, 0.3);
        w.floats("head.norm.bias", &[WIDTH], 0.0, 0.2);
        let head = N_FFTS.iter().map(|n| n + 2).sum::<usize>();
        w.floats("head.out.weight", &[WIDTH, head], 0.0, 0.3);
        w.floats("head.out.bias", &[head], -0.5, 0.5);
        w.floats("mixer.weight", &[127, 2], 0.0, 0.1);
        w.floats("resample.weight", &[770, 735], 0.0, 0.05);
    }

    /// A file of the tiny decoder, opened on three threads.
    pub(crate) fn projector(seed: u64) -> Projector {
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        builder.bool("clip.has_gen_audio_encoder", true);
        builder.string("clip.gen.audio.projector_type", "zonos3_gen");
        decoder_file(&mut builder, &mut Rng(seed));
        Projector::from_gguf(Gguf::from_bytes(builder.build()).unwrap(), 3).unwrap()
    }

    /// The tensor `name` of the decoder, as doubles.
    pub(crate) fn values(file: &Gguf, name: &str) -> Vec<f64> {
        let info = file.tensor(&format!("{PREFIX}.{name}")).unwrap();
        let mut out = vec![0.0f32; info.n_elements()];
        dequantize_row(info.ty.unwrap(), file.tensor_data(info), &mut out);
        out.into_iter().map(f64::from).collect()
    }

    /// GELU through the series of the error function, which converges for
    /// the small values of these tests.
    fn gelu(x: f64) -> f64 {
        let z = x / std::f64::consts::SQRT_2;
        let (mut term, mut sum) = (z, z);
        for n in 1..200 {
            term *= -z * z / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        0.5 * x * (1.0 + sum * 2.0 / std::f64::consts::PI.sqrt())
    }

    /// LayerNorm of `x` with the gains and biases of `name`.
    fn layer_norm(file: &Gguf, name: &str, x: &[f64], eps: f64) -> Vec<f64> {
        let (gain, bias) = (
            values(file, &format!("{name}.weight")),
            values(file, &format!("{name}.bias")),
        );
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let scale = 1.0 / (variance + eps).sqrt();
        x.iter()
            .zip(gain.iter().zip(&bias))
            .map(|(v, (g, b))| (v - mean) * scale * g + b)
            .collect()
    }

    /// The map `name` on `x`, with its bias where it has one.
    fn linear(file: &Gguf, name: &str, x: &[f64]) -> Vec<f64> {
        let weights = values(file, &format!("{name}.weight"));
        let rows = weights.len() / x.len();
        let bias = file
            .tensor(&format!("{PREFIX}.{name}.bias"))
            .map(|_| values(file, &format!("{name}.bias")));
        (0..rows)
            .map(|row| {
                let weights = &weights[row * x.len()..(row + 1) * x.len()];
                let sum = weights.iter().zip(x).map(|(w, x)| w * x).sum::<f64>();
                sum + bias.as_ref().map_or(0.0, |bias| bias[row])
            })
            .collect()
    }

    /// A causal ConvNeXt block `name` over the rows `x`, zeros before them.
    fn block(file: &Gguf, name: &str, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let width = x[0].len();
        let kernel = values(file, &format!("{name}.dw.weight"));
        let bias = values(file, &format!("{name}.dw.bias"));
        let taps = kernel.len() / width;
        (0..x.len())
            .map(|t| {
                let conv: Vec<f64> = (0..width)
                    .map(|c| {
                        let mut sum = bias[c];
                        for k in 0..taps {
                            if let Some(at) = (t + k).checked_sub(taps - 1) {
                                sum += kernel[c * taps + k] * x[at][c];
                            }
                        }
                        sum
                    })
                    .collect();
                let normed = layer_norm(file, &format!("{name}.norm"), &conv, 1e-6);
                let up: Vec<f64> = linear(file, &format!("{name}.pw1"), &normed)
                    .into_iter()
                    .map(gelu)
                    .collect();
                let down = linear(file, &format!("{name}.pw2"), &up);
                x[t].iter().zip(&down).map(|(a, b)| a + b).collect()
            })
            .collect()
    }

    /// The rotary turn of a head at place `place`, in doubles.
    fn turn(head: &mut [f64], place: usize) {
        for (i, pair) in head.chunks_exact_mut(2).enumerate() {
            let angle = place as f64 * ROPE_BASE.powf(-2.0 * i as f64 / HEAD_DIM as f64);
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * angle.cos() - b * angle.sin();
            pair[1] = a * angle.sin() + b * angle.cos();
        }
    }

    /// Layer `layer` of stage `stage` over all its rows, whose attention
    /// sees `window` rows.
    fn layer(file: &Gguf, stage: usize, layer: usize, x: &mut [Vec<f64>], window: usize) {
        let name = |part: &str| format!("stage.{stage}.blk.{layer}.{part}");
        let d = x[0].len();
        let heads = d / HEAD_DIM;
        let mut q = Vec::new();
        let mut k = Vec::new();
        let mut v = Vec::new();
        for (t, row) in x.iter().enumerate() {
            let qkv = linear(
                file,
                &name("qkv"),
                &layer_norm(file, &name("norm1"), row, 1e-5),
            );
            let (mut qt, mut kt) = (qkv[..d].to_vec(), qkv[d..2 * d].to_vec());
            qt.chunks_exact_mut(HEAD_DIM).for_each(|head| turn(head, t));
            kt.chunks_exact_mut(HEAD_DIM).for_each(|head| turn(head, t));
            q.push(qt);
            k.push(kt);
            v.push(qkv[2 * d..].to_vec());
        }
        let attention_scale = values(file, &name("attn_scale"));
        let network_scale = values(file, &name("ffn_scale"));
        for t in 0..x.len() {
            let mut attended = vec![0.0; d];
            for head in 0..heads {
                let part = head * HEAD_DIM..(head + 1) * HEAD_DIM;
                let keys = (t + 1).saturating_sub(window)..t + 1;
                let scores: Vec<f64> = keys
                    .clone()
                    .map(|j| {
                        let dot = q[t][part.clone()].iter().zip(&k[j][part.clone()]);
                        dot.map(|(a, b)| a * b).sum::<f64>() / (HEAD_DIM as f64).sqrt()
                    })
                    .collect();
                let most = scores.iter().cloned().fold(f64::MIN, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - most).exp()).collect();
                let total: f64 = weights.iter().sum();
                for (j, weight) in keys.zip(&weights) {
                    for (out, value) in attended[part.clone()].iter_mut().zip(&v[j][part.clone()]) {
                        *out += weight / total * value;
                    }
                }
            }
            let o = linear(file, &name("wo"), &attended);
            for ((x, o), s) in x[t].iter_mut().zip(&o).zip(&attention_scale) {
                *x += s * o;
            }
            let up: Vec<f64> = linear(
                file,
                &name("ffn1"),
                &layer_norm(file, &name("norm2"), &x[t], 1e-5),
            )
            .into_iter()
            .map(gelu)
            .collect();
            let down = linear(file, &name("ffn2"), &up);
            for ((x, f), s) in x[t].iter_mut().zip(&down).zip(&network_scale) {
                *x += s * f;
            }
        }
    }

    /// The decoder in doubles, from its definition: the head's row of each
    /// row at 240 Hz of the frames of `codes`, all at once.
    pub(crate) fn plain(file: &Gguf, codes: &[u32], windows: [usize; 5]) -> Vec<Vec<f64>> {
        let table = values(file, "sem.table");
        let bias = values(file, "sem.bias");
        let mut x: Vec<Vec<f64>> = codes
            .chunks_exact(CODEBOOKS)
            .map(|frame| {
                let row = &table[frame[0] as usize * SEMANTIC..(frame[0] as usize + 1) * SEMANTIC];
                row.iter().zip(&bias).map(|(a, b)| a + b).collect()
            })
            .collect();
        for i in 0..2 {
            x = block(file, &format!("sem.{i}"), &x);
        }
        let residual = values(file, "res.table");
        let residual_bias = values(file, "res.bias");
        let mut x: Vec<Vec<f64>> = x
            .iter()
            .zip(codes.chunks_exact(CODEBOOKS))
            .map(|(row, frame)| {
                let mut z = linear(file, "sem.out", row);
                for (book, &code) in frame.iter().enumerate().skip(1) {
                    let at = ((book - 1) * CODES + code as usize) * LATENT;
                    for (c, z) in z.iter_mut().enumerate() {
                        *z += residual[at + c] + residual_bias[(book - 1) * LATENT + c];
                    }
                }
                z
            })
            .collect();
        for (stage, &window) in windows.iter().enumerate() {
            let name = |part: &str| format!("stage.{stage}.{part}");
            x = x.iter().map(|row| linear(file, &name("in"), row)).collect();
            for index in 0..LAYERS {
                layer(file, stage, index, &mut x, window);
            }
            if stage + 1 < windows.len() {
                x = x
                    .iter()
                    .flat_map(|row| {
                        let out = linear(file, &name("out"), row);
                        let even = out.iter().step_by(2).cloned().collect::<Vec<_>>();
                        let odd = out.iter().skip(1).step_by(2).cloned().collect::<Vec<_>>();
                        [even, odd]
                    })
                    .collect();
            }
        }
        for i in 0..2 {
            x = block(file, &format!("head.{i}"), &x);
        }
        x.iter()
            .map(|row| linear(file, "head.out", &layer_norm(file, "head.norm", row, 1e-6)))
            .collect()
    }

    /// Random codes of `frames` frames.
    pub(crate) fn codes(rng: &mut Rng, frames: usize) -> Vec<u32> {
        (0..frames * CODEBOOKS)
            .map(|_| (rng.next() % CODES as u64) as u32)
            .collect()
    }

    /// The largest difference of `got` from `want`, against the largest
    /// value of `want`.
    fn error(got: &[f32], want: &[Vec<f64>]) -> f64 {
        let want: Vec<f64> = want.iter().flatten().cloned().collect();
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(1e-9f64, |max, v| max.max(v.abs()));
        let diff = got
            .iter()
            .zip(&want)
            .fold(0.0f64, |max, (a, b)| max.max((f64::from(*a) - b).abs()));
        diff / scale
    }

    #[test]
    fn spectra_follow_the_definition() {
        let projector = projector(31);
        let file = projector.gguf();
        let mut zac = Zac::bind(&projector).unwrap();
        assert_eq!(zac.row_width(), 2948);
        // Windows short enough that the frames outgrow them, in every stage.
        let windows = [2, 3, 5, 7, 11];
        for (stage, &window) in zac.stages.iter_mut().zip(&windows) {
            stage.window = window;
        }
        let mut rng = Rng(9);
        let codes = codes(&mut rng, 3);
        let want = plain(file, &codes, windows);
        let mut stream = zac.stream();
        let got = zac.spectra(&projector, &mut stream, &codes).unwrap();
        assert_eq!(got.len(), 3 * ROWS_PER_FRAME * 2948);
        let found = error(&got, &want);
        assert!(found < 1e-4, "{found}");
    }

    #[test]
    fn a_stream_gives_what_all_frames_at_once_give() {
        let projector = projector(32);
        let mut zac = Zac::bind(&projector).unwrap();
        let windows = [3, 4, 6, 9, 20];
        for (stage, &window) in zac.stages.iter_mut().zip(&windows) {
            stage.window = window;
        }
        let mut rng = Rng(10);
        let codes = codes(&mut rng, 9);
        let mut stream = zac.stream();
        let whole = zac.spectra(&projector, &mut stream, &codes).unwrap();
        for pieces in [[1, 1, 1, 6], [2, 3, 1, 3], [4, 4, 1, 0]] {
            let mut stream = zac.stream();
            let mut got = Vec::new();
            let mut at = 0;
            for frames in pieces.into_iter().filter(|&frames| frames > 0) {
                let piece = &codes[at * CODEBOOKS..(at + frames) * CODEBOOKS];
                got.extend(zac.spectra(&projector, &mut stream, piece).unwrap());
                at += frames;
            }
            assert_eq!(at, 9);
            let scale = whole.iter().fold(1e-9f32, |max, v| max.max(v.abs()));
            for (a, b) in got.iter().zip(&whole) {
                assert!((a - b).abs() / scale < 1e-5, "{pieces:?}: {a} for {b}");
            }
        }
    }

    #[test]
    fn what_cannot_be_decoded_is_refused() {
        let projector = projector(33);
        let zac = Zac::bind(&projector).unwrap();
        let mut stream = zac.stream();
        assert!(zac.spectra(&projector, &mut stream, &[0; 9]).is_err());
        let mut codes = vec![0; CODEBOOKS];
        codes[4] = CODES as u32;
        assert!(zac.spectra(&projector, &mut stream, &codes).is_err());
        // A file without a stage, without its head, or without a block.
        for left_out in ["stage.2.in.weight", "head.out.weight", "sem.0.dw.weight"] {
            let mut builder = Builder::new();
            builder.string("general.architecture", "clip");
            builder.bool("clip.has_gen_audio_encoder", true);
            builder.string("clip.gen.audio.projector_type", "zonos3_gen");
            decoder_file_without(&mut builder, &mut Rng(1), left_out);
            let file = Gguf::from_bytes(builder.build()).unwrap();
            let projector = Projector::from_gguf(file, 1).unwrap();
            let error = Zac::bind(&projector).err().expect("refused");
            assert!(matches!(error, Error::Format(_)), "{left_out}: {error}");
        }
    }
}
