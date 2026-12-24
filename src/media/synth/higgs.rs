//! The encoder of Higgs Audio V2's codec (`reverb_spkenc`): sound at 24 kHz to
//! the codes that Reverb's language model reads of a voice, eight for each
//! frame of 960 samples.
//!
//! It hears the sound in two ways, for how it sounds and for what is said, and
//! puts both into the same codes:
//!
//! ```text
//! acoustic = conv3(snake(blocks(conv7(sound))))   an encoder as DAC's
//!   block    three residual units, snake, conv    8, 5, 4, 2 and 3 rows to one
//! semantic = convs(mean of HuBERT's layers)       every other of its rows
//!   HuBERT   seven convolutions over the sound at 16 kHz, 320 samples to a row
//!            a wide convolution for places, then transformer blocks
//! z = linear(acoustic | semantic)
//! c = the entry nearest to linear(z)
//! z = z - the entry's row                         then the next codebook's code
//! ```
//!
//! The convolutions over the sound carry it on in pieces of a second. In one
//! pass their first rows would take 370 MB for a minute of sound, twice over.
//!
//! This is `HiggsAudioV2TokenizerModel.encode` of Hugging Face's transformers,
//! which llama.cpp runs in `tools/mtmd/models/reverb.cpp`. The decoder is in
//! `reverb.rs`.

use super::super::vision::read_row;
use super::super::{Kind, Projector, vit};
use super::mimi::elu;
use super::oobleck::{DILATIONS, Unit, UnitState};
use super::waveconv::{Conv, Snake};
use crate::error::{Error, Result};
use crate::model::{Linear, Norm};

/// The rate of the sound it reads.
pub const HIGGS_RATE: u32 = 24_000;

/// The samples of a frame.
const HOP: usize = 960;

/// The strides of HuBERT's convolutions over the sound. Together they make a
/// row of 320 samples at 16 kHz, two for a frame.
const STRIDES: [usize; 7] = [5, 2, 2, 2, 2, 2, 2];

/// The samples of silence before and after what HuBERT hears, at its rate.
const SILENCE: usize = 160;

/// What the norm over time of HuBERT's first convolution adds to the variance.
const TIME_EPS: f64 = 1e-5;

/// The samples that go through the first convolutions at once: a second.
const PIECE: usize = 25 * HOP;

/// A block of the acoustic encoder. Its last convolution makes one row of so
/// many as its stride, and its channels are more.
struct Block {
    units: Vec<Unit>,
    snake: Snake,
    down: Conv,
}

/// What a block keeps between two pieces.
struct BlockState {
    units: Vec<UnitState>,
    down: Option<Vec<f32>>,
}

/// The encoder of how it sounds.
struct Acoustic {
    input: Conv,
    blocks: Vec<Block>,
    post: Snake,
    output: Conv,
}

impl Acoustic {
    fn bind(projector: &Projector) -> Result<Acoustic> {
        let input = Conv::by_tap(projector, "a.vae.enc.conv_in", 1, 1, 1)?;
        let mut width = input.outputs();
        let mut blocks = Vec::new();
        loop {
            let name = format!("a.vae.enc.blk.{}", blocks.len());
            let down = format!("{name}.down");
            if projector.gguf().tensor(&format!("{down}.weight")).is_none() {
                break;
            }
            let units = DILATIONS.iter().enumerate().map(|(index, &dilation)| {
                let name = format!("{name}.res.{index}");
                Unit::bind_by(projector, &name, width, dilation, &|name, dilation| {
                    Conv::by_tap(projector, name, width, dilation, 1)
                })
            });
            // It has twice as many taps as its stride.
            let [_, _, taps] = projector.shape(&format!("{down}.weight"))?;
            let block = Block {
                units: units.collect::<Result<_>>()?,
                snake: Snake::bind(projector, &format!("{name}.snake"), width)?,
                down: Conv::by_tap(projector, &down, width, 1, taps / 2)?,
            };
            width = block.down.outputs();
            blocks.push(block);
        }
        let output = Conv::by_tap(projector, "a.vae.enc.conv_out", width, 1, 1)?;
        let hop: usize = blocks.iter().map(|block| block.down.stride()).product();
        if hop != HOP || !input.is_centered() || !output.is_centered() {
            return Err(Error::format("the codec's encoder does not fit together"));
        }
        Ok(Acoustic {
            input,
            blocks,
            post: Snake::bind(projector, "a.vae.enc.post_snake", width)?,
            output,
        })
    }

    /// A row for each frame of `sound`, `piece` samples at a time.
    fn run(&self, projector: &Projector, sound: &[f32], piece: usize) -> Vec<f32> {
        let mut rows = Vec::with_capacity(sound.len() / HOP * self.output.outputs());
        let (mut input, mut output) = (None, None);
        let blocks = self.blocks.iter().map(|block| BlockState {
            units: block.units.iter().map(|_| UnitState::default()).collect(),
            down: None,
        });
        let mut states: Vec<BlockState> = blocks.collect();
        let count = sound.len().div_ceil(piece);
        for (index, piece) in sound.chunks(piece).enumerate() {
            let last = index + 1 == count;
            let mut x = self.input.centered(projector, piece, &mut input, last);
            for (block, state) in self.blocks.iter().zip(&mut states) {
                for (unit, state) in block.units.iter().zip(&mut state.units) {
                    x = unit.run(projector, x, state, last);
                }
                block.snake.apply(projector, &mut x);
                // Zeros for half of the stride, rounded up, on both sides.
                let zeros = block.down.stride().div_ceil(2);
                let zeros = (zeros, zeros);
                x = block
                    .down
                    .padded(projector, &x, &mut state.down, zeros, last);
            }
            self.post.apply(projector, &mut x);
            rows.extend(self.output.centered(projector, &x, &mut output, last));
        }
        rows
    }
}

/// HuBERT, an encoder of speech, which tells what is said.
struct Hubert {
    /// Two samples at 16 kHz for every three at 24 kHz.
    resample: Conv,
    convs: Vec<Conv>,
    /// The learned part of the first convolution's norm, which is over time:
    /// each channel by itself.
    time_norm: Norm,
    /// The norm of the convolutions' rows, and the map of them to the width of
    /// the blocks.
    norm: Norm,
    into: Linear,
    /// The convolution that tells the blocks where a row is by the rows
    /// around it, one for each group of channels.
    places: Vec<Conv>,
    start: Norm,
    vit: vit::Vit,
}

impl Hubert {
    fn bind(projector: &Projector) -> Result<Hubert> {
        let settings = projector.settings(Kind::Sound).expect("a kind it has");
        let mut convs: Vec<Conv> = Vec::with_capacity(STRIDES.len());
        for (index, &stride) in STRIDES.iter().enumerate() {
            let inputs = convs.last().map_or(1, Conv::outputs);
            let name = format!("a.hub.fe.{index}");
            convs.push(Conv::by_tap(projector, &name, inputs, 1, stride)?);
        }
        let heard = convs[STRIDES.len() - 1].outputs();
        let width = settings.width;
        let mut vit = vit::Vit::bind_in(
            projector,
            "a",
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            vit::Activation::GeluErf,
        )?;
        vit.norms = vit::Norms::Sums;
        let resample = Conv::by_tap(projector, "a.hub.resample", 1, 1, 3)?;
        if resample.outputs() != 2 || resample.taps() < 3 {
            return Err(Error::format("the codec's encoder has another resampler"));
        }
        Ok(Hubert {
            resample,
            time_norm: projector.norm("a.hub.fe.0.norm", convs[0].outputs())?,
            convs,
            norm: projector.norm("a.hub.fp.norm", heard)?,
            into: projector.linear("a.hub.fp.proj", width, heard)?,
            places: Conv::in_groups(projector, "a.hub.pos_conv", width)?,
            start: projector.norm("a.hub.norm", width)?,
            vit,
        })
    }

    /// The mean of its layers for every other row: a row for each frame of
    /// `sound`, whose convolutions take `piece` samples at a time.
    fn run(&self, projector: &Projector, sound: &[f32], piece: usize) -> Result<Vec<f32>> {
        let width = self.vit.width;
        let mut x = self.heard(projector, sound, piece);
        let n = x.len() / width;
        self.place(projector, &mut x);
        let placed = x.clone();
        vit::layer_norm_rows(projector, &placed, &self.start, self.vit.eps, &mut x);
        drop(placed);

        let mut sum = x.clone();
        let layers: Vec<usize> = (0..self.vit.blocks.len()).collect();
        let pass = vit::Pass {
            taps: &layers,
            ..Default::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, rows| {
            vit::add_all(projector, &mut sum, rows);
            Ok(())
        })?;
        let share = 1.0 / (layers.len() + 1) as f32;
        let mut rows = Vec::with_capacity(n.div_ceil(2) * width);
        for row in sum.chunks_exact(width).step_by(2) {
            rows.extend(row.iter().map(|value| value * share));
        }
        Ok(rows)
    }

    /// The rows that the blocks read, two for a frame, before they are told
    /// where they are.
    fn heard(&self, projector: &Projector, sound: &[f32], piece: usize) -> Vec<f32> {
        // torchaudio's resampler, which reads half of its taps before a sample.
        let before = (self.resample.taps() - 3) / 2;
        let zeros = (before, before + 3);
        let mut slow = self
            .resample
            .padded(projector, sound, &mut None, zeros, true);
        slow.truncate(sound.len() * 2 / 3);

        // The norm over time needs the mean and the spread of each channel of
        // the first convolution, before any row can go on. So that one runs
        // twice, and its rows need not be kept.
        let zeros = (SILENCE, SILENCE);
        let pieces = |each: &mut dyn FnMut(Vec<f32>, bool)| {
            let (mut held, count) = (None, slow.len().div_ceil(piece));
            for (index, piece) in slow.chunks(piece).enumerate() {
                let last = index + 1 == count;
                each(
                    self.convs[0].padded(projector, piece, &mut held, zeros, last),
                    last,
                );
            }
        };
        let channels = self.convs[0].outputs();
        let (mut sums, mut squares) = (vec![0.0f64; channels], vec![0.0f64; channels]);
        let mut count = 0usize;
        pieces(&mut |rows, _| {
            for row in rows.chunks_exact(channels) {
                for ((sum, square), &value) in sums.iter_mut().zip(&mut squares).zip(row) {
                    let value = f64::from(value);
                    *sum += value;
                    *square += value * value;
                }
                count += 1;
            }
        });
        let learned = self.time_norm.gain.iter().zip(&self.time_norm.bias);
        let scales: Vec<(f32, f32)> = sums
            .iter()
            .zip(&squares)
            .zip(learned)
            .map(|((sum, square), (&gain, &bias))| {
                let mean = sum / count as f64;
                let spread = (square / count as f64 - mean * mean).max(0.0);
                let gain = f64::from(gain) / (spread + TIME_EPS).sqrt();
                (gain as f32, (f64::from(bias) - mean * gain) as f32)
            })
            .collect();

        let mut held = vec![None; self.convs.len()];
        let (width, mut out) = (self.vit.width, Vec::new());
        pieces(&mut |mut x, last| {
            for row in x.chunks_exact_mut(channels) {
                for (value, (gain, bias)) in row.iter_mut().zip(&scales) {
                    *value = *value * gain + bias;
                }
            }
            vit::activate(projector, vit::Activation::GeluErf, &mut x);
            for (conv, held) in self.convs.iter().zip(&mut held).skip(1) {
                x = conv.padded(projector, &x, held, (0, 0), last);
                vit::activate(projector, vit::Activation::GeluErf, &mut x);
            }
            let cols = self.into.matrix.cols;
            let mut normed = vec![0.0; x.len()];
            vit::layer_norm_rows(projector, &x, &self.norm, self.vit.eps, &mut normed);
            let at = out.len();
            out.resize(at + x.len() / cols * width, 0.0);
            vit::multiply(
                projector,
                &normed,
                cols,
                &mut [(&self.into, &mut out[at..])],
            );
        });
        out
    }

    /// Adds to each row of `x` what the wide convolution makes of the rows
    /// around it.
    fn place(&self, projector: &Projector, x: &mut [f32]) {
        let width = self.vit.width;
        let each = width / self.places.len();
        let mut told = vec![0.0f32; x.len()];
        for (group, conv) in self.places.iter().enumerate() {
            let at = group * each;
            let rows = x.chunks_exact(width);
            let part: Vec<f32> = rows
                .flat_map(|row| row[at..at + each].iter().copied())
                .collect();
            // With an even number of taps one row more is seen before than
            // after.
            let before = conv.taps() / 2;
            let zeros = (before, conv.taps() - 1 - before);
            let part = conv.padded(projector, &part, &mut None, zeros, true);
            for (row, part) in told.chunks_exact_mut(width).zip(part.chunks_exact(each)) {
                row[at..at + each].copy_from_slice(part);
            }
        }
        vit::activate(projector, vit::Activation::GeluErf, &mut told);
        vit::add_all(projector, x, &told);
    }
}

/// The convolutions after HuBERT.
struct Semantic {
    input: Conv,
    /// Residual units, `x += mix(elu(around(elu(x))))`, and a convolution.
    blocks: Vec<(Vec<(Conv, Conv)>, Conv)>,
}

impl Semantic {
    fn bind(projector: &Projector, width: usize) -> Result<Semantic> {
        let conv = |name: &str| -> Result<Conv> {
            let conv = Conv::by_tap(projector, name, width, 1, 1)?;
            match conv.is_centered() && conv.outputs() == width {
                true => Ok(conv),
                false => Err(Error::format(format!("{name} has another shape"))),
            }
        };
        let has = |name: &str| projector.gguf().tensor(&format!("{name}.weight")).is_some();
        let mut blocks = Vec::new();
        while has(&format!("a.sem.blk.{}.conv", blocks.len())) {
            let name = format!("a.sem.blk.{}", blocks.len());
            let mut units = Vec::new();
            while has(&format!("{name}.res.{}.conv1", units.len())) {
                let name = format!("{name}.res.{}", units.len());
                units.push((
                    conv(&format!("{name}.conv1"))?,
                    conv(&format!("{name}.conv2"))?,
                ));
            }
            blocks.push((units, conv(&format!("{name}.conv"))?));
        }
        Ok(Semantic {
            input: conv("a.sem.conv_in")?,
            blocks,
        })
    }

    fn run(&self, projector: &Projector, x: &[f32]) -> Vec<f32> {
        let whole = |conv: &Conv, x: &[f32]| conv.centered(projector, x, &mut None, true);
        let mut x = whole(&self.input, x);
        for (units, conv) in &self.blocks {
            for (around, mix) in units {
                let mut h = x.clone();
                elu(projector, &mut h);
                h = whole(around, &h);
                elu(projector, &mut h);
                vit::add_all(projector, &mut x, &whole(mix, &h));
            }
            x = whole(conv, &x);
        }
        x
    }
}

/// A codebook of the quantizer.
struct Codebook {
    /// The map of a frame to the few channels the entries are compared in.
    into: Linear,
    entries: Linear,
    /// The squared length of each entry.
    lengths: Vec<f32>,
    /// What each entry stands for, which is taken from the frame.
    rows: Linear,
}

/// The encoder, bound to the tensors of a file.
pub struct HiggsEncoder {
    acoustic: Acoustic,
    hubert: Hubert,
    semantic: Semantic,
    /// The map of both encoders' rows, side by side, to what is quantized.
    joined: Linear,
    codebooks: Vec<Codebook>,
}

impl HiggsEncoder {
    /// Binds the encoder of `projector`, a file whose encoder of sounds is
    /// `reverb_spkenc`.
    pub fn bind(projector: &Projector) -> Result<HiggsEncoder> {
        let kind = projector.settings(Kind::Sound);
        if kind.map(|settings| settings.projector.as_str()) != Some("reverb_spkenc") {
            return Err(Error::invalid(
                "this file has no encoder of speakers to clone a voice with",
            ));
        }
        let acoustic = Acoustic::bind(projector)?;
        let hubert = Hubert::bind(projector)?;
        let semantic = Semantic::bind(projector, hubert.vit.width)?;
        let read = acoustic.output.outputs() + hubert.vit.width;
        let [_, width] = projector.shape("a.fc.weight")?;
        let file = projector.gguf();
        let mut codebooks = Vec::new();
        while file
            .tensor(&format!("a.rvq.{}.codebook", codebooks.len()))
            .is_some()
        {
            let name = |part: &str| format!("a.rvq.{}.{part}", codebooks.len());
            let [few, count] = projector.shape(&name("codebook"))?;
            let entries = vit::matrix_of(projector, &name("codebook"), count)?;
            let rows = vit::matrix_of(projector, &name("out"), count)?;
            let first = codebooks.first().map(|book: &Codebook| book.entries.rows);
            if rows.matrix.cols != width || few == 0 || first.is_some_and(|first| first != count) {
                return Err(Error::format("the codec's codebooks do not fit"));
            }
            let mut entry = vec![0.0f32; few];
            let lengths = (0..count).map(|index| {
                read_row(file.mapping(), &entries.matrix, index, &mut entry);
                entry.iter().map(|value| value * value).sum()
            });
            codebooks.push(Codebook {
                into: projector.linear(&name("in"), few, width)?,
                lengths: lengths.collect(),
                entries,
                rows,
            });
        }
        if codebooks.is_empty() {
            return Err(Error::format("the codec's encoder has no codebooks"));
        }
        Ok(HiggsEncoder {
            acoustic,
            hubert,
            semantic,
            joined: projector.linear("a.fc", width, read)?,
            codebooks,
        })
    }

    /// The codes of a frame: one from each codebook.
    pub fn groups(&self) -> usize {
        self.codebooks.len()
    }

    /// How many codes each codebook has.
    pub fn entries(&self) -> usize {
        self.codebooks[0].entries.rows
    }

    /// The codes of `sound` at [`HIGGS_RATE`], a frame of
    /// [`groups`](Self::groups) codes for every 960 samples, the last one
    /// filled up with silence.
    pub fn encode(&self, projector: &Projector, sound: &[f32]) -> Result<Vec<u32>> {
        if sound.is_empty() {
            return Ok(Vec::new());
        }
        let latents = self.latents(projector, sound, PIECE)?;
        Ok(self.quantize(projector, latents))
    }

    /// The row of each frame of `sound` that is quantized. The convolutions
    /// over the sound take `piece` samples at a time.
    fn latents(&self, projector: &Projector, sound: &[f32], piece: usize) -> Result<Vec<f32>> {
        let mut whole = sound.to_vec();
        whole.resize(sound.len().next_multiple_of(HOP), 0.0);
        let sounds = self.acoustic.run(projector, &whole, piece);
        let says = self.hubert.run(projector, &whole, piece)?;
        let says = self.semantic.run(projector, &says);
        let (of_sounds, of_says) = (self.acoustic.output.outputs(), self.hubert.vit.width);
        let mut both = Vec::with_capacity(sounds.len() + says.len());
        for (sounds, says) in sounds
            .chunks_exact(of_sounds)
            .zip(says.chunks_exact(of_says))
        {
            both.extend_from_slice(sounds);
            both.extend_from_slice(says);
        }
        let cols = of_sounds + of_says;
        let mut latents = vec![0.0; both.len() / cols * self.joined.rows];
        vit::multiply(
            projector,
            &both,
            cols,
            &mut [(&self.joined, &mut latents[..])],
        );
        Ok(latents)
    }

    /// The codes of the frames whose rows are `z`, frame after frame. Each
    /// codebook takes the entry nearest to what the ones before left over.
    fn quantize(&self, projector: &Projector, mut z: Vec<f32>) -> Vec<u32> {
        let (width, groups) = (self.joined.rows, self.groups());
        let frames = z.len() / width;
        let mut codes = vec![0u32; frames * groups];
        let mut row = vec![0.0f32; width];
        for (group, book) in self.codebooks.iter().enumerate() {
            let (few, count) = (book.into.rows, book.entries.rows);
            let mut short = vec![0.0f32; frames * few];
            vit::multiply(projector, &z, width, &mut [(&book.into, &mut short)]);
            let mut products = vec![0.0f32; frames * count];
            vit::multiply(
                projector,
                &short,
                few,
                &mut [(&book.entries, &mut products)],
            );
            let frames = products.chunks_exact(count).zip(z.chunks_exact_mut(width));
            for ((products, z), codes) in frames.zip(codes.chunks_exact_mut(groups)) {
                // |z - c|^2 = |z|^2 - (2 z.c - |c|^2)
                let (mut best, mut nearest) = (0, f32::NEG_INFINITY);
                for (index, (product, length)) in products.iter().zip(&book.lengths).enumerate() {
                    let near = 2.0 * product - length;
                    if near > nearest {
                        (best, nearest) = (index, near);
                    }
                }
                codes[group] = best as u32;
                let map = projector.gguf().mapping();
                read_row(map, &book.rows.matrix, best, &mut row);
                z.iter_mut().zip(&row).for_each(|(z, row)| *z -= row);
            }
        }
        codes
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::testing::{Rng, gelu_exact};

    /// The width of the tests' HuBERT, its heads, and the width of what is
    /// quantized.
    const WIDTH: usize = 8;
    const HEADS: usize = 2;
    const JOINED: usize = 6;

    /// Adds a small encoder to `file`, whose codebooks have `entries` codes.
    pub(crate) fn tiny_encoder(file: &mut Builder, rng: &mut Rng, entries: usize) {
        file.bool("clip.has_audio_encoder", true);
        file.string("clip.audio.projector_type", "reverb_spkenc");
        for (key, value) in [
            ("projection_dim", JOINED),
            ("num_mel_bins", 1),
            ("block_count", 2),
            ("embedding_length", WIDTH),
            ("feed_forward_length", 12),
            ("attention.head_count", HEADS),
        ] {
            file.u32(&format!("clip.audio.{key}"), value as u32);
        }
        file.f32("clip.audio.attention.layer_norm_epsilon", 1e-5);
        // Weights by their dimensions, and a bias for each output.
        let mut floats = |name: &str, dims: &[usize], most: f32| {
            let dims: Vec<u64> = dims.iter().map(|&dim| dim as u64).collect();
            let count = dims.iter().product::<u64>() as usize;
            file.tensor_f32(name, &dims, &rng.floats(count, -most, most));
        };
        let mut with_bias = |name: &str, dims: &[usize], most: f32| {
            floats(&format!("{name}.weight"), dims, most);
            floats(&format!("{name}.bias"), &[dims[1]], 0.2);
        };
        with_bias("a.vae.enc.conv_in", &[1, 2, 7], 1.0);
        let channels = [2, 3, 2, 3, 2, 3];
        for (block, taps) in [16, 10, 8, 4, 6].into_iter().enumerate() {
            let (wide, next) = (channels[block], channels[block + 1]);
            let name = format!("a.vae.enc.blk.{block}");
            for unit in 0..3 {
                with_bias(&format!("{name}.res.{unit}.conv1"), &[wide, wide, 7], 0.3);
                with_bias(&format!("{name}.res.{unit}.conv2"), &[wide, wide, 1], 0.6);
            }
            with_bias(&format!("{name}.down"), &[wide, next, taps], 0.4);
        }
        with_bias("a.vae.enc.conv_out", &[3, 4, 3], 0.6);
        with_bias("a.hub.fp.proj", &[3, WIDTH], 0.8);
        for block in 0..2 {
            let name = |part: &str| format!("a.blk.{block}.{part}");
            for part in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                with_bias(&name(part), &[WIDTH, WIDTH], 0.6);
            }
            with_bias(&name("ffn_up"), &[WIDTH, 12], 0.5);
            with_bias(&name("ffn_down"), &[12, WIDTH], 0.5);
        }
        for block in 0..2 {
            with_bias(&format!("a.sem.blk.{block}.conv"), &[WIDTH, WIDTH, 3], 0.3);
        }
        with_bias("a.fc", &[4 + WIDTH, JOINED], 0.5);
        for book in 0..8 {
            with_bias(&format!("a.rvq.{book}.in"), &[JOINED, 4], 0.6);
        }
        for (block, wide) in channels.into_iter().enumerate() {
            let blocks = (0..3)
                .flat_map(|unit| [1, 2].map(|part| format!("blk.{block}.res.{unit}.snake{part}")))
                .chain([format!("blk.{block}.snake")]);
            let names: Vec<String> = match block {
                5 => vec!["post_snake".to_string()],
                _ => blocks.collect(),
            };
            for name in names {
                floats(&format!("a.vae.enc.{name}.alpha"), &[wide], 2.0);
                floats(&format!("a.vae.enc.{name}.beta"), &[wide], 0.5);
            }
        }
        floats("a.hub.resample.weight", &[1, 2, 23], 0.3);
        for (index, taps) in [10, 3, 3, 3, 3, 2, 2].into_iter().enumerate() {
            let reads = if index == 0 { 1 } else { 3 };
            floats(&format!("a.hub.fe.{index}.weight"), &[reads, 3, taps], 0.8);
        }
        floats("a.hub.pos_conv.weight", &[4, 4, 2, 6], 0.3);
        floats("a.hub.pos_conv.bias", &[WIDTH], 0.2);
        let norms = [
            ("a.hub.fe.0.norm", 3),
            ("a.hub.fp.norm", 3),
            ("a.hub.norm", WIDTH),
            ("a.blk.0.ln1", WIDTH),
            ("a.blk.0.ln2", WIDTH),
            ("a.blk.1.ln1", WIDTH),
            ("a.blk.1.ln2", WIDTH),
        ];
        for (name, width) in norms {
            floats(&format!("{name}.weight"), &[width], 1.5);
            floats(&format!("{name}.bias"), &[width], 0.3);
        }
        floats("a.sem.conv_in.weight", &[WIDTH, WIDTH, 3], 0.4);
        for unit in ["0.res.0", "0.res.1", "1.res.0", "1.res.1"] {
            let name = format!("a.sem.blk.{unit}");
            floats(&format!("{name}.conv1.weight"), &[WIDTH, WIDTH, 3], 0.3);
            floats(&format!("{name}.conv2.weight"), &[WIDTH, WIDTH, 1], 0.4);
        }
        for book in 0..8 {
            floats(&format!("a.rvq.{book}.codebook"), &[4, entries], 1.0);
            floats(&format!("a.rvq.{book}.out"), &[JOINED, entries], 0.6);
        }
    }

    /// Rows of channels.
    type Signal = Vec<Vec<f64>>;

    /// The encoder in doubles, from its definition, over all of a sound.
    struct Oracle<'a>(&'a Projector);

    impl Oracle<'_> {
        fn tensor(&self, name: &str) -> Vec<f64> {
            let count = self.0.gguf().tensor(name).expect(name).n_elements();
            let values = self.0.vector(name, count).unwrap();
            values.into_iter().map(f64::from).collect()
        }

        fn bias(&self, name: &str, outputs: usize) -> Vec<f64> {
            let name = format!("{name}.bias");
            match self.0.gguf().tensor(&name) {
                Some(_) => self.tensor(&name),
                None => vec![0.0; outputs],
            }
        }

        /// PyTorch's `Conv1d` with zeros before and after, of weights by tap,
        /// output and input.
        fn conv(
            &self,
            name: &str,
            x: &Signal,
            (stride, dilation): (usize, usize),
            (before, after): (usize, usize),
        ) -> Signal {
            let shape = self.0.shape(&format!("{name}.weight")).unwrap();
            let [inputs, outputs, taps]: [usize; 3] = shape;
            let weights = self.tensor(&format!("{name}.weight"));
            let bias = self.bias(name, outputs);
            let span = (taps - 1) * dilation + 1;
            let rows = (before + x.len() + after - span) / stride + 1;
            let value = |row: usize, output: usize| {
                let mut sum = bias[output];
                for tap in 0..taps {
                    let at = (row * stride + tap * dilation).checked_sub(before);
                    if let Some(x) = at.and_then(|at| x.get(at)) {
                        let weights = &weights[(tap * outputs + output) * inputs..];
                        sum += x.iter().zip(weights).map(|(x, w)| x * w).sum::<f64>();
                    }
                }
                sum
            };
            (0..rows)
                .map(|row| (0..outputs).map(|output| value(row, output)).collect())
                .collect()
        }

        /// The same, of an odd number of taps, for a signal that keeps its
        /// length.
        fn same(&self, name: &str, x: &Signal, dilation: usize) -> Signal {
            let [_, _, taps] = self.0.shape(&format!("{name}.weight")).unwrap();
            let half = (taps - 1) / 2 * dilation;
            self.conv(name, x, (1, dilation), (half, half))
        }

        fn linear(&self, name: &str, x: &Signal) -> Signal {
            let [inputs, outputs] = self.0.shape(&format!("{name}.weight")).unwrap();
            let weights = self.tensor(&format!("{name}.weight"));
            let bias = self.bias(name, outputs);
            let row = |x: &Vec<f64>| {
                let of = |(weights, bias): (&[f64], &f64)| {
                    bias + x.iter().zip(weights).map(|(x, w)| x * w).sum::<f64>()
                };
                weights.chunks(inputs).zip(&bias).map(of).collect()
            };
            x.iter().map(row).collect()
        }

        fn snake(&self, name: &str, x: &Signal) -> Signal {
            let alpha = self.tensor(&format!("a.vae.enc.{name}.alpha"));
            let beta = self.tensor(&format!("a.vae.enc.{name}.beta"));
            let of = |(x, (a, b)): (&f64, (&f64, &f64))| x + b * (a * x).sin().powi(2);
            x.iter()
                .map(|x| x.iter().zip(alpha.iter().zip(&beta)).map(of).collect())
                .collect()
        }

        /// The norm `name` of each of `lines`, less its mean and over its
        /// deviation, with gains and biases by `index` of a line and a place.
        fn norm(&self, name: &str, lines: &Signal, by_line: bool) -> Signal {
            let gain = self.tensor(&format!("{name}.weight"));
            let bias = self.tensor(&format!("{name}.bias"));
            let of = |(line, x): (usize, &Vec<f64>)| {
                let n = x.len() as f64;
                let mean = x.iter().sum::<f64>() / n;
                let spread = x.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
                let scale = 1.0 / (spread + 1e-5).sqrt();
                let at = |(place, x): (usize, &f64)| {
                    let index = if by_line { line } else { place };
                    (x - mean) * scale * gain[index] + bias[index]
                };
                x.iter().enumerate().map(at).collect()
            };
            lines.iter().enumerate().map(of).collect()
        }

        fn acoustic(&self, sound: &Signal) -> Signal {
            let mut x = self.same("a.vae.enc.conv_in", sound, 1);
            for block in 0..5 {
                for (unit, dilation) in [1, 3, 9].into_iter().enumerate() {
                    let name = |part: &str| format!("blk.{block}.res.{unit}.{part}");
                    let full = |part: &str| format!("a.vae.enc.{}", name(part));
                    let mut h = self.snake(&name("snake1"), &x);
                    h = self.same(&full("conv1"), &h, dilation);
                    h = self.snake(&name("snake2"), &h);
                    h = self.same(&full("conv2"), &h, 1);
                    x = sum(&x, &h);
                }
                x = self.snake(&format!("blk.{block}.snake"), &x);
                let stride = [8, 5, 4, 2, 3][block];
                let half = [4, 3, 2, 1, 2][block];
                let name = format!("a.vae.enc.blk.{block}.down");
                x = self.conv(&name, &x, (stride, 1), (half, half));
            }
            self.same("a.vae.enc.conv_out", &self.snake("post_snake", &x), 1)
        }

        fn hubert(&self, sound: &Signal) -> Signal {
            let slow = self.conv("a.hub.resample", sound, (3, 1), (10, 13));
            let slow = slow.into_iter().flatten().map(|x| vec![x]);
            let slow: Signal = slow.take(sound.len() / 3 * 2).collect();
            let mut x = self.conv("a.hub.fe.0", &slow, (5, 1), (160, 160));
            x = turned(&self.norm("a.hub.fe.0.norm", &turned(&x), true));
            x = each(&x, gelu_exact);
            for index in 1..7 {
                let name = format!("a.hub.fe.{index}");
                x = each(&self.conv(&name, &x, (2, 1), (0, 0)), gelu_exact);
            }
            x = self.linear("a.hub.fp.proj", &self.norm("a.hub.fp.norm", &x, false));

            // Six taps in two groups of four channels, three rows back.
            let weights = self.tensor("a.hub.pos_conv.weight");
            let bias = self.tensor("a.hub.pos_conv.bias");
            let place = |row: usize, output: usize| {
                let (group, output_in) = (output / 4, output % 4);
                let mut sum = bias[output];
                for tap in 0..6 {
                    let Some(x) = (row + tap).checked_sub(3).and_then(|at| x.get(at)) else {
                        continue;
                    };
                    for input in 0..4 {
                        let at = ((tap * 2 + group) * 4 + output_in) * 4 + input;
                        sum += weights[at] * x[group * 4 + input];
                    }
                }
                gelu_exact(sum)
            };
            let places: Signal = (0..x.len())
                .map(|row| (0..WIDTH).map(|output| place(row, output)).collect())
                .collect();
            x = self.norm("a.hub.norm", &sum(&x, &places), false);

            let mut all = x.clone();
            for block in 0..2 {
                let name = |part: &str| format!("a.blk.{block}.{part}");
                let [q, k, v] = ["attn_q", "attn_k", "attn_v"].map(|p| self.linear(&name(p), &x));
                let head = WIDTH / HEADS;
                let attend = |row: usize| -> Vec<f64> {
                    let of_head = |at: usize| {
                        let span = at * head..(at + 1) * head;
                        let score = |k: &Vec<f64>| {
                            let pairs = q[row][span.clone()].iter().zip(&k[span.clone()]);
                            (pairs.map(|(q, k)| q * k).sum::<f64>() / (head as f64).sqrt()).exp()
                        };
                        let scores: Vec<f64> = k.iter().map(score).collect();
                        let total: f64 = scores.iter().sum();
                        let mut out = vec![0.0; head];
                        for (v, score) in v.iter().zip(&scores) {
                            for (out, v) in out.iter_mut().zip(&v[span.clone()]) {
                                *out += v * score / total;
                            }
                        }
                        out
                    };
                    (0..HEADS).flat_map(of_head).collect()
                };
                let attended: Signal = (0..x.len()).map(attend).collect();
                let attended = self.linear(&name("attn_out"), &attended);
                x = self.norm(&name("ln1"), &sum(&x, &attended), false);
                let wide = each(&self.linear(&name("ffn_up"), &x), gelu_exact);
                let made = self.linear(&name("ffn_down"), &wide);
                x = self.norm(&name("ln2"), &sum(&x, &made), false);
                all = sum(&all, &x);
            }
            let mean = each(&all, |x| x / 3.0);
            mean.into_iter().step_by(2).collect()
        }

        fn latents(&self, sound: &[f32]) -> Signal {
            let sound: Signal = sound.iter().map(|&x| vec![f64::from(x)]).collect();
            let elu = |x: f64| if x < 0.0 { x.exp() - 1.0 } else { x };
            let mut x = self.same("a.sem.conv_in", &self.hubert(&sound), 1);
            for block in 0..2 {
                for unit in 0..2 {
                    let name = |part: &str| format!("a.sem.blk.{block}.res.{unit}.{part}");
                    let h = self.same(&name("conv1"), &each(&x, elu), 1);
                    let h = self.same(&name("conv2"), &each(&h, elu), 1);
                    x = sum(&x, &h);
                }
                x = self.same(&format!("a.sem.blk.{block}.conv"), &x, 1);
            }
            let both = self.acoustic(&sound).into_iter().zip(x);
            let both = both.map(|(sounds, says)| [sounds, says].concat()).collect();
            self.linear("a.fc", &both)
        }

        fn codes(&self, mut z: Signal, entries: usize) -> Vec<u32> {
            let mut codes = vec![Vec::new(); z.len()];
            for book in 0..8 {
                let name = |part: &str| format!("a.rvq.{book}.{part}");
                let short = self.linear(&name("in"), &z);
                let (codebook, out) = (self.tensor(&name("codebook")), self.tensor(&name("out")));
                for ((z, short), codes) in z.iter_mut().zip(&short).zip(&mut codes) {
                    let far = |entry: usize| {
                        let entry = &codebook[entry * 4..][..4];
                        let pairs = entry.iter().zip(short);
                        pairs.map(|(a, b)| (a - b).powi(2)).sum::<f64>()
                    };
                    let nearest = (0..entries).min_by(|&a, &b| far(a).total_cmp(&far(b)));
                    let nearest = nearest.unwrap();
                    let row = &out[nearest * JOINED..][..JOINED];
                    z.iter_mut().zip(row).for_each(|(z, row)| *z -= row);
                    codes.push(nearest as u32);
                }
            }
            codes.concat()
        }
    }

    fn sum(a: &Signal, b: &Signal) -> Signal {
        assert_eq!(a.len(), b.len());
        let row = |(a, b): (&Vec<f64>, &Vec<f64>)| a.iter().zip(b).map(|(a, b)| a + b).collect();
        a.iter().zip(b).map(row).collect()
    }

    fn each(x: &Signal, f: impl Fn(f64) -> f64) -> Signal {
        x.iter()
            .map(|row| row.iter().map(|&x| f(x)).collect())
            .collect()
    }

    /// Channels of rows for rows of channels.
    fn turned(x: &Signal) -> Signal {
        let channel = |at: usize| x.iter().map(|row| row[at]).collect();
        (0..x[0].len()).map(channel).collect()
    }

    #[test]
    fn codes_follow_their_definition_however_the_sound_is_cut() {
        let mut file = Builder::new();
        file.string("general.architecture", "clip");
        tiny_encoder(&mut file, &mut Rng(3), 16);
        let file = Gguf::from_bytes(file.build()).unwrap();
        let projector = Projector::from_gguf(file, 3).unwrap();
        let encoder = HiggsEncoder::bind(&projector).unwrap();
        assert_eq!((encoder.groups(), encoder.entries()), (8, 16));
        let oracle = Oracle(&projector);
        for frames in [1, 3] {
            // Part of the last frame is missing, and is silence.
            let mut sound = Rng(8).floats(frames * HOP - 100, -0.7, 0.7);
            let got = encoder.encode(&projector, &sound).unwrap();
            let whole = encoder.latents(&projector, &sound, PIECE).unwrap();
            sound.resize(frames * HOP, 0.0);
            let want = oracle.latents(&sound);
            assert_eq!((want.len(), whole.len()), (frames, frames * JOINED));
            for (got, want) in whole.iter().zip(want.iter().flatten()) {
                assert!((f64::from(*got) - want).abs() < 2e-4, "{got}, not {want}");
            }
            assert_eq!(got, oracle.codes(want, 16));
            for piece in [700, 961, 1234] {
                let cut = encoder.latents(&projector, &sound, piece).unwrap();
                assert_eq!(cut.len(), whole.len());
                for (cut, whole) in cut.iter().zip(&whole) {
                    assert!((cut - whole).abs() < 1e-4, "{piece}: {cut}, not {whole}");
                }
            }
        }
        assert!(encoder.encode(&projector, &[]).unwrap().is_empty());
    }
}
