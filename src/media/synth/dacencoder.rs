//! The encoder of Fish Audio's DAC (`fish_s2_spkenc`): sound at 44.1 kHz to
//! the codes its decoder (`dac.rs`) makes sound of. Fish S2 and Drama 3 read
//! the codes of a recording as the voice to speak in. This is `DAC.encode`
//! and `DownsampleResidualVectorQuantize` of Fish Audio's code
//! (`fish_speech/models/dac`), which llama.cpp runs in
//! `tools/mtmd/models/fish-s2-spkenc.cpp`.
//!
//! ```text
//! x = conv7(sound)                          64 channels
//! x = conv(snake(units(x))), each block     2, 4, 8 and 8 rows to one
//! x = transformer(x)                        looks back over 512 rows
//! x = conv3(snake(x))
//! x = convnext(conv(x)), twice              2 rows to one: 2,048 samples each
//! z = transformer(x)                        looks back over 128 frames
//! c = the entry that points most like linear(z)
//! z = z - the entry's row                   then the next codebook's code
//! ```
//!
//! The parts are the decoder's, the other way around. Every one is causal
//! here too, so the sound goes through a few frames at a time, each step
//! keeping what it needs of those before. A minute of sound would take
//! 1.4 GB in one pass for the first block alone.

use super::super::vision::read_row;
use super::super::{Kind, Projector, vit};
use super::dac::{ConvNext, Depthwise, Snake, dims3, multiply};
use super::windowed::{Shape, Transformer, WindowState};
use crate::error::{Error, Result};
use crate::model::Linear;

/// The rate of the sound it reads.
pub const DAC_RATE: u32 = 44_100;

/// How far apart the taps of the three units of a block are.
const DILATIONS: [usize; 3] = [1, 3, 9];

/// The layers of the encoder's transformer. The rest of the file's are the
/// quantizer's.
const ENCODER_LAYERS: usize = 4;

/// What the file does not say about the two transformers: how many rows each
/// looks back over, and what they have in common.
const ENCODER: Shape = Shape {
    heads: 16,
    window: 512,
    rope_base: 10_000.0,
    eps: 1e-5,
};
const QUANTIZER: Shape = Shape {
    window: 128,
    ..ENCODER
};

/// The frames that go through at once, about half a second of sound.
const CHUNK_FRAMES: usize = 12;

/// A causal convolution that makes one row of each `stride`. The file keeps
/// its taps in groups of `stride`, and for each group a matrix from its rows,
/// side by side, to the outputs: `[stride * inputs, outputs, groups]`. So the
/// convolution is a sum of matrix products over shifted rows.
struct Strided {
    /// The map of each group, the farthest back first, which has the bias.
    groups: Vec<Linear>,
    /// The groups of rows between two groups of taps.
    dilation: usize,
}

/// A residual unit of a block, as in the decoder.
struct Unit {
    snake1: Snake,
    conv1: Strided,
    snake2: Snake,
    conv2: Strided,
}

/// A block: three units, SnakeBeta, and a convolution with a stride.
struct Block {
    units: Vec<Unit>,
    snake: Snake,
    down: Strided,
}

/// A codebook of the quantizer.
struct Codebook {
    /// The map of a frame to the few channels the entries are compared in.
    into: Linear,
    /// The entries there, each made a unit.
    entries: Linear,
    /// What each entry stands for, which is taken from the frame: the
    /// decoder's row of it.
    rows: Linear,
}

/// The encoder, bound to the tensors of a file.
pub struct DacEncoder {
    entry: Strided,
    blocks: Vec<Block>,
    transformer: Transformer,
    post_snake: Snake,
    post_conv: Strided,
    downs: Vec<(Strided, ConvNext)>,
    pre: Transformer,
    codebooks: Vec<Codebook>,
}

/// What the encoder keeps between chunks: the last rows each convolution
/// read, and what its transformers have seen.
struct State {
    contexts: Vec<Vec<f32>>,
    transformer: WindowState,
    pre: WindowState,
}

impl DacEncoder {
    /// Binds the encoder of `projector`, a file whose encoder of sounds is
    /// `fish_s2_spkenc`.
    pub fn bind(projector: &Projector) -> Result<DacEncoder> {
        let kind = projector.settings(Kind::Sound);
        if kind.map(|settings| settings.projector.as_str()) != Some("fish_s2_spkenc") {
            return Err(Error::invalid(
                "this file has no encoder of speakers to clone a voice with",
            ));
        }
        DacEncoder::bind_shaped(projector, ENCODER_LAYERS, ENCODER, QUANTIZER)
    }

    /// [`bind`](Self::bind) with constants of their own for tests, which make
    /// them small.
    fn bind_shaped(
        projector: &Projector,
        encoder_layers: usize,
        encoder: Shape,
        quantizer: Shape,
    ) -> Result<DacEncoder> {
        let file = projector.gguf();
        let count = |name: &dyn Fn(usize) -> String| {
            (0..)
                .take_while(|&i| file.tensor(&name(i)).is_some())
                .count()
        };
        let blocks = (0..count(&|i| format!("a.codec.enc.blk.{i}.conv.weight")))
            .map(|i| Block::bind(projector, &format!("a.codec.enc.blk.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let layers = count(&|i| format!("a.blk.{i}.ln1.weight"));
        if blocks.is_empty() || layers <= encoder_layers {
            return Err(Error::format("the codec's encoder has too few blocks"));
        }
        let downs = (0..count(&|i| format!("a.codec.down.blk.{i}.conv.weight")))
            .map(|i| {
                let name = format!("a.codec.down.blk.{i}");
                let conv = Strided::bind(projector, &format!("{name}.conv"), 1)?;
                let next = depthwise(projector, &format!("{name}.dwconv"))?;
                let next = ConvNext::bind(projector, &name, conv.outputs(), next)?;
                next.check(conv.outputs())?;
                Ok((conv, next))
            })
            .collect::<Result<Vec<_>>>()?;
        let bound = DacEncoder {
            entry: Strided::bind(projector, "a.codec.enc.entry", 1)?,
            blocks,
            transformer: Transformer::bind(
                projector,
                "a.blk",
                0..encoder_layers,
                "a.post_ln.weight",
                encoder,
            )?,
            post_snake: Snake::bind(projector, "a.codec.enc.post_snake")?,
            post_conv: Strided::bind(projector, "a.codec.enc.post_conv", 1)?,
            downs,
            pre: Transformer::bind(
                projector,
                "a.blk",
                encoder_layers..layers,
                "a.codec.pre_norm.weight",
                quantizer,
            )?,
            codebooks: Codebook::bind_all(projector)?,
        };
        bound.check_widths()?;
        Ok(bound)
    }

    /// Checks that each step reads whole groups of the rows that the one
    /// before makes, so that a broken file is an error and not a wrong index.
    fn check_widths(&self) -> Result<()> {
        let mut channels = 1;
        let mut step = |conv: &Strided| -> Result<usize> {
            if conv.cols() % channels != 0 {
                return Err(Error::format(format!(
                    "a convolution of the codec's encoder does not read {channels} channels"
                )));
            }
            channels = conv.outputs();
            Ok(channels)
        };
        let mut fits = step(&self.entry).map(|_| true)?;
        for block in &self.blocks {
            for unit in &block.units {
                let before = unit.snake1.channels();
                fits &= unit.conv1.cols() == before && step(&unit.conv1)? == before;
                fits &= unit.snake2.channels() == before && unit.conv2.cols() == before;
                fits &= step(&unit.conv2)? == before && block.snake.channels() == before;
            }
            step(&block.down)?;
        }
        let width = self.post_snake.channels();
        fits &= self.transformer.width() == width && self.post_conv.cols() == width;
        fits &= self.blocks.last().map(|block| block.down.outputs()) == Some(width);
        step(&self.post_conv)?;
        for (conv, _) in &self.downs {
            step(conv)?;
        }
        fits &= self.pre.width() == channels;
        fits &= self
            .codebooks
            .iter()
            .all(|book| book.into.matrix.cols == channels && book.rows.matrix.cols == channels);
        match fits {
            true => Ok(()),
            false => Err(Error::format("the codec's encoder does not fit together")),
        }
    }

    /// The codes of a frame: one from each codebook.
    pub fn groups(&self) -> usize {
        self.codebooks.len()
    }

    /// The samples of sound in a frame: the product of the strides.
    pub fn samples_per_frame(&self) -> usize {
        let mut channels = self.entry.outputs();
        let mut samples = self.entry.cols();
        let downs = self.blocks.iter().map(|block| &block.down);
        for conv in downs.chain(self.downs.iter().map(|(conv, _)| conv)) {
            samples *= conv.cols() / channels;
            channels = conv.outputs();
        }
        samples
    }

    /// The codes of `samples` at [`DAC_RATE`], a frame of
    /// [`groups`](Self::groups) codes for each
    /// [`samples_per_frame`](Self::samples_per_frame), the last frame filled
    /// up with silence.
    pub fn encode(&self, projector: &Projector, samples: &[f32]) -> Vec<u32> {
        self.encode_by(projector, samples, CHUNK_FRAMES)
    }

    /// [`encode`](Self::encode), `frames` frames at a time.
    fn encode_by(&self, projector: &Projector, samples: &[f32], frames: usize) -> Vec<u32> {
        let frame = self.samples_per_frame();
        let mut state = self.state();
        let mut codes = Vec::with_capacity(samples.len().div_ceil(frame) * self.groups());
        for chunk in samples.chunks(frames * frame) {
            let mut chunk = chunk.to_vec();
            chunk.resize(chunk.len().next_multiple_of(frame), 0.0);
            let latents = self.latents(projector, &mut state, &chunk);
            codes.extend(self.quantize(projector, latents));
        }
        codes
    }

    /// The state before any sound: zeros before each convolution's first
    /// row, as the model pads.
    fn state(&self) -> State {
        let mut contexts = vec![self.entry.context()];
        for block in &self.blocks {
            for unit in &block.units {
                contexts.push(unit.conv1.context());
                contexts.push(unit.conv2.context());
            }
            contexts.push(block.down.context());
        }
        contexts.push(self.post_conv.context());
        for (conv, next) in &self.downs {
            contexts.push(conv.context());
            contexts.push(next.context());
        }
        State {
            contexts,
            transformer: self.transformer.state(),
            pre: self.pre.state(),
        }
    }

    /// The rows the quantizer reads, one for each frame of `samples`.
    fn latents(&self, projector: &Projector, state: &mut State, samples: &[f32]) -> Vec<f32> {
        let mut contexts = state.contexts.iter_mut();
        let mut next = || contexts.next().expect("a context for each convolution");
        let mut x = self.entry.run(projector, next(), samples);
        for block in &self.blocks {
            for unit in &block.units {
                let mut h = x.clone();
                unit.snake1.apply(projector, &mut h);
                h = unit.conv1.run(projector, next(), &h);
                unit.snake2.apply(projector, &mut h);
                h = unit.conv2.run(projector, next(), &h);
                vit::add(&mut x, &h);
            }
            block.snake.apply(projector, &mut x);
            x = block.down.run(projector, next(), &x);
        }
        x = self.transformer.run(projector, &mut state.transformer, x);
        self.post_snake.apply(projector, &mut x);
        x = self.post_conv.run(projector, next(), &x);
        for (conv, convnext) in &self.downs {
            x = conv.run(projector, next(), &x);
            x = convnext.run(projector, next(), x);
        }
        self.pre.run(projector, &mut state.pre, x)
    }

    /// The codes of the frames whose rows are `z`, frame after frame. Each
    /// codebook takes the entry nearest to what the ones before left over.
    fn quantize(&self, projector: &Projector, mut z: Vec<f32>) -> Vec<u32> {
        let width = self.pre.width();
        let frames = z.len() / width;
        let groups = self.groups();
        let map = projector.gguf().mapping();
        let mut codes = vec![0u32; frames * groups];
        let mut row = vec![0.0f32; width];
        for (group, book) in self.codebooks.iter().enumerate() {
            // The model makes both sides units and takes the nearest. That is
            // the entry whose product with the frame is the largest, however
            // long the frame's row is.
            let short = multiply(projector, &z, &book.into);
            let scores = multiply(projector, &short, &book.entries);
            let rows = scores.chunks_exact(book.entries.rows);
            for ((scores, z), codes) in rows
                .zip(z.chunks_exact_mut(width))
                .zip(codes.chunks_exact_mut(groups))
            {
                let mut best = 0;
                for (entry, &score) in scores.iter().enumerate() {
                    if score > scores[best] {
                        best = entry;
                    }
                }
                codes[group] = best as u32;
                read_row(map, &book.rows.matrix, book.rows.first_row + best, &mut row);
                z.iter_mut().zip(&row).for_each(|(z, r)| *z -= r);
            }
        }
        codes
    }
}

impl Strided {
    /// Binds the convolution `{name}.weight` and `{name}.bias`.
    fn bind(projector: &Projector, name: &str, dilation: usize) -> Result<Strided> {
        let weight = format!("{name}.weight");
        let [_, outputs, count] = dims3(projector, &weight)?;
        let bias = projector.vector(&format!("{name}.bias"), outputs)?;
        let stacked = vit::matrix_of(projector, &weight, outputs * count)?;
        let mut groups: Vec<Linear> = (0..count)
            .map(|group| stacked.part(group * outputs, outputs))
            .collect();
        groups[0].bias = Some(bias);
        Ok(Strided { groups, dilation })
    }

    /// The channels it makes.
    fn outputs(&self) -> usize {
        self.groups[0].rows
    }

    /// The floats of a group of rows: the stride times the channels.
    fn cols(&self) -> usize {
        self.groups[0].matrix.cols
    }

    /// Its state before any rows: zeros for all the taps but the last group.
    fn context(&self) -> Vec<f32> {
        vec![0.0; (self.groups.len() - 1) * self.dilation * self.cols()]
    }

    /// The convolution of the rows of `x`, whole groups of them, after those
    /// of `context`, which then become the last rows of the two.
    fn run(&self, projector: &Projector, context: &mut Vec<f32>, x: &[f32]) -> Vec<f32> {
        let cols = self.cols();
        debug_assert_eq!(x.len() % cols, 0);
        let mut joined = std::mem::take(context);
        joined.extend_from_slice(x);
        let mut out = multiply(projector, &joined[..x.len()], &self.groups[0]);
        for (group, map) in self.groups.iter().enumerate().skip(1) {
            let from = group * self.dilation * cols;
            let part = multiply(projector, &joined[from..from + x.len()], map);
            vit::add(&mut out, &part);
        }
        joined.drain(..x.len());
        *context = joined;
        out
    }
}

impl Block {
    /// Binds the block whose tensors are under `name`.
    fn bind(projector: &Projector, name: &str) -> Result<Block> {
        let unit = |(j, &dilation): (usize, &usize)| {
            let part = |what: &str| format!("{name}.res.{j}.{what}");
            Ok(Unit {
                snake1: Snake::bind(projector, &part("act1"))?,
                conv1: Strided::bind(projector, &part("conv1"), dilation)?,
                snake2: Snake::bind(projector, &part("act2"))?,
                conv2: Strided::bind(projector, &part("conv2"), 1)?,
            })
        };
        Ok(Block {
            units: DILATIONS
                .iter()
                .enumerate()
                .map(unit)
                .collect::<Result<_>>()?,
            snake: Snake::bind(projector, &format!("{name}.snake"))?,
            down: Strided::bind(projector, &format!("{name}.conv"), 1)?,
        })
    }
}

impl Codebook {
    /// Binds the codebooks: the first, whose entries are the semantic codes,
    /// and then those that share stacks of tensors.
    fn bind_all(projector: &Projector) -> Result<Vec<Codebook>> {
        let bind = |part: &str| -> Result<Vec<Codebook>> {
            let into = format!("a.codec.vq.{part}.in_proj");
            let entries = format!("a.codec.vq.{part}.codebook.weight");
            let rows = format!("a.gen.wav.quant.{part}.codebook.weight");
            let [_, dim, count] = dims3(projector, &format!("{into}.weight"))?;
            let [entry_dim, size, books] = dims3(projector, &entries)?;
            let [_, row_size, row_books] = dims3(projector, &rows)?;
            if entry_dim != dim || books != count || (row_size, row_books) != (size, books) {
                return Err(Error::format("the codec's codebooks do not fit together"));
            }
            let bias = projector.vector(&format!("{into}.bias"), dim * count)?;
            let mut maps = vit::matrix_of(projector, &format!("{into}.weight"), dim * count)?;
            maps.bias = Some(bias);
            let entries = vit::matrix_of(projector, &entries, size * count)?;
            let rows = vit::matrix_of(projector, &rows, size * count)?;
            Ok((0..count)
                .map(|book| Codebook {
                    into: maps.part(book * dim, dim),
                    entries: entries.part(book * size, size),
                    rows: rows.part(book * size, size),
                })
                .collect())
        };
        let mut books = bind("first")?;
        books.extend(bind("rest")?);
        Ok(books)
    }
}

/// The depthwise convolution `{name}.weight`, which the encoder's files keep
/// as `[channels, taps]`, a row for each tap.
fn depthwise(projector: &Projector, name: &str) -> Result<Depthwise> {
    let weight = format!("{name}.weight");
    let [channels, taps, one] = dims3(projector, &weight)?;
    if one != 1 {
        return Err(Error::format(format!("{weight} is not depthwise")));
    }
    let stored = projector.vector(&weight, channels * taps)?;
    let turned = (0..channels).flat_map(|c| (0..taps).map(move |tap| (c, tap)));
    let turned = turned.map(|(c, tap)| stored[tap * channels + c]).collect();
    let bias = projector.vector(&format!("{name}.bias"), channels)?;
    Ok(Depthwise::new(turned, bias, taps))
}

#[cfg(test)]
mod tests {
    use super::super::dac::DacFamily;
    use super::super::dac::tests::{FIRST, REST, SHAPE, tensor, tiny_with};
    use super::*;
    use crate::gguf::testing::Builder;
    use crate::tensor::TensorType;
    use crate::testing::{Rng, type_id};

    /// Writes a tiny encoder beside the tiny decoder of `dac.rs`'s tests: 3
    /// channels, 4 at half the rate and 8 at a third of that, a layer of
    /// transformer, two rows to one, and two layers more. 12 samples a frame,
    /// and codebooks compared in 2 channels.
    fn tiny(seed: u64) -> Projector {
        tiny_with(DacFamily::Fish, seed, |file| write(file, seed))
    }

    fn write(file: &mut Builder, seed: u64) {
        let mut rng = Rng(seed ^ 0x51);
        let mut put = |name: &str, dims: &[usize], low: f32, high: f32| {
            let data = rng.floats(dims.iter().product(), low, high);
            let data = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
            file.tensor(name, &dims, type_id(TensorType::F32), data);
        };
        let mut conv = |name: &str, cols: usize, outputs: usize, groups: usize| {
            put(
                &format!("{name}.weight"),
                &[cols, outputs, groups],
                -0.4,
                0.4,
            );
            put(&format!("{name}.bias"), &[outputs], -0.1, 0.1);
        };
        conv("a.codec.enc.entry", 1, 3, 7);
        conv("a.codec.enc.post_conv", 8, 8, 3);
        conv("a.codec.down.blk.0.conv", 2 * 8, 8, 1);
        for (i, (from, to, stride)) in [(3, 4, 2), (4, 8, 3)].into_iter().enumerate() {
            conv(&format!("a.codec.enc.blk.{i}.conv"), stride * from, to, 2);
            for j in 0..3 {
                conv(&format!("a.codec.enc.blk.{i}.res.{j}.conv1"), from, from, 7);
                conv(&format!("a.codec.enc.blk.{i}.res.{j}.conv2"), from, from, 1);
            }
        }
        let mut snake = |name: &str, channels: usize| {
            put(&format!("{name}.alpha"), &[channels], 0.5, 1.5);
            put(&format!("{name}.beta"), &[channels], 0.5, 1.5);
        };
        snake("a.codec.enc.post_snake", 8);
        for (i, from) in [3, 4].into_iter().enumerate() {
            snake(&format!("a.codec.enc.blk.{i}.snake"), from);
            for j in 0..3 {
                snake(&format!("a.codec.enc.blk.{i}.res.{j}.act1"), from);
                snake(&format!("a.codec.enc.blk.{i}.res.{j}.act2"), from);
            }
        }
        for i in 0..3 {
            let name = |part: &str| format!("a.blk.{i}.{part}.weight");
            for map in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                put(&name(map), &[8, 8], -0.6, 0.6);
            }
            put(&name("ffn_gate"), &[8, 6], -0.6, 0.6);
            put(&name("ffn_up"), &[8, 6], -0.6, 0.6);
            put(&name("ffn_down"), &[6, 8], -0.6, 0.6);
            for gain in ["ln1", "ls1", "ln2", "ls2"] {
                put(&name(gain), &[8], 0.3, 1.2);
            }
        }
        put("a.post_ln.weight", &[8], 0.7, 1.3);
        put("a.codec.pre_norm.weight", &[8], 0.7, 1.3);
        let down = |part: &str| format!("a.codec.down.blk.0.{part}");
        put(&down("dwconv.weight"), &[8, 7], -0.4, 0.4);
        put(&down("dwconv.bias"), &[8], -0.1, 0.1);
        put(&down("norm.weight"), &[8], 0.7, 1.3);
        put(&down("norm.bias"), &[8], -0.1, 0.1);
        put(&down("pw1.weight"), &[8, 16], -0.5, 0.5);
        put(&down("pw1.bias"), &[16], -0.1, 0.1);
        put(&down("pw2.weight"), &[16, 8], -0.5, 0.5);
        put(&down("pw2.bias"), &[8], -0.1, 0.1);
        put(&down("gamma"), &[8], 0.2, 0.6);
        put("a.codec.vq.first.in_proj.weight", &[8, 2], -1.0, 1.0);
        put("a.codec.vq.first.in_proj.bias", &[2], -0.1, 0.1);
        put("a.codec.vq.first.codebook.weight", &[2, FIRST], -1.0, 1.0);
        put("a.codec.vq.rest.in_proj.weight", &[8, 2, 2], -1.0, 1.0);
        put("a.codec.vq.rest.in_proj.bias", &[2, 2], -0.1, 0.1);
        put("a.codec.vq.rest.codebook.weight", &[2, REST, 2], -1.0, 1.0);
    }

    fn bind(projector: &Projector) -> Result<DacEncoder> {
        DacEncoder::bind_shaped(projector, 1, Shape { window: 5, ..SHAPE }, SHAPE)
    }

    #[test]
    fn sound_a_few_frames_at_a_time_gives_the_same_codes() {
        let projector = tiny(7);
        let encoder = bind(&projector).unwrap();
        assert_eq!(encoder.samples_per_frame(), 12);
        assert_eq!(encoder.groups(), 3);
        // Ten frames and a bit: the last is filled up with silence.
        let samples = Rng(3).floats(125, -1.0, 1.0);
        let whole = encoder.encode_by(&projector, &samples, 100);
        assert_eq!(whole.len(), 11 * 3);
        for frames in [1, 2, 3, 7] {
            assert_eq!(encoder.encode_by(&projector, &samples, frames), whole);
        }
        // Different sounds have different codes, and all are in their tables.
        assert!(whole.chunks(3).any(|frame| frame != &whole[..3]));
        for frame in whole.chunks(3) {
            assert!((frame[0] as usize) < FIRST);
            assert!(frame[1..].iter().all(|&code| (code as usize) < REST));
        }
    }

    #[test]
    fn a_strided_convolution_is_pytorchs() {
        // Three rows of four channels to one row of eight, two groups of
        // taps: a kernel of six and a stride of three, zeros before the start.
        let projector = tiny(11);
        let name = "a.codec.enc.blk.1.conv";
        let conv = Strided::bind(&projector, name, 1).unwrap();
        let x = Rng(5).floats(9 * 4, -1.0, 1.0);
        let got = conv.run(&projector, &mut conv.context(), &x);
        let weight = tensor(projector.gguf(), &format!("{name}.weight"));
        let bias = tensor(projector.gguf(), &format!("{name}.bias"));
        assert_eq!(got.len(), 3 * 8);
        for (row, got) in got.chunks(8).enumerate() {
            for (output, &got) in got.iter().enumerate() {
                let mut sum = bias[output];
                for tap in 0..6 {
                    let Some(from) = (row * 3 + tap).checked_sub(3) else {
                        continue;
                    };
                    let (group, inside) = (tap / 3, tap % 3);
                    for channel in 0..4 {
                        let at = (group * 8 + output) * 12 + inside * 4 + channel;
                        sum += weight[at] * f64::from(x[from * 4 + channel]);
                    }
                }
                assert!((f64::from(got) - sum).abs() < 1e-5, "{got}, not {sum}");
            }
        }
    }

    #[test]
    fn files_without_an_encoder_are_refused() {
        let projector = tiny_with(DacFamily::Fish, 1, |_| {});
        assert!(bind(&projector).is_err());
        // The right tensors under another kind of file.
        assert!(DacEncoder::bind(&tiny(1)).is_err());
    }
}
