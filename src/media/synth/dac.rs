//! The decoder that turns the codes of Qwen3-TTS, Fish Audio S2 and Drama 3
//! into a wave: llama.cpp's `code2wav` (`tools/mtmd/models/qwen3tts-gen.cpp`).
//!
//! A frame holds a code of each codebook of a residual quantizer. Their rows
//! are summed, and the sum goes through causal steps, most of which make
//! more rows than they read:
//!
//! ```text
//! x = sum of each codebook's row of its code      a row a frame
//! x = conv3(x)                                    Qwen3-TTS only
//! x = transformer(x)                              each frame attends to the
//!                                                 last ones, its own too
//! x = convnext(upsample2(x)), twice               four rows a frame
//! x = conv7(x)
//! x = units(upsample(snake(x))), each block       Qwen3-TTS: 8, 5, 4 and 3
//! y = conv7(snake(x)), kept within -1 and 1       1,920 samples a frame
//! ```
//!
//! `snake` is SnakeBeta, `x + b sin(a x)^2` with an `a` and a `b` for each
//! channel, which the converter stores as they are used. A unit adds
//! `conv1(snake(conv7(snake(x))))` to `x`, the seven taps 1, 3 or 9 apart.
//!
//! Every step is causal. A convolution reads the rows before a row, an
//! upsampling one adds what its kernel puts past a frame's rows to the next
//! frame's, and attention looks back over a window. So the frames are
//! decoded a few at a time, each step keeping what it needs of the frames
//! before ([`DacState`]), and the wave is the one a single pass over all
//! the frames makes, as the model's code decodes it. llama.cpp decodes 72
//! frames a call and fills a shorter call with frames of code 0, whose
//! samples it drops. Here the last chunk is as long as it is.

use super::super::vision::read_row;
use super::super::vit;
use super::super::whisper::gelu_exact;
use super::super::{Projector, SharedOut};
use crate::error::{Error, Result};
use crate::kernels::{GEMM_COLS, GEMM_ROWS};
use crate::model::{Linear, Matrix, Norm};
use crate::tensor::quant::dequantize_row;

/// The decoders of the files, which differ in what the files do not say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DacFamily {
    /// Qwen3-TTS's tokenizer (`Qwen3TTSTokenizerV2Decoder`): maps take the
    /// sums of its codebooks' rows up, and a convolution and maps go around
    /// its transformer.
    Qwen3Tts,
    /// Fish Audio's DAC, which Fish S2 and Drama 3 decode with. Its
    /// codebooks' maps are folded into their tables, and its wave ends in a
    /// tanh.
    Fish,
}

/// What a file does not say about its decoder: llama.cpp's constants for
/// the family, from `mtmd-model.cpp`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    /// Heads of attention, for queries and for keys.
    pub heads: usize,
    /// Frames a frame attends to, its own among them (`sliding_window`).
    pub window: usize,
    /// The base of the rotary positions, and the epsilon of the RMS norms.
    pub rope_base: f64,
    pub eps: f32,
}

impl DacFamily {
    /// llama.cpp's constants for the family.
    pub(crate) fn shape(self) -> Shape {
        let window = match self {
            DacFamily::Qwen3Tts => 72,
            DacFamily::Fish => 128,
        };
        Shape {
            heads: 16,
            window,
            rope_base: 10_000.0,
            eps: 1e-5,
        }
    }
}

/// The epsilon of the ConvNeXt blocks' layer norms.
const NEXT_EPS: f32 = 1e-6;

/// How far apart the taps of the units of each DAC block are.
const DILATIONS: [usize; 3] = [1, 3, 9];

/// Frames decoded at a time, about a second of sound. Chunks of any size
/// make the same wave; this one bounds the memory of the last blocks,
/// which hold 96 floats for each of 1,920 samples a frame.
const CHUNK_FRAMES: usize = 12;

/// Rows gathered at once for a convolution's multiply.
const GATHER_ROWS: usize = 512;

/// The tables of the codes. The first codebook has a table of its own, the
/// others share a stack of tables. In Qwen3-TTS each part's rows are summed
/// and then mapped to the decoder's width, the first's apart.
struct Tables {
    first: Linear,
    rest: Linear,
    /// Entries in each of the stacked tables.
    rest_entries: usize,
    /// Codebooks: the first and those of the stack.
    groups: usize,
    /// The maps of the first codebook's row and of the others' sum.
    maps: Option<(Linear, Linear)>,
}

/// A block of the transformer: attention and a SwiGLU network, each behind
/// an RMS norm and scaled before it is added.
struct Block {
    norm1: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    scale1: Vec<f32>,
    norm2: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
    scale2: Vec<f32>,
}

/// A causal convolution: each output row reads `taps` rows of every input
/// channel, `dilation` apart, the last of them its own. The kernel is a
/// matrix of an output channel's row for each input channel's taps.
struct Conv {
    map: Linear,
    taps: usize,
    dilation: usize,
    inputs: usize,
}

/// A causal transposed convolution: each input row makes `stride` rows,
/// and its kernel of `taps` puts what goes past them onto the next rows.
/// The file stores the kernel as a row for each input channel, the taps of
/// each output channel in it.
struct Transposed {
    kernel: Matrix,
    bias: Vec<f32>,
    taps: usize,
    stride: usize,
    outputs: usize,
}

/// A causal depthwise convolution: each channel's own `taps` rows.
struct Depthwise {
    /// A channel's taps after another's.
    weights: Vec<f32>,
    bias: Vec<f32>,
    taps: usize,
}

/// SnakeBeta's two numbers for each channel.
struct Snake {
    alpha: Vec<f32>,
    beta: Vec<f32>,
}

/// An upsampling block: a transposed convolution of stride two, then a
/// ConvNeXt block.
struct Upsample {
    up: Transposed,
    depthwise: Depthwise,
    norm: Norm,
    pw1: Linear,
    pw2: Linear,
    gamma: Vec<f32>,
}

/// A residual unit of a DAC block.
struct Unit {
    snake1: Snake,
    conv1: Conv,
    snake2: Snake,
    conv2: Conv,
}

/// A DAC block: SnakeBeta, a transposed convolution, and three units.
struct DacBlock {
    snake: Snake,
    up: Transposed,
    units: Vec<Unit>,
}

/// A decoder of codes, bound to the tensors of a file.
pub struct Dac {
    family: DacFamily,
    shape: Shape,
    tables: Tables,
    pre_conv: Option<Conv>,
    /// Qwen3-TTS's maps into the transformer's width and back out.
    in_map: Option<Linear>,
    out_map: Option<Linear>,
    blocks: Vec<Block>,
    output_norm: Vec<f32>,
    head_dim: usize,
    upsample: Vec<Upsample>,
    entry: Conv,
    dac: Vec<DacBlock>,
    post_snake: Snake,
    post_conv: Conv,
}

/// What a decoder keeps between chunks of frames: the place of the next
/// frame, the keys and values of the last frames of each block, and what
/// each convolution keeps of the rows before: its input's last rows, or for
/// a transposed one, what its last rows put past them.
pub struct DacState {
    position: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    contexts: Vec<Vec<f32>>,
}

impl Dac {
    /// Binds the decoder of a file whose kind is of `family`.
    pub fn bind(projector: &Projector, family: DacFamily) -> Result<Dac> {
        Dac::bind_shaped(projector, family, family.shape())
    }

    /// [`bind`](Self::bind) with the constants of `shape`, which tests make
    /// small.
    pub(crate) fn bind_shaped(
        projector: &Projector,
        family: DacFamily,
        shape: Shape,
    ) -> Result<Dac> {
        let tables = Tables::bind(projector, family)?;
        let qwen = family == DacFamily::Qwen3Tts;
        let pre_conv = match qwen {
            true => Some(Conv::bind(projector, "a.gen.wav.pre_conv", 1)?),
            false => None,
        };
        let (in_map, out_map) = match qwen {
            true => (
                Some(map(projector, "a.gen.wav.tfm.in_proj")?),
                Some(map(projector, "a.gen.wav.tfm.out_proj")?),
            ),
            false => (None, None),
        };
        let file = projector.gguf();
        let count = |name: &dyn Fn(usize) -> String| {
            (0..)
                .take_while(|&i| file.tensor(&name(i)).is_some())
                .count()
        };
        let layers = count(&|i| format!("a.gen.wav.tfm.blk.{i}.ln1.weight"));
        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            blocks.push(Block::bind(projector, &format!("a.gen.wav.tfm.blk.{i}"))?);
        }
        let Some(first) = blocks.first() else {
            return Err(Error::format("the decoder has no transformer blocks"));
        };
        let width = first.norm1.len();
        let head_dim = first.q.rows / shape.heads.max(1);
        let consistent = blocks.iter().all(|block| {
            block.q.rows == head_dim * shape.heads
                && block.k.rows == block.q.rows
                && block.v.rows == block.q.rows
                && block.q.matrix.cols == width
                && block.out.matrix.cols == block.q.rows
                && block.out.rows == width
        });
        if head_dim == 0 || head_dim % 2 != 0 || !consistent {
            return Err(Error::format(
                "the decoder's blocks do not have the shape of their heads",
            ));
        }
        let output_norm = projector.vector("a.gen.wav.tfm.output_norm.weight", width)?;
        let ups = count(&|i| format!("a.gen.wav.up.blk.{i}.conv.weight"));
        let upsample = (0..ups)
            .map(|i| Upsample::bind(projector, &format!("a.gen.wav.up.blk.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let dacs = count(&|i| format!("a.gen.wav.dac.blk.{i}.conv.weight"));
        let dac = (0..dacs)
            .map(|i| DacBlock::bind(projector, &format!("a.gen.wav.dac.blk.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let codec = Dac {
            family,
            shape,
            tables,
            pre_conv,
            in_map,
            out_map,
            blocks,
            output_norm,
            head_dim,
            upsample,
            entry: Conv::bind(projector, "a.gen.wav.dac.entry", 1)?,
            dac,
            post_snake: Snake::bind(projector, "a.gen.wav.dac.post_snake")?,
            post_conv: Conv::bind(projector, "a.gen.wav.dac.post_conv", 1)?,
        };
        codec.check_widths(width)?;
        Ok(codec)
    }

    /// Checks that each step reads as many channels as the one before
    /// makes, so that a broken file is an error and not a wrong index.
    fn check_widths(&self, width: usize) -> Result<()> {
        // The channels the steps so far make, which the next must read.
        let mut channels = self.tables.width();
        let expect = |channels: &mut usize, reads: usize, makes: usize, what: &str| {
            if reads != *channels {
                return Err(Error::format(format!(
                    "the decoder's {what} reads {reads} channels of {channels}"
                )));
            }
            *channels = makes;
            Ok(())
        };
        let c = &mut channels;
        if let Some(conv) = &self.pre_conv {
            expect(c, conv.inputs, conv.map.rows, "first convolution")?;
        }
        match &self.in_map {
            Some(map) => expect(c, map.matrix.cols, map.rows, "map into its transformer")?,
            None => expect(c, width, width, "transformer")?,
        }
        if let Some(map) = &self.out_map {
            expect(c, map.matrix.cols, map.rows, "map out of its transformer")?;
        }
        for up in &self.upsample {
            expect(
                &mut channels,
                up.up.kernel.rows,
                up.up.outputs,
                "upsampling",
            )?;
            let n = up.up.outputs;
            let next = up.depthwise.bias.len() == n
                && up.norm.gain.len() == n
                && up.pw1.matrix.cols == n
                && up.pw2.rows == n
                && up.pw2.matrix.cols == up.pw1.rows
                && up.gamma.len() == n;
            if !next {
                return Err(Error::format("a ConvNeXt block of the decoder is broken"));
            }
        }
        let entry = &self.entry;
        expect(&mut channels, entry.inputs, entry.map.rows, "entry")?;
        for block in &self.dac {
            if block.snake.alpha.len() != channels {
                return Err(Error::format("a SnakeBeta of the decoder is broken"));
            }
            expect(
                &mut channels,
                block.up.kernel.rows,
                block.up.outputs,
                "DAC block",
            )?;
            for unit in &block.units {
                let fits = unit.snake1.alpha.len() == channels
                    && unit.snake2.alpha.len() == channels
                    && unit.conv1.inputs == channels
                    && unit.conv1.map.rows == channels
                    && unit.conv2.inputs == channels
                    && unit.conv2.map.rows == channels;
                if !fits {
                    return Err(Error::format("a unit of the decoder is broken"));
                }
            }
        }
        if self.post_snake.alpha.len() != channels {
            return Err(Error::format("the decoder's last SnakeBeta is broken"));
        }
        let post = &self.post_conv;
        expect(
            &mut channels,
            post.inputs,
            post.map.rows,
            "last convolution",
        )?;
        match channels {
            1 => Ok(()),
            _ => Err(Error::format("the decoder makes more than one channel")),
        }
    }

    /// The codes of a frame: one from each codebook.
    pub fn groups(&self) -> usize {
        self.tables.groups
    }

    /// The entries of the first codebook and of each of the others.
    pub fn entries(&self) -> (usize, usize) {
        (self.tables.first.rows, self.tables.rest_entries)
    }

    /// The samples of wave each frame makes: the product of the strides.
    pub fn samples_per_frame(&self) -> usize {
        let ups = self.upsample.iter().map(|up| up.up.stride);
        let dacs = self.dac.iter().map(|block| block.up.stride);
        ups.chain(dacs).product()
    }

    /// The state of a decoder that has decoded nothing: zeros before the
    /// first frame, as the model's convolutions pad, and no frames to
    /// attend to.
    pub fn state(&self) -> DacState {
        let mut contexts = Vec::new();
        if let Some(conv) = &self.pre_conv {
            contexts.push(conv.context());
        }
        for up in &self.upsample {
            contexts.push(up.up.context());
            contexts.push(up.depthwise.context());
        }
        contexts.push(self.entry.context());
        for block in &self.dac {
            contexts.push(block.up.context());
            for unit in &block.units {
                contexts.push(unit.conv1.context());
                contexts.push(unit.conv2.context());
            }
        }
        contexts.push(self.post_conv.context());
        DacState {
            position: 0,
            keys: vec![Vec::new(); self.blocks.len()],
            values: vec![Vec::new(); self.blocks.len()],
            contexts,
        }
    }

    /// The wave of `codes`, frames of [`groups`](Self::groups) codes, after
    /// the frames `state` has decoded: [`samples_per_frame`] samples a
    /// frame. The state then holds these frames too.
    ///
    /// Qwen3-TTS's codes must be in its tables. Fish S2's and Drama 3's
    /// are kept within them, as Fish's code keeps them
    /// (`DownsampleResidualVectorQuantize.decode`) and llama.cpp too: their
    /// models pick codes from more entries than the residual codebooks have.
    ///
    /// [`samples_per_frame`]: Self::samples_per_frame
    pub fn decode(
        &self,
        projector: &Projector,
        state: &mut DacState,
        codes: &[u32],
    ) -> Result<Vec<f32>> {
        let groups = self.tables.groups;
        if codes.len() % groups != 0 {
            return Err(Error::invalid(format!(
                "{} codes are not frames of {groups}",
                codes.len()
            )));
        }
        let codes = self.tables.checked(self.family, codes)?;
        let mut wave = Vec::with_capacity(codes.len() / groups * self.samples_per_frame());
        for chunk in codes.chunks(CHUNK_FRAMES * groups) {
            wave.extend(self.chunk(projector, state, chunk));
        }
        Ok(wave)
    }

    /// The wave of a chunk of frames.
    fn chunk(&self, projector: &Projector, state: &mut DacState, codes: &[u32]) -> Vec<f32> {
        let DacState {
            position,
            keys,
            values,
            contexts,
        } = state;
        let mut contexts = contexts.iter_mut();
        let mut next = || contexts.next().expect("a context for each convolution");
        let mut x = self.tables.rows(projector, codes);
        if let Some(conv) = &self.pre_conv {
            x = conv.run(projector, next(), &x);
        }
        x = self.transformer(projector, position, keys, values, x);
        for up in &self.upsample {
            x = up.up.run(projector, next(), &x);
            x = up.convnext(projector, next(), x);
        }
        x = self.entry.run(projector, next(), &x);
        for block in &self.dac {
            block.snake.apply(projector, &mut x);
            x = block.up.run(projector, next(), &x);
            for unit in &block.units {
                let mut h = x.clone();
                unit.snake1.apply(projector, &mut h);
                h = unit.conv1.run(projector, next(), &h);
                unit.snake2.apply(projector, &mut h);
                h = unit.conv2.run(projector, next(), &h);
                vit::add(&mut x, &h);
            }
        }
        self.post_snake.apply(projector, &mut x);
        let mut wave = self.post_conv.run(projector, next(), &x);
        match self.family {
            DacFamily::Qwen3Tts => wave.iter_mut().for_each(|v| *v = v.clamp(-1.0, 1.0)),
            DacFamily::Fish => wave.iter_mut().for_each(|v| *v = v.tanh()),
        }
        wave
    }

    /// The transformer over the rows of a chunk, with the keys and values
    /// of the frames before. Each frame attends to the last frames of the
    /// window, its own among them, by places that count every frame since
    /// the first.
    fn transformer(
        &self,
        projector: &Projector,
        position: &mut usize,
        keys: &mut [Vec<f32>],
        values: &mut [Vec<f32>],
        x: Vec<f32>,
    ) -> Vec<f32> {
        let mut x = match &self.in_map {
            Some(map) => multiply(projector, &x, map),
            None => x,
        };
        let width = self.output_norm.len();
        let n = x.len() / width;
        let (heads, head_dim, eps) = (self.shape.heads, self.head_dim, self.shape.eps);
        let qkv = heads * head_dim;
        let angles = rope_angles(*position, n, head_dim, self.shape.rope_base);
        let keep = self.shape.window.saturating_sub(1);
        for ((block, past_keys), past_values) in self.blocks.iter().zip(keys).zip(values) {
            let mut h = x.clone();
            h.chunks_mut(width)
                .for_each(|row| vit::rms_norm(row, &block.norm1, eps));
            let (mut q, mut k, mut v) =
                (vec![0.0; n * qkv], vec![0.0; n * qkv], vec![0.0; n * qkv]);
            vit::multiply(
                projector,
                &h,
                width,
                &mut [(&block.q, &mut q), (&block.k, &mut k), (&block.v, &mut v)],
            );
            rotate_halves(&mut q, &angles, head_dim);
            rotate_halves(&mut k, &angles, head_dim);
            // The keys and values of the frames before, then these.
            let past = past_keys.len() / qkv;
            past_keys.extend_from_slice(&k);
            past_values.extend_from_slice(&v);
            let mixed = self.attend(projector, &q, past_keys, past_values, past);
            let mut o = multiply(projector, &mixed, &block.out);
            scale_rows(&mut o, &block.scale1);
            vit::add(&mut x, &o);
            // Only the last frames of a window are attended to again.
            let total = past + n;
            if total > keep {
                past_keys.drain(..(total - keep) * qkv);
                past_values.drain(..(total - keep) * qkv);
            }
            h.copy_from_slice(&x);
            h.chunks_mut(width)
                .for_each(|row| vit::rms_norm(row, &block.norm2, eps));
            let n_ff = block.gate.rows;
            let (mut gate, mut up) = (vec![0.0; n * n_ff], vec![0.0; n * n_ff]);
            vit::multiply(
                projector,
                &h,
                width,
                &mut [(&block.gate, &mut gate), (&block.up, &mut up)],
            );
            for (gate, &up) in gate.iter_mut().zip(&up) {
                *gate = *gate / (1.0 + (-*gate).exp()) * up;
            }
            let mut down = multiply(projector, &gate, &block.down);
            scale_rows(&mut down, &block.scale2);
            vit::add(&mut x, &down);
        }
        *position += n;
        x.chunks_mut(width)
            .for_each(|row| vit::rms_norm(row, &self.output_norm, eps));
        match &self.out_map {
            Some(map) => multiply(projector, &x, map),
            None => x,
        }
    }

    /// Attention of each new frame's queries to the keys of the window that
    /// ends at it: the frames before, of which there are `past`, and then
    /// the new ones, every head apart.
    fn attend<'a>(
        &self,
        projector: &Projector,
        q: &'a [f32],
        keys: &'a [f32],
        values: &'a [f32],
        past: usize,
    ) -> Vec<f32> {
        let (heads, head_dim, window) = (self.shape.heads, self.head_dim, self.shape.window);
        let width = heads * head_dim;
        let n = q.len() / width;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; q.len()];
        let out_at = SharedOut(out.as_mut_ptr());
        projector.pool().run(n * heads, &|unit| {
            let (row, head) = (unit / heads, unit % heads);
            let at = past + row;
            let first = (at + 1).saturating_sub(window);
            // The head's floats in row `at` of `data`.
            let part =
                |data: &'a [f32], at: usize| &data[at * width + head * head_dim..][..head_dim];
            let query = part(q, row);
            let mut scores: Vec<f32> = (first..=at)
                .map(|key| {
                    let key = part(keys, key);
                    query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let top = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut sum = 0.0f32;
            for score in scores.iter_mut() {
                *score = (*score - top).exp();
                sum += *score;
            }
            let mut mixed = vec![0.0f32; head_dim];
            for (key, weight) in (first..=at).zip(&scores) {
                for (m, v) in mixed.iter_mut().zip(part(values, key)) {
                    *m += weight / sum * v;
                }
            }
            // SAFETY: each unit writes its own head of its own row.
            let target = unsafe { out_at.slice(row * width + head * head_dim, head_dim) };
            target.copy_from_slice(&mixed);
        });
        out
    }
}

impl Tables {
    /// Binds the tables of a file of `family`.
    fn bind(projector: &Projector, family: DacFamily) -> Result<Tables> {
        let file = projector.gguf();
        let dims = |name: &str| -> Result<Vec<usize>> {
            file.tensor(name)
                .map(|tensor| tensor.dims.clone())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let first_name = "a.gen.wav.quant.first.codebook.weight";
        let rest_name = "a.gen.wav.quant.rest.codebook.weight";
        let [width, first_entries] = dims(first_name)?[..] else {
            return Err(Error::format("the first codebook is not a table"));
        };
        let [rest_width, rest_entries, stacked] = dims(rest_name)?[..] else {
            return Err(Error::format(
                "the other codebooks are not a stack of tables",
            ));
        };
        if rest_width != width || first_entries == 0 || rest_entries == 0 || stacked == 0 {
            return Err(Error::format("the codebooks do not have one width"));
        }
        let maps = match family {
            DacFamily::Qwen3Tts => {
                let first = map(projector, "a.gen.wav.quant.first.out_proj")?;
                let rest = map(projector, "a.gen.wav.quant.rest.out_proj")?;
                if first.matrix.cols != width
                    || rest.matrix.cols != width
                    || first.rows != rest.rows
                {
                    return Err(Error::format("the codebooks' maps do not fit them"));
                }
                Some((first, rest))
            }
            DacFamily::Fish => None,
        };
        Ok(Tables {
            first: vit::matrix_of(projector, first_name, first_entries)?,
            rest: vit::matrix_of(projector, rest_name, rest_entries * stacked)?,
            rest_entries,
            groups: stacked + 1,
            maps,
        })
    }

    /// The width of the rows the tables give: the maps' where there are any.
    fn width(&self) -> usize {
        match &self.maps {
            Some((first, _)) => first.rows,
            None => self.first.matrix.cols,
        }
    }

    /// `codes` with each one checked against its table: Qwen3-TTS's must be
    /// in it, Fish S2's and Drama 3's are kept within it.
    fn checked(&self, family: DacFamily, codes: &[u32]) -> Result<Vec<u32>> {
        let mut out = codes.to_vec();
        for (index, code) in out.iter_mut().enumerate() {
            let entries = match index % self.groups {
                0 => self.first.rows,
                _ => self.rest_entries,
            };
            if *code as usize >= entries {
                match family {
                    DacFamily::Qwen3Tts => {
                        return Err(Error::invalid(format!(
                            "code {code} is not one of the {entries} of its codebook"
                        )));
                    }
                    DacFamily::Fish => *code = entries as u32 - 1,
                }
            }
        }
        Ok(out)
    }

    /// The rows of the frames of `codes`: each codebook's row of its code,
    /// summed. Qwen3-TTS maps the first codebook's row and the others' sum
    /// apart, and adds them.
    fn rows(&self, projector: &Projector, codes: &[u32]) -> Vec<f32> {
        let width = self.first.matrix.cols;
        let n = codes.len() / self.groups;
        let map = projector.gguf().mapping();
        let mut first = vec![0.0f32; n * width];
        let mut rest = vec![0.0f32; n * width];
        let mut row = vec![0.0f32; width];
        for ((frame, first), rest) in codes
            .chunks(self.groups)
            .zip(first.chunks_mut(width))
            .zip(rest.chunks_mut(width))
        {
            read_row(map, &self.first.matrix, frame[0] as usize, first);
            for (group, &code) in frame[1..].iter().enumerate() {
                let index = group * self.rest_entries + code as usize;
                read_row(map, &self.rest.matrix, index, &mut row);
                vit::add(rest, &row);
            }
        }
        match &self.maps {
            Some((first_map, rest_map)) => {
                let mut x = multiply(projector, &first, first_map);
                vit::add(&mut x, &multiply(projector, &rest, rest_map));
                x
            }
            None => {
                vit::add(&mut first, &rest);
                first
            }
        }
    }
}

impl Block {
    /// Binds the block whose tensors are under `name`.
    fn bind(projector: &Projector, name: &str) -> Result<Block> {
        let part = |what: &str| format!("{name}.{what}");
        let norm1 = vector_of(projector, &part("ln1.weight"))?;
        let width = norm1.len();
        Ok(Block {
            q: map(projector, &part("attn_q"))?,
            k: map(projector, &part("attn_k"))?,
            v: map(projector, &part("attn_v"))?,
            out: map(projector, &part("attn_out"))?,
            scale1: projector.vector(&part("ls1.weight"), width)?,
            norm2: projector.vector(&part("ln2.weight"), width)?,
            gate: map(projector, &part("ffn_gate"))?,
            up: map(projector, &part("ffn_up"))?,
            down: map(projector, &part("ffn_down"))?,
            scale2: projector.vector(&part("ls2.weight"), width)?,
            norm1,
        })
        .and_then(|block| {
            let fits = block.gate.matrix.cols == width
                && block.up.rows == block.gate.rows
                && block.up.matrix.cols == width
                && block.down.matrix.cols == block.gate.rows
                && block.down.rows == width;
            match fits {
                true => Ok(block),
                false => Err(Error::format(format!("{name}'s network does not fit it"))),
            }
        })
    }
}

impl Conv {
    /// Binds the convolution `{name}.weight`, of `[taps, inputs, outputs]`,
    /// and its bias, its taps `dilation` apart.
    fn bind(projector: &Projector, name: &str, dilation: usize) -> Result<Conv> {
        let weight = format!("{name}.weight");
        let [taps, inputs, outputs] = dims3(projector, &weight)?;
        let mut map = vit::matrix_of(projector, &weight, outputs)?;
        map.bias = Some(projector.vector(&format!("{name}.bias"), outputs)?);
        Ok(Conv {
            map,
            taps,
            dilation,
            inputs,
        })
    }

    /// The rows of input it keeps from one chunk for the next.
    fn context_rows(&self) -> usize {
        (self.taps - 1) * self.dilation
    }

    /// Its state before any rows: zeros, as the model pads.
    fn context(&self) -> Vec<f32> {
        vec![0.0; self.context_rows() * self.inputs]
    }

    /// The convolution of the rows of `x` after the rows of `context`,
    /// which then become the last rows of the two.
    fn run(&self, projector: &Projector, context: &mut Vec<f32>, x: &[f32]) -> Vec<f32> {
        let (taps, step, c) = (self.taps, self.dilation, self.inputs);
        let n = x.len() / c;
        let mut out = vec![0.0f32; n * self.map.rows];
        if taps == 1 {
            vit::multiply(projector, x, c, &mut [(&self.map, &mut out)]);
            return out;
        }
        let before = self.context_rows();
        // Row `r` of the context followed by `x`.
        let row = |r: usize| match r < before {
            true => &context[r * c..(r + 1) * c],
            false => &x[(r - before) * c..(r - before + 1) * c],
        };
        let cols = c * taps;
        let mut gathered = vec![0.0f32; GATHER_ROWS.min(n) * cols];
        for (piece, out) in out.chunks_mut(GATHER_ROWS * self.map.rows).enumerate() {
            let rows = out.len() / self.map.rows;
            let gathered = &mut gathered[..rows * cols];
            let at = SharedOut(gathered.as_mut_ptr());
            projector.pool().ranges(rows, 16, &|range| {
                for t in range {
                    // SAFETY: each row of the gathered taps is written once.
                    let patch = unsafe { at.slice(t * cols, cols) };
                    for tap in 0..taps {
                        let values = row(piece * GATHER_ROWS + t + tap * step);
                        for (place, &value) in patch[tap..].iter_mut().step_by(taps).zip(values) {
                            *place = value;
                        }
                    }
                }
            });
            vit::multiply(projector, gathered, cols, &mut [(&self.map, out)]);
        }
        // The last rows of the context and `x`, for the next chunk.
        let mut kept = Vec::with_capacity(before * c);
        for r in n..n + before {
            kept.extend_from_slice(row(r));
        }
        *context = kept;
        out
    }
}

impl Transposed {
    /// Binds the transposed convolution `{name}.weight`, of `[taps, outputs,
    /// inputs]`, and its bias. Its stride is half its taps (DAC) or all of
    /// them (`whole`, the ConvNeXt blocks' upsampling).
    fn bind(projector: &Projector, name: &str, whole: bool) -> Result<Transposed> {
        let weight = format!("{name}.weight");
        let [taps, outputs, inputs] = dims3(projector, &weight)?;
        let stride = match whole {
            true => taps,
            false => taps / 2,
        };
        if stride == 0 || (!whole && taps % 2 != 0) {
            return Err(Error::format(format!("{weight} has no stride")));
        }
        let rows = vit::matrix_of(projector, &weight, inputs)?;
        Ok(Transposed {
            kernel: rows.matrix,
            bias: projector.vector(&format!("{name}.bias"), outputs)?,
            taps,
            stride,
            outputs,
        })
    }

    /// The rows it puts past the rows of a chunk, kept for the next chunk.
    fn context_rows(&self) -> usize {
        self.taps - self.stride
    }

    /// Its state before any rows: nothing put past them yet.
    fn context(&self) -> Vec<f32> {
        vec![0.0; self.context_rows() * self.outputs]
    }

    /// `stride` rows for each row of `x`. What the rows before put past
    /// their own rows is added to the first rows, and what these put past
    /// theirs becomes `tail`. The bias is added to the rows made, and not to
    /// the tail, which gets it in the next chunk.
    fn run(&self, projector: &Projector, tail: &mut Vec<f32>, x: &[f32]) -> Vec<f32> {
        let (taps, stride, outputs) = (self.taps, self.stride, self.outputs);
        let n = x.len() / self.kernel.rows;
        // Each row's taps of every output channel: a row of `taps * outputs`
        // for each row of `x`, an output channel's taps after another's.
        let mut columns = vec![0.0f32; n * taps * outputs];
        let bytes = projector.gguf().mapping().as_slice();
        multiply_columns(projector, bytes, x, &self.kernel, &mut columns);
        let made = n * stride;
        let extra = taps - stride;
        let mut out = vec![0.0f32; (made + extra) * outputs];
        // Row `t` adds its tap `k` of each channel to row `t * stride + k`.
        let out_at = SharedOut(out.as_mut_ptr());
        let total = made + extra;
        projector.pool().ranges(total, 64, &|range| {
            for r in range {
                // SAFETY: each output row is written by one thread.
                let row = unsafe { out_at.slice(r * outputs, outputs) };
                let lowest = (r + 1).saturating_sub(taps).div_ceil(stride);
                let highest = (r / stride).min(n.saturating_sub(1));
                if n == 0 || lowest > highest {
                    continue;
                }
                for t in lowest..=highest {
                    let k = r - t * stride;
                    let column = &columns[t * taps * outputs..(t + 1) * taps * outputs];
                    for (channel, value) in row.iter_mut().enumerate() {
                        *value += column[channel * taps + k];
                    }
                }
            }
        });
        for (value, &before) in out.iter_mut().zip(tail.iter()) {
            *value += before;
        }
        *tail = out[made * outputs..].to_vec();
        out.truncate(made * outputs);
        for row in out.chunks_mut(outputs) {
            vit::add(row, &self.bias);
        }
        out
    }
}

impl Depthwise {
    /// Binds the depthwise convolution `{name}.weight`, of `[taps, 1,
    /// channels]`, and its bias.
    fn bind(projector: &Projector, name: &str) -> Result<Depthwise> {
        let weight = format!("{name}.weight");
        let [taps, one, channels] = dims3(projector, &weight)?;
        if one != 1 || taps == 0 {
            return Err(Error::format(format!("{weight} is not depthwise")));
        }
        Ok(Depthwise {
            weights: projector.vector(&weight, taps * channels)?,
            bias: projector.vector(&format!("{name}.bias"), channels)?,
            taps,
        })
    }

    /// Its state before any rows: zeros, as the model pads.
    fn context(&self) -> Vec<f32> {
        vec![0.0; (self.taps - 1) * self.bias.len()]
    }

    /// The convolution of the rows of `x` after those of `context`, which
    /// then become the last rows of the two.
    fn run(&self, projector: &Projector, context: &mut Vec<f32>, x: &[f32]) -> Vec<f32> {
        let (taps, c) = (self.taps, self.bias.len());
        let n = x.len() / c;
        let before = taps - 1;
        let row = |r: usize| match r < before {
            true => &context[r * c..(r + 1) * c],
            false => &x[(r - before) * c..(r - before + 1) * c],
        };
        let mut out = vec![0.0f32; x.len()];
        let out_at = SharedOut(out.as_mut_ptr());
        projector.pool().ranges(n, 8, &|range| {
            for t in range {
                // SAFETY: each output row is written by one thread.
                let target = unsafe { out_at.slice(t * c, c) };
                target.copy_from_slice(&self.bias);
                for tap in 0..taps {
                    let values = row(t + tap);
                    for (channel, (value, &input)) in target.iter_mut().zip(values).enumerate() {
                        *value += self.weights[channel * taps + tap] * input;
                    }
                }
            }
        });
        let mut kept = Vec::with_capacity(before * c);
        for r in n..n + before {
            kept.extend_from_slice(row(r));
        }
        *context = kept;
        out
    }
}

impl Snake {
    /// Binds the SnakeBeta `{name}.alpha` and `{name}.beta`.
    fn bind(projector: &Projector, name: &str) -> Result<Snake> {
        let alpha = vector_of(projector, &format!("{name}.alpha"))?;
        let beta = projector.vector(&format!("{name}.beta"), alpha.len())?;
        Ok(Snake { alpha, beta })
    }

    /// `x + b sin(a x)^2` for each value, with its channel's `a` and `b`.
    /// The converter stores `a` as the model uses it, the exponential of
    /// what it learned, and `b` as one over the exponential of its own, as
    /// llama.cpp's graph reads them.
    fn apply(&self, projector: &Projector, x: &mut [f32]) {
        let c = self.alpha.len();
        let n = x.len() / c;
        let at = SharedOut(x.as_mut_ptr());
        projector.pool().ranges(n, 64, &|range| {
            // SAFETY: the ranges of rows are disjoint and inside `x`.
            let rows = unsafe { at.slice(range.start * c, range.len() * c) };
            for row in rows.chunks_mut(c) {
                for ((value, &a), &b) in row.iter_mut().zip(&self.alpha).zip(&self.beta) {
                    let s = (a * *value).sin();
                    *value += b * s * s;
                }
            }
        });
    }
}

impl Upsample {
    /// Binds the upsampling block whose tensors are under `name`.
    fn bind(projector: &Projector, name: &str) -> Result<Upsample> {
        let part = |what: &str| format!("{name}.{what}");
        let up = Transposed::bind(projector, &part("conv"), true)?;
        let channels = up.outputs;
        Ok(Upsample {
            depthwise: Depthwise::bind(projector, &part("dwconv"))?,
            norm: projector.norm(&part("norm"), channels)?,
            pw1: map(projector, &part("pw1"))?,
            pw2: map(projector, &part("pw2"))?,
            gamma: projector.vector(&part("gamma"), channels)?,
            up,
        })
    }

    /// The ConvNeXt block over the upsampled rows `x`: a depthwise
    /// convolution, a layer norm and an exact GELU network, scaled and
    /// added. The model's block is `nn.GELU()`, the exact one; llama.cpp
    /// takes the tanh approximation for Qwen3-TTS, and this follows the
    /// model.
    fn convnext(&self, projector: &Projector, context: &mut Vec<f32>, mut x: Vec<f32>) -> Vec<f32> {
        let c = self.up.outputs;
        let h = self.depthwise.run(projector, context, &x);
        let mut normed = vec![0.0f32; h.len()];
        vit::layer_norm_rows(projector, &h, &self.norm, NEXT_EPS, &mut normed);
        drop(h);
        let mut wide = multiply(projector, &normed, &self.pw1);
        drop(normed);
        let at = SharedOut(wide.as_mut_ptr());
        let len = wide.len();
        projector.pool().ranges(len, 4096, &|range| {
            // SAFETY: the ranges are disjoint and inside `wide`.
            let values = unsafe { at.slice(range.start, range.len()) };
            values.iter_mut().for_each(|v| *v = gelu_exact(*v));
        });
        let mut narrow = multiply(projector, &wide, &self.pw2);
        drop(wide);
        scale_rows(&mut narrow, &self.gamma);
        debug_assert_eq!(narrow.len() % c, 0);
        vit::add(&mut x, &narrow);
        x
    }
}

impl DacBlock {
    /// Binds the DAC block whose tensors are under `name`, and its units.
    fn bind(projector: &Projector, name: &str) -> Result<DacBlock> {
        let file = projector.gguf();
        let count = (0..)
            .take_while(|j| {
                file.tensor(&format!("{name}.res.{j}.conv1.weight"))
                    .is_some()
            })
            .count();
        if count > DILATIONS.len() {
            return Err(Error::format(format!("{name} has more units than DAC's")));
        }
        let units = (0..count)
            .map(|j| {
                let part = |what: &str| format!("{name}.res.{j}.{what}");
                Ok(Unit {
                    snake1: Snake::bind(projector, &part("act1"))?,
                    conv1: Conv::bind(projector, &part("conv1"), DILATIONS[j])?,
                    snake2: Snake::bind(projector, &part("act2"))?,
                    conv2: Conv::bind(projector, &part("conv2"), 1)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DacBlock {
            snake: Snake::bind(projector, &format!("{name}.snake"))?,
            up: Transposed::bind(projector, &format!("{name}.conv"), false)?,
            units,
        })
    }
}

/// The map `{name}.weight`, of the shape the file gives it, with its bias
/// where it has one.
fn map(projector: &Projector, name: &str) -> Result<Linear> {
    let weight = format!("{name}.weight");
    let tensor = projector
        .gguf()
        .tensor(&weight)
        .ok_or_else(|| Error::format(format!("missing tensor: {weight}")))?;
    let [cols, rows] = tensor.dims[..] else {
        return Err(Error::format(format!("{weight} is not a matrix")));
    };
    projector.linear(name, rows, cols)
}

/// The vector `name`, as long as the file has it.
fn vector_of(projector: &Projector, name: &str) -> Result<Vec<f32>> {
    let tensor = projector
        .gguf()
        .tensor(name)
        .ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
    projector.vector(name, tensor.n_elements())
}

/// The three dimensions of the kernel `name`, none of them zero. A file
/// may leave out the last ones where they are one, as a kernel with one
/// output channel has.
fn dims3(projector: &Projector, name: &str) -> Result<[usize; 3]> {
    let tensor = projector
        .gguf()
        .tensor(name)
        .ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
    let dim = |i: usize| tensor.dims.get(i).copied().unwrap_or(1);
    let dims = [dim(0), dim(1), dim(2)];
    match tensor.dims.len() <= 3 && dims.iter().all(|&d| d > 0) {
        true => Ok(dims),
        false => Err(Error::format(format!(
            "{name} is not a kernel of 3 dimensions"
        ))),
    }
}

/// The rows of `x` times `linear`, a row of its outputs for each.
fn multiply(projector: &Projector, x: &[f32], linear: &Linear) -> Vec<f32> {
    let cols = linear.matrix.cols;
    let mut out = vec![0.0f32; x.len() / cols * linear.rows];
    vit::multiply(projector, x, cols, &mut [(linear, &mut out)]);
    out
}

/// Each row of `x` times `scales`, value by value.
fn scale_rows(x: &mut [f32], scales: &[f32]) {
    for row in x.chunks_mut(scales.len()) {
        row.iter_mut().zip(scales).for_each(|(v, s)| *v *= s);
    }
}

/// The `(cos, sin)` of each pair of a head of `head_dim` for the places
/// `first..first + n`: pair `i` turns by the place times
/// `base^(-2i / head_dim)`.
fn rope_angles(first: usize, n: usize, head_dim: usize, base: f64) -> Vec<f32> {
    let pairs = head_dim / 2;
    let mut out = Vec::with_capacity(n * head_dim);
    for place in first..first + n {
        for pair in 0..pairs {
            let angle = place as f64 * base.powf(-2.0 * pair as f64 / head_dim as f64);
            let (sin, cos) = angle.sin_cos();
            out.push(cos as f32);
            out.push(sin as f32);
        }
    }
    out
}

/// Turns every head of every row by its row's angles, the first half of a
/// head paired with its second, as `rotate_half` does.
fn rotate_halves(rows: &mut [f32], angles: &[f32], head_dim: usize) {
    let n = angles.len() / head_dim;
    if n == 0 {
        return;
    }
    let width = rows.len() / n;
    let half = head_dim / 2;
    for (row, angles) in rows.chunks_mut(width).zip(angles.chunks(head_dim)) {
        for head in row.chunks_mut(head_dim) {
            let (low, high) = head.split_at_mut(half);
            for ((a, b), angle) in low.iter_mut().zip(high).zip(angles.chunks(2)) {
                let (x0, x1) = (*a, *b);
                *a = x0 * angle[0] - x1 * angle[1];
                *b = x0 * angle[1] + x1 * angle[0];
            }
        }
    }
}

/// Inputs of a matrix packed at a time by [`multiply_columns`].
const DEPTH: usize = 256;

/// Rows of `x` in a unit of [`multiply_columns`].
const UNIT_ROWS: usize = 32 * GEMM_ROWS;

/// Panels in a unit of [`multiply_columns`]: 64 outputs.
const PANELS: usize = 4;

/// The rows of `x` times a matrix stored with a row for each input:
/// `out[r][j] = sum of x[r][i] * w[i][j]`. A transposed convolution's kernel
/// is stored so. It is multiplied as `gemm.rs` multiplies a matrix stored a
/// row for each output, with panels of [`GEMM_COLS`] outputs packed a block
/// of inputs at a time, here from a stretch of each input's row. The rows
/// meet the weights as floats. The matrix is in `bytes`, the file's.
fn multiply_columns(projector: &Projector, bytes: &[u8], x: &[f32], w: &Matrix, out: &mut [f32]) {
    use std::sync::Mutex;
    let (inputs, outputs) = (w.rows, w.cols);
    let n = x.len() / inputs;
    assert!(x.len() == n * inputs && out.len() == n * outputs);
    if n == 0 {
        return;
    }
    let block = PANELS * GEMM_COLS;
    let (row_blocks, col_blocks) = (n.div_ceil(UNIT_ROWS), outputs.div_ceil(block));
    let kernels = projector.kernels();
    let span = w.ty.block_len();
    let out_at = SharedOut(out.as_mut_ptr());
    // A thread's panels, sums, and a stretch of a row as floats.
    type Scratch = (Vec<f32>, Vec<f32>, Vec<f32>);
    let slots: Vec<Mutex<Scratch>> = (0..projector.pool().threads())
        .map(|_| Mutex::default())
        .collect();
    projector
        .pool()
        .run_slotted(row_blocks * col_blocks, &|unit, slot| {
            let mut scratch = slots[slot].lock().unwrap_or_else(|p| p.into_inner());
            let (packed, sums, stretch) = &mut *scratch;
            packed.resize(PANELS * DEPTH * GEMM_COLS, 0.0);
            let first = (unit / col_blocks) * UNIT_ROWS;
            let rows = first..(first + UNIT_ROWS).min(n);
            let start = (unit % col_blocks) * block;
            let count = block.min(outputs - start);
            let panels = count.div_ceil(GEMM_COLS);
            // The stretch of a row that holds these outputs, in whole blocks
            // of the format.
            let (from_col, to_col) = (start / span * span, (start + count).div_ceil(span) * span);
            let skip = start - from_col;
            stretch.resize(to_col - from_col, 0.0);
            sums.clear();
            sums.resize(rows.len() * block, 0.0);
            for from in (0..inputs).step_by(DEPTH) {
                let depth = DEPTH.min(inputs - from);
                packed.fill(0.0);
                for d in 0..depth {
                    let at = w.offset
                        + (from + d) * w.row_bytes
                        + w.ty.row_bytes(from_col).expect("whole blocks");
                    let len = w.ty.row_bytes(to_col - from_col).expect("whole blocks");
                    dequantize_row(w.ty, &bytes[at..at + len], stretch);
                    for (j, &value) in stretch[skip..skip + count].iter().enumerate() {
                        let (panel, lane) = (j / GEMM_COLS, j % GEMM_COLS);
                        packed[panel * DEPTH * GEMM_COLS + d * GEMM_COLS + lane] = value;
                    }
                }
                for panel in 0..panels {
                    let at = panel * DEPTH * GEMM_COLS;
                    let steps = &packed[at..at + depth * GEMM_COLS];
                    let width = GEMM_COLS.min(count - panel * GEMM_COLS);
                    for group in rows.clone().step_by(GEMM_ROWS) {
                        let size = GEMM_ROWS.min(rows.end - group);
                        let a =
                            &x[group * inputs + from..(group + size - 1) * inputs + from + depth];
                        let at = (group - first) * block + panel * GEMM_COLS;
                        let c = &mut sums[at..at + (size - 1) * block + width];
                        kernels.gemm(a, inputs, size, steps, c, block, width);
                    }
                }
            }
            for (index, r) in rows.enumerate() {
                // SAFETY: each unit writes its own block of rows and outputs.
                let target = unsafe { out_at.slice(r * outputs + start, count) };
                target.copy_from_slice(&sums[index * block..index * block + count]);
            }
        });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::tensor::TensorType;
    use crate::testing::{Rng, random_weights, type_id};

    /// The shape of the tiny decoders: two heads, three frames a window.
    pub(crate) const SHAPE: Shape = Shape {
        heads: 2,
        window: 3,
        rope_base: 10_000.0,
        eps: 1e-5,
    };

    /// Entries of the first codebook and of each of the other two.
    pub(crate) const FIRST: usize = 5;
    pub(crate) const REST: usize = 6;

    /// Writes the tensors of a tiny decoder of `family`. Qwen3-TTS's tables
    /// are 4 wide and mapped to 6, a convolution makes 8, and its
    /// transformer is 4 wide between maps. Fish's tables and transformer
    /// are 8 wide. Both then upsample by 2, and by 2 and 3 in two DAC
    /// blocks: 12 samples a frame.
    fn tiny(family: DacFamily, seed: u64) -> Projector {
        tiny_with(family, seed, |_| {})
    }

    /// [`tiny`] with more of a file's tensors and settings, which `more`
    /// writes.
    pub(crate) fn tiny_with(
        family: DacFamily,
        seed: u64,
        more: impl FnOnce(&mut Builder),
    ) -> Projector {
        let mut file = Builder::new();
        file.string("general.architecture", "clip");
        // The file must say what it does: here, an encoder of speakers.
        file.bool("clip.has_audio_encoder", true);
        file.string("clip.audio.projector_type", "qwen3tts_spkenc");
        for key in ["embedding_length", "feed_forward_length", "block_count"] {
            file.u32(&format!("clip.audio.{key}"), 4);
        }
        file.u32("clip.audio.attention.head_count", 1);
        let mut rng = Rng(seed);
        let mut put = |name: &str, dims: &[usize], ty: TensorType, low: f32, high: f32| {
            let n: usize = dims.iter().product();
            let data = match (low, high) {
                (0.0, magnitude) => random_weights(&mut rng, ty, n, magnitude),
                _ => rng
                    .floats(n, low, high)
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            };
            let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
            file.tensor(name, &dims, type_id(ty), data);
        };
        let f32 = TensorType::F32;
        let f16 = TensorType::F16;
        let qwen = family == DacFamily::Qwen3Tts;
        let (table, width, latent) = match qwen {
            true => (4, 4, 8),
            false => (8, 8, 8),
        };
        put(
            "a.gen.wav.quant.first.codebook.weight",
            &[table, FIRST],
            f32,
            0.0,
            1.0,
        );
        put(
            "a.gen.wav.quant.rest.codebook.weight",
            &[table, REST, 2],
            f32,
            0.0,
            1.0,
        );
        if qwen {
            put(
                "a.gen.wav.quant.first.out_proj.weight",
                &[4, 6],
                f32,
                0.0,
                0.7,
            );
            put(
                "a.gen.wav.quant.rest.out_proj.weight",
                &[4, 6],
                f32,
                0.0,
                0.7,
            );
            put("a.gen.wav.pre_conv.weight", &[3, 6, latent], f16, 0.0, 0.4);
            put("a.gen.wav.pre_conv.bias", &[latent], f32, 0.0, 0.1);
            put(
                "a.gen.wav.tfm.in_proj.weight",
                &[latent, width],
                f32,
                0.0,
                0.5,
            );
            put("a.gen.wav.tfm.in_proj.bias", &[width], f32, 0.0, 0.1);
            put(
                "a.gen.wav.tfm.out_proj.weight",
                &[width, latent],
                f32,
                0.0,
                0.5,
            );
            put("a.gen.wav.tfm.out_proj.bias", &[latent], f32, 0.0, 0.1);
        }
        for i in 0..2 {
            let name = |part: &str| format!("a.gen.wav.tfm.blk.{i}.{part}");
            put(&name("ln1.weight"), &[width], f32, 0.7, 1.3);
            for map in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                put(
                    &name(&format!("{map}.weight")),
                    &[width, width],
                    f32,
                    0.0,
                    0.6,
                );
            }
            put(&name("ls1.weight"), &[width], f32, 0.2, 0.6);
            put(&name("ln2.weight"), &[width], f32, 0.7, 1.3);
            put(&name("ffn_gate.weight"), &[width, 6], f32, 0.0, 0.6);
            put(&name("ffn_up.weight"), &[width, 6], f32, 0.0, 0.6);
            put(&name("ffn_down.weight"), &[6, width], f32, 0.0, 0.6);
            put(&name("ls2.weight"), &[width], f32, 0.2, 0.6);
        }
        put("a.gen.wav.tfm.output_norm.weight", &[width], f32, 0.7, 1.3);
        let up = |part: &str| format!("a.gen.wav.up.blk.0.{part}");
        put(&up("conv.weight"), &[2, latent, latent], f32, 0.0, 0.4);
        put(&up("conv.bias"), &[latent], f32, 0.0, 0.1);
        put(&up("dwconv.weight"), &[7, 1, latent], f16, 0.0, 0.4);
        put(&up("dwconv.bias"), &[latent], f32, 0.0, 0.1);
        put(&up("norm.weight"), &[latent], f32, 0.7, 1.3);
        put(&up("norm.bias"), &[latent], f32, 0.0, 0.1);
        put(&up("pw1.weight"), &[latent, 16], f32, 0.0, 0.5);
        put(&up("pw1.bias"), &[16], f32, 0.0, 0.1);
        put(&up("pw2.weight"), &[16, latent], f32, 0.0, 0.5);
        put(&up("pw2.bias"), &[latent], f32, 0.0, 0.1);
        put(&up("gamma"), &[latent], f32, 0.2, 0.6);
        put("a.gen.wav.dac.entry.weight", &[7, latent, 6], f16, 0.0, 0.3);
        put("a.gen.wav.dac.entry.bias", &[6], f32, 0.0, 0.1);
        // Two DAC blocks: 6 channels to 3 at a stride of 2, then 3 to 2 at 3.
        for (i, (from, to, stride)) in [(6, 3, 2), (3, 2, 3)].into_iter().enumerate() {
            let name = |part: &str| format!("a.gen.wav.dac.blk.{i}.{part}");
            put(&name("snake.alpha"), &[from], f32, 0.5, 1.5);
            put(&name("snake.beta"), &[from], f32, 0.5, 1.5);
            put(&name("conv.weight"), &[2 * stride, to, from], f32, 0.0, 0.5);
            put(&name("conv.bias"), &[to], f32, 0.0, 0.1);
            for j in 0..3 {
                let unit = |part: &str| name(&format!("res.{j}.{part}"));
                for act in ["act1", "act2"] {
                    put(&unit(&format!("{act}.alpha")), &[to], f32, 0.5, 1.5);
                    put(&unit(&format!("{act}.beta")), &[to], f32, 0.5, 1.5);
                }
                put(&unit("conv1.weight"), &[7, to, to], f16, 0.0, 0.3);
                put(&unit("conv1.bias"), &[to], f32, 0.0, 0.1);
                put(&unit("conv2.weight"), &[1, to, to], f16, 0.0, 0.5);
                put(&unit("conv2.bias"), &[to], f32, 0.0, 0.1);
            }
        }
        put("a.gen.wav.dac.post_snake.alpha", &[2], f32, 0.5, 1.5);
        put("a.gen.wav.dac.post_snake.beta", &[2], f32, 0.5, 1.5);
        // The last kernel leaves out its last dimension of one, as some
        // files do.
        put("a.gen.wav.dac.post_conv.weight", &[7, 2], f16, 0.0, 0.5);
        put("a.gen.wav.dac.post_conv.bias", &[1], f32, 0.0, 0.1);
        more(&mut file);
        let gguf = Gguf::from_bytes(file.build()).unwrap();
        Projector::from_gguf(gguf, 2).unwrap()
    }

    /// Codes for `frames` frames, the same on every run.
    fn codes(frames: usize, seed: u64) -> Vec<u32> {
        let mut rng = Rng(seed);
        (0..frames * 3)
            .map(|i| {
                let entries = if i % 3 == 0 { FIRST } else { REST };
                (rng.next() % entries as u64) as u32
            })
            .collect()
    }

    /// A tensor of the file in double precision.
    pub(crate) fn tensor(file: &Gguf, name: &str) -> Vec<f64> {
        let info = file.tensor(name).unwrap_or_else(|| panic!("no {name}"));
        let mut out = vec![0.0f32; info.n_elements()];
        dequantize_row(info.ty.unwrap(), file.tensor_data(info), &mut out);
        out.into_iter().map(f64::from).collect()
    }

    /// Rows of `x` times the matrix `name` (`[inputs, outputs]` in the
    /// file), plus its bias where there is one.
    pub(crate) fn apply(file: &Gguf, name: &str, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let w = tensor(file, &format!("{name}.weight"));
        let bias = file
            .tensor(&format!("{name}.bias"))
            .map(|_| tensor(file, &format!("{name}.bias")));
        let inputs = x[0].len();
        let outputs = w.len() / inputs;
        x.iter()
            .map(|row| {
                (0..outputs)
                    .map(|o| {
                        let sum: f64 = (0..inputs).map(|i| w[o * inputs + i] * row[i]).sum();
                        sum + bias.as_ref().map_or(0.0, |b| b[o])
                    })
                    .collect()
            })
            .collect()
    }

    /// A causal convolution, the model's way: zeros on the left, as many
    /// as the taps reach back.
    fn conv(file: &Gguf, name: &str, x: &[Vec<f64>], dilation: usize) -> Vec<Vec<f64>> {
        let w = tensor(file, &format!("{name}.weight"));
        let b = tensor(file, &format!("{name}.bias"));
        let (inputs, outputs) = (x[0].len(), b.len());
        let taps = w.len() / inputs / outputs;
        let pad = (taps - 1) * dilation;
        (0..x.len())
            .map(|t| {
                (0..outputs)
                    .map(|o| {
                        let mut sum = b[o];
                        for k in 0..taps {
                            let Some(at) = (t + k * dilation).checked_sub(pad) else {
                                continue;
                            };
                            for i in 0..inputs {
                                sum += w[k + taps * (i + inputs * o)] * x[at][i];
                            }
                        }
                        sum
                    })
                    .collect()
            })
            .collect()
    }

    /// A transposed convolution, the model's way: the whole output, then
    /// the rows past `stride` for each input row cut from the end.
    fn transposed(file: &Gguf, name: &str, x: &[Vec<f64>], stride: usize) -> Vec<Vec<f64>> {
        let w = tensor(file, &format!("{name}.weight"));
        let b = tensor(file, &format!("{name}.bias"));
        let (inputs, outputs) = (x[0].len(), b.len());
        let taps = w.len() / inputs / outputs;
        let mut y = vec![vec![0.0; outputs]; (x.len() - 1) * stride + taps];
        for (t, row) in x.iter().enumerate() {
            for k in 0..taps {
                for o in 0..outputs {
                    for (i, value) in row.iter().enumerate() {
                        y[t * stride + k][o] += w[k + taps * (o + outputs * i)] * value;
                    }
                }
            }
        }
        y.truncate(x.len() * stride);
        y.iter_mut()
            .for_each(|row| row.iter_mut().zip(&b).for_each(|(v, b)| *v += b));
        y
    }

    /// SnakeBeta with the file's numbers.
    fn snake(file: &Gguf, name: &str, x: &mut [Vec<f64>]) {
        let alpha = tensor(file, &format!("{name}.alpha"));
        let beta = tensor(file, &format!("{name}.beta"));
        for row in x {
            for ((v, a), b) in row.iter_mut().zip(&alpha).zip(&beta) {
                *v += b * (a * *v).sin().powi(2);
            }
        }
    }

    /// RMS norm by the gains `name`.
    pub(crate) fn rms(file: &Gguf, name: &str, x: &[f64], eps: f64) -> Vec<f64> {
        let gain = tensor(file, name);
        let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        x.iter()
            .zip(&gain)
            .map(|(v, g)| v / (mean + eps).sqrt() * g)
            .collect()
    }

    /// The error function by its series, for GELU.
    fn gelu(x: f64) -> f64 {
        let z = x / std::f64::consts::SQRT_2;
        let (mut term, mut sum) = (z, z);
        for n in 1..200 {
            term *= -z * z / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        0.5 * x * (1.0 + sum * 2.0 / std::f64::consts::PI.sqrt())
    }

    /// The whole decoder over all frames at once, in double precision, as
    /// the model's `forward` runs it.
    fn oracle(projector: &Projector, family: DacFamily, codes: &[u32]) -> Vec<f64> {
        let file = projector.gguf();
        let row = |name: &str, entries: usize, index: usize| -> Vec<f64> {
            let all = tensor(file, name);
            let width = all.len() / entries;
            all[index * width..(index + 1) * width].to_vec()
        };
        let first_name = "a.gen.wav.quant.first.codebook.weight";
        let rest_name = "a.gen.wav.quant.rest.codebook.weight";
        let frames: Vec<&[u32]> = codes.chunks(3).collect();
        let first: Vec<Vec<f64>> = frames
            .iter()
            .map(|f| row(first_name, FIRST, f[0] as usize))
            .collect();
        let rest: Vec<Vec<f64>> = frames
            .iter()
            .map(|f| {
                let mut sum = row(rest_name, 2 * REST, f[1] as usize);
                let second = row(rest_name, 2 * REST, REST + f[2] as usize);
                sum.iter_mut().zip(&second).for_each(|(a, b)| *a += b);
                sum
            })
            .collect();
        let mut x: Vec<Vec<f64>> = match family {
            DacFamily::Qwen3Tts => {
                let a = apply(file, "a.gen.wav.quant.first.out_proj", &first);
                let b = apply(file, "a.gen.wav.quant.rest.out_proj", &rest);
                a.iter()
                    .zip(&b)
                    .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + b).collect())
                    .collect()
            }
            DacFamily::Fish => first
                .iter()
                .zip(&rest)
                .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + b).collect())
                .collect(),
        };
        if family == DacFamily::Qwen3Tts {
            x = conv(file, "a.gen.wav.pre_conv", &x, 1);
            x = apply(file, "a.gen.wav.tfm.in_proj", &x);
        }
        // The transformer, every frame attending to the window before it.
        let eps = f64::from(SHAPE.eps);
        let n = x.len();
        let width = x[0].len();
        let head_dim = width / SHAPE.heads;
        for i in 0..2 {
            let name = |part: &str| format!("a.gen.wav.tfm.blk.{i}.{part}");
            let h: Vec<Vec<f64>> = x
                .iter()
                .map(|r| rms(file, &name("ln1.weight"), r, eps))
                .collect();
            let turn = |rows: Vec<Vec<f64>>| -> Vec<Vec<f64>> {
                rows.into_iter()
                    .enumerate()
                    .map(|(place, mut row)| {
                        for head in row.chunks_mut(head_dim) {
                            let half = head_dim / 2;
                            for p in 0..half {
                                let angle = place as f64
                                    * SHAPE.rope_base.powf(-2.0 * p as f64 / head_dim as f64);
                                let (a, b) = (head[p], head[p + half]);
                                head[p] = a * angle.cos() - b * angle.sin();
                                head[p + half] = a * angle.sin() + b * angle.cos();
                            }
                        }
                        row
                    })
                    .collect()
            };
            let q = turn(apply(file, &name("attn_q"), &h));
            let k = turn(apply(file, &name("attn_k"), &h));
            let v = apply(file, &name("attn_v"), &h);
            let mut mixed = vec![vec![0.0; width]; n];
            for t in 0..n {
                let keys = (t + 1).saturating_sub(SHAPE.window)..t + 1;
                for head in 0..SHAPE.heads {
                    let part = |r: &Vec<f64>| r[head * head_dim..(head + 1) * head_dim].to_vec();
                    let scores: Vec<f64> = keys
                        .clone()
                        .map(|j| {
                            let (a, b) = (part(&q[t]), part(&k[j]));
                            a.iter().zip(&b).map(|(a, b)| a * b).sum::<f64>()
                                / (head_dim as f64).sqrt()
                        })
                        .collect();
                    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                    let total: f64 = weights.iter().sum();
                    for (j, w) in keys.clone().zip(&weights) {
                        for d in 0..head_dim {
                            mixed[t][head * head_dim + d] += w / total * v[j][head * head_dim + d];
                        }
                    }
                }
            }
            let o = apply(file, &name("attn_out"), &mixed);
            let scale1 = tensor(file, &name("ls1.weight"));
            for (row, o) in x.iter_mut().zip(&o) {
                for ((v, o), s) in row.iter_mut().zip(o).zip(&scale1) {
                    *v += o * s;
                }
            }
            let h: Vec<Vec<f64>> = x
                .iter()
                .map(|r| rms(file, &name("ln2.weight"), r, eps))
                .collect();
            let gate = apply(file, &name("ffn_gate"), &h);
            let up = apply(file, &name("ffn_up"), &h);
            let product: Vec<Vec<f64>> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| {
                    g.iter()
                        .zip(u)
                        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                        .collect()
                })
                .collect();
            let down = apply(file, &name("ffn_down"), &product);
            let scale2 = tensor(file, &name("ls2.weight"));
            for (row, d) in x.iter_mut().zip(&down) {
                for ((v, d), s) in row.iter_mut().zip(d).zip(&scale2) {
                    *v += d * s;
                }
            }
        }
        x = x
            .iter()
            .map(|r| rms(file, "a.gen.wav.tfm.output_norm.weight", r, eps))
            .collect();
        if family == DacFamily::Qwen3Tts {
            x = apply(file, "a.gen.wav.tfm.out_proj", &x);
        }
        // The upsampling ConvNeXt block.
        x = transposed(file, "a.gen.wav.up.blk.0.conv", &x, 2);
        let dw = tensor(file, "a.gen.wav.up.blk.0.dwconv.weight");
        let dw_bias = tensor(file, "a.gen.wav.up.blk.0.dwconv.bias");
        let channels = dw_bias.len();
        let h: Vec<Vec<f64>> = (0..x.len())
            .map(|t| {
                (0..channels)
                    .map(|c| {
                        let mut sum = dw_bias[c];
                        for k in 0..7 {
                            if let Some(at) = (t + k).checked_sub(6) {
                                sum += dw[k + 7 * c] * x[at][c];
                            }
                        }
                        sum
                    })
                    .collect()
            })
            .collect();
        let gain = tensor(file, "a.gen.wav.up.blk.0.norm.weight");
        let shift = tensor(file, "a.gen.wav.up.blk.0.norm.bias");
        let normed: Vec<Vec<f64>> = h
            .iter()
            .map(|r| {
                let mean = r.iter().sum::<f64>() / r.len() as f64;
                let var = r.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / r.len() as f64;
                r.iter()
                    .enumerate()
                    .map(|(c, v)| {
                        (v - mean) / (var + f64::from(NEXT_EPS)).sqrt() * gain[c] + shift[c]
                    })
                    .collect()
            })
            .collect();
        let mut wide = apply(file, "a.gen.wav.up.blk.0.pw1", &normed);
        wide.iter_mut()
            .for_each(|r| r.iter_mut().for_each(|v| *v = gelu(*v)));
        let narrow = apply(file, "a.gen.wav.up.blk.0.pw2", &wide);
        let gamma = tensor(file, "a.gen.wav.up.blk.0.gamma");
        for (row, d) in x.iter_mut().zip(&narrow) {
            for ((v, d), g) in row.iter_mut().zip(d).zip(&gamma) {
                *v += d * g;
            }
        }
        // The DAC.
        x = conv(file, "a.gen.wav.dac.entry", &x, 1);
        for (i, stride) in [2, 3].into_iter().enumerate() {
            let name = |part: &str| format!("a.gen.wav.dac.blk.{i}.{part}");
            snake(file, &name("snake"), &mut x);
            x = transposed(file, &name("conv"), &x, stride);
            for (j, dilation) in DILATIONS.into_iter().enumerate() {
                let unit = |part: &str| name(&format!("res.{j}.{part}"));
                let mut h = x.clone();
                snake(file, &unit("act1"), &mut h);
                h = conv(file, &unit("conv1"), &h, dilation);
                snake(file, &unit("act2"), &mut h);
                h = conv(file, &unit("conv2"), &h, 1);
                for (row, h) in x.iter_mut().zip(&h) {
                    row.iter_mut().zip(h).for_each(|(v, h)| *v += h);
                }
            }
        }
        snake(file, "a.gen.wav.dac.post_snake", &mut x);
        let wave = conv(file, "a.gen.wav.dac.post_conv", &x, 1);
        wave.iter()
            .map(|r| match family {
                DacFamily::Qwen3Tts => r[0].clamp(-1.0, 1.0),
                DacFamily::Fish => r[0].tanh(),
            })
            .collect()
    }

    /// The largest difference, relative to the largest value expected.
    fn relative(got: &[f32], expected: &[f64]) -> f64 {
        assert_eq!(got.len(), expected.len());
        let scale = expected.iter().fold(1e-9f64, |m, v| m.max(v.abs()));
        let worst = got
            .iter()
            .zip(expected)
            .fold(0.0f64, |m, (g, e)| m.max((f64::from(*g) - e).abs()));
        worst / scale
    }

    #[test]
    fn a_decoder_makes_the_wave_of_the_whole_sequence() {
        for family in [DacFamily::Qwen3Tts, DacFamily::Fish] {
            let projector = tiny(family, 3);
            let codec = Dac::bind_shaped(&projector, family, SHAPE).unwrap();
            assert_eq!((codec.groups(), codec.samples_per_frame()), (3, 12));
            // More frames than a chunk holds, so the chunks meet too.
            let codes = codes(CHUNK_FRAMES + 5, 11);
            let mut state = codec.state();
            let wave = codec.decode(&projector, &mut state, &codes).unwrap();
            let expected = oracle(&projector, family, &codes);
            let error = relative(&wave, &expected);
            assert!(error < 1e-4, "{family:?}: {error}");
            assert!(
                expected.iter().any(|v| v.abs() > 0.05),
                "a wave, not silence"
            );
        }
    }

    #[test]
    fn frames_decoded_a_few_at_a_time_make_the_same_wave() {
        let family = DacFamily::Qwen3Tts;
        let projector = tiny(family, 5);
        let codec = Dac::bind_shaped(&projector, family, SHAPE).unwrap();
        let codes = codes(9, 13);
        let whole = codec
            .decode(&projector, &mut codec.state(), &codes)
            .unwrap();
        for pieces in [[1, 1, 1, 1, 1, 1, 1, 1, 1], [2, 3, 1, 1, 2, 0, 0, 0, 0]] {
            let mut state = codec.state();
            let (mut wave, mut at) = (Vec::new(), 0);
            for frames in pieces.into_iter().filter(|&f| f > 0) {
                let part = &codes[at * 3..(at + frames) * 3];
                wave.extend(codec.decode(&projector, &mut state, part).unwrap());
                at += frames;
            }
            let wave_whole: Vec<f64> = whole.iter().map(|&v| f64::from(v)).collect();
            assert!(relative(&wave, &wave_whole) < 1e-5, "{pieces:?}");
        }
    }

    #[test]
    fn codes_are_checked_against_their_tables() {
        let projector = tiny(DacFamily::Qwen3Tts, 7);
        let codec = Dac::bind_shaped(&projector, DacFamily::Qwen3Tts, SHAPE).unwrap();
        let mut state = codec.state();
        assert!(codec.decode(&projector, &mut state, &[0, 0]).is_err());
        let bad = [FIRST as u32, 0, 0];
        assert!(codec.decode(&projector, &mut state, &bad).is_err());
        // Fish S2's codes past a table are its last entry, as llama.cpp
        // keeps them.
        let projector = tiny(DacFamily::Fish, 7);
        let codec = Dac::bind_shaped(&projector, DacFamily::Fish, SHAPE).unwrap();
        let past = [0, 2, REST as u32 + 40];
        let last = [0, 2, REST as u32 - 1];
        let a = codec.decode(&projector, &mut codec.state(), &past).unwrap();
        let b = codec.decode(&projector, &mut codec.state(), &last).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn broken_decoders_are_refused() {
        let projector = tiny(DacFamily::Qwen3Tts, 9);
        // A Qwen3-TTS file read as Fish's has tables too narrow for its
        // transformer.
        assert!(Dac::bind_shaped(&projector, DacFamily::Fish, SHAPE).is_err());
        // Heads that do not divide the blocks' maps.
        let odd = Shape { heads: 3, ..SHAPE };
        assert!(Dac::bind_shaped(&projector, DacFamily::Qwen3Tts, odd).is_err());
        // A file without the decoder's tensors.
        let other = super::super::super::projector::tests::tiny();
        assert!(Dac::bind(&other, DacFamily::Qwen3Tts).is_err());
    }

    #[test]
    fn a_matrix_stored_by_inputs_multiplies() {
        let projector = tiny(DacFamily::Fish, 1);
        let mut rng = Rng(21);
        // Partial panels and blocks of rows and of inputs.
        for (n, inputs, outputs) in [(1, 3, 5), (200, 300, 70), (7, 64, 96)] {
            let weights = rng.floats(inputs * outputs, -1.0, 1.0);
            let x = rng.floats(n * inputs, -1.0, 1.0);
            for ty in [TensorType::F32, TensorType::F16, TensorType::Q8_0] {
                if ty == TensorType::Q8_0 && outputs % 32 != 0 {
                    continue;
                }
                let bytes: Vec<u8> = weights
                    .chunks(outputs)
                    .flat_map(|row| store(ty, row))
                    .collect();
                let mut held = vec![0.0f32; weights.len()];
                for (row, out) in bytes
                    .chunks(ty.row_bytes(outputs).unwrap())
                    .zip(held.chunks_mut(outputs))
                {
                    dequantize_row(ty, row, out);
                }
                let matrix = Matrix {
                    ty,
                    rows: inputs,
                    cols: outputs,
                    offset: 0,
                    row_bytes: ty.row_bytes(outputs).unwrap(),
                };
                let mut out = vec![0.0f32; n * outputs];
                multiply_columns(&projector, &bytes, &x, &matrix, &mut out);
                for r in 0..n {
                    for j in 0..outputs {
                        let expected: f64 = (0..inputs)
                            .map(|i| {
                                f64::from(x[r * inputs + i]) * f64::from(held[i * outputs + j])
                            })
                            .sum();
                        let got = f64::from(out[r * outputs + j]);
                        let close = (got - expected).abs() < 1e-4 * (1.0 + expected.abs());
                        assert!(close, "{ty:?} {n} {inputs} {outputs}: {got} {expected}");
                    }
                }
            }
        }
    }

    /// A row of weights as `ty` stores it: floats, half floats, or Q8_0's
    /// blocks of a half-float scale and 32 signed bytes.
    fn store(ty: TensorType, row: &[f32]) -> Vec<u8> {
        use crate::tensor::f16::{f16_to_f32, f32_to_f16};
        match ty {
            TensorType::F32 => row.iter().flat_map(|v| v.to_le_bytes()).collect(),
            TensorType::F16 => row
                .iter()
                .flat_map(|v| f32_to_f16(*v).to_le_bytes())
                .collect(),
            _ => row
                .chunks(32)
                .flat_map(|block| {
                    let max = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let scale = f32_to_f16(max / 127.0);
                    let mut bytes = scale.to_le_bytes().to_vec();
                    let step = f16_to_f32(scale);
                    bytes.extend(
                        block
                            .iter()
                            .map(|v| (v / step).round().clamp(-127.0, 127.0) as i8 as u8),
                    );
                    bytes
                })
                .collect(),
        }
    }
}
