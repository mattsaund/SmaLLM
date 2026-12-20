//! VoxCPM2's AudioVAE: a causal decoder that makes 48 kHz sound of latents,
//! 25 rows of 64 a second, and a causal encoder that makes those latents of
//! 16 kHz sound, with which VoxCPM2 clones a voice.
//!
//! ```text
//! decoder                                     encoder
//! x = conv1(depthwise7(latents))  2048 ch.    x = conv7(samples)          128 ch.
//! for each stride s of 8, 6, 5, 2, 2, 2:      for each stride s of 2, 5, 8, 8:
//!     x = x * scale + bias                        x += unit(x, d) for d = 1, 3, 9
//!     x = up_s(snake(x))    half the ch.          x = down_s(snake(x))    twice the ch.
//!     x += unit(x, d)       for d = 1, 3, 9   latents = conv3(x)          64 ch.
//! wave = tanh(conv7(snake(x)))
//!
//! unit(x, d) = conv1(snake(depthwise7_d(snake(x))))
//! ```
//!
//! Every convolution is causal (`waveconv.rs`). `depthwise7_d` has seven taps
//! `d` rows apart, `up_s` is a transposed convolution that makes `s` rows of
//! each, and `down_s` one that makes a row of `s`. The scale and bias of
//! each block of the decoder are those of the rate it makes, 48 kHz, which
//! llama.cpp's converter picks from the model's table. This follows
//! `voxcpm/modules/audiovae/audio_vae_v2.py` of the VoxCPM package, as
//! llama.cpp's graphs do (`voxcpm2-gen.cpp`, `voxcpm2-spkenc.cpp`).

use super::super::Projector;
use super::waveconv::{Conv, Snake, UpConv};
use crate::error::{Error, Result};

/// The dilations of the three residual units of each block.
const DILATIONS: [usize; 3] = [1, 3, 9];

/// The tensors of the decoder and of the encoder.
const DECODER: &str = "a.gen.vae";
const ENCODER: &str = "a.vae.enc";

/// A residual unit: `x += conv1(snake(depthwise(snake(x))))`.
struct Unit {
    snake1: Snake,
    around: Conv,
    snake2: Snake,
    mix: Conv,
}

impl Unit {
    /// Binds the unit `{name}` of `channels`, whose depthwise taps are
    /// `dilation` rows apart.
    fn bind(projector: &Projector, name: &str, channels: usize, dilation: usize) -> Result<Unit> {
        Ok(Unit {
            snake1: Snake::bind(projector, &format!("{name}.snake1"), channels)?,
            around: Conv::depthwise(projector, &format!("{name}.conv1"), channels, dilation)?,
            snake2: Snake::bind(projector, &format!("{name}.snake2"), channels)?,
            mix: Conv::dense(
                projector,
                &format!("{name}.conv2"),
                channels,
                channels,
                1,
                1,
            )?,
        })
    }

    /// Adds the unit's output to the rows `x`, in place. `carried` holds the
    /// rows of its depthwise convolution from the piece before.
    fn add(&self, projector: &Projector, x: &mut [f32], carried: &mut Vec<f32>) {
        let mut h = x.to_vec();
        self.snake1.apply(projector, &mut h);
        let mut h = self.around.causal(projector, &h, carried);
        self.snake2.apply(projector, &mut h);
        let h = self.mix.causal(projector, &h, &mut Vec::new());
        x.iter_mut().zip(&h).for_each(|(x, h)| *x += h);
    }
}

/// A block of the decoder: the rate's scale and bias, the upsampler, and
/// three residual units.
struct UpBlock {
    scale: Vec<f32>,
    bias: Vec<f32>,
    snake: Snake,
    up: UpConv,
    units: Vec<Unit>,
}

/// A block of the encoder: three residual units and the downsampler.
struct DownBlock {
    units: Vec<Unit>,
    snake: Snake,
    down: Conv,
}

/// What a residual unit's depthwise convolution or a block's resampler
/// carries from one piece of a signal to the next, for each block.
#[derive(Default)]
struct BlockCarry {
    sampler: Vec<f32>,
    units: [Vec<f32>; 3],
}

/// What the decoder carries from one piece of latents to the next, so that
/// latents decoded a piece at a time make the sound of them decoded at
/// once.
#[derive(Default)]
pub struct DecoderCarry {
    input: Vec<f32>,
    blocks: Vec<BlockCarry>,
    output: Vec<f32>,
}

/// The decoder of the AudioVAE.
pub struct Decoder {
    latent: usize,
    input_around: Conv,
    input: Conv,
    blocks: Vec<UpBlock>,
    post: Snake,
    output: Conv,
    /// The samples each latent makes: the product of the strides.
    samples_per_latent: usize,
}

impl Decoder {
    /// Binds the decoder under `a.gen.vae.` of `projector`, whose blocks are
    /// as many as the file has, each as wide as its tensors say. Its
    /// latents are 64 wide in VoxCPM2's file.
    pub fn bind(projector: &Projector) -> Result<Decoder> {
        let name = |part: &str| format!("{DECODER}.{part}");
        let latent = channels_of(projector, &name("conv_in_dw.weight"))?;
        let input_around = Conv::depthwise(projector, &name("conv_in_dw"), latent, 1)?;
        let width = projector
            .gguf()
            .tensor(&name("conv_in.weight"))
            .and_then(|tensor| tensor.dims.get(2).copied())
            .ok_or_else(|| Error::format(format!("missing tensor: {}", name("conv_in.weight"))))?;
        let input = Conv::dense(projector, &name("conv_in"), latent, width, 1, 1)?;
        let (mut blocks, mut channels, mut samples_per_latent) = (Vec::new(), width, 1);
        while let Some(tensor) = projector
            .gguf()
            .tensor(&name(&format!("blk.{}.up.weight", blocks.len())))
        {
            let block = |part: &str| name(&format!("blk.{}.{part}", blocks.len()));
            let outputs = tensor.dims.get(1).copied().unwrap_or(0);
            let up = UpConv::bind(projector, &block("up"), channels, outputs)?;
            let units = DILATIONS
                .iter()
                .enumerate()
                .map(|(index, &dilation)| {
                    Unit::bind(
                        projector,
                        &block(&format!("res.{index}")),
                        outputs,
                        dilation,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            samples_per_latent *= up.stride();
            blocks.push(UpBlock {
                scale: projector.vector(&block("sr_scale"), channels)?,
                bias: projector.vector(&block("sr_bias"), channels)?,
                snake: Snake::bind(projector, &block("snake"), channels)?,
                up,
                units,
            });
            channels = outputs;
        }
        if blocks.is_empty() {
            return Err(Error::format("the AudioVAE's decoder has no blocks"));
        }
        let output = Conv::dense(projector, &name("conv_out"), channels, 1, 1, 1)?;
        Ok(Decoder {
            latent,
            input_around,
            input,
            blocks,
            post: Snake::bind(projector, &name("post_snake"), channels)?,
            output,
            samples_per_latent,
        })
    }

    /// The samples of sound that each latent makes.
    pub fn samples_per_latent(&self) -> usize {
        self.samples_per_latent
    }

    /// A carry for a new sound, of zeros.
    pub fn carry(&self) -> DecoderCarry {
        let mut carry = DecoderCarry::default();
        carry
            .blocks
            .resize_with(self.blocks.len(), BlockCarry::default);
        carry
    }

    /// The sound of `latents`, rows of [`latent`](Self::latent) floats, which
    /// go on from those `carry` was left by: [`samples_per_latent`] samples
    /// each, between -1 and 1.
    ///
    /// [`samples_per_latent`]: Self::samples_per_latent
    pub fn decode(
        &self,
        projector: &Projector,
        carry: &mut DecoderCarry,
        latents: &[f32],
    ) -> Result<Vec<f32>> {
        if latents.len() % self.latent != 0 || carry.blocks.len() != self.blocks.len() {
            return Err(Error::invalid(format!(
                "the AudioVAE decodes rows of {} latents",
                self.latent
            )));
        }
        let x = self
            .input_around
            .causal(projector, latents, &mut carry.input);
        let mut x = self.input.causal(projector, &x, &mut Vec::new());
        for (block, carried) in self.blocks.iter().zip(&mut carry.blocks) {
            let channels = block.scale.len();
            for row in x.chunks_exact_mut(channels) {
                for ((value, scale), bias) in row.iter_mut().zip(&block.scale).zip(&block.bias) {
                    *value = *value * scale + bias;
                }
            }
            block.snake.apply(projector, &mut x);
            x = block.up.causal(projector, &x, &mut carried.sampler);
            for (unit, carried) in block.units.iter().zip(&mut carried.units) {
                unit.add(projector, &mut x, carried);
            }
        }
        self.post.apply(projector, &mut x);
        let mut wave = self.output.causal(projector, &x, &mut carry.output);
        wave.iter_mut().for_each(|value| *value = value.tanh());
        Ok(wave)
    }
}

/// What the encoder carries from one piece of sound to the next.
#[derive(Default)]
pub struct EncoderCarry {
    input: Vec<f32>,
    blocks: Vec<BlockCarry>,
    output: Vec<f32>,
}

/// The encoder of the AudioVAE, which VoxCPM2 clones a voice with.
pub struct Encoder {
    input: Conv,
    blocks: Vec<DownBlock>,
    output: Conv,
    /// The samples of each latent: the product of the strides.
    samples_per_latent: usize,
    latent: usize,
}

impl Encoder {
    /// Binds the encoder under `a.vae.enc.` of `projector`, whose blocks are
    /// as many as the file has.
    pub fn bind(projector: &Projector) -> Result<Encoder> {
        let name = |part: &str| format!("{ENCODER}.{part}");
        let width = projector
            .gguf()
            .tensor(&name("conv_in.weight"))
            .and_then(|tensor| tensor.dims.get(2).copied())
            .ok_or_else(|| Error::format(format!("missing tensor: {}", name("conv_in.weight"))))?;
        let input = Conv::dense(projector, &name("conv_in"), 1, width, 1, 1)?;
        let (mut blocks, mut channels, mut samples_per_latent) = (Vec::new(), width, 1);
        while let Some(tensor) = projector
            .gguf()
            .tensor(&name(&format!("blk.{}.down.weight", blocks.len())))
        {
            let block = |part: &str| name(&format!("blk.{}.{part}", blocks.len()));
            let (taps, outputs) = (
                tensor.dims.first().copied().unwrap_or(0),
                tensor.dims.get(2).copied().unwrap_or(0),
            );
            let stride = taps / 2;
            let units = DILATIONS
                .iter()
                .enumerate()
                .map(|(index, &dilation)| {
                    Unit::bind(
                        projector,
                        &block(&format!("res.{index}")),
                        channels,
                        dilation,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            blocks.push(DownBlock {
                units,
                snake: Snake::bind(projector, &block("snake"), channels)?,
                down: Conv::dense(
                    projector,
                    &block("down"),
                    channels,
                    outputs,
                    1,
                    stride.max(1),
                )?,
            });
            samples_per_latent *= stride.max(1);
            channels = outputs;
        }
        if blocks.is_empty() {
            return Err(Error::format("the AudioVAE's encoder has no blocks"));
        }
        let latent = projector
            .gguf()
            .tensor(&name("fc_mu.weight"))
            .and_then(|tensor| tensor.dims.get(2).copied())
            .unwrap_or(0);
        let output = Conv::dense(projector, &name("fc_mu"), channels, latent, 1, 1)?;
        Ok(Encoder {
            input,
            blocks,
            output,
            samples_per_latent,
            latent,
        })
    }

    /// The samples of sound that make a latent.
    pub fn samples_per_latent(&self) -> usize {
        self.samples_per_latent
    }

    /// The width of a latent.
    pub fn latent(&self) -> usize {
        self.latent
    }

    /// A carry for a new sound, of zeros.
    pub fn carry(&self) -> EncoderCarry {
        let mut carry = EncoderCarry::default();
        carry
            .blocks
            .resize_with(self.blocks.len(), BlockCarry::default);
        carry
    }

    /// The latents of `samples`, 16 kHz sound that goes on from what `carry`
    /// was left by, a whole number of latents long: rows of
    /// [`latent`](Self::latent) floats, the means of what the encoder
    /// predicts, as VoxCPM2 takes them.
    pub fn encode(
        &self,
        projector: &Projector,
        carry: &mut EncoderCarry,
        samples: &[f32],
    ) -> Result<Vec<f32>> {
        if samples.len() % self.samples_per_latent != 0 || carry.blocks.len() != self.blocks.len() {
            return Err(Error::invalid(format!(
                "the AudioVAE encodes whole latents of {} samples",
                self.samples_per_latent
            )));
        }
        let mut x = self.input.causal(projector, samples, &mut carry.input);
        for (block, carried) in self.blocks.iter().zip(&mut carry.blocks) {
            for (unit, carried) in block.units.iter().zip(&mut carried.units) {
                unit.add(projector, &mut x, carried);
            }
            block.snake.apply(projector, &mut x);
            x = block.down.causal(projector, &x, &mut carried.sampler);
        }
        Ok(self.output.causal(projector, &x, &mut carry.output))
    }
}

/// The channels of the depthwise convolution `name`, its last dimension.
fn channels_of(projector: &Projector, name: &str) -> Result<usize> {
    projector
        .gguf()
        .tensor(name)
        .and_then(|tensor| tensor.dims.last().copied())
        .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
}
