//! Oobleck, the decoder of Stable Audio's VAE, which makes sound of rows of
//! latents. YuE2's songs come out of one, and MiniMax Music 3's. The decoder
//! of Higgs Audio V2's codec is one too, through which Reverb speaks.
//!
//! ```text
//! x = conv7(latents)                  after conv1 in MiniMax Music 3
//! for each stride s:
//!     x = up_s(snake(x))              s rows of each, in fewer channels
//!     x += unit(x, d)                 for d = 1, 3, 9
//! wave = conv7(snake(x))              a float a channel of the sound
//!
//! unit(x, d) = conv1(snake(conv7_d(snake(x))))
//! ```
//!
//! Every convolution is centered (`waveconv.rs`): `conv7_d` reads three rows
//! `d` apart on each side of a row. A few latents on each side of one are all
//! that its sound depends on, which YuE's code and llama.cpp use to decode a
//! long song in tiles that overlap, and throw the overlaps away. This decodes
//! the latents a few at a time without any overlap. Each layer keeps the last
//! rows it read and gives the rows out that it can, so the pieces together
//! are the song decoded at once, for the work of one pass and the memory of
//! one piece.
//!
//! This follows `OobleckDecoder` in YuE2's `modeling_vae.py`, as llama.cpp's
//! `snake-vae.cpp` does. MiniMax Music 3's vocoder is the same decoder with a
//! layer before it. The upsamplers of Higgs Audio V2's keep a signal whole,
//! those of an odd stride too ([`Oobleck::whole`]).

use super::super::Projector;
use super::waveconv::{Conv, Snake, UpConv};
use crate::error::{Error, Result};

/// The dilations of the three residual units of each block.
pub(super) const DILATIONS: [usize; 3] = [1, 3, 9];

/// The tensors of the decoder.
const NAME: &str = "a.gen.vae";

/// A residual unit: `x += conv1(snake(conv7_d(snake(x))))`. The encoder of
/// Higgs Audio V2's codec has them too (`higgs.rs`).
pub(super) struct Unit {
    snake1: Snake,
    around: Conv,
    snake2: Snake,
    mix: Conv,
}

/// What a residual unit keeps between two pieces: the rows its convolution
/// still reads, and the rows it has read but not added to yet.
#[derive(Default)]
pub(super) struct UnitState {
    around: Option<Vec<f32>>,
    waiting: Vec<f32>,
}

impl Unit {
    /// Binds the unit `{name}` of `channels`, whose taps are `dilation` rows
    /// apart.
    fn bind(projector: &Projector, name: &str, channels: usize, dilation: usize) -> Result<Unit> {
        Unit::bind_by(projector, name, channels, dilation, &|name, dilation| {
            Conv::dense(projector, name, channels, channels, dilation, 1)
        })
    }

    /// [`bind`](Self::bind), where `conv` binds a convolution by its name and
    /// its dilation, for files that keep them in another order.
    pub(super) fn bind_by(
        projector: &Projector,
        name: &str,
        channels: usize,
        dilation: usize,
        conv: &dyn Fn(&str, usize) -> Result<Conv>,
    ) -> Result<Unit> {
        let conv = |part: &str, dilation: usize| {
            let name = format!("{name}.{part}");
            let bound = conv(&name, dilation)?;
            match bound.is_centered() && bound.outputs() == channels {
                true => Ok(bound),
                false => Err(Error::format(format!("{name} does not fit its unit"))),
            }
        };
        let mix = conv("conv2", 1)?;
        if mix.taps() != 1 {
            return Err(Error::format(format!("{name}.conv2 has several taps")));
        }
        Ok(Unit {
            snake1: Snake::bind(projector, &format!("{name}.snake1"), channels)?,
            around: conv("conv1", dilation)?,
            snake2: Snake::bind(projector, &format!("{name}.snake2"), channels)?,
            mix,
        })
    }

    /// The rows out that `piece` completes: those that waited and those of
    /// `piece`, each with the unit's output added, as far as it goes.
    pub(super) fn run(
        &self,
        projector: &Projector,
        piece: Vec<f32>,
        state: &mut UnitState,
        last: bool,
    ) -> Vec<f32> {
        let mut h = piece.clone();
        self.snake1.apply(projector, &mut h);
        let mut h = self.around.centered(projector, &h, &mut state.around, last);
        self.snake2.apply(projector, &mut h);
        let mut out = self.mix.centered(projector, &h, &mut None, false);
        // The rows of `out` are those that have waited longest.
        let mut x = std::mem::take(&mut state.waiting);
        match x.is_empty() {
            true => x = piece,
            false => x.extend_from_slice(&piece),
        }
        out.iter_mut().zip(&x).for_each(|(out, x)| *out += x);
        x.drain(..out.len());
        state.waiting = x;
        out
    }
}

/// A block: the upsampler and three residual units.
struct Block {
    snake: Snake,
    up: UpConv,
    units: Vec<Unit>,
}

/// What a block keeps between two pieces.
#[derive(Default)]
struct BlockState {
    up: Option<Vec<f32>>,
    units: Vec<UnitState>,
}

/// Where the decoder is in a signal: what each layer keeps of it.
#[derive(Default)]
pub struct OobleckState {
    input: Option<Vec<f32>>,
    blocks: Vec<BlockState>,
    output: Option<Vec<f32>>,
}

/// The decoder.
pub struct Oobleck {
    /// MiniMax Music 3's map of each row of latents to the first layer's.
    map: Option<Conv>,
    input: Conv,
    blocks: Vec<Block>,
    post: Snake,
    output: Conv,
    latent: usize,
    channels: usize,
}

impl Oobleck {
    /// Binds the decoder of `projector`. The latents' width, the channels of
    /// the layers and the strides come from its tensors.
    pub fn bind(projector: &Projector) -> Result<Oobleck> {
        // `[taps, inputs, outputs]` of a convolution.
        let dims = |part: &str| -> Result<(usize, usize)> {
            let name = format!("{NAME}.{part}.weight");
            let tensor = projector.gguf().tensor(&name);
            let tensor = tensor.ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
            match tensor.shape() {
                Some([_, inputs, outputs]) => Ok((inputs, outputs)),
                None => Err(Error::format(format!("{name} is no convolution"))),
            }
        };
        let bind = |part: &str| -> Result<(Conv, usize, usize)> {
            let (inputs, outputs) = dims(part)?;
            let conv = centered(projector, &format!("{NAME}.{part}"), inputs, outputs, 1)?;
            Ok((conv, inputs, outputs))
        };
        let first = format!("{NAME}.in_proj.weight");
        let map = match projector.gguf().tensor(&first) {
            Some(_) => Some(bind("in_proj")?),
            None => None,
        };
        let (input, reads, mut width) = bind("conv_in")?;
        let latent = match &map {
            Some((_, latent, mapped)) if *mapped == reads => *latent,
            Some(_) => return Err(Error::format("the decoder's first layers do not fit")),
            None => reads,
        };
        let mut blocks = Vec::new();
        while let Some(up) = {
            let name = format!("{NAME}.blk.{}.up.weight", blocks.len());
            projector.gguf().tensor(&name)
        } {
            let name = format!("{NAME}.blk.{}", blocks.len());
            // A transposed convolution keeps its outputs before its inputs.
            let Some([_, narrow, wide]) = up.shape() else {
                return Err(Error::format(format!("{name}.up is no convolution")));
            };
            if wide != width || narrow == 0 {
                return Err(Error::format(format!("{name}.up has other channels")));
            }
            let units = DILATIONS.iter().enumerate().map(|(index, &dilation)| {
                Unit::bind(projector, &format!("{name}.res.{index}"), narrow, dilation)
            });
            blocks.push(Block {
                snake: Snake::bind(projector, &format!("{name}.snake"), width)?,
                up: UpConv::bind(projector, &format!("{name}.up"), width, narrow)?,
                units: units.collect::<Result<_>>()?,
            });
            width = narrow;
        }
        let (output, reads, channels) = bind("conv_out")?;
        if blocks.is_empty() || reads != width {
            return Err(Error::format("the decoder's last layers do not fit"));
        }
        Ok(Oobleck {
            map: map.map(|(map, ..)| map),
            input,
            blocks,
            post: Snake::bind(projector, &format!("{NAME}.post_snake"), width)?,
            output,
            latent,
            channels,
        })
    }

    /// The same decoder with upsamplers that keep a signal whole
    /// ([`UpConv::whole`]): a signal has all the samples of
    /// [`samples_per_latent`](Self::samples_per_latent) then.
    pub fn whole(mut self) -> Oobleck {
        let blocks = self.blocks.into_iter().map(|block| Block {
            up: block.up.whole(),
            ..block
        });
        self.blocks = blocks.collect();
        self
    }

    /// The width of a row of latents.
    pub fn latent(&self) -> usize {
        self.latent
    }

    /// The channels of the sound.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The samples a row of latents makes, in each channel: the product of
    /// the strides. A signal as a whole has a few less: an upsampler of an odd
    /// stride makes one row less than that for all it reads, unless it is
    /// [`whole`](Self::whole), and the ones after it make several samples of a
    /// row.
    pub fn samples_per_latent(&self) -> usize {
        self.blocks.iter().map(|block| block.up.stride()).product()
    }

    /// The samples that `rows` rows of latents make in each channel.
    #[cfg(test)]
    pub fn samples_of(&self, rows: usize) -> usize {
        self.blocks.iter().fold(rows, |rows, block| {
            let stride = block.up.stride();
            let lost = if block.up.is_whole() { 0 } else { stride % 2 };
            (rows * stride).saturating_sub(lost)
        })
    }

    /// The sound of `piece`, rows of latents that go on from those before:
    /// the samples it completes, a row of the channels each, which come some
    /// latents late. The `last` piece gives all that are left. `state` is
    /// [`OobleckState::default`] before the first piece. Any way to cut the
    /// latents gives the same sound.
    pub fn decode(
        &self,
        projector: &Projector,
        piece: &[f32],
        state: &mut OobleckState,
        last: bool,
    ) -> Result<Vec<f32>> {
        if piece.len() % self.latent != 0 {
            return Err(Error::invalid(format!(
                "this decoder reads rows of {} latents",
                self.latent
            )));
        }
        state
            .blocks
            .resize_with(self.blocks.len(), BlockState::default);
        let mapped = self
            .map
            .as_ref()
            .map(|map| map.centered(projector, piece, &mut None, false));
        let piece = mapped.as_deref().unwrap_or(piece);
        let mut x = self
            .input
            .centered(projector, piece, &mut state.input, last);
        for (block, state) in self.blocks.iter().zip(&mut state.blocks) {
            state
                .units
                .resize_with(block.units.len(), UnitState::default);
            block.snake.apply(projector, &mut x);
            x = block.up.centered(projector, &x, &mut state.up, last);
            for (unit, state) in block.units.iter().zip(&mut state.units) {
                x = unit.run(projector, x, state, last);
            }
        }
        self.post.apply(projector, &mut x);
        Ok(self.output.centered(projector, &x, &mut state.output, last))
    }
}

/// Binds the convolution `{name}`, which must be one that is centered.
fn centered(
    projector: &Projector,
    name: &str,
    inputs: usize,
    outputs: usize,
    dilation: usize,
) -> Result<Conv> {
    let conv = Conv::dense(projector, name, inputs, outputs, dilation, 1)?;
    match conv.is_centered() {
        true => Ok(conv),
        false => Err(Error::format(format!("{name} has no tap in its middle"))),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::testing::Rng;

    /// The channels of the layers of the tests' decoder, and its strides: an
    /// odd one first, as YuE2's has among its own.
    const WIDTHS: [usize; 3] = [6, 5, 4];
    const STRIDES: [usize; 2] = [3, 2];

    /// Adds the tensors of a small decoder of `latent` wide rows to `file`,
    /// which makes sound of `channels`: with a map before it, as MiniMax
    /// Music 3 has one, and a bias at the end, or as YuE2's is.
    pub(crate) fn tiny_tensors(
        file: &mut Builder,
        rng: &mut Rng,
        latent: usize,
        channels: usize,
        mapped: bool,
    ) {
        let layers = (WIDTHS, STRIDES);
        tensors_of(file, rng, (latent, channels), mapped, layers);
    }

    /// [`tiny_tensors`] with the channels of the layers and the strides
    /// between them.
    pub(crate) fn tensors_of(
        file: &mut Builder,
        rng: &mut Rng,
        (latent, channels): (usize, usize),
        mapped: bool,
        (widths, strides): ([usize; 3], [usize; 2]),
    ) {
        let mut floats = |name: &str, dims: &[usize], scale: f32| {
            let count = dims.iter().product();
            let dims: Vec<u64> = dims.iter().map(|&dim| dim as u64).collect();
            file.tensor_f32(
                &format!("a.gen.vae.{name}"),
                &dims,
                &rng.floats(count, -scale, scale),
            );
        };
        let mut reads = latent;
        if mapped {
            floats("in_proj.weight", &[1, latent, 7], 0.6);
            floats("in_proj.bias", &[7], 0.2);
            reads = 7;
        }
        floats("conv_in.weight", &[7, reads, widths[0]], 0.4);
        floats("conv_in.bias", &[widths[0]], 0.2);
        for (block, stride) in strides.into_iter().enumerate() {
            let (wide, narrow) = (widths[block], widths[block + 1]);
            let name = |part: &str| format!("blk.{block}.{part}");
            floats(&name("snake.alpha"), &[wide], 2.0);
            floats(&name("snake.beta"), &[wide], 0.5);
            floats(&name("up.weight"), &[2 * stride, narrow, wide], 0.4);
            floats(&name("up.bias"), &[narrow], 0.2);
            for unit in 0..DILATIONS.len() {
                let name = |part: &str| name(&format!("res.{unit}.{part}"));
                for (index, taps) in [(1, 7), (2, 1)] {
                    floats(&name(&format!("snake{index}.alpha")), &[narrow], 2.0);
                    floats(&name(&format!("snake{index}.beta")), &[narrow], 0.5);
                    let dims = [taps, narrow, narrow];
                    floats(&name(&format!("conv{index}.weight")), &dims, 0.2);
                    floats(&name(&format!("conv{index}.bias")), &[narrow], 0.1);
                }
            }
        }
        floats("post_snake.alpha", &[widths[2]], 2.0);
        floats("post_snake.beta", &[widths[2]], 0.5);
        floats("conv_out.weight", &[7, widths[2], channels], 0.3);
        if mapped {
            floats("conv_out.bias", &[channels], 0.1);
        }
    }

    /// The file of such a decoder.
    fn tiny(latent: usize, channels: usize, mapped: bool) -> Projector {
        let mut file = Builder::new();
        file.string("general.architecture", "clip");
        file.bool("clip.has_gen_audio_encoder", true);
        file.string("clip.gen.audio.projector_type", "yue2_gen");
        tiny_tensors(&mut file, &mut Rng(77), latent, channels, mapped);
        Projector::from_gguf(Gguf::from_bytes(file.build()).unwrap(), 3).unwrap()
    }

    /// The decoder in doubles, from its definition, over all of a signal of
    /// channels, each a list of its rows. The flag says whether its upsamplers
    /// keep a signal whole.
    struct Oracle<'a>(&'a Projector, bool);

    impl Oracle<'_> {
        fn tensor(&self, name: &str) -> Option<([usize; 3], Vec<f64>)> {
            let name = format!("a.gen.vae.{name}");
            let tensor = self.0.gguf().tensor(&name)?;
            let values = self.0.vector(&name, tensor.n_elements()).unwrap();
            let values = values.into_iter().map(f64::from).collect();
            Some((tensor.shape().unwrap(), values))
        }

        fn bias(&self, name: &str, output: usize) -> f64 {
            let bias = self.tensor(&format!("{name}.bias"));
            bias.map_or(0.0, |(_, values)| values[output])
        }

        /// PyTorch's `Conv1d` that keeps the length.
        fn conv(&self, name: &str, x: &[Vec<f64>], dilation: usize) -> Vec<Vec<f64>> {
            let (dims, weights) = self.tensor(&format!("{name}.weight")).unwrap();
            let [taps, inputs, outputs] = dims[..] else {
                panic!()
            };
            let rows = x[0].len();
            let half = (taps - 1) * dilation / 2;
            let row = |output: usize, row: usize| {
                let mut sum = self.bias(name, output);
                for (input, x) in x.iter().enumerate() {
                    for tap in 0..taps {
                        let at = (row + tap * dilation).checked_sub(half);
                        let value = at.and_then(|at| x.get(at)).copied().unwrap_or(0.0);
                        sum += weights[(output * inputs + input) * taps + tap] * value;
                    }
                }
                sum
            };
            (0..outputs)
                .map(|output| (0..rows).map(|at| row(output, at)).collect())
                .collect()
        }

        /// PyTorch's `ConvTranspose1d` of twice as many taps as its stride
        /// and a padding of half the stride, rounded up. To keep the signal
        /// whole it has an output padding of one where the stride is odd.
        fn up(&self, name: &str, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
            let (dims, weights) = self.tensor(&format!("{name}.weight")).unwrap();
            let [taps, outputs, _] = dims[..] else {
                panic!()
            };
            let (stride, rows) = (taps / 2, x[0].len());
            let cut = stride.div_ceil(2);
            let channel = |output: usize| {
                let mut full = vec![self.bias(name, output); (rows + 1) * stride];
                for (input, x) in x.iter().enumerate() {
                    for (row, value) in x.iter().enumerate() {
                        for tap in 0..taps {
                            full[row * stride + tap] +=
                                weights[(input * outputs + output) * taps + tap] * value;
                        }
                    }
                }
                let padding = if self.1 { stride % 2 } else { 0 };
                full[cut..full.len() - cut + padding].to_vec()
            };
            (0..outputs).map(channel).collect()
        }

        fn snake(&self, name: &str, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
            let (_, alpha) = self.tensor(&format!("{name}.alpha")).unwrap();
            let (_, beta) = self.tensor(&format!("{name}.beta")).unwrap();
            let channel = |(x, (alpha, beta)): (&Vec<f64>, (&f64, &f64))| {
                x.iter()
                    .map(|x| x + beta * (alpha * x).sin().powi(2))
                    .collect()
            };
            x.iter().zip(alpha.iter().zip(&beta)).map(channel).collect()
        }

        fn decode(&self, latents: &[Vec<f64>]) -> Vec<Vec<f64>> {
            let mut x = latents.to_vec();
            if self.tensor("in_proj.weight").is_some() {
                x = self.conv("in_proj", &x, 1);
            }
            x = self.conv("conv_in", &x, 1);
            for block in 0..STRIDES.len() {
                x = self.snake(&format!("blk.{block}.snake"), &x);
                x = self.up(&format!("blk.{block}.up"), &x);
                for (unit, dilation) in DILATIONS.into_iter().enumerate() {
                    let name = |part: &str| format!("blk.{block}.res.{unit}.{part}");
                    let mut h = self.snake(&name("snake1"), &x);
                    h = self.conv(&name("conv1"), &h, dilation);
                    h = self.snake(&name("snake2"), &h);
                    h = self.conv(&name("conv2"), &h, 1);
                    for (x, h) in x.iter_mut().zip(&h) {
                        x.iter_mut().zip(h).for_each(|(x, h)| *x += h);
                    }
                }
            }
            x = self.snake("post_snake", &x);
            self.conv("conv_out", &x, 1)
        }
    }

    #[test]
    fn sound_follows_its_definition_however_the_latents_are_cut() {
        for (latent, channels, mapped, whole) in [
            (3, 2, false, false),
            (4, 1, true, false),
            (4, 1, false, true),
        ] {
            let projector = tiny(latent, channels, mapped);
            let mut decoder = Oobleck::bind(&projector).unwrap();
            if whole {
                decoder = decoder.whole();
            }
            assert_eq!((decoder.latent(), decoder.channels()), (latent, channels));
            assert_eq!(decoder.samples_per_latent(), 6);
            for rows in [1, 2, 30] {
                let latents = Rng(5).floats(rows * latent, -1.5, 1.5);
                let wide: Vec<Vec<f64>> = (0..latent)
                    .map(|at| {
                        let channel = latents.iter().skip(at).step_by(latent);
                        channel.map(|&v| f64::from(v)).collect()
                    })
                    .collect();
                let want = Oracle(&projector, whole).decode(&wide);
                assert_eq!(want[0].len(), decoder.samples_of(rows));
                assert_eq!(want[0].len(), rows * 6 - if whole { 0 } else { 2 });
                for piece in [1, 4, 7, 30] {
                    let mut state = OobleckState::default();
                    let mut sound = Vec::new();
                    let pieces = latents.chunks(piece * latent);
                    let last = pieces.len() - 1;
                    for (index, piece) in pieces.enumerate() {
                        let end = index == last;
                        sound.extend(decoder.decode(&projector, piece, &mut state, end).unwrap());
                    }
                    assert_eq!(sound.len(), want[0].len() * channels);
                    for (index, got) in sound.iter().enumerate() {
                        let want = want[index % channels][index / channels];
                        let error = (f64::from(*got) - want).abs();
                        assert!(
                            error < 2e-5,
                            "{rows} rows by {piece}, {index}: {got} {want}"
                        );
                    }
                }
            }
            assert!(
                decoder
                    .decode(&projector, &[0.0], &mut OobleckState::default(), true)
                    .is_err()
            );
        }
    }
}
