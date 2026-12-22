//! YuE2's synthesizer, which makes a song of the codes that its language
//! model writes: a second transformer, and a decoder of sound.
//!
//! A code stands for 40 ms of the song. The second transformer, which YuE's
//! code calls the NAR because it writes all of its rows at once, turns noise
//! into a row of 64 latents for each code by flow matching. It has the shape
//! of the language model, block for block, and reads what that one keeps: its
//! rows attend to the keys and values of the prompt, the score and the codes,
//! and to each other both ways. So its blocks are a model of the engine
//! ([`Yue2::blocks`]) in a session beside the language model's, which shares
//! that one's cache (`Session::beside`).
//!
//! ```text
//! rows = map(0, latents, 0) + time(t) + place(row)
//! way  = map(blocks(rows)), without the first and the last
//! mid  = x - way(x, t) * dt / 2           from t = 1 to 0 in 32 steps
//! x    = x - way(mid, t - dt / 2) * dt    of the midpoint method
//! ```
//!
//! A row for the start and one for the end stand around those of the codes.
//! Each row is told its place in the piece as well, by sines and cosines
//! besides the rotary positions, which go on from the language model's.
//! Oobleck makes 1,920 samples in stereo of each row of latents
//! (`oobleck.rs`).
//!
//! This follows YuE's `nar.py` and `modeling_yue2.py`, and llama.cpp's
//! `mtmd_gen_flow_yue2`, which starts from the noise that this does. The time
//! is computed in doubles as there. YuE's code rounds it to 16 bits.

use std::sync::Arc;

use super::super::{Projector, SharedOut, vit};
use super::oobleck::{Oobleck, OobleckState};
use super::predictor::map;
use super::{Mt19937, Normal};
use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::model::{Linear, Model};

/// The samples a second of the sound, in each channel.
const RATE: u32 = 48_000;

/// The steps of the solver (`ode_steps` in `yue2_generation_config.json`).
pub const STEPS: usize = 32;

/// Where the file keeps the tensors of the second transformer. Its blocks
/// have the names of a language model's after it.
const PREFIX: &str = "a.gen.nar.";

/// The base of the wavelengths of the sines, and the farthest that the logit
/// of a time may be from zero.
const BASE: f64 = 10_000.0;
const MOST_LOGIT: f64 = 20.0;

/// The states that are mapped to latents at once.
const STATES: usize = 64;

/// The rows of latents that are decoded at once: enough for the matrix
/// multiply of many rows in the first layers, and a buffer of 8 MB in the
/// last.
const PIECE: usize = 16;

/// Runs rows through the blocks, and gives the final hidden state of every
/// row in order.
pub type Pass<'a> = dyn FnMut(&[f32], &mut dyn FnMut(usize, &[f32])) -> Result<()> + 'a;

/// YuE2's synthesizer.
pub struct Yue2 {
    /// Latents to rows of the blocks, and their states to latents.
    input: Linear,
    output: Linear,
    /// The network that embeds a time.
    time_in: Linear,
    time_out: Linear,
    width: usize,
    latent: usize,
    decoder: Oobleck,
}

impl Yue2 {
    /// Binds the synthesizer of `projector`. Its blocks are bound for a
    /// language model, by [`blocks`](Self::blocks).
    pub fn bind(projector: &Projector) -> Result<Yue2> {
        let map = |name: &str| map(projector, &format!("{PREFIX}{name}"));
        let (input, output) = (map("inp")?, map("out")?);
        let (time_in, time_out) = (map("time.0")?, map("time.2")?);
        let (width, latent) = (input.rows, input.matrix.cols);
        let decoder = Oobleck::bind(projector)?;
        let fits = output.matrix.cols == width
            && output.rows == latent
            && time_in.matrix.cols % 2 == 0
            && time_out.matrix.cols == time_in.rows
            && time_out.rows == width
            && width % 2 == 0
            && decoder.latent() == latent;
        if !fits {
            return Err(Error::format("the maps of YuE2's second model do not fit"));
        }
        Ok(Yue2 {
            input,
            output,
            time_in,
            time_out,
            width,
            latent,
            decoder,
        })
    }

    /// The width of the language model's rows, which is that of its own.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The samples a second of its sound, and the channels of it.
    pub fn rate(&self) -> u32 {
        RATE
    }

    pub fn channels(&self) -> u16 {
        self.decoder.channels() as u16
    }

    /// The samples that each code makes, in each channel.
    pub fn samples_per_code(&self) -> usize {
        self.decoder.samples_per_latent()
    }

    /// The blocks of the second transformer in `projector`, for the language
    /// model `model`: a model of rows alone. It has that one's shape, since
    /// it reads what that one keeps.
    pub fn blocks(&self, projector: &Projector, model: &Model) -> Result<Model> {
        let mut config = model.config().clone();
        if let Some(settings) = projector.synth() {
            if settings.layers != config.n_layer || settings.width != config.n_embd {
                return Err(Error::invalid(
                    "this synthesizer has blocks of another shape than the model: they are not \
                     made for each other",
                ));
            }
            config.norm_eps = settings.eps;
            config
                .layers
                .iter_mut()
                .for_each(|layer| layer.n_ff = settings.n_ff);
        }
        // The same file once more, which finds the blocks' tensors by the
        // names they have in a language model.
        let mut file = Gguf::parse(Arc::clone(projector.gguf().mapping()))?;
        let names: Vec<String> = file
            .tensors()
            .iter()
            .filter_map(|tensor| tensor.name.strip_prefix(PREFIX))
            .map(str::to_string)
            .collect();
        for name in names {
            file.alias(&format!("{PREFIX}{name}"), name);
        }
        Model::of_blocks(file, config)
    }

    /// The noise that the latents of `codes` codes start from, the next that
    /// `rng` gives, as llama.cpp draws it.
    pub fn noise(&self, codes: usize, rng: &mut Mt19937) -> Vec<f32> {
        let mut normal = Normal::new(0.0, 1.0);
        (0..codes * self.latent)
            .map(|_| normal.sample(rng))
            .collect()
    }

    /// The latents that `noise` becomes in `steps` steps, a row for each
    /// code. `pass` runs the blocks. `on_step` is told how many steps there
    /// were after each, and returning false stops there, with no latents.
    pub fn latents(
        &self,
        projector: &Projector,
        noise: Vec<f32>,
        steps: usize,
        pass: &mut Pass<'_>,
        on_step: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Option<Vec<f32>>> {
        let mut x = noise;
        let mut rows = vec![0.0; (x.len() / self.latent + 2) * self.width];
        let dt = 1.0 / steps as f64;
        for step in 0..steps {
            let time = 1.0 - step as f64 * dt;
            let way = self.way(projector, &x, time, &mut rows, pass)?;
            let half = (dt / 2.0) as f32;
            let mid: Vec<f32> = x.iter().zip(&way).map(|(x, way)| x - way * half).collect();
            let way = self.way(projector, &mid, time - dt / 2.0, &mut rows, pass)?;
            x.iter_mut()
                .zip(&way)
                .for_each(|(x, way)| *x -= way * dt as f32);
            if !on_step(step + 1) {
                return Ok(None);
            }
        }
        Ok(Some(x))
    }

    /// Which way the latents `x` move at `time`, a row for each of theirs.
    /// `rows` is room for the rows of the blocks.
    fn way(
        &self,
        projector: &Projector,
        x: &[f32],
        time: f64,
        rows: &mut [f32],
        pass: &mut Pass<'_>,
    ) -> Result<Vec<f32>> {
        let (latent, width) = (self.latent, self.width);
        let count = x.len() / latent;
        // Latents of zero stand at the ends. The map makes its bias of them.
        let (first, rest) = rows.split_at_mut(width);
        let (middle, last) = rest.split_at_mut(count * width);
        for end in [first, last] {
            match &self.input.bias {
                Some(bias) => end.copy_from_slice(bias),
                None => end.fill(0.0),
            }
        }
        vit::multiply(projector, x, latent, &mut [(&self.input, middle)]);
        place(projector, rows, &self.time(projector, time));

        let mut out = vec![0.0; count * latent];
        let mut done = 0;
        let mut states = Vec::with_capacity(STATES * width);
        pass(rows, &mut |index, state| {
            if index == 0 || index > count {
                return;
            }
            states.extend_from_slice(state);
            if states.len() == STATES * width || index == count {
                let out = &mut out[done..index * latent];
                done = index * latent;
                vit::multiply(projector, &states, width, &mut [(&self.output, out)]);
                states.clear();
            }
        })?;
        Ok(out)
    }

    /// The row that says it is `time`: the cosines and sines of it at the
    /// wavelengths of [`BASE`], through a network of two maps and a SiLU.
    /// The time goes through its logit and back, as in YuE's code, which
    /// keeps it a little away from 0 and 1.
    fn time(&self, projector: &Projector, time: f64) -> Vec<f32> {
        let logit = (time / (1.0 - time)).ln().clamp(-MOST_LOGIT, MOST_LOGIT);
        let time = 1.0 / (1.0 + (-logit).exp());
        let half = self.time_in.matrix.cols / 2;
        let mut waves = vec![0.0f32; 2 * half];
        let (cosines, sines) = waves.split_at_mut(half);
        for (index, (cosine, sine)) in cosines.iter_mut().zip(sines).enumerate() {
            let angle = time * (-BASE.ln() * index as f64 / half as f64).exp();
            (*cosine, *sine) = (angle.cos() as f32, angle.sin() as f32);
        }
        let mut hidden = vec![0.0; self.time_in.rows];
        let targets = &mut [(&self.time_in, &mut hidden[..])];
        vit::multiply(projector, &waves, 2 * half, targets);
        hidden
            .iter_mut()
            .for_each(|value| *value /= 1.0 + (-*value).exp());
        let mut row = vec![0.0; self.width];
        let targets = &mut [(&self.time_out, &mut row[..])];
        vit::multiply(projector, &hidden, self.time_in.rows, targets);
        row
    }

    /// The sound of `latents`, a sample of each channel in turn.
    pub fn wave(&self, projector: &Projector, latents: &[f32]) -> Result<Vec<f32>> {
        let samples = latents.len() / self.latent * self.samples_per_code();
        let mut sound = Vec::with_capacity(samples * self.decoder.channels());
        let mut state = OobleckState::default();
        self.sound(projector, latents, &mut state, true, &mut |made| {
            sound.extend_from_slice(made);
            true
        })?;
        Ok(sound)
    }

    /// Makes the sound of `latents`, which go on from those before in `state`
    /// (its default before the first), and hands it to `each` a piece at a
    /// time. It comes a few latents late, but for the `last` ones, and is the
    /// same however the latents are cut. False where `each` said to stop.
    pub fn sound(
        &self,
        projector: &Projector,
        latents: &[f32],
        state: &mut OobleckState,
        last: bool,
        each: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<bool> {
        let mut rest = latents;
        while !rest.is_empty() {
            let (piece, after) = rest.split_at(rest.len().min(PIECE * self.latent));
            let ends = last && after.is_empty();
            let mut made = self.decoder.decode(projector, piece, state, ends)?;
            // As YuE's code cuts what is louder than a file can say.
            for sample in &mut made {
                *sample = sample.clamp(-1.0, 1.0);
            }
            if !each(&made) {
                return Ok(false);
            }
            rest = after;
        }
        Ok(true)
    }
}

/// Adds `time` to every row of `rows`, and where the row stands among them:
/// the sine and the cosine of its number at each wavelength, side by side.
/// The angles of a wavelength turn by the same amount from row to row, so
/// each is the one before it turned once more, in doubles, and only the
/// first of a thread's rows takes sines.
fn place(projector: &Projector, rows: &mut [f32], time: &[f32]) {
    let width = time.len();
    let count = rows.len() / width;
    let shared = SharedOut(rows.as_mut_ptr());
    projector.pool().ranges(count, 16, &|range| {
        let first = range.start as f64;
        let mut waves: Vec<[(f64, f64); 2]> = (0..width / 2)
            .map(|pair| {
                let step = (-BASE.ln() * (2 * pair) as f64 / width as f64).exp();
                [(first * step).sin_cos(), step.sin_cos()]
            })
            .collect();
        for index in range {
            // SAFETY: each row is written by one thread, inside `rows`.
            let row = unsafe { shared.slice(index * width, width) };
            let pairs = row.chunks_exact_mut(2).zip(time.chunks_exact(2));
            for ((row, time), [(sine, cosine), (by_sine, by_cosine)]) in pairs.zip(&mut waves) {
                row[0] += time[0] + *sine as f32;
                row[1] += time[1] + *cosine as f32;
                (*sine, *cosine) = (
                    *sine * *by_cosine + *cosine * *by_sine,
                    *cosine * *by_cosine - *sine * *by_sine,
                );
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::super::oobleck::tests::tiny_tensors;
    use super::*;
    use crate::gguf::testing::Builder;
    use crate::testing::Rng;

    /// The widths of the tests' rows, latents and sinusoids of the time.
    const WIDTH: usize = 12;
    const LATENT: usize = 3;
    const WAVES: usize = 8;

    /// A small synthesizer without the blocks.
    fn tiny() -> Projector {
        let mut rng = Rng(12);
        let mut file = Builder::new();
        file.string("general.architecture", "clip");
        file.bool("clip.has_gen_audio_encoder", true);
        file.string("clip.gen.audio.projector_type", "yue2_gen");
        let mut floats = |name: &str, dims: &[usize]| {
            let count = dims.iter().product();
            let dims: Vec<u64> = dims.iter().map(|&dim| dim as u64).collect();
            file.tensor_f32(
                &format!("a.gen.nar.{name}"),
                &dims,
                &rng.floats(count, -0.5, 0.5),
            );
        };
        floats("inp.weight", &[LATENT, WIDTH]);
        floats("inp.bias", &[WIDTH]);
        floats("out.weight", &[WIDTH, LATENT]);
        floats("out.bias", &[LATENT]);
        floats("time.0.weight", &[WAVES, WIDTH]);
        floats("time.0.bias", &[WIDTH]);
        floats("time.2.weight", &[WIDTH, WIDTH]);
        floats("time.2.bias", &[WIDTH]);
        tiny_tensors(&mut file, &mut rng, LATENT, 2, false);
        Projector::from_gguf(Gguf::from_bytes(file.build()).unwrap(), 3).unwrap()
    }

    /// `name` of the tests' file applied to a vector, in doubles.
    fn apply(projector: &Projector, name: &str, x: &[f64]) -> Vec<f64> {
        let read = |part: &str, count: usize| {
            let name = format!("a.gen.nar.{name}.{part}");
            projector.vector(&name, count).unwrap()
        };
        let tensor = format!("a.gen.nar.{name}.weight");
        let rows = projector.gguf().tensor(&tensor).unwrap().n_elements() / x.len();
        let (weights, bias) = (read("weight", rows * x.len()), read("bias", rows));
        let sum = |(row, bias): (&[f32], &f32)| {
            let products = row.iter().zip(x).map(|(w, x)| f64::from(*w) * x);
            products.sum::<f64>() + f64::from(*bias)
        };
        weights.chunks(x.len()).zip(&bias).map(sum).collect()
    }

    /// What stands for the blocks in the tests: each state is made of its
    /// row and of the sum of all rows.
    fn blocks(rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let mut sum = vec![0.0; WIDTH];
        for row in rows {
            sum.iter_mut().zip(row).for_each(|(sum, x)| *sum += x);
        }
        rows.iter()
            .map(|row| {
                let mixed = row.iter().zip(&sum).map(|(x, sum)| (x + 0.1 * sum).tanh());
                mixed.collect()
            })
            .collect()
    }

    /// The way the latents move, from the definition.
    fn way(projector: &Projector, x: &[Vec<f64>], time: f64) -> Vec<Vec<f64>> {
        let logit = (time / (1.0 - time)).ln().clamp(-20.0, 20.0);
        let time = 1.0 / (1.0 + (-logit).exp());
        let angles = (0..WAVES / 2)
            .map(|at| time / 10_000f64.powf(at as f64 / (WAVES / 2) as f64))
            .collect::<Vec<f64>>();
        let mut waves: Vec<f64> = angles.iter().map(|angle| angle.cos()).collect();
        waves.extend(angles.iter().map(|angle| angle.sin()));
        let hidden = apply(projector, "time.0", &waves);
        let hidden: Vec<f64> = hidden.iter().map(|x| x / (1.0 + (-x).exp())).collect();
        let time = apply(projector, "time.2", &hidden);
        let mut padded = vec![vec![0.0; LATENT]];
        padded.extend_from_slice(x);
        padded.push(vec![0.0; LATENT]);
        let rows = padded.iter().enumerate().map(|(index, x)| {
            let mut row = apply(projector, "inp", x);
            for (at, value) in row.iter_mut().enumerate() {
                let angle = index as f64 / 10_000f64.powf((at / 2 * 2) as f64 / WIDTH as f64);
                *value += time[at];
                *value += if at % 2 == 0 {
                    angle.sin()
                } else {
                    angle.cos()
                };
            }
            row
        });
        let states = blocks(&rows.collect::<Vec<_>>());
        let states = &states[1..states.len() - 1];
        states
            .iter()
            .map(|state| apply(projector, "out", state))
            .collect()
    }

    #[test]
    fn flows_follow_their_definition() {
        let projector = tiny();
        let yue2 = Yue2::bind(&projector).unwrap();
        assert_eq!((yue2.width(), yue2.samples_per_code()), (WIDTH, 6));
        // More rows than are mapped at once, and than a thread places.
        let noise = yue2.noise(150, &mut Mt19937::new(3));
        let mut x: Vec<Vec<f64>> = noise
            .chunks(LATENT)
            .map(|row| row.iter().map(|&v| f64::from(v)).collect())
            .collect();
        let steps = 4;
        let step = |x: &[Vec<f64>], way: &[Vec<f64>], by: f64| -> Vec<Vec<f64>> {
            let moved = |(x, way): (&Vec<f64>, &Vec<f64>)| {
                x.iter().zip(way).map(|(x, way)| x - by * way).collect()
            };
            x.iter().zip(way).map(moved).collect()
        };
        for index in 0..steps {
            let (time, dt) = (1.0 - index as f64 / steps as f64, 1.0 / steps as f64);
            let mid = step(&x, &way(&projector, &x, time), dt / 2.0);
            x = step(&x, &way(&projector, &mid, time - dt / 2.0), dt);
        }
        let mut pass = |rows: &[f32], each: &mut dyn FnMut(usize, &[f32])| {
            let rows: Vec<Vec<f64>> = rows
                .chunks(WIDTH)
                .map(|row| row.iter().map(|&v| f64::from(v)).collect())
                .collect();
            for (index, state) in blocks(&rows).iter().enumerate() {
                let state: Vec<f32> = state.iter().map(|&v| v as f32).collect();
                each(index, &state);
            }
            Ok(())
        };
        let mut told = Vec::new();
        let latents = yue2
            .latents(&projector, noise.clone(), steps, &mut pass, &mut |step| {
                told.push(step);
                true
            })
            .unwrap()
            .unwrap();
        assert_eq!(told, [1, 2, 3, 4]);
        for (index, got) in latents.iter().enumerate() {
            let want = x[index / LATENT][index % LATENT];
            let error = (f64::from(*got) - want).abs();
            assert!(error < 1e-4 * (1.0 + want.abs()), "{index}: {got} {want}");
        }
        // It stops where it is told to.
        let stopped = yue2.latents(&projector, noise, steps, &mut pass, &mut |step| step < 2);
        assert!(stopped.unwrap().is_none());
    }

    #[test]
    fn a_song_is_cut_to_what_a_file_can_say() {
        let projector = tiny();
        let yue2 = Yue2::bind(&projector).unwrap();
        let latents = Rng(4).floats(50 * LATENT, -30.0, 30.0);
        let sound = yue2.wave(&projector, &latents).unwrap();
        assert_eq!(sound.len(), 2 * (50 * 6 - 2));
        assert!(sound.iter().all(|sample| sample.abs() <= 1.0));
        assert!(sound.iter().any(|sample| sample.abs() == 1.0));
    }

    /// A song that is made a part at a time sounds as it does in one go, and
    /// is heard piece by piece.
    #[test]
    fn a_song_is_heard_as_it_is_made() {
        let projector = tiny();
        let yue2 = Yue2::bind(&projector).unwrap();
        let latents = Rng(5).floats(70 * LATENT, -1.0, 1.0);
        let whole = yue2.wave(&projector, &latents).unwrap();
        let (mut heard, mut pieces) = (Vec::new(), 0);
        let mut state = OobleckState::default();
        let (first, second) = latents.split_at(37 * LATENT);
        for (part, last) in [(first, false), (second, true)] {
            let mut each = |made: &[f32]| {
                heard.extend_from_slice(made);
                pieces += 1;
                true
            };
            let goes_on = yue2.sound(&projector, part, &mut state, last, &mut each);
            assert!(goes_on.unwrap());
        }
        // 16 latents a piece: three of the first part, three of the second.
        assert_eq!(pieces, 6);
        assert_eq!(heard.len(), whole.len());
        for (got, want) in heard.iter().zip(&whole) {
            assert!((got - want).abs() < 1e-5, "{got} {want}");
        }
        // It stops where it is told to.
        let mut state = OobleckState::default();
        let goes_on = yue2.sound(&projector, &latents, &mut state, true, &mut |_| false);
        assert!(!goes_on.unwrap());
    }
}
