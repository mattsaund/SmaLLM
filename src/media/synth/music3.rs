//! MiniMax Music 3's synthesizer, which makes a song of the hidden states of
//! its language model: a decoder of codes, a flow and a vocoder.
//!
//! The language model writes a frame for each 40 ms of the song. It picks the
//! first of the frame's eight codes. The depth decoder picks the others one
//! after another, from the model's hidden state and the codes so far, in a
//! short sequence of its own ([`Music3::frame`]):
//!
//! ```text
//! rows   = proj(hidden), proj(row of code 0), proj(row of code 1), ...
//! h_g    = blocks(rows + places), the last row
//! code_g = drawn from head_g(h_g)
//! ```
//!
//! The song is not made of the codes, which only steer what the two models
//! write next. It is made of the eight hidden states of each frame: the
//! language model's, and the `h_g` of the seven codes. Their weighted sum is
//! the frame's row of the condition. A convolution mixes it with its
//! neighbors, and the rows are repeated to the 86 a second that the latents
//! have.
//!
//! A flow then turns noise into the latents of the song, in steps of Euler's
//! method. Its transformer reads each row of latents beside its condition,
//! after a row that tells the time. It reads them once more without the
//! condition, and the latents move away from what that says:
//!
//! ```text
//! way(c) = last(blocks([time(t), first([x, 0, c])]))      without the time's
//! x      = x + dt * (way(0) + 1.7 * (way(c) - way(0)))    from t = 0 to 1
//! ```
//!
//! The song is made in windows of 200 frames, eight seconds, each of which
//! starts 100 frames after the one before ([`Music3::window`]). The first 172
//! latents of a window are those that the one before has there. Every step
//! puts them where they are on their way at that time, so that the new ones
//! go on from them. The middle of a window's sound is what the song keeps.
//!
//! The vocoder is Oobleck (`oobleck.rs`) for one channel. Each half of a row
//! of latents is a channel of the song, at 44.1 kHz.
//!
//! This follows MiniMax's code in diffusers (`modular_pipelines/
//! minimax_music3`), and llama.cpp's `music3-gen.cpp`, whose draws are those
//! of this for the same seed.

use super::super::Projector;
use super::super::vision::read_row;
use super::super::vit::{self, Activation, Pass, Vit};
use super::oobleck::{Oobleck, OobleckState};
use super::predictor::{CodeSampling, map, sample, stacked};
use super::stack::{Naming, Shape, Stack, rope_table};
use super::waveconv::Conv;
use super::{Mt19937, Normal, uniform_f32};
use crate::error::{Error, Result};
use crate::model::Linear;

/// The samples a second of the sound, in each channel.
const RATE: u32 = 44_100;

/// The samples a second and the samples of a frame that the language model
/// was made for: 25 frames a second.
const FRAME_RATE: f64 = 24_000.0;
const FRAME_SAMPLES: f64 = 960.0;

/// The frames of a window, and how many later the next one starts
/// (`_CHUNK_FRAMES` and `_CHUNK_HOP` in `before_denoise.py`).
pub const WINDOW: usize = 200;
pub const HOP: usize = 100;

/// The latents that a window takes over from the one before
/// (`_OVERLAP_LATENT_LENGTH` in `denoise.py`).
const OVERLAP: usize = 172;

/// The latents at the start and the end of a window whose sound the windows
/// beside it have (`decoders.py`).
const CROP: (usize, usize) = (86, 258);

/// The steps of the flow, and how far it is steered away from what it does
/// without the condition.
pub const STEPS: usize = 30;
const FLOW_GUIDANCE: f32 = 1.7;

/// How far the codes are steered away from what the models pick for a prompt
/// that says nothing (`_AR_CFG_SCALE` in `encoders.py`).
pub const GUIDANCE: f32 = 1.5;

/// The heads of the flow's transformer, the numbers of each that turn with
/// the place of its row, and the base that they turn by. The files do not
/// say, and llama.cpp has them as constants too.
const FLOW_HEADS: usize = 32;
const FLOW_TURNING: usize = 32;
const FLOW_BASE: f32 = 10_000.0;
const FLOW_EPS: f32 = 1e-5;

/// The least noise that is left of the latents a window takes over.
const LEAST_NOISE: f32 = 1e-6;

/// The rows of latents that are decoded at once: enough for the matrix
/// multiply of many rows in the first layers.
const PIECE: usize = 16;

/// The decoder that picks the codes after the first in each frame.
struct Depth {
    blocks: Stack,
    /// Maps what comes in to the rows of the blocks, whose places have a row
    /// each in `places`.
    input: Linear,
    places: Vec<f32>,
    /// The row of each first code, and those of the others, a table of
    /// `entries` for each codebook one after another. So are the heads that
    /// score them.
    first: Linear,
    tables: Linear,
    heads: Linear,
    entries: usize,
    /// The weight of each of a frame's hidden states in its condition.
    weights: Vec<f32>,
}

/// The flow's transformer and the maps around it.
struct Flow {
    /// `x += before(x)`, then the map to the rows of the blocks.
    before: Linear,
    input: Linear,
    /// The network that embeds a time, and the frequencies of the waves it
    /// reads.
    frequencies: Vec<f32>,
    time_in: Linear,
    time_out: Linear,
    blocks: Vit,
    /// The numbers of each head that turn with the place of its row.
    turning: usize,
    /// The map to latents, then `x += after(x)`.
    output: Linear,
    after: Linear,
}

/// MiniMax Music 3's synthesizer.
pub struct Music3 {
    depth: Depth,
    /// Mixes the rows of the condition with their neighbors.
    condition: Conv,
    flow: Flow,
    vocoder: Oobleck,
    /// The widths of the language model's rows, of the condition of a row of
    /// latents, and of those.
    width: usize,
    conditioned: usize,
    latent: usize,
}

/// What a frame gives: its codes, the row that the language model reads next,
/// and the frame's row of the condition.
#[derive(Clone, Debug, PartialEq)]
pub struct SongFrame {
    pub codes: Vec<u32>,
    pub row: Vec<f32>,
    pub condition: Vec<f32>,
}

/// Where a song is: the random numbers of the depth decoder and of the noise,
/// which take turns as in llama.cpp, and what the next window takes over from
/// the last.
pub struct Music3Song {
    rng: Mt19937,
    latents: Vec<f32>,
    condition: Vec<f32>,
    /// The windows made so far.
    windows: usize,
}

impl Music3Song {
    /// The start of a song with the random numbers of `seed`.
    pub fn new(seed: u32) -> Music3Song {
        Music3Song {
            rng: Mt19937::new(seed),
            latents: Vec::new(),
            condition: Vec::new(),
            windows: 0,
        }
    }

    /// The frame that the next window starts at.
    pub fn next(&self) -> usize {
        self.windows * HOP
    }
}

impl Music3 {
    /// Binds the synthesizer of `projector`.
    pub fn bind(projector: &Projector) -> Result<Music3> {
        Music3::with_heads(projector, FLOW_HEADS, FLOW_TURNING)
    }

    /// [`bind`](Self::bind) with the heads of the flow's transformer and the
    /// numbers of each that turn.
    fn with_heads(projector: &Projector, heads: usize, turning: usize) -> Result<Music3> {
        let depth = Depth::bind(projector)?;
        let width = depth.input.matrix.cols;
        let flow = Flow::bind(projector, heads, turning)?;
        let (latent, conditioned) = flow.widths()?;
        let condition = Conv::dense(projector, "a.gen.cond.proj", width, conditioned, 1, 1)?;
        if !condition.is_centered() {
            return Err(Error::format("the condition's convolution has no middle"));
        }
        let vocoder = Oobleck::bind(projector)?;
        if vocoder.channels() != 1 || latent % vocoder.latent() != 0 {
            return Err(Error::format(
                "the latents are not one or more channels of the vocoder's",
            ));
        }
        Ok(Music3 {
            depth,
            condition,
            flow,
            vocoder,
            width,
            conditioned,
            latent,
        })
    }

    /// The width of the language model's rows.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The first codes there are, one of which the language model picks for
    /// each frame.
    pub fn first_codes(&self) -> usize {
        self.depth.first.rows
    }

    /// The samples a second of its sound, and the channels of it.
    pub fn rate(&self) -> u32 {
        RATE
    }

    pub fn channels(&self) -> u16 {
        (self.latent / self.vocoder.latent()) as u16
    }

    /// The samples that each frame makes, in each channel.
    pub fn samples_per_frame(&self) -> usize {
        (f64::from(RATE) * FRAME_SAMPLES / FRAME_RATE) as usize
    }

    /// The frame whose first code is `code`, which the language model picked
    /// from its final hidden state. `hidden` is that state, and after it the
    /// one for the prompt that says nothing, which the codes are steered away
    /// from by `guidance`, or that state alone for no guidance.
    pub fn frame(
        &self,
        projector: &Projector,
        hidden: &[f32],
        code: u32,
        (sampling, guidance): (&CodeSampling, f32),
        song: &mut Music3Song,
    ) -> Result<SongFrame> {
        let lanes = hidden.len() / self.width;
        if hidden.len() % self.width != 0 || !(1..=2).contains(&lanes) {
            return Err(Error::invalid(format!(
                "one or two hidden states of {} values make a frame, not {} values",
                self.width,
                hidden.len()
            )));
        }
        if code as usize >= self.first_codes() {
            return Err(Error::invalid(format!(
                "code {code} is not one of the {} first codes",
                self.first_codes()
            )));
        }
        let how = (sampling, guidance);
        Ok(self.depth.frame(projector, hidden, code, how, song))
    }

    /// The rows of latents that `frames` frames have.
    pub fn latents_of(&self, frames: usize) -> usize {
        let samples = self.vocoder.samples_per_latent() as f64;
        let rows = frames as f64 * f64::from(RATE) / FRAME_RATE * FRAME_SAMPLES / samples;
        (rows as usize).max(1)
    }

    /// The part of the song's sound that the next window has, a sample of
    /// each channel in turn. `rows` has the condition of its frames, those
    /// from [`Music3Song::next`] on: [`WINDOW`] of them, or fewer at the end
    /// of the song. The `last` window has the sound up to there. `on_step` is
    /// told how many steps of `steps` there were after each, and returning
    /// false stops there, with no sound.
    pub fn window(
        &self,
        projector: &Projector,
        rows: &[f32],
        song: &mut Music3Song,
        steps: usize,
        last: bool,
        on_step: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Option<Vec<f32>>> {
        if rows.is_empty() || rows.len() % self.width != 0 {
            return Err(Error::invalid("a window is made of whole rows of frames"));
        }
        let mut condition = self.condition(projector, rows);
        let Some(latents) = self.latents(projector, &mut condition, song, steps, on_step)? else {
            return Ok(None);
        };
        let (latent, conditioned) = (self.latent, self.conditioned);
        let count = latents.len() / latent;
        // The next window starts from the latents before the last of these.
        let carried = count.saturating_sub(2 * OVERLAP)..count.saturating_sub(OVERLAP);
        let part =
            |rows: &[f32], width: usize| rows[carried.start * width..carried.end * width].to_vec();
        song.latents = part(&latents, latent);
        song.condition = part(&condition, conditioned);
        song.windows += 1;

        let left = if song.windows == 1 { 0 } else { CROP.0 };
        let right = if last { 0 } else { CROP.1 };
        if count < left + right {
            return Err(Error::invalid("a window is too short for its neighbors"));
        }
        let mut sound = self.sound(projector, &latents)?;
        let each = self.vocoder.samples_per_latent() * usize::from(self.channels());
        sound.truncate((count - right) * each);
        sound.drain(..left * each);
        Ok(Some(sound))
    }

    /// The condition of the latents of a window: `rows` mixed with their
    /// neighbors, each as often as its share of the latents has it.
    fn condition(&self, projector: &Projector, rows: &[f32]) -> Vec<f32> {
        let mixed = self.condition.centered(projector, rows, &mut None, true);
        let width = self.conditioned;
        let frames = mixed.len() / width;
        let count = self.latents_of(frames);
        // The nearest row, as PyTorch finds it, in floats.
        let scale = frames as f32 / count as f32;
        let mut out = Vec::with_capacity(count * width);
        for index in 0..count {
            let nearest = ((index as f32 * scale) as usize).min(frames - 1);
            out.extend_from_slice(&mixed[nearest * width..(nearest + 1) * width]);
        }
        out
    }

    /// The latents of a window with the condition `condition`, whose first
    /// rows become those that `song` carries on. `None` where `on_step` said
    /// to stop.
    fn latents(
        &self,
        projector: &Projector,
        condition: &mut [f32],
        song: &mut Music3Song,
        steps: usize,
        on_step: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Option<Vec<f32>>> {
        let (latent, conditioned) = (self.latent, self.conditioned);
        let count = condition.len() / conditioned;
        let taken = (song.latents.len() / latent).min(count);
        condition[..taken * conditioned].copy_from_slice(&song.condition[..taken * conditioned]);
        let before = &song.latents[..taken * latent];

        let mut normal = Normal::new(0.0, 1.0);
        let mut x: Vec<f32> = (0..count * latent)
            .map(|_| normal.sample(&mut song.rng))
            .collect();
        let noise = x[..taken * latent].to_vec();
        let times = times(steps);
        let mut pass = self.flow.pass(condition, conditioned, count);
        for step in 0..steps {
            let time = times[step];
            let left = 1.0 - (1.0 - LEAST_NOISE) * time;
            for ((x, noise), before) in x.iter_mut().zip(&noise).zip(before) {
                *x = left * noise + time * before;
            }
            let way = self.flow.way(projector, &x, time, &mut pass)?;
            let dt = times[step + 1] - time;
            x.iter_mut().zip(&way).for_each(|(x, way)| *x += dt * way);
            if !on_step(step + 1) {
                return Ok(None);
            }
        }
        x[..taken * latent].copy_from_slice(before);
        Ok(Some(x))
    }

    /// The sound of `latents`, a sample of each channel in turn.
    fn sound(&self, projector: &Projector, latents: &[f32]) -> Result<Vec<f32>> {
        let own = self.vocoder.latent();
        let channels = self.latent / own;
        let count = latents.len() / self.latent;
        let mut sound = vec![0.0f32; count * self.vocoder.samples_per_latent() * channels];
        for channel in 0..channels {
            let mut state = OobleckState::default();
            let mut samples = sound[channel..].iter_mut().step_by(channels);
            for first in (0..count).step_by(PIECE) {
                let rows = first..(first + PIECE).min(count);
                let last = rows.end == count;
                let piece: Vec<f32> = rows
                    .flat_map(|row| &latents[row * self.latent + channel * own..][..own])
                    .copied()
                    .collect();
                let wave = self.vocoder.decode(projector, &piece, &mut state, last)?;
                for (value, sample) in wave.into_iter().zip(samples.by_ref()) {
                    *sample = value.tanh();
                }
            }
        }
        Ok(sound)
    }
}

/// The time of each step of `steps`, and 1 after them. They are what
/// diffusers' scheduler makes of `linspace(1, 1 / steps, steps)`, in floats.
fn times(steps: usize) -> Vec<f32> {
    let n = steps as f64;
    let mut times: Vec<f32> = (0..steps)
        .map(|step| match steps {
            1 => 0.0,
            _ => 1.0 - (1.0 + step as f64 * (1.0 / n - 1.0) / (n - 1.0)) as f32,
        })
        .collect();
    times.push(1.0);
    times
}

impl Depth {
    /// Binds the depth decoder, whose tensors are under `a.gen.code`.
    fn bind(projector: &Projector) -> Result<Depth> {
        let settings = projector
            .synth()
            .ok_or_else(|| Error::format("the synthesizer's settings are missing"))?;
        let input = map(projector, "a.gen.code.proj_in")?;
        let width = input.rows;
        let heads = settings.heads;
        if heads == 0 || width % heads != 0 || input.matrix.cols != width {
            return Err(Error::format("the depth decoder's heads do not fit it"));
        }
        let shape = Shape {
            width,
            heads,
            kv_heads: heads,
            head_dim: width / heads,
            eps: settings.eps,
        };
        let norm = "a.gen.code.post_ln";
        let blocks = Stack::bind(projector, "a.gen.code", Naming::Mtmd, norm, shape)?;
        let (first, first_width, _) = stacked(projector, "a.gen.code.out_embd.weight")?;
        let (tables, table_width, entries) = stacked(projector, "a.gen.code.embd.weight")?;
        let (scores, score_width, scored) = stacked(projector, "a.gen.code.head.weight")?;
        let books = tables.rows / entries;
        let places = "a.gen.code.position_embd.weight";
        let (_, place_width, count) = stacked(projector, places)?;
        let fits = first_width == width
            && table_width == width
            && score_width == width
            && scored == entries
            && scores.rows == tables.rows
            && place_width == width
            // The hidden state and each code but the last take a place.
            && count > books;
        if !fits {
            return Err(Error::format("the depth decoder's tables do not fit it"));
        }
        Ok(Depth {
            blocks,
            input,
            places: projector.vector(places, count * width)?,
            first,
            tables,
            heads: scores,
            entries,
            weights: projector.vector("a.gen.cond.layer_w", books + 1)?,
        })
    }

    /// The codebooks after the first.
    fn books(&self) -> usize {
        self.tables.rows / self.entries
    }

    /// The frame of the first code `code` after the hidden states `hidden`,
    /// one for each sequence: [`Music3::frame`], whose limits hold.
    fn frame(
        &self,
        projector: &Projector,
        hidden: &[f32],
        code: u32,
        (sampling, guidance): (&CodeSampling, f32),
        song: &mut Music3Song,
    ) -> SongFrame {
        let file = projector.gguf().mapping();
        let width = self.input.rows;
        let lanes = hidden.len() / width;
        let mut cache = self.blocks.cache_of(lanes);
        let mut codes = vec![code];
        let mut condition = vec![0.0f32; width];
        let mut mix = |state: &[f32], weight: f32| {
            condition
                .iter_mut()
                .zip(state)
                .for_each(|(sum, value)| *sum += weight * value);
        };
        mix(&hidden[..width], self.weights[0]);

        // The rows of the codes so far, and their sum.
        let mut row = vec![0.0f32; width];
        read_row(file, &self.first.matrix, code as usize, &mut row);
        let mut sum = row.clone();
        // The hidden states and the first code go in together.
        let mut input = [hidden, &row[..]].concat();
        let mut place = 0;
        for book in 0..self.books() {
            // The codes are the same in every sequence.
            let rows = input.len() / width;
            let mut mapped = vec![0.0f32; rows * width];
            projector.multiply(&input, width, &mut [(&self.input, &mut mapped)]);
            let mut x = Vec::with_capacity((rows + lanes) * width);
            if book == 0 {
                x.extend_from_slice(&mapped[..lanes * width]);
            }
            for _ in 0..lanes {
                x.extend_from_slice(&mapped[(rows - 1) * width..]);
            }
            for rows in x.chunks_mut(lanes * width) {
                let own = &self.places[place * width..(place + 1) * width];
                rows.chunks_mut(width).for_each(|row| vit::add(row, own));
                place += 1;
            }
            self.blocks.causal(projector, &mut x, &mut cache);

            // The last row of each sequence scores the next code.
            let states = &x[x.len() - lanes * width..];
            mix(&states[..width], self.weights[book + 1]);
            let head = self.heads.part(book * self.entries, self.entries);
            let mut scores = vec![0.0f32; lanes * self.entries];
            projector.multiply(states, width, &mut [(&head, &mut scores)]);
            if lanes > 1 {
                let plain = scores.split_off(self.entries);
                steer(&mut scores, &plain, guidance);
            }
            // The best code takes no random number, as in llama.cpp.
            let draw = match sampling.temperature > 0.0 {
                true => uniform_f32(&mut song.rng, 0.0, 1.0),
                false => 0.0,
            };
            let code = sample(&scores, sampling, draw);
            codes.push(code);
            let at = book * self.entries + code as usize;
            read_row(file, &self.tables.matrix, at, &mut row);
            vit::add(&mut sum, &row);
            input.clear();
            input.extend_from_slice(&row);
        }
        let scale = 1.0 / (codes.len() as f32).sqrt();
        sum.iter_mut().for_each(|value| *value *= scale);
        SongFrame {
            codes,
            row: sum,
            condition,
        }
    }
}

/// Moves `x` away from `plain`, what there would be without a prompt or a
/// condition: `plain + by * (x - plain)`.
fn steer(x: &mut [f32], plain: &[f32], by: f32) {
    x.iter_mut()
        .zip(plain)
        .for_each(|(x, plain)| *x = plain + (*x - plain) * by);
}

/// What the passes of the flow over a window share: the rows that go in, with
/// the condition of the first half of them in place, and the angles of the
/// places.
struct FlowPass {
    rows: Vec<f32>,
    rope: Vec<f32>,
}

impl Flow {
    /// Binds the flow's transformer, whose tensors are under `a.gen.flow`.
    /// Its blocks have `heads` heads, `turning` numbers of which turn.
    fn bind(projector: &Projector, heads: usize, turning: usize) -> Result<Flow> {
        let bind = |name: &str| map(projector, &format!("a.gen.flow.{name}"));
        let input = bind("proj_in")?;
        let width = input.rows;
        let layers = (0..)
            .take_while(|index| {
                let name = format!("a.gen.flow.blk.{index}.ln1.weight");
                projector.gguf().tensor(&name).is_some()
            })
            .count();
        let time_in = bind("time_in")?;
        let waves = time_in.matrix.cols / 2;
        let silu = Activation::Silu;
        // The networks' widths come from their tensors.
        let blocks = Vit::bind_in(
            projector,
            "a.gen.flow",
            layers,
            width,
            0,
            heads,
            FLOW_EPS,
            silu,
        )?;
        if layers == 0 || blocks.head_dim < turning {
            return Err(Error::format("the flow's blocks do not fit its heads"));
        }
        Ok(Flow {
            before: bind("pre")?,
            input,
            frequencies: projector.vector("a.gen.flow.time_freq", waves)?,
            time_in,
            time_out: bind("time_out")?,
            blocks,
            turning,
            output: bind("proj_out")?,
            after: bind("post")?,
        })
    }

    /// The widths of a row of latents and of its condition, which its maps
    /// must fit: a row has the latents, as many zeros, and the condition.
    fn widths(&self) -> Result<(usize, usize)> {
        let width = self.blocks.width;
        let (latent, reads) = (self.output.rows, self.input.matrix.cols);
        let square = |map: &Linear, width: usize| map.rows == width && map.matrix.cols == width;
        let fits = square(&self.before, reads)
            && square(&self.after, latent)
            && self.output.matrix.cols == width
            && self.time_in.matrix.cols % 2 == 0
            && self.time_out.matrix.cols == self.time_in.rows
            && self.time_out.rows == width
            && reads > 2 * latent;
        match fits {
            true => Ok((latent, reads - 2 * latent)),
            false => Err(Error::format("the maps of the flow do not fit")),
        }
    }

    /// What the passes over a window of `count` rows with the condition
    /// `condition` share, each of whose rows is `conditioned` wide.
    fn pass(&self, condition: &[f32], conditioned: usize, count: usize) -> FlowPass {
        let reads = self.input.matrix.cols;
        // The second half has no condition. The latents come later.
        let mut rows = vec![0.0f32; 2 * count * reads];
        for (row, condition) in rows.chunks_mut(reads).zip(condition.chunks(conditioned)) {
            row[reads - conditioned..].copy_from_slice(condition);
        }
        // The row of the time has the first place in each half.
        let places: Vec<usize> = (0..2).flat_map(|_| 0..count + 1).collect();
        FlowPass {
            rows,
            rope: rope_table(&places, self.turning, FLOW_BASE, None),
        }
    }

    /// Which way the latents `x` move at `time`, a row for each of theirs.
    fn way(
        &self,
        projector: &Projector,
        x: &[f32],
        time: f32,
        pass: &mut FlowPass,
    ) -> Result<Vec<f32>> {
        let (width, reads, latent) = (self.blocks.width, self.input.matrix.cols, self.output.rows);
        let count = x.len() / latent;
        for half in pass.rows.chunks_mut(count * reads) {
            for (row, x) in half.chunks_mut(reads).zip(x.chunks(latent)) {
                row[..latent].copy_from_slice(x);
            }
        }
        let mut input = vec![0.0f32; pass.rows.len()];
        vit::multiply(
            projector,
            &pass.rows,
            reads,
            &mut [(&self.before, &mut input)],
        );
        vit::add(&mut input, &pass.rows);
        let mut mapped = vec![0.0f32; 2 * count * width];
        vit::multiply(projector, &input, reads, &mut [(&self.input, &mut mapped)]);

        // Both halves start with the row of the time, and attend within
        // themselves.
        let time = self.time(projector, time);
        let mut rows = Vec::with_capacity(2 * (count + 1) * width);
        for half in mapped.chunks(count * width) {
            rows.extend_from_slice(&time);
            rows.extend_from_slice(half);
        }
        let halves = [0..count + 1, count + 1..2 * (count + 1)];
        let whole = vec![false; self.blocks.blocks.len()];
        let settings = Pass {
            rope: Some(&pass.rope),
            rope_span: Some(0..self.turning),
            windows: Some((&halves, &whole)),
            ..Pass::default()
        };
        self.blocks
            .run(projector, &mut rows, &settings, |_, _| Ok(()))?;

        for (half, states) in mapped
            .chunks_mut(count * width)
            .zip(rows.chunks((count + 1) * width))
        {
            half.copy_from_slice(&states[width..]);
        }
        let mut out = vec![0.0f32; 2 * count * latent];
        vit::multiply(projector, &mapped, width, &mut [(&self.output, &mut out)]);
        let mut more = vec![0.0f32; out.len()];
        vit::multiply(projector, &out, latent, &mut [(&self.after, &mut more)]);
        vit::add(&mut out, &more);
        let plain = out.split_off(count * latent);
        steer(&mut out, &plain, FLOW_GUIDANCE);
        Ok(out)
    }

    /// The row that says it is `time`: the cosines and the sines of it at the
    /// learned frequencies, through a network of two maps and a SiLU.
    fn time(&self, projector: &Projector, time: f32) -> Vec<f32> {
        let angles = self.frequencies.iter().map(|frequency| frequency * time);
        let waves: Vec<f32> = angles
            .clone()
            .map(f32::cos)
            .chain(angles.map(f32::sin))
            .collect();
        let mut hidden = vec![0.0; self.time_in.rows];
        let targets = &mut [(&self.time_in, &mut hidden[..])];
        vit::multiply(projector, &waves, waves.len(), targets);
        hidden
            .iter_mut()
            .for_each(|value| *value /= 1.0 + (-*value).exp());
        let mut row = vec![0.0; self.time_out.rows];
        let targets = &mut [(&self.time_out, &mut row[..])];
        vit::multiply(projector, &hidden, self.time_in.rows, targets);
        row
    }
}

#[cfg(test)]
mod tests {
    use super::super::Nucleus;
    use super::super::oobleck::tests::tensors_of;
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::testing::Rng;

    /// The widths of the tests' rows: the language model's and the depth
    /// decoder's, the flow's, the condition's, and the latents' of a channel.
    /// Both kinds of blocks have two heads.
    const WIDTH: usize = 12;
    const FLOW: usize = 8;
    const CONDITIONED: usize = 5;
    const OWN: usize = 3;
    const LATENT: usize = 2 * OWN;
    const READS: usize = 2 * LATENT + CONDITIONED;
    const WAVES: usize = 6;

    /// The numbers of each of the flow's heads that turn, half of them.
    const TURNING: usize = 2;

    /// The codebooks after the first, their entries, and the first codes.
    const BOOKS: usize = 3;
    const ENTRIES: usize = 9;
    const FIRST: usize = 10;

    /// The strides of the vocoder: together the samples of a latent that the
    /// windows are made for.
    const STRIDES: [usize; 2] = [32, 16];
    const SAMPLES: usize = 512;

    /// A small synthesizer.
    fn tiny() -> Projector {
        let mut rng = Rng(21);
        let mut file = Builder::new();
        file.string("general.architecture", "clip");
        file.bool("clip.has_gen_audio_encoder", true);
        file.string("clip.gen.audio.projector_type", "minimax_music3_gen");
        file.u32("clip.gen.audio.attention.head_count", 2);
        file.f32("clip.gen.audio.attention.layer_norm_epsilon", 1e-6);
        let mut floats = |name: &str, dims: &[usize]| {
            let count = dims.iter().product();
            let dims: Vec<u64> = dims.iter().map(|&dim| dim as u64).collect();
            let values = rng.floats(count, -0.6, 0.6);
            file.tensor_f32(&format!("a.gen.{name}"), &dims, &values);
        };
        floats("code.out_embd.weight", &[WIDTH, FIRST]);
        floats("code.embd.weight", &[WIDTH, ENTRIES, BOOKS]);
        floats("code.head.weight", &[WIDTH, ENTRIES, BOOKS]);
        floats("code.position_embd.weight", &[WIDTH, BOOKS + 2]);
        floats("code.proj_in.weight", &[WIDTH, WIDTH]);
        floats("code.post_ln.weight", &[WIDTH]);
        floats("cond.layer_w", &[BOOKS + 1]);
        floats("cond.proj.weight", &[3, WIDTH, CONDITIONED]);
        floats("cond.proj.bias", &[CONDITIONED]);
        floats("flow.pre.weight", &[READS, READS]);
        floats("flow.proj_in.weight", &[READS, FLOW]);
        floats("flow.time_freq", &[WAVES / 2]);
        floats("flow.time_in.weight", &[WAVES, FLOW]);
        floats("flow.time_in.bias", &[FLOW]);
        floats("flow.time_out.weight", &[FLOW, FLOW]);
        floats("flow.time_out.bias", &[FLOW]);
        floats("flow.proj_out.weight", &[FLOW, LATENT]);
        floats("flow.post.weight", &[LATENT, LATENT]);
        // Two blocks for the codes and one for the flow, whose norms and
        // networks have biases.
        for (name, width, biased) in [
            ("code.blk.0", WIDTH, false),
            ("code.blk.1", WIDTH, false),
            ("flow.blk.0", FLOW, true),
        ] {
            let part = |part: &str| format!("{name}.{part}");
            for map in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                floats(&part(&format!("{map}.weight")), &[width, width]);
            }
            floats(&part("ffn_gate.weight"), &[width, 2 * width]);
            floats(&part("ffn_up.weight"), &[width, 2 * width]);
            floats(&part("ffn_down.weight"), &[2 * width, width]);
            floats(&part("ln1.weight"), &[width]);
            floats(&part("ln2.weight"), &[width]);
            if biased {
                floats(&part("ffn_gate.bias"), &[2 * width]);
                floats(&part("ffn_up.bias"), &[2 * width]);
                floats(&part("ffn_down.bias"), &[width]);
                floats(&part("ln1.bias"), &[width]);
                floats(&part("ln2.bias"), &[width]);
            }
        }
        let layers = ([3, 2, 1], STRIDES);
        tensors_of(&mut file, &mut rng, (OWN, 1), true, layers);
        Projector::from_gguf(Gguf::from_bytes(file.build()).unwrap(), 3).unwrap()
    }

    fn bound(file: &Projector) -> Music3 {
        Music3::with_heads(file, 2, TURNING).unwrap()
    }

    /// The values of a tensor under `a.gen`, in doubles, where the file has
    /// it.
    fn values(file: &Projector, name: &str) -> Option<Vec<f64>> {
        let name = format!("a.gen.{name}");
        let count = file.gguf().tensor(&name)?.n_elements();
        let values = file.vector(&name, count).unwrap();
        Some(values.into_iter().map(f64::from).collect())
    }

    /// The map `name` of `x`, with its bias where it has one.
    fn apply(file: &Projector, name: &str, x: &[f64]) -> Vec<f64> {
        let weights = values(file, &format!("{name}.weight")).unwrap();
        let bias = values(file, &format!("{name}.bias"));
        let sum = |(at, row): (usize, &[f64])| {
            let products = row.iter().zip(x).map(|(w, x)| w * x);
            products.sum::<f64>() + bias.as_ref().map_or(0.0, |bias| bias[at])
        };
        weights.chunks(x.len()).enumerate().map(sum).collect()
    }

    fn add(x: &mut [f64], more: &[f64]) {
        x.iter_mut().zip(more).for_each(|(x, more)| *x += more);
    }

    fn silu(x: f64) -> f64 {
        x / (1.0 + (-x).exp())
    }

    fn doubles(x: &[f32]) -> Vec<f64> {
        x.iter().map(|&x| f64::from(x)).collect()
    }

    /// The norm `name` of a row: a layer norm where it has a bias, and an RMS
    /// norm where it has none.
    fn norm(file: &Projector, name: &str, row: &[f64]) -> Vec<f64> {
        let gain = values(file, &format!("{name}.weight")).unwrap();
        let bias = values(file, &format!("{name}.bias"));
        let count = row.len() as f64;
        let (mean, eps) = match bias {
            Some(_) => (row.iter().sum::<f64>() / count, 1e-5),
            None => (0.0, 1e-6),
        };
        let square = row.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / count;
        let bias = bias.unwrap_or(vec![0.0; row.len()]);
        row.iter()
            .zip(gain.iter().zip(&bias))
            .map(|(x, (gain, bias))| (x - mean) / (square + eps).sqrt() * gain + bias)
            .collect()
    }

    /// The `count` blocks of `prefix` over `rows`. The first `turning`
    /// numbers of each head turn with the place of its row, and a `causal`
    /// row attends to those up to it, any other to all.
    fn blocks(
        file: &Projector,
        (prefix, count): (&str, usize),
        rows: &mut [Vec<f64>],
        turning: usize,
        causal: bool,
    ) {
        let width = rows[0].len();
        let dim = width / 2;
        for index in 0..count {
            let name = |part: &str| format!("{prefix}.blk.{index}.{part}");
            let normed: Vec<Vec<f64>> = rows
                .iter()
                .map(|row| norm(file, &name("ln1"), row))
                .collect();
            let turned = |part: &str| -> Vec<Vec<f64>> {
                let turn = |(place, row): (usize, &Vec<f64>)| {
                    let mut row = apply(file, &name(part), row);
                    for head in row.chunks_mut(dim) {
                        for pair in 0..turning / 2 {
                            let power = 2.0 * pair as f64 / turning as f64;
                            let angle = place as f64 / 10_000f64.powf(power);
                            let (a, b) = (head[pair], head[pair + turning / 2]);
                            head[pair] = a * angle.cos() - b * angle.sin();
                            head[pair + turning / 2] = b * angle.cos() + a * angle.sin();
                        }
                    }
                    row
                };
                normed.iter().enumerate().map(turn).collect()
            };
            let (q, k) = (turned("attn_q"), turned("attn_k"));
            let v: Vec<Vec<f64>> = normed
                .iter()
                .map(|row| apply(file, &name("attn_v"), row))
                .collect();
            for (place, row) in rows.iter_mut().enumerate() {
                let seen = if causal { place + 1 } else { q.len() };
                let mut attended = vec![0.0; width];
                for head in [0..dim, dim..width] {
                    let score = |key: &Vec<f64>| {
                        let products = q[place][head.clone()].iter().zip(&key[head.clone()]);
                        let sum: f64 = products.map(|(q, k)| q * k).sum();
                        (sum / (dim as f64).sqrt()).exp()
                    };
                    let scores: Vec<f64> = k[..seen].iter().map(score).collect();
                    let sum: f64 = scores.iter().sum();
                    for (v, score) in v.iter().zip(&scores) {
                        for at in head.clone() {
                            attended[at] += score / sum * v[at];
                        }
                    }
                }
                add(row, &apply(file, &name("attn_out"), &attended));
            }
            for row in rows.iter_mut() {
                let x = norm(file, &name("ln2"), row);
                let gate = apply(file, &name("ffn_gate"), &x);
                let up = apply(file, &name("ffn_up"), &x);
                let gated: Vec<f64> = gate.iter().zip(&up).map(|(g, up)| silu(*g) * up).collect();
                add(row, &apply(file, &name("ffn_down"), &gated));
            }
        }
    }

    /// The row of the code at `place` of a frame.
    fn row_of(file: &Projector, place: usize, code: u32) -> Vec<f64> {
        let (table, at) = match place {
            0 => ("code.out_embd.weight", code as usize),
            _ => ("code.embd.weight", (place - 1) * ENTRIES + code as usize),
        };
        values(file, table).unwrap()[at * WIDTH..(at + 1) * WIDTH].to_vec()
    }

    /// The state after `hidden` and the `codes` of a frame so far, and the
    /// scores of the next code.
    fn depth(file: &Projector, hidden: &[f64], codes: &[u32]) -> (Vec<f64>, Vec<f64>) {
        let mut rows = vec![hidden.to_vec()];
        rows.extend((0..codes.len()).map(|place| row_of(file, place, codes[place])));
        let places = values(file, "code.position_embd.weight").unwrap();
        for (row, place) in rows.iter_mut().zip(places.chunks(WIDTH)) {
            *row = apply(file, "code.proj_in", row);
            add(row, place);
        }
        blocks(file, ("code", 2), &mut rows, 0, true);
        let state = norm(file, "code.post_ln", rows.last().unwrap());
        let scores = apply(file, "code.head", &state);
        let first = (codes.len() - 1) * ENTRIES;
        (state, scores[first..first + ENTRIES].to_vec())
    }

    /// The way latents move at `time`.
    fn way(file: &Projector, x: &[Vec<f64>], condition: &[Vec<f64>], time: f64) -> Vec<Vec<f64>> {
        let frequencies = values(file, "flow.time_freq").unwrap();
        let mut waves: Vec<f64> = frequencies.iter().map(|f| (f * time).cos()).collect();
        waves.extend(frequencies.iter().map(|f| (f * time).sin()));
        let hidden = apply(file, "flow.time_in", &waves);
        let hidden: Vec<f64> = hidden.into_iter().map(silu).collect();
        let time = apply(file, "flow.time_out", &hidden);
        let half = |scale: f64| -> Vec<Vec<f64>> {
            let mut rows = vec![time.clone()];
            for (x, condition) in x.iter().zip(condition) {
                let mut row = x.clone();
                row.resize(2 * LATENT, 0.0);
                row.extend(condition.iter().map(|value| value * scale));
                let mut mixed = apply(file, "flow.pre", &row);
                add(&mut mixed, &row);
                rows.push(apply(file, "flow.proj_in", &mixed));
            }
            blocks(file, ("flow", 1), &mut rows, TURNING, false);
            let out = rows[1..].iter().map(|row| {
                let mut out = apply(file, "flow.proj_out", row);
                let more = apply(file, "flow.post", &out);
                add(&mut out, &more);
                out
            });
            out.collect()
        };
        let (with, without) = (half(1.0), half(0.0));
        let steered = |(with, without): (&Vec<f64>, &Vec<f64>)| {
            let pairs = with.iter().zip(without);
            pairs.map(|(w, plain)| plain + 1.7 * (w - plain)).collect()
        };
        with.iter().zip(&without).map(steered).collect()
    }

    #[track_caller]
    fn close(ours: &[f32], want: &[f64], within: f64) {
        assert_eq!(ours.len(), want.len());
        for (at, (ours, want)) in ours.iter().zip(want).enumerate() {
            let off = (f64::from(*ours) - want).abs();
            assert!(off < within, "value {at} is {ours} for {want}");
        }
    }

    #[test]
    fn frames_follow_their_definition() {
        let file = tiny();
        let music3 = bound(&file);
        assert_eq!((music3.width(), music3.first_codes()), (WIDTH, FIRST));
        let states = Rng(5).floats(2 * WIDTH, -1.0, 1.0);
        let weights = values(&file, "cond.layer_w").unwrap();
        for (lanes, by, temperature) in [(1, 1.5, 0.0), (2, 1.5, 0.0), (2, 1.5, 0.7), (2, 3.0, 0.7)]
        {
            let hidden = &states[..lanes * WIDTH];
            let sampling = CodeSampling {
                temperature,
                top_k: 6,
                top_p: 1.0,
                nucleus: Nucleus::Tempered,
            };
            let mut song = Music3Song::new(9);
            let mut rng = Mt19937::new(9);
            // The frames of a song share its random numbers.
            for first in [3, 0, 9] {
                let how = (&sampling, by);
                let frame = music3.frame(&file, hidden, first, how, &mut song).unwrap();
                let own = doubles(&hidden[..WIDTH]);
                let mut codes = vec![first];
                let mut condition: Vec<f64> = own.iter().map(|x| x * weights[0]).collect();
                let mut row = row_of(&file, 0, first);
                for (place, weight) in weights.iter().enumerate().skip(1) {
                    let (state, mut scores) = depth(&file, &own, &codes);
                    if lanes == 2 {
                        let (_, plain) = depth(&file, &doubles(&hidden[WIDTH..]), &codes);
                        let by = f64::from(by);
                        for (score, plain) in scores.iter_mut().zip(&plain) {
                            *score = plain + by * (*score - plain);
                        }
                    }
                    let state: Vec<f64> = state.iter().map(|x| x * weight).collect();
                    add(&mut condition, &state);
                    let scores: Vec<f32> = scores.iter().map(|&score| score as f32).collect();
                    let draw = match temperature > 0.0 {
                        true => uniform_f32(&mut rng, 0.0, 1.0),
                        false => 0.0,
                    };
                    let code = sample(&scores, &sampling, draw);
                    add(&mut row, &row_of(&file, place, code));
                    codes.push(code);
                }
                assert_eq!(frame.codes, codes);
                let scale = 1.0 / ((BOOKS + 1) as f64).sqrt();
                let row: Vec<f64> = row.iter().map(|x| x * scale).collect();
                close(&frame.row, &row, 1e-6);
                close(&frame.condition, &condition, 1e-5);
            }
        }
        // One or two states of the model's width, and a code that there is.
        let sampling = CodeSampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            nucleus: Nucleus::Tempered,
        };
        let mut song = Music3Song::new(1);
        for (count, code) in [
            (0, 0),
            (WIDTH - 1, 0),
            (3 * WIDTH, 0),
            (WIDTH, FIRST as u32),
        ] {
            let hidden = vec![0.0; count];
            let frame = music3.frame(&file, &hidden, code, (&sampling, 1.0), &mut song);
            assert!(frame.is_err(), "{count} values, code {code}");
        }
    }

    #[test]
    fn latents_move_as_the_definition_says() {
        let file = tiny();
        let music3 = bound(&file);
        let rows = 7;
        let mut rng = Rng(6);
        let x = rng.floats(rows * LATENT, -1.0, 1.0);
        let condition = rng.floats(rows * CONDITIONED, -1.0, 1.0);
        let wide =
            |x: &[f32], width: usize| -> Vec<Vec<f64>> { x.chunks(width).map(doubles).collect() };
        // One after another, as the steps of a window share the pass.
        let mut pass = music3.flow.pass(&condition, CONDITIONED, rows);
        for time in [0.0, 0.25, 0.9] {
            let ours = music3.flow.way(&file, &x, time, &mut pass).unwrap();
            let condition = wide(&condition, CONDITIONED);
            let want = way(&file, &wide(&x, LATENT), &condition, f64::from(time));
            close(&ours, &want.concat(), 2e-5);
        }
    }

    #[test]
    fn conditions_are_mixed_and_repeated() {
        let file = tiny();
        let music3 = bound(&file);
        let frames = 7;
        let rows = Rng(8).floats(frames * WIDTH, -1.0, 1.0);
        let ours = music3.condition(&file, &rows);
        // 7 frames are 280 ms: 12,348 samples, or 24 latents and a bit.
        assert_eq!(ours.len(), 24 * CONDITIONED);
        let weights = values(&file, "cond.proj.weight").unwrap();
        let bias = values(&file, "cond.proj.bias").unwrap();
        let mut want = Vec::new();
        for latent in 0..24 {
            let frame = latent * frames / 24;
            for (output, bias) in bias.iter().enumerate() {
                let mut sum = *bias;
                for tap in 0..3 {
                    let Some(row) = (frame + tap).checked_sub(1).filter(|&row| row < frames) else {
                        continue;
                    };
                    for input in 0..WIDTH {
                        let weight = weights[(output * WIDTH + input) * 3 + tap];
                        sum += weight * f64::from(rows[row * WIDTH + input]);
                    }
                }
                want.push(sum);
            }
        }
        close(&ours, &want, 1e-5);
    }

    #[test]
    fn windows_carry_on_and_their_sounds_meet() {
        let file = tiny();
        let music3 = bound(&file);
        assert_eq!((music3.rate(), music3.channels()), (44_100, 2));
        assert_eq!(music3.samples_per_frame(), 1764);
        // 330 frames make three windows, of 200, 200 and 130.
        let frames = 330;
        let rows = Rng(3).floats(frames * WIDTH, -1.0, 1.0);
        let part = |first: usize| &rows[first * WIDTH..frames.min(first + WINDOW) * WIDTH];
        let stereo = 2 * SAMPLES;
        let mut song = Music3Song::new(4);
        let mut told = Vec::new();
        let mut each = |step: usize| {
            told.push(step);
            true
        };
        let first = music3
            .window(&file, part(0), &mut song, 1, false, &mut each)
            .unwrap()
            .unwrap();
        // The next window has what is left of its 689 latents.
        assert_eq!(first.len(), (689 - 258) * stereo);
        assert_eq!((song.next(), song.latents.len()), (HOP, OVERLAP * LATENT));

        // The second from the definition, in doubles but for the ways.
        let (before, held) = (doubles(&song.latents), song.condition.clone());
        let mut rng = song.rng.clone();
        let mut condition = music3.condition(&file, part(HOP));
        condition[..held.len()].copy_from_slice(&held);
        let mut normal = Normal::new(0.0, 1.0);
        let noise: Vec<f64> = (0..689 * LATENT)
            .map(|_| f64::from(normal.sample(&mut rng)))
            .collect();
        let mut x = noise.clone();
        let mut pass = music3.flow.pass(&condition, CONDITIONED, 689);
        for time in [0.0, 0.5] {
            for ((x, noise), before) in x.iter_mut().zip(&noise).zip(&before) {
                *x = (1.0 - (1.0 - 1e-6) * time) * noise + time * before;
            }
            let floats: Vec<f32> = x.iter().map(|&x| x as f32).collect();
            let way = music3.flow.way(&file, &floats, time as f32, &mut pass);
            for (x, way) in x.iter_mut().zip(way.unwrap()) {
                *x += 0.5 * f64::from(way);
            }
        }
        x[..before.len()].copy_from_slice(&before);
        let second = music3
            .window(&file, part(HOP), &mut song, 2, false, &mut each)
            .unwrap()
            .unwrap();
        let latents: Vec<f32> = x.iter().map(|&x| x as f32).collect();
        close(&song.latents, &x[345 * LATENT..517 * LATENT], 1e-4);
        let sound = music3.sound(&file, &latents).unwrap();
        let kept = doubles(&sound[86 * stereo..(689 - 258) * stereo]);
        close(&second, &kept, 1e-3);

        // The last one has its end, the song's.
        let third = music3
            .window(&file, part(2 * HOP), &mut song, 1, true, &mut each)
            .unwrap()
            .unwrap();
        let latents = music3.latents_of(130);
        assert_eq!((latents, third.len()), (447, (447 - 86) * stereo));
        assert_eq!(song.next(), 3 * HOP);
        assert_eq!(told, [1, 1, 2, 1]);
    }

    #[test]
    fn short_songs_are_one_window() {
        let file = tiny();
        let music3 = bound(&file);
        let rows = Rng(3).floats(2 * WIDTH, -1.0, 1.0);
        let window = |rows: &[f32], last: bool, goes_on: bool| {
            let mut song = Music3Song::new(4);
            music3.window(&file, rows, &mut song, 2, last, &mut |_| goes_on)
        };
        let sound = window(&rows, true, true).unwrap().unwrap();
        assert_eq!(sound.len(), 6 * 2 * SAMPLES);
        assert!(sound.iter().all(|sample| sample.abs() <= 1.0));
        // One that is stopped has no sound. A window that others follow is
        // long enough for them.
        assert_eq!(window(&rows, true, false).unwrap(), None);
        assert!(window(&rows, false, true).is_err());
        assert!(window(&rows[1..], true, true).is_err());
        assert!(window(&[], true, true).is_err());
    }

    #[test]
    fn channels_are_decoded_apart() {
        let file = tiny();
        let music3 = bound(&file);
        // More rows than one piece has.
        let count = 2 * PIECE + 3;
        let latents = Rng(7).floats(count * LATENT, -1.0, 1.0);
        let sound = music3.sound(&file, &latents).unwrap();
        for channel in 0..2 {
            let own: Vec<f32> = latents
                .chunks(LATENT)
                .flat_map(|row| &row[channel * OWN..(channel + 1) * OWN])
                .copied()
                .collect();
            let mut state = OobleckState::default();
            let wave = music3.vocoder.decode(&file, &own, &mut state, true);
            let want: Vec<f64> = doubles(&wave.unwrap()).iter().map(|x| x.tanh()).collect();
            let ours: Vec<f32> = sound.iter().skip(channel).step_by(2).copied().collect();
            close(&ours, &want, 1e-5);
        }
    }

    #[test]
    fn the_steps_go_from_noise_to_sound() {
        assert_eq!(times(1), [0.0, 1.0]);
        for steps in [2, 30, 1024] {
            let times = times(steps);
            assert_eq!((times[0], times[steps]), (0.0, 1.0));
            for (step, &time) in times.iter().enumerate() {
                let want = step as f64 / steps as f64;
                assert!(
                    (f64::from(time) - want).abs() < 1e-6,
                    "{step} of {steps}: {time}"
                );
            }
        }
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        let file = tiny();
        // Heads that do not divide the width, and those too narrow to turn.
        for (heads, turning) in [(3, 2), (8, 2), (0, 2)] {
            assert!(Music3::with_heads(&file, heads, turning).is_err());
        }
    }
}
