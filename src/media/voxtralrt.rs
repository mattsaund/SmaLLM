//! Voxtral Realtime's encoder of sounds (`voxtral_rt`), and the loop in
//! which its text model transcribes a sound, as Mistral's code runs them and
//! llama.cpp's `mtmd` ports them.
//!
//! The model transcribes as it hears. The sound at 16 kHz gets 2.56 seconds
//! of silence before it, and after it silence to a whole row and then as
//! many rows as the text lags behind and eleven more. Its log-mel
//! spectrogram of 128 bands is Whisper's, scaled as if its loudest band were
//! always 1.5. Two causal convolutions with an exact GELU, the second with a
//! step of 2, make 50 frames a second, and 32 blocks read them: RMS norms, a
//! rope on each frame's place with the numbers of a pair next to each other,
//! attention of each frame to itself and the 749 frames before it, and gated
//! SiLU networks. After an RMS norm, four frames side by side go through an
//! exact GELU network: a row of the text model's width every 80
//! milliseconds.
//!
//! The text model reads each row added to the embedding of a token. The
//! first rows take its beginning token and a padding token for each row of
//! the silence before the sound and of the lag, together, and each row after
//! takes the token chosen from the row before. The text is the tokens chosen,
//! less the controls between words. The choice is the likeliest token, as
//! Mistral transcribes.
//!
//! The encoder reads the sound a stretch at a time, as the model does when it
//! streams, so the text comes as the sound is read. Each block keeps the keys
//! and values of the last 749 frames, as 16-bit floats as SmaLLM's caches
//! keep them and llama.cpp keeps these, so the memory stays the same however
//! long the sound.

use std::time::Instant;

use super::scribe::{self, Desk, Until, likeliest};
use super::vit;
use super::window::Window;
use super::{Kind, Projector};
use crate::audio::mel::LogMel;
use crate::error::{Error, Result};
use crate::generate::{Guesser, Source};
use crate::model::{Linear, Model};

/// The rate it hears at.
pub(crate) const SAMPLE_RATE: u32 = 16_000;

/// Rows of silence before the sound.
const LEFT_ROWS: usize = 32;

/// Rows of silence after the sound and the lag.
const RIGHT_ROWS: usize = 11;

/// The loudest log the spectrogram is scaled for, whatever the sound.
const PEAK: f64 = 1.5;

/// The base of the encoder's rope.
const ROPE_BASE: f32 = 1_000_000.0;

/// Frames of the encoder in a stretch at most, 5.12 seconds.
const STRETCH: usize = 256;

/// Frames of the spectrogram in a stretch at least while someone speaks, 0.32
/// seconds. Fewer at a time would bring the text sooner, and take longer in
/// all, since each stretch reads the window before it again.
const LIVE: usize = 32;

/// Rows that are read along at most on the guess that nothing was said. A
/// third of those guesses are wrong, so a longer run of them seldom holds.
const MOST_GUESSES: usize = 4;

/// Rows whose heads a thread turns at a time, and numbers of a network's gate
/// that it takes at a time.
const TURNED: usize = 8;
const GATED: usize = 16 * 1024;

/// A block of the encoder.
struct Layer {
    norm1: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    norm2: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// Voxtral Realtime's encoder of sounds.
pub(crate) struct VoxtralRealtime {
    conv1: Linear,
    conv2: Linear,
    layers: Vec<Layer>,
    post_norm: Vec<f32>,
    up: Linear,
    down: Linear,
    heads: usize,
    head_dim: usize,
    /// The frames a frame attends to, itself among them.
    window: usize,
    /// Frames side by side in a row.
    stack: usize,
    eps: f32,
    bands: usize,
    width: usize,
}

/// What the encoder keeps between stretches of a sound.
struct Stream {
    /// The last two frames of the spectrogram, zeros before the first.
    mel: Vec<f32>,
    /// The last frame of the first convolution, zeros before the first.
    tail: Vec<f32>,
    /// What the next frames see of the last ones in each block.
    windows: Vec<Window>,
    /// Frames read so far, the place of the next one.
    frames: usize,
}

impl VoxtralRealtime {
    pub fn bind(projector: &Projector) -> Result<VoxtralRealtime> {
        let settings = projector
            .settings(Kind::Sound)
            .ok_or_else(|| Error::invalid("the file has no encoder of sounds"))?;
        let file = projector.gguf();
        let (width, heads) = (settings.width, settings.heads);
        let wrong = |key: &str| Error::format(format!("missing or invalid metadata: {key}"));
        let head_dim = file
            .get_usize("clip.audio.attention.head_dim")
            .filter(|&dim| dim > 0 && dim % 2 == 0)
            .or_else(|| Some(width / heads.max(1)).filter(|&dim| dim % 2 == 0))
            .ok_or_else(|| wrong("clip.audio.attention.head_dim"))?;
        let bands = file
            .get_usize("clip.audio.num_mel_bins")
            .filter(|bands| (1..=256).contains(bands))
            .ok_or_else(|| wrong("clip.audio.num_mel_bins"))?;
        let window = file
            .get_usize("clip.audio.window_size")
            .filter(|&window| window > 0)
            .ok_or_else(|| wrong("clip.audio.window_size"))?;
        let stack = file
            .get_usize("clip.audio.projector.stack_factor")
            .filter(|stack| (1..=16).contains(stack) && STRETCH % stack == 0)
            .ok_or_else(|| wrong("clip.audio.projector.stack_factor"))?;
        let conv = |name: &str, inputs: usize| -> Result<Linear> {
            let mut map = vit::matrix_of(projector, &format!("{name}.weight"), width)?;
            if map.matrix.cols != inputs * 3 {
                return Err(Error::format(format!("{name} is not a convolution of 3")));
            }
            map.bias = Some(projector.vector(&format!("{name}.bias"), width)?);
            Ok(map)
        };
        let inner = heads * head_dim;
        let n_ff = file
            .tensor("a.blk.0.ffn_up.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: a.blk.0.ffn_up.weight"))?;
        let layers = (0..settings.layers)
            .map(|index| {
                let name = |part: &str| format!("a.blk.{index}.{part}");
                Ok(Layer {
                    norm1: projector.vector(&name("ln1.weight"), width)?,
                    q: projector.linear(&name("attn_q"), inner, width)?,
                    k: projector.linear(&name("attn_k"), inner, width)?,
                    v: projector.linear(&name("attn_v"), inner, width)?,
                    out: projector.linear(&name("attn_out"), width, inner)?,
                    norm2: projector.vector(&name("ln2.weight"), width)?,
                    gate: projector.linear(&name("ffn_gate"), n_ff, width)?,
                    up: projector.linear(&name("ffn_up"), n_ff, width)?,
                    down: projector.linear(&name("ffn_down"), width, n_ff)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let output = settings.output;
        Ok(VoxtralRealtime {
            conv1: conv("a.conv1d.1", bands)?,
            conv2: conv("a.conv1d.2", width)?,
            layers,
            post_norm: projector.vector("a.post_ln.weight", width)?,
            up: projector.linear("mm.a.mlp.1", output, width * stack)?,
            down: projector.linear("mm.a.mlp.2", output, output)?,
            heads,
            head_dim,
            window,
            stack,
            eps: settings.eps,
            bands,
            width,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// Samples a row takes: 8 frames of 160 samples.
    fn samples_per_row(&self) -> usize {
        2 * self.stack * 160
    }

    /// The rows of a stretch of the spectrogram, `frames` frames of
    /// `bands` each, frame after frame, a whole number of rows of them.
    fn encode(&self, projector: &Projector, stream: &mut Stream, mel: &[f32]) -> Vec<f32> {
        let (bands, d) = (self.bands, self.width);
        let frames = mel.len() / bands;
        // The first convolution reads each frame and the two before it.
        let mut input = Vec::with_capacity((frames + 2) * bands);
        input.extend_from_slice(&stream.mel);
        input.extend_from_slice(mel);
        let first = causal(projector, &self.conv1, &input, bands, 1);
        stream.mel.copy_from_slice(&input[frames * bands..]);
        // The second reads every other one and the ones beside it.
        let mut input = Vec::with_capacity((frames + 1) * d);
        input.extend_from_slice(&stream.tail);
        input.extend_from_slice(&first);
        stream.tail.copy_from_slice(&first[(frames - 1) * d..]);
        drop(first);
        let mut x = causal(projector, &self.conv2, &input, d, 2);
        drop(input);
        let count = x.len() / d;
        let angles = angles(stream.frames, count, self.head_dim);
        for (layer, window) in self.layers.iter().zip(&mut stream.windows) {
            self.block(projector, layer, &mut x, &angles, window);
        }
        stream.frames += count;
        vit::rms_norm_rows(projector, &mut x, d, Some(&self.post_norm), self.eps);
        // Frames side by side, a row of the text model's for each group.
        let rows = count / self.stack;
        let output = self.up.rows;
        let mut hidden = vec![0.0f32; rows * output];
        vit::multiply(
            projector,
            &x,
            d * self.stack,
            &mut [(&self.up, &mut hidden)],
        );
        vit::activate(projector, vit::Activation::GeluErf, &mut hidden);
        let mut out = vec![0.0f32; rows * self.down.rows];
        vit::multiply(projector, &hidden, output, &mut [(&self.down, &mut out)]);
        out
    }

    /// One block over the frames `x` of a stretch, whose heads turn by
    /// `angles`. The window has the frames before them.
    fn block(
        &self,
        projector: &Projector,
        layer: &Layer,
        x: &mut [f32],
        angles: &[(f32, f32)],
        window: &mut Window,
    ) {
        let (d, inner) = (self.width, self.heads * self.head_dim);
        let count = x.len() / d;
        let mut h = x.to_vec();
        vit::rms_norm_rows(projector, &mut h, d, Some(&layer.norm1), self.eps);
        let [mut q, mut k, mut v] = [(); 3].map(|()| vec![0.0f32; count * inner]);
        vit::multiply(
            projector,
            &h,
            d,
            &mut [(&layer.q, &mut q), (&layer.k, &mut k), (&layer.v, &mut v)],
        );
        rope(projector, &mut q, angles, inner, self.head_dim);
        rope(projector, &mut k, angles, inner, self.head_dim);
        // Each frame sees itself and the frames before it in its window. The
        // keys and values are read as the window keeps them, in 16 bits, the
        // new ones too.
        let mut attended = vec![0.0f32; count * inner];
        window.attend(projector, [&q, &k, &v], &mut attended);
        drop((q, k, v));
        let mut out = vec![0.0f32; count * d];
        vit::multiply(projector, &attended, inner, &mut [(&layer.out, &mut out)]);
        drop(attended);
        vit::add(x, &out);
        // The network.
        h.copy_from_slice(x);
        vit::rms_norm_rows(projector, &mut h, d, Some(&layer.norm2), self.eps);
        let hidden = layer.up.rows;
        let mut gate = vec![0.0f32; count * hidden];
        let mut up = vec![0.0f32; count * hidden];
        vit::multiply(
            projector,
            &h,
            d,
            &mut [(&layer.gate, &mut gate), (&layer.up, &mut up)],
        );
        drop(h);
        let kernels = projector.kernels();
        vit::in_pieces(projector, &mut gate, GATED, &|index, gate| {
            kernels.silu_mul(gate, &up[index * GATED..]);
        });
        drop(up);
        vit::multiply(projector, &gate, hidden, &mut [(&layer.down, &mut out)]);
        vit::add(x, &out);
    }

    /// A stream for a new sound.
    fn stream(&self) -> Stream {
        Stream {
            mel: vec![0.0; 2 * self.bands],
            tail: vec![0.0; self.width],
            windows: self
                .layers
                .iter()
                .map(|_| Window::new(self.heads, self.head_dim, self.window))
                .collect(),
            frames: 0,
        }
    }
}

/// How the model writes while it listens.
pub(crate) struct Hand {
    encoder: VoxtralRealtime,
    stream: Stream,
    mel: LogMel,
    /// The sound from the first sample of the next frame on.
    sound: Vec<f32>,
    /// The samples so far, the silence among them too.
    heard: usize,
    /// The frames of the spectrogram that are not encoded yet.
    frames: Vec<f32>,
    /// The rows that the text model has not read yet.
    rows: Vec<f32>,
    /// The tokens that go with the first rows.
    opening: Vec<u32>,
    /// The token chosen last, which goes with the next row. None before the
    /// first rows are read.
    token: Option<u32>,
    /// The token that says there is nothing to write yet, and the one that
    /// announces a word, if the model has one.
    pad: u32,
    word: Option<u32>,
    guesser: Guesser,
    /// The rows that the text lags behind.
    delay: usize,
    /// The rows that the text model has read.
    read: usize,
    /// The rows after which the model may end its text: those that have any of
    /// the sound. None as long as someone may say more.
    end: Option<usize>,
}

impl Hand {
    pub fn new(projector: &Projector, model: &Model) -> Result<Hand> {
        let encoder = VoxtralRealtime::bind(projector)?;
        let config = model.config();
        let delay = config
            .realtime_delay
            .ok_or_else(|| Error::invalid("this model does not transcribe as it hears"))?;
        if config.n_embd != encoder.width() {
            return Err(Error::invalid(format!(
                "the encoder makes rows {} wide, and the model reads {}",
                encoder.width(),
                config.n_embd
            )));
        }
        let tokenizer = model.tokenizer();
        let begin = tokenizer
            .bos()
            .ok_or_else(|| Error::format("the model has no beginning token"))?;
        let pad = tokenizer
            .find(b"[STREAMING_PAD]")
            .ok_or_else(|| Error::format("the model has no [STREAMING_PAD] token"))?;
        let silence = LEFT_ROWS * encoder.samples_per_row();
        let padding = std::iter::repeat_n(pad, LEFT_ROWS + delay);
        Ok(Hand {
            stream: encoder.stream(),
            mel: LogMel::new(encoder.bands),
            // The middle of the first frame is the first sample.
            sound: vec![0.0; LogMel::FRAME / 2 + silence],
            heard: silence,
            frames: Vec::new(),
            rows: Vec::new(),
            opening: std::iter::once(begin).chain(padding).collect(),
            token: None,
            pad,
            word: tokenizer.find(b"[STREAMING_WORD]"),
            guesser: Guesser::new(MOST_GUESSES),
            delay,
            read: 0,
            end: None,
            encoder,
        })
    }

    /// Encodes the frames that are there and has the text model read their
    /// rows. With `more` to come, those are the frames whose samples are all
    /// known. Otherwise they are the ones whose middle is, and silence follows.
    fn read(&mut self, desk: &mut Desk<'_>, more: bool) -> Result<bool> {
        let (frame, hop) = (LogMel::FRAME, LogMel::HOP);
        let len = self.sound.len();
        let frames = match more {
            true => (len + hop).saturating_sub(frame) / hop,
            false => (len - frame / 2) / hop,
        };
        let logs = self.mel.following(&self.sound, frames, PEAK);
        self.frames.extend(logs);
        self.sound.drain(..frames * hop);
        let (bands, per_row) = (self.encoder.bands, 2 * self.encoder.stack);
        let least = if more { LIVE.max(per_row) } else { per_row };
        loop {
            let waiting = (self.frames.len() / bands).min(2 * STRETCH);
            if waiting < least {
                return Ok(true);
            }
            let stretch = waiting / per_row * per_row * bands;
            let frames = &self.frames[..stretch];
            let rows = self
                .encoder
                .encode(desk.projector, &mut self.stream, frames);
            self.frames.drain(..stretch);
            self.rows.extend(rows);
            if !self.write(desk)? {
                return Ok(false);
            }
        }
    }

    /// Has the text model read the rows that wait, each with the token before
    /// it, and writes the token it chooses after each.
    ///
    /// Each token waits for the one before it, and the model reads all of its
    /// weights for every one of them. But most say that there is nothing to
    /// write yet. So the next rows are read along on that guess, as far as it
    /// is worth it (`generate/guess.rs`), and those after a wrong one again.
    fn write(&mut self, desk: &mut Desk<'_>) -> Result<bool> {
        let width = self.encoder.width();
        let opening = self.opening.len();
        let mut rows = std::mem::take(&mut self.rows);
        let mut done = 0;
        if self.token.is_none() {
            // The beginning and the padding tokens read the first rows
            // together.
            if rows.len() < opening * width {
                self.rows = rows;
                return Ok(true);
            }
            let first = &mut rows[..opening * width];
            for (row, &token) in first.chunks_exact_mut(width).zip(&self.opening) {
                vit::add(row, &desk.model.token_row(token)?);
            }
            desk.session.eval_embeddings(first)?;
            desk.count(opening);
            self.read = opening - 1;
            let token = likeliest(desk.session.logits(), &[]);
            if !self.take(desk, token) {
                return Ok(false);
            }
            done = opening;
        }
        while let left @ 1.. = rows.len() / width - done {
            let token = self.token.unwrap_or(self.pad);
            desk.make_room(opening, 1);
            let place = desk.session.tokens().len();
            let most = desk.session.max_rows().min(desk.session.n_ctx() - place);
            // A word follows the token that announces it.
            let guesses = match Some(token) == self.word {
                true => 0,
                false => {
                    let room = self.guesser.room(most.min(left) - 1);
                    self.guesser.worth(Source::Rest, room)
                }
            };
            let begun = Instant::now();
            let mut batch = rows[done * width..(done + 1 + guesses) * width].to_vec();
            for (index, row) in batch.chunks_exact_mut(width).enumerate() {
                let token = if index == 0 { token } else { self.pad };
                vit::add(row, &desk.model.token_row(token)?);
            }
            let mut chosen = Vec::with_capacity(1 + guesses);
            desk.session.eval_embeddings_each(&batch, |_, logits| {
                chosen.push(likeliest(logits, &[]));
            })?;
            let rests = chosen[..guesses].iter();
            let right = rests.take_while(|&&token| token == self.pad).count();
            let time = begun.elapsed();
            match guesses {
                0 => self.guesser.evaluated_one(time),
                _ => {
                    let source = Source::Rest;
                    self.guesser.evaluated_guess(source, guesses, right, time);
                }
            }
            desk.session.truncate(place + 1 + right);
            desk.count(1 + right);
            done += 1 + right;
            for &token in &chosen[..=right] {
                if !self.take(desk, token) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Writes the token chosen after a row and goes on from it. False where the
    /// text ends.
    fn take(&mut self, desk: &mut Desk<'_>, token: u32) -> bool {
        self.read += 1;
        if !desk.model.tokenizer().is_end(token) {
            self.token = Some(token);
            return desk.write(token);
        }
        // A model may end its text at a long silence. Before the end of the
        // sound that is no more than a rest.
        self.token = Some(self.pad);
        self.end.is_none_or(|end| self.read <= end)
    }
}

impl scribe::Hand for Hand {
    fn go_on(&mut self, desk: &mut Desk<'_>, samples: &[f32], until: Until) -> Result<bool> {
        for piece in samples.chunks(2 * STRETCH * LogMel::HOP) {
            self.sound.extend_from_slice(piece);
            self.heard += piece.len();
            if !self.read(desk, true)? {
                return Ok(false);
            }
        }
        if until == Until::More {
            return Ok(true);
        }
        // Silence to a whole row, and then for as long as the text may lag.
        let per_row = self.encoder.samples_per_row();
        let rows = self.heard.div_ceil(per_row);
        self.end = (until == Until::End).then_some(rows);
        let silence = (rows + self.delay + RIGHT_ROWS) * per_row - self.heard;
        self.sound.resize(self.sound.len() + silence, 0.0);
        self.heard += silence;
        self.read(desk, false)
    }
}

/// A causal convolution of 3 over `input`, steps of `inputs` channels, the
/// steps before the first output first: two for a step of 1, one for 2.
/// Each output reads its step and the ones before, a channel's three after
/// another's, then the exact GELU.
fn causal(
    projector: &Projector,
    conv: &Linear,
    input: &[f32],
    inputs: usize,
    step: usize,
) -> Vec<f32> {
    let before = 3 - step;
    let count = (input.len() / inputs - before) / step;
    let cols = inputs * 3;
    let mut patches = vec![0.0f32; count * cols];
    for (t, patch) in patches.chunks_mut(cols).enumerate() {
        for tap in 0..3 {
            let at = &input[(t * step + tap) * inputs..][..inputs];
            for (channel, &value) in at.iter().enumerate() {
                patch[channel * 3 + tap] = value;
            }
        }
    }
    let mut out = vec![0.0f32; count * conv.rows];
    vit::multiply(projector, &patches, cols, &mut [(conv, &mut out)]);
    vit::activate(projector, vit::Activation::GeluErf, &mut out);
    out
}

/// The sines and cosines by which the heads of `count` rows turn, `head_dim / 2`
/// of each for a row. The first row is at `place`. ggml computes them in single
/// precision, each angle from the one before.
fn angles(place: usize, count: usize, head_dim: usize) -> Vec<(f32, f32)> {
    let step = ROPE_BASE.powf(-2.0 / head_dim as f32);
    let mut angles = Vec::with_capacity(count * head_dim / 2);
    for row in place..place + count {
        let mut theta = row as f32;
        for _ in 0..head_dim / 2 {
            angles.push(theta.sin_cos());
            theta *= step;
        }
    }
    angles
}

/// Turns each head of the rows of `x`, `inner` floats each, by the row's
/// [`angles`]. The numbers of a pair are next to each other, as in ggml's
/// normal rope.
fn rope(
    projector: &Projector,
    x: &mut [f32],
    angles: &[(f32, f32)],
    inner: usize,
    head_dim: usize,
) {
    vit::in_pieces(projector, x, TURNED * inner, &|index, rows| {
        let angles = angles[index * TURNED * (head_dim / 2)..].chunks(head_dim / 2);
        for (row, angles) in rows.chunks_mut(inner).zip(angles) {
            for head in row.chunks_mut(head_dim) {
                for (pair, &(sin, cos)) in head.chunks_exact_mut(2).zip(angles) {
                    let (a, b) = (pair[0], pair[1]);
                    pair[0] = a * cos - b * sin;
                    pair[1] = a * sin + b * cos;
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::media::scribe::tests::write;
    use crate::tensor::TensorType;
    use crate::testing::{Rng, TinyModel};

    /// A tiny encoder of two blocks that see nine frames, two of which make a
    /// row, `width` wide.
    fn tiny(width: usize) -> Projector {
        let mut rng = Rng(8);
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        builder.bool("clip.has_audio_encoder", true);
        builder.string("clip.projector_type", "voxtral_rt");
        for (key, value) in [
            ("embedding_length", 8),
            ("feed_forward_length", 12),
            ("block_count", 2),
            ("attention.head_count", 2),
            ("attention.head_dim", 6),
            ("projection_dim", width as u32),
            ("num_mel_bins", 4),
            ("window_size", 9),
            ("projector.stack_factor", 2),
        ] {
            builder.u32(&format!("clip.audio.{key}"), value);
        }
        builder.f32("clip.audio.attention.layer_norm_epsilon", 1e-5);
        let mut tensor = |name: &str, dims: &[u64], middle: f32| {
            let count = dims.iter().product::<u64>() as usize;
            let data = rng.floats(count, middle - 0.5, middle + 0.5);
            builder.tensor_f32(name, dims, &data);
        };
        tensor("a.conv1d.1.weight", &[3, 4, 8], 0.0);
        tensor("a.conv1d.1.bias", &[1, 8], 0.0);
        tensor("a.conv1d.2.weight", &[3, 8, 8], 0.0);
        tensor("a.conv1d.2.bias", &[1, 8], 0.0);
        for block in 0..2 {
            let mut part = |name: &str, dims: &[u64], middle: f32| {
                tensor(&format!("a.blk.{block}.{name}"), dims, middle);
            };
            part("ln1.weight", &[8], 1.0);
            part("ln2.weight", &[8], 1.0);
            for name in ["attn_q", "attn_k", "attn_v"] {
                part(&format!("{name}.weight"), &[8, 12], 0.0);
            }
            part("attn_q.bias", &[12], 0.0);
            part("attn_out.weight", &[12, 8], 0.0);
            part("ffn_gate.weight", &[8, 12], 0.0);
            part("ffn_up.weight", &[8, 12], 0.0);
            part("ffn_down.weight", &[12, 8], 0.0);
        }
        tensor("a.post_ln.weight", &[8], 1.0);
        tensor("mm.a.mlp.1.weight", &[16, width as u64], 0.0);
        tensor("mm.a.mlp.2.weight", &[width as u64, width as u64], 0.0);
        Projector::from_gguf(Gguf::from_bytes(builder.build()).unwrap(), 2).unwrap()
    }

    /// A tiny model of `n_vocab` tokens whose text lags three rows behind, with
    /// its encoder.
    fn listener(n_vocab: usize, seed: u64) -> (Arc<Model>, Projector) {
        let mut spec = TinyModel::new("mistral3", TensorType::F32);
        spec.n_vocab = n_vocab;
        spec.seed = seed;
        spec.controls = vec![(3, "[STREAMING_PAD]"), (4, "[STREAMING_WORD]")];
        spec.numbers = vec![("mistral3.realtime_delay_tokens", 3)];
        let width = spec.n_embd;
        let model = Model::from_bytes(spec.build()).unwrap();
        (Arc::new(model), tiny(width))
    }

    #[test]
    fn a_spectrogram_in_stretches_makes_the_rows_of_the_whole() {
        let projector = tiny(10);
        let encoder = VoxtralRealtime::bind(&projector).unwrap();
        // Forty rows of four frames, more than twice what a frame sees.
        let mel = Rng(2).floats(160 * 4, -1.0, 1.0);
        let whole = encoder.encode(&projector, &mut encoder.stream(), &mel);
        assert_eq!(whole.len(), 40 * encoder.width());
        for rows in [1, 3, 8, 21] {
            let mut stream = encoder.stream();
            let stretches = mel.chunks(rows * 4 * 4);
            let pieces: Vec<f32> = stretches
                .flat_map(|mel| encoder.encode(&projector, &mut stream, mel))
                .collect();
            assert_eq!(pieces.len(), whole.len());
            for (index, (got, want)) in pieces.iter().zip(&whole).enumerate() {
                assert!(
                    (got - want).abs() < 1e-4,
                    "{rows} rows at a time, at {index}: {got} {want}"
                );
            }
        }
    }

    #[test]
    fn the_text_does_not_depend_on_the_pieces_of_a_sound() {
        let sound = Rng(5).floats(16_000 * 5, -0.5, 0.5);
        let (first, second) = sound.split_at(16_000 * 3 + 77);
        let mut texts = Vec::new();
        for (n_vocab, seed) in [(6, 3), (6, 4), (12, 3), (12, 5), (16, 1), (16, 5)] {
            let (model, projector) = listener(n_vocab, seed);
            // The second context fills up on the way.
            for n_ctx in [400, 60] {
                let hear = |piece: usize, guesses: usize| {
                    let mut hand = Hand::new(&projector, &model).unwrap();
                    hand.guesser = Guesser::new(guesses);
                    let sounds = [first, second];
                    write((&model, &projector), hand, &sounds, piece, n_ctx)
                };
                let whole = hear(sound.len(), 0);
                for (piece, guesses) in [(sound.len(), 4), (1600, 4), (1111, 0), (200, 4)] {
                    let case = format!("{n_vocab} {seed} {n_ctx} {piece} {guesses}");
                    assert_eq!(hear(piece, guesses), whole, "{case}");
                }
                texts.extend(whole.texts);
            }
        }
        // Some of these random models say something, and some do not.
        assert!(texts.iter().any(|text| text.is_empty()));
        assert!(texts.iter().any(|text| text.len() > 100));
    }
}
