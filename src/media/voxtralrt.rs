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

use super::vit::{self, attend_after};
use super::whisper::gelu_exact;
use super::{Kind, Projector};
use crate::audio::mel::LogMel;
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::model::{Linear, Model, Session};
use crate::tensor::f16::{f16_to_f32, f32_to_f16};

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

/// Frames of the encoder in a stretch, 5.12 seconds.
const STRETCH: usize = 256;

impl Projector {
    /// Whether the file's encoder of sounds is one whose model transcribes as
    /// it hears (Voxtral Realtime), with [`transcribe`](Self::transcribe)
    /// rather than sounds in a prompt.
    pub fn transcribes(&self) -> bool {
        self.sound_projector() == Some("voxtral_rt")
    }

    /// Transcribes `sound` with `model` as it hears it, in `session`, which
    /// must be the model's and hold nothing yet: `text` gets the bytes of
    /// the text as it is chosen, and stops where it returns false. See
    /// `voxtralrt.rs`.
    pub fn transcribe(
        &self,
        model: &Model,
        session: &mut Session,
        sound: &Sound,
        text: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<()> {
        if !self.transcribes() {
            return Err(Error::invalid(
                "this encoder's model does not transcribe as it hears",
            ));
        }
        VoxtralRealtime::bind(self)?.transcribe(self, model, session, sound, text)
    }
}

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
    /// Each block's keys and values of the last frames, as 16-bit floats.
    keys: Vec<Vec<u16>>,
    values: Vec<Vec<u16>>,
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

    /// `sound` as the model hears it, at 16 kHz with the silence around it:
    /// before it, and after it to a whole row, then `delay` and eleven rows
    /// more.
    fn padded(&self, samples: &[f32], delay: usize) -> Vec<f32> {
        let per_row = self.samples_per_row();
        let before = LEFT_ROWS * per_row;
        let whole = samples.len().div_ceil(per_row) * per_row;
        let after = (delay + RIGHT_ROWS) * per_row;
        let mut out = vec![0.0f32; before + whole + after];
        out[before..before + samples.len()].copy_from_slice(samples);
        out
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
        for (layer, (keys, values)) in self
            .layers
            .iter()
            .zip(stream.keys.iter_mut().zip(stream.values.iter_mut()))
        {
            self.block(projector, layer, &mut x, stream.frames, keys, values);
        }
        stream.frames += count;
        for row in x.chunks_mut(d) {
            vit::rms_norm(row, &self.post_norm, self.eps);
        }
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
        hidden
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let mut out = vec![0.0f32; rows * self.down.rows];
        vit::multiply(projector, &hidden, output, &mut [(&self.down, &mut out)]);
        out
    }

    /// One block over the frames `x` of a stretch whose first is at
    /// `place`, after the frames whose keys and values are kept.
    fn block(
        &self,
        projector: &Projector,
        layer: &Layer,
        x: &mut [f32],
        place: usize,
        keys: &mut Vec<u16>,
        values: &mut Vec<u16>,
    ) {
        let (d, inner) = (self.width, self.heads * self.head_dim);
        let count = x.len() / d;
        let mut h = x.to_vec();
        for row in h.chunks_mut(d) {
            vit::rms_norm(row, &layer.norm1, self.eps);
        }
        let kept = keys.len() / inner;
        let span = kept + count;
        // The queries of the kept frames are not read: zeros stand there.
        let mut q = vec![0.0f32; span * inner];
        let mut k = vec![0.0f32; span * inner];
        let mut v = vec![0.0f32; span * inner];
        vit::multiply(
            projector,
            &h,
            d,
            &mut [
                (&layer.q, &mut q[kept * inner..]),
                (&layer.k, &mut k[kept * inner..]),
                (&layer.v, &mut v[kept * inner..]),
            ],
        );
        drop(h);
        rope(&mut q[kept * inner..], place, inner, self.head_dim);
        rope(&mut k[kept * inner..], place, inner, self.head_dim);
        // Keys and values are read as the cache keeps them, the new ones too.
        for (value, &half) in k.iter_mut().zip(keys.iter()) {
            *value = f16_to_f32(half);
        }
        for (value, &half) in v.iter_mut().zip(values.iter()) {
            *value = f16_to_f32(half);
        }
        for value in k[kept * inner..].iter_mut().chain(&mut v[kept * inner..]) {
            *value = f16_to_f32(f32_to_f16(*value));
        }
        // Each frame sees itself and the frames before it in its window.
        let window = self.window;
        let band = move |_: usize, _: usize, row: usize, scores: &mut [f32]| {
            for (key, score) in scores.iter_mut().enumerate() {
                if key > row || row - key >= window {
                    *score = f32::NEG_INFINITY;
                }
            }
        };
        let mut attended = vec![0.0f32; span * inner];
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let window = 0..span;
        attend_after(
            projector,
            &q,
            &k,
            &v,
            self.heads,
            std::slice::from_ref(&window),
            kept,
            scale,
            Some(&band),
            &mut attended,
        );
        drop(q);
        let mut out = vec![0.0f32; count * d];
        vit::multiply(
            projector,
            &attended[kept * inner..],
            inner,
            &mut [(&layer.out, &mut out)],
        );
        drop(attended);
        vit::add(x, &out);
        // The window kept for the next stretch: its last frames.
        let keep = span.min(self.window - 1);
        *keys = k[(span - keep) * inner..]
            .iter()
            .map(|&value| f32_to_f16(value))
            .collect();
        *values = v[(span - keep) * inner..]
            .iter()
            .map(|&value| f32_to_f16(value))
            .collect();
        drop((k, v));
        // The network.
        let mut h = x.to_vec();
        for row in h.chunks_mut(d) {
            vit::rms_norm(row, &layer.norm2, self.eps);
        }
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
        for (gate, up) in gate.chunks_mut(hidden).zip(up.chunks(hidden)) {
            kernels.silu_mul(gate, up);
        }
        drop(up);
        vit::multiply(projector, &gate, hidden, &mut [(&layer.down, &mut out)]);
        vit::add(x, &out);
    }

    /// Transcribes `sound` with `model`, whose text model `session` runs
    /// and must hold nothing yet. `text` gets the bytes of each token chosen
    /// that is not a control, as it is chosen, and stops the transcription
    /// where it returns false. Ends with the sound, or where the model ends
    /// its text.
    pub fn transcribe(
        &self,
        projector: &Projector,
        model: &Model,
        session: &mut Session,
        sound: &Sound,
        text: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<()> {
        let config = model.config();
        let delay = config
            .realtime_delay
            .ok_or_else(|| Error::invalid("this model does not transcribe as it hears"))?;
        if config.n_embd != self.width() {
            return Err(Error::invalid(format!(
                "the encoder makes rows {} wide, and the model reads {}",
                self.width(),
                config.n_embd
            )));
        }
        if !session.tokens().is_empty() {
            return Err(Error::invalid("a transcription starts a session"));
        }
        let tokenizer = model.tokenizer();
        let begin = tokenizer
            .bos()
            .ok_or_else(|| Error::format("the model has no beginning token"))?;
        let pad = tokenizer
            .find(b"[STREAMING_PAD]")
            .ok_or_else(|| Error::format("the model has no [STREAMING_PAD] token"))?;
        if sound.rate == 0 {
            return Err(Error::invalid("the sound has no rate"));
        }
        let resampled;
        let samples = match sound.rate == SAMPLE_RATE {
            true => &sound.samples,
            false => {
                resampled = sound.at_rate(SAMPLE_RATE);
                &resampled.samples
            }
        };
        // The spectrogram of the whole sound, frame after frame.
        let bands = self.bands;
        let (logs, frames) = {
            let padded = self.padded(samples, delay);
            LogMel::new(bands).centered_peak(&padded, PEAK)
        };
        let mut spectrogram = vec![0.0f32; frames * bands];
        for (band, row) in logs.chunks(frames).enumerate() {
            for (frame, &value) in row.iter().enumerate() {
                spectrogram[frame * bands + band] = value;
            }
        }
        drop(logs);
        let width = self.width();
        let mut stream = self.stream();
        let mut read = 0usize;
        let mut rows: Vec<f32> = Vec::new();
        let mut used = 0usize;
        // Encodes stretches until `count` rows wait, or the sound is read.
        let mut fill = |rows: &mut Vec<f32>, used: usize, count: usize| {
            while rows.len() / width < used + count && read < frames {
                let end = (read + 2 * STRETCH).min(frames);
                let stretch = &spectrogram[read * bands..end * bands];
                rows.extend(self.encode(projector, &mut stream, stretch));
                read = end;
            }
        };
        // The beginning and the padding tokens read the first rows together.
        let prefix: Vec<u32> = std::iter::once(begin)
            .chain(std::iter::repeat_n(pad, LEFT_ROWS + delay))
            .collect();
        fill(&mut rows, used, prefix.len());
        if rows.len() / width < prefix.len() {
            return Err(Error::invalid("the sound is too short"));
        }
        let mut input = rows[..prefix.len() * width].to_vec();
        for (row, &token) in input.chunks_mut(width).zip(&prefix) {
            vit::add(row, &model.token_row(token)?);
        }
        session.eval_embeddings(&input)?;
        used = prefix.len();
        loop {
            let token = likeliest(session.logits());
            if tokenizer.is_end(token) {
                break;
            }
            if !tokenizer.is_control(token) {
                let mut bytes = Vec::new();
                tokenizer.append_piece(token, false, &mut bytes);
                if !text(&bytes) {
                    break;
                }
            }
            fill(&mut rows, used, 1);
            if rows.len() / width <= used {
                break;
            }
            // Rows read are let go now and then.
            if used >= 1024 {
                rows.drain(..used * width);
                used = 0;
            }
            let mut row = rows[used * width..(used + 1) * width].to_vec();
            vit::add(&mut row, &model.token_row(token)?);
            session.eval_embeddings(&row)?;
            used += 1;
        }
        Ok(())
    }

    /// A stream for a new sound.
    fn stream(&self) -> Stream {
        Stream {
            mel: vec![0.0; 2 * self.bands],
            tail: vec![0.0; self.width],
            keys: vec![Vec::new(); self.layers.len()],
            values: vec![Vec::new(); self.layers.len()],
            frames: 0,
        }
    }
}

/// The likeliest token of `logits`, the first of the likeliest.
fn likeliest(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (token, &logit) in logits.iter().enumerate() {
        if logit > logits[best] {
            best = token;
        }
    }
    best as u32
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
    out.iter_mut().for_each(|value| *value = gelu_exact(*value));
    out
}

/// Turns each head of the rows of `x`, `inner` floats each, by the row's
/// place, from `first` on: the numbers of a pair next to each other, as
/// ggml's normal rope does, the angles in single precision.
fn rope(x: &mut [f32], first: usize, inner: usize, head_dim: usize) {
    let step = ROPE_BASE.powf(-2.0 / head_dim as f32);
    let mut angles = vec![(0.0f32, 0.0f32); head_dim / 2];
    for (index, row) in x.chunks_mut(inner).enumerate() {
        let mut theta = (first + index) as f32;
        for angle in &mut angles {
            *angle = theta.sin_cos();
            theta *= step;
        }
        for head in row.chunks_mut(head_dim) {
            for (pair, &(sin, cos)) in head.chunks_mut(2).zip(&angles) {
                let (a, b) = (pair[0], pair[1]);
                pair[0] = a * cos - b * sin;
                pair[1] = a * sin + b * cos;
            }
        }
    }
}
