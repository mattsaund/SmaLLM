//! Nemotron Transcribe's encoder of sounds (`nemotron_transcribe`): NeMo's
//! parallel encoder of speech and of speakers, as llama.cpp's `mtmd` ports
//! it.
//!
//! The spectrogram is NeMo's, as Parakeet's is (`conformer.rs`), a frame
//! every 160 samples. The sound is read in windows of 40 seconds, with 4
//! seconds of context either side where it has them, and two experts read
//! each window, eight frames side by side to a row, a row every 80
//! milliseconds.
//!
//! The speech expert reads the spectrogram with each band brought to a mean
//! of nothing and a deviation of one over the whole sound: a map, a layer
//! norm, 32 blocks of layer norms with norms of the queries and keys, a rope
//! on the first half of each head and exact GELU networks, and a layer norm.
//!
//! The speaker expert (a Sortformer) reads the spectrogram as it is, after
//! the rows it keeps of the windows before: a map, 31 such blocks with a rope
//! on whole heads and no norms of the queries and keys, and a head that says
//! how likely each of 8 speakers is to be heard in each 10 milliseconds,
//! averaged over each row.
//!
//! Each row of speech, layer-normed, has added a map of which speakers are
//! more likely heard than not, layer-normed too, and a map makes it the
//! language model's. Between windows, the speaker expert keeps rows as NeMo's
//! streaming Sortformer keeps them: the newest in a queue of 40 rows, and
//! those the queue lets go in a cache of 188, which keeps the rows that tell
//! each speaker best, and rows of silence.

use std::sync::Arc;

use super::conformer::{nemo_logs, nemo_mel};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Projector};
use crate::audio::mel::MagnitudeMel;
use crate::error::{Error, Result};
use crate::model::{Layout, Linear, Media, Norm};

/// Rows of a window, and of the context either side of it.
const CORE: usize = 500;
const SIDE: usize = 50;

/// The speaker expert's queue and cache, in rows.
const FIFO: usize = 40;
const CACHE: usize = 188;
/// Rows of silence the cache keeps for each speaker.
const SILENCE: usize = 1;
/// A speaker is heard in a row where its likelihood is over this.
const HEARD: f32 = 0.5;
/// What the cache scores rows by, as NeMo's `SortformerModules` does.
const SCORE_FLOOR: f32 = 0.25;
const BOOST_LATEST: f32 = 0.05;
const STRONG_RATE: f32 = 0.75;
const WEAK_RATE: f32 = 1.5;
const LEAST_RATE: f32 = 0.5;
const SCORE_OFFSET: f32 = 2.0;
const STRONG_BOOST: f32 = 4.0;
const WEAK_BOOST: f32 = 2.0;
const SPEECH: f32 = 0.5;

/// The base of the ropes.
const ROPE_BASE: f32 = 10_000.0;

/// Nemotron Transcribe's encoder of sounds.
pub(crate) struct Transcribe {
    mel: MagnitudeMel,
    bands: usize,
    /// Frames side by side in a row.
    stack: usize,
    speech_in: Linear,
    speech: Vit,
    /// The dimensions of a head of speech that turn.
    rope_dims: usize,
    speaker_in: Linear,
    speaker: Vit,
    head_proj: Linear,
    /// A convolution of 3 over the rows, each of 8 frames of the head.
    head_up: Linear,
    head_fc1: Linear,
    head_fc2: Linear,
    silence: Vec<f32>,
    speech_norm: Norm,
    speaker_norm: Norm,
    speaker_map: Linear,
    fc: Linear,
    eps: f32,
}

/// What the speaker expert keeps between windows: its cache of rows with
/// their likelihoods, and its queue.
#[derive(Default)]
struct Speakers {
    cache: Vec<f32>,
    likely: Vec<f32>,
    queue: Vec<f32>,
}

impl Transcribe {
    pub fn bind(projector: &Projector) -> Result<Transcribe> {
        let settings = projector
            .settings(Kind::Sound)
            .ok_or_else(|| Error::invalid("the file has no encoder of sounds"))?;
        let file = projector.gguf();
        let wrong = |key: &str| Error::format(format!("missing or invalid metadata: {key}"));
        let bands = file
            .get_usize("clip.audio.num_mel_bins")
            .filter(|bands| (1..=256).contains(bands))
            .ok_or_else(|| wrong("clip.audio.num_mel_bins"))?;
        let stack = file
            .get_usize("clip.audio.subsampling_factor")
            .filter(|&stack| stack == 8)
            .ok_or_else(|| wrong("clip.audio.subsampling_factor"))?;
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let width = settings.width;
        let mut speech = Vit::bind_in(
            projector,
            "a",
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            Activation::GeluErf,
        )?;
        speech.rms = false;
        let rope_dims = file
            .get_usize("clip.audio.rope_dims")
            .filter(|&dims| dims > 0 && dims % 2 == 0 && dims <= speech.head_dim)
            .ok_or_else(|| wrong("clip.audio.rope_dims"))?;
        if speech.head_dim % rope_dims != 0 {
            return Err(Error::format("the rope does not split a head of speech"));
        }
        let speaker_width = rows("a.spk.input_projection.weight")?;
        let speaker_layers = file
            .get_usize("clip.audio.spk.block_count")
            .filter(|&layers| layers > 0)
            .ok_or_else(|| wrong("clip.audio.spk.block_count"))?;
        let speaker_heads = file
            .get_usize("clip.audio.spk.head_count")
            .filter(|&heads| heads > 0 && speaker_width % heads == 0)
            .ok_or_else(|| wrong("clip.audio.spk.head_count"))?;
        let speaker_ff = rows("a.spk.blk.0.ffn_up.weight")?;
        let speaker = Vit::bind_in(
            projector,
            "a.spk",
            speaker_layers,
            speaker_width,
            speaker_ff,
            speaker_heads,
            settings.eps,
            Activation::GeluErf,
        )?;
        let inputs = stack * bands;
        let tf = rows("a.spk.head.proj.weight")?;
        // A convolution's outputs are its outermost dimension, which
        // `rows` multiplies with its kernel's width.
        let up_rows = file
            .tensor("a.spk.head.upsample.weight")
            .and_then(|tensor| tensor.dims.last().copied())
            .ok_or_else(|| Error::format("missing tensor: a.spk.head.upsample.weight"))?;
        let mut head_up = vit::matrix_of(projector, "a.spk.head.upsample.weight", up_rows)?;
        if head_up.matrix.cols != tf * 3 || up_rows != stack * tf {
            return Err(Error::format(
                "the speaker head's upsampling has another shape",
            ));
        }
        head_up.bias = Some(projector.vector("a.spk.head.upsample.bias", up_rows)?);
        let speakers = rows("a.spk.head.fc2.weight")?;
        let mut speaker_map = vit::matrix_of(projector, "a.fusion.spk_kernel", width)?;
        if speaker_map.matrix.cols != speakers {
            return Err(Error::format("the fusion of speakers has another shape"));
        }
        speaker_map.bias = None;
        Ok(Transcribe {
            mel: nemo_mel(projector, bands)?,
            bands,
            stack,
            speech_in: projector.linear("a.input_projection", width, inputs)?,
            speech,
            rope_dims,
            speaker_in: projector.linear("a.spk.input_projection", speaker_width, inputs)?,
            speaker,
            head_proj: projector.linear("a.spk.head.proj", tf, speaker_width)?,
            head_up,
            head_fc1: projector.linear("a.spk.head.fc1", tf, tf)?,
            head_fc2: projector.linear("a.spk.head.fc2", speakers, tf)?,
            silence: projector.vector("a.spk.head.sil_emb", speaker_width)?,
            speech_norm: projector.norm("a.fusion.asr_norm", width)?,
            speaker_norm: projector.norm("a.fusion.spk_norm", speakers)?,
            speaker_map,
            fc: projector.linear("mm.a.fc", settings.output, width)?,
            eps: settings.eps,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.fc.rows
    }

    /// The rows it makes of `samples` samples: one for every 8 frames.
    pub fn rows_for(samples: usize) -> usize {
        (samples / 160).div_ceil(8)
    }

    /// The rows of a sound at 16 kHz.
    pub fn encode(&self, projector: &Projector, samples: &[f32], id: u64) -> Result<Arc<Media>> {
        if samples.len() < 512 {
            return Err(Error::invalid("the sound is too short to hear"));
        }
        // The frames of the sound, without the last of the padding.
        let (logs, all) = nemo_logs(&self.mel, samples);
        let frames = samples.len() / 160;
        let raw: Vec<f32> = logs
            .chunks(all)
            .flat_map(|band| band[..frames].iter().copied())
            .collect();
        drop(logs);
        // Each band over the whole sound, for the speech expert.
        let mut normed = raw.clone();
        for band in normed.chunks_mut(frames) {
            let mean = band.iter().map(|&v| f64::from(v)).sum::<f64>() / frames as f64;
            let squares = band
                .iter()
                .map(|&v| (f64::from(v) - mean).powi(2))
                .sum::<f64>();
            let deviation = (squares / (frames as f64 - 1.0)).sqrt() + 1e-5;
            for value in band.iter_mut() {
                *value = ((f64::from(*value) - mean) / deviation) as f32;
            }
        }
        let sub = self.stack;
        let (core, side) = (CORE * sub, SIDE * sub);
        let windows = frames.div_ceil(core).max(1);
        let mut out = Vec::with_capacity(Transcribe::rows_for(samples.len()) * self.width());
        let mut speakers = Speakers::default();
        for window in 0..windows {
            let core_begin = window * core;
            let core_end = (core_begin + core).min(frames);
            let begin = core_begin.saturating_sub(side);
            let end = (core_end + side).min(frames);
            let left = (core_begin - begin) / sub;
            let count = (core_end - core_begin).div_ceil(sub);
            let last = window + 1 == windows;
            let rows = self.window(
                projector,
                (&raw, &normed, frames),
                begin..end,
                &mut speakers,
                (left, count, last),
            )?;
            out.extend_from_slice(&rows[left * self.width()..(left + count) * self.width()]);
        }
        Ok(Arc::new(Media::new(out, self.width(), Layout::Line, id)?))
    }

    /// The rows of a window of frames `range`, and the speaker expert's
    /// state carried over to the next window unless it is the `last`: the
    /// window's `count` rows after its first `left` are the ones it adds.
    fn window(
        &self,
        projector: &Projector,
        (raw, normed, frames): (&[f32], &[f32], usize),
        range: std::ops::Range<usize>,
        speakers: &mut Speakers,
        (left, count, last): (usize, usize, bool),
    ) -> Result<Vec<f32>> {
        let rows = range.len().div_ceil(self.stack);
        // Eight frames side by side to a row, zeros past the window's end.
        let stack = |logs: &[f32]| {
            let cols = self.stack * self.bands;
            let mut out = vec![0.0f32; rows * cols];
            for (offset, frame) in range.clone().enumerate() {
                let row = &mut out[offset / self.stack * cols..][..cols];
                let at = (offset % self.stack) * self.bands;
                for band in 0..self.bands {
                    row[at + band] = logs[band * frames + frame];
                }
            }
            out
        };
        // The speech expert.
        let d = self.speech.width;
        let mut speech = vec![0.0f32; rows * d];
        vit::multiply(
            projector,
            &stack(normed),
            self.stack * self.bands,
            &mut [(&self.speech_in, &mut speech)],
        );
        let parts = self.speech.head_dim / self.rope_dims;
        let angles = rope(rows, self.speech.head_dim, self.rope_dims, parts);
        let pass = Pass {
            rope: Some(&angles),
            rope_parts: parts,
            ..Pass::default()
        };
        self.speech
            .run(projector, &mut speech, &pass, |_, _| Ok(()))?;
        // The speaker expert, after the rows kept of the windows before.
        let sd = self.speaker.width;
        let mut chunk = vec![0.0f32; rows * sd];
        vit::multiply(
            projector,
            &stack(raw),
            self.stack * self.bands,
            &mut [(&self.speaker_in, &mut chunk)],
        );
        let mut x = Vec::with_capacity(speakers.cache.len() + speakers.queue.len() + chunk.len());
        x.extend_from_slice(&speakers.cache);
        x.extend_from_slice(&speakers.queue);
        x.extend_from_slice(&chunk);
        let before = (x.len() - chunk.len()) / sd;
        let head_dim = self.speaker.head_dim;
        let angles = rope(x.len() / sd, head_dim, head_dim, 1);
        let pass = Pass {
            rope: Some(&angles),
            rope_parts: 1,
            ..Pass::default()
        };
        self.speaker.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        let likely = self.likely(projector, &x);
        drop(x);
        // The speakers heard in each row of the window, a map of them added
        // to each row of speech.
        let n_spk = self.head_fc2.rows;
        let mut heard = vec![0.0f32; rows * n_spk];
        for (row, likely) in heard
            .chunks_mut(n_spk)
            .zip(likely[before * n_spk..].chunks(n_spk))
        {
            for (heard, &likely) in row.iter_mut().zip(likely) {
                *heard = if likely - HEARD > 0.0 { 1.0 } else { 0.0 };
            }
        }
        let mut heard_normed = vec![0.0f32; heard.len()];
        vit::layer_norm_rows(
            projector,
            &heard,
            &self.speaker_norm,
            self.eps,
            &mut heard_normed,
        );
        let mut fused = vec![0.0f32; speech.len()];
        vit::layer_norm_rows(projector, &speech, &self.speech_norm, self.eps, &mut fused);
        drop(speech);
        let mut mapped = vec![0.0f32; fused.len()];
        vit::multiply(
            projector,
            &heard_normed,
            n_spk,
            &mut [(&self.speaker_map, &mut mapped)],
        );
        vit::add(&mut fused, &mapped);
        drop(mapped);
        let mut out = vec![0.0f32; rows * self.fc.rows];
        vit::multiply(projector, &fused, d, &mut [(&self.fc, &mut out)]);
        if !last {
            self.carry(speakers, &chunk, &likely, left, count);
        }
        Ok(out)
    }

    /// How likely each speaker is heard in each row of `x`, the speaker
    /// expert's rows: the head's 8 frames of each row, averaged.
    fn likely(&self, projector: &Projector, x: &[f32]) -> Vec<f32> {
        let sd = self.speaker.width;
        let n = x.len() / sd;
        let tf = self.head_proj.rows;
        let mut proj = vec![0.0f32; n * tf];
        vit::multiply(projector, x, sd, &mut [(&self.head_proj, &mut proj)]);
        // A convolution of 3 over the rows, zeros past either end.
        let cols = tf * 3;
        let mut patches = vec![0.0f32; n * cols];
        for (t, patch) in patches.chunks_mut(cols).enumerate() {
            for tap in 0..3 {
                let Some(source) = (t + tap).checked_sub(1).filter(|&s| s < n) else {
                    continue;
                };
                for (channel, &value) in proj[source * tf..][..tf].iter().enumerate() {
                    patch[channel * 3 + tap] = value;
                }
            }
        }
        drop(proj);
        let up_rows = self.head_up.rows;
        let mut up = vec![0.0f32; n * up_rows];
        vit::multiply(projector, &patches, cols, &mut [(&self.head_up, &mut up)]);
        drop(patches);
        // Each row's output is 8 frames of the head's width.
        up.iter_mut().for_each(|value| *value = value.max(0.0));
        let mut hidden = vec![0.0f32; up.len()];
        vit::multiply(projector, &up, tf, &mut [(&self.head_fc1, &mut hidden)]);
        drop(up);
        hidden.iter_mut().for_each(|value| *value = value.max(0.0));
        let n_spk = self.head_fc2.rows;
        let mut frames = vec![0.0f32; n * self.stack * n_spk];
        vit::multiply(projector, &hidden, tf, &mut [(&self.head_fc2, &mut frames)]);
        let mut likely = vec![0.0f32; n * n_spk];
        for (row, frames) in likely
            .chunks_mut(n_spk)
            .zip(frames.chunks(self.stack * n_spk))
        {
            for frame in frames.chunks(n_spk) {
                for (sum, &value) in row.iter_mut().zip(frame) {
                    *sum += 1.0 / (1.0 + (-value).exp());
                }
            }
            row.iter_mut().for_each(|sum| *sum /= self.stack as f32);
        }
        likely
    }

    /// NeMo's `streaming_update`: the window's `count` rows after its first
    /// `left` join the queue, those it lets go join the cache, and the cache
    /// is brought back to its size. `chunk` holds the window's rows as the
    /// speaker expert reads them, and `likely` the likelihoods of the cache's,
    /// the queue's and the window's rows.
    fn carry(
        &self,
        speakers: &mut Speakers,
        chunk: &[f32],
        likely: &[f32],
        left: usize,
        count: usize,
    ) {
        let d = self.speaker.width;
        let n_spk = self.head_fc2.rows;
        let n_cache = speakers.cache.len() / d;
        let n_queue = speakers.queue.len() / d;
        let mut queue_likely = likely[n_cache * n_spk..(n_cache + n_queue) * n_spk].to_vec();
        speakers
            .queue
            .extend_from_slice(&chunk[left * d..(left + count) * d]);
        let core = &likely[(n_cache + n_queue + left) * n_spk..];
        queue_likely.extend_from_slice(&core[..count * n_spk]);
        let pop = (n_queue + count).saturating_sub(FIFO);
        speakers.cache.extend_from_slice(&speakers.queue[..pop * d]);
        speakers
            .likely
            .extend_from_slice(&queue_likely[..pop * n_spk]);
        speakers.queue.drain(..pop * d);
        compress(speakers, d, n_spk, &self.silence);
    }
}

/// The rope of `rows` rows for heads of `head_dim`, in `parts` parts of
/// `dims` each: the first turns by the row's place in NEOX's layout, as
/// ggml computes the angles in single precision, and the others stay.
fn rope(rows: usize, head_dim: usize, dims: usize, parts: usize) -> Vec<f32> {
    let pairs = dims / 2;
    let step = ROPE_BASE.powf(-2.0 / dims as f32);
    let mut out = Vec::with_capacity(rows * head_dim);
    for row in 0..rows {
        let mut theta = row as f32;
        for _ in 0..pairs {
            out.push(theta.cos());
            out.push(theta.sin());
            theta *= step;
        }
        for _ in 1..parts {
            for _ in 0..pairs {
                out.extend([1.0, 0.0]);
            }
        }
    }
    out
}

/// The indices of the `k` largest of `values`, the lower index first of
/// equal ones.
fn top(values: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
    order.truncate(k.min(values.len()));
    order
}

/// NeMo's `_compress_spkcache`, as llama.cpp runs it on the scores' factors:
/// the cache keeps the [`CACHE`] rows that score best, speaker by speaker,
/// with rows of silence, in their order.
fn compress(speakers: &mut Speakers, d: usize, n_spk: usize, silence: &[f32]) {
    let n = speakers.cache.len() / d;
    let per_speaker = (CACHE / n_spk).saturating_sub(SILENCE);
    let strong = (per_speaker as f32 * STRONG_RATE).floor() as usize;
    let weak = (per_speaker as f32 * WEAK_RATE).floor() as usize;
    let least = (per_speaker as f32 * LEAST_RATE).floor() as usize;
    let latest = BOOST_LATEST.exp();
    // Speaker after speaker, each row's score and then its silence's.
    let each = n + SILENCE;
    let mut scores = vec![f32::INFINITY; n_spk * each];
    for (speaker, scores) in scores.chunks_mut(each).enumerate() {
        let mut positive = 0;
        for (t, score) in scores[..n].iter_mut().enumerate() {
            let likely = &speakers.likely[t * n_spk..(t + 1) * n_spk];
            let mut product = 1.0f32;
            for (other, &p) in likely.iter().enumerate() {
                if other != speaker {
                    product *= (1.0 - p).max(SCORE_FLOOR);
                }
            }
            product *= likely[speaker].max(SCORE_FLOOR);
            *score = if likely[speaker] > SPEECH {
                product * SCORE_OFFSET
            } else {
                0.0
            };
            positive += usize::from(*score > 1.0);
        }
        if positive >= least {
            // Scores of one or less are dropped, and so is a score that is
            // not a number, which NeMo's `scores > 1` never keeps.
            for score in scores[..n].iter_mut() {
                if (*score).partial_cmp(&1.0) != Some(std::cmp::Ordering::Greater) {
                    *score = 0.0;
                }
            }
        }
        for score in scores[CACHE.min(n)..n].iter_mut() {
            *score *= latest;
        }
        for t in top(&scores[..n], strong) {
            scores[t] *= STRONG_BOOST;
        }
        for t in top(&scores[..n], weak) {
            scores[t] *= WEAK_BOOST;
        }
    }
    let placeholder = scores.len();
    let mut picked: Vec<usize> = top(&scores, CACHE)
        .into_iter()
        .map(|index| {
            if scores[index] == 0.0 {
                placeholder
            } else {
                index
            }
        })
        .collect();
    picked.sort_unstable();
    let mut cache = vec![0.0f32; CACHE * d];
    let mut likely = vec![0.0f32; CACHE * n_spk];
    for (slot, &index) in picked.iter().enumerate() {
        let t = (index != placeholder)
            .then(|| index % each)
            .filter(|&t| t < n);
        let row = &mut cache[slot * d..(slot + 1) * d];
        match t {
            Some(t) => {
                row.copy_from_slice(&speakers.cache[t * d..(t + 1) * d]);
                likely[slot * n_spk..(slot + 1) * n_spk]
                    .copy_from_slice(&speakers.likely[t * n_spk..(t + 1) * n_spk]);
            }
            None => row.copy_from_slice(silence),
        }
    }
    speakers.cache = cache;
    speakers.likely = likely;
}
