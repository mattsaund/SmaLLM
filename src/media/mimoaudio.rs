//! MiMo-V2.5's encoder of sounds (`mimo_audio`), as its model's code
//! (`modeling_mimo_v2.py`, with MiMo's audio tokenizer) runs it and
//! llama.cpp's `mtmd` ports it.
//!
//! The sound, at 24 kHz, becomes a log-mel spectrogram of 128 bands as
//! torchaudio makes it: frames of 960 samples every 240, the sound padded
//! by reflection, magnitudes summed on HTK's scale and floored at 10^-7.
//! Its frames go in segments of 60 seconds, each read on its own by the
//! tokenizer's encoder: two convolutions of 3 with exact GELUs, the second
//! with a step of 2, then causal blocks with a rope, every other one seeing
//! only the 128 rows before each row. What the third block put out is added
//! to what the last one put out, before a layer norm. Pairs of rows are
//! merged by a convolution and an exact GELU, and normalized. A residual
//! quantizer then gives each row 20 codes, each the nearest row of its
//! codebook to what the codebooks before it left.
//!
//! The codes, through the model's 20 tables, are summed into rows. Groups
//! of four rows, the last group filled with copies of the last row, go
//! through the blocks of a small Qwen2 that see their group both ways, and
//! a last RMS norm. Each group's rows side by side, through an exact GELU
//! network, make a row of the language model.
//!
//! llama.cpp departs in three places, and this follows the model: it fills
//! the last group with rows of zeros, it drops the last row before the
//! merge of pairs where the rows are odd, where the model adds a row of
//! zeros, and its small Qwen2's norms take the file's epsilon, 10^-5, where
//! the model's take Qwen2's, 10^-6.

use std::sync::Arc;

use super::vision::read_row;
use super::vit::{self, Activation, Pass, Vit};
use super::whisper::{convolution, convolve, gelu_exact};
use super::{Kind, Projector};
use crate::audio::mel::{MagnitudeMel, Scale, mel_filters};
use crate::error::{Error, Result};
use crate::model::{Layout, Linear, Media, Norm};

/// The rate the encoder hears at.
pub(crate) const SAMPLE_RATE: u32 = 24_000;

/// The frames of the spectrogram: samples, and the step between them.
const FFT: usize = 960;
const HOP: usize = 240;

/// The least magnitude whose log is taken.
const FLOOR: f32 = 1e-7;

/// The frames of a segment the tokenizer reads on its own, 60 seconds.
const SEGMENT: usize = 6000;

/// The block whose output is added to the last one's, the tokenizer's
/// `encoder_skip_layer_id` of 3, counted from one.
const SKIP_AFTER: usize = 2;

/// The rotary bases of the tokenizer's blocks and of the small Qwen2's.
const ROPE_BASE: f64 = 10_000.0;
const LOCAL_ROPE_BASE: f64 = 640_000.0;

/// The epsilon of the small Qwen2's RMS norms.
const LOCAL_EPS: f32 = 1e-6;

/// A block of the small Qwen2.
struct LocalBlock {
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

/// MiMo-V2.5's encoder of sounds.
pub(crate) struct MimoAudio {
    mel: MagnitudeMel,
    bands: usize,
    conv1: Linear,
    conv2: Linear,
    vit: Vit,
    post_norm: Norm,
    /// Which blocks see only the rows shortly before each row, and how many.
    windowed: Vec<bool>,
    window: usize,
    /// The merge of pairs of rows, a convolution of 2 with a step of 2.
    pool: Linear,
    pool_norm: Norm,
    /// Every codebook's rows, `max_bins` for each, and how many of them each
    /// uses.
    codebooks: Linear,
    bins: Vec<usize>,
    max_bins: usize,
    /// The model's tables of each code, `vocab` rows for each codebook.
    tables: Linear,
    vocab: usize,
    local: Vec<LocalBlock>,
    local_heads: usize,
    local_norm: Vec<f32>,
    group: usize,
    up: Linear,
    down: Linear,
}

impl MimoAudio {
    pub fn bind(projector: &Projector) -> Result<MimoAudio> {
        let settings = projector
            .settings(Kind::Sound)
            .expect("checked by the caller");
        let file = projector.gguf();
        let d = settings.width;
        let missing = |key: &str| Error::format(format!("missing key: {key}"));
        let bands = file
            .get_usize("clip.audio.num_mel_bins")
            .ok_or_else(|| missing("clip.audio.num_mel_bins"))?;
        let mut vit = Vit::bind_in(
            projector,
            "a",
            settings.layers,
            d,
            settings.n_ff,
            settings.heads,
            settings.eps,
            Activation::GeluErf,
        )?;
        if settings.layers <= SKIP_AFTER {
            return Err(Error::format("the encoder has too few blocks"));
        }
        // The output of a block is added before the last norm, which is
        // taken here.
        let post_norm = vit
            .post_norm
            .take()
            .ok_or_else(|| Error::format("missing tensor: a.post_ln.weight"))?;
        let modes = file
            .get_array("clip.audio.wa_pattern_mode")
            .ok_or_else(|| missing("clip.audio.wa_pattern_mode"))?;
        if modes.len() != settings.layers {
            return Err(Error::format(
                "the blocks' modes are not one for each block",
            ));
        }
        let windowed = (0..modes.len())
            .map(|at| modes.number(at) == Some(0.0))
            .collect();
        let window = file
            .get_usize("clip.audio.window_size")
            .ok_or_else(|| missing("clip.audio.window_size"))?;
        let dims = |name: &str| -> Result<Vec<usize>> {
            file.tensor(name)
                .map(|tensor| tensor.dims.clone())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let [dim, max_bins, quantizers] = dims("a.rvq.codebook.weight")?[..] else {
            return Err(Error::format("the codebooks are not a stack of tables"));
        };
        let sizes = file
            .get_array("clip.audio.rvq.codebook_size")
            .ok_or_else(|| missing("clip.audio.rvq.codebook_size"))?;
        let bins: Vec<usize> = (0..sizes.len())
            .filter_map(|at| sizes.number(at))
            .map(|bins| bins as usize)
            .collect();
        if dim != d || bins.len() != quantizers || bins.iter().any(|&b| b == 0 || b > max_bins) {
            return Err(Error::format("the codebooks do not match their sizes"));
        }
        let [_, vocab, tables_count] = dims("mm.a.code_embd.weight")?[..] else {
            return Err(Error::format("the tables of codes are not a stack"));
        };
        if tables_count != quantizers || bins.iter().any(|&b| b > vocab) {
            return Err(Error::format(
                "the tables of codes do not match the codebooks",
            ));
        }
        let group = file
            .get_usize("clip.audio.local_group_size")
            .filter(|&group| group > 0)
            .ok_or_else(|| missing("clip.audio.local_group_size"))?;
        let count = file
            .get_usize("clip.audio.local_block_count")
            .ok_or_else(|| missing("clip.audio.local_block_count"))?;
        let mut local = Vec::with_capacity(count);
        for index in 0..count {
            let name = |part: &str| format!("mm.a.local_blk.{index}.{part}");
            let n_ff = file
                .tensor(&name("ffn_gate.weight"))
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format("missing tensor: the small Qwen2's gate"))?;
            local.push(LocalBlock {
                norm1: projector.vector(&name("ln1.weight"), d)?,
                q: projector.linear(&name("attn_q"), d, d)?,
                k: projector.linear(&name("attn_k"), d, d)?,
                v: projector.linear(&name("attn_v"), d, d)?,
                out: projector.linear(&name("attn_out"), d, d)?,
                norm2: projector.vector(&name("ln2.weight"), d)?,
                gate: projector.linear(&name("ffn_gate"), n_ff, d)?,
                up: projector.linear(&name("ffn_up"), n_ff, d)?,
                down: projector.linear(&name("ffn_down"), d, n_ff)?,
            });
        }
        let hidden = file
            .tensor("mm.a.mlp.1.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.a.mlp.1.weight"))?;
        let filters = mel_filters(bands, FFT, SAMPLE_RATE, Scale::Htk, false);
        Ok(MimoAudio {
            mel: MagnitudeMel::new(FFT, FFT, HOP, filters, FLOOR),
            bands,
            conv1: convolution(projector, "a.conv1d.1", bands, d)?,
            conv2: convolution(projector, "a.conv1d.2", d, d)?,
            post_norm,
            windowed,
            window,
            pool: vit::matrix_of(projector, "a.downsample.conv.weight", d)?,
            pool_norm: projector.norm("a.downsample.norm", d)?,
            codebooks: vit::matrix_of(projector, "a.rvq.codebook.weight", max_bins * quantizers)?,
            bins,
            max_bins,
            tables: vit::matrix_of(projector, "mm.a.code_embd.weight", vocab * quantizers)?,
            vocab,
            local,
            local_heads: settings.heads,
            local_norm: projector.vector("mm.a.local_norm.weight", d)?,
            group,
            up: projector.linear("mm.a.mlp.1", hidden, d * group)?,
            down: projector.linear("mm.a.mlp.2", settings.output, hidden)?,
            vit,
        })
    }

    /// The rows the language model reads of `samples` at 24 kHz.
    pub fn rows_for(&self, samples: usize) -> usize {
        let frames = 1 + samples / HOP;
        let codes: usize = (0..frames)
            .step_by(SEGMENT)
            .map(|start| {
                let len = SEGMENT.min(frames - start);
                (len.saturating_sub(1) / 2 + 1).div_ceil(2)
            })
            .sum();
        codes.div_ceil(self.group).max(1)
    }

    /// The rows of `samples`, at 24 kHz.
    pub fn encode(&self, projector: &Projector, samples: &[f32], id: u64) -> Result<Arc<Media>> {
        let d = self.vit.width;
        // Padded by reflection, half a frame each side, as torch's STFT
        // pads a centered one.
        let pad = FFT / 2;
        let n = samples.len();
        let mut padded = vec![0.0f32; n + 2 * pad];
        for i in 0..pad {
            padded[i] = samples.get(pad - i).copied().unwrap_or(0.0);
            let mirrored = n.checked_sub(2 + i).and_then(|at| samples.get(at));
            padded[n + pad + i] = mirrored.copied().unwrap_or(0.0);
        }
        padded[pad..pad + n].copy_from_slice(samples);
        let frames = 1 + n / HOP;
        let by_band = self.mel.frames(&padded, frames);
        drop(padded);
        // Frames as rows of bands.
        let mut mel = vec![0.0f32; frames * self.bands];
        for (band, values) in by_band.chunks(frames).enumerate() {
            for (frame, &value) in values.iter().enumerate() {
                mel[frame * self.bands + band] = value;
            }
        }
        drop(by_band);
        let quantizers = self.bins.len();
        let mut codes = Vec::new();
        for segment in mel.chunks(SEGMENT * self.bands) {
            codes.extend(self.segment_codes(projector, segment)?);
        }
        drop(mel);
        let count = codes.len() / quantizers;
        if count == 0 {
            return Err(Error::invalid("the sound is too short"));
        }
        // Each row the sum of its codes' rows, the last group filled with
        // copies of the last row.
        let groups = count.div_ceil(self.group);
        let mut x = vec![0.0f32; groups * self.group * d];
        let map = projector.gguf().mapping();
        let mut row = vec![0.0f32; d];
        for (at, out) in x.chunks_mut(d).enumerate() {
            let frame = at.min(count - 1);
            for (quantizer, &code) in codes[frame * quantizers..][..quantizers].iter().enumerate() {
                read_row(
                    map,
                    &self.tables.matrix,
                    quantizer * self.vocab + code,
                    &mut row,
                );
                vit::add(out, &row);
            }
        }
        self.local_blocks(projector, &mut x);
        // Each group's rows side by side, through the network.
        let cols = d * self.group;
        let hidden = self.up.rows;
        let mut middle = vec![0.0f32; groups * hidden];
        vit::multiply(projector, &x, cols, &mut [(&self.up, &mut middle)]);
        drop(x);
        middle
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let mut rows = vec![0.0f32; groups * self.down.rows];
        vit::multiply(projector, &middle, hidden, &mut [(&self.down, &mut rows)]);
        Ok(Arc::new(Media::new(
            rows,
            self.down.rows,
            Layout::Line,
            id,
        )?))
    }

    /// The codes of a segment of the spectrogram, `bands` floats a frame:
    /// a code of each codebook for every row after the merge of pairs.
    fn segment_codes(&self, projector: &Projector, mel: &[f32]) -> Result<Vec<usize>> {
        let d = self.vit.width;
        let mut x = convolve(projector, &self.conv1, mel, self.bands, 1);
        x.iter_mut().for_each(|value| *value = gelu_exact(*value));
        let mut x = convolve(projector, &self.conv2, &x, d, 2);
        x.iter_mut().for_each(|value| *value = gelu_exact(*value));
        let n = x.len() / d;
        let head_dim = self.vit.head_dim;
        let rope = line_angles(n, head_dim, ROPE_BASE);
        // Each block alone, with its own mask: causal, and in the windowed
        // ones, no further back than the window.
        let mut skipped = Vec::new();
        for (block, &windowed) in self.windowed.iter().enumerate() {
            let window = self.window;
            let mask = move |_: usize, _: usize, query: usize, scores: &mut [f32]| {
                for (key, score) in scores.iter_mut().enumerate() {
                    if key > query || (windowed && query - key > window) {
                        *score = f32::NEG_INFINITY;
                    }
                }
            };
            let pass = Pass {
                rope: Some(&rope),
                rope_parts: 1,
                bias: Some(&mask),
                blocks: Some(block..block + 1),
                ..Pass::default()
            };
            self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
            if block == SKIP_AFTER {
                skipped = x.clone();
            }
        }
        vit::add(&mut x, &skipped);
        drop(skipped);
        let mut normed = vec![0.0f32; x.len()];
        vit::layer_norm_rows(projector, &x, &self.post_norm, self.vit.eps, &mut normed);
        // Pairs of rows merged, a row of zeros after an odd one, the two
        // rows' values of each channel together.
        let pairs = n.div_ceil(2);
        let mut gathered = vec![0.0f32; pairs * 2 * d];
        for (pair, out) in gathered.chunks_mut(2 * d).enumerate() {
            for tap in 0..2 {
                if let Some(row) = normed.get((2 * pair + tap) * d..(2 * pair + tap + 1) * d) {
                    for (channel, &value) in row.iter().enumerate() {
                        out[channel * 2 + tap] = value;
                    }
                }
            }
        }
        drop(normed);
        let mut pooled = vec![0.0f32; pairs * d];
        vit::multiply(
            projector,
            &gathered,
            2 * d,
            &mut [(&self.pool, &mut pooled)],
        );
        drop(gathered);
        pooled
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let mut residual = vec![0.0f32; pooled.len()];
        vit::layer_norm_rows(
            projector,
            &pooled,
            &self.pool_norm,
            self.vit.eps,
            &mut residual,
        );
        drop(pooled);
        Ok(self.quantize(projector, &mut residual, pairs))
    }

    /// The codes of `rows` rows of `residual`, codebook by codebook: each
    /// the row of the codebook nearest what is left, which is then taken
    /// from it, as the tokenizer's residual quantizer finds them.
    fn quantize(&self, projector: &Projector, residual: &mut [f32], rows: usize) -> Vec<usize> {
        let d = self.vit.width;
        let quantizers = self.bins.len();
        let mut codes = vec![0usize; rows * quantizers];
        let map = projector.gguf().mapping();
        let mut entry = vec![0.0f32; d];
        for (quantizer, &bins) in self.bins.iter().enumerate() {
            let book = Linear {
                first_row: quantizer * self.max_bins,
                rows: bins,
                bias: None,
                matrix: self.codebooks.matrix,
            };
            // Each entry's squared length.
            let mut lengths = vec![0.0f32; bins];
            for (bin, length) in lengths.iter_mut().enumerate() {
                read_row(map, &book.matrix, book.first_row + bin, &mut entry);
                *length = entry.iter().map(|value| value * value).sum();
            }
            let mut dots = vec![0.0f32; rows * bins];
            vit::multiply(projector, residual, d, &mut [(&book, &mut dots)]);
            for (row, scores) in dots.chunks(bins).enumerate() {
                let mut best = (0, f32::NEG_INFINITY);
                for (bin, (&dot, &length)) in scores.iter().zip(&lengths).enumerate() {
                    let score = 2.0 * dot - length;
                    if score > best.1 {
                        best = (bin, score);
                    }
                }
                codes[row * quantizers + quantizer] = best.0;
                read_row(map, &book.matrix, book.first_row + best.0, &mut entry);
                for (value, &taken) in residual[row * d..(row + 1) * d].iter_mut().zip(&entry) {
                    *value -= taken;
                }
            }
        }
        codes
    }

    /// The small Qwen2 over `x`, groups of `group` rows that see each other
    /// both ways, each counting its places from zero, and its last norm.
    fn local_blocks(&self, projector: &Projector, x: &mut [f32]) {
        let d = self.vit.width;
        let n = x.len() / d;
        let heads = self.local_heads;
        let head_dim = d / heads;
        let rope = line_angles(self.group, head_dim, LOCAL_ROPE_BASE);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut h = vec![0.0f32; x.len()];
        let (mut q, mut k, mut v) = (
            vec![0.0f32; x.len()],
            vec![0.0f32; x.len()],
            vec![0.0f32; x.len()],
        );
        let mut mixed = vec![0.0f32; x.len()];
        let mut scores = vec![0.0f32; self.group];
        for block in &self.local {
            h.copy_from_slice(x);
            for row in h.chunks_mut(d) {
                vit::rms_norm(row, &block.norm1, LOCAL_EPS);
            }
            vit::multiply(
                projector,
                &h,
                d,
                &mut [(&block.q, &mut q), (&block.k, &mut k), (&block.v, &mut v)],
            );
            for (at, (q_row, k_row)) in q.chunks_mut(d).zip(k.chunks_mut(d)).enumerate() {
                let angles = &rope[(at % self.group) * head_dim..][..head_dim];
                for head in 0..heads {
                    turn_halves(&mut q_row[head * head_dim..][..head_dim], angles);
                    turn_halves(&mut k_row[head * head_dim..][..head_dim], angles);
                }
            }
            // Attention within each group, both ways.
            for first in (0..n).step_by(self.group) {
                for head in 0..heads {
                    // The floats of the head in row `at`.
                    let part = |at: usize| at * d + head * head_dim..at * d + (head + 1) * head_dim;
                    for query in first..first + self.group {
                        let mut top = f32::NEG_INFINITY;
                        for (key, score) in scores.iter_mut().enumerate() {
                            let dot: f32 = q[part(query)]
                                .iter()
                                .zip(&k[part(first + key)])
                                .map(|(a, b)| a * b)
                                .sum();
                            *score = dot * scale;
                            top = top.max(*score);
                        }
                        let mut sum = 0.0f32;
                        for score in scores.iter_mut() {
                            *score = (*score - top).exp();
                            sum += *score;
                        }
                        let out = &mut mixed[query * d + head * head_dim..][..head_dim];
                        out.fill(0.0);
                        for (key, &weight) in scores.iter().enumerate() {
                            for (value, &from) in out.iter_mut().zip(&v[part(first + key)]) {
                                *value += weight / sum * from;
                            }
                        }
                    }
                }
            }
            vit::multiply(projector, &mixed, d, &mut [(&block.out, &mut h)]);
            vit::add(x, &h);
            h.copy_from_slice(x);
            for row in h.chunks_mut(d) {
                vit::rms_norm(row, &block.norm2, LOCAL_EPS);
            }
            let n_ff = block.gate.rows;
            let (mut gate, mut up) = (vec![0.0f32; n * n_ff], vec![0.0f32; n * n_ff]);
            vit::multiply(
                projector,
                &h,
                d,
                &mut [(&block.gate, &mut gate), (&block.up, &mut up)],
            );
            for (gate, &up) in gate.iter_mut().zip(&up) {
                *gate = *gate / (1.0 + (-*gate).exp()) * up;
            }
            vit::multiply(projector, &gate, n_ff, &mut [(&block.down, &mut h)]);
            vit::add(x, &h);
        }
        for row in x.chunks_mut(d) {
            vit::rms_norm(row, &self.local_norm, LOCAL_EPS);
        }
    }
}

/// The `(cos, sin)` of each pair of a head of `head_dim` for places `0..n`
/// of a line, rows of `head_dim` floats, at `base`: pair `i` turns by the
/// place times `base^(-2i / head_dim)`.
fn line_angles(n: usize, head_dim: usize, base: f64) -> Vec<f32> {
    let pairs = head_dim / 2;
    let mut out = Vec::with_capacity(n * head_dim);
    for place in 0..n {
        for pair in 0..pairs {
            let angle = place as f64 * base.powf(-2.0 * pair as f64 / head_dim as f64);
            let (sin, cos) = angle.sin_cos();
            out.push(cos as f32);
            out.push(sin as f32);
        }
    }
    out
}

/// Turns a head by `angles`, its first half paired with its second, as
/// `rotate_half` does.
fn turn_halves(head: &mut [f32], angles: &[f32]) {
    let half = head.len() / 2;
    let (low, high) = head.split_at_mut(half);
    for ((a, b), angle) in low.iter_mut().zip(high).zip(angles.chunks_exact(2)) {
        let (x0, x1) = (*a, *b);
        *a = x0 * angle[0] - x1 * angle[1];
        *b = x0 * angle[1] + x1 * angle[0];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_by_place_zero_keeps_a_head() {
        let angles = line_angles(3, 4, 10_000.0);
        let mut head = [1.0f32, 2.0, 3.0, 4.0];
        turn_halves(&mut head, &angles[..4]);
        assert_eq!(head, [1.0, 2.0, 3.0, 4.0]);
        // Place 1: the first pair turns by one radian.
        let mut head = [1.0f32, 0.0, 0.0, 0.0];
        turn_halves(&mut head, &angles[4..8]);
        assert!((head[0] - 1f32.cos()).abs() < 1e-6 && (head[2] - 1f32.sin()).abs() < 1e-6);
    }
}
