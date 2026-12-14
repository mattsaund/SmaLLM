//! Granite Speech's encoder of sounds (`granite_speech`), as llama.cpp's
//! `mtmd` runs it.
//!
//! The sound becomes a spectrogram of 80 bands on HTK's mel scale, frames
//! of 512 samples 160 apart with the sound reflected at each end, logs of
//! ten clamped 8 below the loudest and scaled as Whisper's. Each pair of
//! frames is one row of 160. A map widens the rows, and Conformer blocks
//! follow: half a SiLU network, attention within blocks of 200 rows whose
//! scores add each query against a learned row for its distance to each
//! key (Shaw's relative positions), a convolution module, the other half
//! network and a norm. After the middle block, a CTC head's softmax over
//! its labels is mapped back and added to the rows.
//!
//! A Q-Former makes the language model's rows: three learned queries for
//! each window of 15 rows attend to each other and then to the window, and
//! a map makes each the model's width.

use std::ops::Range;
use std::sync::Arc;

use super::vit;
use super::{Kind, Projector, SharedOut};
use crate::audio::mel::{MagnitudeMel, SAMPLE_RATE, Scale, hann, mel_filters};
use crate::error::{Error, Result};
use crate::model::{Layout, Linear, Media, Norm};

/// The samples of a frame of the transform, of its window, and between
/// frames.
const FFT: usize = 512;
const WINDOW: usize = 400;
const HOP: usize = 160;

/// The bands of the spectrogram, before frames are paired.
const BANDS: usize = 80;

/// The floor of the mel values whose log is taken.
const FLOOR: f32 = 1e-10;

/// The norms of the Q-Former.
const QFORMER_EPS: f32 = 1e-12;

/// A Conformer block.
struct Block {
    first_norm: Norm,
    first_up: Linear,
    first_down: Linear,
    attention_norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    /// A row of a head's width for each distance, from `-max_pos` on.
    distances: Vec<f32>,
    conv_norm: Norm,
    pw1: Linear,
    /// The depthwise kernel, a row of the channels' weights for each tap.
    depthwise: Vec<f32>,
    /// The batch norm, folded into a scale and a shift a channel.
    scale: Vec<f32>,
    shift: Vec<f32>,
    pw2: Linear,
    second_norm: Norm,
    second_up: Linear,
    second_down: Linear,
    out_norm: Norm,
}

/// A layer of a Q-Former: the queries attend to each other, then to the
/// rows of their window, then go through a GELU network, each step added
/// to them and normalized.
pub(crate) struct QFormerLayer {
    self_q: Linear,
    self_k: Linear,
    self_v: Linear,
    self_out: Linear,
    self_norm: Norm,
    cross_q: Linear,
    cross_k: Linear,
    cross_v: Linear,
    cross_out: Linear,
    cross_norm: Norm,
    up: Linear,
    down: Linear,
    ffn_norm: Norm,
    heads: usize,
    /// Whether the network's GELU is exact rather than tanh's.
    exact: bool,
}

impl QFormerLayer {
    /// The layer whose tensors `name` names from their parts (`self_attn_q`
    /// and so on), of rows of `width` with `heads` heads, reading rows of
    /// `encoded` floats.
    pub(crate) fn bind(
        projector: &Projector,
        name: impl Fn(&str) -> String,
        width: usize,
        encoded: usize,
        heads: usize,
        exact: bool,
    ) -> Result<QFormerLayer> {
        let file = projector.gguf();
        let hidden = file
            .tensor(&format!("{}.weight", name("ffn_up")))
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: the Q-Former's network"))?;
        if heads == 0 || width % heads != 0 {
            return Err(Error::format("the Q-Former's heads do not divide its rows"));
        }
        let linear =
            |part: &str, rows: usize, cols: usize| projector.linear(&name(part), rows, cols);
        Ok(QFormerLayer {
            self_q: linear("self_attn_q", width, width)?,
            self_k: linear("self_attn_k", width, width)?,
            self_v: linear("self_attn_v", width, width)?,
            self_out: linear("self_attn_out", width, width)?,
            self_norm: projector.norm(&name("self_attn_norm"), width)?,
            cross_q: linear("cross_attn_q", width, width)?,
            cross_k: linear("cross_attn_k", width, encoded)?,
            cross_v: linear("cross_attn_v", width, encoded)?,
            cross_out: linear("cross_attn_out", width, width)?,
            cross_norm: projector.norm(&name("cross_attn_norm"), width)?,
            up: linear("ffn_up", hidden, width)?,
            down: linear("ffn_down", width, hidden)?,
            ffn_norm: projector.norm(&name("ffn_norm"), width)?,
            heads,
            exact,
        })
    }

    /// Runs `queries`, `count` rows for each window, against `encoded`,
    /// `window` rows of `cols` for each window.
    pub(crate) fn run(
        &self,
        projector: &Projector,
        queries: &mut [f32],
        count: usize,
        encoded: &[f32],
        window: usize,
        cols: usize,
    ) {
        let d = self.self_q.rows;
        let rows = queries.len() / d;
        let (mut q, mut k, mut v) = (
            vec![0.0f32; rows * d],
            vec![0.0f32; rows * d],
            vec![0.0f32; rows * d],
        );
        vit::multiply(
            projector,
            queries,
            d,
            &mut [
                (&self.self_q, &mut q),
                (&self.self_k, &mut k),
                (&self.self_v, &mut v),
            ],
        );
        let attended = attend_windows(&q, &k, &v, d, self.heads, count, count);
        let mut out = vec![0.0f32; rows * d];
        vit::multiply(projector, &attended, d, &mut [(&self.self_out, &mut out)]);
        vit::add(&mut out, queries);
        vit::layer_norm_rows(projector, &out, &self.self_norm, QFORMER_EPS, queries);
        let keys = encoded.len() / cols;
        let (mut k, mut v) = (vec![0.0f32; keys * d], vec![0.0f32; keys * d]);
        vit::multiply(projector, queries, d, &mut [(&self.cross_q, &mut q)]);
        vit::multiply(
            projector,
            encoded,
            cols,
            &mut [(&self.cross_k, &mut k), (&self.cross_v, &mut v)],
        );
        let attended = attend_windows(&q, &k, &v, d, self.heads, count, window);
        vit::multiply(projector, &attended, d, &mut [(&self.cross_out, &mut out)]);
        vit::add(&mut out, queries);
        vit::layer_norm_rows(projector, &out, &self.cross_norm, QFORMER_EPS, queries);
        let hidden = self.up.rows;
        let mut up = vec![0.0f32; rows * hidden];
        vit::multiply(projector, queries, d, &mut [(&self.up, &mut up)]);
        match self.exact {
            true => up
                .iter_mut()
                .for_each(|value| *value = super::whisper::gelu_exact(*value)),
            false => {
                let ones = vec![1.0f32; hidden];
                for row in up.chunks_mut(hidden) {
                    projector.kernels().gelu_mul(row, &ones);
                }
            }
        }
        vit::multiply(projector, &up, hidden, &mut [(&self.down, &mut out)]);
        vit::add(&mut out, queries);
        vit::layer_norm_rows(projector, &out, &self.ffn_norm, QFORMER_EPS, queries);
    }
}

/// Attention of each window's `count` queries to its `keys` keys, with
/// `heads` heads over rows of `d`, all of every window seen.
fn attend_windows(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d: usize,
    heads: usize,
    count: usize,
    keys: usize,
) -> Vec<f32> {
    let head_dim = d / heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let rows = q.len() / d;
    let mut out = vec![0.0f32; rows * d];
    let mut scores = vec![0.0f32; keys];
    for row in 0..rows {
        let window = row / count;
        for head in 0..heads {
            let at = head * head_dim;
            let qh = &q[row * d + at..][..head_dim];
            let mut top = f32::NEG_INFINITY;
            for (key, score) in scores.iter_mut().enumerate() {
                let kh = &k[(window * keys + key) * d + at..][..head_dim];
                *score = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                top = top.max(*score);
            }
            let mut sum = 0.0f32;
            for score in scores.iter_mut() {
                *score = (*score - top).exp();
                sum += *score;
            }
            let target = &mut out[row * d + at..][..head_dim];
            for (key, &score) in scores.iter().enumerate() {
                let vh = &v[(window * keys + key) * d + at..][..head_dim];
                let weight = score / sum;
                target
                    .iter_mut()
                    .zip(vh)
                    .for_each(|(out, v)| *out += weight * v);
            }
        }
    }
    out
}

/// Granite Speech's encoder of sounds.
pub(crate) struct GraniteSpeech {
    mel: MagnitudeMel,
    input: Linear,
    blocks: Vec<Block>,
    width: usize,
    heads: usize,
    eps: f32,
    /// The rows of a block of attention.
    context: usize,
    /// The distance of the first row of each block's table of distances.
    max_pos: usize,
    taps: usize,
    ctc_out: Linear,
    ctc_mid: Linear,
    /// The Q-Former's learned queries, normalized, and its layers.
    queries: Vec<f32>,
    qformer: Vec<QFormerLayer>,
    window: usize,
    projection: Linear,
}

impl GraniteSpeech {
    pub fn bind(projector: &Projector) -> Result<GraniteSpeech> {
        let settings = projector
            .settings(Kind::Sound)
            .expect("checked by the caller");
        let file = projector.gguf();
        let (width, heads) = (settings.width, settings.heads);
        if heads == 0 || width % heads != 0 {
            return Err(Error::format("the encoder's heads do not divide its rows"));
        }
        let head_dim = width / heads;
        let read = |key: &str| {
            file.get_usize(key)
                .ok_or_else(|| Error::format(format!("missing setting: {key}")))
        };
        let context = read("clip.audio.chunk_size")?;
        let taps = read("clip.audio.conv_kernel_size")?;
        let max_pos = read("clip.audio.max_pos_emb")?;
        let window = read("clip.audio.projector.window_size")?;
        let downsample = read("clip.audio.projector.downsample_rate")?;
        let qformer_heads = read("clip.audio.projector.head_count")?;
        if context == 0 || taps % 2 == 0 || downsample == 0 || window % downsample != 0 {
            return Err(Error::format("Granite Speech's settings are out of range"));
        }
        if context > max_pos {
            return Err(Error::format(
                "the blocks of attention outreach the distances",
            ));
        }
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let input_cols = file
            .tensor("a.input_projection.weight")
            .map(|tensor| tensor.n_elements() / width.max(1))
            .ok_or_else(|| Error::format("missing tensor: a.input_projection.weight"))?;
        if input_cols != 2 * BANDS {
            return Err(Error::unsupported("a spectrogram of another size"));
        }
        let hidden = rows("a.blk.0.ffn_up.weight")?;
        let mut blocks = Vec::with_capacity(settings.layers);
        for index in 0..settings.layers {
            let name = |part: &str| format!("a.blk.{index}.{part}");
            let linear =
                |part: &str, rows: usize, cols: usize| projector.linear(&name(part), rows, cols);
            let inner = rows(&name("conv_pw1.weight"))?;
            let channels = inner / 2;
            let table = 2 * max_pos + 1;
            blocks.push(Block {
                first_norm: projector.norm(&name("ffn_norm"), width)?,
                first_up: linear("ffn_up", hidden, width)?,
                first_down: linear("ffn_down", width, hidden)?,
                attention_norm: projector.norm(&name("ln1"), width)?,
                q: linear("attn_q", width, width)?,
                k: linear("attn_k", width, width)?,
                v: linear("attn_v", width, width)?,
                out: linear("attn_out", width, width)?,
                distances: projector.vector(&name("attn_rel_pos_emb"), table * head_dim)?,
                conv_norm: projector.norm(&name("norm_conv"), width)?,
                pw1: linear("conv_pw1", inner, width)?,
                depthwise: tap_major(
                    &projector.vector(&name("conv_dw.weight"), channels * taps)?,
                    taps,
                ),
                scale: projector.vector(&name("conv_norm.weight"), channels)?,
                shift: projector.vector(&name("conv_norm.bias"), channels)?,
                pw2: linear("conv_pw2", width, channels)?,
                second_norm: projector.norm(&name("ffn_norm_1"), width)?,
                second_up: linear("ffn_up_1", hidden, width)?,
                second_down: linear("ffn_down_1", width, hidden)?,
                out_norm: projector.norm(&name("ln2"), width)?,
            });
        }
        let labels = rows("a.enc_ctc_out.weight")?;
        let count = window / downsample;
        let mut queries = projector.vector("a.proj_query", count * width)?;
        let norm = projector.norm("a.proj_norm", width)?;
        let raw = queries.clone();
        vit::layer_norm_rows(projector, &raw, &norm, QFORMER_EPS, &mut queries);
        let mut qformer = Vec::new();
        while file
            .tensor(&format!("a.proj_blk.{}.self_attn_q.weight", qformer.len()))
            .is_some()
        {
            let index = qformer.len();
            let name = |part: &str| format!("a.proj_blk.{index}.{part}");
            qformer.push(QFormerLayer::bind(
                projector,
                name,
                width,
                width,
                qformer_heads,
                false,
            )?);
        }
        if qformer.is_empty() {
            return Err(Error::format("Granite Speech's Q-Former has no layers"));
        }
        let filters = mel_filters(BANDS, FFT, SAMPLE_RATE, Scale::Htk, false);
        Ok(GraniteSpeech {
            mel: MagnitudeMel::of_power(FFT, &hann(WINDOW, true), HOP, filters, FLOOR)
                .clamped()
                .log10(),
            input: projector.linear("a.input_projection", width, 2 * BANDS)?,
            blocks,
            width,
            heads,
            eps: settings.eps,
            context,
            max_pos,
            taps,
            ctc_out: projector.linear("a.enc_ctc_out", labels, width)?,
            ctc_mid: projector.linear("a.enc_ctc_out_mid", width, labels)?,
            queries,
            qformer,
            window,
            projection: projector.linear("a.proj_linear", settings.output, width)?,
        })
    }

    /// The rows of a sound at 16 kHz, all of it at once.
    pub fn encode(&self, projector: &Projector, samples: &[f32], id: u64) -> Result<Arc<Media>> {
        let n = samples.len();
        if n < 2 * HOP {
            return Err(Error::invalid("the sound is too short to hear"));
        }
        // The sound reflected at each end, without its end samples.
        let pad = FFT / 2;
        let mut padded = vec![0.0f32; n + 2 * pad];
        padded[pad..pad + n].copy_from_slice(samples);
        for i in 0..pad {
            padded[pad - 1 - i] = samples[(i + 1).min(n - 1)];
            padded[pad + n + i] = samples[n.saturating_sub(2 + i)];
        }
        let frames = n / HOP + 1;
        let mut mel = self.mel.frames(&padded, frames);
        let top = mel
            .iter()
            .fold(f64::MIN, |top, &value| top.max(f64::from(value)))
            - 8.0;
        for value in mel.iter_mut() {
            let clamped = match f64::from(*value) < top {
                true => top as f32,
                false => *value,
            };
            *value = ((f64::from(clamped) + 4.0) / 4.0) as f32;
        }
        // Each pair of frames one row: the first frame's bands, then the
        // second's.
        let rows = frames / 2;
        let mut x = vec![0.0f32; rows * 2 * BANDS];
        for (t, row) in x.chunks_mut(2 * BANDS).enumerate() {
            for band in 0..BANDS {
                row[band] = mel[band * frames + 2 * t];
                row[BANDS + band] = mel[band * frames + 2 * t + 1];
            }
        }
        let out = self.rows(projector, &x, rows);
        let media = Media::new(out, self.projection.rows, Layout::Line, id)?;
        Ok(Arc::new(media))
    }

    /// The language model's rows of `n` rows of paired frames.
    fn rows(&self, projector: &Projector, x: &[f32], n: usize) -> Vec<f32> {
        let d = self.width;
        let mut h = vec![0.0f32; n * d];
        vit::multiply(projector, x, 2 * BANDS, &mut [(&self.input, &mut h)]);
        let middle = self.blocks.len() / 2;
        for (index, block) in self.blocks.iter().enumerate() {
            self.half(
                projector,
                &block.first_norm,
                &block.first_up,
                &block.first_down,
                &mut h,
            );
            self.attend(projector, block, &mut h, n);
            self.convolve(projector, block, &mut h, n);
            self.half(
                projector,
                &block.second_norm,
                &block.second_up,
                &block.second_down,
                &mut h,
            );
            let input = h.clone();
            vit::layer_norm_rows(projector, &input, &block.out_norm, self.eps, &mut h);
            if index + 1 == middle {
                self.ctc(projector, &mut h, n);
            }
        }
        // Windows of rows, zeros after the last, and the queries of each.
        let windows = n.div_ceil(self.window);
        h.resize(windows * self.window * d, 0.0);
        let count = self.queries.len() / d;
        let mut queries = Vec::with_capacity(windows * count * d);
        for _ in 0..windows {
            queries.extend_from_slice(&self.queries);
        }
        for layer in &self.qformer {
            layer.run(projector, &mut queries, count, &h, self.window, d);
        }
        let mut out = vec![0.0f32; windows * count * self.projection.rows];
        vit::multiply(projector, &queries, d, &mut [(&self.projection, &mut out)]);
        out
    }

    /// Half a SiLU network, added to the rows.
    fn half(&self, projector: &Projector, norm: &Norm, up: &Linear, down: &Linear, h: &mut [f32]) {
        let d = self.width;
        let n = h.len() / d;
        let mut normed = vec![0.0f32; h.len()];
        vit::layer_norm_rows(projector, h, norm, self.eps, &mut normed);
        let mut hidden = vec![0.0f32; n * up.rows];
        vit::multiply(projector, &normed, d, &mut [(up, &mut hidden)]);
        let ones = vec![1.0f32; up.rows];
        for row in hidden.chunks_mut(up.rows) {
            projector.kernels().silu_mul(row, &ones);
        }
        let mut out = vec![0.0f32; n * d];
        vit::multiply(projector, &hidden, up.rows, &mut [(down, &mut out)]);
        for (h, out) in h.iter_mut().zip(&out) {
            *h += 0.5 * out;
        }
    }

    /// Attention within blocks of `context` rows, with Shaw's relative
    /// positions, added to the rows.
    fn attend(&self, projector: &Projector, block: &Block, h: &mut [f32], n: usize) {
        let d = self.width;
        let heads = self.heads;
        let head_dim = d / heads;
        let mut normed = vec![0.0f32; h.len()];
        vit::layer_norm_rows(projector, h, &block.attention_norm, self.eps, &mut normed);
        let (mut q, mut k, mut v) = (
            vec![0.0f32; n * d],
            vec![0.0f32; n * d],
            vec![0.0f32; n * d],
        );
        vit::multiply(
            projector,
            &normed,
            d,
            &mut [(&block.q, &mut q), (&block.k, &mut k), (&block.v, &mut v)],
        );
        let scale = 1.0 / (head_dim as f32).sqrt();
        let context = self.context;
        let mut attended = vec![0.0f32; n * d];
        let out = SharedOut(attended.as_mut_ptr());
        let kernels = projector.kernels();
        projector
            .pool()
            .ranges(n * heads, 8, &|range: Range<usize>| {
                let mut scores = vec![0.0f32; context];
                for item in range {
                    let (query, head) = (item / heads, item % heads);
                    let at = head * head_dim;
                    let qh = &q[query * d + at..][..head_dim];
                    let (start, i) = (query - query % context, query % context);
                    let keys = context.min(n - start);
                    let scores = &mut scores[..keys];
                    let mut top = f32::NEG_INFINITY;
                    for (j, score) in scores.iter_mut().enumerate() {
                        let kh = &k[(start + j) * d + at..][..head_dim];
                        let distance =
                            (i as isize - j as isize).clamp(-(context as isize), context as isize);
                        let row = (distance + self.max_pos as isize) as usize;
                        let ph = &block.distances[row * head_dim..][..head_dim];
                        *score = (kernels.dot(qh, kh) + kernels.dot(qh, ph)) * scale;
                        top = top.max(*score);
                    }
                    let mut sum = 0.0f32;
                    for score in scores.iter_mut() {
                        *score = (*score - top).exp();
                        sum += *score;
                    }
                    // SAFETY: each query's head is written by one thread.
                    let target = unsafe { out.slice(query * d + at, head_dim) };
                    for (j, &score) in scores.iter().enumerate() {
                        let vh = &v[(start + j) * d + at..][..head_dim];
                        kernels.axpy(score / sum, vh, target);
                    }
                }
            });
        let mut o = vec![0.0f32; n * d];
        vit::multiply(projector, &attended, d, &mut [(&block.out, &mut o)]);
        vit::add(h, &o);
    }

    /// The convolution module, added to the rows: a gated map, a depthwise
    /// convolution centered on each row, the folded batch norm, SiLU and a
    /// map.
    fn convolve(&self, projector: &Projector, block: &Block, h: &mut [f32], n: usize) {
        let d = self.width;
        let mut normed = vec![0.0f32; h.len()];
        vit::layer_norm_rows(projector, h, &block.conv_norm, self.eps, &mut normed);
        let inner = block.pw1.rows;
        let channels = inner / 2;
        let mut doubled = vec![0.0f32; n * inner];
        vit::multiply(projector, &normed, d, &mut [(&block.pw1, &mut doubled)]);
        let mut glu = vec![0.0f32; n * channels];
        for (out, row) in glu.chunks_mut(channels).zip(doubled.chunks(inner)) {
            let (value, gate) = row.split_at(channels);
            for ((out, value), gate) in out.iter_mut().zip(value).zip(gate) {
                *out = value * (1.0 / (1.0 + (-gate).exp()));
            }
        }
        // Each row the weighted rows around it, a tap at a time over all the
        // channels, zeros past the ends, the rows shared between threads.
        let (taps, reach) = (self.taps, self.taps / 2);
        let mut y = vec![0.0f32; n * channels];
        let out = SharedOut(y.as_mut_ptr());
        projector.pool().ranges(n, 4, &|range: Range<usize>| {
            for t in range {
                // SAFETY: each row is written by one thread.
                let row = unsafe { out.slice(t * channels, channels) };
                for tap in 0..taps {
                    let at = (t + tap).wrapping_sub(reach);
                    if at < n {
                        let weights = &block.depthwise[tap * channels..][..channels];
                        let input = &glu[at * channels..][..channels];
                        for ((out, w), x) in row.iter_mut().zip(weights).zip(input) {
                            *out += w * x;
                        }
                    }
                }
                for ((value, scale), shift) in row.iter_mut().zip(&block.scale).zip(&block.shift) {
                    let folded = *value * scale + shift;
                    *value = folded / (1.0 + (-folded).exp());
                }
            }
        });
        let mut out = vec![0.0f32; n * d];
        vit::multiply(projector, &y, channels, &mut [(&block.pw2, &mut out)]);
        vit::add(h, &out);
    }

    /// The CTC head's softmax over its labels, mapped back and added.
    fn ctc(&self, projector: &Projector, h: &mut [f32], n: usize) {
        let labels = self.ctc_out.rows;
        let mut logits = vec![0.0f32; n * labels];
        vit::multiply(
            projector,
            h,
            self.width,
            &mut [(&self.ctc_out, &mut logits)],
        );
        for row in logits.chunks_mut(labels) {
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for value in row.iter_mut() {
                *value = (*value - top).exp();
                sum += *value;
            }
            row.iter_mut().for_each(|value| *value /= sum);
        }
        let mut mid = vec![0.0f32; n * self.width];
        vit::multiply(projector, &logits, labels, &mut [(&self.ctc_mid, &mut mid)]);
        vit::add(h, &mid);
    }
}

/// A depthwise kernel of `taps` weights a channel, turned to a row of the
/// channels' weights for each tap.
fn tap_major(weights: &[f32], taps: usize) -> Vec<f32> {
    let channels = weights.len() / taps.max(1);
    let mut out = vec![0.0f32; weights.len()];
    for c in 0..channels {
        for tap in 0..taps {
            out[tap * channels + c] = weights[c * taps + tap];
        }
    }
    out
}

/// How many rows [`GraniteSpeech::encode`] makes of `samples` samples with
/// windows of `window` rows and `count` queries each.
pub(crate) fn rows_for(samples: usize, window: usize, count: usize) -> usize {
    let rows = (samples / HOP).div_ceil(2);
    rows.div_ceil(window.max(1)) * count
}
