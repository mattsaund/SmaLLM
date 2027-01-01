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

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use super::conformers::{Described, OnCard};
use super::convolve::{Depthwise, Walk};
use super::vit::{self, Activation, Heads, Sight};
use super::{Kind, Projector};
use crate::audio::mel::{MagnitudeMel, SAMPLE_RATE, Scale, hann, mel_filters};
use crate::error::{Error, Result};
use crate::model::{
    self, BlockWeights, BlocksShape, ConformerWeights, ConvolutionWeights, DistanceRows, Distances,
    HalfWeights, Layout, Linear, Media, Norm, Scaled, Turns,
};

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
    /// A row of a head's width for each distance, from `max_pos` rows back
    /// to as many ahead.
    distances: Vec<f32>,
    conv_norm: Norm,
    pw1: Linear,
    depthwise: Depthwise,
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
        let attended = attend_windows(projector, [&q, &k, &v], d, self.heads, count, count);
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
        let attended = attend_windows(projector, [&q, &k, &v], d, self.heads, count, window);
        vit::multiply(projector, &attended, d, &mut [(&self.cross_out, &mut out)]);
        vit::add(&mut out, queries);
        vit::layer_norm_rows(projector, &out, &self.cross_norm, QFORMER_EPS, queries);
        let hidden = self.up.rows;
        let mut up = vec![0.0f32; rows * hidden];
        vit::multiply(projector, queries, d, &mut [(&self.up, &mut up)]);
        let activation = match self.exact {
            true => Activation::GeluErf,
            false => Activation::Gelu,
        };
        vit::activate(projector, activation, &mut up);
        vit::multiply(projector, &up, hidden, &mut [(&self.down, &mut out)]);
        vit::add(&mut out, queries);
        vit::layer_norm_rows(projector, &out, &self.ffn_norm, QFORMER_EPS, queries);
    }
}

/// Attention of each window's `count` queries to its `keys` keys, with
/// `heads` heads over rows of `d`, all of every window seen.
fn attend_windows(
    projector: &Projector,
    [q, k, v]: [&[f32]; 3],
    d: usize,
    heads: usize,
    count: usize,
    keys: usize,
) -> Vec<f32> {
    let sights: Vec<Sight> = (0..q.len() / (d * count))
        .map(|window| Sight {
            queries: window * count..(window + 1) * count,
            keys: window * keys..(window + 1) * keys,
        })
        .collect();
    let scale = 1.0 / ((d / heads) as f32).sqrt();
    let heads = Heads::of(d, d, heads);
    let mut out = vec![0.0f32; q.len()];
    vit::attend_sights(projector, q, k, v, heads, &sights, scale, None, &mut out);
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
    /// The farthest distance of each block's table of them.
    max_pos: usize,
    ctc_out: Linear,
    ctc_mid: Linear,
    /// The Q-Former's learned queries, normalized, and its layers.
    queries: Vec<f32>,
    qformer: Vec<QFormerLayer>,
    window: usize,
    projection: Linear,
    /// The blocks on a graphics card.
    card: OnCard,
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
            // The file has the distances the other way around. So, those of
            // the rows a query sees lie in a line.
            let stored = projector.vector(&name("attn_rel_pos_emb"), table * head_dim)?;
            let distances = stored.chunks_exact(head_dim).rev().flatten().copied();
            blocks.push(Block {
                first_norm: projector.norm(&name("ffn_norm"), width)?,
                first_up: linear("ffn_up", hidden, width)?,
                first_down: linear("ffn_down", width, hidden)?,
                attention_norm: projector.norm(&name("ln1"), width)?,
                q: linear("attn_q", width, width)?,
                k: linear("attn_k", width, width)?,
                v: linear("attn_v", width, width)?,
                out: linear("attn_out", width, width)?,
                distances: distances.collect(),
                conv_norm: projector.norm(&name("norm_conv"), width)?,
                pw1: linear("conv_pw1", inner, width)?,
                depthwise: Depthwise::bind(projector, &name("conv_dw"), channels, (taps, 1))?,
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
            ctc_out: projector.linear("a.enc_ctc_out", labels, width)?,
            ctc_mid: projector.linear("a.enc_ctc_out_mid", width, labels)?,
            queries,
            qformer,
            window,
            projection: projector.linear("a.proj_linear", settings.output, width)?,
            card: OnCard::default(),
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
        let mut mel = self.mel.frames(&padded, frames, projector.pool());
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
        self.run(projector, &mut h, n, 0..middle);
        if middle > 0 {
            self.ctc(projector, &mut h, n);
        }
        self.run(projector, &mut h, n, middle..self.blocks.len());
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

    /// Runs some of the blocks over the `n` rows, on a graphics card where one does.
    fn run(&self, projector: &Projector, h: &mut [f32], n: usize, blocks: Range<usize>) {
        let sees = |row: usize| {
            let start = row / self.context * self.context;
            start..(start + self.context).min(n)
        };
        let described = || Some(self.described());
        if blocks.is_empty()
            || self
                .card
                .run(projector, (&mut *h, n), blocks.clone(), &sees, &described)
        {
            return;
        }
        for block in &self.blocks[blocks] {
            self.half(
                projector,
                &block.first_norm,
                &block.first_up,
                &block.first_down,
                h,
            );
            self.attend(projector, block, h, n);
            self.convolve(projector, block, h, n);
            self.half(
                projector,
                &block.second_norm,
                &block.second_up,
                &block.second_down,
                h,
            );
            let input = h.to_vec();
            vit::layer_norm_rows(projector, &input, &block.out_norm, self.eps, h);
        }
    }

    /// The blocks as a graphics card takes them.
    fn described(&self) -> Described<'_> {
        let (width, head_dim) = (self.width, self.width / self.heads);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let (even, none) = (vec![scale; width], vec![0.0; width]);
        let blocks = self.blocks.iter().map(|block| {
            let (taps, bias) = block.depthwise.scaled(&block.scale, &block.shift);
            BlockWeights {
                norms: [Some(&block.attention_norm), Some(&block.second_norm)],
                q: &block.q,
                k: &block.k,
                v: &block.v,
                out: &block.out,
                qk_gains: [None, None],
                up: &block.second_up,
                gate: None,
                down: &block.second_down,
                after: [None, Some(Scaled::Times(0.5))],
                limits: None,
                conformer: Some(ConformerWeights {
                    first: HalfWeights {
                        norm: &block.first_norm,
                        gate: None,
                        up: &block.first_up,
                        down: &block.first_down,
                        after: Some(Scaled::Times(0.5)),
                        limits: None,
                    },
                    distances: Some(Distances {
                        meets: [even.clone(), none.clone(), even.clone(), none.clone()],
                        rows: DistanceRows::Given {
                            rows: Cow::Borrowed(&block.distances),
                            width: head_dim,
                            zero: self.max_pos,
                        },
                        cap: None,
                    }),
                    convolution: ConvolutionWeights {
                        norm: &block.conv_norm,
                        gated: &block.pw1,
                        taps,
                        before: block.depthwise.across() / 2,
                        bias: Some(bias),
                        normed: None,
                        out: &block.pw2,
                        after: None,
                        limits: None,
                    },
                    last: Some(&block.out_norm),
                }),
            }
        });
        Described {
            shape: BlocksShape {
                width,
                heads: self.heads,
                kv_heads: self.heads,
                head_dim,
                layer_norm: true,
                eps: self.eps,
                value_norm: false,
                score_scale: scale,
                alibi: 0.0,
                norms_stay: false,
                activation: model::Activation::Silu,
                sines: None,
            },
            turns: Turns::None,
            front: None,
            blocks: blocks.collect(),
            ends: Vec::new(),
        }
    }

    /// Half a SiLU network, added to the rows.
    fn half(&self, projector: &Projector, norm: &Norm, up: &Linear, down: &Linear, h: &mut [f32]) {
        let d = self.width;
        let n = h.len() / d;
        let mut normed = vec![0.0f32; h.len()];
        vit::layer_norm_rows(projector, h, norm, self.eps, &mut normed);
        let mut hidden = vec![0.0f32; n * up.rows];
        vit::multiply(projector, &normed, d, &mut [(up, &mut hidden)]);
        vit::activate(projector, Activation::Silu, &mut hidden);
        let mut out = vec![0.0f32; n * d];
        vit::multiply(projector, &hidden, up.rows, &mut [(down, &mut out)]);
        vit::add_scaled(projector, h, &out, 0.5);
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
        let blocks: Vec<Range<usize>> = (0..n)
            .step_by(self.context)
            .map(|start| start..(start + self.context).min(n))
            .collect();
        // The scores of the distances of the rows a query sees, the first of
        // which is the farthest back.
        let kernels = projector.kernels();
        let far = |head: usize, _: usize, query: usize, scores: &mut [f32]| {
            let first = self.max_pos - query % self.context;
            let seen = scores.len();
            let keys = &block.distances[first * head_dim..(first + seen) * head_dim];
            let query = &q[query * d + head * head_dim..][..head_dim];
            let mut more = vec![0.0f32; seen];
            kernels.dot_rows(query, keys, head_dim, &mut more, seen);
            let sums = scores.iter_mut().zip(&more);
            sums.for_each(|(score, more)| *score += scale * more);
        };
        let mut attended = vec![0.0f32; n * d];
        vit::attend_biased(
            projector,
            &q,
            &k,
            &v,
            heads,
            &blocks,
            scale,
            Some(&far),
            &mut attended,
        );
        let mut o = vec![0.0f32; n * d];
        vit::multiply(projector, &attended, d, &mut [(&block.out, &mut o)]);
        vit::add_all(projector, h, &o);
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
        let gated = vit::glu(projector, &doubled, channels);
        // Each row the weighted rows around it, zeros past the ends.
        let walk = Walk::over_time(n, block.depthwise.across() / 2);
        let mut y = block.depthwise.apply(projector, &gated, (n, 1), walk);
        let kernels = projector.kernels();
        vit::in_pieces(projector, &mut y, channels, &|_, row| {
            for ((value, scale), shift) in row.iter_mut().zip(&block.scale).zip(&block.shift) {
                *value = *value * scale + shift;
            }
            Activation::Silu.apply(kernels, row);
        });
        let mut out = vec![0.0f32; n * d];
        vit::multiply(projector, &y, channels, &mut [(&block.pw2, &mut out)]);
        vit::add_all(projector, h, &out);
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
        let kernels = projector.kernels();
        vit::in_pieces(projector, &mut logits, labels, &|_, row| {
            kernels.softmax(row)
        });
        let mut mid = vec![0.0f32; n * self.width];
        vit::multiply(projector, &logits, labels, &mut [(&self.ctc_mid, &mut mid)]);
        vit::add(h, &mid);
    }
}

/// How many rows [`GraniteSpeech::encode`] makes of `samples` samples with
/// windows of `window` rows and `count` queries each.
pub(crate) fn rows_for(samples: usize, window: usize, count: usize) -> usize {
    let rows = (samples / HOP).div_ceil(2);
    rows.div_ceil(window.max(1)) * count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::conformers::tests::{Writer, same_on_card};
    use crate::tensor::TensorType;
    use crate::testing::Rng;

    /// A tiny encoder with random weights of three blocks, which attend to 50 rows at once.
    /// `dims` has the width of its rows, its heads and the width of its networks.
    fn tiny((width, heads, n_ff): (usize, usize, usize), ty: TensorType) -> Projector {
        let (max_pos, taps, labels) = (64, 15, 40);
        let mut file = Writer::new(
            "granite_speech",
            &[
                ("embedding_length", width),
                ("feed_forward_length", n_ff),
                ("block_count", 3),
                ("attention.head_count", heads),
                ("projection_dim", 48),
                ("chunk_size", 50),
                ("conv_kernel_size", taps),
                ("max_pos_emb", max_pos),
                ("projector.window_size", 15),
                ("projector.downsample_rate", 5),
                ("projector.head_count", 4),
            ],
        );
        file.map("a.input_projection", (2 * BANDS, width), TensorType::F32);
        for block in 0..3 {
            let name = |part: &str| format!("a.blk.{block}.{part}");
            for suffix in ["", "_1"] {
                file.norm(&name(&format!("ffn_norm{suffix}")), width);
                file.map(&name(&format!("ffn_up{suffix}")), (width, n_ff), ty);
                file.map(&name(&format!("ffn_down{suffix}")), (n_ff, width), ty);
            }
            for map in ["attn_q", "attn_k", "attn_v"] {
                file.plain_map(&name(map), (width, width), ty);
            }
            file.map(&name("attn_out"), (width, width), ty);
            let distances = [width / heads, 2 * max_pos + 1];
            file.floats(&name("attn_rel_pos_emb"), &distances, (-0.5, 0.5));
            file.map(&name("conv_pw1"), (width, 4 * width), ty);
            file.map(&name("conv_pw2"), (2 * width, width), ty);
            file.floats(&name("conv_dw.weight"), &[taps, 2 * width], (-0.5, 0.5));
            file.norm(&name("conv_norm"), 2 * width);
            for norm in ["ln1", "norm_conv", "ln2"] {
                file.norm(&name(norm), width);
            }
        }
        file.map("a.enc_ctc_out", (width, labels), ty);
        file.map("a.enc_ctc_out_mid", (labels, width), TensorType::F32);
        file.floats("a.proj_query", &[width, 3], (-1.0, 1.0));
        file.norm("a.proj_norm", width);
        for part in ["self_attn", "cross_attn"] {
            for map in ["q", "k", "v", "out"] {
                let name = format!("a.proj_blk.0.{part}_{map}");
                file.map(&name, (width, width), TensorType::F32);
            }
            file.norm(&format!("a.proj_blk.0.{part}_norm"), width);
        }
        file.map("a.proj_blk.0.ffn_up", (width, 96), TensorType::F32);
        file.map("a.proj_blk.0.ffn_down", (96, width), TensorType::F32);
        file.norm("a.proj_blk.0.ffn_norm", width);
        file.map("a.proj_linear", (width, 48), TensorType::F32);
        file.projector()
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_card_computes_what_the_cpu_does() {
        for (dims, ty) in [
            ((64, 4, 300), TensorType::F16),
            ((256, 8, 1024), TensorType::Q8_0),
            ((256, 2, 512), TensorType::Q4K),
        ] {
            let encoder = GraniteSpeech::bind(&tiny(dims, ty)).unwrap();
            same_on_card(
                &format!("{dims:?} in {ty:?}"),
                &|| tiny(dims, ty),
                &encoder.card,
                &|projector, count| {
                    let x = Rng(count as u64).floats(count * 2 * BANDS, -2.0, 2.0);
                    encoder.rows(projector, &x, count)
                },
            );
        }
    }
}
