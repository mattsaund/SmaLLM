//! The S3 tokenizer (`speech_tokenizer_v2_25hz`): speech at 16 kHz to the
//! speech tokens that Chatterbox's talker writes and its flow reads, 25 a
//! second. Chatterbox takes those of a speaker's clip as its reference.
//!
//! ```text
//! mel  = (max(log10(mel power), max - 8) + 4) / 4     128 bands, 100 a second
//! x    = gelu(conv(gelu(conv(mel))))                  two of stride 2: 25 a second
//! x   += out(attention(rope(q), rope(k), v)) + fsmn(v) + v
//! x   += mlp(x)                                       6 blocks, each after a layer norm
//! code = sum of (round(0.999 tanh(linear(x))_i) + 1) 3^i   8 digits of 3
//! ```
//!
//! The blocks are Whisper's with rotary positions on the queries and keys,
//! and a memory (FSMN) of the values: a depthwise convolution of 31 taps.
//! The codes are those of finite scalar quantization, a digit of three
//! levels for each of 8 channels. This is xingchensong's `S3TokenizerV2`,
//! which Resemble AI's `s3tokenizer.py` wraps with the spectrogram, as
//! llama.cpp's `build_s3tok` and `mtmd_audio_s3tok_log_mel` have it.

use super::super::{Projector, SharedOut, gelu_exact, vit};
use super::conv::{Conv, Walk};
use crate::audio::fft::{Complex, RealFft};
use crate::audio::mel::{Scale, mel_filters};
use crate::error::{Error, Result};
use crate::model::{Linear, Norm};

/// The tensors of the tokenizer, under `a.s3tok.`.
const PREFIX: &str = "a.s3tok";

/// The samples of a frame of the spectrogram and between frames, and its
/// bands.
const FFT: usize = 400;
const HOP: usize = 160;
const BANDS: usize = 128;

/// The width of the encoder, its heads, and the taps of its memory.
const HEADS: usize = 20;
const HEAD_DIM: usize = 64;

/// The digits of a code, and the levels of each.
const DIGITS: usize = 8;

/// The epsilon of the layer norms.
const EPS: f32 = 1e-5;

/// A block of the encoder.
struct Block {
    attn_ln: Norm,
    query: Linear,
    key: Linear,
    value: Linear,
    /// The memory's depthwise kernel: the taps of each channel together.
    fsmn: Vec<f32>,
    taps: usize,
    out: Linear,
    mlp_ln: Norm,
    up: Linear,
    down: Linear,
}

/// The S3 tokenizer, bound to the weights of its file.
pub(crate) struct S3Tokenizer {
    conv1: Conv,
    conv2: Conv,
    blocks: Vec<Block>,
    down: Linear,
    width: usize,
    /// The spectrogram's filters, window and transform.
    filters: Vec<(usize, Vec<f32>)>,
    window: Vec<f32>,
    fft: RealFft,
}

impl S3Tokenizer {
    /// Binds the tokenizer of `projector`. Its width comes from its first
    /// convolution.
    pub(crate) fn bind(projector: &Projector) -> Result<S3Tokenizer> {
        let file = projector.gguf();
        let name = |part: &str| format!("{PREFIX}.{part}");
        let first = name("encoder.conv1.weight");
        let width = match file.tensor(&first).map(|t| t.dims.clone()).as_deref() {
            Some([3, BANDS, width]) => *width,
            Some(dims) => {
                return Err(Error::format(format!("{first} has shape {dims:?}")));
            }
            None => return Err(Error::format(format!("missing tensor: {first}"))),
        };
        if width != HEADS * HEAD_DIM {
            return Err(Error::format(format!(
                "the S3 tokenizer is {width} wide, not {} heads of {HEAD_DIM}",
                HEADS
            )));
        }
        let block = |index: usize| -> Result<Block> {
            let part = |what: &str| name(&format!("encoder.blocks.{index}.{what}"));
            let fsmn_name = part("attn.fsmn_block.weight");
            let fsmn = file
                .tensor(&fsmn_name)
                .ok_or_else(|| Error::format(format!("missing tensor: {fsmn_name}")))?;
            let taps = fsmn.dims.first().copied().unwrap_or(0);
            if taps % 2 == 0 || fsmn.n_elements() != taps * width {
                return Err(Error::format(format!("{fsmn_name} is no depthwise kernel")));
            }
            let up = file
                .tensor(&part("mlp.0.weight"))
                .and_then(|t| t.dims.get(1).copied())
                .unwrap_or(0);
            Ok(Block {
                attn_ln: projector.norm(&part("attn_ln"), width)?,
                query: projector.linear(&part("attn.query"), width, width)?,
                key: projector.linear(&part("attn.key"), width, width)?,
                value: projector.linear(&part("attn.value"), width, width)?,
                fsmn: projector.vector(&fsmn_name, taps * width)?,
                taps,
                out: projector.linear(&part("attn.out"), width, width)?,
                mlp_ln: projector.norm(&part("mlp_ln"), width)?,
                up: projector.linear(&part("mlp.0"), up, width)?,
                down: projector.linear(&part("mlp.2"), width, up)?,
            })
        };
        let count = (0..)
            .take_while(|i| file.tensor(&name(&format!("encoder.blocks.{i}.attn_ln.weight"))).is_some())
            .count();
        let window = (0..FFT)
            .map(|i| {
                let angle = (2.0 * std::f64::consts::PI * i as f64 / FFT as f64) as f32;
                (0.5 * (1.0 - f64::from(angle.cos()))) as f32
            })
            .collect();
        Ok(S3Tokenizer {
            conv1: Conv::bind(projector, &name("encoder.conv1"), BANDS, width)?,
            conv2: Conv::bind(projector, &name("encoder.conv2"), width, width)?,
            blocks: (0..count).map(block).collect::<Result<_>>()?,
            down: projector.linear(&name("quantizer._codebook.project_down"), DIGITS, width)?,
            width,
            filters: mel_filters(BANDS, FFT, 16_000, Scale::Slaney, true),
            window,
            fft: RealFft::new(FFT),
        })
    }

    /// The tokens of `samples`, speech at 16 kHz, one for each 640 samples
    /// (`S3Tokenizer.forward`), at most `most` of them: the spectrogram of
    /// all of it, cut to four frames a token, then the encoder.
    pub(crate) fn tokens(&self, projector: &Projector, samples: &[f32], most: Option<usize>) -> Vec<u32> {
        let mut mel = self.log_mel(samples);
        if let Some(most) = most {
            mel.truncate(4 * most * BANDS);
        }
        if mel.is_empty() {
            return Vec::new();
        }
        self.encode(projector, &mel)
    }

    /// The log-mel spectrogram of `samples` as `log_mel_spectrogram` makes
    /// it: frames of 400 samples, 160 apart, the ends mirrored
    /// (`torch.stft(center=True)`), the last frame dropped, the power in 128
    /// bands of Slaney's mel scale, its log of ten floored at 1e-10, raised
    /// to 8 below the largest and scaled. A row of 128 for each frame. The
    /// sums are in double precision, as llama.cpp has them.
    pub(crate) fn log_mel(&self, samples: &[f32]) -> Vec<f32> {
        let frames = samples.len() / HOP;
        let n = samples.len() as isize;
        let mut out = vec![0.0f64; frames * BANDS];
        let mut frame = vec![0.0f32; FFT];
        let mut spectrum = vec![Complex::default(); FFT / 2 + 1];
        for (index, row) in out.chunks_exact_mut(BANDS).enumerate() {
            let start = (index * HOP) as isize - (FFT / 2) as isize;
            for (i, value) in frame.iter_mut().enumerate() {
                *value = samples[reflect(start + i as isize, n)] * self.window[i];
            }
            self.fft.forward(&frame, &mut spectrum);
            for (band, (first, weights)) in self.filters.iter().enumerate() {
                let energy: f64 = weights
                    .iter()
                    .zip(&spectrum[*first..])
                    .map(|(&w, bin)| f64::from(w) * f64::from(bin.norm()))
                    .sum();
                row[band] = energy.max(1e-10).log10();
            }
        }
        let top = out.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
        out.iter().map(|&v| ((v.max(top - 8.0) + 4.0) / 4.0) as f32).collect()
    }

    /// The encoder and the quantizer: rows of 128 bands to a token for each
    /// four of them.
    fn encode(&self, projector: &Projector, mel: &[f32]) -> Vec<u32> {
        let mut x = self.conv1.apply(projector, mel, stride_two());
        map(projector, &mut x, &gelu_exact);
        let mut x = self.conv2.apply(projector, &x, stride_two());
        map(projector, &mut x, &gelu_exact);
        let rows = x.len() / self.width;
        let rope = rope(rows);
        for block in &self.blocks {
            self.block(projector, block, &mut x, &rope);
        }
        let mut h = vec![0.0; rows * DIGITS];
        vit::multiply(projector, &x, self.width, &mut [(&self.down, &mut h)]);
        h.chunks_exact(DIGITS)
            .map(|digits| {
                digits.iter().rev().fold(0u32, |code, &value| {
                    let digit = (value.tanh() * 0.999_000_0).round() as i32 + 1;
                    code * 3 + digit.clamp(0, 2) as u32
                })
            })
            .collect()
    }

    /// A block on the rows of `x`, in place: attention with its memory, and
    /// the GELU network, each after a layer norm.
    fn block(&self, projector: &Projector, block: &Block, x: &mut [f32], rope: &[(f32, f32)]) {
        let width = self.width;
        let rows = x.len() / width;
        let mut normed = vec![0.0; x.len()];
        vit::layer_norm_rows(projector, x, &block.attn_ln, EPS, &mut normed);
        let (mut q, mut k, mut v) = (vec![0.0; x.len()], vec![0.0; x.len()], vec![0.0; x.len()]);
        vit::multiply(
            projector,
            &normed,
            width,
            &mut [(&block.query, &mut q), (&block.key, &mut k), (&block.value, &mut v)],
        );
        let memory = fsmn(&v, &block.fsmn, block.taps, width);
        rotate(&mut q, rope, width);
        rotate(&mut k, rope, width);
        let mut attended = vec![0.0; x.len()];
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let whole = 0..rows;
        vit::attend(projector, &q, &k, &v, HEADS, std::slice::from_ref(&whole), scale, &mut attended);
        let mut out = vec![0.0; x.len()];
        vit::multiply(projector, &attended, width, &mut [(&block.out, &mut out)]);
        vit::add(x, &out);
        vit::add(x, &memory);
        vit::layer_norm_rows(projector, x, &block.mlp_ln, EPS, &mut normed);
        let mut up = vec![0.0; rows * block.up.rows];
        vit::multiply(projector, &normed, width, &mut [(&block.up, &mut up)]);
        map(projector, &mut up, &gelu_exact);
        vit::multiply(projector, &up, block.up.rows, &mut [(&block.down, &mut out)]);
        vit::add(x, &out);
    }
}

/// A convolution of three taps that halves the rows: stride 2, one zero
/// each side.
fn stride_two() -> Walk {
    Walk {
        stride: 2,
        dilation: 1,
        left: 1,
        right: 1,
    }
}

/// The place of sample `at` in `n` samples mirrored at both ends, as
/// PyTorch's reflection padding has it.
pub(crate) fn reflect(at: isize, n: isize) -> usize {
    let mut at = at;
    if at < 0 {
        at = -at;
    }
    if at >= n {
        at = 2 * (n - 1) - at;
    }
    at.clamp(0, (n - 1).max(0)) as usize
}

/// The memory of the values: each channel convolved with its own `taps`
/// over the rows around it, zeros past the ends, plus the values themselves.
fn fsmn(v: &[f32], kernel: &[f32], taps: usize, width: usize) -> Vec<f32> {
    let rows = v.len() / width;
    let around = taps / 2;
    let mut out = v.to_vec();
    for (row, out) in out.chunks_exact_mut(width).enumerate() {
        for tap in 0..taps {
            let Some(from) = (row + tap).checked_sub(around).filter(|&from| from < rows) else {
                continue;
            };
            let values = &v[from * width..(from + 1) * width];
            for (channel, (o, value)) in out.iter_mut().zip(values).enumerate() {
                *o += kernel[channel * taps + tap] * value;
            }
        }
    }
    out
}

/// The cosine and sine of each position and pair of a head: positions from
/// zero, frequencies `10000^(-2i/64)`, in floats as PyTorch computes them.
fn rope(rows: usize) -> Vec<(f32, f32)> {
    let half = HEAD_DIM / 2;
    let mut out = Vec::with_capacity(rows * half);
    for position in 0..rows {
        for i in 0..half {
            let frequency = 1.0 / 10_000f32.powf((2 * i) as f32 / HEAD_DIM as f32);
            let angle = position as f32 * frequency;
            out.push((angle.cos(), angle.sin()));
        }
    }
    out
}

/// Turns each head of each row of `x` by its position: the first half of
/// the head paired with its second (NEOX's layout).
fn rotate(x: &mut [f32], rope: &[(f32, f32)], width: usize) {
    let half = HEAD_DIM / 2;
    for (row, values) in x.chunks_exact_mut(width).enumerate() {
        let angles = &rope[row * half..(row + 1) * half];
        for head in values.chunks_exact_mut(HEAD_DIM) {
            let (a, b) = head.split_at_mut(half);
            for ((a, b), &(cos, sin)) in a.iter_mut().zip(b.iter_mut()).zip(angles) {
                let (x, y) = (*a, *b);
                *a = x * cos - y * sin;
                *b = y * cos + x * sin;
            }
        }
    }
}

/// `f` on every value of `x`, on the projector's threads.
fn map(projector: &Projector, x: &mut [f32], f: &(dyn Fn(f32) -> f32 + Sync)) {
    let len = x.len();
    let shared = SharedOut(x.as_mut_ptr());
    projector.pool().ranges(len, 64 * 1024, &|range| {
        // SAFETY: the ranges are disjoint and lie inside `x`.
        let values = unsafe { shared.slice(range.start, range.len()) };
        values.iter_mut().for_each(|v| *v = f(*v));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirrored_places_are_pytorchs() {
        assert_eq!(reflect(-3, 10), 3);
        assert_eq!(reflect(0, 10), 0);
        assert_eq!(reflect(9, 10), 9);
        assert_eq!(reflect(10, 10), 8);
        assert_eq!(reflect(12, 10), 6);
    }

    #[test]
    fn the_memory_adds_its_neighbors() {
        // Two channels, three taps: the first channel weighs the row before,
        // the second the row after.
        let v = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
        let kernel = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let out = fsmn(&v, &kernel, 3, 2);
        assert_eq!(out, [1.0, 30.0, 3.0, 50.0, 5.0, 30.0]);
    }

    #[test]
    fn heads_turn_by_their_position() {
        let rope = rope(2);
        let mut x = vec![0.0f32; 2 * HEAD_DIM];
        x[0] = 1.0;
        x[HEAD_DIM] = 1.0;
        rotate(&mut x, &rope, HEAD_DIM);
        // Position 0 does not turn, position 1 turns the first pair by 1.
        assert_eq!(x[0], 1.0);
        assert!((x[HEAD_DIM] - 1f32.cos()).abs() < 1e-6);
        assert!((x[HEAD_DIM + HEAD_DIM / 2] - 1f32.sin()).abs() < 1e-6);
    }
}
