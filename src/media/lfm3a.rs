//! LFM3's encoder of sounds (`lfm3a`), as llama.cpp's `mtmd` runs it.
//!
//! The sound, padded with silence after it to whole frames, makes a
//! spectrogram of frames of 400 samples with a periodic Hann window, 160
//! apart, the powers summed into 128 bands of Slaney's mel scale, their
//! logs of ten, and `(log + 4) / 4` of each. All of it is read at once.
//!
//! A convolution of 3 by 3 and stride 2 over time and bands, then two pairs
//! of a depthwise one of stride 2 and one of 1 by 1, each pair followed by
//! SiLU, make a row of every eight frames, and a map makes it the encoder's
//! width. The blocks take turns as LFM2's do: causal short convolutions
//! (`c * conv(b * x)`), and attention with grouped keys and values, norms of
//! each head's queries and keys and NEOX's rope, to the row and the 31 rows
//! before it. Each block ends in a SwiGLU network. An RMS norm, a layer norm
//! and a GELU network make the language model's rows.
//!
//! No row sees anything that comes after its eight frames. So a sound may come
//! in stretches of whole rows, with a [`Stream`] that keeps what the next ones
//! still see, and its rows are the same as those of the sound at once.
//!
//! LFM3-Audio learned to write while it listens. The model's own turn holds
//! the sound then: twelve rows, 0.96 seconds, and the text of what was said in
//! them, up to `<|text_end|>`. The last rows end in `<|mixed_end|>`. It learned
//! that on sounds of up to 30 seconds. So the oldest chunks leave the context
//! when it holds more.
//!
//! llama.cpp starts the context anew instead, every 30 seconds or at a pause
//! after 15. Its transcripts lose words there, since the text lags behind the
//! sound, and go on in another language at times. In a long silence they have
//! sentences that nobody said, because the model hears nothing but silence
//! then. Here a chunk without text that follows another one is forgotten.
//! Silence therefore does not pile up in the context, after which the model
//! would write nothing when someone speaks again.

use std::collections::VecDeque;
use std::sync::Arc;

use super::convolve::{Depthwise, Subsampling, Walk, rows_of_bands};
use super::scribe::{self, Desk, Until, likeliest};
use super::vit::{self, Activation};
use super::{Kind, Projector};
use crate::audio::mel::{MagnitudeMel, Scale, hann, mel_filters};
use crate::error::{Error, Result};
use crate::jinja::{Template, Value};
use crate::model::{Layout, Linear, Media, Model, Norm, Prompt};

/// The frames of the spectrogram.
const FRAME: usize = 400;
const HOP: usize = 160;

/// The base of the rotary angles, which llama.cpp checks.
const ROPE_BASE: f32 = 1_000_000.0;

/// The epsilon of the projector's layer norm.
const PROJECTOR_EPS: f32 = 1e-5;

/// The frames that make a row.
const PER_ROW: usize = 8;

/// Rows of sound between two pieces of its text: 0.96 seconds.
const CHUNK: usize = 12;

/// Rows of silence before a sound that is written down live. A model that hears
/// speech at once has to begin its text with the first chunk, and often begins
/// it in English: it kept the language of two of ten recordings in French and
/// German. With this much silence it kept that of eight.
const SILENCE: usize = 8;

/// The tokens of text that a model writes for a chunk at most, and for the
/// last one. A model that says more has lost its way.
const TEXT: usize = 48;
const LAST_TEXT: usize = 96;

/// The rows that a context holds at most, 30 seconds, and those that are left
/// when it lets go of the oldest, 15.
const LONG: usize = 375;
const LEFT: usize = 188;

/// Where a model's file has the prompt for writing while it listens.
const TEMPLATE: &str = "tokenizer.chat_template.asr";

/// How a block mixes its rows.
enum Mixer {
    /// LFM2's short convolution: a map to `b`, `c` and `x`, the causal
    /// depthwise convolution, and the map back.
    Conv {
        into: Linear,
        kernel: Depthwise,
        out: Linear,
    },
    /// Attention to a window of the rows before each.
    Attention {
        q: Linear,
        k: Linear,
        v: Linear,
        out: Linear,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    },
}

/// One block.
struct Block {
    first_norm: Vec<f32>,
    mixer: Mixer,
    second_norm: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// What the encoder keeps of a sound between two stretches of it: all that the
/// rows to come still see.
pub(crate) struct Stream {
    /// The last column that each of the first three convolutions read.
    columns: [Vec<f32>; 3],
    /// What each block keeps: the last rows that its convolution read, or the
    /// last keys and values of its attention.
    blocks: Vec<[Vec<f32>; 2]>,
    /// The rows so far, the place of the next one.
    rows: usize,
}

/// LFM3's encoder of sounds.
pub(crate) struct Lfm3Audio {
    mel: MagnitudeMel,
    bands: usize,
    subsampling: Subsampling,
    input: Linear,
    blocks: Vec<Block>,
    width: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    eps: f32,
    post_norm: Vec<f32>,
    norm: Norm,
    up: Linear,
    down: Linear,
}

/// The frames of `samples` samples, padded after them to whole frames.
fn frames_of(samples: usize) -> usize {
    let padded = match samples > FRAME {
        true => samples + (HOP - (samples - FRAME) % HOP) % HOP,
        false => FRAME,
    };
    (padded - FRAME) / HOP + 1
}

/// How many rows [`Lfm3Audio::encode`] makes of `samples` samples.
pub(crate) fn rows_for(samples: usize) -> usize {
    frames_of(samples).div_ceil(2).div_ceil(2).div_ceil(2)
}

impl Lfm3Audio {
    pub fn bind(projector: &Projector) -> Result<Lfm3Audio> {
        let settings = projector
            .settings(Kind::Sound)
            .ok_or_else(|| Error::invalid("this file has no encoder of sounds"))?;
        let file = projector.gguf();
        let bands = file.get_usize("clip.audio.num_mel_bins").unwrap_or(128);
        let (width, heads) = (settings.width, settings.heads);
        let kv_heads = file
            .get_usize("clip.audio.attention.head_count_kv")
            .unwrap_or(heads);
        if heads == 0 || kv_heads == 0 || width % heads != 0 || heads % kv_heads != 0 {
            return Err(Error::format("the heads do not divide the width"));
        }
        let window = file
            .get_usize("clip.audio.window_size")
            .filter(|&window| window > 0)
            .ok_or_else(|| Error::format("the sound's attention has no window"))?;
        let head_dim = width / heads;
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let subsampling = Subsampling::bind(projector)?;
        let channels = subsampling.channels();
        let freq = bands.div_ceil(2).div_ceil(2).div_ceil(2);
        let input = projector.linear("a.pre_encode.out", width, freq * channels)?;
        let mut blocks = Vec::with_capacity(settings.layers);
        for index in 0..settings.layers {
            let name = |part: &str| format!("a.blk.{index}.{part}");
            let mixer = match file.tensor(&name("conv_dw.weight")) {
                Some(tensor) => {
                    let taps = tensor.cols();
                    Mixer::Conv {
                        into: projector.linear(&name("conv_pw1"), 3 * width, width)?,
                        kernel: Depthwise::bind(projector, &name("conv_dw"), width, (taps, 1))?,
                        out: projector.linear(&name("conv_pw2"), width, width)?,
                    }
                }
                None => {
                    let kv = kv_heads * head_dim;
                    Mixer::Attention {
                        q: projector.linear(&name("attn_q"), width, width)?,
                        k: projector.linear(&name("attn_k"), kv, width)?,
                        v: projector.linear(&name("attn_v"), kv, width)?,
                        out: projector.linear(&name("attn_out"), width, width)?,
                        q_norm: projector.vector(&name("attn_q_norm.weight"), head_dim)?,
                        k_norm: projector.vector(&name("attn_k_norm.weight"), head_dim)?,
                    }
                }
            };
            let n_ff = rows(&name("ffn_up.weight"))?;
            blocks.push(Block {
                first_norm: projector.vector(&name("ln1.weight"), width)?,
                mixer,
                second_norm: projector.vector(&name("ln2.weight"), width)?,
                gate: projector.linear(&name("ffn_gate"), n_ff, width)?,
                up: projector.linear(&name("ffn_up"), n_ff, width)?,
                down: projector.linear(&name("ffn_down"), width, n_ff)?,
            });
        }
        let hidden = rows("mm.a.mlp.1.weight")?;
        let output = rows("mm.a.mlp.3.weight")?;
        let filters = mel_filters(bands, FRAME, 16_000, Scale::Slaney, true);
        let mel = MagnitudeMel::of_power(FRAME, &hann(FRAME, true), HOP, filters, 1e-12)
            .clamped()
            .log10();
        Ok(Lfm3Audio {
            mel,
            bands,
            subsampling,
            input,
            blocks,
            width,
            heads,
            kv_heads,
            window,
            eps: settings.eps,
            post_norm: projector.vector("a.post_ln.weight", width)?,
            norm: projector.norm("mm.a.mlp.0", width)?,
            up: projector.linear("mm.a.mlp.1", hidden, width)?,
            down: projector.linear("mm.a.mlp.3", output, hidden)?,
        })
    }

    /// The width of the rows it makes.
    pub fn output(&self) -> usize {
        self.down.rows
    }

    /// The media of a sound at 16 kHz: all of it at once.
    pub fn encode(&self, projector: &Projector, samples: &[f32], id: u64) -> Result<Arc<Media>> {
        if samples.is_empty() {
            return Err(Error::invalid("the sound has no samples"));
        }
        let frames = frames_of(samples.len());
        let rows = self.rows(projector, &mut self.stream(), samples, frames);
        Ok(Arc::new(Media::new(rows, self.output(), Layout::Line, id)?))
    }

    /// What a new sound begins with: silence, and no rows.
    pub fn stream(&self) -> Stream {
        let kept = |block: &Block| match &block.mixer {
            Mixer::Conv { kernel, .. } => {
                [vec![0.0; (kernel.across() - 1) * self.width], Vec::new()]
            }
            Mixer::Attention { .. } => [Vec::new(), Vec::new()],
        };
        Stream {
            columns: self.subsampling.silence(self.bands),
            blocks: self.blocks.iter().map(kept).collect(),
            rows: 0,
        }
    }

    /// The rows of the next `frames` frames of a sound, the first of which
    /// begins with the first of `samples`. Those are whole rows of frames, but
    /// for the last of the sound.
    pub fn rows(
        &self,
        projector: &Projector,
        stream: &mut Stream,
        samples: &[f32],
        frames: usize,
    ) -> Vec<f32> {
        let mut mel = self.mel.frames(samples, frames, projector.pool());
        mel.iter_mut()
            .for_each(|value| *value = (*value + 4.0) / 4.0);
        // Bands as lines of frames, as the spectrogram comes.
        let sides = (frames, self.bands);
        let (x, (n, freq)) = self.subsampling.apply_after(
            projector,
            &mut stream.columns,
            &mel,
            sides,
            Activation::Silu,
        );
        let c = self.subsampling.channels();
        let mut flat = vec![0.0f32; n * freq * c];
        rows_of_bands(projector, &x, freq, c, |t, band| band * n + t, &mut flat);
        let d = self.width;
        let mut h = vec![0.0f32; n * d];
        vit::multiply(projector, &flat, freq * c, &mut [(&self.input, &mut h)]);
        for (block, kept) in self.blocks.iter().zip(&mut stream.blocks) {
            let mut normed = h.clone();
            vit::rms_norm_rows(projector, &mut normed, d, Some(&block.first_norm), self.eps);
            let mixed = match &block.mixer {
                Mixer::Conv { into, kernel, out } => {
                    self.short_conv(projector, &normed, into, kernel, out, &mut kept[0])
                }
                Mixer::Attention {
                    q,
                    k,
                    v,
                    out,
                    q_norm,
                    k_norm,
                } => {
                    let maps = [q, k, v, out];
                    let place = stream.rows;
                    self.attend(projector, &normed, maps, [q_norm, k_norm], kept, place)
                }
            };
            vit::add_all(projector, &mut h, &mixed);
            let mut normed = h.clone();
            vit::rms_norm_rows(
                projector,
                &mut normed,
                d,
                Some(&block.second_norm),
                self.eps,
            );
            let n_ff = block.up.rows;
            let (mut gates, mut ups) = (vec![0.0f32; n * n_ff], vec![0.0f32; n * n_ff]);
            vit::multiply(
                projector,
                &normed,
                d,
                &mut [(&block.gate, &mut gates), (&block.up, &mut ups)],
            );
            vit::gate(projector, Activation::Silu, &mut gates, &ups);
            let mut net = vec![0.0f32; n * d];
            vit::multiply(projector, &gates, n_ff, &mut [(&block.down, &mut net)]);
            vit::add_all(projector, &mut h, &net);
        }
        stream.rows += n;
        vit::rms_norm_rows(projector, &mut h, d, Some(&self.post_norm), self.eps);
        let mut normed = vec![0.0f32; h.len()];
        vit::layer_norm_rows(projector, &h, &self.norm, PROJECTOR_EPS, &mut normed);
        let hidden = self.up.rows;
        let mut up = vec![0.0f32; n * hidden];
        vit::multiply(projector, &normed, d, &mut [(&self.up, &mut up)]);
        vit::activate(projector, Activation::GeluErf, &mut up);
        let mut out = vec![0.0f32; n * self.down.rows];
        vit::multiply(projector, &up, hidden, &mut [(&self.down, &mut out)]);
        out
    }

    /// LFM2's short convolution, causal, over the rows of `x`. `before` has
    /// the rows just before them that it reads, and gets those for the next.
    fn short_conv(
        &self,
        projector: &Projector,
        x: &[f32],
        into: &Linear,
        kernel: &Depthwise,
        out: &Linear,
        before: &mut Vec<f32>,
    ) -> Vec<f32> {
        let d = self.width;
        let n = x.len() / d;
        let mut bcx = vec![0.0f32; n * 3 * d];
        vit::multiply(projector, x, d, &mut [(into, &mut bcx)]);
        let mut bx = std::mem::take(before);
        let kept = bx.len();
        bx.resize(kept + n * d, 0.0);
        vit::in_pieces(projector, &mut bx[kept..], d, &|t, row| {
            let (b, rest) = bcx[t * 3 * d..][..3 * d].split_at(d);
            for ((value, b), x) in row.iter_mut().zip(b).zip(&rest[d..]) {
                *value = b * x;
            }
        });
        // Each row and the rows just before it.
        let walk = Walk::over_time(n, 0);
        let mut mixed = kernel.apply(projector, &bx, (kept / d + n, 1), walk);
        *before = bx.split_off(n * d);
        vit::in_pieces(projector, &mut mixed, d, &|t, row| {
            let c = &bcx[(3 * t + 1) * d..][..d];
            row.iter_mut().zip(c).for_each(|(value, c)| *value *= c);
        });
        let mut result = vec![0.0f32; n * d];
        vit::multiply(projector, &mixed, d, &mut [(out, &mut result)]);
        result
    }

    /// Attention of each row to itself and the rows before it in the window.
    /// The first is at `place` in the sound. `keys` and `values` are those of
    /// the rows before it that are still seen, and get the ones for the next.
    fn attend(
        &self,
        projector: &Projector,
        x: &[f32],
        [q_map, k_map, v_map, out_map]: [&Linear; 4],
        [q_norm, k_norm]: [&Vec<f32>; 2],
        [keys, values]: &mut [Vec<f32>; 2],
        place: usize,
    ) -> Vec<f32> {
        let d = self.width;
        let n = x.len() / d;
        let head_dim = d / self.heads;
        let kv = self.kv_heads * head_dim;
        let kept = keys.len() / kv;
        let span = kept + n;
        // The queries of the kept rows are not read: zeros stand there.
        let mut queries = vec![0.0f32; span * d];
        keys.resize(span * kv, 0.0);
        values.resize(span * kv, 0.0);
        let q = &mut queries[kept * d..];
        let (k, v) = (&mut keys[kept * kv..], &mut values[kept * kv..]);
        vit::multiply(
            projector,
            x,
            d,
            &mut [(q_map, &mut *q), (k_map, &mut *k), (v_map, v)],
        );
        vit::rms_norm_rows(projector, q, head_dim, Some(q_norm), self.eps);
        vit::rms_norm_rows(projector, k, head_dim, Some(k_norm), self.eps);
        // NEOX's rope by each row's place, as ggml computes the angles.
        let step = ROPE_BASE.powf(-2.0 / head_dim as f32);
        let mut rope = Vec::with_capacity(n * head_dim);
        for place in place..place + n {
            let mut theta = place as f32;
            for _ in 0..head_dim / 2 {
                rope.extend([theta.cos(), theta.sin()]);
                theta *= step;
            }
        }
        vit::rotate(projector, q, d, &rope, head_dim);
        vit::rotate(projector, k, kv, &rope, head_dim);
        // Each row sees itself and the rows of the window before it.
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut attended = vec![0.0f32; span * d];
        vit::attend_band_after(
            projector,
            &queries,
            keys,
            values,
            (self.heads, span),
            kept,
            (self.window - 1, 0),
            scale,
            None,
            &mut attended,
        );
        let gone = span.saturating_sub(self.window - 1) * kv;
        keys.drain(..gone);
        values.drain(..gone);
        let mut result = vec![0.0f32; n * d];
        let attended = &attended[kept * d..];
        vit::multiply(projector, attended, d, &mut [(out_map, &mut result)]);
        result
    }
}

/// How the model writes while it listens.
pub(crate) struct Hand {
    encoder: Lfm3Audio,
    stream: Stream,
    /// The sound from the first sample of the next frame on.
    sound: Vec<f32>,
    /// What a context starts with: the prompt up to the model's own turn.
    opening: Vec<u32>,
    /// The tokens that end the text of a chunk, and the sound.
    text_end: u32,
    sound_end: u32,
    /// Tokens that belong to other uses of the model.
    never: Vec<u32>,
    /// The tokens that go before the next chunk: those that close the text of
    /// the last one. Empty where the context has yet to start.
    closing: Vec<u32>,
    /// The chunks in the context.
    parts: VecDeque<Part>,
    /// The chunks so far.
    chunks: u64,
}

/// A chunk in the context.
struct Part {
    /// The places it takes there, with its text.
    places: usize,
    /// The rows of sound among them.
    rows: usize,
    /// Whether it has any text.
    wrote: bool,
}

impl Hand {
    /// Whether `model` learned this: its file has the prompt for it.
    pub fn knows(model: &Model) -> bool {
        model.gguf().get_str(TEMPLATE).is_some() && model.takes_embeddings()
    }

    pub fn new(projector: &Projector, model: &Model) -> Result<Hand> {
        let encoder = Lfm3Audio::bind(projector)?;
        let width = model.config().n_embd;
        if encoder.output() != width {
            return Err(Error::invalid(format!(
                "the encoder makes rows {} wide, and the model reads {width}",
                encoder.output()
            )));
        }
        let source = model.gguf().get_str(TEMPLATE);
        let source = source
            .filter(|_| Hand::knows(model))
            .ok_or_else(|| Error::invalid("this model did not learn to write while it listens"))?;
        let tokenizer = model.tokenizer();
        let bos = tokenizer.bos().map(|token| tokenizer.token_text(token));
        let bos = String::from_utf8_lossy(bos.unwrap_or_default()).into_owned();
        let prompt = Template::parse(source)?.render(vec![
            ("messages", Value::list(Vec::new())),
            ("bos_token", Value::own(bos)),
            ("add_generation_prompt", Value::Bool(true)),
        ])?;
        let parts = prompt.pieces().into_iter();
        let parts: Vec<(&str, bool)> = parts.map(|(text, outside)| (text, !outside)).collect();
        let token = |name: &str| {
            let missing = || Error::format(format!("the model has no {name} token"));
            tokenizer.find(name.as_bytes()).ok_or_else(missing)
        };
        let others = [
            "<|mixed_end|>",
            "<|mixed_start|>",
            "<|audio_start|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
        ];
        Ok(Hand {
            stream: encoder.stream(),
            encoder,
            sound: Vec::new(),
            opening: tokenizer.encode_parts(&parts, false),
            text_end: token("<|text_end|>")?,
            sound_end: token("<|mixed_end|>")?,
            never: others
                .iter()
                .filter_map(|name| tokenizer.find(name.as_bytes()))
                .collect(),
            closing: Vec::new(),
            parts: VecDeque::new(),
            chunks: 0,
        })
    }

    /// The frames that have all of the sound in them, the last one padded with
    /// silence. None where every sample is in a frame that was read.
    fn frames_left(&self) -> usize {
        let read = if self.stream.rows > 0 { FRAME - HOP } else { 0 };
        match self.sound.len() > read {
            true => frames_of(self.sound.len()),
            false => 0,
        }
    }

    /// Encodes the next `frames` frames, and writes what each chunk says.
    fn read(&mut self, desk: &mut Desk<'_>, frames: usize) -> Result<bool> {
        let sound = &self.sound;
        let rows = self
            .encoder
            .rows(desk.projector, &mut self.stream, sound, frames);
        self.sound.drain(..(frames * HOP).min(self.sound.len()));
        for chunk in rows.chunks(CHUNK * self.encoder.output()) {
            if !self.write(desk, chunk, false)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Makes the context ready for a chunk of `count` rows and `most` tokens
    /// of text.
    fn make_room(&mut self, desk: &mut Desk<'_>, count: usize, most: usize) {
        // Of two silent chunks the first goes. The second is what the state of
        // the model's convolutions is made of.
        if let [.., first, second] = self.parts.make_contiguous() {
            if !first.wrote && !second.wrote {
                let end = desk.session.tokens().len() - second.places;
                desk.session.shift(end - first.places, first.places);
                self.parts.remove(self.parts.len() - 2);
            }
        }
        let rows: usize = self.parts.iter().map(|part| part.rows).sum();
        let len = desk.session.tokens().len();
        let needed = self.closing.len() + count + 1 + most;
        let full = len + needed > desk.session.n_ctx();
        if rows + count <= LONG && !full {
            return;
        }
        // The oldest chunks go.
        let left = if full { LEFT.min(rows / 2) } else { LEFT };
        let (mut gone, mut kept) = (0, rows);
        while kept > left {
            let Some(part) = self.parts.pop_front() else {
                break;
            };
            gone += part.places;
            kept -= part.rows;
        }
        desk.session.shift(self.opening.len(), gone);
    }

    /// Has the model read a chunk of rows, and writes the text it gives it.
    /// The `last` one may have no rows.
    fn write(&mut self, desk: &mut Desk<'_>, chunk: &[f32], last: bool) -> Result<bool> {
        let count = chunk.len() / self.encoder.output();
        let most = if last { LAST_TEXT } else { TEXT };
        let start = match self.closing.is_empty() {
            true => {
                desk.session.clear();
                self.parts.clear();
                self.closing.clone_from(&self.opening);
                self.opening.len()
            }
            false => {
                self.make_room(desk, count, most);
                desk.session.tokens().len()
            }
        };
        let mut prompt = Prompt::from_tokens(std::mem::take(&mut self.closing));
        if count > 0 {
            desk.count(count);
            self.chunks += 1;
            let width = self.encoder.output();
            let media = Media::new(chunk.to_vec(), width, Layout::Line, self.chunks)?;
            prompt.push_media(Arc::new(media));
        }
        if last {
            prompt.push_tokens(&[self.sound_end]);
        }
        desk.session.eval_prompt(&prompt, 0)?;
        let mut written = 0;
        while written < most {
            let token = likeliest(desk.session.logits(), &self.never);
            if !desk.write(token) {
                return Ok(false);
            }
            if token == self.text_end {
                break;
            }
            written += 1;
            desk.session.eval(&[token])?;
        }
        // Nobody says that much in a second. A model that goes on and on has
        // its own words before it, so it starts anew.
        if written == most && !last {
            return Ok(true);
        }
        self.closing.push(self.text_end);
        self.parts.push_back(Part {
            places: desk.session.tokens().len() - start,
            rows: count,
            wrote: written > 0,
        });
        Ok(true)
    }
}

impl scribe::Hand for Hand {
    fn go_on(&mut self, desk: &mut Desk<'_>, samples: &[f32], until: Until) -> Result<bool> {
        const FRAMES: usize = CHUNK * PER_ROW;
        if self.stream.rows == 0 && self.sound.is_empty() && !samples.is_empty() {
            self.sound.resize(SILENCE * PER_ROW * HOP, 0.0);
        }
        // A recording comes at once. Its chunks are encoded together, up to 30
        // seconds of them.
        for piece in samples.chunks(LONG * PER_ROW * HOP) {
            self.sound.extend_from_slice(piece);
            let whole = (self.sound.len() + HOP).saturating_sub(FRAME) / HOP;
            let frames = whole / FRAMES * FRAMES;
            if frames > 0 && !self.read(desk, frames)? {
                return Ok(false);
            }
        }
        let left = self.frames_left();
        match until {
            Until::More => Ok(true),
            // Silence fills the chunk, so that its text comes.
            Until::Pause if left == 0 => Ok(true),
            Until::Pause => {
                let frames = left.next_multiple_of(FRAMES);
                self.sound.resize((frames - 1) * HOP + FRAME, 0.0);
                self.read(desk, frames)
            }
            // The last chunk is as long as the sound.
            Until::End => {
                let rows = match left {
                    0 => Vec::new(),
                    left => {
                        let sound = &self.sound;
                        self.encoder
                            .rows(desk.projector, &mut self.stream, sound, left)
                    }
                };
                self.sound.clear();
                if rows.is_empty() && self.closing.is_empty() {
                    return Ok(true);
                }
                self.write(desk, &rows, true)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::media::scribe::tests::write;
    use crate::tensor::TensorType;
    use crate::testing::{Rng, TinyModel};

    /// A tiny encoder of three blocks: a convolution, attention to five rows,
    /// and another convolution. Its rows are `width` wide.
    fn tiny(width: usize) -> Projector {
        let mut rng = Rng(9);
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        builder.bool("clip.has_audio_encoder", true);
        builder.string("clip.projector_type", "lfm3a");
        for (key, value) in [
            ("embedding_length", 8),
            ("feed_forward_length", 12),
            ("block_count", 3),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("projection_dim", width as u32),
            ("num_mel_bins", 16),
            ("window_size", 5),
        ] {
            builder.u32(&format!("clip.audio.{key}"), value);
        }
        builder.f32("clip.audio.attention.layer_norm_epsilon", 1e-5);
        let mut tensor = |name: &str, dims: &[u64], middle: f32| {
            let count = dims.iter().product::<u64>() as usize;
            let data = rng.floats(count, middle - 0.5, middle + 0.5);
            builder.tensor_f32(name, dims, &data);
        };
        for (name, dims) in [
            ("a.conv1d.0", [3, 3, 1, 4]),
            ("a.conv1d.2", [3, 3, 1, 4]),
            ("a.conv1d.3", [1, 1, 4, 4]),
            ("a.conv1d.5", [3, 3, 1, 4]),
            ("a.conv1d.6", [1, 1, 4, 4]),
        ] {
            tensor(&format!("{name}.weight"), &dims, 0.0);
            tensor(&format!("{name}.bias"), &[4], 0.0);
        }
        // Sixteen bands make two lines of four channels.
        tensor("a.pre_encode.out.weight", &[8, 8], 0.0);
        for block in 0..3 {
            let mut part = |name: &str, dims: &[u64], middle: f32| {
                tensor(&format!("a.blk.{block}.{name}.weight"), dims, middle);
            };
            match block {
                1 => {
                    part("attn_q", &[8, 8], 0.0);
                    part("attn_k", &[8, 4], 0.0);
                    part("attn_v", &[8, 4], 0.0);
                    part("attn_out", &[8, 8], 0.0);
                    part("attn_q_norm", &[4], 1.0);
                    part("attn_k_norm", &[4], 1.0);
                }
                _ => {
                    part("conv_pw1", &[8, 24], 0.0);
                    part("conv_dw", &[3, 1, 8], 0.0);
                    part("conv_pw2", &[8, 8], 0.0);
                }
            }
            part("ln1", &[8], 1.0);
            part("ln2", &[8], 1.0);
            part("ffn_gate", &[8, 12], 0.0);
            part("ffn_up", &[8, 12], 0.0);
            part("ffn_down", &[12, 8], 0.0);
        }
        tensor("a.post_ln.weight", &[8], 1.0);
        tensor("mm.a.mlp.0.weight", &[8], 1.0);
        tensor("mm.a.mlp.0.bias", &[8], 0.0);
        tensor("mm.a.mlp.1.weight", &[8, 10], 0.0);
        tensor("mm.a.mlp.3.weight", &[10, width as u64], 0.0);
        Projector::from_gguf(Gguf::from_bytes(builder.build()).unwrap(), 2).unwrap()
    }

    fn close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (index, (got, want)) in got.iter().zip(want).enumerate() {
            assert!((got - want).abs() < 1e-4, "{what} at {index}: {got} {want}");
        }
    }

    /// A tiny model of `n_vocab` tokens that writes while it listens, with its
    /// encoder.
    fn listener(n_vocab: usize, seed: u64) -> (Arc<Model>, Projector) {
        let mut spec = TinyModel::new("lfm2", TensorType::F32);
        spec.n_vocab = n_vocab;
        spec.seed = seed;
        spec.controls = vec![
            (3, "<|text_end|>"),
            (4, "<|mixed_end|>"),
            (5, "<|im_start|>"),
            (6, "<|im_end|>"),
        ];
        spec.texts = vec![(
            TEMPLATE,
            "{{ bos_token }}<|im_start|>w7<|im_end|>{% if add_generation_prompt %}\
             <|im_start|>w8{% endif %}",
        )];
        let width = spec.n_embd;
        let model = Model::from_bytes(spec.build()).unwrap();
        (Arc::new(model), tiny(width))
    }

    #[test]
    fn a_sound_in_pieces_makes_the_rows_of_the_whole() {
        let projector = tiny(6);
        let encoder = Lfm3Audio::bind(&projector).unwrap();
        // Whole rows of frames, and a last one of three frames.
        for frames in [160, 163] {
            let samples = Rng(4).floats((frames - 1) * HOP + FRAME, -0.5, 0.5);
            let whole = encoder.rows(&projector, &mut encoder.stream(), &samples, frames);
            assert_eq!(
                whole.len(),
                frames.div_ceil(PER_ROW) * encoder.output(),
                "a row for eight frames"
            );
            for rows in [1, 2, 7, 12] {
                let mut stream = encoder.stream();
                let mut pieces = Vec::new();
                for first in (0..frames).step_by(rows * PER_ROW) {
                    let count = (rows * PER_ROW).min(frames - first);
                    let samples = &samples[first * HOP..];
                    pieces.extend(encoder.rows(&projector, &mut stream, samples, count));
                }
                close(
                    &pieces,
                    &whole,
                    &format!("{frames} frames, {rows} rows at a time"),
                );
            }
        }
    }

    #[test]
    fn bands_of_lines_make_the_rows_of_the_whole_picture() {
        let projector = tiny(6);
        let convolutions = Subsampling::bind(&projector).unwrap();
        let input = projector.linear("a.pre_encode.out", 8, 8).unwrap();
        // Of one frame to several bands, with any rest of eight.
        for frames in (1..18).chain(120..129) {
            let picture = Rng(frames as u64).floats(frames * 16, -1.0, 1.0);
            let (silu, sides) = (Activation::Silu, (16, frames));
            let (got, count) = convolutions.rows(&projector, &picture, sides, silu, &input);
            let (whole, (bands, lines)) = convolutions.apply(&projector, &picture, sides, silu);
            assert_eq!((bands, lines), (2, count));
            let place = |line: usize, band: usize| line * bands + band;
            let mut flat = vec![0.0; whole.len()];
            rows_of_bands(&projector, &whole, bands, 4, place, &mut flat);
            let mut want = vec![0.0; lines * 8];
            vit::multiply(&projector, &flat, 8, &mut [(&input, &mut want)]);
            close(&got, &want, &format!("{frames} frames"));
        }
    }

    #[test]
    fn a_picture_begins_after_silence() {
        let projector = tiny(6);
        let convolutions = Subsampling::bind(&projector).unwrap();
        for width in [40, 43] {
            let picture = Rng(6).floats(width * 16, -1.0, 1.0);
            let sides = (width, 16);
            let (whole, shape) = convolutions.apply(&projector, &picture, sides, Activation::Silu);
            let mut before = convolutions.silence(16);
            let (after, same) = convolutions.apply_after(
                &projector,
                &mut before,
                &picture,
                sides,
                Activation::Silu,
            );
            assert_eq!(same, shape);
            close(&after, &whole, "the convolutions");
        }
    }

    #[test]
    fn the_text_does_not_depend_on_the_pieces_of_a_sound() {
        let sound = Rng(5).floats(16_000 * 9, -0.5, 0.5);
        let (first, second) = sound.split_at(16_000 * 5 + 77);
        let mut texts = Vec::new();
        for (n_vocab, seed) in [(9, 5), (12, 1), (12, 6), (16, 3), (16, 6)] {
            let (model, projector) = listener(n_vocab, seed);
            // The second context fills up on the way.
            for n_ctx in [600, 150] {
                let hear = |piece: usize| {
                    let hand = Hand::new(&projector, &model).unwrap();
                    let sounds = [first, second];
                    write((&model, &projector), hand, &sounds, piece, n_ctx)
                };
                let whole = hear(sound.len());
                // Eight rows of silence before it, and one that each sound
                // fills in part.
                assert_eq!(whole.rows, 8 + 63 + 51, "{n_vocab} {seed}");
                for piece in [1600, 1111, 200] {
                    assert_eq!(hear(piece), whole, "{n_vocab} {seed} {n_ctx} {piece}");
                }
                texts.extend(whole.texts);
            }
        }
        // Some of these random models say something, and some do not.
        assert!(texts.iter().any(|text| text.is_empty()));
        assert!(texts.iter().any(|text| text.len() > 500));
    }

    #[test]
    fn a_long_sound_leaves_room_in_the_context() {
        let sound = Rng(5).floats(16_000 * 45, -0.5, 0.5);
        let hear = |n_vocab: usize, seed: u64| {
            let (model, projector) = listener(n_vocab, seed);
            let hand = Hand::new(&projector, &model).unwrap();
            let sounds = [&sound[..]];
            write((&model, &projector), hand, &sounds, sound.len(), 2000)
        };
        // Of a sound without words no more than two chunks are left.
        let silent = hear(9, 5);
        assert_eq!(silent.texts, [""]);
        assert!(silent.places < 3 * CHUNK, "{silent:?}");
        // One with words keeps 15 to 30 seconds.
        let spoken = hear(12, 1);
        assert!(!spoken.texts[0].is_empty());
        assert!(
            (LEFT..LONG + CHUNK + 100).contains(&spoken.places),
            "{spoken:?}"
        );
    }
}
