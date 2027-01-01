//! Cohere Transcribe 2: its encoder of sounds (`cohere_asr_v2`), and how the
//! model writes down what it hears.
//!
//! The encoder reads up to 35 seconds at once. Its spectrogram is Parakeet's
//! (`conformer.rs`), of the whole frames alone, each band brought to a mean of
//! nothing and a deviation of one. The convolutions that begin NeMo's
//! conformers make a row of every eight frames. A block takes half a step of a
//! SwiGLU network, attention of every row to every row with norms of each
//! head's queries and keys and NEOX's rope, a depthwise convolution over time,
//! and half a step of another network, with an RMS norm before each. A last
//! norm and a map make rows as wide as the decoder's.
//!
//! The decoder does not read them in its prompt, as other models do. It attends
//! to them (`model/cross.rs`), to those of one piece at a time. Cohere's own
//! code therefore cuts a longer sound where it is quietest in the last five of
//! 35 seconds. The model writes down each piece apart, and the texts are
//! joined. [`Hand`] does the same while the sound comes. It writes a piece down
//! as soon as there is enough sound to tell where that ends.
//!
//! Cohere's code also adds noise of a hundred-thousandth to a sound, which
//! llama.cpp leaves out, and so does this.

use std::sync::Arc;

use super::conformer::{self, even_bands, lines_of_bands, nemo_logs, nemo_mel};
use super::conformers::{Described, Heard, OnCard};
use super::convolve::{Depthwise, Subsampling, Walk};
use super::hearing::name_of_piece;
use super::scribe::{self, Desk, Until, likeliest};
use super::vit::{self, Activation};
use super::{Kind, Projector};
use crate::audio::mel::MagnitudeMel;
use crate::error::{Error, Result};
use crate::model::{
    self, BlockWeights, BlocksShape, ConformerWeights, ConvolutionWeights, EndWeights, Given,
    HalfWeights, Layout, Linear, Media, Model, Norm, RowNorm, Scaled, Turns,
};

/// Samples a second, and from one frame of the spectrogram to the next.
const RATE: usize = 16_000;
const HOP: usize = 160;

/// The frames that make a row.
const PER_ROW: usize = 8;

/// The most samples that are read at once, how many of the last of them a cut
/// may fall among, and those that are weighed together to find it.
const MOST: usize = 35 * RATE;
const SEARCHED: usize = 5 * RATE;
const WEIGHED: usize = RATE / 10;

/// The fewest samples that make a piece: two frames, which have a deviation.
const LEAST: usize = 2 * HOP;

/// The base of the rotary angles.
const ROPE_BASE: f64 = 10_000.0;

/// The most tokens that the model writes for a piece, as in Cohere's code.
const LONGEST: usize = 512;

/// A SwiGLU network and the norm before it.
struct Network {
    norm: Norm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// One block.
struct Block {
    first: Network,
    attention_norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: Linear,
    conv_norm: Norm,
    /// To the values and their gates.
    into: Linear,
    kernel: Depthwise,
    /// The batch norm after the kernel, folded into a scale and a shift.
    scale: Vec<f32>,
    shift: Vec<f32>,
    back: Linear,
    second: Network,
}

/// Cohere Transcribe 2's encoder of sounds.
pub(crate) struct CohereAsr {
    mel: MagnitudeMel,
    bands: usize,
    subsampling: Subsampling,
    input: Linear,
    blocks: Vec<Block>,
    width: usize,
    heads: usize,
    eps: f32,
    last_norm: Norm,
    output: Linear,
    /// The blocks and what follows them on a graphics card.
    card: OnCard,
}

/// Where the first piece of `samples` ends, if they are more than one holds:
/// where the quietest tenth of a second begins in the last five seconds that
/// it may have. The first of two that are as quiet.
fn cut(samples: &[f32]) -> Option<usize> {
    if samples.len() <= MOST {
        return None;
    }
    let energy = |start: usize| {
        let window = &samples[start..start + WEIGHED];
        window.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>()
    };
    let first = MOST - SEARCHED;
    // Cohere's code leaves the last of these windows out.
    let starts = (first..MOST - WEIGHED).step_by(WEIGHED);
    let (mut least, mut quietest) = (f64::INFINITY, first);
    for start in starts {
        let energy = energy(start);
        if energy < least {
            (least, quietest) = (energy, start);
        }
    }
    Some(quietest)
}

/// How many rows the longest piece of `samples` samples makes at most.
pub(crate) fn rows_for(samples: usize) -> usize {
    conformer::rows_of(samples.min(MOST) / HOP)
}

/// The RMS norm `name`, which has gains alone.
fn gains(projector: &Projector, name: &str, width: usize) -> Result<Norm> {
    Ok(Norm {
        gain: projector.vector(&format!("{name}.weight"), width)?,
        bias: Vec::new(),
    })
}

impl Network {
    fn bind(projector: &Projector, name: &dyn Fn(&str) -> String, second: bool) -> Result<Network> {
        let part = |part: &str| match second {
            true => name(&format!("{part}_1")),
            false => name(part),
        };
        let settings = projector.settings(Kind::Sound);
        let (width, n_ff) = settings.map_or((0, 0), |s| (s.width, s.n_ff));
        Ok(Network {
            norm: gains(projector, &part("ffn_norm"), width)?,
            gate: projector.linear(&part("ffn_gate"), n_ff, width)?,
            up: projector.linear(&part("ffn_up"), n_ff, width)?,
            down: projector.linear(&part("ffn_down"), width, n_ff)?,
        })
    }
}

impl CohereAsr {
    pub fn bind(projector: &Projector) -> Result<CohereAsr> {
        let settings = projector
            .settings(Kind::Sound)
            .ok_or_else(|| Error::invalid("this file has no encoder of sounds"))?;
        let file = projector.gguf();
        let setting = |name: &str, usual: usize| {
            let value = file.get_usize(&format!("clip.audio.{name}"));
            value.unwrap_or(usual)
        };
        let bands = setting("num_mel_bins", 128);
        let taps = setting("conv_kernel_size", 9);
        let (width, heads) = (settings.width, settings.heads);
        if heads == 0 || width % (2 * heads) != 0 {
            return Err(Error::format("the heads do not divide the width"));
        }
        if taps % 2 == 0 {
            return Err(Error::format("the sound's convolutions have no middle"));
        }
        if setting("subsampling_factor", PER_ROW) != PER_ROW {
            return Err(Error::unsupported("rows of other than eight frames"));
        }
        let head_dim = width / heads;
        let mut blocks = Vec::with_capacity(settings.layers);
        for index in 0..settings.layers {
            let name = |part: &str| format!("a.blk.{index}.{part}");
            let vector = |part: &str, len: usize| projector.vector(&name(part), len);
            let map = |part: &str, rows: usize| projector.linear(&name(part), rows, width);
            blocks.push(Block {
                first: Network::bind(projector, &name, false)?,
                attention_norm: gains(projector, &name("ln1"), width)?,
                q: map("attn_q", width)?,
                k: map("attn_k", width)?,
                v: map("attn_v", width)?,
                q_norm: vector("attn_q_norm.weight", head_dim)?,
                k_norm: vector("attn_k_norm.weight", head_dim)?,
                out: map("attn_out", width)?,
                conv_norm: gains(projector, &name("norm_conv"), width)?,
                into: map("conv_pw1", 2 * width)?,
                kernel: Depthwise::bind(projector, &name("conv_dw"), width, (taps, 1))?,
                scale: vector("conv_norm.weight", width)?,
                shift: vector("conv_norm.bias", width)?,
                back: map("conv_pw2", width)?,
                second: Network::bind(projector, &name, true)?,
            });
        }
        let output = file.tensor("mm.a.fc.weight").map(|tensor| tensor.rows());
        let output = output.ok_or_else(|| Error::format("missing tensor: mm.a.fc.weight"))?;
        let subsampling = Subsampling::bind(projector)?;
        let made = conformer::rows_of(bands) * subsampling.channels();
        Ok(CohereAsr {
            mel: nemo_mel(projector, bands)?,
            bands,
            subsampling,
            input: projector.linear("a.pre_encode.out", width, made)?,
            blocks,
            width,
            heads,
            eps: settings.eps,
            last_norm: gains(projector, "a.post_ln", width)?,
            output: projector.linear("mm.a.fc", output, width)?,
            card: OnCard::default(),
        })
    }

    /// The width of the rows it makes.
    pub fn output(&self) -> usize {
        self.output.rows
    }

    /// The media of a sound at 16 kHz, one for each piece of up to 35 seconds.
    /// A piece too short for two frames is left out.
    pub fn encode(
        &self,
        projector: &Projector,
        mut samples: &[f32],
        id: u64,
    ) -> Result<Vec<Arc<Media>>> {
        let mut pieces = Vec::new();
        while !samples.is_empty() {
            let (piece, rest) = samples.split_at(cut(samples).unwrap_or(samples.len()));
            samples = rest;
            if piece.len() < LEAST {
                continue;
            }
            let rows = self.rows(projector, piece);
            // Each piece is media of its own, told apart by its place.
            let id = name_of_piece(id, pieces.len());
            pieces.push(Arc::new(Media::new(rows, self.output(), Layout::Line, id)?));
        }
        match pieces.is_empty() {
            true => Err(Error::invalid("the sound is too short to hear")),
            false => Ok(pieces),
        }
    }

    /// The rows of a piece of a sound, which has two frames at least.
    fn rows(&self, projector: &Projector, samples: &[f32]) -> Vec<f32> {
        let whole = samples.len() / HOP;
        let (mut mel, frames) = nemo_logs(&self.mel, samples, projector.pool());
        even_bands(&mut mel, frames, whole);
        let lines = lines_of_bands(&mel, frames, whole);
        self.run(projector, &lines, whole)
    }

    /// The rows of a spectrogram of `frames` frames, a line of bands each.
    fn run(&self, projector: &Projector, lines: &[f32], frames: usize) -> Vec<f32> {
        let (d, n) = (self.width, conformer::rows_of(frames));
        let rope = vit::line_angles(n, d / self.heads, ROPE_BASE);
        let heard = Heard {
            given: Given::Lines(lines),
            rows: n,
            angles: &rope,
            sees: &|_| 0..n,
        };
        let described = || Some(self.described());
        let made = self.card.run_to_ends(projector, &heard, &described);
        if let Some(out) = made.and_then(|mut made| made.pop()) {
            return out;
        }
        let sides = (self.bands, frames);
        let (mut h, _) =
            self.subsampling
                .rows(projector, lines, sides, Activation::Silu, &self.input);
        for block in &self.blocks {
            self.half_step(projector, &block.first, &mut h);
            self.attend(projector, block, &rope, &mut h);
            self.convolve(projector, block, &mut h);
            self.half_step(projector, &block.second, &mut h);
        }
        vit::rms_norm_rows(projector, &mut h, d, Some(&self.last_norm.gain), self.eps);
        let mut out = vec![0.0f32; n * self.output()];
        vit::multiply(projector, &h, d, &mut [(&self.output, &mut out)]);
        out
    }

    /// The same as a graphics card takes it.
    fn described(&self) -> Described<'_> {
        let (width, head_dim) = (self.width, self.width / self.heads);
        let half = Some(Scaled::Times(0.5));
        let blocks = self.blocks.iter().map(|block| {
            let (first, second) = (&block.first, &block.second);
            let (taps, bias) = block.kernel.scaled(&block.scale, &block.shift);
            BlockWeights {
                norms: [Some(&block.attention_norm), Some(&second.norm)],
                q: &block.q,
                k: &block.k,
                v: &block.v,
                out: &block.out,
                qk_gains: [Some(&block.q_norm), Some(&block.k_norm)],
                up: &second.up,
                gate: Some(&second.gate),
                down: &second.down,
                after: [None, half],
                limits: None,
                conformer: Some(ConformerWeights {
                    first: HalfWeights {
                        norm: &first.norm,
                        gate: Some(&first.gate),
                        up: &first.up,
                        down: &first.down,
                        after: half,
                        limits: None,
                    },
                    distances: None,
                    convolution: ConvolutionWeights {
                        norm: &block.conv_norm,
                        gated: &block.into,
                        taps,
                        before: block.kernel.across() / 2,
                        bias: Some(bias),
                        normed: None,
                        out: &block.back,
                        after: None,
                        limits: None,
                    },
                    last: None,
                }),
            }
        });
        Described {
            shape: BlocksShape {
                width,
                heads: self.heads,
                kv_heads: self.heads,
                head_dim,
                layer_norm: false,
                eps: self.eps,
                value_norm: false,
                score_scale: 1.0 / (head_dim as f32).sqrt(),
                alibi: 0.0,
                norms_stay: false,
                activation: model::Activation::Silu,
                sines: None,
            },
            front: Some(self.subsampling.described(
                self.bands,
                model::Activation::Silu,
                &self.input,
            )),
            turns: Turns::Halves {
                span: 0..head_dim,
                parts: 1,
            },
            blocks: blocks.collect(),
            ends: vec![EndWeights {
                block: self.blocks.len() - 1,
                averaged: 1,
                each: Some(RowNorm {
                    norm: &self.last_norm,
                    rms: true,
                    eps: self.eps,
                }),
                joined: 1,
                interleaved: false,
                whole: None,
                maps: vec![(&self.output, None)],
            }],
        }
    }

    /// The rows of `x` after the RMS norm `norm`.
    fn normed(&self, projector: &Projector, x: &[f32], norm: &Norm) -> Vec<f32> {
        let mut normed = x.to_vec();
        let gains = Some(&norm.gain[..]);
        vit::rms_norm_rows(projector, &mut normed, self.width, gains, self.eps);
        normed
    }

    /// Adds half of what a network makes of the rows of `x` to them.
    fn half_step(&self, projector: &Projector, net: &Network, x: &mut [f32]) {
        let (n, n_ff) = (x.len() / self.width, net.up.rows);
        let normed = self.normed(projector, x, &net.norm);
        let (mut gates, mut ups) = (vec![0.0f32; n * n_ff], vec![0.0f32; n * n_ff]);
        let maps = &mut [(&net.gate, &mut gates[..]), (&net.up, &mut ups[..])];
        vit::multiply(projector, &normed, self.width, maps);
        vit::gate(projector, Activation::Silu, &mut gates, &ups);
        let mut down = normed;
        vit::multiply(projector, &gates, n_ff, &mut [(&net.down, &mut down)]);
        vit::add_scaled(projector, x, &down, 0.5);
    }

    /// Attention of every row to every row.
    fn attend(&self, projector: &Projector, block: &Block, rope: &[f32], x: &mut [f32]) {
        let d = self.width;
        let (n, head_dim) = (x.len() / d, d / self.heads);
        let normed = self.normed(projector, x, &block.attention_norm);
        let [mut q, mut k, mut v] = [(); 3].map(|()| vec![0.0f32; n * d]);
        let maps = &mut [
            (&block.q, &mut q[..]),
            (&block.k, &mut k[..]),
            (&block.v, &mut v[..]),
        ];
        vit::multiply(projector, &normed, d, maps);
        for (rows, gains) in [(&mut q, &block.q_norm), (&mut k, &block.k_norm)] {
            vit::rms_norm_rows(projector, rows, head_dim, Some(gains), self.eps);
            vit::rotate(projector, rows, d, rope, head_dim);
        }
        let mut attended = normed;
        vit::attend(
            projector,
            &q,
            &k,
            &v,
            self.heads,
            std::slice::from_ref(&(0..n)),
            1.0 / (head_dim as f32).sqrt(),
            &mut attended,
        );
        let mut out = q;
        vit::multiply(projector, &attended, d, &mut [(&block.out, &mut out)]);
        vit::add_all(projector, x, &out);
    }

    /// The convolution over time, between two maps.
    fn convolve(&self, projector: &Projector, block: &Block, x: &mut [f32]) {
        let d = self.width;
        let n = x.len() / d;
        let normed = self.normed(projector, x, &block.conv_norm);
        let mut doubled = vec![0.0f32; n * 2 * d];
        vit::multiply(projector, &normed, d, &mut [(&block.into, &mut doubled)]);
        let gated = vit::glu(projector, &doubled, d);
        // Each channel over the rows either side of each, zeros past the ends.
        let walk = Walk::over_time(n, block.kernel.across() / 2);
        let mut y = block.kernel.apply(projector, &gated, (n, 1), walk);
        let kernels = projector.kernels();
        vit::in_pieces(projector, &mut y, d, &|_, row| {
            let folded = block.scale.iter().zip(&block.shift);
            for (value, (scale, shift)) in row.iter_mut().zip(folded) {
                *value = *value * scale + shift;
            }
            Activation::Silu.apply(kernels, row);
        });
        let mut out = normed;
        vit::multiply(projector, &y, d, &mut [(&block.back, &mut out)]);
        vit::add_all(projector, x, &out);
    }
}

/// How the model writes down what it hears, piece after piece.
pub(crate) struct Hand {
    encoder: CohereAsr,
    /// The sound from the last cut on.
    sound: Vec<f32>,
    /// What the decoder reads before it writes: the token it starts from, and
    /// those that tell it what to do. The last one is for the language.
    opening: Vec<u32>,
    joint: Joint,
    /// The pieces so far.
    pieces: u64,
}

impl Hand {
    pub fn new(projector: &Projector, model: &Model) -> Result<Hand> {
        let encoder = CohereAsr::bind(projector)?;
        let width = model.config().n_embd;
        if encoder.output() != width {
            return Err(Error::invalid(format!(
                "the encoder makes rows {} wide, and the model attends to {width}",
                encoder.output()
            )));
        }
        let start = model.decoder_start().filter(|_| model.attends_to_media());
        let start = start.ok_or_else(|| Error::invalid("this model attends to no sound"))?;
        let mut opening = vec![start];
        // The marks of its chat template, for all that is said, with commas
        // and capitals, in a language that it finds out by itself.
        for name in [
            "startofcontext",
            "startoftranscript",
            "pnc",
            "verbatim",
            "unklang",
        ] {
            opening.push(mark(model, name)?);
        }
        Ok(Hand {
            encoder,
            sound: Vec::new(),
            opening,
            joint: Joint::default(),
            pieces: 0,
        })
    }

    /// Writes down the first `end` samples of the sound, and lets go of them.
    /// False once the reader has had enough.
    fn write(&mut self, desk: &mut Desk<'_>, end: usize) -> Result<bool> {
        if end >= LEAST {
            let rows = self.encoder.rows(desk.projector, &self.sound[..end]);
            let width = self.encoder.output();
            desk.count(rows.len() / width);
            self.pieces += 1;
            let media = Media::new(rows, width, Layout::Line, self.pieces)?;
            desk.session.encode_media(&media)?;
            desk.session.eval(&self.opening)?;
            self.joint.begin();
            let tokenizer = desk.model.tokenizer();
            let room = desk.session.n_ctx() - desk.session.tokens().len();
            let mut bytes = Vec::new();
            for _ in 0..LONGEST.min(room) {
                let token = likeliest(desk.session.logits(), &[]);
                bytes.clear();
                tokenizer.append_piece(token, false, &mut bytes);
                if !desk.say(&self.joint.add(&bytes)) {
                    return Ok(false);
                }
                if tokenizer.is_end(token) {
                    break;
                }
                desk.session.eval(&[token])?;
            }
        }
        self.sound.drain(..end);
        Ok(true)
    }
}

/// The token `<|name|>` of a model.
fn mark(model: &Model, name: &str) -> Result<u32> {
    let token = model.tokenizer().find(format!("<|{name}|>").as_bytes());
    token.ok_or_else(|| Error::format(format!("the model has no <|{name}|> token")))
}

impl scribe::Hand for Hand {
    fn set_language(&mut self, model: &Model, language: &str) -> Result<bool> {
        let code = language.to_ascii_lowercase();
        let token = match &code[..] {
            "" => mark(model, "unklang")?,
            // The vocabulary has many more languages than the model learned.
            code => {
                let learned = model.gguf().get_array("general.languages");
                let learned = learned.into_iter().flat_map(|list| list.strings());
                let learned: Vec<&str> = learned
                    .filter_map(|name| std::str::from_utf8(name).ok())
                    .collect();
                if !learned.is_empty() && !learned.contains(&code) {
                    return Err(Error::invalid(format!(
                        "this model did not learn the language \"{code}\". It knows {}",
                        learned.join(", ")
                    )));
                }
                mark(model, code)?
            }
        };
        self.opening.pop();
        self.opening.push(token);
        self.joint.spaced = match &code[..] {
            "" => None,
            code => Some(!matches!(code, "ja" | "zh")),
        };
        Ok(true)
    }

    fn go_on(&mut self, desk: &mut Desk<'_>, samples: &[f32], until: Until) -> Result<bool> {
        // A recording comes at once. Only what is not written yet is kept.
        for some in samples.chunks(MOST) {
            self.sound.extend_from_slice(some);
            while let Some(end) = cut(&self.sound) {
                if !self.write(desk, end)? {
                    return Ok(false);
                }
            }
        }
        match until {
            Until::More => Ok(true),
            Until::Pause | Until::End => self.write(desk, self.sound.len()),
        }
    }
}

/// Joins the texts of pieces as Cohere's code does: without the spaces around
/// each, and with one between two, but for Chinese and Japanese.
#[derive(Default)]
struct Joint {
    /// Whether the language has spaces. `None` if it is not known, and the
    /// letters so far say it.
    spaced: Option<bool>,
    /// The text of this piece so far, but for the spaces at its end, which
    /// wait for what comes after them.
    piece: Vec<u8>,
    spaces: Vec<u8>,
    /// The letters of the pieces before, and those of them that belong to a
    /// script without spaces.
    letters: usize,
    dense: usize,
    /// Whether the pieces before have any text.
    any: bool,
}

impl Joint {
    /// Begins the text of the next piece.
    fn begin(&mut self) {
        for char in String::from_utf8_lossy(&self.piece).chars() {
            if char.is_alphabetic() {
                self.letters += 1;
                self.dense += usize::from(is_dense(char));
            }
        }
        self.any |= !self.piece.is_empty();
        self.piece.clear();
        self.spaces.clear();
    }

    /// Adds `text` to the piece. Returns what of all is new.
    fn add(&mut self, text: &[u8]) -> Vec<u8> {
        let mut new = Vec::with_capacity(text.len() + 1);
        for &byte in text {
            if byte.is_ascii_whitespace() {
                if !self.piece.is_empty() {
                    self.spaces.push(byte);
                }
                continue;
            }
            let spaced = self.spaced.unwrap_or(2 * self.dense <= self.letters);
            if self.piece.is_empty() && self.any && spaced {
                new.push(b' ');
            }
            self.piece.append(&mut self.spaces.clone());
            new.append(&mut self.spaces);
            self.piece.push(byte);
            new.push(byte);
        }
        new
    }
}

/// Whether `char` is a Chinese character or kana, by the ranges that Cohere's
/// code has.
fn is_dense(char: char) -> bool {
    matches!(
        u32::from(char),
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
            | 0x3040..=0x30FF
            | 0x31F0..=0x31FF
            | 0xFF66..=0xFF9F
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::wav::Sound;
    use crate::gguf::Gguf;
    use crate::media::Piece;
    use crate::media::conformers::tests::{Writer, same_on_card};
    use crate::media::scribe::Hand as _;
    use crate::media::scribe::tests::write;
    use crate::model::plain::{Plain, Small, add, attend, relative_error};
    use crate::tensor::TensorType;
    use crate::testing::{Rng, TinyModel};

    const BANDS: usize = 16;
    const WIDTH: usize = 8;
    const HEADS: usize = 2;
    const CHANNELS: usize = 4;
    const TAPS: usize = 5;
    const N_FF: usize = 12;
    const BLOCKS: usize = 2;

    /// A small encoder whose rows are `output` wide.
    fn file(output: usize) -> Small {
        file_with(output, "", 0)
    }

    /// The same, with another `value` for the setting `changed`.
    fn file_with(output: usize, changed: &str, other: usize) -> Small {
        let mut file = Small::new("clip", TensorType::F32, 9);
        file.builder.bool("clip.has_audio_encoder", true);
        file.builder.string("clip.projector_type", "cohere_asr_v2");
        for (key, value) in [
            ("embedding_length", WIDTH),
            ("feed_forward_length", N_FF),
            ("block_count", BLOCKS),
            ("attention.head_count", HEADS),
            ("projection_dim", output),
            ("num_mel_bins", BANDS),
            ("conv_kernel_size", TAPS),
            ("subsampling_factor", PER_ROW),
        ] {
            let value = if key == changed { other } else { value };
            file.set(&format!("audio.{key}"), value);
        }
        file.set_f32("audio.attention.layer_norm_epsilon", 1e-3);
        // A band weighs sixteen bins, and the window is Hann's.
        let mut filters = vec![0.0f32; BANDS * 257];
        for (band, bins) in filters.chunks_mut(257).enumerate() {
            bins[band * 16..][..17].fill(0.05 * (1 + band) as f32);
        }
        let turn = |i: usize| std::f32::consts::TAU * i as f32 / 399.0;
        let window: Vec<f32> = (0..400).map(|i| 0.5 - 0.5 * turn(i).cos()).collect();
        let vector = [("a.mel_filters", &filters), ("a.window", &window)];
        for (name, values) in vector {
            file.builder
                .tensor_f32(name, &[values.len() as u64], values);
        }
        let mut rng = Rng(3);
        let mut kernels = |name: &str, dims: [u64; 4]| {
            let count = dims.iter().product::<u64>() as usize;
            let weights = rng.floats(count, -0.7, 0.7);
            let bias = rng.floats(dims[3] as usize, -0.3, 0.3);
            let file = &mut file.builder;
            file.tensor_f32(&format!("{name}.weight"), &dims, &weights);
            file.tensor_f32(&format!("{name}.bias"), &[1, 1, dims[3], 1], &bias);
        };
        let channels = CHANNELS as u64;
        kernels("a.conv1d.0", [3, 3, 1, channels]);
        kernels("a.conv1d.2", [3, 3, 1, channels]);
        kernels("a.conv1d.3", [1, 1, channels, channels]);
        kernels("a.conv1d.5", [3, 3, 1, channels]);
        kernels("a.conv1d.6", [1, 1, channels, channels]);
        // Sixteen bands make two lines.
        file.linear("a.pre_encode.out", WIDTH, 2 * CHANNELS, true);
        for block in 0..BLOCKS {
            let name = |part: &str| format!("a.blk.{block}.{part}");
            for (map, rows, cols, bias) in [
                ("ffn_gate", N_FF, WIDTH, true),
                ("ffn_up", N_FF, WIDTH, true),
                ("ffn_down", WIDTH, N_FF, true),
                ("ffn_gate_1", N_FF, WIDTH, true),
                ("ffn_up_1", N_FF, WIDTH, true),
                ("ffn_down_1", WIDTH, N_FF, true),
                ("attn_q", WIDTH, WIDTH, false),
                ("attn_k", WIDTH, WIDTH, false),
                ("attn_v", WIDTH, WIDTH, false),
                ("attn_out", WIDTH, WIDTH, true),
                ("conv_pw1", 2 * WIDTH, WIDTH, true),
                ("conv_dw", WIDTH, TAPS, true),
                ("conv_pw2", WIDTH, WIDTH, true),
            ] {
                file.linear(&name(map), rows, cols, bias);
            }
            for norm in ["ffn_norm", "ffn_norm_1", "ln1", "norm_conv"] {
                file.norm(&name(norm), WIDTH, false);
            }
            for norm in ["attn_q_norm", "attn_k_norm"] {
                file.norm(&name(norm), WIDTH / HEADS, false);
            }
            file.norm(&name("conv_norm"), WIDTH, true);
        }
        file.norm("a.post_ln", WIDTH, false);
        file.linear("mm.a.fc", output, WIDTH, false);
        file
    }

    fn open(file: &Small) -> Projector {
        Projector::from_gguf(Gguf::from_bytes(file.build()).unwrap(), 2).unwrap()
    }

    type Rows = Vec<Vec<f64>>;

    fn silu(x: f64) -> f64 {
        x / (1.0 + (-x).exp())
    }

    /// The rows of a piece by their definition, a number at a time. Only the
    /// spectrogram is that of the encoder.
    fn plain(projector: &Projector, samples: &[f32]) -> Vec<f64> {
        let file = Plain(projector.gguf());
        let mel = nemo_mel(projector, BANDS).unwrap();
        let (mel, frames) = nemo_logs(&mel, samples, projector.pool());
        let whole = samples.len() / HOP;
        let mut lines: Rows = vec![vec![0.0; BANDS]; whole];
        for (band, logs) in mel.chunks(frames).enumerate() {
            let logs: Vec<f64> = logs[..whole].iter().map(|&v| f64::from(v)).collect();
            let mean = logs.iter().sum::<f64>() / whole as f64;
            let squares: f64 = logs.iter().map(|v| (v - mean).powi(2)).sum();
            let deviation = (squares / (whole - 1) as f64).sqrt() + 1e-5;
            for (line, value) in lines.iter_mut().zip(logs) {
                line[band] = (value - mean) / deviation;
            }
        }

        // A picture for each channel, lines of bands.
        let halved = |pictures: &[Rows], name: &str| -> Vec<Rows> {
            let weights = file.tensor(&format!("{name}.weight"));
            let bias = file.tensor(&format!("{name}.bias"));
            let (time, bands) = (pictures[0].len(), pictures[0][0].len());
            let place = |to: usize, t: usize, b: usize| {
                let picture = &pictures[to % pictures.len()];
                let mut sum = bias[to];
                for (tap, weight) in weights[9 * to..][..9].iter().enumerate() {
                    let line = (2 * t + tap / 3).checked_sub(1);
                    let band = (2 * b + tap % 3).checked_sub(1);
                    if let (Some(line), Some(band)) = (line, band) {
                        let value = picture.get(line).and_then(|line| line.get(band));
                        sum += weight * value.unwrap_or(&0.0);
                    }
                }
                sum
            };
            let line = |to: usize, t: usize| {
                let bands = 0..bands.div_ceil(2);
                bands.map(|b| place(to, t, b)).collect::<Vec<f64>>()
            };
            let picture = |to: usize| (0..time.div_ceil(2)).map(|t| line(to, t)).collect();
            (0..CHANNELS).map(picture).collect()
        };
        let mixed = |pictures: Vec<Rows>, name: &str| -> Vec<Rows> {
            let mut out = pictures.clone();
            for t in 0..pictures[0].len() {
                for b in 0..pictures[0][0].len() {
                    let place: Vec<f64> = pictures.iter().map(|picture| picture[t][b]).collect();
                    let bias = file.tensor(&format!("{name}.bias"));
                    let weights = file.tensor(&format!("{name}.weight"));
                    for (to, picture) in out.iter_mut().enumerate() {
                        let row = &weights[to * CHANNELS..][..CHANNELS];
                        let sum: f64 = row.iter().zip(&place).map(|(a, b)| a * b).sum();
                        picture[t][b] = silu(sum + bias[to]);
                    }
                }
            }
            out
        };
        let mut pictures = halved(&[lines], "a.conv1d.0");
        for value in pictures.iter_mut().flatten().flatten() {
            *value = silu(*value);
        }
        pictures = mixed(halved(&pictures, "a.conv1d.2"), "a.conv1d.3");
        pictures = mixed(halved(&pictures, "a.conv1d.5"), "a.conv1d.6");
        let row = |t: usize| -> Vec<f64> {
            let flat: Rows = pictures.iter().map(|picture| picture[t].clone()).collect();
            file.apply("a.pre_encode.out", &flat.concat())
        };
        let mut x: Rows = (0..pictures[0].len()).map(row).collect();

        let eps = f64::from(1e-3f32);
        for block in 0..BLOCKS {
            let name = |part: &str| format!("a.blk.{block}.{part}");
            let half_step = |x: &mut Rows, second: &str| {
                for row in x {
                    let part = |part: &str| name(&format!("{part}{second}"));
                    let normed = file.rms_norm(&part("ffn_norm"), row, eps);
                    let gates = file.apply(&part("ffn_gate"), &normed);
                    let ups = file.apply(&part("ffn_up"), &normed);
                    let gated = gates.iter().zip(&ups).map(|(&g, u)| silu(g) * u);
                    let down = file.apply(&part("ffn_down"), &gated.collect::<Vec<f64>>());
                    let half: Vec<f64> = down.iter().map(|v| v / 2.0).collect();
                    add(row, &half);
                }
            };
            half_step(&mut x, "");

            let normed: Rows = x
                .iter()
                .map(|row| file.rms_norm(&name("ln1"), row, eps))
                .collect();
            let head_dim = WIDTH / HEADS;
            let heads = |map: &str, norm: Option<&str>| -> Rows {
                let one = |(place, row): (usize, &Vec<f64>)| {
                    let row = file.apply(&name(map), row);
                    let Some(norm) = norm else { return row };
                    let heads = row.chunks(head_dim);
                    let heads = heads.map(|head| {
                        let head = file.rms_norm(&name(norm), head, eps);
                        let half = head_dim / 2;
                        let mut turned = head.clone();
                        for pair in 0..half {
                            let slowness = ROPE_BASE.powf(pair as f64 / half as f64);
                            let (sin, cos) = (place as f64 / slowness).sin_cos();
                            let (a, b) = (head[pair], head[half + pair]);
                            turned[pair] = a * cos - b * sin;
                            turned[half + pair] = a * sin + b * cos;
                        }
                        turned
                    });
                    heads.collect::<Rows>().concat()
                };
                normed.iter().enumerate().map(one).collect()
            };
            let (q, k) = (
                heads("attn_q", Some("attn_q_norm")),
                heads("attn_k", Some("attn_k_norm")),
            );
            let scale = 1.0 / (head_dim as f64).sqrt();
            let v = heads("attn_v", None);
            let attended = attend(&q, &k, &v, head_dim, scale, |_, _, _| 0.0);
            for (row, attended) in x.iter_mut().zip(&attended) {
                add(row, &file.apply(&name("attn_out"), attended));
            }

            let gated = |row: &Vec<f64>| -> Vec<f64> {
                let normed = file.rms_norm(&name("norm_conv"), row, eps);
                let doubled = file.apply(&name("conv_pw1"), &normed);
                let (values, gates) = doubled.split_at(WIDTH);
                let open = gates.iter().map(|gate| 1.0 / (1.0 + (-gate).exp()));
                values.iter().zip(open).map(|(v, open)| v * open).collect()
            };
            let gated: Rows = x.iter().map(gated).collect();
            let (kernel, bias) = (
                file.tensor(&name("conv_dw.weight")),
                file.tensor(&name("conv_dw.bias")),
            );
            let (scale, shift) = (
                file.tensor(&name("conv_norm.weight")),
                file.tensor(&name("conv_norm.bias")),
            );
            for (at, row) in x.iter_mut().enumerate() {
                let channel = |c: usize| {
                    let mut sum = bias[c];
                    for tap in 0..TAPS {
                        let from = (at + tap).checked_sub(TAPS / 2);
                        let value = from.and_then(|from| gated.get(from)).map(|row| row[c]);
                        sum += kernel[c * TAPS + tap] * value.unwrap_or(0.0);
                    }
                    silu(sum * scale[c] + shift[c])
                };
                let made: Vec<f64> = (0..WIDTH).map(channel).collect();
                add(row, &file.apply(&name("conv_pw2"), &made));
            }
            half_step(&mut x, "_1");
        }
        let out = |row: &Vec<f64>| {
            let row = file.rms_norm("a.post_ln", row, eps);
            file.apply("mm.a.fc", &row)
        };
        x.iter().flat_map(out).collect()
    }

    /// A tiny model of `n_vocab` tokens that writes down what it hears, with
    /// its encoder. It learned German, English and Japanese.
    fn listener(n_vocab: usize, seed: u64) -> (Arc<Model>, Projector) {
        let mut spec = TinyModel::new("cohere_asr_v2", TensorType::F32);
        spec.n_vocab = n_vocab;
        spec.seed = seed;
        spec.tied = true;
        spec.controls = vec![
            (3, "<|startofcontext|>"),
            (4, "<|startoftranscript|>"),
            (5, "<|pnc|>"),
            (6, "<|verbatim|>"),
            (7, "<|unklang|>"),
            (8, "<|de|>"),
            (9, "<|ja|>"),
            (10, "<|fr|>"),
        ];
        let width = spec.n_embd;
        let model = Model::from_bytes(spec.build()).unwrap();
        (Arc::new(model), open(&file(width)))
    }

    #[test]
    fn the_encoder_matches_a_plain_one() {
        let projector = open(&file(6));
        let encoder = CohereAsr::bind(&projector).unwrap();
        assert_eq!(encoder.output(), 6);
        // Two frames, whole rows of them, and rows of some.
        for samples in [320, 1280, 9_999, 12_800 + 5] {
            let sound = Rng(samples as u64).floats(samples, -0.5, 0.5);
            let expected = plain(&projector, &sound);
            assert_eq!(expected.len(), rows_for(samples) * 6);
            let error = relative_error(&encoder.rows(&projector, &sound), &expected);
            assert!(error < 1e-4, "{samples} samples: error {error}");
        }
    }

    #[test]
    fn a_long_sound_is_cut_where_it_is_quietest() {
        // The whole of a sound, up to 35 seconds.
        let mut sound = vec![0.5f32; MOST + 1];
        assert_eq!(cut(&sound[..0]), None);
        assert_eq!(cut(&sound[..MOST]), None);
        // The first place of many alike.
        assert_eq!(cut(&sound), Some(30 * RATE));
        // Silence before the last five seconds does not count, nor does that
        // in the last tenth of them, which Cohere's code leaves out.
        sound[..30 * RATE].fill(0.0);
        sound[MOST - WEIGHED..].fill(0.0);
        assert_eq!(cut(&sound), Some(30 * RATE));
        let place = 33 * RATE + 3 * WEIGHED;
        sound[place..place + WEIGHED].fill(0.1);
        assert_eq!(cut(&sound), Some(place));
        // The first of two that are as quiet, and only whole ones.
        sound[place + 9 * WEIGHED..][..WEIGHED].fill(-0.1);
        assert_eq!(cut(&sound), Some(place));
        sound[place + 5 * WEIGHED + 70..][..WEIGHED].fill(0.0);
        assert_eq!(cut(&sound), Some(place));
    }

    #[test]
    fn a_long_sound_makes_media_of_each_piece() {
        let projector = open(&file(6));
        let mut samples = Rng(2).floats(50 * RATE + 777, -0.5, 0.5);
        samples[32 * RATE..][..WEIGHED].fill(0.0);
        let heard = |samples: &[f32]| {
            let sound = Sound {
                samples: samples.to_vec(),
                rate: RATE as u32,
            };
            let pieces = projector.hear(&sound).unwrap();
            let media = pieces.into_iter().map(|piece| match piece {
                Piece::Media(media) => media,
                _ => panic!("nothing stands around the sound"),
            });
            (
                media.collect::<Vec<Arc<Media>>>(),
                projector.heard_rows(&sound).unwrap(),
            )
        };
        let (media, most) = heard(&samples);
        let encoder = CohereAsr::bind(&projector).unwrap();
        let (first, second) = samples.split_at(32 * RATE);
        assert_eq!(media.len(), 2);
        assert_eq!(media[0].rows(), encoder.rows(&projector, first));
        assert_eq!(media[1].rows(), encoder.rows(&projector, second));
        assert_ne!(media[0].tokens().next(), media[1].tokens().next());
        assert_eq!((media[0].len(), media[1].len()), (400, 226));
        assert_eq!(most, rows_for(MOST));
        // A rest that is too short for two frames is left out.
        let (media, _) = heard(&samples[..MOST + 1]);
        assert_eq!(media.len(), 2);
        samples[MOST - 2 * WEIGHED..][..WEIGHED].fill(0.0);
        samples[32 * RATE..][..WEIGHED].fill(0.5);
        let (media, most) = heard(&samples[..320]);
        assert_eq!((media.len(), media[0].len(), most), (1, 1, 1));
        let sound = Sound {
            samples: vec![0.1; 319],
            rate: RATE as u32,
        };
        assert!(projector.hear(&sound).is_err());
    }

    #[test]
    fn the_text_does_not_depend_on_the_pieces_of_a_sound() {
        let sound = Rng(5).floats(RATE * 75, -0.5, 0.5);
        let (first, second) = sound.split_at(RATE * 37 + 77);
        let mut texts = Vec::new();
        for (n_vocab, seed) in [(12, 1), (14, 2), (20, 3), (24, 4)] {
            let (model, projector) = listener(n_vocab, seed);
            let hear = |piece: usize| {
                let hand = Hand::new(&projector, &model).unwrap();
                let sounds = [first, second];
                write((&model, &projector), hand, &sounds, piece, 600)
            };
            let whole = hear(sound.len());
            // Every piece of both parts, cut where the first is.
            let mut rows = 0;
            for mut sound in [first, second] {
                while let Some(end) = cut(sound) {
                    rows += rows_for(end);
                    sound = &sound[end..];
                }
                rows += rows_for(sound.len());
            }
            assert_eq!(whole.rows, rows, "{n_vocab} {seed}");
            for piece in [16_000, 9_999] {
                assert_eq!(hear(piece), whole, "{n_vocab} {seed} {piece}");
            }
            texts.extend(whole.texts);
        }
        // Some of these random models say something.
        assert!(texts.iter().any(|text| text.len() > 100), "{texts:?}");
        for text in texts {
            assert!(!text.ends_with(' ') && !text.contains("  "), "{text}");
        }
    }

    #[test]
    fn the_language_is_told_or_found_out() {
        let (model, projector) = listener(24, 4);
        let mut hand = Hand::new(&projector, &model).unwrap();
        let start = model.decoder_start().unwrap();
        assert_eq!(hand.opening, [start, 3, 4, 5, 6, 7]);
        assert!(hand.set_language(&model, "de").unwrap());
        assert_eq!(hand.opening, [start, 3, 4, 5, 6, 8]);
        assert_eq!(hand.joint.spaced, Some(true));
        assert!(hand.set_language(&model, "JA").unwrap());
        assert_eq!(hand.opening, [start, 3, 4, 5, 6, 9]);
        assert_eq!(hand.joint.spaced, Some(false));
        // There is a token for French, but the model did not learn it. English
        // it learned, but this vocabulary has no token for it.
        let refused = hand.set_language(&model, "fr").unwrap_err().to_string();
        assert!(refused.contains("de, en, ja"), "{refused}");
        assert!(hand.set_language(&model, "en").is_err());
        assert_eq!(hand.opening, [start, 3, 4, 5, 6, 9]);
        assert!(hand.set_language(&model, "").unwrap());
        assert_eq!(hand.opening, [start, 3, 4, 5, 6, 7]);
        assert_eq!(hand.joint.spaced, None);
    }

    /// The text that pieces make together. Each comes in tokens.
    fn joined(spaced: Option<bool>, pieces: &[&[&str]]) -> String {
        let mut joint = Joint {
            spaced,
            ..Joint::default()
        };
        let mut text = Vec::new();
        for piece in pieces {
            joint.begin();
            for token in *piece {
                text.extend(joint.add(token.as_bytes()));
            }
        }
        String::from_utf8(text).unwrap()
    }

    #[test]
    fn the_texts_of_pieces_are_joined() {
        let english: &[&[&str]] = &[&[" So", " it", " is", ".", " "], &[" ", "Well", ", yes"]];
        assert_eq!(joined(None, english), "So it is. Well, yes");
        assert_eq!(joined(Some(true), english), "So it is. Well, yes");
        // Pieces without any text leave no spaces.
        let empty: &[&[&str]] = &[&[], &[" "], &["\n", "a"], &["  "], &[], &["b  c "]];
        assert_eq!(joined(None, empty), "a b  c");
        // Characters may come in parts, and Japanese has no spaces.
        let japanese: &[&[&str]] = &[
            &["\u{3042}\u{3044}", "\u{3002}"],
            &[" \u{6f22}", "\u{5b57} "],
        ];
        let text = "\u{3042}\u{3044}\u{3002}\u{6f22}\u{5b57}";
        assert_eq!(joined(None, japanese), text);
        assert_eq!(joined(Some(false), japanese), text);
        // It is told by most of the letters before, wherever they are.
        let mixed: &[&[&str]] = &[&["\u{6f22}\u{5b57} ab"], &["c"], &["d"]];
        assert_eq!(joined(None, mixed), "\u{6f22}\u{5b57} ab c d");
        let mostly: &[&[&str]] = &[&["\u{6f22}\u{5b57} a"], &["b"], &["c"], &["d"]];
        assert_eq!(joined(None, mostly), "\u{6f22}\u{5b57} ab c d");
    }

    #[test]
    fn files_of_other_shapes_are_refused() {
        let bind = |key: &str, value: usize| {
            let file = Gguf::from_bytes(file_with(6, key, value).build()).unwrap();
            let projector = Projector::from_gguf(file, 1)?;
            CohereAsr::bind(&projector).map(|_| ())
        };
        bind("", 0).unwrap();
        for (key, value) in [
            ("embedding_length", 10),
            ("feed_forward_length", 16),
            ("block_count", BLOCKS + 1),
            // Heads of a width that has no halves, or none at all.
            ("attention.head_count", 8),
            ("attention.head_count", 3),
            ("attention.head_count", 0),
            ("num_mel_bins", 24),
            ("num_mel_bins", 0),
            ("conv_kernel_size", TAPS - 1),
            ("conv_kernel_size", TAPS + 2),
            ("subsampling_factor", 4),
        ] {
            assert!(bind(key, value).is_err(), "{key} {value}");
        }
        // The rows are not as wide as what the model attends to.
        let (model, _) = listener(24, 4);
        assert!(Hand::new(&open(&file(6)), &model).is_err());
        // A model without the marks, and one that reads no sound.
        let (_, projector) = listener(24, 4);
        let mut spec = TinyModel::new("cohere_asr_v2", TensorType::F32);
        spec.tied = true;
        let model = Model::from_bytes(spec.build()).unwrap();
        let refused = Hand::new(&projector, &model).map(|_| ());
        let message = refused.unwrap_err().to_string();
        assert!(message.contains("<|startofcontext|>"), "{message}");
        let model = TinyModel::new("llama", TensorType::F32).build();
        let model = Model::from_bytes(model).unwrap();
        assert!(Hand::new(&projector, &model).is_err());
    }

    /// A larger one with random weights: the width of its rows, its heads and the width of
    /// its networks.
    fn larger((width, heads, n_ff): (usize, usize, usize), ty: TensorType) -> Projector {
        let mut file = Writer::new(
            "cohere_asr_v2",
            &[
                ("embedding_length", width),
                ("feed_forward_length", n_ff),
                ("block_count", BLOCKS),
                ("attention.head_count", heads),
                ("num_mel_bins", BANDS),
                ("conv_kernel_size", TAPS),
            ],
        );
        file.floats("a.mel_filters", &[257, BANDS], (0.0, 0.1));
        file.floats("a.window", &[400], (0.0, 1.0));
        for (number, sides) in [
            (0, [3, 3, 1, CHANNELS]),
            (2, [3, 3, 1, CHANNELS]),
            (3, [1, 1, CHANNELS, CHANNELS]),
            (5, [3, 3, 1, CHANNELS]),
            (6, [1, 1, CHANNELS, CHANNELS]),
        ] {
            file.floats(&format!("a.conv1d.{number}.weight"), &sides, (-0.6, 0.6));
        }
        file.map("a.pre_encode.out", (2 * CHANNELS, width), TensorType::F32);
        for block in 0..BLOCKS {
            let name = |part: &str| format!("a.blk.{block}.{part}");
            for suffix in ["", "_1"] {
                let name = |part: &str| name(&format!("{part}{suffix}"));
                file.map(&name("ffn_gate"), (width, n_ff), ty);
                file.map(&name("ffn_up"), (width, n_ff), ty);
                file.map(&name("ffn_down"), (n_ff, width), ty);
            }
            for map in ["attn_q", "attn_k", "attn_v"] {
                file.plain_map(&name(map), (width, width), ty);
            }
            file.map(&name("attn_out"), (width, width), ty);
            file.map(&name("conv_pw1"), (width, 2 * width), ty);
            file.map(&name("conv_pw2"), (width, width), ty);
            file.floats(&name("conv_dw.weight"), &[TAPS, width], (-0.5, 0.5));
            file.floats(&name("conv_dw.bias"), &[width], (-0.3, 0.3));
            file.norm(&name("conv_norm"), width);
            for norm in ["ffn_norm", "ffn_norm_1", "ln1", "norm_conv"] {
                file.floats(&name(&format!("{norm}.weight")), &[width], (0.5, 1.5));
            }
            for norm in ["attn_q_norm", "attn_k_norm"] {
                let name = name(&format!("{norm}.weight"));
                file.floats(&name, &[width / heads], (0.5, 1.5));
            }
        }
        file.floats("a.post_ln.weight", &[width], (0.5, 1.5));
        file.plain_map("mm.a.fc", (width, 48), ty);
        file.projector()
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_card_computes_what_the_cpu_does() {
        for (dims, ty) in [
            ((64, 4, 300), TensorType::F16),
            ((256, 8, 1024), TensorType::Q8_0),
            ((256, 2, 512), TensorType::Q4K),
            ((768, 8, 2304), TensorType::Q8_0),
        ] {
            let encoder = CohereAsr::bind(&larger(dims, ty)).unwrap();
            same_on_card(
                &format!("{dims:?} in {ty:?}"),
                &|| larger(dims, ty),
                &encoder.card,
                &|projector, count| {
                    let frames = PER_ROW * count;
                    let lines = Rng(count as u64).floats(frames * BANDS, -2.0, 2.0);
                    encoder.run(projector, &lines, frames)
                },
            );
        }
    }
}
