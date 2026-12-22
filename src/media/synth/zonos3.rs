//! ZONOS3's synthesizer, `zonos3_gen`: the heads that read the codes of a
//! frame of speech off the language model's hidden state, the rows that
//! the model reads of a frame, the voices of the file, and the codec that
//! makes sound of the codes (`zac.rs`, `zacwave.rs`).
//!
//! A frame holds a code of each of ten codebooks, 15 frames a second. Ten
//! heads, one map of 10 x 4,098 rows, score every code of each codebook,
//! the end of the speech (4,096) and the padding (4,097) among them, and
//! the scores are bounded by `15 tanh(x / 15)`, as the model was trained.
//! The language model reads a frame as the sum of a row of each codebook's
//! table, which holds the text's padding in the first codebook's rows.
//!
//! A voice of the file is the start of a prompt: the rows of the codes of a
//! speaker's clip, each codebook a frame later than the one before, as the
//! model reads its own frames.
//!
//! The codebooks are delayed so: row `r` holds codebook `c` of frame
//! `r - c`. [`Rows`] keeps the rows of a speech as they are written, and
//! [`Draw`] draws each code as ZONOS3's sampler does. A prompt ends with
//! three rows of the codec's silence, which start the delayed streams. In
//! the first rows, codebooks whose stream has not started are padding.
//! When a row holds the end in any codebook, ten more rows finish the
//! frames before it, and the frames whose codes are all known, before the
//! end, are what the codec decodes, the silence's first.
//!
//! The loop that runs the language model is in `speech/zonos3.rs`. This
//! follows llama.cpp's `zonos3-gen.cpp` and its loop in
//! `mtmd-helper-gen.cpp`, and ZONOS3's own code (`reference/lm.py`,
//! `tts/sampler.py`, `tts/delay.py`).

use super::super::Projector;
use super::super::vision::read_row;
use super::random::{Mt19937, uniform_f64};
pub use super::zac::CODEBOOKS;
use super::zac::{self, CODES, ROWS_PER_FRAME, Zac};
use super::zacwave::{self, ZacWave};
use crate::error::{Error, Result};
use crate::model::{Linear, Matrix};

/// The scores of each codebook: its codes, the end of the speech and the
/// padding.
pub const VOCAB: usize = CODES + 2;

/// The code that ends the speech, in any codebook.
pub const END: u32 = CODES as u32;

/// The code of a codebook that has nothing in a row: those whose delayed
/// stream has not started or has ended.
pub const PAD: u32 = CODES as u32 + 1;

/// The bound of the scores: `15 tanh(x / 15)`, the model's `loss_softcap`.
const SOFTCAP: f32 = 15.0;

/// The frames the codec decodes at a time: what a piece of it holds stays
/// small, whatever the length of the speech.
const PIECE: usize = 64;

/// The samples of each frame at 44,100 Hz.
pub const SAMPLES_PER_FRAME: usize = 2940;

/// The codec's silence, a frame of it (`registries/silence_frame_*.json`).
const SILENCE: [u32; CODEBOOKS] = [1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337];

/// The rows of silence that end a prompt.
pub const PREFILL: usize = 3;

/// The codebooks whose codes are penalized when they repeat.
const PENALIZED: usize = 6;

/// ZONOS3's synthesizer, bound to the weights of its file.
pub struct Zonos3 {
    /// The heads: [`VOCAB`] rows for each codebook.
    heads: Linear,
    /// The rows of the codes, [`VOCAB`] for each codebook, as wide as the
    /// language model.
    rows: Matrix,
    width: usize,
    zac: Zac,
    wave: ZacWave,
    /// The voices, by name, in the order of the file, and the default one.
    voices: Vec<String>,
    default_voice: Option<String>,
}

impl Zonos3 {
    /// Binds the synthesizer of `projector`, a file whose synthesizer is
    /// `zonos3_gen`. The width of the states comes from the heads.
    pub fn bind(projector: &Projector) -> Result<Zonos3> {
        let file = projector.gguf();
        let shape = |name: &str| file.tensor(name).map(|tensor| tensor.dims.clone());
        let width = match shape("a.gen.code.head.weight").as_deref() {
            Some(&[width, rows]) if rows == CODEBOOKS * VOCAB && width > 0 => width,
            _ => {
                return Err(Error::format(format!(
                    "ZONOS3's synthesizer has no heads of {CODEBOOKS} codebooks of {VOCAB} codes"
                )));
            }
        };
        if shape("a.gen.code.out_embd.weight").as_deref() != Some(&[width, CODEBOOKS * VOCAB]) {
            return Err(Error::format(
                "ZONOS3's synthesizer has no rows of codes as wide as its heads",
            ));
        }
        let mut voices = Vec::new();
        for tensor in file.tensors() {
            let Some(name) = tensor.name.strip_prefix("voice.") else {
                continue;
            };
            if tensor.dims.first() != Some(&width) || tensor.dims.len() > 2 {
                return Err(Error::format(format!("{} is no voice", tensor.name)));
            }
            voices.push(name.to_string());
        }
        let default_voice = file
            .get_str("clip.gen.audio.default_voice")
            .filter(|name| voices.iter().any(|voice| voice == name))
            .map(str::to_string);
        Ok(Zonos3 {
            heads: projector.linear("a.gen.code.head", CODEBOOKS * VOCAB, width)?,
            rows: projector
                .linear("a.gen.code.out_embd", CODEBOOKS * VOCAB, width)?
                .matrix,
            width,
            zac: Zac::bind(projector)?,
            wave: ZacWave::bind(projector)?,
            voices,
            default_voice,
        })
    }

    /// The width of the states it reads and of the rows it makes: the
    /// language model's.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The scores of each codebook's codes after `hidden`, the language
    /// model's hidden state after its last norm: [`VOCAB`] for each of the
    /// ten codebooks, bounded by `15 tanh(x / 15)`.
    pub fn logits(&self, projector: &Projector, hidden: &[f32]) -> Result<Vec<f32>> {
        if hidden.len() != self.width {
            return Err(Error::invalid(format!(
                "ZONOS3's heads read a state of {} values",
                self.width
            )));
        }
        let mut logits = vec![0.0; CODEBOOKS * VOCAB];
        projector.multiply(hidden, self.width, &mut [(&self.heads, &mut logits)]);
        for value in &mut logits {
            *value = SOFTCAP * (*value / SOFTCAP).tanh();
        }
        Ok(logits)
    }

    /// The row the language model reads of a frame: the sum of the rows of
    /// its codes, one of each codebook, each below [`VOCAB`].
    pub fn row(&self, projector: &Projector, frame: &[u32]) -> Result<Vec<f32>> {
        if frame.len() != CODEBOOKS || frame.iter().any(|&code| code as usize >= VOCAB) {
            return Err(Error::invalid(format!(
                "a frame of ZONOS3 holds {CODEBOOKS} codes below {VOCAB}"
            )));
        }
        let map = projector.gguf().mapping();
        let mut sum = vec![0.0; self.width];
        let mut row = vec![0.0; self.width];
        for (book, &code) in frame.iter().enumerate() {
            read_row(map, &self.rows, book * VOCAB + code as usize, &mut row);
            sum.iter_mut()
                .zip(&row)
                .for_each(|(sum, value)| *sum += value);
        }
        Ok(sum)
    }

    /// The names of the voices of the file: the default one first, then
    /// the others in the order of the file.
    pub fn voices(&self) -> Vec<&str> {
        let default = self.default_voice.as_deref();
        let others = self.voices.iter().map(String::as_str);
        default
            .into_iter()
            .chain(others.filter(|name| Some(*name) != default))
            .collect()
    }

    /// The rows of the voice `name`, whose case does not matter, as llama.cpp
    /// finds it. `None` where the file has no such voice.
    pub fn voice(&self, projector: &Projector, name: &str) -> Result<Option<Vec<f32>>> {
        let found = self
            .voices
            .iter()
            .find(|voice| voice.eq_ignore_ascii_case(name));
        let Some(found) = found else {
            return Ok(None);
        };
        let tensor_name = format!("voice.{found}");
        let len = projector
            .gguf()
            .tensor(&tensor_name)
            .map_or(0, |tensor| tensor.n_elements());
        projector.vector(&tensor_name, len).map(Some)
    }

    /// The samples a second of the sound it makes.
    pub fn rate(&self) -> u32 {
        zacwave::SAMPLE_RATE
    }

    /// The wave of the frames of `codes`, ten codes a frame in the order of
    /// the codebooks, every code of the codec's: [`SAMPLES_PER_FRAME`]
    /// samples a frame at 44,100 Hz. The frames are decoded 64 at a
    /// time, as a stream, so that what is kept stays small.
    pub fn wave(&self, projector: &Projector, codes: &[u32]) -> Result<Vec<f32>> {
        let mut decoder = self.decoder();
        let mut out = Vec::with_capacity(codes.len() / CODEBOOKS * SAMPLES_PER_FRAME);
        decoder.push(self, projector, codes, &mut out)?;
        decoder.finish(self, &mut out);
        Ok(out)
    }

    /// A decoder of frames as they come, from the first.
    pub fn decoder(&self) -> Decoder {
        Decoder {
            zac: self.zac.stream(),
            wave: self.wave.stream(),
        }
    }
}

/// The codec of a [`Zonos3`] as a stream: frames in, the samples that no
/// later frame changes out, and the rest at the end.
pub struct Decoder {
    zac: zac::ZacStream,
    wave: zacwave::WaveStream,
}

impl Decoder {
    /// Decodes the frames of `codes`, which follow those before, and puts
    /// the samples that are done into `out`.
    pub fn push(
        &mut self,
        synth: &Zonos3,
        projector: &Projector,
        codes: &[u32],
        out: &mut Vec<f32>,
    ) -> Result<()> {
        for piece in codes.chunks(PIECE * CODEBOOKS) {
            let spectra = synth.zac.spectra(projector, &mut self.zac, piece)?;
            debug_assert_eq!(
                spectra.len(),
                piece.len() / CODEBOOKS * ROWS_PER_FRAME * synth.zac.row_width()
            );
            synth.wave.push(&mut self.wave, &spectra, out);
        }
        Ok(())
    }

    /// Puts the rest of the wave into `out`, and starts again.
    pub fn finish(&mut self, synth: &Zonos3, out: &mut Vec<f32>) {
        synth.wave.finish(&mut self.wave, out);
        self.zac = synth.zac.stream();
    }
}

/// How the codes of a frame are drawn, ZONOS3's sampler, and the noise
/// they are drawn with: llama.cpp's `std::mt19937`, seeded by the request.
pub struct Draw {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    penalty: f32,
    window: usize,
    rng: Mt19937,
}

impl Draw {
    /// A draw at `temperature` from the `top_k` most likely codes whose
    /// probabilities before them add up to no more than `top_p`, after the
    /// codes of the first six codebooks that the last `window` rows hold
    /// are penalized by `penalty`. ZONOS3's settings are 0.75, 80, 0.69,
    /// 2.4 and 96. A temperature of zero draws the most likely code.
    pub fn new(
        temperature: f32,
        top_k: usize,
        top_p: f32,
        penalty: f32,
        window: usize,
        seed: u32,
    ) -> Draw {
        Draw {
            temperature,
            top_k,
            top_p,
            penalty,
            window,
            rng: Mt19937::new(seed),
        }
    }

    /// Draws the code of codebook `book` from its `logits`, [`VOCAB`] of
    /// them, after `rows`, those written so far, as llama.cpp's loop draws
    /// it (and ZONOS3's sampler): the padding is never drawn, and the codes
    /// of the first six codebooks that the last rows hold are penalized
    /// once each, divided where above zero and multiplied below. At a
    /// temperature of zero, the most likely code, the first of equals.
    /// Otherwise the logits are divided by the temperature, the codes as
    /// likely as the `top_k`-th or more are kept, and those whose
    /// probabilities before them, from the most likely on, add up to more
    /// than `top_p` are dropped. One of the rest is drawn, in the order of
    /// the codes, with two draws of the generator. Every call draws, so
    /// that the noise stays in step with llama.cpp's.
    pub fn code(&mut self, logits: &[f32], book: usize, rows: &[[u32; CODEBOOKS]]) -> u32 {
        let mut l = logits[..VOCAB].to_vec();
        l[PAD as usize] = f32::NEG_INFINITY;
        if self.penalty != 1.0 && book < PENALIZED {
            let recent = &rows[rows.len() - rows.len().min(self.window)..];
            let mut seen = vec![false; CODES];
            for row in recent {
                let code = row[book] as usize;
                if code < CODES && !seen[code] {
                    seen[code] = true;
                    l[code] = match l[code] > 0.0 {
                        true => l[code] / self.penalty,
                        false => l[code] * self.penalty,
                    };
                }
            }
        }
        if self.temperature <= 0.0 {
            let mut best = 0;
            for (index, &value) in l.iter().enumerate() {
                if value > l[best] {
                    best = index;
                }
            }
            return best as u32;
        }
        l.iter_mut().for_each(|value| *value /= self.temperature);
        let mut kth = f32::NEG_INFINITY;
        if self.top_k > 0 && self.top_k < l.len() {
            let mut sorted = l.clone();
            sorted.sort_unstable_by(|a, b| b.total_cmp(a));
            kth = sorted[self.top_k - 1];
        }
        let kept: Vec<usize> = (0..l.len())
            .filter(|&i| l[i] >= kth && l[i] > f32::NEG_INFINITY)
            .collect();
        let most = kept
            .iter()
            .fold(f32::NEG_INFINITY, |most, &i| most.max(l[i]));
        // The difference in floats, its exponential in doubles, as llama.cpp.
        let mut p: Vec<f64> = kept.iter().map(|&i| f64::from(l[i] - most).exp()).collect();
        let sum: f64 = p.iter().sum();
        let mut order: Vec<usize> = (0..p.len()).collect();
        order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
        if self.top_p > 0.0 && self.top_p < 1.0 {
            let mut before = 0.0;
            for &j in &order {
                let pj = p[j];
                if before > f64::from(self.top_p) * sum {
                    p[j] = 0.0;
                }
                before += pj;
            }
        }
        let total: f64 = p.iter().sum();
        let mut u = uniform_f64(&mut self.rng, 0.0, total);
        for (j, &pj) in p.iter().enumerate() {
            u -= pj;
            if u <= 0.0 && pj > 0.0 {
                return kept[j] as u32;
            }
        }
        kept[order[0]] as u32
    }
}

/// The rows of codes of a speech, as the language model writes them: the
/// rows of silence that end the prompt, then a row for each step.
pub struct Rows {
    rows: Vec<[u32; CODEBOOKS]>,
    draw: Draw,
    /// The first frame that the end leaves out, once a row held the end,
    /// and the rows still to write after it.
    end: Option<usize>,
    countdown: usize,
}

impl Rows {
    /// The rows of a speech whose codes `draw` draws: the rows of silence
    /// first, row `k` holding the first `k + 1` codebooks of the silence and
    /// padding after, as the rows of a stream of silence start.
    pub fn new(draw: Draw) -> Rows {
        let rows = (0..PREFILL)
            .map(|k| {
                let mut row = [PAD; CODEBOOKS];
                row[..=k].copy_from_slice(&SILENCE[..=k]);
                row
            })
            .collect();
        Rows {
            rows,
            draw,
            end: None,
            countdown: 0,
        }
    }

    /// The rows of silence that end the prompt.
    pub fn silence(&self) -> &[[u32; CODEBOOKS]] {
        &self.rows[..PREFILL]
    }

    /// The rows written after them.
    pub fn written(&self) -> &[[u32; CODEBOOKS]] {
        &self.rows[PREFILL..]
    }

    /// Writes the next row of codes, drawn from `logits`, the heads' scores
    /// after the last row: [`VOCAB`] for each codebook. Codebooks whose
    /// stream has not started are padding. Returns the row, and whether
    /// the speech is done: the tenth row after the first that held the
    /// end, which finishes the frames before it.
    pub fn next(&mut self, logits: &[f32]) -> ([u32; CODEBOOKS], bool) {
        let mut row = [0u32; CODEBOOKS];
        for (book, code) in row.iter_mut().enumerate() {
            let logits = &logits[book * VOCAB..(book + 1) * VOCAB];
            *code = self.draw.code(logits, book, &self.rows[PREFILL..]);
        }
        let at = self.rows.len();
        row.iter_mut().skip(at + 1).for_each(|code| *code = PAD);
        self.rows.push(row);
        if self.end.is_none() {
            // Codebook `c` of this row is frame `at - c`: the end in the
            // last codebook that holds it leaves out the earliest frame.
            if let Some(book) = row.iter().rposition(|&code| code == END) {
                self.end = Some(at.saturating_sub(book));
                self.countdown = CODEBOOKS + 1;
            }
        }
        let done = self.countdown > 0 && {
            self.countdown -= 1;
            self.countdown == 0
        };
        (row, done)
    }

    /// The codes of the frames that the rows know whole, before the end
    /// where one was written, frame after frame, the silence's first:
    /// codebook `c` of frame `f` from row `f + c`. The end, which a frame
    /// before it may still hold in a codebook, becomes the last code, as
    /// llama.cpp makes it.
    pub fn frames(&self) -> Vec<u32> {
        self.frames_from(0)
    }

    /// How many frames the rows know whole, the silence's among them.
    pub fn known(&self) -> usize {
        let known = (self.rows.len() + 1).saturating_sub(CODEBOOKS);
        self.end.map_or(known, |end| known.min(end))
    }

    /// The codes of [`frames`](Self::frames) from the frame `first` on.
    pub fn frames_from(&self, first: usize) -> Vec<u32> {
        let frames = self.known();
        let mut codes = Vec::with_capacity(frames.saturating_sub(first) * CODEBOOKS);
        for frame in first..frames {
            for book in 0..CODEBOOKS {
                codes.push(self.rows[frame + book][book].min(CODES as u32 - 1));
            }
        }
        codes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::media::synth::zac::tests::decoder_file;
    use crate::testing::Rng;

    /// The width of the tiny model's states.
    const WIDTH: usize = 8;

    /// A tiny synthesizer: heads, rows of codes, two voices, and the tiny
    /// decoder.
    fn projector() -> Projector {
        let mut rng = Rng(51);
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        builder.bool("clip.has_gen_audio_encoder", true);
        builder.string("clip.gen.audio.projector_type", "zonos3_gen");
        builder.string("clip.gen.audio.default_voice", "Second_voice");
        let dims = [WIDTH as u64, (CODEBOOKS * VOCAB) as u64];
        let heads = rng.floats(WIDTH * CODEBOOKS * VOCAB, -6.0, 6.0);
        builder.tensor_f32("a.gen.code.head.weight", &dims, &heads);
        let rows = rng.floats(WIDTH * CODEBOOKS * VOCAB, -1.0, 1.0);
        builder.tensor_f32("a.gen.code.out_embd.weight", &dims, &rows);
        builder.tensor_f32("voice.First_voice", &[WIDTH as u64, 2], &[0.5; 2 * WIDTH]);
        builder.tensor_f32("voice.Second_voice", &[WIDTH as u64, 3], &[0.25; 3 * WIDTH]);
        decoder_file(&mut builder, &mut rng);
        Projector::from_gguf(Gguf::from_bytes(builder.build()).unwrap(), 2).unwrap()
    }

    /// The tensor `name` of the file as floats.
    fn tensor(file: &Gguf, name: &str) -> Vec<f32> {
        let info = file.tensor(name).unwrap();
        let bytes = file.tensor_data(info);
        let values = bytes.chunks_exact(4);
        values
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn heads_rows_and_voices_follow_the_file() {
        let projector = projector();
        let zonos3 = Zonos3::bind(&projector).unwrap();
        assert_eq!(zonos3.width(), WIDTH);
        // The default voice first, then the others.
        assert_eq!(zonos3.voices(), ["Second_voice", "First_voice"]);
        let voice = zonos3.voice(&projector, "second_VOICE").unwrap().unwrap();
        assert_eq!(voice, vec![0.25; 3 * WIDTH]);
        assert!(zonos3.voice(&projector, "third").unwrap().is_none());
        // The scores are the heads' products, bounded by 15 tanh(x / 15).
        let file = projector.gguf();
        let heads = tensor(file, "a.gen.code.head.weight");
        let hidden: Vec<f32> = (0..WIDTH).map(|i| i as f32 * 0.7 - 2.0).collect();
        let logits = zonos3.logits(&projector, &hidden).unwrap();
        for (row, &got) in logits.iter().enumerate() {
            let weights = &heads[row * WIDTH..(row + 1) * WIDTH];
            let dot: f64 = weights
                .iter()
                .zip(&hidden)
                .map(|(w, h)| f64::from(*w) * f64::from(*h))
                .sum();
            let want = 15.0 * (dot / 15.0).tanh();
            assert!(
                (f64::from(got) - want).abs() < 1e-4,
                "{row}: {got} for {want}"
            );
        }
        assert!(logits.iter().any(|&value| value.abs() > 14.0));
        assert!(zonos3.logits(&projector, &hidden[1..]).is_err());
        // A frame's row is the sum of a row of each codebook's table.
        let rows = tensor(file, "a.gen.code.out_embd.weight");
        let frame = [0, 1, 4095, END, PAD, 7, 8, 9, 10, 11];
        let got = zonos3.row(&projector, &frame).unwrap();
        for (i, &got) in got.iter().enumerate() {
            let want: f32 = frame
                .iter()
                .enumerate()
                .map(|(book, &code)| rows[(book * VOCAB + code as usize) * WIDTH + i])
                .sum();
            assert!((got - want).abs() < 1e-5);
        }
        assert!(zonos3.row(&projector, &frame[1..]).is_err());
        assert!(zonos3.row(&projector, &[PAD + 1; CODEBOOKS]).is_err());
    }

    /// Logits of a codebook: every code at -4, but those of `high`.
    fn logits_with(high: &[(usize, f32)]) -> Vec<f32> {
        let mut logits = vec![-4.0; VOCAB];
        for &(code, value) in high {
            logits[code] = value;
        }
        logits
    }

    #[test]
    fn codes_are_drawn_as_llama_cpp_draws_them() {
        // The most likely, after the penalty on codes the last rows hold,
        // in the first six codebooks only, and never the padding.
        let mut draw = Draw::new(0.0, 80, 0.69, 2.4, 2, 1);
        let logits = logits_with(&[(5, 3.0), (6, 2.0), (PAD as usize, 9.0)]);
        let rows = [[5; CODEBOOKS], [7; CODEBOOKS], [8; CODEBOOKS]];
        // Code 5 is three rows back, out of the window of two.
        assert_eq!(draw.code(&logits, 0, &rows), 5);
        let rows = [[7; CODEBOOKS], [5; CODEBOOKS], [5; CODEBOOKS]];
        // 3 / 2.4 is below 2, and penalized once though seen twice.
        assert_eq!(draw.code(&logits, 0, &rows), 6);
        assert_eq!(draw.code(&logits, 6, &rows), 5);
        let negative = logits_with(&[(5, -1.0), (6, -2.0)]);
        // -1 becomes -2.4, below -2.
        assert_eq!(draw.code(&negative, 1, &rows), 6);
        // A draw takes two numbers of the generator, a greedy one none.
        let mut draw = Draw::new(0.75, 80, 0.69, 2.4, 96, 42);
        let mut rng = Mt19937::new(42);
        for _ in 0..5 {
            draw.code(&logits, 0, &[]);
            rng.next_u32();
            rng.next_u32();
        }
        assert_eq!(draw.rng.next_u32(), rng.next_u32());
        // Top-k keeps the two most likely, top-p then the first alone: the
        // probability before the second is more than 0.69.
        let logits = logits_with(&[(5, 3.0), (6, 2.9), (7, 2.8)]);
        let mut draw = Draw::new(1.0, 2, 1.0, 1.0, 96, 3);
        let drawn: Vec<u32> = (0..200).map(|_| draw.code(&logits, 0, &[])).collect();
        assert!(drawn.iter().all(|&code| code == 5 || code == 6));
        assert!(drawn.contains(&5) && drawn.contains(&6));
        let mut draw = Draw::new(1.0, 2, 0.4, 1.0, 96, 3);
        assert!((0..200).all(|_| draw.code(&logits, 0, &[]) == 5));
    }

    #[test]
    fn rows_are_delayed_and_end_ten_rows_after_the_end() {
        // Greedy draws of logits that favor `code` in every codebook.
        let favor = |code: u32| {
            let mut logits = vec![0.0; CODEBOOKS * VOCAB];
            for book in 0..CODEBOOKS {
                logits[book * VOCAB + code as usize] = 10.0;
            }
            logits
        };
        let mut rows = Rows::new(Draw::new(0.0, 80, 0.69, 1.0, 96, 1));
        assert_eq!(
            rows.silence()[0],
            [1918, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD]
        );
        assert_eq!(rows.silence()[2][..3], [1918, 746, 3544]);
        assert!(rows.silence()[2][3..].iter().all(|&code| code == PAD));
        // The first written row starts codebooks 0 to 3, the next 0 to 4.
        let (first, done) = rows.next(&favor(17));
        assert!(!done);
        assert_eq!(first[..4], [17; 4]);
        assert!(first[4..].iter().all(|&code| code == PAD));
        let (second, _) = rows.next(&favor(18));
        assert_eq!(second[..5], [18; 5]);
        for code in 19..25 {
            assert!(!rows.next(&favor(code)).1);
        }
        // Row 11 holds the end in every codebook: frame 2 is the first it
        // leaves out, and ten rows later the speech is done.
        let (ended, done) = rows.next(&favor(END));
        assert_eq!(ended, [END; CODEBOOKS]);
        assert!(!done);
        for _ in 0..9 {
            assert!(!rows.next(&favor(30)).1);
        }
        assert!(rows.next(&favor(30)).1);
        assert_eq!(rows.written().len(), 19);
        let frames = rows.frames();
        assert_eq!(frames.len(), 2 * CODEBOOKS);
        // Frame 0 is the silence's first codebooks and what the rows after
        // wrote: codebook c from row c.
        assert_eq!(frames[..3], [1918, 746, 3544]);
        assert_eq!(frames[3..CODEBOOKS], [17, 18, 19, 20, 21, 22, 23]);
        // Frame 1 takes codebook c from row 1 + c.
        let second = [1918, 746, 17, 18, 19, 20, 21, 22, 23, 24];
        assert_eq!(frames[CODEBOOKS..], second);
    }
}
