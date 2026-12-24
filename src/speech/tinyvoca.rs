//! tiny-voca: a voice of 4.5 million parameters. Like Kokoro, it writes
//! nothing token by token. Its "tts" template turns English into phonemes,
//! a small encoder reads those of a sentence at once, and the synthesizer
//! of its mmproj file makes the whole sentence of the encoder's states
//! (`media/synth/tinyvoca.rs`).
//!
//! The template is a port of dizione, tiny-voca's own reader of English. It
//! splits the text into sentences and ends each with `<eos>`. Phonemes are
//! parted by spaces, and a mark before a vowel says that it is stressed.
//! Words that its dictionaries do not have go to a small network in the
//! mmproj file.
//!
//! A sentence that is too long for the encoder, or that would last longer
//! than 32 seconds, is cut after its commas, or else in two between words,
//! as the model's own code cuts it (`speak_text` in `infer.py`). llama.cpp
//! cuts it for the encoder only, and gives up where it lasts too long. The
//! whole text is made quieter where its loudest sample would clip.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{Codes, Options, Reporter, Spoken, TtsTemplate};
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::Projector;
use crate::media::synth::{Mt19937, TinyVoca as Synth, tinyvoca::MAX_FRAMES};
use crate::model::{Embedder, Input, Model, Pooling};

/// The marks that end a sentence, and those that a long one is cut after,
/// as it is after the long dash, written as its code point.
const ENDS: [&str; 4] = [".", "!", "?", "…"];
const MARKS: [&str; 3] = [",", ";", ":"];
const DASH: &str = "\u{2014}";

/// The loudest sample of what it says.
const PEAK: f32 = 0.99;

/// The slowest and the fastest pace that its code takes.
const SPEEDS: std::ops::RangeInclusive<f32> = 0.25..=4.0;

/// The marks of a stressed vowel, primary and secondary.
const STRESSES: [char; 2] = ['ˈ', 'ˌ'];

/// A phoneme's token, and its stress: 1 for primary, 2 for secondary.
type Phone = (u32, u8);

/// tiny-voca's text model and its synthesizer.
#[derive(Clone)]
pub(super) struct TinyVoca {
    synth: Arc<Synth>,
    /// The reader of English. Without one, the text is phonemes.
    template: Option<Arc<TtsTemplate>>,
    /// The encoder, which reads the rows of a sentence at once.
    reader: Arc<Mutex<Embedder>>,
    symbols: Arc<Symbols>,
    /// The most tokens of a sentence.
    longest: usize,
    /// The voice it speaks in, by its name, and its pace.
    voice: String,
    speed: f32,
}

impl TinyVoca {
    /// tiny-voca's loop for `model`, which must be its text model.
    pub(super) fn new(model: &Arc<Model>, synth: Synth) -> Result<TinyVoca> {
        let config = model.config();
        let tokenizer = model.tokenizer();
        if config.arch != "tiny-voca"
            || config.n_embd != synth.inputs()
            || tokenizer.n_tokens() != synth.vocab()
        {
            return Err(Error::invalid(
                "tiny-voca's synthesizer needs tiny-voca's text model, whose states it reads",
            ));
        }
        let texts = (0..tokenizer.n_tokens() as u32)
            .map(|token| String::from_utf8_lossy(tokenizer.token_text(token)).into_owned());
        let symbols = Symbols::new(texts, |token| synth.is_sound(token))?;
        let template = TtsTemplate::of(model.gguf(), "<bos>", "<eos>")?;
        let voice = synth.voices().first().cloned().unwrap_or_default();
        let reader = Embedder::with_pooling(Arc::clone(model), 0, Pooling::Each)?;
        Ok(TinyVoca {
            template: template.map(Arc::new),
            reader: Arc::new(Mutex::new(reader)),
            longest: config.n_ctx_train.max(4),
            symbols: Arc::new(symbols),
            synth: synth.into(),
            voice,
            speed: 1.0,
        })
    }

    /// The samples of speech for each frame.
    pub(super) fn samples_per_token(&self) -> usize {
        self.synth.samples_per_frame()
    }

    /// The voices of the file, the default one first.
    pub(super) fn voices(&self) -> Vec<String> {
        self.synth.voices().to_vec()
    }

    /// Speaks from now on in the file's voice `name`, in any case.
    pub(super) fn set_voice(&mut self, name: &str) -> Result<()> {
        let voices = self.synth.voices();
        let found = voices.iter().find(|voice| voice.eq_ignore_ascii_case(name));
        self.voice = found.cloned().ok_or_else(|| {
            Error::invalid(format!(
                "this model has no voice '{name}': it has {}",
                voices.join(", ")
            ))
        })?;
        Ok(())
    }

    /// Speaks at `speed` from now on, 1 for the voice's own pace.
    pub(super) fn set_speed(&mut self, speed: f32) -> Result<()> {
        if !SPEEDS.contains(&speed) {
            return Err(Error::invalid(format!(
                "tiny-voca speaks at a speed from {} to {}",
                SPEEDS.start(),
                SPEEDS.end()
            )));
        }
        self.speed = speed;
        Ok(())
    }

    /// The phonemes of `text` as the template writes them, or the text
    /// itself where the model has no template.
    pub(super) fn phonemes(&self, text: &str) -> Result<String> {
        let Some(template) = &self.template else {
            return Ok(text.to_string());
        };
        let sounds = |word: &str| self.synth.sounds(word);
        let prompt = template.render(text, "", &self.voice, Some(&sounds))?;
        Ok(prompt.as_str().to_string())
    }

    /// Speaks `text` in its voice. The seed of `options` draws the noise of
    /// its breath. `report` is told how many sentences are spoken after each,
    /// and says when to stop.
    pub(super) fn say(
        &self,
        projector: &Projector,
        text: &str,
        options: &Options,
        report: &mut Reporter<'_>,
    ) -> Result<Spoken> {
        let start = Instant::now();
        let phonemes = match options.raw {
            true => text.to_string(),
            false => self.phonemes(text)?,
        };
        // What is still to say, the next sentence last.
        let mut left = self.symbols.sentences(&phonemes);
        if left.is_empty() {
            return Err(Error::invalid(
                "there is nothing to say: tiny-voca only reads English",
            ));
        }
        left.reverse();
        let codes = left.iter().rev().flatten().map(|&(token, _)| token);
        let codes: Vec<u32> = codes.collect();
        let voice = self.synth.voice(projector, &self.voice)?;
        let prompt_time = start.elapsed();

        let start = Instant::now();
        let mut rng = Mt19937::new(options.sampler.seed as u32);
        let (mut samples, mut finish) = (Vec::new(), Finish::End);
        let mut said = 0;
        let mut reader = self.reader.lock().unwrap_or_else(|p| p.into_inner());
        while let Some(sentence) = left.pop() {
            let mut tokens = Vec::with_capacity(sentence.len() + 2);
            tokens.push((self.symbols.start, 0));
            tokens.extend_from_slice(&sentence);
            tokens.push((self.symbols.end, 0));
            let mut wave = None;
            if tokens.len() <= self.longest {
                let rows = self.synth.rows(projector, &tokens, &voice);
                let states = reader.embed_input(Input::Embeddings(&rows))?;
                let frames = self.synth.frames(projector, &tokens, &states, self.speed);
                if frames.iter().sum::<usize>() <= MAX_FRAMES {
                    let synth = &self.synth;
                    let made = synth.wave(projector, &tokens, &states, &frames, &voice, &mut rng);
                    wave = Some(made?);
                }
            }
            let Some(wave) = wave else {
                let parts = self.symbols.shorter(&sentence);
                if parts.is_empty() {
                    return Err(Error::invalid("a word of the text is too long to say"));
                }
                left.extend(parts.into_iter().rev());
                continue;
            };
            samples.extend_from_slice(&wave);
            said += 1;
            // The loudest of the whole text decides how loud it is, so none
            // of it can be heard before the end.
            if !report.tell(said, &[]) {
                finish = Finish::Canceled;
                break;
            }
        }
        let loudest = samples.iter().fold(0.0f32, |most, v| most.max(v.abs()));
        if loudest > PEAK {
            let gain = PEAK / loudest;
            samples.iter_mut().for_each(|sample| *sample *= gain);
        }
        Ok(Spoken {
            samples,
            rate: self.synth.rate(),
            channels: 1,
            score: None,
            written: Codes {
                prompt_tokens: codes.len(),
                codes,
                reused_tokens: 0,
                generated_tokens: 0,
                prompt_time,
                generate_time: Duration::ZERO,
                finish,
            },
            wave_time: start.elapsed(),
        })
    }
}

/// The phonemes and marks of the text model, and its sentences of them.
struct Symbols {
    /// Their texts with their tokens, sorted.
    tokens: Vec<(String, u32)>,
    /// Whether each token is a sound, by its number.
    sounds: Vec<bool>,
    /// The tokens around a sentence, the one between words, that of a symbol
    /// the model does not know, and the full stop.
    start: u32,
    end: u32,
    space: u32,
    unknown: u32,
    stop: u32,
}

impl Symbols {
    /// The symbols with `texts`, in the order of their tokens. `is_sound`
    /// tells phonemes from pauses and marks.
    fn new(texts: impl Iterator<Item = String>, is_sound: impl Fn(u32) -> bool) -> Result<Symbols> {
        let mut tokens: Vec<(String, u32)> = texts.zip(0..).collect();
        let sounds = tokens.iter().map(|&(_, token)| is_sound(token)).collect();
        tokens.sort();
        let find = |text: &str| {
            token_of(&tokens, text)
                .ok_or_else(|| Error::invalid(format!("tiny-voca's text model has no {text}")))
        };
        Ok(Symbols {
            start: find("<bos>")?,
            end: find("<eos>")?,
            space: find("<sp>")?,
            unknown: find("<unk>")?,
            stop: find(".")?,
            sounds,
            tokens,
        })
    }

    /// Whether `token` is one of the symbols `texts`.
    fn is_any(&self, token: u32, texts: &[&str]) -> bool {
        let is = |text: &&str| token_of(&self.tokens, text) == Some(token);
        texts.iter().any(is)
    }

    /// Whether anything of a sentence can be heard.
    fn is_heard(&self, sentence: &[Phone]) -> bool {
        let sound = |&(token, _): &Phone| self.sounds[token as usize];
        sentence.iter().any(sound)
    }

    /// The sentences of `phonemes`, without the tokens around them, and
    /// without those that have no sound. Where the phonemes say themselves
    /// where a sentence ends, by `<eos>`, that is taken. Others end at each
    /// mark, and get a full stop where they have none: the model breaks off
    /// its last word without one.
    fn sentences(&self, phonemes: &str) -> Vec<Vec<Phone>> {
        let marked = phonemes.split_whitespace().any(|symbol| symbol == "<eos>");
        let mut sentences = vec![Vec::new()];
        for symbol in phonemes.split_whitespace() {
            let (symbol, stress) = match symbol.strip_prefix(STRESSES) {
                Some(rest) if symbol.starts_with(STRESSES[0]) => (rest, 1),
                Some(rest) => (rest, 2),
                None => (symbol, 0),
            };
            if matches!(symbol, "<bos>" | "<pad>") {
                continue;
            }
            let token = token_of(&self.tokens, symbol).unwrap_or(self.unknown);
            if token != self.end {
                let sentence = sentences.last_mut().expect("there is always one");
                sentence.push((token, stress));
            }
            if token == self.end || !marked && self.is_any(token, &ENDS) {
                sentences.push(Vec::new());
            }
        }
        for sentence in &mut sentences {
            self.trim(sentence);
            let ended = sentence
                .last()
                .is_some_and(|&(token, _)| self.is_any(token, &ENDS) || self.is_any(token, &MARKS));
            if !marked && !ended {
                sentence.push((self.stop, 0));
            }
        }
        sentences.retain(|sentence| self.is_heard(sentence));
        sentences
    }

    /// Takes the spaces off both ends of a sentence.
    fn trim(&self, sentence: &mut Vec<Phone>) {
        let space = |&(token, _): &Phone| token == self.space;
        while sentence.last().is_some_and(space) {
            sentence.pop();
        }
        let blank = sentence.iter().take_while(|phone| space(phone)).count();
        sentence.drain(..blank);
    }

    /// `sentence` in smaller parts: cut after its commas and the like, or
    /// else in two between words. None for a single word.
    fn shorter(&self, sentence: &[Phone]) -> Vec<Vec<Phone>> {
        let pause = |phone: &Phone| self.is_any(phone.0, &MARKS) || self.is_any(phone.0, &[DASH]);
        let mut parts: Vec<Vec<Phone>> = sentence
            .split_inclusive(pause)
            .map(<[Phone]>::to_vec)
            .collect();
        parts.iter_mut().for_each(|part| self.trim(part));
        parts.retain(|part| self.is_heard(part));
        if parts.len() > 1 {
            return parts;
        }
        let words: Vec<&[Phone]> = sentence.split(|&(token, _)| token == self.space).collect();
        if words.len() < 2 {
            return Vec::new();
        }
        let (first, second) = words.split_at(words.len().div_ceil(2));
        [first, second]
            .iter()
            .map(|words| words.join(&(self.space, 0)))
            .collect()
    }
}

/// The token of `text` among `symbols`, which are sorted.
fn token_of(symbols: &[(String, u32)], text: &str) -> Option<u32> {
    let at = symbols.binary_search_by(|(symbol, _)| symbol.as_str().cmp(text));
    at.ok().map(|at| symbols[at].1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Symbols enough for a few sentences: marks first, then sounds.
    fn symbols() -> Symbols {
        let texts = [
            "<pad>", "<bos>", "<eos>", "<sp>", "<unk>", ",", ".", "?", DASH, "h", "aɪ", "k", "oʊ",
        ];
        Symbols::new(texts.iter().map(ToString::to_string), |token| token > 8).unwrap()
    }

    /// The texts of `sentences`, with their stress as a digit.
    fn written(symbols: &Symbols, sentences: &[Vec<Phone>]) -> Vec<String> {
        let text = |token: u32| {
            let found = symbols.tokens.iter().find(|(_, other)| *other == token);
            found.unwrap().0.clone()
        };
        let phone = |&(token, stress): &Phone| match stress {
            0 => text(token),
            _ => format!("{}{stress}", text(token)),
        };
        let sentence = |phones: &Vec<Phone>| phones.iter().map(phone).collect::<Vec<_>>();
        sentences.iter().map(|it| sentence(it).join(" ")).collect()
    }

    #[test]
    fn sentences_end_where_the_template_says() {
        let symbols = symbols();
        let read = |text: &str| written(&symbols, &symbols.sentences(text));
        // Marks inside a sentence do not end it, and none is added.
        let text = "<bos> h ˈaɪ . <sp> k ˌoʊ <eos> <sp> h aɪ ? <eos> <sp> . <eos>";
        assert_eq!(read(text), ["h aɪ1 . <sp> k oʊ2", "h aɪ ?"]);
        // Phonemes without ends are cut at marks, and end with one.
        assert_eq!(read("h aɪ . <sp> k oʊ"), ["h aɪ .", "k oʊ ."]);
        assert_eq!(read("k oʊ , <sp>"), ["k oʊ ,"]);
        // A symbol of no phoneme is kept as unknown, but is not heard.
        assert_eq!(read("h x aɪ ."), ["h <unk> aɪ ."]);
        assert!(read("x . <sp> ,").is_empty());
        assert!(read("").is_empty());
    }

    #[test]
    fn long_sentences_are_cut_at_commas_and_then_in_two() {
        let symbols = symbols();
        let cut = |text: &str| {
            let sentence = &symbols.sentences(text)[0];
            written(&symbols, &symbols.shorter(sentence))
        };
        let text = format!("h ˈaɪ , <sp> k oʊ <sp> h aɪ <sp> {DASH} <sp> k oʊ . <eos>");
        let dashed = format!("k oʊ <sp> h aɪ <sp> {DASH}");
        assert_eq!(cut(&text), ["h aɪ1 ,", dashed.as_str(), "k oʊ ."]);
        assert_eq!(
            cut("h aɪ <sp> k ˈoʊ <sp> h aɪ . <eos>"),
            ["h aɪ <sp> k oʊ1", "h aɪ ."]
        );
        assert!(cut("h aɪ k oʊ h aɪ . <eos>").is_empty());
    }

    #[test]
    fn a_vocabulary_without_the_marks_is_refused() {
        let texts = ["<bos>", "<eos>", "<sp>", "<unk>", "h"].map(str::to_string);
        assert!(Symbols::new(texts.into_iter(), |_| true).is_err());
    }
}
