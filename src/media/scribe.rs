//! Writing down what someone says while they say it, with a model that
//! learned to.
//!
//! Two kinds of models did. Voxtral Realtime reads the sound and writes the
//! text at the same time, a row and a token every 80 milliseconds
//! (`voxtralrt.rs`). LFM3-Audio hears 0.96 seconds, writes what was said in
//! them, and hears the next (`lfm3a.rs`). Both encoders go on from what they
//! keep of the sound before, so nothing is encoded twice, and neither the
//! memory nor the work of a second grows with the length of the sound.
//!
//! Cohere Transcribe writes down up to 35 seconds after it heard them
//! (`cohereasr.rs`). It does not lag behind either if the sound has pauses.
//!
//! A [`Scribe`] takes the sound in pieces of any size and gives the text as it
//! comes. What the pieces were makes no difference to the text. The choice is
//! always the likeliest token.

use super::{Projector, cohereasr, lfm3a, voxtralrt};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::generate::{Flow, TextStream};
use crate::model::{Model, Session};

/// What comes after a piece of a sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Until {
    /// More of it, at any moment.
    More,
    /// A rest. All that was said is to be written now, as if silence followed,
    /// and more may come later.
    Pause,
    /// Nothing comes after it.
    End,
}

/// A model's way to write down, and what it keeps between two pieces.
pub(crate) trait Hand {
    /// Hears `samples` at 16 kHz and writes what they say, as far as `until`
    /// allows. False once the reader has had enough.
    fn go_on(&mut self, desk: &mut Desk<'_>, samples: &[f32], until: Until) -> Result<bool>;

    /// Tells the model which language comes, by its code, or that nobody knows
    /// if that is empty. False for one that cannot be told.
    fn set_language(&mut self, _model: &Model, _language: &str) -> Result<bool> {
        Ok(false)
    }
}

/// What a hand writes with, and who reads it.
pub(crate) struct Desk<'a> {
    pub model: &'a Model,
    pub projector: &'a Projector,
    pub session: &'a mut Session,
    paper: &'a mut Paper,
    reader: &'a mut dyn FnMut(&str) -> bool,
}

/// What was written.
struct Paper {
    text: TextStream<'static>,
    /// The tokens so far, and the rows of sound that were read for them.
    tokens: usize,
    rows: usize,
}

impl Desk<'_> {
    /// Counts `rows` of the sound as read.
    pub fn count(&mut self, rows: usize) {
        self.paper.rows += rows;
    }

    /// Writes the text of `token`, if it has any. False once the reader has
    /// had enough.
    pub fn write(&mut self, token: u32) -> bool {
        let mut bytes = Vec::new();
        self.model
            .tokenizer()
            .append_piece(token, false, &mut bytes);
        self.say(&bytes)
    }

    /// Writes `text`, which is what a token brought. False once the reader has
    /// had enough.
    pub fn say(&mut self, text: &[u8]) -> bool {
        self.paper.tokens += 1;
        text.is_empty() || self.paper.text.push(text, self.reader) != Flow::Cancel
    }

    /// Makes room for `count` more places in a full context. The first `keep`
    /// stay, and half of the others go, the oldest.
    pub fn make_room(&mut self, keep: usize, count: usize) {
        let (len, n_ctx) = (self.session.tokens().len(), self.session.n_ctx());
        if len + count > n_ctx {
            let keep = keep.min(len / 2);
            self.session.shift(keep, (len - keep).div_ceil(2));
        }
    }
}

/// Writes down what it hears while it hears it, in a context of its own.
pub struct Scribe<'a> {
    model: &'a Model,
    projector: &'a Projector,
    hand: Box<dyn Hand + Send + 'a>,
    paper: Paper,
    /// Whether it has heard anything, and whether it is done.
    begun: bool,
    over: bool,
}

impl<'a> Scribe<'a> {
    /// The samples a second of what it hears.
    pub const RATE: u32 = voxtralrt::SAMPLE_RATE;

    /// Whether `model` learned this, with the encoder of `projector`.
    pub fn knows(model: &Model, projector: &Projector) -> bool {
        match projector.sound_projector() {
            Some("voxtral_rt") => model.config().realtime_delay.is_some(),
            Some("lfm3a") => lfm3a::Hand::knows(model),
            Some("cohere_asr_v2") => model.attends_to_media(),
            _ => false,
        }
    }

    /// A scribe for one sound. An error if the model did not learn this.
    pub fn new(model: &'a Model, projector: &'a Projector) -> Result<Scribe<'a>> {
        let hand: Box<dyn Hand + Send> = match projector.sound_projector() {
            Some("voxtral_rt") => Box::new(voxtralrt::Hand::new(projector, model)?),
            Some("lfm3a") => Box::new(lfm3a::Hand::new(projector, model)?),
            Some("cohere_asr_v2") => Box::new(cohereasr::Hand::new(projector, model)?),
            _ => {
                let message = "this encoder's model does not write while it listens";
                return Err(Error::invalid(message));
            }
        };
        Ok(Scribe {
            model,
            projector,
            hand,
            paper: Paper {
                text: TextStream::new(&[], 0),
                tokens: 0,
                rows: 0,
            },
            begun: false,
            over: false,
        })
    }

    /// Tells the model the language of what comes, by its code such as `de`,
    /// or that nobody knows if that is empty. False for models that always find
    /// it out by themselves, which go on doing so. An error if the model did not
    /// learn this language.
    pub fn set_language(&mut self, language: &str) -> Result<bool> {
        self.hand.set_language(self.model, language)
    }

    /// Hears `samples`, at [`RATE`](Self::RATE), and gives `reader` the text
    /// they bring, whole characters of it. The text lags behind the sound by up
    /// to a second, or by up to 35 with Cohere Transcribe, unless `until` says
    /// that no more comes for now. `session` holds nothing the first time, and
    /// nobody else uses it until the end. False once it is over: at the end of
    /// the sound, or when `reader` has returned false.
    pub fn hear(
        &mut self,
        session: &mut Session,
        samples: &[f32],
        until: Until,
        reader: &mut dyn FnMut(&str) -> bool,
    ) -> Result<bool> {
        if self.over {
            return Err(Error::invalid("this sound was written down to its end"));
        }
        if !self.begun && !session.tokens().is_empty() {
            return Err(Error::invalid("a transcription starts a session"));
        }
        self.begun = true;
        let mut desk = Desk {
            model: self.model,
            projector: self.projector,
            session,
            paper: &mut self.paper,
            reader,
        };
        let goes_on = self.hand.go_on(&mut desk, samples, until)?;
        if until == Until::End {
            self.paper.text.finish(reader);
        }
        self.over = !goes_on || until == Until::End;
        Ok(!self.over)
    }

    /// Hears a whole recording of any rate, and gives `reader` its text as it
    /// is written, for as long as it returns true.
    pub fn write_down(
        &mut self,
        session: &mut Session,
        sound: &Sound,
        reader: &mut dyn FnMut(&str) -> bool,
    ) -> Result<()> {
        if sound.rate == 0 {
            return Err(Error::invalid("the sound has no rate"));
        }
        let resampled;
        let samples = match sound.rate == Self::RATE {
            true => &sound.samples,
            false => {
                resampled = sound.at_rate(Self::RATE);
                &resampled.samples
            }
        };
        self.hear(session, samples, Until::End, reader)?;
        Ok(())
    }

    /// The tokens it has written, those that are no text among them.
    pub fn tokens(&self) -> usize {
        self.paper.tokens
    }

    /// The rows of sound the model has read for them.
    pub fn rows(&self) -> usize {
        self.paper.rows
    }
}

/// The likeliest token of `logits` but for those of `never`, the first of the
/// likeliest.
pub(crate) fn likeliest(logits: &[f32], never: &[u32]) -> u32 {
    let (mut best, mut most) = (0, f32::NEG_INFINITY);
    for (token, &logit) in logits.iter().enumerate() {
        if logit > most && !never.contains(&(token as u32)) {
            (best, most) = (token as u32, logit);
        }
    }
    best
}

#[cfg(test)]
pub(super) mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::model::SessionConfig;

    /// What a scribe wrote.
    #[derive(Debug, PartialEq)]
    pub struct Written {
        /// The text after each sound.
        pub texts: Vec<String>,
        pub rows: usize,
        pub tokens: usize,
        /// The places of the context that are taken at the end.
        pub places: usize,
    }

    /// Has the scribe of `model` with this `hand` write down `sounds` in a
    /// context of `n_ctx`. They come in pieces of `piece` samples, with a pause
    /// between two of them.
    pub fn write(
        (model, projector): (&Arc<Model>, &Projector),
        hand: impl Hand + Send + 'static,
        sounds: &[&[f32]],
        piece: usize,
        n_ctx: usize,
    ) -> Written {
        let config = SessionConfig {
            n_ctx,
            threads: 2,
            ..SessionConfig::default()
        };
        let mut session = Session::new(Arc::clone(model), config).unwrap();
        let mut scribe = Scribe {
            hand: Box::new(hand),
            ..Scribe::new(model, projector).unwrap()
        };
        let mut texts = Vec::new();
        for (index, sound) in sounds.iter().enumerate() {
            let mut text = String::new();
            let mut reader = |new: &str| {
                text.push_str(new);
                true
            };
            let mut hear = |samples: &[f32], until| {
                let goes_on = scribe.hear(&mut session, samples, until, &mut reader);
                assert_eq!(goes_on.unwrap(), until != Until::End);
            };
            sound
                .chunks(piece)
                .for_each(|piece| hear(piece, Until::More));
            match index + 1 == sounds.len() {
                true => hear(&[], Until::End),
                false => hear(&[], Until::Pause),
            }
            texts.push(text);
        }
        // There is nothing after the end.
        let after = scribe.hear(&mut session, &[0.0], Until::More, &mut |_| true);
        assert!(after.is_err());
        Written {
            texts,
            rows: scribe.rows(),
            tokens: scribe.tokens(),
            places: session.tokens().len(),
        }
    }

    #[test]
    fn the_first_of_the_likeliest_is_chosen() {
        let logits = [0.5, 2.0, 7.0, 2.0, f32::NEG_INFINITY];
        assert_eq!(likeliest(&logits, &[]), 2);
        assert_eq!(likeliest(&logits, &[2]), 1);
        assert_eq!(likeliest(&logits, &[0, 1, 2, 3]), 0);
    }
}
