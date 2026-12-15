//! Speech through the synthesizer of an mmproj file: a language model that
//! writes tokens, and the synthesizer that makes their sound
//! ([`synth`](crate::media::synth)).
//!
//! Each family has a loop of its own, which runs the language model in a
//! session and its synthesizer together, as llama.cpp's
//! `mtmd-helper-gen.cpp` has one for each. [`Voice`] picks it by the kind of
//! the synthesizer, and checks that the model is the one it was made for.
//! A family that is added gets a variant of [`Family`] and a file beside
//! this one.

use std::sync::Arc;

use super::lfm3::Lfm3;
use super::pocket::Pocket;
use super::soprano::Soprano;
use super::{Options, Spoken};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::media::Projector;
use crate::media::synth::Synth;
use crate::model::{Model, Session};

/// The loop of each family, boxed so that each variant is small.
enum Family {
    Soprano(Box<Soprano>),
    Lfm3(Box<Lfm3>),
    Pocket(Box<Pocket>),
}

/// A language model and the synthesizer it speaks through.
pub struct Voice {
    model: Arc<Model>,
    projector: Arc<Projector>,
    family: Family,
    /// What the synthesizer makes: samples a second and channels.
    rate: u32,
    channels: u16,
}

impl Voice {
    /// The voice of `model` through the synthesizer of `projector`. An
    /// error if the file has none, if it is of a kind this engine does not
    /// run, or if it was made for another model.
    pub fn new(model: Arc<Model>, projector: Arc<Projector>) -> Result<Voice> {
        let synth = Synth::bind(&projector)?;
        let (rate, channels) = (synth.rate(), synth.channels());
        let family = match synth {
            Synth::Soprano(vocos) => Family::Soprano(Box::new(Soprano::new(&model, *vocos)?)),
            Synth::PocketTts(synth) => {
                Family::Pocket(Box::new(Pocket::new(&model, &projector, synth)?))
            }
            Synth::Moshi(_) => {
                return Err(Error::unsupported(
                    "speech from a text with Moshi's synthesizer: Moshi answers a stream of \
                     sound as it hears it",
                ));
            }
            Synth::Lfm3 { depth, codec } => {
                Family::Lfm3(Box::new(Lfm3::new(&model, *depth, *codec)?))
            }
        };
        Ok(Voice {
            model,
            projector,
            family,
            rate,
            channels,
        })
    }

    /// The language model.
    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// The kind of its synthesizer, by llama.cpp's name.
    pub fn kind(&self) -> &'static str {
        match self.family {
            Family::Soprano(_) => "soprano",
            Family::Lfm3(_) => "lfm3a_gen",
            Family::Pocket(_) => "pockettts_gen",
        }
    }

    /// How the model chooses its tokens and how many it may write, as its
    /// own code has it.
    pub fn options(&self) -> Options {
        match &self.family {
            Family::Soprano(_) => Soprano::options(),
            Family::Lfm3(lfm3) => lfm3.options(),
            Family::Pocket(_) => Pocket::options(),
        }
    }

    /// Samples a second of what it says, in each channel.
    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// The channels of what it says.
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// The seconds of speech that each token the model writes makes.
    pub fn seconds_per_token(&self) -> f64 {
        let samples = match &self.family {
            Family::Soprano(soprano) => soprano.samples_per_token(),
            Family::Lfm3(lfm3) => lfm3.samples_per_token(),
            Family::Pocket(pocket) => pocket.samples_per_token(),
        };
        samples as f64 / f64::from(self.rate.max(1))
    }

    /// Speaks `text` in `session`, which must run this voice's model. It goes
    /// on from what the session holds of the prompt. `on_token` is told how
    /// many tokens of speech there are after each, and returning false stops
    /// there.
    pub fn speak(
        &self,
        session: &mut Session,
        text: &str,
        options: &Options,
        on_token: impl FnMut(usize) -> bool,
    ) -> Result<Spoken> {
        if !Arc::ptr_eq(session.model(), &self.model) {
            return Err(Error::invalid("the session runs another model"));
        }
        match &self.family {
            Family::Soprano(soprano) => {
                soprano.speak(session, &self.projector, text, options, on_token)
            }
            Family::Lfm3(lfm3) => lfm3.speak(session, &self.projector, text, options, on_token),
            Family::Pocket(pocket) => {
                pocket.speak(session, &self.projector, text, options, on_token)
            }
        }
    }

    /// The names of the voices of the synthesizer's file, for those that
    /// have several of their own. Empty for others.
    pub fn voices(&self) -> Vec<String> {
        match &self.family {
            Family::Pocket(pocket) => pocket.voices(),
            Family::Soprano(_) | Family::Lfm3(_) => Vec::new(),
        }
    }

    /// Speaks from now on in the voice `name`, one of [`voices`](Self::voices).
    pub fn set_voice(&mut self, name: &str) -> Result<()> {
        match &mut self.family {
            Family::Pocket(pocket) => pocket.set_voice(name),
            Family::Soprano(_) | Family::Lfm3(_) => Err(self.own_voice()),
        }
    }

    /// Speaks from now on in the voice of `sound`, a recording of someone
    /// speaking, where the family clones voices from one: Pocket TTS reads
    /// it through the encoder of voices beside its synthesizer. An error
    /// for a family that speaks in its own voice.
    pub fn set_reference(&mut self, sound: &Sound) -> Result<()> {
        match &mut self.family {
            Family::Pocket(pocket) => pocket.set_reference(&self.projector, sound),
            Family::Soprano(_) | Family::Lfm3(_) => Err(self.own_voice()),
        }
    }

    /// The refusal of a voice to a family that has one of its own: Soprano's,
    /// or LFM3's, which its text names.
    fn own_voice(&self) -> Error {
        Error::unsupported(format!(
            "a voice to speak in, for the synthesizer '{}', which has its own",
            self.kind()
        ))
    }
}
