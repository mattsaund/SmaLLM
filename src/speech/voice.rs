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
use super::soprano::Soprano;
use super::zonos3::{Speaker, Zonos3};
use super::{Options, Spoken};
use crate::error::{Error, Result};
use crate::media::Projector;
use crate::media::synth::Synth;
use crate::model::{Model, Session};

/// The loop of each family, boxed so that each variant is small.
enum Family {
    Soprano(Box<Soprano>),
    Lfm3(Box<Lfm3>),
    Zonos3(Box<Zonos3>),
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
            Synth::Lfm3 { depth, codec } => {
                Family::Lfm3(Box::new(Lfm3::new(&model, *depth, *codec)?))
            }
            Synth::Zonos3(synth) => Family::Zonos3(Box::new(Zonos3::new(&model, *synth)?)),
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
            Family::Zonos3(_) => "zonos3_gen",
        }
    }

    /// How the model chooses its tokens and how many it may write, as its
    /// own code has it.
    pub fn options(&self) -> Options {
        match &self.family {
            Family::Soprano(_) => Soprano::options(),
            Family::Lfm3(lfm3) => lfm3.options(),
            Family::Zonos3(_) => Zonos3::options(),
        }
    }

    /// The voices it can speak with, by name, the one it speaks with by
    /// default first. Empty for a model that has none to choose from.
    pub fn voices(&self) -> Vec<&str> {
        match &self.family {
            Family::Soprano(_) | Family::Lfm3(_) => Vec::new(),
            Family::Zonos3(zonos3) => zonos3.voices(),
        }
    }

    /// Speaks with the voice `name`, one of [`voices`](Self::voices), from
    /// now on. The case of the name does not matter.
    pub fn set_voice(&mut self, name: &str) -> Result<()> {
        match &mut self.family {
            Family::Soprano(_) | Family::Lfm3(_) => Err(no_voices()),
            Family::Zonos3(zonos3) => zonos3.set_speaker(Speaker::Voice(name.to_string())),
        }
    }

    /// Reads the text in `language` from now on, a code such as `en`, `fr`
    /// or `pt_br`, for a model whose template writes numbers and the like as
    /// words of a language (ZONOS3).
    pub fn set_language(&mut self, language: &str) -> Result<()> {
        match &mut self.family {
            Family::Soprano(_) | Family::Lfm3(_) => Err(Error::invalid(
                "this model's speech is not told a language here",
            )),
            Family::Zonos3(zonos3) => {
                zonos3.set_language(language);
                Ok(())
            }
        }
    }

    /// Speaks from now on with the voice of `samples`, a clip of one channel
    /// at `rate` samples a second, for a model whose mmproj file has an
    /// encoder of speakers (ZONOS3). It reads the clip's first minute.
    pub fn clone_voice(&mut self, samples: &[f32], rate: u32) -> Result<()> {
        match &mut self.family {
            Family::Soprano(_) | Family::Lfm3(_) => Err(no_voices()),
            Family::Zonos3(zonos3) => zonos3.clone_voice(&self.projector, samples, rate),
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
            Family::Zonos3(zonos3) => zonos3.samples_per_token(),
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
            Family::Zonos3(zonos3) => {
                zonos3.speak(session, &self.projector, text, options, on_token)
            }
        }
    }
}

/// The error of a model that speaks in one voice, or in the one its prompt
/// asks for.
fn no_voices() -> Error {
    Error::invalid("this model has no voices to choose from, nor an encoder of speakers")
}
