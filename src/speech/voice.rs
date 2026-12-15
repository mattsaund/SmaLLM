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
use super::voxcpm2::VoxCpm2;
use super::{Options, Spoken};
use crate::error::{Error, Result};
use crate::media::Projector;
use crate::media::synth::Synth;
use crate::model::{Model, Session};

/// The loop of each family, boxed so that each variant is small.
enum Family {
    Soprano(Box<Soprano>),
    Lfm3(Box<Lfm3>),
    VoxCpm2(Box<VoxCpm2>),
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
            Synth::VoxCpm2(synth) => Family::VoxCpm2(Box::new(VoxCpm2::new(&model, synth)?)),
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
            Family::VoxCpm2(_) => "voxcpm2_gen",
        }
    }

    /// How the model chooses its tokens and how many it may write, as its
    /// own code has it.
    pub fn options(&self) -> Options {
        match &self.family {
            Family::Soprano(_) => Soprano::options(),
            Family::Lfm3(lfm3) => lfm3.options(),
            Family::VoxCpm2(_) => VoxCpm2::options(),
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
            Family::VoxCpm2(voxcpm2) => voxcpm2.samples_per_token(),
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
        if options.voice.is_some() && !matches!(self.family, Family::VoxCpm2(_)) {
            return Err(Error::invalid(format!(
                "this model ({}) speaks in a voice of its own, and clones none",
                self.kind()
            )));
        }
        match &self.family {
            Family::Soprano(soprano) => {
                soprano.speak(session, &self.projector, text, options, on_token)
            }
            Family::Lfm3(lfm3) => lfm3.speak(session, &self.projector, text, options, on_token),
            Family::VoxCpm2(voxcpm2) => {
                voxcpm2.speak(session, &self.projector, text, options, on_token)
            }
        }
    }
}
