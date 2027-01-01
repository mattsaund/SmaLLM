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
//!
//! Who speaks is chosen the same way for all of them, before anything is
//! said: a voice of the file by its name ([`Voice::set_voice`]), or that of
//! a recording ([`Voice::clone_voice`]). So are the language and the pace. A
//! family refuses what it cannot change.

use std::sync::Arc;
use std::time::Duration;

use super::chatterbox::Chatterbox;
use super::drama3::Drama3;
use super::fish::Fish;
use super::kokoro::Kokoro;
use super::lfm3::Lfm3;
use super::music3::Music3;
use super::pocket::Pocket;
use super::qwen3tts::Qwen3Tts;
use super::reply::{self, Form, Reply};
use super::reverb::Reverb;
use super::soprano::Soprano;
use super::tinyvoca::TinyVoca;
use super::voxcpm2::VoxCpm2;
use super::yue2::Yue2;
use super::zonos3::Zonos3;
use super::{Options, Progress, Reporter, Spoken};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::generate::{self, Piece};
use crate::media::synth::Synth;
use crate::media::{Attachment, Projector};
use crate::model::{Model, Prompt, Session};

/// The most steps that a synthesizer may take, as in llama.cpp. VoxCPM2's
/// takes 32 at most.
const MOST_STEPS: usize = 1024;

/// The loop of each family, boxed so that each variant is small.
#[derive(Clone)]
enum Family {
    Soprano(Box<Soprano>),
    Lfm3(Box<Lfm3>),
    Pocket(Box<Pocket>),
    Zonos3(Box<Zonos3>),
    Qwen3Tts(Box<Qwen3Tts>),
    Fish(Box<Fish>),
    Drama3(Box<Drama3>),
    VoxCpm2(Box<VoxCpm2>),
    Kokoro(Box<Kokoro>),
    TinyVoca(Box<TinyVoca>),
    Chatterbox(Box<Chatterbox>),
    Yue2(Box<Yue2>),
    Music3(Box<Music3>),
    Reverb(Box<Reverb>),
}

/// A language model and the synthesizer it speaks through. A clone shares
/// both, and can speak as someone else, in another language and at another
/// pace.
#[derive(Clone)]
pub struct Voice {
    model: Arc<Model>,
    projector: Arc<Projector>,
    family: Family,
    /// The kind of the synthesizer, by llama.cpp's name.
    kind: &'static str,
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
        let (kind, rate, channels) = (synth.kind(), synth.rate(), synth.channels());
        let family = match synth {
            Synth::Soprano(vocos) => Family::Soprano(Box::new(Soprano::new(&model, *vocos)?)),
            Synth::Lfm3 { depth, codec } => {
                Family::Lfm3(Box::new(Lfm3::new(&model, *depth, *codec)?))
            }
            Synth::PocketTts(synth) => {
                Family::Pocket(Box::new(Pocket::new(&model, &projector, synth)?))
            }
            Synth::Zonos3(synth) => Family::Zonos3(Box::new(Zonos3::new(&model, *synth)?)),
            Synth::Qwen3Tts(synth) => Family::Qwen3Tts(Box::new(Qwen3Tts::new(&model, synth)?)),
            Synth::FishS2(synth) => Family::Fish(Box::new(Fish::new(&model, synth)?)),
            Synth::Drama3(synth) => Family::Drama3(Box::new(Drama3::new(&model, synth)?)),
            Synth::VoxCpm2(synth) => Family::VoxCpm2(Box::new(VoxCpm2::new(&model, synth)?)),
            Synth::Kokoro(synth) => Family::Kokoro(Box::new(Kokoro::new(&model, *synth)?)),
            Synth::TinyVoca(synth) => Family::TinyVoca(Box::new(TinyVoca::new(&model, *synth)?)),
            Synth::Chatterbox(synth) => {
                Family::Chatterbox(Box::new(Chatterbox::new(&model, synth)?))
            }
            Synth::Yue2(synth) => Family::Yue2(Box::new(Yue2::new(&model, &projector, synth)?)),
            Synth::Music3(synth) => Family::Music3(Box::new(Music3::new(&model, synth)?)),
            Synth::Reverb(synth) => {
                Family::Reverb(Box::new(Reverb::new(&model, &projector, *synth)?))
            }
            Synth::Moshi(_) => {
                return Err(Error::unsupported(
                    "speech from a text with Moshi's synthesizer: Moshi answers a stream of \
                     sound as it hears it",
                ));
            }
        };
        Ok(Voice {
            model,
            projector,
            family,
            kind,
            rate,
            channels,
        })
    }

    /// The language model.
    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// The file of its synthesizer.
    pub fn projector(&self) -> &Arc<Projector> {
        &self.projector
    }

    /// The kind of its synthesizer, by llama.cpp's name.
    pub fn kind(&self) -> &'static str {
        self.kind
    }

    /// How the model chooses its tokens and how many it may write, as its
    /// own code has it.
    pub fn options(&self) -> Options {
        match &self.family {
            Family::Soprano(_) => Soprano::options(),
            Family::Lfm3(lfm3) => lfm3.options(),
            Family::Pocket(_) => Pocket::options(),
            Family::Zonos3(_) => Zonos3::options(),
            Family::Qwen3Tts(_) => Qwen3Tts::options(),
            Family::Fish(_) => Fish::options(),
            Family::Drama3(_) => Drama3::options(),
            Family::VoxCpm2(_) => VoxCpm2::options(),
            Family::Kokoro(_) | Family::TinyVoca(_) => Options::default(),
            Family::Chatterbox(_) => Chatterbox::options(),
            Family::Yue2(_) => Yue2::options(),
            Family::Music3(_) => Music3::options(),
            Family::Reverb(_) => Reverb::options(),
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
            Family::Zonos3(zonos3) => zonos3.samples_per_token(),
            Family::Qwen3Tts(qwen) => qwen.samples_per_token(),
            Family::Fish(fish) => fish.samples_per_token(),
            Family::Drama3(drama3) => drama3.samples_per_token(),
            Family::VoxCpm2(voxcpm2) => voxcpm2.samples_per_token(),
            Family::Kokoro(kokoro) => kokoro.samples_per_token(),
            Family::TinyVoca(voca) => voca.samples_per_token(),
            Family::Chatterbox(chatterbox) => chatterbox.samples_per_token(),
            Family::Yue2(yue2) => yue2.samples_per_token(),
            Family::Music3(music3) => music3.samples_per_token(),
            Family::Reverb(reverb) => reverb.samples_per_token(),
        };
        samples as f64 / f64::from(self.rate.max(1))
    }

    /// The names of the voices that the synthesizer's file has, the default
    /// one first. Empty where it names none.
    pub fn voices(&self) -> Vec<String> {
        match &self.family {
            Family::Pocket(pocket) => pocket.voices(),
            Family::Zonos3(zonos3) => zonos3.voices(),
            Family::Kokoro(kokoro) => kokoro.voices(),
            Family::TinyVoca(voca) => voca.voices(),
            Family::Chatterbox(chatterbox) => chatterbox.voices(),
            Family::Yue2(yue2) => yue2.voices(),
            Family::Reverb(reverb) => reverb.voices(),
            _ => Vec::new(),
        }
    }

    /// Speaks from now on in the voice `name`, one of [`voices`](Self::voices).
    /// The case of its letters does not matter. LFM3-Omni has no voices in its
    /// file, but reads a text as `female` or `male`.
    pub fn set_voice(&mut self, name: &str) -> Result<()> {
        match &mut self.family {
            Family::Pocket(pocket) => pocket.set_voice(name),
            Family::Zonos3(zonos3) => zonos3.set_voice(name),
            Family::Kokoro(kokoro) => kokoro.set_voice(name),
            Family::TinyVoca(voca) => voca.set_voice(name),
            Family::Chatterbox(chatterbox) => chatterbox.set_voice(name),
            Family::Yue2(yue2) => yue2.set_voice(name),
            Family::Lfm3(lfm3) => lfm3.set_voice(name),
            Family::Reverb(reverb) => reverb.set_voice(&self.projector, name),
            Family::Qwen3Tts(_) | Family::VoxCpm2(_) => {
                Err(self.refuse("a voice by its name: give it a recording of the voice instead"))
            }
            _ => Err(self.refuse("another voice than its own")),
        }
    }

    /// Speaks from now on in the voice of `sound`, a recording of someone
    /// speaking, where the file has an encoder that reads voices.
    pub fn clone_voice(&mut self, sound: &Sound) -> Result<()> {
        self.clone_voice_saying(sound, "")
    }

    /// [`clone_voice`](Self::clone_voice) of someone who says the words
    /// `said`, which Fish S2 Pro, Drama 3 and Qwen3-TTS read beside the sound.
    /// They speak closer to the voice when they know them, and Reverb does not
    /// speak without. The others are for the sound alone, and refuse words.
    pub fn clone_voice_saying(&mut self, sound: &Sound, said: &str) -> Result<()> {
        if sound.samples.is_empty() {
            return Err(Error::invalid("the recording of the voice has no sound"));
        }
        let reads_words = matches!(
            self.family,
            Family::Fish(_) | Family::Drama3(_) | Family::Qwen3Tts(_) | Family::Reverb(_)
        );
        if !said.trim().is_empty() && !reads_words {
            return Err(self.refuse("the words of a recording"));
        }
        match &mut self.family {
            Family::Pocket(pocket) => pocket.clone_voice(&self.projector, sound),
            Family::Zonos3(zonos3) => zonos3.clone_voice(&self.projector, sound),
            Family::Qwen3Tts(qwen) => qwen.clone_voice(&self.model, &self.projector, sound, said),
            Family::VoxCpm2(voxcpm2) => voxcpm2.clone_voice(&self.projector, sound),
            Family::Chatterbox(chatterbox) => chatterbox.clone_voice(&self.projector, sound),
            Family::Fish(fish) => fish.clone_voice(&self.model, &self.projector, sound, said),
            Family::Drama3(drama3) => drama3.clone_voice(&self.projector, sound, said),
            Family::Reverb(reverb) => reverb.clone_voice(&self.projector, sound, said),
            _ => Err(self.refuse("the voice of a recording")),
        }
    }

    /// Reads the text in `language` from now on, by a code such as `en` or
    /// `pt-br`, where the model speaks several and does not tell them apart
    /// by itself.
    pub fn set_language(&mut self, language: &str) -> Result<()> {
        match &mut self.family {
            Family::Zonos3(zonos3) => zonos3.set_language(language),
            Family::Kokoro(kokoro) => kokoro.set_language(language),
            Family::Qwen3Tts(qwen) => return qwen.set_language(&self.model, language),
            Family::Lfm3(lfm3) => return lfm3.set_language(language),
            Family::Reverb(reverb) => return reverb.set_language(language),
            _ => return Err(self.refuse("a choice of language")),
        }
        Ok(())
    }

    /// Speaks `speed` times as fast as the voice does by itself from now on.
    pub fn set_speed(&mut self, speed: f32) -> Result<()> {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(Error::invalid("the speed of speech must be above zero"));
        }
        match &mut self.family {
            Family::Kokoro(kokoro) => kokoro.set_speed(speed),
            Family::TinyVoca(voca) => return voca.set_speed(speed),
            Family::Zonos3(zonos3) => return zonos3.set_speed(&self.model, speed),
            Family::Reverb(reverb) => reverb.set_speed(speed),
            _ if speed == 1.0 => {}
            _ => return Err(self.refuse("another speed than its own")),
        }
        Ok(())
    }

    /// Speaks as loud as `loudness` from now on, in LUFS below full scale such
    /// as -23, or as loud as the voice does by itself for 0. ZONOS3 has a
    /// choice.
    pub fn set_loudness(&mut self, loudness: f32) -> Result<()> {
        if !loudness.is_finite() || loudness > 0.0 {
            return Err(Error::invalid(
                "the loudness of speech is in LUFS, below zero",
            ));
        }
        match &mut self.family {
            Family::Zonos3(zonos3) => zonos3.set_loudness(&self.model, loudness),
            _ if loudness == 0.0 => Ok(()),
            _ => Err(self.refuse("another loudness than its own")),
        }
    }

    /// Refuses options that this voice has no use for, or that are out of
    /// range.
    fn check(&self, options: &Options) -> Result<()> {
        let takes = match self.family {
            Family::Yue2(_) | Family::Music3(_) | Family::VoxCpm2(_) => Takes::Both,
            Family::Reverb(_) => Takes::Steps,
            _ => Takes::Neither,
        };
        match check(options, takes)? {
            None => Ok(()),
            Some(what) => Err(self.refuse(what)),
        }
    }

    /// The refusal of something that only other families can change.
    fn refuse(&self, what: &str) -> Error {
        Error::unsupported(format!("{what}, with the synthesizer '{}'", self.kind))
    }

    /// The context that a session needs for what this voice says at once:
    /// zero for what a session has by itself, or as many tokens as its model
    /// was made for, which songs take.
    pub fn context(&self) -> usize {
        match self.family {
            Family::Yue2(_) | Family::Music3(_) => self.model.config().n_ctx_train,
            _ => 0,
        }
    }

    /// Whether it speaks in a [`Session`] of its model. The models of Kokoro
    /// and tiny-voca are encoders that read a text at once, and Reverb's reads
    /// both ways. They take none: [`say`](Self::say).
    pub fn needs_session(&self) -> bool {
        !matches!(
            self.family,
            Family::Kokoro(_) | Family::TinyVoca(_) | Family::Reverb(_)
        )
    }

    /// Speaks `text` in `session`, which must run this voice's model. It goes
    /// on from what the session holds of the prompt. `listen` is told how many
    /// tokens of speech there are after each, and hears the sound as it is
    /// made. Returning false stops there.
    pub fn speak(
        &self,
        session: &mut Session,
        text: &str,
        options: &Options,
        mut listen: impl FnMut(Progress<'_>) -> bool,
    ) -> Result<Spoken> {
        if !self.needs_session() {
            return self.say(text, options, listen);
        }
        if !Arc::ptr_eq(session.model(), &self.model) {
            return Err(Error::invalid("the session runs another model"));
        }
        self.check(options)?;
        let file = &self.projector;
        let mut report = Reporter::new(&mut listen);
        let spoken = match &self.family {
            Family::Soprano(it) => it.speak(session, file, text, options, &mut report),
            Family::Lfm3(it) => it.speak(session, file, text, options, &mut report),
            Family::Pocket(it) => it.speak(session, file, text, options, &mut report),
            Family::Zonos3(it) => it.speak(session, file, text, options, &mut report),
            Family::Qwen3Tts(it) => it.speak(session, file, text, options, &mut report),
            Family::Fish(it) => it.speak(session, file, text, options, &mut report),
            Family::Drama3(it) => it.speak(session, file, text, options, &mut report),
            Family::VoxCpm2(it) => it.speak(session, file, text, options, &mut report),
            Family::Chatterbox(it) => it.speak(session, file, text, options, &mut report),
            Family::Yue2(it) => it.speak(session, file, text, options, &mut report),
            Family::Music3(it) => it.speak(session, file, text, options, &mut report),
            Family::Kokoro(_) | Family::TinyVoca(_) | Family::Reverb(_) => {
                unreachable!("they need no session")
            }
        }?;
        report.end(&spoken.samples);
        Ok(spoken)
    }

    /// Whether the model takes part in a conversation, and does not only read
    /// texts aloud ([`reply`](Self::reply)). LFM3-Omni does.
    pub fn replies(&self) -> bool {
        matches!(&self.family, Family::Lfm3(lfm3) if lfm3.replies())
    }

    /// The system prompt of a conversation that is answered in the form of
    /// `form`: `system`, and what the model has to be told for that form, and
    /// for the language of [`set_language`](Self::set_language) if one was
    /// chosen. [`set_voice`](Self::set_voice) is for reading texts aloud. In a
    /// conversation LFM3-Omni speaks as itself.
    pub fn system_prompt(&self, system: &str, form: Form) -> String {
        match &self.family {
            Family::Lfm3(lfm3) => lfm3.system_prompt(system, form),
            _ => system.to_string(),
        }
    }

    /// Answers `prompt`, a conversation as
    /// [`chat_prompt`](crate::generate::chat_prompt) writes it, in the form of
    /// `form`. The text comes as [`run_prompt_with`] gives it, `options` and
    /// all, and between its pieces come those of the sound, at
    /// [`rate`](Self::rate). A token and a frame of speech, 80 ms of it, count
    /// the same for `options.max_tokens`. The codes of the speech are drawn as
    /// the synthesizer's file says, from the seed of the options.
    ///
    /// [`run_prompt_with`]: crate::generate::run_prompt_with
    pub fn reply(
        &self,
        session: &mut Session,
        prompt: &Prompt,
        form: Form,
        options: &generate::Options,
        mut on_piece: impl FnMut(Piece<'_>) -> bool,
    ) -> Result<Reply> {
        if !Arc::ptr_eq(session.model(), &self.model) {
            return Err(Error::invalid("the session runs another model"));
        }
        let orator = match &self.family {
            Family::Lfm3(lfm3) => lfm3.orator(&self.projector, form, options.sampler.seed),
            _ => None,
        };
        let orator = orator.ok_or_else(|| self.refuse("answers in a conversation"))?;
        orator.answer(session, prompt, options, &mut on_piece)
    }

    /// What of an answer was heard, if only the first `time` of its speech was:
    /// `said` ([`Reply::said`]) without what comes later. That is how an answer
    /// goes on in the conversation when someone stopped it, since most of it is
    /// made long before it is heard. `None` if its speech is not as long.
    pub fn heard(&self, said: &Attachment, time: Duration) -> Option<Attachment> {
        let frames = time.as_secs_f64() / self.seconds_per_token();
        reply::first_frames(said, (frames - 1e-6).ceil() as usize)
    }

    /// Speaks `text` without a session, for a voice that needs none. `listen`
    /// is told how many pieces of the text are spoken after each, and hears
    /// their sound. Returning false stops there.
    pub fn say(
        &self,
        text: &str,
        options: &Options,
        mut listen: impl FnMut(Progress<'_>) -> bool,
    ) -> Result<Spoken> {
        self.check(options)?;
        let mut report = Reporter::new(&mut listen);
        let spoken = match &self.family {
            Family::Kokoro(it) => it.say(&self.projector, text, options, &mut report),
            Family::TinyVoca(it) => it.say(&self.projector, text, options, &mut report),
            Family::Reverb(it) => it.say(&self.projector, text, options, &mut report),
            _ => Err(Error::invalid(format!(
                "the synthesizer '{}' speaks in a session of its model",
                self.kind
            ))),
        }?;
        report.end(&spoken.samples);
        Ok(spoken)
    }
}

/// Which of the settings [`steps`](Options::steps) and
/// [`guidance`](Options::guidance) a family takes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Takes {
    /// A flow takes both.
    Both,
    /// Reverb decides its codes in steps.
    Steps,
    Neither,
}

/// Checks the steps and the guidance in `options`, for a synthesizer that
/// `takes` them or not. What it gives is the one that this synthesizer cannot
/// change.
fn check(options: &Options, takes: Takes) -> Result<Option<&'static str>> {
    if options.steps > MOST_STEPS {
        return Err(Error::invalid(format!(
            "a synthesizer takes up to {MOST_STEPS} steps"
        )));
    }
    if !options.guidance.is_finite() || options.guidance < 0.0 {
        return Err(Error::invalid("the guidance must be above zero"));
    }
    Ok(match takes {
        Takes::Neither if options.steps > 0 => Some("another number of steps than its own"),
        Takes::Neither | Takes::Steps if options.guidance != 0.0 => {
            Some("another guidance than its own")
        }
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_some_take_steps_and_guidance() {
        let of = |steps: usize, guidance: f32| Options {
            steps,
            guidance,
            ..Soprano::options()
        };
        // Zeros stand for the synthesizer's own.
        assert_eq!(check(&of(0, 0.0), Takes::Neither).unwrap(), None);
        for options in [of(0, 0.0), of(1, 0.0), of(MOST_STEPS, 1.0), of(30, 1.7)] {
            assert_eq!(check(&options, Takes::Both).unwrap(), None);
        }
        for options in [of(8, 0.0), of(0, 1.0)] {
            assert!(check(&options, Takes::Neither).unwrap().is_some());
        }
        assert_eq!(check(&of(12, 0.0), Takes::Steps).unwrap(), None);
        assert!(check(&of(12, 1.5), Takes::Steps).unwrap().is_some());
        for options in [
            of(MOST_STEPS + 1, 0.0),
            of(0, -1.0),
            of(0, f32::NAN),
            of(0, f32::INFINITY),
        ] {
            assert!(check(&options, Takes::Both).is_err());
        }
    }
}
