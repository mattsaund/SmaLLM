//! Which encoder of sounds a file has, and what a model reads in the place
//! of a sound. `vision.rs` is the same for images.
//!
//! The projector's name says which one it is. It is bound to the tensors of
//! the file when a sound comes. Where a graphics card may run its blocks, it
//! stays for the next sound, since they stay on the card with it. Otherwise it
//! goes again, as binding it takes little time and its tables of positions take
//! a few megabytes.

use std::sync::Arc;

use super::cohereasr::{self, CohereAsr};
use super::conformer::{self, Conformer};
use super::dots3a::{self, Dots3Audio};
use super::gemma4a::{self, Gemma4Audio};
use super::granite::{self, GraniteSpeech};
use super::lfm3a::{self, Lfm3Audio};
use super::mimoaudio::{self, MimoAudio};
use super::qwen3a::{self, Qwen3Audio};
use super::spark::{self, SparkAudio};
use super::synth::{MIMI_RATE, PocketVoice};
use super::transcribe::Transcribe;
use super::vibevoice::{self, VibeVoice};
use super::whisper::{self, Whisper};
use super::{Kind, Piece, Projector};
use crate::audio::mel::SAMPLE_RATE;
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::gpu::DeviceChoice;
use crate::model::{Layout, Media, hash_bytes};

/// The encoder of sounds of a file, bound to its tensors.
pub(super) enum Hearing {
    Whisper(Box<Whisper>),
    /// Qwen3-ASR's and Fish Realtime's.
    Qwen3(Box<Qwen3Audio>),
    Spark(Box<SparkAudio>),
    VibeVoice(Box<VibeVoice>),
    Nemotron(Box<Transcribe>),
    Mimo(Box<MimoAudio>),
    Pocket(Box<PocketVoice>),
    Dots3(Box<Dots3Audio>),
    /// Gemma 4's and Gemma 3n's.
    Gemma(Box<Gemma4Audio>),
    Granite(Box<GraniteSpeech>),
    /// LFM2-Audio's, Parakeet and D1-Omni's.
    Conformer(Box<Conformer>),
    Lfm3(Box<Lfm3Audio>),
    Cohere(Box<CohereAsr>),
}

impl Hearing {
    /// Binds the encoder of sounds of `projector`.
    fn bind(projector: &Projector) -> Result<Hearing> {
        let name = projector
            .sound_projector()
            .ok_or_else(|| Error::invalid("this file has no encoder of sounds"))?;
        Ok(match name {
            "qwen3a" | "fish_rt_a" => Hearing::Qwen3(Box::new(Qwen3Audio::bind(projector)?)),
            "muse-spark-audio" => Hearing::Spark(Box::new(SparkAudio::bind(projector)?)),
            "vibevoice_asr" => Hearing::VibeVoice(Box::new(VibeVoice::bind(projector)?)),
            "nemotron_transcribe" => Hearing::Nemotron(Box::new(Transcribe::bind(projector)?)),
            "mimo_audio" => Hearing::Mimo(Box::new(MimoAudio::bind(projector)?)),
            "pockettts_spkenc" => Hearing::Pocket(Box::new(PocketVoice::bind(projector)?)),
            "dots3note_a" => Hearing::Dots3(Box::new(Dots3Audio::bind(projector)?)),
            "gemma4a" | "gemma3na" => Hearing::Gemma(Box::new(Gemma4Audio::bind(projector)?)),
            "granite_speech" => Hearing::Granite(Box::new(GraniteSpeech::bind(projector)?)),
            "lfm2a" | "parakeet" | "d1omni_a" => {
                Hearing::Conformer(Box::new(Conformer::bind(projector)?))
            }
            "lfm3a" => Hearing::Lfm3(Box::new(Lfm3Audio::bind(projector)?)),
            "cohere_asr_v2" => Hearing::Cohere(Box::new(CohereAsr::bind(projector)?)),
            "voxtral_rt" => {
                return Err(Error::unsupported(
                    "sounds in a prompt for a model that transcribes as it hears",
                ));
            }
            // Moshi's ear makes rows that its loop adds to the text and to what
            // the model says, a frame at a time (`speech::Listener`), as
            // llama.cpp only lets its stream read them.
            "moshi" => {
                return Err(Error::unsupported(
                    "sounds in a prompt for Moshi, which hears as it speaks",
                ));
            }
            _ => Hearing::Whisper(Box::new(Whisper::bind(projector)?)),
        })
    }

    /// The rows of `samples`, as media with names made of `id`. Most encoders
    /// make one piece of the whole sound. The others cut it.
    fn encode(&self, projector: &Projector, samples: &[f32], id: u64) -> Result<Vec<Arc<Media>>> {
        let whole = match self {
            Hearing::Whisper(encoder) => return encoder.encode(projector, samples, id),
            Hearing::Qwen3(encoder) => return encoder.encode(projector, samples, id),
            Hearing::Dots3(encoder) => return encoder.encode(projector, samples, id),
            Hearing::Gemma(encoder) => return encoder.encode(projector, samples, id),
            Hearing::Cohere(encoder) => return encoder.encode(projector, samples, id),
            Hearing::Spark(encoder) => encoder.encode(projector, samples, id)?,
            Hearing::VibeVoice(encoder) => encoder.encode(projector, samples, id)?,
            Hearing::Nemotron(encoder) => encoder.encode(projector, samples, id)?,
            Hearing::Mimo(encoder) => encoder.encode(projector, samples, id)?,
            Hearing::Granite(encoder) => encoder.encode(projector, samples, id)?,
            Hearing::Conformer(encoder) => encoder.encode(projector, samples, id)?,
            Hearing::Lfm3(encoder) => encoder.encode(projector, samples, id)?,
            Hearing::Pocket(voice) => {
                let rows = voice.rows(projector, samples);
                Arc::new(Media::new(rows, voice.width(), Layout::Line, id)?)
            }
        };
        Ok(vec![whole])
    }
}

/// The name of the piece of a sound at `index`, where a sound named `id` is cut.
/// A conversation tells its pieces apart by their names.
pub(super) fn name_of_piece(id: u64, index: usize) -> u64 {
    id ^ (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

impl Projector {
    /// What the language model reads in the place of `sound`: rows of
    /// embeddings, for every 30 seconds with most encoders, between the text
    /// that the model expects around them. The sound is resampled to the
    /// encoder's rate first, 16 kHz but for Muse Spark's and VibeVoice-ASR's 24.
    pub fn hear(&self, sound: &Sound) -> Result<Vec<Piece>> {
        if sound.rate == 0 {
            return Err(Error::invalid("the sound has no rate"));
        }
        let rate = self.sound_rate();
        let resampled;
        let samples = match sound.rate == rate {
            true => &sound.samples,
            false => {
                resampled = sound.at_rate(rate);
                &resampled.samples
            }
        };
        if samples.is_empty() {
            return Err(Error::invalid("the sound has no samples"));
        }
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let id = hash_bytes(&bytes);
        let heard = self.with_hearing(|encoder| encoder.encode(self, samples, id))?;
        let (begin, end) = self.marks(Kind::Sound);
        // Each second of Fish Realtime's stands between marks of its own.
        let apart = self.sound_projector() == Some("fish_rt_a");
        let mut pieces = Vec::with_capacity(heard.len() + 2);
        if !begin.is_empty() {
            pieces.push(Piece::Markup(begin.to_string()));
        }
        for (index, media) in heard.into_iter().enumerate() {
            if apart && index > 0 {
                pieces.push(Piece::Markup(format!("{end}{begin}")));
            }
            pieces.push(Piece::Media(media));
        }
        if !end.is_empty() {
            pieces.push(Piece::Markup(end.to_string()));
        }
        Ok(pieces)
    }

    /// Has `run` use the encoder of sounds.
    fn with_hearing<T>(&self, run: impl FnOnce(&Hearing) -> Result<T>) -> Result<T> {
        if let Some(kept) = self.hearing.get() {
            return run(kept);
        }
        let bound = Hearing::bind(self)?;
        match self.device().0 {
            DeviceChoice::Cpu => run(&bound),
            _ => run(self.hearing.get_or_init(|| bound)),
        }
    }

    /// How many rows of media [`hear`](Self::hear) makes of `sound`,
    /// without making them, so that a sound too long for a context is
    /// refused before the work.
    pub fn heard_rows(&self, sound: &Sound) -> Result<usize> {
        if sound.rate == 0 {
            return Err(Error::invalid("the sound has no rate"));
        }
        // As many samples as the resampled sound has.
        let rate = self.sound_rate() as u64;
        let samples = (sound.samples.len() as u64 * rate).div_ceil(sound.rate as u64);
        let samples = samples.min(usize::MAX as u64) as usize;
        // Where each row stands for so many of them.
        let rows = |per_row: usize| samples.div_ceil(per_row).max(1);
        Ok(match self.sound_projector().unwrap_or_default() {
            "muse-spark-audio" => rows(SparkAudio::bind(self)?.samples_per_row()),
            "vibevoice_asr" => rows(VibeVoice::bind(self)?.samples_per_row()),
            "pockettts_spkenc" => rows(PocketVoice::bind(self)?.samples_per_row()),
            "nemotron_transcribe" => Transcribe::rows_for(samples),
            "mimo_audio" => MimoAudio::bind(self)?.rows_for(samples),
            "dots3note_a" => dots3a::rows_for(samples),
            "gemma3na" => gemma4a::rows_for_3n(samples),
            "gemma4a" => gemma4a::rows_for(samples),
            "granite_speech" => {
                let file = self.gguf();
                let read = |key: &str| file.get_usize(key).unwrap_or(1).max(1);
                let window = read("clip.audio.projector.window_size");
                let count = window / read("clip.audio.projector.downsample_rate");
                granite::rows_for(samples, window, count)
            }
            "lfm2a" | "parakeet" => conformer::rows_for(samples, false),
            "d1omni_a" => conformer::rows_for(samples, true),
            "lfm3a" => lfm3a::rows_for(samples),
            // The decoder attends to one piece at a time.
            "cohere_asr_v2" => cohereasr::rows_for(samples),
            "fish_rt_a" => qwen3a::fish_rows_for(samples),
            "qwen3a" => {
                // A frame every 160 samples, the windows of 800 of them apart.
                let frames = (samples / 160).max(1);
                let windows = (0..frames).step_by(qwen3a::WINDOW);
                windows
                    .map(|first| qwen3a::rows_for(qwen3a::WINDOW.min(frames - first)))
                    .sum()
            }
            _ => whisper::rows_for(self, samples)?,
        })
    }

    /// The rate the file's encoder of sounds hears at.
    pub fn sound_rate(&self) -> u32 {
        match self.sound_projector() {
            Some("muse-spark-audio") => spark::SAMPLE_RATE,
            Some("vibevoice_asr") => vibevoice::SAMPLE_RATE,
            Some("mimo_audio") => mimoaudio::SAMPLE_RATE,
            Some("pockettts_spkenc") => MIMI_RATE,
            _ => SAMPLE_RATE,
        }
    }

    /// The name of the projector of the file's encoder of sounds.
    pub(crate) fn sound_projector(&self) -> Option<&str> {
        self.settings(Kind::Sound)
            .map(|settings| settings.projector.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_of_a_sound_have_names_of_their_own() {
        let names: Vec<u64> = (0..100).map(|index| name_of_piece(7, index)).collect();
        for (index, name) in names.iter().enumerate() {
            assert!(*name != 7 && !names[..index].contains(name));
        }
    }
}
