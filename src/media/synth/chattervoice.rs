//! The voice of a recording, for Chatterbox: what its talker and its flow
//! read of a speaker, made of more than five seconds of speech. This is
//! Resemble AI's `prepare_conditionals` (`tts_turbo.py`) and `embed_ref`
//! (`s3gen.py`).
//!
//! ```text
//! sound  = the recording at 24 kHz, brought to -27 LUFS
//! speech = sound at 16 kHz
//! rows   = linear(voice encoder(speech)),                 voiceencoder.rs
//!          embeddings of the tokens of its first 15 s     s3tokenizer.rs
//! tokens = the tokens of its first 10 s                   25 a second
//! mels   = log mel frames of the sound's first 10 s       50 a second
//! x      = the x-vector of the speech's first 10 s        campplus.rs
//! ```
//!
//! llama.cpp hands its encoders a clip at 16 kHz. It measures the loudness
//! there, makes the mel frames from the clip brought back to 24 kHz, takes
//! the x-vector of the whole clip, and fills the clip up to whole tokens.
//! This follows Resemble AI's code, down to the filters that change the
//! rate: librosa's for the talker's speech, which is long and steep as
//! [`resample`] is, and torchaudio's for the flow's.

use super::super::{Kind, Projector, vit};
use super::campplus::CamPlus;
use super::chatterbox::Reference;
use super::s3tokenizer::S3Tokenizer;
use super::voiceencoder::VoiceEncoder;
use crate::audio::loudness;
use crate::audio::mel::{MirroredMel, Scale, mel_filters_to};
use crate::audio::resample::{resample, torchaudio};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::model::{Linear, Matrix};

/// The rate of the sound the flow's mel frames are made of, and of the
/// speech that the encoders read.
const RATE: u32 = 24_000;
const SPEECH_RATE: u32 = 16_000;

/// A frame of the flow's mel frames, the samples between two, those before
/// the first that are mirrored, and the bands, which end at 8 kHz.
const FFT: usize = 1920;
const HOP: usize = 480;
const LEAD: usize = (FFT - HOP) / 2;
const BANDS: usize = 80;
const HIGH: f64 = 8_000.0;

/// The loudness every recording is brought to, in LUFS.
const LOUDNESS: f64 = -27.0;

/// The seconds a recording must be longer than, those the flow reads, and
/// those the talker reads.
const LEAST: usize = 5;
const FLOW: usize = 10;
const TALKER: usize = 15;

/// The most speech tokens the talker reads of a voice
/// (`speech_cond_prompt_len`).
const TALKER_TOKENS: usize = 375;

/// The mel frames of a speech token.
const FRAMES_PER_TOKEN: usize = 2;

/// The encoders that make a voice for Chatterbox of a recording.
pub struct ChatterVoice {
    camplus: CamPlus,
    tokenizer: S3Tokenizer,
    voice: VoiceEncoder,
    /// The voice encoder's vector to the talker's row of the speaker.
    speaker: Linear,
    /// The talker's embeddings of the speech tokens.
    table: Matrix,
    mel: MirroredMel,
}

impl ChatterVoice {
    /// Binds the encoders of `projector`, a file whose encoder of sounds is
    /// `chatterbox_spkenc`.
    pub fn bind(projector: &Projector) -> Result<ChatterVoice> {
        let kind = projector.settings(Kind::Sound);
        if kind.map(|settings| settings.projector.as_str()) != Some("chatterbox_spkenc") {
            return Err(Error::invalid(
                "this file has no encoder of speakers to clone a voice with",
            ));
        }
        let file = projector.gguf();
        // The multilingual talker reads its prompt through a perceiver, and
        // a row for the emotion. Its loop is not here.
        if file
            .tensor("a.cenc.perceiver.pre_attention_query")
            .is_some()
        {
            return Err(Error::unsupported(
                "a voice from a recording, with the multilingual Chatterbox",
            ));
        }
        let name = "a.gen.code.out_embd.weight";
        let Some(&[width, codes]) = file.tensor(name).map(|tensor| &tensor.dims[..]) else {
            return Err(Error::format(format!("{name} is no table of tokens")));
        };
        let voice = VoiceEncoder::bind(projector)?;
        let filters = mel_filters_to(BANDS, FFT, RATE, HIGH, Scale::Slaney, true);
        Ok(ChatterVoice {
            camplus: CamPlus::bind(projector)?,
            tokenizer: S3Tokenizer::bind(projector)?,
            speaker: projector.linear("a.cenc.spkr_enc", width, voice.output_width())?,
            voice,
            table: vit::matrix_of(projector, name, codes)?.matrix,
            mel: MirroredMel::new(FFT, HOP, LEAD, filters),
        })
    }

    /// What the talker and the flow read of the voice in `sound`: the
    /// talker's rows, the speaker's first, and the flow's reference.
    pub fn read(&self, projector: &Projector, sound: &Sound) -> Result<(Vec<f32>, Reference)> {
        let mut sound = sound.at_rate(RATE).samples;
        if sound.len() <= LEAST * RATE as usize {
            return Err(Error::invalid(format!(
                "Chatterbox needs more than {LEAST} seconds of a voice"
            )));
        }
        if let Some(loudness) = loudness::integrated(&sound, RATE) {
            let gain = 10f64.powf((LOUDNESS - loudness) / 20.0);
            sound
                .iter_mut()
                .for_each(|v| *v = (f64::from(*v) * gain) as f32);
        }
        let first = |samples: &[f32], seconds: usize, rate: u32| {
            samples[..samples.len().min(seconds * rate as usize)].to_vec()
        };
        let silent = || Error::invalid("the recording of the voice is silent");

        // The talker's rows.
        let speech = resample(&sound, RATE, SPEECH_RATE);
        let vector = self.voice.embed(projector, &speech).ok_or_else(silent)?;
        let width = self.speaker.rows;
        let mut rows = vec![0.0f32; width];
        projector.multiply(&vector, vector.len(), &mut [(&self.speaker, &mut rows)]);
        let prompt = first(&speech, TALKER, SPEECH_RATE);
        let prompt = self
            .tokenizer
            .tokens(projector, &prompt, Some(TALKER_TOKENS));
        for &token in &prompt {
            let start = rows.len();
            rows.resize(start + width, 0.0);
            let map = projector.gguf().mapping();
            super::super::vision::read_row(map, &self.table, token as usize, &mut rows[start..]);
        }

        // The flow's reference. Its speech is cut before it is brought to
        // 16 kHz, so that it ends where the mel frames do.
        let sound = first(&sound, FLOW, RATE);
        let speech = torchaudio(&sound, RATE, SPEECH_RATE);
        let xvector = self
            .camplus
            .xvector(projector, &speech)
            .ok_or_else(silent)?;
        let mels = self.log_mel(&sound);
        let mut tokens = self.tokenizer.tokens(projector, &speech, None);
        // A clip that ends inside of a token has one more token than pairs of
        // frames. It may also have one frame more than pairs, which stays.
        tokens.truncate(mels.len() / BANDS / FRAMES_PER_TOKEN);
        let reference = Reference {
            tokens,
            mels,
            xvector,
        };
        Ok((rows, reference))
    }

    /// The log mel frames of `samples` at 24 kHz that the flow continues
    /// from, 80 bands each (`mel_spectrogram`, after Matcha-TTS): the
    /// magnitudes of the spectrum, not its power, and their natural log.
    fn log_mel(&self, samples: &[f32]) -> Vec<f32> {
        let frames = samples.len() / HOP;
        let sums = self
            .mel
            .frames(samples, frames, |power| (power + 1e-9).sqrt());
        sums.into_iter().map(|v| v.max(1e-5).ln() as f32).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prints how alike the voices of recordings are, for a listener that
    /// cannot hear: the cosine between the first one's vectors and each of
    /// the others', by the voice encoder and by CAM++. Two recordings of one
    /// person are above 0.8 and 0.5 or so, two people well below.
    ///
    /// ```sh
    /// SMALLM_VOICES="mmproj-chatterbox.gguf person.wav cloned.wav other.wav" \
    ///     cargo test --release --lib voices_are_alike -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "needs Chatterbox's mmproj file and recordings, see above"]
    fn voices_are_alike() {
        let Ok(spec) = std::env::var("SMALLM_VOICES") else {
            eprintln!("set SMALLM_VOICES to \"mmproj person others\"");
            return;
        };
        let mut paths = spec.split_whitespace();
        let projector = Projector::open(paths.next().expect("an mmproj file")).unwrap();
        let encoders = ChatterVoice::bind(&projector).unwrap();
        let cosine = |a: &[f32], b: &[f32]| {
            let dot = |a: &[f32], b: &[f32]| -> f64 {
                let pairs = a.iter().zip(b);
                pairs.map(|(a, b)| f64::from(*a) * f64::from(*b)).sum()
            };
            dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
        };
        let mut first = None;
        for path in paths {
            let sound = crate::audio::wav::read(&std::fs::read(path).unwrap()).unwrap();
            let mut speech = sound.at_rate(SPEECH_RATE).samples;
            if let Some(loudness) = loudness::integrated(&speech, SPEECH_RATE) {
                let gain = 10f64.powf((LOUDNESS - loudness) / 20.0) as f32;
                speech.iter_mut().for_each(|v| *v *= gain);
            }
            let voice = encoders.voice.embed(&projector, &speech).unwrap();
            let xvector = encoders.camplus.xvector(&projector, &speech).unwrap();
            let (v, x) = first.get_or_insert_with(|| (voice.clone(), xvector.clone()));
            println!(
                "{path}: voice encoder {:.3}, CAM++ {:.3}",
                cosine(v, &voice),
                cosine(x, &xvector)
            );
        }
    }
}
