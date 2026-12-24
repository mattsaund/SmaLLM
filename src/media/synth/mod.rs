//! Sound that models make: the synthesizers of llama.cpp's `mmproj` files.
//!
//! A text-to-speech model is a language model and a synthesizer. The
//! language model writes tokens, and the synthesizer turns what it writes
//! into a wave: its hidden states, the codes of a codec, or rows of floats.
//! llama.cpp calls this the generation of audio, and runs it in two steps
//! of its `mtmd_gen_audio_process`. `GEN_CODE` makes the rest of a frame
//! from a hidden state of the language model, such as the codes of the
//! other codebooks. `GEN_WAV` makes a wave of codes or rows. Which a kind
//! has, and what goes in and out, is the kind's own.
//!
//! Each family has a file here, which binds its weights and computes its
//! steps. [`Synth`] binds the synthesizer of a file by its kind. The loops
//! that run a language model and its synthesizer together are in
//! [`speech`](crate::speech), since they sample tokens.
//!
//! | File            | Role                                                          |
//! |-----------------|---------------------------------------------------------------|
//! | `random.rs`     | llama.cpp's noise: `std::mt19937` and its distributions.      |
//! | `stack.rs`      | The blocks of the small transformers inside synthesizers.     |
//! | `predictor.rs`  | The small transformer that picks the rest of a frame's codes. |
//! | `conv.rs`       | Convolutions over time, and transposed ones, in one pass.     |
//! | `waveconv.rs`   | Those that carry a signal on in pieces, and SnakeBeta.        |
//! | `soprano.rs`    | Soprano's Vocos: hidden states to spectra, and a wave.        |
//! | `lfm3speech.rs` | LFM3's depth decoder, which picks speech codes, and its layers. |
//! | `lfm3codec.rs`  | LFM3's liquid codec: speech codes to 24 kHz sound.            |
//! | `mimi.rs`       | Kyutai's Mimi codec, both ways, as a stream.                  |
//! | `pocket.rs`     | Pocket TTS's flow and Mimi, and its encoder of voices.        |
//! | `moshi.rs`      | Moshi's ear and voice: Mimi's codes, the depformer.           |
//! | `dac.rs`        | The decoder of codes that Qwen3-TTS and Fish S2 share.        |
//! | `windowed.rs`   | The transformer inside it, whose rows look back over a window. |
//! | `dacencoder.rs` | Fish S2's encoder of sound to codes, to clone a voice with.   |
//! | `qwen3tts.rs`   | Qwen3-TTS: its code predictor and decoder.                    |
//! | `ecapa.rs`      | Qwen3-TTS's encoder of speakers, an ECAPA-TDNN.               |
//! | `fish.rs`       | Fish Audio S2 Pro: its fast AR and the Fish DAC.              |
//! | `drama3.rs`     | Fish Audio Drama 3: its codebook tower, and the Fish DAC.     |
//! | `zonos3.rs`     | ZONOS3's heads of codes, its voices, and its codec.           |
//! | `zac.rs`        | ZONOS3's codec decoder: codes to spectra.                     |
//! | `zacwave.rs`    | ZONOS3's two spectra to one wave at 44.1 kHz.                 |
//! | `mect.rs`       | ZONOS3's speaker encoder, MECT-B2: a clip to a row.           |
//! | `voxcpm2.rs`    | VoxCPM2's latents of a hidden state, and their sound.         |
//! | `audiovae.rs`   | VoxCPM2's AudioVAE: latents to sound, and sound to latents.   |
//! | `kokoro.rs`     | Kokoro's StyleTTS 2: durations, pitch, iSTFTNet.              |
//! | `tinyvoca.rs`   | tiny-voca: durations, pitch, and pulses and noise in filters. |
//! | `lettersound.rs` | Its network that says words no dictionary has.               |
//! | `chatterbox.rs` | Chatterbox's S3Gen: speech tokens to mel frames, and a wave.  |
//! | `cfm.rs`        | Its flow: noise to mel frames, by flow matching.              |
//! | `hift.rs`       | Its vocoder, HiFT: mel frames to a wave.                      |
//! | `chattervoice.rs` | The voice of a recording, for Chatterbox.                   |
//! | `voiceencoder.rs` | Its LSTM that tells the talker who is speaking.             |
//! | `s3tokenizer.rs` | Its tokenizer of speech: 25 tokens a second.                 |
//! | `campplus.rs`   | Its encoder of speakers for the flow, CAM++.                  |
//! | `yue2.rs`       | YuE2: the codes of a song to latents, by flow matching.       |
//! | `music3.rs`     | MiniMax Music 3: codes, a flow over windows, and stereo sound. |
//! | `oobleck.rs`    | Oobleck, which makes sound of latents, in pieces.             |
//! | `reverb.rs`     | Reverb: the rows and scores of its codes, and their sound.    |
//! | `higgs.rs`      | Its encoder of sound to codes, to clone a voice with.         |

mod audiovae;
mod campplus;
mod cfm;
mod chatterbox;
mod chattervoice;
mod conv;
mod dac;
mod dacencoder;
mod drama3;
mod ecapa;
mod fish;
mod hift;
mod higgs;
pub mod kokoro;
mod lettersound;
mod lfm3codec;
mod lfm3speech;
mod mect;
mod mimi;
mod moshi;
pub mod music3;
mod oobleck;
mod pocket;
mod predictor;
mod qwen3tts;
mod random;
pub mod reverb;
mod s3tokenizer;
mod soprano;
mod stack;
pub mod tinyvoca;
mod voiceencoder;
pub mod voxcpm2;
mod waveconv;
mod windowed;
pub mod yue2;
mod zac;
mod zacwave;
pub mod zonos3;

pub use chatterbox::{Chatterbox, Reference, SILENCE, StoredVoice, XVECTOR};
pub use chattervoice::ChatterVoice;
pub use dac::{Dac, DacFamily, DacState};
pub use dacencoder::{DAC_RATE, DacEncoder};
pub use drama3::{Drama3, Drama3State};
pub use ecapa::Ecapa;
pub use fish::FishS2;
pub use higgs::{HIGGS_RATE, HiggsEncoder};
pub use kokoro::Kokoro;
pub use lfm3codec::{Codec, CodecStream};
pub use lfm3speech::{DepthDecoder, Frame, Sampling};
pub use mect::Mect;
pub(crate) use mimi::SAMPLE_RATE as MIMI_RATE;
pub use moshi::{Moshi, MoshiEar, MoshiEarState, MoshiFrame, MoshiState};
pub use music3::Music3;
pub use oobleck::OobleckState;
pub(crate) use pocket::PocketVoice;
pub use pocket::{PocketState, PocketStep, PocketTts};
pub(crate) use predictor::sample;
pub use predictor::{CodeFrame, CodeSampling, Nucleus};
pub use qwen3tts::Qwen3Tts;
pub use random::{DEFAULT_SEED, Mt19937, Normal, below, shuffle, uniform_f32, uniform_f64};
pub(crate) use reverb::CODEBOOKS as REVERB_CODEBOOKS;
pub use reverb::{Reverb, ReverbVoice};
pub use soprano::Vocos;
pub use tinyvoca::TinyVoca;
pub use voxcpm2::VoxCpm2;
pub use yue2::Yue2;
pub use zonos3::Zonos3;

use super::Projector;
use crate::error::{Error, Result};

/// The kinds of synthesizers that llama.cpp runs, by its names, with the
/// rate of the sound each makes and its channels, from
/// `mtmd_gen_audio_get_info` in `tools/mtmd/mtmd.cpp`.
const KINDS: [(&str, u32, u16); 15] = [
    ("qwen3tts_gen", 24_000, 1),
    ("pockettts_gen", 24_000, 1),
    ("moshi_gen", 24_000, 1),
    ("soprano", 32_000, 1),
    ("lfm3a_gen", 24_000, 1),
    ("chatterbox", 24_000, 1),
    ("drama3_gen", 44_100, 1),
    ("zonos3_gen", 44_100, 1),
    ("yue2_gen", 48_000, 2),
    ("minimax_music3_gen", 44_100, 2),
    ("fish_s2_gen", 44_100, 1),
    ("voxcpm2_gen", 48_000, 1),
    ("kokoro", 24_000, 1),
    ("tiny_voca", 24_000, 1),
    ("reverb_gen", 24_000, 1),
];

/// The samples a second and the channels of the sound that a synthesizer
/// of `kind` makes. `None` for a kind that llama.cpp does not have.
pub fn format_of(kind: &str) -> Option<(u32, u16)> {
    let found = KINDS.iter().find(|(name, ..)| *name == kind);
    found.map(|&(_, rate, channels)| (rate, channels))
}

/// A synthesizer, bound to the weights of its file: one variant for each
/// family this engine runs. A family's loop in [`speech`](crate::speech)
/// matches its variant and calls its steps, which take the file they were
/// bound in.
///
/// Each variant keeps its synthesizer in a box, which keeps the enum small.
pub enum Synth {
    /// Soprano's Vocos, which makes a wave of hidden states.
    Soprano(Box<Vocos>),
    /// LFM3's depth decoder, which picks the codes of each frame from a
    /// hidden state of the language model, and its codec, which makes them
    /// sound.
    Lfm3 {
        depth: Box<DepthDecoder>,
        codec: Box<Codec>,
    },
    /// Pocket TTS's flow, which makes a latent of each hidden state, and
    /// Mimi's decoder, which makes a wave of latents.
    PocketTts(Box<PocketTts>),
    /// Moshi's depformer, which makes the codes of a frame of a hidden
    /// state, and Mimi's decoder, which makes a wave of codes.
    Moshi(Box<Moshi>),
    /// ZONOS3's heads, which read codes off hidden states, and its codec,
    /// which makes a wave of codes.
    Zonos3(Box<Zonos3>),
    /// Qwen3-TTS's code predictor, which makes the rest of a frame of codes,
    /// and its decoder of codes.
    Qwen3Tts(Box<Qwen3Tts>),
    /// Fish S2 Pro's fast AR, which makes the rest of a frame of codes, and
    /// the Fish DAC.
    FishS2(Box<FishS2>),
    /// Drama 3's codebook tower, which makes the rest of a frame of codes
    /// from every row so far, and the Fish DAC.
    Drama3(Box<Drama3>),
    /// VoxCPM2's, which makes latents of hidden states by flow matching,
    /// and a wave of the latents.
    VoxCpm2(Box<VoxCpm2>),
    /// Kokoro's StyleTTS 2, which makes a wave of an ALBERT's states.
    Kokoro(Box<Kokoro>),
    /// tiny-voca's, which makes a wave of its encoder's states.
    TinyVoca(Box<TinyVoca>),
    /// Chatterbox's S3Gen, which makes a wave of speech tokens in the voice
    /// of a reference.
    Chatterbox(Box<Chatterbox>),
    /// YuE2's second transformer, which makes latents of a song's codes by
    /// flow matching, and their decoder.
    Yue2(Box<Yue2>),
    /// MiniMax Music 3's decoder of codes, its flow, which makes latents of
    /// the hidden states behind them, and their decoder.
    Music3(Box<Music3>),
    /// Reverb's rows of codes and the heads that score them, and Higgs Audio
    /// V2's decoder of codes.
    Reverb(Box<Reverb>),
}

impl Synth {
    /// Binds the synthesizer of `projector`, by its kind. This engine runs
    /// all that llama.cpp does, and another is unsupported.
    pub fn bind(projector: &Projector) -> Result<Synth> {
        let Some(settings) = projector.synth() else {
            return Err(Error::invalid(
                "this file makes no sound: it has no synthesizer",
            ));
        };
        let kind = settings.projector.as_str();
        match kind {
            "soprano" => Ok(Synth::Soprano(Box::new(Vocos::bind(projector)?))),
            "lfm3a_gen" => {
                let (depth, codec) = (DepthDecoder::bind(projector)?, Codec::bind(projector)?);
                // The codec decodes every code but the end of the speech.
                if depth.codebooks() != codec.codebooks() || depth.vocab() != codec.codes() + 1 {
                    return Err(Error::format(
                        "LFM3's depth decoder and codec have different codebooks",
                    ));
                }
                Ok(Synth::Lfm3 {
                    depth: Box::new(depth),
                    codec: Box::new(codec),
                })
            }
            "pockettts_gen" => Ok(Synth::PocketTts(Box::new(PocketTts::bind(projector)?))),
            "moshi_gen" => Ok(Synth::Moshi(Box::new(Moshi::bind(projector)?))),
            "zonos3_gen" => Ok(Synth::Zonos3(Box::new(Zonos3::bind(projector)?))),
            "qwen3tts_gen" => Ok(Synth::Qwen3Tts(Box::new(Qwen3Tts::bind(projector)?))),
            "fish_s2_gen" => Ok(Synth::FishS2(Box::new(FishS2::bind(projector)?))),
            "drama3_gen" => Ok(Synth::Drama3(Box::new(Drama3::bind(projector)?))),
            "voxcpm2_gen" => Ok(Synth::VoxCpm2(Box::new(VoxCpm2::bind(projector)?))),
            "kokoro" => Ok(Synth::Kokoro(Box::new(Kokoro::bind(projector)?))),
            "tiny_voca" => Ok(Synth::TinyVoca(Box::new(TinyVoca::bind(projector)?))),
            "chatterbox" => Ok(Synth::Chatterbox(Box::new(Chatterbox::bind(projector)?))),
            "yue2_gen" => Ok(Synth::Yue2(Box::new(Yue2::bind(projector)?))),
            "minimax_music3_gen" => Ok(Synth::Music3(Box::new(Music3::bind(projector)?))),
            "reverb_gen" => Ok(Synth::Reverb(Box::new(Reverb::bind(projector)?))),
            _ => Err(Error::unsupported(format!(
                "a synthesizer of the kind '{kind}', which llama.cpp does not know either"
            ))),
        }
    }

    /// The kind, by llama.cpp's name.
    pub fn kind(&self) -> &'static str {
        match self {
            Synth::Soprano(_) => "soprano",
            Synth::Lfm3 { .. } => "lfm3a_gen",
            Synth::PocketTts(_) => "pockettts_gen",
            Synth::Moshi(_) => "moshi_gen",
            Synth::Zonos3(_) => "zonos3_gen",
            Synth::Qwen3Tts(_) => "qwen3tts_gen",
            Synth::FishS2(_) => "fish_s2_gen",
            Synth::Drama3(_) => "drama3_gen",
            Synth::VoxCpm2(_) => "voxcpm2_gen",
            Synth::Kokoro(_) => "kokoro",
            Synth::TinyVoca(_) => "tiny_voca",
            Synth::Chatterbox(_) => "chatterbox",
            Synth::Yue2(_) => "yue2_gen",
            Synth::Music3(_) => "minimax_music3_gen",
            Synth::Reverb(_) => "reverb_gen",
        }
    }

    /// The samples a second of the sound it makes.
    pub fn rate(&self) -> u32 {
        format_of(self.kind()).map_or(0, |(rate, _)| rate)
    }

    /// The channels of the sound it makes, whose samples alternate.
    pub fn channels(&self) -> u16 {
        format_of(self.kind()).map_or(1, |(_, channels)| channels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;

    /// A file whose synthesizer is of `kind`, without weights.
    fn synth_of(kind: &str) -> Projector {
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        builder.bool("clip.has_gen_audio_encoder", true);
        builder.string("clip.gen.audio.projector_type", kind);
        Projector::from_gguf(Gguf::from_bytes(builder.build()).unwrap(), 1).unwrap()
    }

    #[test]
    fn kinds_are_those_of_llama_cpp() {
        let error = |kind: &str| Synth::bind(&synth_of(kind)).err().expect("not bound");
        // Each known kind gets as far as its weights, which are missing.
        for (kind, ..) in KINDS {
            let error = error(kind);
            assert!(!matches!(error, Error::Unsupported(_)), "{kind}: {error}");
        }
        let error = error("made_up_gen");
        assert!(matches!(error, Error::Unsupported(_)), "{error}");
        assert!(error.to_string().contains("made_up_gen"), "{error}");
        assert_eq!(format_of("yue2_gen"), Some((48_000, 2)));
        assert_eq!(format_of("soprano"), Some((32_000, 1)));
        assert_eq!(format_of("ultravox"), None);
    }
}
