//! Images and sounds in prompts.
//!
//! An encoder turns a piece of media into what a language model reads in its
//! place: rows of embeddings, a [`Media`], and the markup the model expects
//! around them, such as Gemma 3's `<start_of_image>`. Those [`Piece`]s make
//! an [`Attachment`]. The encoders come from llama.cpp's `mmproj` files,
//! which [`Projector`] opens.
//!
//! A conversation holds an attachment as a marker in the text of a message:
//! a string of the attachment's own, which no one types. The chat template
//! writes the messages as it always does, and the marker comes out where
//! the attachment belongs. [`prompt_of`] then cuts the rendered text at the
//! markers and puts the pieces there. This is how llama.cpp's `mtmd` does it
//! too, so the tokens around media are the ones llama.cpp makes.
//!
//! | File           | Role                                                 |
//! |----------------|------------------------------------------------------|
//! | `files.rs`     | The images and sounds of a request, and their rows.  |
//! | `seen.rs`      | Files that come again, whose rows are still there.   |
//! | `projector.rs` | The files of encoders, and what each kind expects.   |
//! | `vision.rs`    | The encoders of images, by the kind of projector.    |
//! | `qwen.rs`      | Qwen VL's, GLM-4V's, EXAONE's, Ling's, Youtu-VL's.   |
//! | `lfm2.rs`      | LFM2-VL's, at the image's own size and in tiles.     |
//! | `gemma4.rs`    | Gemma 4's, with positions by column and line.        |
//! | `internvl.rs`  | InternVL's, on tiles and the whole image.            |
//! | `pixtral.rs`   | Pixtral's and LightOnOCR's, with a 2D rope.          |
//! | `llama4.rs`    | Llama 4's ViT with a 2D rope and a pixel shuffle.    |
//! | `llava.rs`     | LLaVA's graph: LLaVA, Yi-VL, MobileVLM V2, Granite.  |
//! | `minicpmv.rs`  | MiniCPM-V's slices, resampler and mergers.           |
//! | `deepseekocr.rs` | DeepSeek-OCR's SAM, with CLIP or with OCR 2's Qwen2. |
//! | `deepseekv4.rs` | DeepSeek-V4's and V4.1's ViT, aligner and blocks.  |
//! | `hunyuan.rs`   | HunyuanOCR's and Hy4's ViT and convolutions.         |
//! | `magevl.rs`    | Mage-VL's ViT, whose pairs turn by two angles.       |
//! | `phi4.rs`      | Phi-4-reasoning-vision's SigLIP 2 at its own size.   |
//! | `inkling.rs`   | Inkling 2's ViT with a class row and a 2D rope.      |
//! | `glimmer.rs`   | Muse Glimmer's ViT, in windows of 32 by 32 patches.  |
//! | `step3.rs`     | Step3-VL's ViT on windows and an overview.           |
//! | `minimax.rs`   | MiniMax-M3's ViT, a rope on part of each head.       |
//! | `yasa.rs`      | Reka Edge's ConvNeXt V2 on tiles and whole images.   |
//! | `sensenova.rs` | SenseNova U1's two convolutions and turned rows.     |
//! | `cohere.rs`    | Command A's SigLIP tiles and gated network.          |
//! | `mimovl.rs`    | MiMo-V2.5's ViT, its banded blocks turned.           |
//! | `cogvlm.rs`    | CogVLM's EVA2-CLIP, norms after, gated network.      |
//! | `granite4v.rs` | Granite Vision 4.1's SigLIP and Q-Former streams.    |
//! | `mobilenet.rs` | Gemma 3n's MobileNetV5, a convolutional network.     |
//! | `lfm3vl.rs`    | LFM3's, with gated convolutions and attention.       |
//! | `nemotron.rs`  | Nemotron's, a ViT with registers.                    |
//! | `kimi.rs`      | Kimi-VL's, K2.5's and K3.1's MoonViT, a 2D rope.     |
//! | `paddle.rs`    | PaddleOCR-VL's and dots.ocr's, with a 2D rope.       |
//! | `vit.rs`       | The blocks of a vision transformer, which they share. |
//! | `vit/card.rs`  | Those blocks on a graphics card.                     |
//! | `vit/ends.rs`  | The norms and maps that follow them in most.         |
//! | `gemm.rs`      | Many rows times a matrix, as good as with floats.    |
//! | `resize.rs`    | Images made the size an encoder reads.               |
//! | `hearing.rs`   | The encoders of sounds, by the kind of projector.    |
//! | `whisper.rs`   | Whisper's encoder of sounds, and its projectors.     |
//! | `qwen3a.rs`    | Qwen3-ASR's and Fish Realtime's encoders of sounds.  |
//! | `gemma4a.rs`   | Gemma 4's and Gemma 3n's encoders of sounds.         |
//! | `granite.rs`   | Granite Speech's Conformer and Q-Former.             |
//! | `conformer.rs` | NVIDIA's FastConformer: LFM2-Audio's and Parakeet.   |
//! | `conformers.rs` | The blocks of Conformers on a graphics card.        |
//! | `lfm3a.rs`     | LFM3's encoder of sounds, like LFM2's layers.        |
//! | `cohereasr.rs` | Cohere Transcribe's encoder, and how it transcribes. |
//! | `dots3a.rs`    | dots3-note's encoder of sounds, convolutions and a ViT. |
//! | `spark.rs`     | Muse Spark's encoder of sounds, from the waveform.   |
//! | `vibevoice.rs` | VibeVoice-ASR's two causal ConvNeXt towers.          |
//! | `voxtralrt.rs` | Voxtral Realtime's encoder, and how it transcribes.  |
//! | `scribe.rs`    | Writes down a sound while it is heard.               |
//! | `window.rs`    | Attention to a window that moves with a live sound.  |
//! | `transcribe.rs` | Nemotron Transcribe's encoders of speech and speakers. |
//! | `mimoaudio.rs` | MiMo-V2.5's audio tokenizer and its codes' Qwen2.    |
//! | `synth/`       | Synthesizers: the sound that text-to-speech models make. |

mod cogvlm;
mod cohere;
mod cohereasr;
mod conformer;
mod conformers;
mod convolve;
mod deepseekocr;
mod deepseekv4;
mod dots3a;
mod files;
mod gemm;
mod gemma4;
mod gemma4a;
mod glimmer;
mod granite;
mod granite4v;
mod hearing;
mod hunyuan;
mod inkling;
mod internvl;
mod kimi;
mod lfm2;
mod lfm3a;
mod lfm3vl;
mod llama4;
mod llava;
mod magevl;
mod mimoaudio;
mod mimovl;
mod minicpmv;
mod minimax;
mod mobilenet;
mod nemotron;
mod paddle;
mod phi4;
mod pixtral;
mod projector;
mod qwen;
mod qwen3a;
mod resize;
mod scribe;
mod seen;
mod sensenova;
mod spark;
mod step3;
pub mod synth;
mod transcribe;
mod vibevoice;
mod vision;
mod vit;
mod voxtralrt;
mod whisper;
mod window;
mod yasa;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::model::{Media, Prompt};
use crate::tokenizer::Tokenizer;

pub use files::File;
pub use projector::{Kind, Projector, Settings};
pub use scribe::{Scribe, Until};

/// A part of what a model reads in the place of an attachment.
#[derive(Clone, Debug)]
pub enum Piece {
    /// Text that the model expects around media, such as `<start_of_image>`.
    /// Control tokens in it are read as such.
    Markup(String),
    /// A token of the vocabulary, found by its text.
    Token(u32),
    /// Rows of embeddings.
    Media(Arc<Media>),
    /// The number of the image among those of the prompt, from zero, as the
    /// text `<image_id>N</image_id>` (MiniCPM-V). Only the prompt knows it.
    ImageId,
}

/// An image or a sound in a conversation: the marker that stands for it in
/// the text of a message, and what the model reads in its place.
#[derive(Clone, Debug)]
pub struct Attachment {
    marker: String,
    pieces: Vec<Piece>,
}

impl Attachment {
    /// An attachment of `pieces`, with a marker of its own.
    pub fn new(pieces: Vec<Piece>) -> Attachment {
        Attachment {
            marker: new_marker(),
            pieces,
        }
    }

    /// The text that stands for the attachment in a message. Put it where
    /// the attachment goes.
    pub fn marker(&self) -> &str {
        &self.marker
    }

    /// What the model reads in its place.
    pub fn pieces(&self) -> &[Piece] {
        &self.pieces
    }

    /// The rows of media it holds, as many as it takes in a context with
    /// the markup around them.
    pub fn media(&self) -> impl Iterator<Item = &Arc<Media>> {
        self.pieces.iter().filter_map(|piece| match piece {
            Piece::Media(media) => Some(media),
            _ => None,
        })
    }
}

/// Where the threads of a parallel loop write, each its own part.
pub(crate) struct SharedOut<T = f32>(pub *mut T);

// SAFETY: every unit of work writes a slice of its own.
unsafe impl<T: Send> Sync for SharedOut<T> {}

impl<T> SharedOut<T> {
    /// The `len` values from `start` on.
    ///
    /// # Safety
    ///
    /// The range must lie inside the output, and no other thread may use it
    /// at the same time.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice(&self, start: usize, len: usize) -> &mut [T] {
        // SAFETY: guaranteed by the caller.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

/// A marker that no other attachment of this process has, and that no one
/// types: a number drawn when the process starts, and a count.
fn new_marker() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::OnceLock;
    static SALT: OnceLock<u64> = OnceLock::new();
    static COUNT: AtomicU64 = AtomicU64::new(0);
    // The standard library seeds its hashers from the system's randomness.
    let salt = *SALT.get_or_init(|| {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u32(std::process::id());
        hasher.finish()
    });
    let count = COUNT.fetch_add(1, Ordering::Relaxed);
    format!("<__media_{salt:016x}_{count}__>")
}

/// The prompt of rendered text in which the markers of `attachments` stand:
/// `parts` of text, each with whether it is markup, as a chat format renders
/// them. Each run of text between markers is tokenized on its own, as
/// llama.cpp does, and each attachment's pieces go where its marker was.
/// `add_special` begins the prompt as the tokenizer begins a text. A marker
/// that is not in the text leaves its attachment out.
///
/// A MiniCPM-V 4.7 image counts a line break right after it as its own
/// (see [`Canvas`](crate::model::Canvas)). It ends in that line break's
/// row, and takes the line break from the text after it where there is
/// one, or leaves the row out where there is none.
pub fn prompt_of(
    tokenizer: &Tokenizer,
    parts: &[(&str, bool)],
    attachments: &[Attachment],
    add_special: bool,
) -> Prompt {
    let mut prompt = Prompt::default();
    // The parts of the run of text since the last marker.
    let mut run: Vec<(&str, bool)> = Vec::new();
    let mut first = true;
    // The images numbered so far.
    let mut images = 0usize;
    // A MiniCPM-V 4.7 image that waits for the text after it.
    let mut waiting: Option<Arc<Media>> = None;
    let flush = |run: &mut Vec<(&str, bool)>, prompt: &mut Prompt, first: &mut bool| {
        let tokens = tokenizer.encode_parts(run, add_special && *first);
        prompt.push_tokens(&tokens);
        run.clear();
        *first = false;
    };
    for (index, &(text, markup)) in parts.iter().enumerate() {
        let next = parts.get(index + 1).map_or("", |part| part.0);
        let mut rest = settle(&mut waiting, &mut prompt, text, next);
        while let Some((at, attachment)) = next_marker(rest, attachments) {
            run.push((&rest[..at], markup));
            flush(&mut run, &mut prompt, &mut first);
            for piece in &attachment.pieces {
                // Pieces after a waiting image are not text that starts with
                // a line break.
                if let Some(media) = waiting.take() {
                    prompt.push_media(cut_newline(&media));
                }
                match piece {
                    Piece::Markup(text) => {
                        let tokens = tokenizer.encode_parts(&[(text.as_str(), true)], false);
                        prompt.push_tokens(&tokens);
                    }
                    Piece::Token(token) => prompt.push_tokens(&[*token]),
                    Piece::Media(media) if media.canvas().is_some_and(|c| c.newline) => {
                        waiting = Some(Arc::clone(media));
                    }
                    Piece::Media(media) => prompt.push_media(Arc::clone(media)),
                    Piece::ImageId => {
                        let text = format!("<image_id>{images}</image_id>");
                        let tokens = tokenizer.encode_parts(&[(text.as_str(), true)], false);
                        prompt.push_tokens(&tokens);
                        images += 1;
                    }
                }
            }
            rest = &rest[at + attachment.marker.len()..];
            rest = settle(&mut waiting, &mut prompt, rest, next);
        }
        run.push((rest, markup));
    }
    if let Some(media) = waiting.take() {
        prompt.push_media(cut_newline(&media));
    }
    if run.iter().any(|(text, _)| !text.is_empty()) || first {
        flush(&mut run, &mut prompt, &mut first);
    }
    prompt
}

/// Puts a MiniCPM-V 4.7 image that waits for the text after it into
/// `prompt`, once `text` is that text: whole where `text` starts with a line
/// break that is a token of its own, which it then takes from `text`, and
/// without its line break otherwise. `next` is the text of the part after,
/// where `text` may run on. Empty text leaves the image waiting.
fn settle<'t>(
    waiting: &mut Option<Arc<Media>>,
    prompt: &mut Prompt,
    text: &'t str,
    next: &str,
) -> &'t str {
    if waiting.is_none() || text.is_empty() {
        return text;
    }
    let media = waiting.take().expect("an image waits");
    // A line break runs into the next one, after blanks, in one token.
    let lone = |after: &str| {
        let blanks = after.len() - after.trim_start_matches([' ', '\t']).len();
        !after[blanks..].starts_with(['\n', '\r'])
    };
    match text.strip_prefix('\n') {
        Some(after) if lone(after) && (!after.is_empty() || lone(next)) => {
            prompt.push_media(media);
            after
        }
        _ => {
            prompt.push_media(cut_newline(&media));
            text
        }
    }
}

/// A MiniCPM-V 4.7 image without the line break it ends in.
fn cut_newline(media: &Arc<Media>) -> Arc<Media> {
    match media.without_newline() {
        Some(cut) => Arc::new(cut),
        None => Arc::clone(media),
    }
}

/// The first marker of `attachments` in `text`: where it is, and whose.
fn next_marker<'a>(text: &str, attachments: &'a [Attachment]) -> Option<(usize, &'a Attachment)> {
    attachments
        .iter()
        .filter_map(|attachment| Some((text.find(&attachment.marker)?, attachment)))
        .min_by_key(|(at, _)| *at)
}

/// `text` with the markers of `attachments` that are not in it put first,
/// as llama.cpp's command line puts images before a prompt that does not
/// say where they go.
pub fn with_markers(text: &str, attachments: &[Attachment]) -> String {
    let missing = attachments.iter().filter(|a| !text.contains(&a.marker));
    let mut out: String = missing
        .map(|attachment| attachment.marker.as_str())
        .collect();
    out.push_str(text);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Layout, Model};
    use crate::tensor::TensorType;
    use crate::testing::TinyModel;

    fn media(rows: usize, id: u64) -> Arc<Media> {
        Arc::new(Media::new(vec![0.25; rows * 4], 4, Layout::Line, id).unwrap())
    }

    #[test]
    fn markers_are_unlike_each_other() {
        let a = Attachment::new(Vec::new());
        let b = Attachment::new(Vec::new());
        assert_ne!(a.marker(), b.marker());
        assert!(a.marker().starts_with("<__media_"));
    }

    #[test]
    fn markers_become_the_pieces_of_their_attachments() {
        let model = Model::from_bytes(TinyModel::new("llama", TensorType::F32).build()).unwrap();
        let tokenizer = model.tokenizer();
        let image = Attachment::new(vec![
            Piece::Markup("w5".into()),
            Piece::Media(media(3, 1)),
            Piece::Token(9),
        ]);
        let sound = Attachment::new(vec![Piece::Media(media(2, 2))]);
        let unused = Attachment::new(vec![Piece::Media(media(2, 3))]);
        let text = format!("w1 {}w2{} w3", image.marker(), sound.marker());
        let parts = [("w7", true), (text.as_str(), false), ("w8", true)];
        let attachments = [unused, sound, image];
        let prompt = prompt_of(tokenizer, &parts, &attachments, false);
        assert!(prompt.is_whole());
        let media: Vec<u64> = prompt.media().iter().map(|p| p.media.id()).collect();
        assert_eq!(media, [1, 2]);
        // The text runs are tokenized apart, and the pieces of each
        // attachment go in order where its marker was.
        let alone = |text: &str, markup| tokenizer.encode_parts(&[(text, markup)], false);
        let mut expected = tokenizer.encode_parts(&[("w7", true), ("w1 ", false)], false);
        expected.extend(alone("w5", true));
        expected.extend(prompt.media()[0].media.tokens());
        expected.push(9);
        expected.extend(alone("w2", false));
        expected.extend(prompt.media()[1].media.tokens());
        expected.extend(tokenizer.encode_parts(&[(" w3", false), ("w8", true)], false));
        assert_eq!(prompt.tokens(), expected);
        // Without markers, the text is the text.
        let plain = prompt_of(tokenizer, &[("w1 w2", false)], &[], true);
        assert_eq!(
            plain.tokens(),
            tokenizer.encode_parts(&[("w1 w2", false)], true)
        );
        let both = attachments[1].marker().len() + attachments[2].marker().len();
        assert_eq!(with_markers("x", &attachments[1..]).len(), 1 + both);
    }

    #[test]
    fn a_minicpm_v_4_7_image_takes_the_line_break_after_it() {
        let model = Model::from_bytes(TinyModel::new("llama", TensorType::F32).build()).unwrap();
        let tokenizer = model.tokenizer();
        // A whole image of 2 rows, `</image>` and the line break.
        let canvas = crate::model::Canvas {
            overview: (2, 1),
            slices: (0, 0),
            slice: (0, 0),
            newline: true,
        };
        let image = Arc::new(Media::new(vec![0.5; 16], 4, Layout::Canvas(canvas), 7).unwrap());
        let image = Attachment::new(vec![Piece::Media(image)]);
        let rows = |text: String| {
            let prompt = prompt_of(
                tokenizer,
                &[(text.as_str(), false)],
                std::slice::from_ref(&image),
                false,
            );
            let media = &prompt.media()[0].media;
            (media.len(), prompt.tokens()[media.len()..].to_vec())
        };
        let alone = |text: &str| tokenizer.encode_parts(&[(text, false)], false);
        // A line break of its own after the image is the image's last row.
        assert_eq!(rows(format!("{}\nw1", image.marker())), (4, alone("w1")));
        // Other text, two line breaks, or no text leave the row out.
        assert_eq!(rows(format!("{}w1", image.marker())), (3, alone("w1")));
        assert_eq!(
            rows(format!("{}\n\nw1", image.marker())),
            (3, alone("\n\nw1"))
        );
        assert_eq!(rows(image.marker().to_string()), (3, Vec::new()));
    }
}
