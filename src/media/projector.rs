//! The files of encoders: llama.cpp's `mmproj` files, GGUF files whose
//! architecture is `clip`.
//!
//! One file holds an encoder of images, one of sounds, or both. Each ends in
//! a projector, which maps what the encoder makes into the embeddings of the
//! language model it was made for. Their settings are under `clip.vision.`
//! and `clip.audio.`, and their tensors under `v.` and `a.`, with the
//! projector's under `mm.`. The kind of projector, by llama.cpp's name, says
//! how the encoder works and what the model expects around its rows.
//!
//! A file may also make sound: a synthesizer turns what a language model
//! writes into a wave, as llama.cpp's generation of audio does. Its settings
//! are under `clip.gen.audio.` and its tensors under `a.gen.`. A file can
//! hold it beside an encoder, such as one of speakers. [`synth`](crate::media::synth)
//! runs it.

use std::path::Path;
use std::sync::{Mutex, MutexGuard, OnceLock};

use super::hearing::Hearing;
use super::seen::Seen;
use super::vision::Vision;
use super::{Attachment, Piece};
use crate::error::{Error, Result};
use crate::gguf::{Gguf, Mapping};
use crate::gpu::DeviceChoice;
use crate::image::Image;
use crate::kernels::{self, Kernels};
use crate::model::{self, ActScratch, Adapters, DeviceMaps, Engine, Linear, Norm, Opened, Target};
use crate::tensor::Family;
use crate::threads::{ThreadPool, default_batch_threads};

/// Products of two numbers from which a graphics card multiplies rows that go
/// there for that alone. Eight fast cores take half a millisecond for so many, as
/// long as the way there and back, and four small ones ten times as long. Tests
/// have smaller rows.
const CARD_FROM: u64 = if cfg!(test) { 1 << 16 } else { 1 << 28 };

/// Single maps of the encoders on a graphics card.
#[derive(Default)]
enum Maps {
    /// No product was large enough yet.
    #[default]
    Untried,
    /// No card has them.
    None,
    There(Box<DeviceMaps>),
}

/// The kinds of media.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Image,
    Sound,
}

impl Kind {
    /// The part of the keys under which an encoder of this kind keeps its
    /// settings.
    fn prefix(self) -> &'static str {
        match self {
            Kind::Image => "vision",
            Kind::Sound => "audio",
        }
    }

    /// The word for media of this kind.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Image => "image",
            Kind::Sound => "sound",
        }
    }
}

/// The settings that every encoder has. A synthesizer has the same keys,
/// though a kind may leave some at zero.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The projector, by llama.cpp's name: `gemma3`, `idefics3`,
    /// `qwen2.5vl_merger`, `ultravox` and so on. A synthesizer's kind, such
    /// as `soprano`.
    pub projector: String,
    /// The width of the encoder's rows, of its feed-forward networks, the
    /// number of its blocks and of their heads.
    pub width: usize,
    pub n_ff: usize,
    pub layers: usize,
    pub heads: usize,
    /// The epsilon of its norms.
    pub eps: f32,
    /// The width of what the projector puts out: the language model's
    /// embeddings. Zero where the file does not say, and the encoder takes
    /// it from its last map. For a synthesizer, the width of the rows of
    /// the language model that it reads.
    pub output: usize,
}

/// A file of encoders, opened, with the threads that run them.
pub struct Projector {
    file: Gguf,
    image: Option<Settings>,
    sound: Option<Settings>,
    /// The synthesizer, where the file makes sound.
    synth: Option<Settings>,
    kernels: &'static Kernels,
    pool: ThreadPool,
    /// The activations of a multiply, rounded for the integer kernels.
    acts: Mutex<ActScratch>,
    /// None: what the multiply of a language model adds for its adapters.
    adapters: Adapters,
    /// Where the blocks of its encoders are to run, with the bytes that have to
    /// stay free there, and the graphics card where they do.
    device: (DeviceChoice, u64),
    card: OnceLock<String>,
    /// The cards that were opened, and the maps that large products left there.
    opened: Mutex<Opened>,
    maps: Mutex<Maps>,
    /// The encoder of images, when the file has one.
    vision: Option<Vision>,
    /// The encoder of sounds, once one came, where a graphics card may run its
    /// blocks.
    pub(super) hearing: OnceLock<Hearing>,
    /// Why the file's encoder of images is not read, in a file whose
    /// encoder of sounds is.
    unseen: Option<String>,
    /// The files that it encoded, for those that come again.
    pub(super) seen: Seen,
}

impl Projector {
    /// Opens the file at `path`. Its encoders run on as many threads as a
    /// prompt is read with.
    pub fn open(path: impl AsRef<Path>) -> Result<Projector> {
        Projector::from_gguf(Gguf::open(path)?, 0)
    }

    /// A file that was parsed, whose encoders run on `threads` threads, or
    /// one per physical core for zero.
    pub fn from_gguf(file: Gguf, threads: usize) -> Result<Projector> {
        if file.get_str("general.architecture") != Some("clip") {
            return Err(Error::invalid(
                "this is not a file of encoders for images or sounds (an mmproj file)",
            ));
        }
        let small = Some(crate::tensor::TensorType::F8E4M3);
        if file.tensors().iter().any(|tensor| tensor.ty == small) {
            return Err(Error::unsupported("encoders in 8-bit floats"));
        }
        // Encoders multiply some of their weights without folding the input.
        if file.tensors().iter().any(|tensor| tensor.fold.is_some()) {
            return Err(Error::unsupported("encoders with folded weights"));
        }
        let has = |key: &str| file.get_bool(key).unwrap_or(false);
        let image = match has("clip.has_vision_encoder") {
            true => Some(settings(&file, Kind::Image)?),
            false => None,
        };
        let sound = match has("clip.has_audio_encoder") {
            true => Some(settings(&file, Kind::Sound)?),
            false => None,
        };
        let synth = match has("clip.has_gen_audio_encoder") {
            true => Some(synth_settings(&file)?),
            false => None,
        };
        if image.is_none() && sound.is_none() && synth.is_none() {
            return Err(Error::unsupported(
                "a file of encoders with none for images or sounds, and nothing that makes sound",
            ));
        }
        let threads = match threads {
            0 => default_batch_threads(),
            chosen => chosen.min(4096),
        };
        let mut projector = Projector {
            file,
            image,
            sound,
            synth,
            kernels: kernels::best(),
            pool: ThreadPool::new(threads),
            acts: Mutex::new(ActScratch::default()),
            adapters: Adapters::default(),
            device: (DeviceChoice::Cpu, 0),
            card: OnceLock::new(),
            opened: Mutex::default(),
            maps: Mutex::default(),
            vision: None,
            hearing: OnceLock::new(),
            unseen: None,
            seen: Seen::default(),
        };
        if projector.image.is_some() {
            match Vision::bind(&projector) {
                Ok(vision) => projector.vision = Some(vision),
                // A file that hears is of use without its images.
                Err(error) if projector.sound.is_some() => {
                    projector.image = None;
                    projector.unseen = Some(error.to_string());
                }
                Err(error) => return Err(error),
            }
        }
        Ok(projector)
    }

    /// Has the blocks of its encoders run on a graphics card, where one can run
    /// them. They are most of the work. Large products elsewhere go there too. The
    /// CPU does the rest, and all of it where no card can.
    ///
    /// They are loaded when the first image or sound comes, if there is room for
    /// them, for its rows, and for `spare` bytes more. That is what others are
    /// still to take there, such as the cache of a model's conversation
    /// ([`Session::device_growth`](crate::Session::device_growth)).
    pub fn run_on(mut self, device: DeviceChoice, spare: u64) -> Projector {
        self.device = (device, spare);
        self
    }

    /// The graphics card that runs the blocks of an encoder here, once an image
    /// or a sound came.
    pub fn card(&self) -> Option<&str> {
        self.card.get().map(String::as_str)
    }

    /// Notes which card that is.
    pub(crate) fn runs_on(&self, card: &str) {
        self.card.get_or_init(|| card.to_string());
    }

    /// Where the blocks of its encoders are to run, and how many bytes have to
    /// stay free there.
    pub(crate) fn device(&self) -> &(DeviceChoice, u64) {
        &self.device
    }

    /// The cards that were opened for the encoders.
    pub(crate) fn opened(&self) -> MutexGuard<'_, Opened> {
        // After a panic elsewhere they are still open.
        self.opened
            .lock()
            .unwrap_or_else(|opened| opened.into_inner())
    }

    /// Multiplies the rows of `x`, `cols` wide, by each map of `targets`, whose
    /// weights are in `map`, on the graphics card that the encoders may use.
    /// `false` where the CPU has to: there is no such card, or the product is too
    /// small for the way there and back.
    pub(crate) fn multiply_on_card(
        &self,
        map: &Mapping,
        (x, cols): (&[f32], usize),
        targets: &mut [(&Linear, &mut [f32])],
    ) -> bool {
        let rows: usize = targets.iter().map(|(linear, _)| linear.rows).sum();
        let products = x.len() as u64 * rows as u64;
        if matches!(self.device.0, DeviceChoice::Cpu) || products < CARD_FROM {
            return false;
        }
        // After a panic elsewhere the maps are still the same ones.
        let mut maps = self.maps.lock().unwrap_or_else(|maps| maps.into_inner());
        if matches!(*maps, Maps::Untried) {
            *maps = match DeviceMaps::open(&mut self.opened(), &self.device) {
                Ok(Some(there)) => Maps::There(Box::new(there)),
                _ => Maps::None,
            };
        }
        let Maps::There(there) = &mut *maps else {
            return false;
        };
        let with = (&self.pool, self.kernels);
        there
            .multiply(map, with, (x, cols), targets)
            .unwrap_or_else(|_| {
                // The CPU can always do it, and does from now on.
                *maps = Maps::None;
                false
            })
    }

    /// How many maps large products left on a card. None where there is no card for
    /// them.
    #[cfg(test)]
    pub(crate) fn maps_on_card(&self) -> Option<usize> {
        match &*self.maps.lock().unwrap() {
            Maps::There(there) => Some(there.count()),
            _ => None,
        }
    }

    /// What the language model reads in the place of `image`: its rows, and
    /// the markup the model expects around them, with a marker of its own.
    pub fn attach_image(&self, image: &Image) -> Result<Attachment> {
        Ok(Attachment::new(self.image_pieces(image)?))
    }

    /// The pieces of [`attach_image`](Self::attach_image).
    pub fn image_pieces(&self, image: &Image) -> Result<Vec<Piece>> {
        let Some(vision) = &self.vision else {
            return Err(match &self.unseen {
                Some(why) => Error::invalid(format!("this file's images are not read: {why}")),
                None => Error::invalid("this file has no encoder of images"),
            });
        };
        vision.encode(self, image)
    }

    /// Why the file's encoder of images is not read, where it has one that
    /// this engine does not run but also one of sounds that it does.
    pub fn unseen(&self) -> Option<&str> {
        self.unseen.as_deref()
    }

    /// The settings of the encoder of `kind`, if the file has one.
    pub fn settings(&self, kind: Kind) -> Option<&Settings> {
        match kind {
            Kind::Image => self.image.as_ref(),
            Kind::Sound => self.sound.as_ref(),
        }
    }

    /// Whether the file has an encoder of `kind`.
    pub fn reads(&self, kind: Kind) -> bool {
        self.settings(kind).is_some()
    }

    /// The settings of the file's synthesizer, the side that makes sound,
    /// if it has one. Its `projector` is the kind, by llama.cpp's name, such
    /// as `soprano` or `qwen3tts_gen`. [`Synth`](crate::media::synth::Synth)
    /// binds its weights.
    pub fn synth(&self) -> Option<&Settings> {
        self.synth.as_ref()
    }

    /// The width of the rows its encoder of images makes, which must be
    /// what the language model reads ([`media_width`]). Wider than the
    /// model's embeddings where rows of media add more after the first
    /// blocks (Qwen3-VL). `None` when it has no encoder of images.
    ///
    /// [`media_width`]: crate::model::Config::media_width
    pub fn image_width(&self) -> Option<usize> {
        self.vision.as_ref().map(Vision::width)
    }

    /// The width of the rows it makes, which must be the language model's.
    pub fn output_width(&self) -> usize {
        let settings = self.image.as_ref().or(self.sound.as_ref());
        settings.map_or(0, |settings| settings.output)
    }

    /// The text that the language model expects before and after the rows
    /// of media of `kind`, as llama.cpp's `mtmd` writes them. Empty where it
    /// expects none.
    pub fn marks(&self, kind: Kind) -> (&'static str, &'static str) {
        match self.settings(kind) {
            // LFM3-Omni wraps its sounds as it wraps its images, and
            // LFM3-Audio, which has no encoder of images, puts them bare.
            Some(settings) if settings.projector == "lfm3a" && self.image.is_some() => {
                marks(Kind::Image, "lfm3vl")
            }
            Some(settings) => marks(kind, &settings.projector),
            None => ("", ""),
        }
    }

    /// The underlying file: settings and tensors.
    pub fn gguf(&self) -> &Gguf {
        &self.file
    }

    /// The kernels its encoders compute with.
    pub fn kernels(&self) -> &'static Kernels {
        self.kernels
    }

    /// The threads its encoders run on.
    pub fn pool(&self) -> &ThreadPool {
        &self.pool
    }

    /// The linear map `{name}.weight` of the file, `rows` outputs of `cols`
    /// inputs, with the bias `{name}.bias` where there is one.
    pub fn linear(&self, name: &str, rows: usize, cols: usize) -> Result<Linear> {
        let file = &self.file;
        Ok(Linear {
            matrix: model::matrix(file, &format!("{name}.weight"), rows, cols)?,
            first_row: 0,
            rows,
            bias: model::optional_vector(file, &format!("{name}.bias"), rows)?,
        })
    }

    /// The dimensions of the tensor `name` as `N` of them, innermost first. An
    /// error if it is missing or has more.
    pub fn shape<const N: usize>(&self, name: &str) -> Result<[usize; N]> {
        let tensor = self.file.tensor(name);
        let tensor = tensor.ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
        tensor.shape().ok_or_else(|| {
            Error::format(format!(
                "tensor {name} has shape {:?}, which is not of {N} dimensions",
                tensor.dims
            ))
        })
    }

    /// The tensor `name` of the file as `len` floats.
    pub fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        model::vector(&self.file, name, len)
    }

    /// The norm `{name}.weight`, with the bias `{name}.bias` where there is
    /// one.
    pub fn norm(&self, name: &str, len: usize) -> Result<Norm> {
        model::norm(&self.file, name, len)
    }

    /// Multiplies each row of `x`, `cols` floats long, by the maps of
    /// `targets`, each into its output, a row there for each row of `x`. The
    /// maps are the file's, made by [`linear`](Self::linear). They share the
    /// work of preparing `x`, and the threads are woken once for all.
    pub fn multiply(&self, x: &[f32], cols: usize, targets: &mut [(&Linear, &mut [f32])]) {
        self.multiply_in(self.file.mapping(), x, cols, targets);
    }

    /// [`multiply`](Self::multiply) by maps whose rows are in `map`, a file
    /// or memory of the encoder's own.
    ///
    /// Maps of quantized weights take the matrix multiply of `gemm.rs`, which
    /// turns their blocks into floats as it packs them, so the rows meet them
    /// as floats. On ARM they meet maps in Q8_0 as numbers of 16 bits, which
    /// is as good. The engine's multiply would round the rows to 8 bits first,
    /// as llama.cpp does. That is faster, but it leaves rows of most encoders
    /// far from what floats give, as errors grow through the blocks: one row
    /// of a photo ends at -0.02 of the float row through LLaVA 1.5's Q8_0
    /// encoder, -0.04 through Pixtral's and 0.08 through Llama 4's, and 31
    /// of 51 encoders tried had a row under 0.95. Ollama keeps the weights
    /// of encoders unquantized for the same reason, at twice the size. Maps
    /// of floats stay with the engine, which keeps the rows as floats for
    /// them.
    pub fn multiply_in(
        &self,
        map: &Mapping,
        x: &[f32],
        cols: usize,
        targets: &mut [(&Linear, &mut [f32])],
    ) {
        if self.multiply_on_card(map, (x, cols), targets) {
            return;
        }
        let mut floats: Vec<(&Linear, &mut [f32])> = Vec::with_capacity(targets.len());
        for (linear, out) in targets.iter_mut() {
            match linear.matrix.ty.family() {
                Family::Float => floats.push((*linear, &mut **out)),
                _ => super::gemm::multiply(self, map, x, cols, linear, out),
            }
        }
        if floats.is_empty() {
            return;
        }
        let engine = Engine {
            kernels: self.kernels,
            pool: &self.pool,
            map,
            adapters: &self.adapters,
            scales: &[],
            tiles: true,
        };
        let mut targets: Vec<Target<'_>> = floats
            .iter_mut()
            .map(|(linear, out)| Target::new(linear, out))
            .collect();
        let mut acts = self
            .acts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        engine.multiply(&mut acts, x, cols, &mut targets);
    }
}

/// Reads the settings of the encoder of `kind`. The projector's name is
/// `clip.projector_type`, or the kind's own in a file with both. Files of
/// LLaVA's projector made before the name was written have none, and are
/// read as `mlp`, as llama.cpp read them then.
fn settings(file: &Gguf, kind: Kind) -> Result<Settings> {
    let prefix = kind.prefix();
    let key = |name: &str| format!("clip.{prefix}.{name}");
    let llava = kind == Kind::Image && file.get_bool("clip.has_llava_projector") == Some(true);
    let projector = file
        .get_str("clip.projector_type")
        .or_else(|| file.get_str(&key("projector_type")))
        .or(llava.then_some("mlp"))
        .ok_or_else(|| Error::format(format!("the {} encoder has no projector", kind.name())))?;
    let number = |name: &str| {
        let key = key(name);
        match file.get_usize(&key) {
            Some(value) if value > 0 && value <= 1 << 20 => Ok(value),
            _ => Err(Error::format(format!("{key} is missing or out of range"))),
        }
    };
    // An encoder without blocks has none of them and no network, as
    // SenseNova U1's two convolutions have, and its file says zero.
    let count = |name: &str| {
        let key = key(name);
        match file.get_usize(&key) {
            Some(value) if value <= 1 << 20 => Ok(value),
            _ => Err(Error::format(format!("{key} is missing or out of range"))),
        }
    };
    let eps = file.get_f32(&key("attention.layer_norm_epsilon"));
    Ok(Settings {
        projector: projector.to_string(),
        width: number("embedding_length")?,
        n_ff: count("feed_forward_length")?,
        layers: count("block_count")?,
        heads: number("attention.head_count")?,
        eps: eps
            .filter(|eps| eps.is_finite() && *eps >= 0.0)
            .unwrap_or(1e-6),
        // Zero where the file leaves it to the projector's last map, as
        // Granite Vision's does.
        output: file
            .get_usize(&key("projection_dim"))
            .filter(|&value| value <= 1 << 20)
            .unwrap_or(0),
    })
}

/// Reads the settings of the synthesizer. Its kind is `clip.projector_type`,
/// or `clip.gen.audio.projector_type` in a file with more than one side, as
/// llama.cpp reads it.
///
/// The numbers are kept as the file has them, zero where it has none. What
/// each kind needs differs, and it checks that when it binds its weights.
/// So a kind this engine does not run is refused for that, not as a broken
/// file, and a file whose encoder is read still opens.
fn synth_settings(file: &Gguf) -> Result<Settings> {
    let key = |name: &str| format!("clip.gen.audio.{name}");
    let kind = file
        .get_str("clip.projector_type")
        .or_else(|| file.get_str(&key("projector_type")))
        .ok_or_else(|| Error::format("the side that makes sound names no kind"))?;
    let number = |name: &str| {
        let value = file.get_usize(&key(name));
        value.filter(|&value| value <= 1 << 20).unwrap_or(0)
    };
    let eps = file.get_f32(&key("attention.layer_norm_epsilon"));
    Ok(Settings {
        projector: kind.to_string(),
        width: number("embedding_length"),
        n_ff: number("feed_forward_length"),
        layers: number("block_count"),
        heads: number("attention.head_count"),
        eps: eps
            .filter(|eps| eps.is_finite() && *eps >= 0.0)
            .unwrap_or(1e-6),
        output: number("projection_dim"),
    })
}

/// The text before and after the rows of media of `kind` that the projector
/// `projector`'s language model expects, from llama.cpp's `mtmd`. Projectors
/// that put text between tiles of an image write it themselves.
fn marks(kind: Kind, projector: &str) -> (&'static str, &'static str) {
    match (kind, projector) {
        (Kind::Image, "gemma3" | "gemma3nv") => ("<start_of_image>", "<end_of_image>"),
        (
            Kind::Image,
            "qwen2vl_merger" | "qwen2.5vl_merger" | "qwen3vl_merger" | "qwen2.5o" | "ling3vl"
            | "magevl" | "youtuvl",
        ) => ("<|vision_start|>", "<|vision_end|>"),
        (Kind::Image, "lfm2") => ("<|image_start|>", "<|image_end|>"),
        (Kind::Image, "lfm3vl") => ("<|vision_start|>", "<|vision_end|>"),
        (Kind::Image, "paddleocr") => ("<|IMAGE_START|>", "<|IMAGE_END|>"),
        (Kind::Image, "dots_ocr" | "dots3note_v") => ("<|img|>", "<|endofimg|>"),
        (Kind::Image, "gemma4v" | "gemma4uv") => ("<|image>", "<image|>"),
        (Kind::Image, "pixtral") => ("", "[IMG_END]"),
        (Kind::Image, "lightonocr") => ("<|im_start|>", "<|im_end|>"),
        (Kind::Image, "internvl") => ("<img>", "</img>"),
        (Kind::Image, "llama4") => ("<|image_start|>", "<|image_end|>"),
        (Kind::Image, "kimivl") => ("<|media_start|>", "<|media_end|>"),
        (Kind::Image, "kimik25" | "kimik31") => ("<|media_begin|>", "<|media_end|>"),
        (Kind::Image, "exaone4_5") => ("<vision>", "</vision>"),
        (Kind::Image, "inkling2v") => ("<|content_image|>", ""),
        (Kind::Image, "muse-glimmer" | "muse-glimmer-1.5") => ("<|image_start|>", "<|image_end|>"),
        (Kind::Image, "minimax_m3") => ("]<]start of image[>[", "]<]end of image[>["),
        (Kind::Image, "yasa2") => ("<image>", "</image>"),
        (Kind::Image, "sensenova_u1") => ("<img>", "</img>"),
        (Kind::Image, "cohere2v") => ("<|START_OF_IMG|>", "<|END_OF_IMG|>"),
        (Kind::Image, "mimovl") => ("<|vision_start|>", "<|vision_end|>"),
        (Kind::Image, "nemotron_omni") => ("<img>", "</img>"),
        (Kind::Image, "hy_v4_flash") => (
            "<｜hy_image▁start:opensource｜>",
            "<｜hy_image▁end:opensource｜>",
        ),
        (Kind::Image, "granite4_vision") => ("", "\n"),
        (Kind::Image, "glm4v" | "glm5v") => ("<|begin_of_image|>", "<|end_of_image|>"),
        (Kind::Image, "hunyuanvl") => (
            "<｜hy_place▁holder▁no▁100｜>",
            "<｜hy_place▁holder▁no▁101｜>",
        ),
        (Kind::Sound, "qwen2a" | "qwen2.5o") => ("<|audio_bos|>", "<|audio_eos|>"),
        (Kind::Sound, "qwen3a" | "fish_rt_a") => ("<|audio_start|>", "<|audio_end|>"),
        (Kind::Sound, "voxtral") => ("[BEGIN_AUDIO]", ""),
        (Kind::Sound, "musicflamingo") => ("<sound>", ""),
        (Kind::Sound, "higgs_audio") => ("<|audio_bos|>", "<|audio_eos|>"),
        (Kind::Sound, "gemma4a" | "gemma4ua") => ("<|audio>", "<audio|>"),
        // As Gemma 3n's processor writes them, blank lines around.
        (Kind::Sound, "gemma3na") => ("\n\n<start_of_audio>", "<end_of_audio>\n\n"),
        (Kind::Sound, "muse-spark-audio") => ("<|soft_audio_start|>", "<|soft_audio_end|>"),
        (Kind::Sound, "vibevoice_asr") => ("<|object_ref_start|>", "<|object_ref_end|>"),
        (Kind::Sound, "mimo_audio") => ("<|mimo_audio_start|>", "<|mimo_audio_end|>"),
        (Kind::Sound, "dots3note_a") => ("<|audio_comp_start|>", "<|audio_comp_end|>"),
        _ => ("", ""),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gguf::testing::Builder;

    /// A projector of a tiny Gemma 3 encoder, for the tests of others.
    pub(crate) fn tiny() -> Projector {
        file(vision).unwrap()
    }

    /// [`tiny`] on a few threads.
    pub(crate) fn tiny_on(threads: usize) -> Projector {
        tiny_with(threads, |_| {})
    }

    /// The same, with what `more` adds to its file.
    pub(crate) fn tiny_with(threads: usize, more: impl FnOnce(&mut Builder)) -> Projector {
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        vision(&mut builder);
        more(&mut builder);
        Projector::from_gguf(Gguf::from_bytes(builder.build()).unwrap(), threads).unwrap()
    }

    fn file(build: impl FnOnce(&mut Builder)) -> Result<Projector> {
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        build(&mut builder);
        Projector::from_gguf(Gguf::from_bytes(builder.build())?, 1)
    }

    /// A tiny Gemma 3 encoder of two blocks, with weights of its own:
    /// images of 8 by 8 pixels in patches of 2, the 4 by 4 patches pooled
    /// in squares of 2, rows of 8 projected to 12.
    fn vision(builder: &mut Builder) {
        siglip(builder, "gemma3", |tensor| {
            tensor("mm.soft_emb_norm.weight", &[8]);
            // Stored as a row of outputs for each input, as Gemma 3's is.
            tensor("mm.input_projection.weight", &[12, 8]);
        });
    }

    /// A tiny SmolVLM encoder (Idefics3) of the same blocks: tiles of 8 by
    /// 8 pixels, whose 4 by 4 patches are merged in squares of 2.
    fn smolvlm(builder: &mut Builder) {
        siglip(builder, "idefics3", |tensor| {
            tensor("mm.model.fc.weight", &[32, 12]);
        });
    }

    /// A tiny Llama 4 encoder of the same blocks: tiles of 8 by 8 pixels
    /// with a class row, whose 4 by 4 patches are merged in squares of 2.
    fn llama4(builder: &mut Builder) {
        siglip(builder, "llama4", |tensor| {
            tensor("v.class_embd", &[8]);
            tensor("v.pre_ln.weight", &[8]);
            tensor("v.pre_ln.bias", &[8]);
            tensor("mm.model.mlp.1.weight", &[32, 16]);
            tensor("mm.model.mlp.2.weight", &[16, 16]);
            tensor("mm.model.fc.weight", &[16, 12]);
        });
    }

    /// The settings and tensors of a tiny SigLIP encoder with the projector
    /// `kind`, whose own tensors `projector` adds.
    fn siglip(
        builder: &mut Builder,
        kind: &str,
        projector: impl FnOnce(&mut dyn FnMut(&str, &[u64])),
    ) {
        settings_of(builder, 2);
        builder.string("clip.projector_type", kind);
        builder.u32("clip.vision.image_size", 8);
        builder.u32("clip.vision.patch_size", 2);
        builder.u32("clip.vision.projector.scale_factor", 2);
        builder.f32s("clip.vision.image_mean", &[0.5; 3]);
        builder.f32s("clip.vision.image_std", &[0.5; 3]);
        // Small numbers that look random, the same on every run.
        let mut seed = 7u32;
        let mut values = |n: u64| -> Vec<f32> {
            let next = |_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5
            };
            (0..n).map(next).collect()
        };
        let (width, n_ff) = (8u64, 16u64);
        let mut tensor = |name: &str, dims: &[u64]| {
            let values = values(dims.iter().product());
            builder.tensor_f32(name, dims, &values);
        };
        tensor("v.patch_embd.weight", &[2, 2, 3, width]);
        tensor("v.patch_embd.bias", &[width]);
        // One for each patch, and for Llama 4's class row.
        let positions = 16 + u64::from(kind == "llama4");
        tensor("v.position_embd.weight", &[width, positions]);
        for block in 0..2 {
            let name = |part: &str| format!("v.blk.{block}.{part}");
            for map in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                tensor(&name(&format!("{map}.weight")), &[width, width]);
                tensor(&name(&format!("{map}.bias")), &[width]);
            }
            for norm in ["ln1", "ln2"] {
                tensor(&name(&format!("{norm}.weight")), &[width]);
                tensor(&name(&format!("{norm}.bias")), &[width]);
            }
            tensor(&name("ffn_up.weight"), &[width, n_ff]);
            tensor(&name("ffn_up.bias"), &[n_ff]);
            tensor(&name("ffn_down.weight"), &[n_ff, width]);
            tensor(&name("ffn_down.bias"), &[width]);
        }
        tensor("v.post_ln.weight", &[width]);
        tensor("v.post_ln.bias", &[width]);
        projector(&mut tensor);
    }

    /// The settings of an encoder of images of `layers` blocks.
    fn settings_of(builder: &mut Builder, layers: u32) {
        builder.bool("clip.has_vision_encoder", true);
        for (key, value) in [
            ("embedding_length", 8),
            ("feed_forward_length", 16),
            ("block_count", layers),
            ("attention.head_count", 2),
            ("projection_dim", 12),
        ] {
            builder.u32(&format!("clip.vision.{key}"), value);
        }
    }

    /// The pieces that an encoder makes of an image of this size, in words.
    fn pieces_of(projector: &Projector, width: usize, height: usize) -> Vec<String> {
        let pixels = (0..width * height * 3).map(|at| (at * 5 % 256) as u8);
        let image = Image::new(width, height, pixels.collect()).unwrap();
        let text = |piece: &Piece| match piece {
            Piece::Markup(text) => text.clone(),
            Piece::Media(media) => format!("{} rows of {}", media.len(), media.width()),
            Piece::Token(token) => format!("token {token}"),
            Piece::ImageId => "the image's number".to_string(),
        };
        let pieces = projector.image_pieces(&image).unwrap();
        pieces.iter().map(text).collect()
    }

    #[test]
    fn llama_4_separates_its_tiles() {
        let projector = file(llama4).unwrap();
        // 12 by 9 pixels stay as they are in two tiles of 8 across and down.
        let tile = "4 rows of 12";
        let (x, y) = ("<|tile_x_separator|>", "<|tile_y_separator|>");
        let (begin, whole, end) = ("<|image_start|>", "<|image|>", "<|image_end|>");
        assert_eq!(
            pieces_of(&projector, 12, 9),
            [begin, tile, x, tile, y, tile, x, tile, y, whole, tile, end]
        );
        // An image that fits a tile is only that.
        assert_eq!(pieces_of(&projector, 8, 5), [begin, whole, tile, end]);
        assert_eq!(pieces_of(&projector, 3, 3), [begin, whole, tile, end]);
    }

    #[test]
    fn smolvlm_cuts_an_image_into_tiles() {
        let projector = file(smolvlm).unwrap();
        // 20 by 9 pixels make three tiles of 8 across, and one down.
        let pieces = pieces_of(&projector, 20, 9);
        let tile = "4 rows of 12";
        assert_eq!(
            pieces,
            [
                "<fake_token_around_image><row_1_col_1>",
                tile,
                "<fake_token_around_image><row_1_col_2>",
                tile,
                "<fake_token_around_image><row_1_col_3>",
                tile,
                "\n\n<fake_token_around_image><global-img>",
                tile,
                "<fake_token_around_image>",
            ]
        );
        let ids: std::collections::HashSet<u64> = projector
            .attach_image(&Image::new(8, 8, vec![9; 192]).unwrap())
            .unwrap()
            .media()
            .map(|media| media.id())
            .collect();
        assert_eq!(ids.len(), 2, "each tile has an id of its own");
    }

    #[test]
    fn an_encoder_makes_rows_of_an_image() {
        use crate::model::Layout;
        let projector = file(vision).unwrap();
        let gradient = |shift: usize| {
            let pixels = (0..12 * 6 * 3).map(|at| ((at * 7 + shift) % 256) as u8);
            Image::new(12, 6, pixels.collect()).unwrap()
        };
        let pieces = projector.image_pieces(&gradient(0)).unwrap();
        let [
            Piece::Markup(begin),
            Piece::Media(media),
            Piece::Markup(end),
        ] = &pieces[..]
        else {
            panic!("an image is its rows between Gemma 3's marks");
        };
        assert_eq!((begin.as_str(), end.as_str()), projector.marks(Kind::Image));
        // Four pooled rows of the projection's width, which see each other.
        assert_eq!((media.len(), media.width()), (4, 12));
        assert_eq!(
            media.layout(),
            Layout::Grid {
                width: 2,
                height: 2
            }
        );
        assert!(media.is_together());
        assert!(media.rows().iter().all(|value| value.is_finite()));
        // The same image makes the same rows, another image others.
        let again = projector.attach_image(&gradient(0)).unwrap();
        let again = again.media().next().unwrap();
        assert_eq!((again.rows(), again.id()), (media.rows(), media.id()));
        let other = projector.attach_image(&gradient(5)).unwrap();
        let other = other.media().next().unwrap();
        assert_ne!(other.id(), media.id());
        assert_ne!(other.rows(), media.rows());
    }

    #[test]
    fn a_context_has_its_images_for_the_next_question() {
        use crate::media::{File, prompt_of};
        use crate::model::{Model, Session, SessionConfig};
        use crate::tensor::TensorType;
        use crate::testing::TinyModel;
        use std::sync::Arc;

        let projector = file(vision).unwrap();
        let mut spec = TinyModel::new("gemma3", TensorType::F32);
        // As wide as the encoder's rows.
        (spec.n_embd, spec.n_head, spec.n_head_kv, spec.key_length) = (12, 2, 2, 6);
        let model = Arc::new(Model::from_bytes(spec.build()).unwrap());
        let image = include_bytes!("../../tests/golden/see/text.png");
        let image = File::Image(image.to_vec());
        let ask = |session: &mut Session, question: &str| {
            let attached = [projector.attach_file(&image, &model).unwrap()];
            let text = format!("w3{}w4{question}", attached[0].marker());
            let prompt = prompt_of(model.tokenizer(), &[(&text, false)], &attached, true);
            let shared = session.tokens().iter().zip(prompt.tokens());
            let shared = shared.take_while(|(have, want)| have == want).count();
            assert_eq!(shared > 5, !session.tokens().is_empty());
            session.truncate(shared);
            session.eval_prompt(&prompt, shared).unwrap();
        };
        // Whether the image would not have to be encoded again.
        let is_there = || {
            let encode = || Err(Error::invalid("gone"));
            projector.seen.pieces_of(&image, encode).is_ok()
        };
        let new = || Session::new(Arc::clone(&model), SessionConfig::default()).unwrap();
        let mut session = new();
        assert!(!is_there());
        ask(&mut session, "w5");
        assert!(is_there());
        ask(&mut session, "w5w6");
        assert!(is_there());
        // A context from a file has another copy, until the next question.
        let mut saved = Vec::new();
        session.save(&mut saved, b"").unwrap();
        session.restore(&mut &saved[..]).unwrap();
        assert!(!is_there());
        ask(&mut session, "w5w7");
        assert!(is_there());
        session.clear();
        assert!(!is_there());
    }

    #[test]
    fn a_file_says_what_it_reads() {
        let projector = file(vision).unwrap();
        assert!(projector.reads(Kind::Image) && !projector.reads(Kind::Sound));
        assert_eq!(projector.output_width(), 12);
        let settings = projector.settings(Kind::Image).unwrap();
        assert_eq!(
            (settings.width, settings.layers, settings.eps),
            (8, 2, 1e-6)
        );
        let marks = projector.marks(Kind::Image);
        assert_eq!(marks, ("<start_of_image>", "<end_of_image>"));
        assert_eq!(projector.marks(Kind::Sound), ("", ""));
    }

    #[test]
    fn maps_of_the_file_multiply() {
        let projector = file(|builder| {
            vision(builder);
            builder.tensor_f32("mm.weight", &[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            builder.tensor_f32("mm.bias", &[2], &[0.5, -0.5]);
        })
        .unwrap();
        let linear = projector.linear("mm", 2, 3).unwrap();
        assert!(projector.linear("mm", 3, 2).is_err());
        let mut out = [0.0; 4];
        projector.multiply(
            &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            3,
            &mut [(&linear, &mut out)],
        );
        assert_eq!(out, [4.5, 9.5, 2.5, 4.5]);
    }

    /// Rows meet quantized maps as floats, or as numbers of 16 bits, which is
    /// as good. Rounded to 8 bits in groups of 32, as llama.cpp rounds them, a
    /// group with one value far above the rest would lose the rest: here each
    /// is less than half of the largest one's step. Both routes are tried, the
    /// projector's and the ViT's.
    #[test]
    fn rows_meet_quantized_maps_as_floats() {
        use super::super::gemm;
        use crate::tensor::f16::{f16_to_f32, f32_to_f16};
        let (cols, outputs) = (64, 3);
        let value = |i: usize| ((i * 37 % 101) as f32 - 50.0) / 64.0;
        let weights: Vec<f32> = (0..outputs * cols).map(value).collect();
        // Q8_0: a scale in half precision and 32 signed bytes a block. The
        // weights the blocks hold are what the products are checked with.
        let (mut bytes, mut held) = (Vec::new(), Vec::new());
        for block in weights.chunks(32) {
            let max = block.iter().fold(0.0f32, |max, w| max.max(w.abs()));
            let scale = f32_to_f16(max / 127.0);
            bytes.extend_from_slice(&scale.to_le_bytes());
            for &weight in block {
                let q = (weight / f16_to_f32(scale)).round().clamp(-127.0, 127.0) as i8;
                bytes.push(q as u8);
                held.push(f32::from(q) * f16_to_f32(scale));
            }
        }
        let projector = file(|builder| {
            vision(builder);
            builder.tensor("mm.q.weight", &[cols as u64, outputs as u64], 8, bytes);
        })
        .unwrap();
        let linear = projector.linear("mm.q", outputs, cols).unwrap();
        for n in [3, 40] {
            let x: Vec<f32> = (0..n * cols)
                .map(|i| match i % 32 {
                    0 => 1000.0,
                    _ => value(i * 3 + 1) * 4.0,
                })
                .collect();
            let (mut engine, mut vit) = (vec![0.0; n * outputs], vec![0.0; n * outputs]);
            projector.multiply(&x, cols, &mut [(&linear, &mut engine)]);
            super::super::vit::multiply(&projector, &x, cols, &mut [(&linear, &mut vit)]);
            for r in 0..n {
                for o in 0..outputs {
                    let terms = (0..cols)
                        .map(|i| f64::from(x[r * cols + i]) * f64::from(held[o * cols + i]));
                    let expected: f64 = terms.clone().sum();
                    // What floats can be off by, and 16 bits, which is 0.4 at
                    // most. The small values lost to 8 bits come to about 6.
                    let (row, weights) = (&x[r * cols..][..cols], &held[o * cols..][..cols]);
                    let rounding = gemm::rounding(&projector, row, weights);
                    let allowed = 1e-5 * terms.map(f64::abs).sum::<f64>() + f64::from(rounding);
                    for got in [engine[r * outputs + o], vit[r * outputs + o]] {
                        let error = (f64::from(got) - expected).abs();
                        assert!(error < allowed, "{n} rows: {got} for {expected}");
                    }
                }
            }
        }
    }

    /// A synthesizer whose kind is under `key`, with Soprano's settings.
    fn synth_of(builder: &mut Builder, key: &str, kind: &str) {
        builder.bool("clip.has_gen_audio_encoder", true);
        builder.string(key, kind);
        for (key, value) in [
            ("embedding_length", 768),
            ("feed_forward_length", 2304),
            ("block_count", 8),
            ("attention.head_count", 1),
            ("projection_dim", 512),
        ] {
            builder.u32(&format!("clip.gen.audio.{key}"), value);
        }
    }

    #[test]
    fn a_file_may_make_sound() {
        // A synthesizer alone.
        let projector =
            file(|builder| synth_of(builder, "clip.gen.audio.projector_type", "soprano")).unwrap();
        assert!(!projector.reads(Kind::Image) && !projector.reads(Kind::Sound));
        let synth = projector.synth().unwrap();
        assert_eq!(
            (
                synth.projector.as_str(),
                synth.width,
                synth.n_ff,
                synth.layers
            ),
            ("soprano", 768, 2304, 8)
        );
        assert_eq!((synth.heads, synth.output, synth.eps), (1, 512, 1e-6));
        // Beside an encoder of speakers, each side with a kind of its own.
        let both = file(|builder| {
            synth_of(builder, "clip.gen.audio.projector_type", "qwen3tts_gen");
            builder.bool("clip.has_audio_encoder", true);
            builder.string("clip.audio.projector_type", "qwen3tts_spkenc");
            for (key, value) in [
                ("embedding_length", 16),
                ("feed_forward_length", 32),
                ("block_count", 2),
                ("attention.head_count", 2),
            ] {
                builder.u32(&format!("clip.audio.{key}"), value);
            }
        })
        .unwrap();
        let sound = both.settings(Kind::Sound).unwrap();
        assert_eq!(sound.projector, "qwen3tts_spkenc");
        assert_eq!(both.synth().unwrap().projector, "qwen3tts_gen");
        // One kind for the whole file, as llama.cpp reads it first.
        let shared = file(|builder| synth_of(builder, "clip.projector_type", "kokoro")).unwrap();
        assert_eq!(shared.synth().unwrap().projector, "kokoro");
        // Numbers it lacks are zero: its kind decides whether that will do.
        let bare = file(|builder| {
            builder.bool("clip.has_gen_audio_encoder", true);
            builder.string("clip.gen.audio.projector_type", "made_up_gen");
        })
        .unwrap();
        assert_eq!(bare.synth().unwrap().width, 0);
        // But one without a kind is a broken file.
        let error = file(|builder| {
            builder.bool("clip.has_gen_audio_encoder", true);
        })
        .err()
        .unwrap();
        assert!(matches!(error, Error::Format(_)), "{error}");
    }

    #[test]
    fn files_that_are_no_encoders_are_refused() {
        assert!(file(|_| {}).is_err());
        let mut builder = Builder::new();
        builder.string("general.architecture", "llama");
        assert!(Projector::from_gguf(Gguf::from_bytes(builder.build()).unwrap(), 1).is_err());
        // Settings that are missing or out of range.
        assert!(file(|builder| settings_of(builder, 0)).is_err());
        assert!(
            file(|builder| {
                builder.bool("clip.has_audio_encoder", true);
            })
            .is_err()
        );
    }
}
