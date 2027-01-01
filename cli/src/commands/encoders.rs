//! The encoders of images and sounds: llama.cpp's `mmproj` files, which a
//! model sees and hears through.
//!
//! `--mmproj` names a model's file. Without, one is looked for next to the
//! model: the one `smallm pull` saved with it, `<model>.mmproj.gguf`, or
//! else an mmproj file whose encoder makes rows as wide as the model reads
//! and whose name is that of the model ([`Name`]). Their blocks run on a
//! graphics card where one can and has room for them besides the model
//! ([`Place`]), and the rest of an encoder on the CPU.
//!
//! A text-to-speech model's file holds its synthesizer, which makes the
//! sound of what the model writes. [`find_synth`] finds it the same way.

use std::cmp::Reverse;
use std::path::{Path, PathBuf};

use smallm::gguf::Gguf;
use smallm::gpu::DeviceChoice;
use smallm::media::{Kind, Projector};
use smallm::{Model, Session};

use crate::args::Args;
use crate::models;

/// The encoders of `kind` of the model at `path`, found next to it: the
/// ones `smallm pull` saved, or else an mmproj file in the same folder
/// whose encoder of that kind fits the model, as its name does.
pub fn find(path: &Path, model: &Model, kind: Kind) -> Option<PathBuf> {
    find_by(path, &|file| fits(file, model, kind))
}

/// The file of the synthesizer of the model at `path`, found next to it as
/// [`find`] finds encoders: one whose `clip.has_gen_audio_encoder` is set.
/// Its kind and its fit are checked when it is opened.
pub fn find_synth(path: &Path) -> Option<PathBuf> {
    find_by(path, &is_synth)
}

/// Whether the mmproj file at `path` has a synthesizer.
pub fn is_synth(path: &Path) -> bool {
    let file = Gguf::open(path);
    file.is_ok_and(|file| file.get_bool("clip.has_gen_audio_encoder") == Some(true))
}

/// The file next to the model at `path` that `fits` takes: the one `smallm
/// pull` saved, or else the mmproj file whose name is most like the
/// model's.
fn find_by(path: &Path, fits: &dyn Fn(&Path) -> bool) -> Option<PathBuf> {
    let own = models::encoders_beside(path);
    if own.is_file() && fits(&own) {
        return Some(own);
    }
    let folder = folder_of(path);
    let is_alone = models::in_folder(folder).len() == 1;
    let files = models::encoder_files(folder);
    let names: Vec<String> = files.iter().map(|file| name_of(file)).collect();
    let order = by_name(&name_of(path), &names, is_alone);
    let mut files = order.into_iter().map(|at| &files[at]);
    files.find(|file| fits(file)).cloned()
}

fn folder_of(path: &Path) -> &Path {
    let folder = path.parent().filter(|dir| !dir.as_os_str().is_empty());
    folder.unwrap_or(Path::new("."))
}

fn name_of(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

/// Which of the `files` may be the encoders of `model`, by their names, the
/// likeliest first. `is_alone` says that there is no other model next to them.
///
/// A file that is named after the model comes before one that says nothing of
/// a model, such as `mmproj-F16.gguf`. One of another name counts only where
/// there is nothing to mix up: a single file next to a single model.
fn by_name(model: &str, files: &[String], is_alone: bool) -> Vec<usize> {
    let name = Name::of(model);
    // The start that two file names have in common tells apart files of one
    // name: those in the model's own format come first.
    let start = |file: &str| {
        let bare = |name: &str| name.to_lowercase().replace("mmproj", "");
        let (file, model) = (bare(file), bare(model));
        let file = file.trim_start_matches(['-', '_', '.']).chars();
        file.zip(model.chars()).take_while(|(a, b)| a == b).count()
    };
    let mut found: Vec<_> = files
        .iter()
        .enumerate()
        .filter_map(|(at, file)| {
            let shared = match name.shared(&Name::of(file)) {
                None if files.len() == 1 && is_alone => (0, 0),
                shared => shared?,
            };
            Some((shared, start(file), at))
        })
        .collect();
    found.sort_by_key(|&(shared, start, at)| (Reverse(shared), Reverse(start), at));
    found.into_iter().map(|(_, _, at)| at).collect()
}

/// What the name of a file says of its model.
///
/// Its words are in lower case, without `mmproj` and the like, up to the first
/// that is a number format: `Qwen3VL-2B-Instruct-Q4_K_M.gguf` has `qwen3vl`,
/// `2b` and `instruct`. A version such as `4.6` or `1_0` is one word.
#[derive(Debug, PartialEq, Eq)]
struct Name(Vec<String>);

impl Name {
    fn of(file: &str) -> Name {
        let lower = file.to_lowercase();
        let mut chars: Vec<char> = lower.trim_end_matches(".gguf").chars().collect();
        // A dot or an underscore between two digits is that of a version.
        for at in 1..chars.len().saturating_sub(1) {
            let within = chars[at - 1].is_ascii_digit() && chars[at + 1].is_ascii_digit();
            if within && matches!(chars[at], '.' | '_') {
                chars[at] = ',';
            }
        }
        let text: String = chars.into_iter().collect();
        let words = text.split(['-', '_', '.', ' ']);
        let says_nothing = |word: &&str| ["", "mmproj", "model", "ggml"].contains(word);
        let words = words.take_while(|word| !is_format(word));
        let words = words.filter(|word| !says_nothing(word));
        Name(words.map(str::to_string).collect())
    }

    /// How much two names have in common if they may be those of one model, and
    /// how much more the longer one says, as a number that is larger the less that
    /// is.
    ///
    /// All of the shorter name has to be in the longer one, in the same order.
    /// It may be written in one word there: `qwen3-vl` and `qwen3vl` are the
    /// same. What the longer one has besides, such as who made the file or the
    /// number of its weights, must not make another model of it.
    fn shared(&self, other: &Name) -> Option<(usize, isize)> {
        if self.0.is_empty() || other.0.is_empty() {
            return Some((0, 0));
        }
        let (short, long) = match self.0.concat().len() <= other.0.concat().len() {
            true => (self, other),
            false => (other, self),
        };
        let short = short.0.concat();
        let more = long.0.concat().len() - short.len();
        long.is_said(&short)
            .then_some((short.len(), -(more as isize)))
    }

    /// Whether `name` can be made of words of this one, in order, where those
    /// that are left out say nothing of another model.
    fn is_said(&self, name: &str) -> bool {
        // How far into `name` the words so far can reach.
        let mut ends = vec![0];
        for word in &self.0 {
            let next = |&end: &usize| name[end..].starts_with(word).then_some(end + word.len());
            let further: Vec<usize> = ends.iter().filter_map(next).collect();
            if tells_apart(word) {
                ends.clear();
            }
            ends.extend(further);
        }
        ends.contains(&name.len())
    }
}

/// Whether a word is a number format, as in `Q4_K_M`, `IQ3_M`, `BF16`, `MXFP4`,
/// `INT4` and `8bit`. The numbers of one are joined by a comma here.
fn is_format(word: &str) -> bool {
    let digits = |text: &str| text.chars().all(|c| c.is_ascii_digit() || c == ',');
    if let Some(bits) = word.strip_suffix("bit") {
        return !bits.is_empty() && digits(bits);
    }
    let at = word.find(|c: char| c.is_ascii_digit());
    let (kind, number) = word.split_at(at.unwrap_or(word.len()));
    let number = number.split(',').next().unwrap_or_default();
    match kind {
        "q" | "iq" | "tq" | "ptq" | "pq" | "int" => number.len() == 1,
        "f" | "bf" | "fp" | "nvfp" | "mxfp" => ["4", "8", "16", "32", "64"].contains(&number),
        _ => false,
    }
}

/// Whether a word that only one of two names has makes them two models: a
/// version, or a word for what a model is for.
fn tells_apart(word: &str) -> bool {
    const USES: [&str; 22] = [
        "vl",
        "vlm",
        "v",
        "o",
        "vision",
        "image",
        "audio",
        "speech",
        "voice",
        "asr",
        "stt",
        "tts",
        "ocr",
        "omni",
        "realtime",
        "music",
        "coder",
        "code",
        "math",
        "embedding",
        "reranker",
        "guard",
    ];
    let number = word.strip_prefix('v').unwrap_or(word);
    let is_number = !number.is_empty() && number.chars().all(|c| c.is_ascii_digit() || c == ',');
    // One of four digits or more is a date.
    let is_version = is_number && number.split(',').all(|part| part.len() < 4);
    is_version || USES.contains(&word)
}

/// Whether the mmproj file at `path` has an encoder of `kind` whose rows
/// are as wide as `model` reads them, from its settings alone. Qwen3-VL's
/// rows of images are wider than its projection, by the blocks that add
/// more of them.
fn fits(path: &Path, model: &Model, kind: Kind) -> bool {
    let Ok(file) = Gguf::open(path) else {
        return false;
    };
    let (has, prefix, width) = match kind {
        Kind::Image => (
            "clip.has_vision_encoder",
            "vision",
            model.config().media_width(),
        ),
        Kind::Sound => ("clip.has_audio_encoder", "audio", model.config().n_embd),
    };
    let projection = file.get_usize(&format!("clip.{prefix}.projection_dim"));
    let deepstack = file.get_array("clip.vision.is_deepstack_layers");
    let added = match kind {
        Kind::Image => deepstack.map_or(0, |flags| {
            (0..flags.len())
                .filter(|&i| flags.number(i).is_some_and(|value| value != 0.0))
                .count()
        }),
        Kind::Sound => 0,
    };
    let has = file.get_bool(has).unwrap_or(false);
    has && projection.is_some_and(|projection| projection * (1 + added) == width)
}

/// The mmproj file of the model the user named as `name`, with an encoder
/// of `kind`: `--mmproj`, or one found next to the model. `None` when there
/// is none, which is an error when `needed`.
pub fn path(
    args: &Args,
    name: &str,
    model: &Model,
    kind: Kind,
    needed: bool,
) -> Result<Option<PathBuf>, String> {
    if let Some(path) = args.get("mmproj") {
        return Ok(Some(PathBuf::from(path)));
    }
    let beside = models::resolve(name)?;
    match find(&beside, model, kind) {
        Some(path) => Ok(Some(path)),
        None if needed => {
            let kind_name = kind.name();
            // One that would fit has the name of another model.
            let mut files = models::encoder_files(folder_of(&beside)).into_iter();
            Err(match files.find(|file| fits(file, model, kind)) {
                Some(file) => format!(
                    "no encoder of {kind_name}s with the name of the model was found next to it. \
                     If {} is made for it, say so with --mmproj",
                    file.display()
                ),
                None => format!(
                    "no encoder of {kind_name}s was found next to the model. Give its mmproj \
                     file with --mmproj"
                ),
            })
        }
        None => Ok(None),
    }
}

/// The threads that encoders run on: those that read prompts.
pub fn threads(args: &Args) -> Result<usize, String> {
    Ok(args
        .count("threads-batch")?
        .or(args.count("threads")?)
        .unwrap_or(0))
}

/// The devices that may run encoders: those of `--mmproj-device`, or else of
/// `--device`, and none with `--no-mmproj-offload`.
fn device(args: &Args) -> Result<DeviceChoice, String> {
    match args.get("mmproj-device") {
        _ if args.has("no-mmproj-offload") => Ok(DeviceChoice::Cpu),
        Some(named) => super::devices_named("mmproj-device", named),
        None => super::device_option(args),
    }
}

/// Where encoders run.
pub struct Place {
    /// Threads on the CPU, zero for every core.
    threads: usize,
    /// The graphics cards that may run their blocks.
    device: DeviceChoice,
    /// Bytes that have to stay free there for the model's conversations.
    spare: u64,
}

impl Place {
    /// What the options say. `session` is the one that reads what the encoders make,
    /// and `count` the conversations that are to fill a whole context.
    pub fn of(args: &Args, session: &Session, count: usize) -> Result<Place, String> {
        Ok(Place {
            threads: threads(args)?,
            device: device(args)?,
            spare: session.device_growth() * count as u64,
        })
    }

    /// Opens the encoders at `path` to run there.
    pub fn open(&self, path: &Path) -> Result<Projector, String> {
        let shown = path.display();
        let file = Gguf::open(path).map_err(|error| format!("{shown}: {error}"))?;
        let projector = Projector::from_gguf(file, self.threads);
        let projector = projector.map_err(|error| format!("{shown}: {error}"))?;
        Ok(projector.run_on(self.device.clone(), self.spare))
    }
}

/// Opens the encoders at `path` for `model`. Those of images must make rows
/// as wide as the model reads. Sounds are held to that as they are heard.
pub fn open(path: &Path, model: &Model, place: &Place) -> Result<Projector, String> {
    let projector = place.open(path)?;
    let suits = projector.suits(model);
    suits.map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(projector)
}

/// Why `session` cannot read the rows of images and sounds, if it runs on a GPU
/// that cannot.
pub fn refused(session: &Session) -> Option<String> {
    let error = session.takes_media().err();
    let error = error.filter(|_| !session.places().is_empty());
    error.map(|error| format!("{error}. Start with --device cpu"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::value;
    use crate::commands::sound;
    use crate::names;

    /// By our names and by llama.cpp's, and by its variables.
    #[test]
    fn encoders_may_run_elsewhere_than_the_model() {
        let specs = [
            value("device", None, ""),
            sound::MMPROJ_DEVICE,
            sound::NO_MMPROJ_OFFLOAD,
        ];
        let chosen = |words: &str, variables: &[(&str, &str)]| {
            let words = words.split_whitespace().map(str::to_string);
            let variables = variables
                .iter()
                .map(|(name, value)| (name.to_string(), value.to_string()));
            let args = Args::parse_with(words, &specs, names::variables(variables));
            match device(&args.unwrap()) {
                Ok(DeviceChoice::Cpu) => "cpu".to_string(),
                Ok(DeviceChoice::Auto) => "auto".to_string(),
                Ok(DeviceChoice::Devices(_)) => "cards".to_string(),
                Err(error) => error,
            }
        };
        for (words, expected) in [
            ("", "auto"),
            ("--mmproj-offload", "auto"),
            ("--device cpu", "cpu"),
            ("-dev none -mmdev auto", "auto"),
            ("--mmproj-device none", "cpu"),
            ("--mmproj-device auto --no-mmproj-offload", "cpu"),
        ] {
            assert_eq!(chosen(words, &[]), expected, "{words}");
        }
        for (name, value, expected) in [
            ("LLAMA_ARG_MMPROJ_OFFLOAD", "0", "cpu"),
            ("LLAMA_ARG_MMPROJ_OFFLOAD", "1", "auto"),
            ("MTMD_BACKEND_DEVICE", "none", "cpu"),
        ] {
            assert_eq!(chosen("", &[(name, value)]), expected, "{name}={value}");
        }
        let error = chosen("--mmproj-device 99", &[]);
        assert!(
            error.starts_with("--mmproj-device: there is no GPU '99'"),
            "{error}"
        );
    }

    /// The words of a file's name.
    fn words(file: &str) -> String {
        Name::of(file).0.join(" ")
    }

    /// The file that is taken for the encoders of `model`, if all fit it.
    fn pick<'f>(model: &str, files: &[&'f str]) -> Option<&'f str> {
        let names: Vec<String> = files.iter().map(|file| file.to_string()).collect();
        by_name(model, &names, false).first().map(|&at| files[at])
    }

    #[test]
    fn a_name_ends_where_the_format_begins() {
        for (file, expected) in [
            (
                "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
                "qwen3vl 2b instruct",
            ),
            ("Qwen3VL-2B-Instruct-Q4_K_M.gguf", "qwen3vl 2b instruct"),
            ("deepseek-moe-16b-chat.Q4_K_M.gguf", "deepseek moe 16b chat"),
            ("MiniCPM-OCR-1_0-Q4_K_M.gguf", "minicpm ocr 1,0"),
            ("mmproj-MiniCPM-OCR-1.0-f16-4x.gguf", "minicpm ocr 1,0"),
            ("Mage-VL.mmproj-q8_0.gguf", "mage vl"),
            (
                "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
                "muse glimmer 1,5 30b",
            ),
            ("gpt-oss-20b-MXFP4-00001-of-00002.gguf", "gpt oss 20b"),
            ("Ternary-Bonsai-2-2B-PTQ1_0.gguf", "ternary bonsai 2 2b"),
            ("Llama-3.2-1B-Instruct-IQ3_M.gguf", "llama 3,2 1b instruct"),
            ("PaddleOCR-VL-1.8.gguf", "paddleocr vl 1,8"),
            ("F5-TTS-8bit.gguf", "f5 tts"),
            ("mmproj-F16.gguf", ""),
            ("mmproj-model-f16-12B.gguf", ""),
            ("mmproj.gguf", ""),
        ] {
            assert_eq!(words(file), expected, "{file}");
        }
    }

    #[test]
    fn encoders_go_by_the_name_of_their_model() {
        // As they are named on Hugging Face, all in one folder.
        let pairs = [
            ("DeepSeek-OCR-Q8_0", "mmproj-DeepSeek-OCR-Q8_0"),
            ("deepseek-ocr-2-Q4_K_M", "mmproj-DeepSeek-OCR-2-Q8_0"),
            ("drama-3-2B-Q4_K_M", "drama-3.mmproj-bf16"),
            ("gemma-3n-E2B-it-Q4_K_M", "mmproj-gemma-3n-E2B-it-f16"),
            ("gemma-4-E2B-it-Q4_0", "mmproj-gemma-4-E2B-it-Q8_0"),
            (
                "GLM-ASR-Nano-1.6B-2512-Q4_K",
                "mmproj-GLM-ASR-Nano-2512-Q8_0",
            ),
            (
                "granite-speech-4.1-2b-Q4_K_M",
                "mmproj-granite-speech-4.1-2b-f16",
            ),
            (
                "granite-vision-4.1-4b-Q4_K_M",
                "mmproj-granite-vision-4.1-4b-f16",
            ),
            ("HunyuanOCR-Q8_0", "mmproj-HunyuanOCR-Q8_0"),
            (
                "InternVL3-1B-Instruct-Q8_0",
                "mmproj-InternVL3-1B-Instruct-Q8_0",
            ),
            ("LFM2-VL-450M-Q4_0", "mmproj-LFM2-VL-450M-Q8_0"),
            ("LFM2.5-Audio-1.5B-Q4_0", "mmproj-LFM2.5-Audio-1.5B-Q8_0"),
            ("Mage-VL.Q4_K_S", "Mage-VL.mmproj-q8_0"),
            ("MERaLiON-2-3B-Q4_K_M", "mmproj-MERaLiON-2-3B-f16"),
            ("MiniCPM-OCR-1_0-Q4_K_M", "mmproj-MiniCPM-OCR-1.0-f16-4x"),
            ("MiniCPM-V-4-Q4_K_M", "mmproj-MiniCPM-V-4-f16"),
            ("MiniCPM-V-4.6-Q4_K_M", "mmproj-MiniCPM-V-4.6-Q8_0"),
            ("MobileVLM-1.7B-Q4_K", "mmproj-MobileVLM-1.7B-f16"),
            ("MobileVLM_V2-1.7B-Q4_K", "mmproj-MobileVLM_V2-1.7B-f16"),
            ("PaddleOCR-VL-1.8", "mmproj-PaddleOCR-VL-1.8"),
            ("Qwen3-ASR-0.6B-Q8_0", "mmproj-Qwen3-ASR-0.6B-Q8_0"),
            ("Qwen3.5-0.8B-Q4_K_M", "mmproj-Qwen3.5-0.8B-BF16"),
            (
                "Qwen3VL-2B-Instruct-Q4_K_M",
                "mmproj-Qwen3VL-2B-Instruct-Q8_0",
            ),
            (
                "Youtu-VL-4B-Instruct.Q4_K_M",
                "Youtu-VL-4B-Instruct.mmproj-Q8_0",
            ),
        ];
        let gguf = |name: &str| format!("{name}.gguf");
        let files: Vec<String> = pairs.iter().map(|pair| gguf(pair.1)).collect();
        for (model, encoders) in pairs {
            let first = by_name(&gguf(model), &files, false)[0];
            assert_eq!(files[first], gguf(encoders), "{model}");
        }
        // Models of the same folder that have none.
        for model in [
            "gemma-3-270m-it-Q4_K_M",
            "granite-4.0-h-1b-Q4_K_M",
            "granite-4.1-4b-Q4_K_M",
            "LFM2-8B-A1B-Q4_K_M",
            "Llama-3.2-1B-Instruct-Q4_K_M",
            "Qwen3-0.6B-Q4_K_M",
            "Qwen3-2B-Instruct-Q4_K_M",
        ] {
            assert_eq!(by_name(&gguf(model), &files, false), [], "{model}");
        }
    }

    #[test]
    fn names_may_say_more_or_less() {
        let model = "Qwen3-VL-2B-Instruct-Q4_K_M.gguf";
        let own = "mmproj-Qwen3-VL-2B-Instruct-F16.gguf";
        let joined = "mmproj-Qwen3VL-2B-F16.gguf";
        let plain = "mmproj-F16.gguf";
        let other = "mmproj-Qwen3-VL-2B-Thinking-F16.gguf";
        assert_eq!(pick(model, &[plain, other, joined, own]), Some(own));
        assert_eq!(pick(model, &[plain, other, joined]), Some(joined));
        assert_eq!(pick(model, &[plain, other]), Some(plain));
        assert_eq!(pick(model, &[other]), None);
        // Of two formats, that of the model's own file.
        let small = "mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf";
        assert_eq!(pick(model, &[own, small]), Some(small));
        // One that somebody trained further, and one with its maker's name.
        for model in [
            "Huihui-Qwen3-VL-2B-Instruct-abliterated.i1-Q4_K_M.gguf",
            "Qwen_Qwen3-VL-2B-Instruct-UD-Q4_K_XL.gguf",
        ] {
            assert_eq!(pick(model, &[plain, own]), Some(own), "{model}");
        }
        // A version makes another model, and so does what it is for.
        assert_eq!(
            pick("DeepSeek-OCR-2.gguf", &["mmproj-DeepSeek-OCR.gguf"]),
            None
        );
        assert_eq!(
            pick("MiniCPM-V-4.gguf", &["mmproj-MiniCPM-V-4.6.gguf"]),
            None
        );
        assert_eq!(pick("Qwen3-2B.gguf", &["mmproj-Qwen3-VL-2B.gguf"]), None);
        // A name that says nothing goes with any.
        assert_eq!(pick("model-Q4_K_M.gguf", &[own]), Some(own));
    }

    #[test]
    fn a_foreign_name_counts_where_nothing_can_be_mixed_up() {
        let encoders = "mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf".to_string();
        let model = "Llama-3.2-1B-Instruct-Q4_K_M.gguf";
        let one = std::slice::from_ref(&encoders);
        assert_eq!(by_name(model, one, true), [0]);
        assert_eq!(by_name(model, one, false), []);
        let two = [encoders.clone(), "mmproj-other.gguf".to_string()];
        assert_eq!(by_name(model, &two, true), []);
    }
}
