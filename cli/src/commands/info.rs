//! `smallm info` and `smallm tokenize`: look inside a model.

use smallm::chat::Template;
use smallm::gguf::{Gguf, Value, ValueType};
use smallm::model::{DeltaKind, LayerSpec, Mixer, Passes};
use smallm::tokenizer::Kind;

use super::{describe, human_count, load_model, main_weight_type, packing};
use crate::args::{self, Args, Spec, switch};
use crate::models::{self, human_bytes};

const INFO_SPECS: [Spec; 2] = [
    switch(
        "metadata",
        Some('m'),
        "List every metadata entry in the file",
    ),
    switch(
        "tensors",
        None,
        "List every tensor with its format and shape",
    ),
];

pub fn help() -> String {
    format!(
        "Usage: smallm info <model> [options]\n\n\
         Shows what a model is: its size, shape, format and tokenizer, or the\n\
         encoders of a file of them (an mmproj file).\n\n\
         Options:\n{}",
        args::describe(&INFO_SPECS)
    )
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &INFO_SPECS)?;
    let name = args
        .positional(0)
        .ok_or("which model? Usage: smallm info <model>")?;
    let path = models::resolve(name)?;
    let file = Gguf::open(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    if file.get_str("general.architecture") == Some("clip") {
        describe_encoders(&path, &file);
        list_entries(&file, &args);
        return Ok(());
    }
    drop(file);
    let loaded = load_model(name, &args)?;
    let model = &loaded.model;
    let (config, file, tokenizer) = (model.config(), model.gguf(), model.tokenizer());

    let row = |label: &str, value: String| println!("{label:<14}{value}");
    row("model", describe(model));
    row("architecture", config.arch.clone());
    row("parameters", human_count(model.n_params()));
    row("file size", human_bytes(model.file_size() as u64));
    let (packing, most) = (packing(model.gguf()), main_weight_type(model.gguf()));
    row(
        "weights",
        match packing == most {
            true => most.to_string(),
            false => format!("{packing}, most of them {most}"),
        },
    );
    row("layers", config.n_layer.to_string());
    if let Some(cross) = &model.weights().extras.cross {
        let encoder = match &cross.encoder {
            Some(encoder) => format!("{} layers that read the prompt", encoder.n_layer()),
            None => "in a file of its own (--mmproj), which hears".to_string(),
        };
        row("encoder", encoder);
    }
    if let Some(decision) = &config.decision {
        let family = decision.family.name();
        row(
            "decisions",
            format!("scores the options of questions ({family})"),
        );
    }
    if model.is_speech() {
        row("speech", "the text side of a speech model".to_string());
    }
    if let Some(diffusion) = &config.diffusion {
        let how = match diffusion.blocks {
            true => "in blocks",
            false => "as a whole",
        };
        row("diffusion", format!("fills in an answer {how}"));
    }
    let dense = config
        .layers
        .iter()
        .filter(|layer| layer.n_ff_expert == 0)
        .map(|layer| layer.n_ff);
    row(
        "width",
        format!("{} (feed-forward {})", config.n_embd, spread(dense)),
    );
    if let Some(routing) = &config.routing {
        let layers = config.layers.iter().filter(|layer| layer.n_ff_expert > 0);
        row(
            "experts",
            format!(
                "{} of {} per token, each {} wide, in {} layers",
                routing.used,
                routing.count,
                spread(layers.clone().map(|layer| layer.n_ff_expert)),
                layers.count()
            ),
        );
    }
    let attention: Vec<&LayerSpec> = config
        .layers
        .iter()
        .filter(|layer| layer.mixer == Mixer::Attention)
        .collect();
    if !attention.is_empty() {
        let heads = spread(attention.iter().map(|layer| layer.n_head));
        let widths = spread(attention.iter().map(|layer| layer.head_dim));
        let kv_heads = spread(attention.iter().map(|layer| layer.n_head_kv));
        let shape = match &attention[0].mla {
            // Latent attention caches a latent and one shared key per
            // position, which every head's key and value come from.
            Some(mla) => {
                let kind = match attention[0].rope_dims {
                    0 => "shared",
                    _ => "rotary",
                };
                format!(
                    "{heads} heads, keys of {} and values of {}, from a latent of {} and a {kind} key of {}",
                    mla.key_dims(),
                    mla.value_dims,
                    mla.kv_rank,
                    mla.shared_dims
                )
            }
            None => format!("{heads} heads of {widths}, {kv_heads} key/value heads"),
        };
        row("attention", shape);
    }
    let (n_attention, n_conv) = config.mixers();
    if n_conv > 0 {
        row(
            "blocks",
            format!("{n_attention} attention, {n_conv} short convolution"),
        );
    }
    let both = attention.iter().filter(|layer| layer.convolves()).count();
    if both > 0 {
        row(
            "blocks",
            format!("{n_attention} attention, {both} with a short convolution beside it"),
        );
    }
    let delta = config.layers.iter().filter_map(|layer| match layer.mixer {
        Mixer::DeltaNet(shape) => Some(shape),
        _ => None,
    });
    if let Some(shape) = delta.clone().next() {
        let kind = match shape.kind {
            DeltaKind::Gated => "gated delta net",
            DeltaKind::Kimi { .. } => "delta attention",
            DeltaKind::Products { .. } => "gated delta product",
        };
        row(
            "blocks",
            format!("{n_attention} attention, {} {kind}", delta.count()),
        );
        row(
            "state",
            format!(
                "{} heads of {} by {} floats",
                shape.heads, shape.value_width, shape.width
            ),
        );
    }
    let mamba = config.layers.iter().filter_map(LayerSpec::ssm);
    if let Some(ssm) = mamba.clone().next() {
        let kind = if ssm.mamba2 { "Mamba 2" } else { "Mamba" };
        row(
            "blocks",
            format!("{n_attention} attention, {} {kind}", mamba.count()),
        );
        row(
            "state",
            format!(
                "{} channels in {} heads, {} floats of state each",
                ssm.inner,
                ssm.heads(),
                ssm.state
            ),
        );
    }
    let lightning = config.layers.iter().filter_map(|layer| match layer.mixer {
        Mixer::Lightning(shape) => Some(shape),
        _ => None,
    });
    if let Some(shape) = lightning.clone().next() {
        let count = lightning.count();
        row(
            "blocks",
            format!("{n_attention} attention, {count} lightning attention"),
        );
        row(
            "state",
            format!(
                "{} heads of {} by {} floats",
                shape.heads, shape.width, shape.width
            ),
        );
    }
    if let Some(rwkv) = &config.rwkv {
        let version = match config.layers.first().map(|layer| layer.mixer) {
            Some(Mixer::Rwkv6) => "RWKV-6",
            _ => "RWKV-7",
        };
        row(
            "blocks",
            format!(
                "{} {version}, {} heads of {} with a recurrent state",
                config.n_layer,
                config.n_embd / rwkv.head_size,
                rwkv.head_size
            ),
        );
    }
    let windowed: Vec<usize> = attention
        .iter()
        .filter(|layer| layer.window > 0)
        .map(|layer| layer.window)
        .collect();
    if let Some(window) = windowed.first() {
        row(
            "window",
            format!(
                "{window} positions in {} of {} attention layers",
                windowed.len(),
                attention.len()
            ),
        );
    }
    // Inkling 2 Mini runs some of its layers more than once.
    if let Some(lp) = config.inkling.and_then(|inkling| inkling.looped) {
        row(
            "loop",
            format!(
                "layers {} to {} run {} times",
                lp.start,
                lp.end - 1,
                lp.passes
            ),
        );
    }
    match config.passes {
        Some(Passes::Repeated { blocks, .. }) => row(
            "loop",
            format!("{blocks} blocks run {} times", config.n_layer / blocks),
        ),
        Some(Passes::Hierarchy { blocks, cycles }) => row(
            "loop",
            format!("two stacks of {blocks} blocks, one run {cycles} times per run of the other"),
        ),
        None => {}
    }
    if let Some(switch) = &config.switch {
        row(
            "adapters",
            format!(
                "{} of rank {}, switched by tokens",
                switch.adapters, switch.rank
            ),
        );
    }
    let sharing = attention
        .iter()
        .filter(|layer| layer.kv_source.is_some())
        .count();
    if sharing > 0 {
        row(
            "cache",
            format!("{sharing} layers read the keys and values of earlier ones"),
        );
    }
    row(
        "context",
        format!("{} tokens in training", config.n_ctx_train),
    );
    let kind = match tokenizer.kind() {
        Kind::SentencePiece => "SentencePiece".to_string(),
        Kind::Bpe => format!("BPE ({})", tokenizer.pre_tokenizer().0),
        Kind::WordPiece => "WordPiece".to_string(),
        Kind::Unigram => "Unigram".to_string(),
        Kind::Rwkv => "RWKV World".to_string(),
        Kind::Plamo => "PLaMo".to_string(),
    };
    row(
        "tokenizer",
        format!("{kind}, {} tokens", tokenizer.n_tokens()),
    );
    let template = match model.chat_template() {
        None => "none (plain completion)".to_string(),
        Some(jinja) => match (model.chat_format(), Template::detect(jinja)) {
            (Some(format), Some(template)) if format.name() != template.name() => {
                format!("{} (like {})", format.name(), template.name())
            }
            (Some(format), _) => format.name().to_string(),
            (None, _) => "not recognized (use --template or --raw)".to_string(),
        },
    };
    row("chat format", template);
    row(
        "loaded in",
        format!("{:.1} ms", loaded.load_time.as_secs_f64() * 1e3),
    );

    list_entries(file, &args);
    Ok(())
}

/// The metadata and the tensors of a file, where the options ask for them.
fn list_entries(file: &Gguf, args: &Args) {
    if args.has("metadata") {
        println!("\nmetadata (GGUF version {}):", file.version());
        for (key, value) in file.entries() {
            println!("  {key} = {}", show_value(&value));
        }
    }
    if args.has("tensors") {
        println!("\ntensors:");
        for tensor in file.tensors() {
            let shape: Vec<String> = tensor.dims.iter().map(usize::to_string).collect();
            println!(
                "  {:<44} {:<8} [{}]",
                tensor.name,
                tensor.type_name(),
                shape.join(", ")
            );
        }
    }
}

/// What a file of encoders holds (llama.cpp's `clip` files, made for
/// `--mmproj`): each kind of encoder by its projector and shape, and
/// whether this engine reads it, and the synthesizer of a text-to-speech
/// model, and whether this engine runs it.
fn describe_encoders(path: &std::path::Path, file: &Gguf) {
    use smallm::media::Projector;
    use smallm::media::synth::Synth;
    let row = |label: &str, value: String| println!("{label:<14}{value}");
    let name = file.get_str("general.name").unwrap_or("unnamed");
    let size = std::fs::metadata(path).map_or(0, |meta| meta.len());
    let weights: usize = file
        .tensors()
        .iter()
        .map(|tensor| tensor.n_elements())
        .sum();
    row(
        "encoders",
        format!(
            "{name} ({} parameters, {})",
            human_count(weights as u64),
            human_bytes(size)
        ),
    );
    let shared = file.get_str("clip.projector_type");
    for (kind, label, has) in [
        ("vision", "images", "clip.has_vision_encoder"),
        ("audio", "sounds", "clip.has_audio_encoder"),
    ] {
        if file.get_bool(has) != Some(true) {
            continue;
        }
        let key = |suffix: &str| format!("clip.{kind}.{suffix}");
        let number = |suffix: &str| file.get_usize(&key(suffix)).unwrap_or(0);
        let projector = file
            .get_str(&key("projector_type"))
            .or(shared)
            .unwrap_or("unknown");
        let mut shape = format!(
            "{projector}: {} blocks of {}, {} heads",
            number("block_count"),
            number("embedding_length"),
            number("attention.head_count")
        );
        if kind == "vision" && number("patch_size") > 0 {
            shape.push_str(&format!(", patches of {}", number("patch_size")));
        }
        shape.push_str(&format!(
            ", rows of {} for the model",
            number("projection_dim")
        ));
        row(label, shape);
    }
    if file.get_bool("clip.has_gen_audio_encoder") == Some(true) {
        let key = |suffix: &str| format!("clip.gen.audio.{suffix}");
        let number = |suffix: &str| file.get_usize(&key(suffix)).unwrap_or(0);
        let kind = shared
            .or_else(|| file.get_str(&key("projector_type")))
            .unwrap_or("unknown");
        row(
            "speech",
            format!(
                "{kind}: a synthesizer of {} blocks of {}, from rows of {} of the model",
                number("block_count"),
                number("embedding_length"),
                number("projection_dim")
            ),
        );
    }
    let projector = match Projector::open(path) {
        Ok(projector) => projector,
        Err(error) => return row("read", format!("not by this engine yet: {error}")),
    };
    let kinds: Vec<&str> = [
        (smallm::media::Kind::Image, "images"),
        (smallm::media::Kind::Sound, "sounds"),
    ]
    .into_iter()
    .filter(|(kind, _)| projector.reads(*kind))
    .map(|(_, label)| label)
    .collect();
    // llama.cpp names the encoders that read a voice to clone by their ends.
    let sounds = projector.settings(smallm::media::Kind::Sound);
    if sounds.is_some_and(|sounds| sounds.projector.ends_with("_spkenc")) {
        let read = "a recording of a voice to speak in, which smallm speak takes with --voice";
        row("read", read.to_string());
    } else if !kinds.is_empty() {
        let mut read = format!(
            "{}, with --mmproj beside the model they were made for",
            kinds.join(" and ")
        );
        if let Some(why) = projector.unseen() {
            read.push_str(&format!(". Not its images: {why}"));
        }
        row("read", read);
    }
    if projector.synth().is_some() {
        let spoken = match Synth::bind(&projector) {
            Ok(_) => "with smallm speak --mmproj beside the model it was made for".to_string(),
            Err(error) => format!("not by this engine yet: {error}"),
        };
        row("spoken", spoken);
    }
}

/// Shows a per-layer size: one number when every layer agrees, otherwise
/// the smallest and the largest.
fn spread(values: impl Iterator<Item = usize>) -> String {
    let (low, high) = values.fold((usize::MAX, 0), |(low, high), value| {
        (low.min(value), high.max(value))
    });
    match (low, high) {
        (usize::MAX, _) => "none".to_string(),
        (low, high) if low == high => low.to_string(),
        (low, high) => format!("{low} to {high}"),
    }
}

/// Formats a metadata value on one line. Long strings and arrays are cut.
fn show_value(value: &Value<'_>) -> String {
    const LIMIT: usize = 80;
    match value {
        Value::Str(bytes) => {
            let text = String::from_utf8_lossy(bytes).replace('\n', "\\n");
            if text.chars().count() > LIMIT {
                format!(
                    "\"{}...\" ({} bytes)",
                    text.chars().take(LIMIT).collect::<String>(),
                    bytes.len()
                )
            } else {
                format!("\"{text}\"")
            }
        }
        Value::Array(array) => {
            let shown = array.len().min(6);
            let items: Vec<String> = if array.elem_type() == ValueType::String {
                array
                    .strings()
                    .take(shown)
                    .map(|s| format!("{:?}", String::from_utf8_lossy(s)))
                    .collect()
            } else {
                (0..shown)
                    .filter_map(|index| array.number(index))
                    .map(|number| number.to_string())
                    .collect()
            };
            let more = if array.len() > shown { ", ..." } else { "" };
            format!(
                "[{}{more}] ({} {} values)",
                items.join(", "),
                array.len(),
                array.elem_type().name()
            )
        }
        Value::Bool(v) => v.to_string(),
        Value::F32(v) => v.to_string(),
        Value::F64(v) => v.to_string(),
        Value::U8(v) => v.to_string(),
        Value::I8(v) => v.to_string(),
        Value::U16(v) => v.to_string(),
        Value::I16(v) => v.to_string(),
        Value::U32(v) => v.to_string(),
        Value::I32(v) => v.to_string(),
        Value::U64(v) => v.to_string(),
        Value::I64(v) => v.to_string(),
    }
}

const TOKENIZE_SPECS: [Spec; 2] = [
    switch(
        "no-special",
        None,
        "Do not add the beginning token or parse control tokens",
    ),
    switch("ids", None, "Print only the token ids, on one line"),
];

pub fn tokenize_help() -> String {
    format!(
        "Usage: smallm tokenize <model> <text> [options]\n\n\
         Shows the tokens a model reads a text as.\n\n\
         Options:\n{}",
        args::describe(&TOKENIZE_SPECS)
    )
}

pub fn tokenize(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &TOKENIZE_SPECS)?;
    let name = args
        .positional(0)
        .ok_or("which model? Usage: smallm tokenize <model> <text>")?;
    let text = args.rest(1).join(" ");
    let loaded = load_model(name, &args)?;
    let tokenizer = loaded.model.tokenizer();
    let special = !args.has("no-special");
    let tokens = tokenizer.encode(&text, special, special);
    if args.has("ids") {
        let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
        println!("{}", ids.join(" "));
        return Ok(());
    }
    for token in &tokens {
        let mut piece = Vec::new();
        tokenizer.append_piece(*token, true, &mut piece);
        println!("{token:>8}  {:?}", String::from_utf8_lossy(&piece));
    }
    println!("{} tokens", tokens.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_strings_are_cut() {
        let short = show_value(&Value::Str(b"llama"));
        assert_eq!(short, "\"llama\"");
        let long = "x".repeat(200);
        let shown = show_value(&Value::Str(long.as_bytes()));
        assert!(
            shown.len() < 120 && shown.ends_with("(200 bytes)"),
            "{shown}"
        );
        assert_eq!(show_value(&Value::Str(b"a\nb")), "\"a\\nb\"");
        assert_eq!(show_value(&Value::U32(7)), "7");
        assert_eq!(show_value(&Value::Bool(true)), "true");
    }
}
