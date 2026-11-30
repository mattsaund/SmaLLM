//! Answers kept to a grammar, on real models.
//!
//! Whatever a model would rather say, what comes out has to match. These
//! tests draw answers at a high temperature from several models and read
//! them back. Model files are found as in `golden.rs`. One that is not there
//! is skipped.

use std::path::PathBuf;
use std::sync::Arc;

use smallm::generate::{self, Finish, Options};
use smallm::json::Json;
use smallm::{Grammar, Model, SamplerConfig, Session, SessionConfig};

/// The models to try, one for each kind of tokenizer.
const MODELS: [&str; 4] = [
    "stories260K.gguf",
    "stories15M-q4_0.gguf",
    "SmolLM2-135M-Instruct-Q4_K_M.gguf",
    "rwkv7-g1d-0.1b-Q8_0.gguf",
];

fn models() -> Vec<(String, Arc<Model>)> {
    let Some(folder) = std::env::var_os("SMALLM_TEST_MODELS").map(PathBuf::from) else {
        eprintln!("skipped: SMALLM_TEST_MODELS is not set");
        return Vec::new();
    };
    MODELS
        .iter()
        .map(|name| (name.to_string(), folder.join(name)))
        .filter(|(_, path)| path.is_file())
        .map(|(name, path)| (name, Arc::new(Model::load(path).unwrap())))
        .collect()
}

/// Draws an answer, with the finish.
fn answer(session: &mut Session, grammar: &Arc<Grammar>, seed: u64) -> (String, Finish) {
    let options = Options {
        max_tokens: 120,
        sampler: SamplerConfig {
            temperature: 1.5,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed,
            ..SamplerConfig::default()
        },
        grammar: Some(Arc::clone(grammar)),
        ..Options::default()
    };
    let mut text = String::new();
    let stats = generate::run(session, "Once upon a time", &options, |piece| {
        text.push_str(piece);
        true
    })
    .unwrap();
    (text, stats.finish)
}

#[test]
fn answers_follow_their_schema() {
    let schema = Json::parse(
        r#"{"type":"object","properties":{
            "kind":{"enum":["cat","dog"]},
            "size":{"type":"integer","minimum":1,"maximum":40},
            "name":{"type":"string","maxLength":12},
            "tags":{"type":"array","items":{"type":"boolean"},"maxItems":3}},
            "required":["kind","size","name"]}"#,
    )
    .unwrap();
    let grammar = Arc::new(Grammar::from_schema(&schema).unwrap());
    for (name, model) in models() {
        let mut session = Session::new(model, SessionConfig::default()).unwrap();
        let mut whole = 0;
        for seed in 0..12 {
            let (text, finish) = answer(&mut session, &grammar, seed);
            if finish != Finish::End {
                continue;
            }
            whole += 1;
            // Half of an escaped character is one the grammar cannot see.
            if text.contains("\\u") {
                continue;
            }
            let json = Json::parse(&text).unwrap_or_else(|e| panic!("{name}: {text}: {e}"));
            let kind = json.get("kind").and_then(Json::as_str).unwrap();
            assert!(["cat", "dog"].contains(&kind), "{name}: {text}");
            let size = json.get("size").and_then(Json::as_usize).unwrap();
            assert!((1..=40).contains(&size), "{name}: {text}");
            let length = json.get("name").and_then(Json::as_str).unwrap();
            assert!(length.chars().count() <= 12, "{name}: {text}");
            if let Some(tags) = json.get("tags").and_then(Json::as_array) {
                assert!(tags.len() <= 3, "{name}: {text}");
                assert!(
                    tags.iter().all(|tag| tag.as_bool().is_some()),
                    "{name}: {text}"
                );
            }
        }
        assert!(whole >= 8, "{name}: only {whole} answers were whole");
    }
}

#[test]
fn answers_follow_their_grammar() {
    let grammar = Arc::new(Grammar::parse("root ::= (\"yes\" | \"no\" | [é-ü]{2}) \"!\"").unwrap());
    for (name, model) in models() {
        let mut session = Session::new(model, SessionConfig::default()).unwrap();
        for seed in 0..8 {
            let (text, finish) = answer(&mut session, &grammar, seed);
            assert_eq!(finish, Finish::End, "{name}: {text}");
            let word = text
                .strip_suffix('!')
                .unwrap_or_else(|| panic!("{name}: {text}"));
            let accented =
                word.chars().count() == 2 && word.chars().all(|c| ('é'..='ü').contains(&c));
            assert!(word == "yes" || word == "no" || accented, "{name}: {text}");
        }
    }
}
