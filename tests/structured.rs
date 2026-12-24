//! Answers kept to a grammar, on real models.
//!
//! Whatever a model would rather say, what comes out has to match. These
//! tests draw answers at a high temperature from several models and read
//! them back. Model files are found as in `golden.rs`. One that is not there
//! is skipped.

use std::path::PathBuf;
use std::sync::Arc;

use smallm::generate::{self, Finish, Options};
use smallm::grammar::Constraint;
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

/// A grammar with the tokens around the reasoning holds the reasoning too,
/// whether it asks for them by name or spells them out.
#[test]
fn a_grammar_may_hold_the_reasoning() {
    let Some(folder) = std::env::var_os("SMALLM_TEST_MODELS").map(PathBuf::from) else {
        return;
    };
    let path = folder.join("Qwen3-0.6B-Q4_K_M.gguf");
    if !path.is_file() {
        return;
    }
    let model = Arc::new(Model::load(path).unwrap());
    let prompt = "<|im_start|>user\nWhat is 2+3?<|im_end|>\n<|im_start|>assistant\n";
    let prompt = model.tokenizer().encode(prompt, true, true);
    let mut session = Session::new(model, SessionConfig::default()).unwrap();
    for grammar in [
        "root ::= <think> !</think>{4} </think> \"It is \" [0-9] \".\"",
        "root ::= \"<think>\" [a-z ]{9} \"</think>It is \" [0-9] \".\"",
    ] {
        let options = Options {
            max_tokens: 60,
            sampler: SamplerConfig {
                temperature: 0.0,
                ..SamplerConfig::default()
            },
            grammar: Some(Arc::new(Grammar::parse(grammar).unwrap())),
            reasoning: true,
            ..Options::default()
        };
        let (mut thought, mut said) = (String::new(), String::new());
        let stats = generate::run_tokens_with(&mut session, &prompt, &options, |piece| {
            match piece.reasoning {
                true => thought.push_str(piece.text),
                false => said.push_str(piece.text),
            }
            true
        })
        .unwrap();
        assert_eq!(stats.finish, Finish::End, "{said}");
        assert!(said.starts_with("It is ") && said.len() == 8, "{said}");
        assert!(!thought.is_empty() && !thought.contains('<'), "{thought}");
    }
}

/// A prompt that has closed the reasoning gets the answer at once. These models
/// would rather think again than write what the grammar wants, and once wrote
/// one empty thought after another.
#[test]
fn a_model_that_is_not_to_think_keeps_to_the_grammar() {
    let Some(folder) = std::env::var_os("SMALLM_TEST_MODELS").map(PathBuf::from) else {
        return;
    };
    let grammar = Arc::new(Grammar::parse("root ::= \"{\" [a-zA-Z ]{1,9} \"}\"").unwrap());
    for name in [
        "Qwen3.5-0.8B-Q4_K_M.gguf",
        "Qwen3-0.6B-Q4_K_M.gguf",
        "LFM3-1.7B-Q4_K_M.gguf",
    ] {
        let path = folder.join(name);
        if !path.is_file() {
            continue;
        }
        let model = Arc::new(Model::load(path).unwrap());
        let prompt = "<|im_start|>user\nName one color.<|im_end|>\n\
                      <|im_start|>assistant\n<think>\n\n</think>\n\n";
        let prompt = model.tokenizer().encode(prompt, true, true);
        let mut session = Session::new(model, SessionConfig::default()).unwrap();
        let options = Options {
            max_tokens: 20,
            sampler: SamplerConfig {
                temperature: 0.0,
                ..SamplerConfig::default()
            },
            grammar: Some(Arc::clone(&grammar)),
            reasoning: true,
            ..Options::default()
        };
        let mut said = String::new();
        let stats = generate::run_tokens_with(&mut session, &prompt, &options, |piece| {
            assert!(!piece.reasoning, "{name}");
            said.push_str(piece.text);
            true
        })
        .unwrap();
        assert_eq!(stats.finish, Finish::End, "{name}: {said}");
        assert!(
            said.starts_with('{') && said.ends_with('}'),
            "{name}: {said}"
        );
    }
}

/// Times the vocabulary index, the masks and the checks on a real model:
/// `SMALLM_TEST_MODELS=... cargo test --release --test structured grammar_speed
/// -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement, not a test"]
fn grammar_speed() {
    use std::time::Instant;
    let Some(folder) = std::env::var_os("SMALLM_TEST_MODELS") else {
        return;
    };
    let path = PathBuf::from(folder).join("Llama-3.2-1B-Instruct-Q4_K_M.gguf");
    let Ok(model) = Model::load(path) else {
        return;
    };
    let start = Instant::now();
    let tokens = model.token_bytes();
    println!(
        "index        {:8.2} ms",
        start.elapsed().as_secs_f64() * 1e3
    );
    let schema = r#"{"type":"object","properties":{"name":{"type":"string"},
        "code":{"type":"string","maxLength":40},"n":{"type":"integer"}},
        "required":["name","code","n"]}"#;
    let schema = Json::parse(schema).unwrap();
    let grammar = Arc::new(Grammar::from_schema(&schema).unwrap());
    let tokenizer = model.tokenizer();
    let text = "{ \"name\": \"Ada Lovelace\", \"code\": \"The quick brown fox\", \"n\": 1234 }";
    for round in 0..2 {
        let mut constraint = Constraint::new(Arc::clone(&grammar), Arc::clone(&tokens));
        let (mut checks, mut masks, mut slowest) = (0.0, 0.0, 0.0f64);
        let pieces = tokenizer.encode(text, false, false);
        let mut logits = vec![0f32; tokenizer.n_tokens()];
        for &piece in &pieces {
            let start = Instant::now();
            assert!(constraint.allows(piece));
            checks += start.elapsed().as_secs_f64();
            logits.fill(1.0);
            let start = Instant::now();
            constraint.apply(&mut logits, &[]);
            let time = start.elapsed().as_secs_f64();
            masks += time;
            slowest = slowest.max(time);
            constraint.accept(piece);
        }
        let n = pieces.len() as f64;
        println!(
            "round {round}: {n} tokens, check {:.1} us, mask {:.2} ms, slowest {:.2} ms",
            checks / n * 1e6,
            masks / n * 1e3,
            slowest * 1e3
        );
    }
}
