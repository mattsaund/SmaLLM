//! Agreement with the reference implementation on real models.
//!
//! Each file in `tests/golden` holds what llama.cpp produced for one model:
//! the tokens of a test text, and a greedy generation from a prompt. These
//! tests replay the same inputs. Tokenization must match exactly.
//!
//! Generation is checked one step at a time along the reference's own
//! output. Both engines round activations to 8 bits, in slightly different
//! ways, so their logits differ by about one percent. When two tokens are
//! nearly tied, that is enough to swap them. A step therefore passes when
//! the reference token is the engine's choice or within a small margin of
//! it, and only a few steps may need the margin.
//!
//! Model files are not in the repository. Point `SMALLM_TEST_MODELS` at a
//! folder that holds them. A model that is not there is skipped, unless its
//! name is listed in `SMALLM_TEST_REQUIRE` (comma separated), which is how
//! CI makes sure it never passes by skipping everything.
//!
//! The golden files are written by `tools/reference/golden.sh`. Where a model
//! was trained with other tokens than llama.cpp gives it, their lines come from
//! the model's own tokenizer (`tools/reference/own_tokens.py`). Speech is
//! checked the same way, with the files in `golden/speech`, sounds that
//! models hear with those in `golden/hear`, what models write while they
//! listen with those in `golden/live`, and the prompts that speech models'
//! "tts" templates write with those in `golden/tts`. The odds after the
//! sampling steps are in `golden/sampling.json`, what a decision model
//! answers is in `golden/decide.json`, and the vectors and scores of models for
//! embeddings and reranking are in `golden/embed.json`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use smallm::audio::wav;
use smallm::generate::{Finish, Overflow, run_tokens_with};
use smallm::json::Json;
use smallm::model::{Embedder, Vocoder, normalize};
use smallm::request::{Job, Kind};
use smallm::sampler::argmax;
use smallm::speech::Speech;
use smallm::{Model, SamplerConfig, Session, SessionConfig};

/// The reference results for one model.
struct Golden {
    /// File name of the model.
    model: String,
    /// Tokens of `texts/mixed.txt`, with control tokens left as text.
    tokens_plain: Vec<u32>,
    /// Tokens of `texts/mixed.txt`, with control tokens parsed.
    tokens_special: Vec<u32>,
    /// File name of the prompt, in `prompts/`.
    prompt: String,
    /// Tokens of the prompt.
    context: Vec<u32>,
    /// Tokens generated greedily after the prompt.
    greedy: Vec<u32>,
}

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
}

fn ids(text: &str) -> Vec<u32> {
    text.split_whitespace()
        .map(|id| id.parse().expect("token ids are numbers"))
        .collect()
}

fn read_golden(name: &str) -> Golden {
    let path = golden_dir().join(format!("{name}.golden"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let field = |prefix: &str| {
        text.lines()
            .find_map(|line| line.strip_prefix(prefix))
            .unwrap_or_else(|| panic!("{} has no '{prefix}' line", path.display()))
            .trim()
            .to_string()
    };
    Golden {
        model: field("model "),
        tokens_plain: ids(&field("tokens plain ")),
        tokens_special: ids(&field("tokens special ")),
        prompt: field("prompt "),
        context: ids(&field("context ")),
        greedy: ids(&field("greedy ")),
    }
}

/// Finds the model file, or decides the test may be skipped.
fn find_model(name: &str, file: &str) -> Option<PathBuf> {
    let required = std::env::var("SMALLM_TEST_REQUIRE").unwrap_or_default();
    let is_required = required.split(',').any(|required| required.trim() == name);
    let path = std::env::var_os("SMALLM_TEST_MODELS").map(|dir| PathBuf::from(dir).join(file));
    match path {
        Some(path) if path.is_file() => Some(path),
        _ if is_required => panic!("{file} is required by SMALLM_TEST_REQUIRE but was not found"),
        _ => {
            eprintln!("skipped: {file} is not in SMALLM_TEST_MODELS");
            None
        }
    }
}

/// Shows where two token sequences first differ.
fn assert_same_tokens(got: &[u32], expected: &[u32], what: &str) {
    if got == expected {
        return;
    }
    let at = got
        .iter()
        .zip(expected)
        .position(|(a, b)| a != b)
        .unwrap_or(got.len().min(expected.len()));
    let window = |tokens: &[u32]| tokens[at.saturating_sub(4)..(at + 4).min(tokens.len())].to_vec();
    panic!(
        "{what}: {} tokens, expected {}. First difference at {at}: got {:?}, expected {:?}",
        got.len(),
        expected.len(),
        window(got),
        window(expected)
    );
}

/// How far below the engine's best logit the reference token may score.
/// The two engines' logits differ by up to about one unit on a span of 25,
/// and a wrong computation misses by several.
const TIE_MARGIN: f32 = 1.0;

/// How many steps of one generation may differ within the margin. Most
/// models need none. A model that reasons in free text before it answers
/// has many near-equal continuations and needs a few.
const MAX_TIES: usize = 5;

/// Replays one golden file against the engine.
fn check(name: &str) {
    let golden = read_golden(name);
    let Some(path) = find_model(name, &golden.model) else {
        return;
    };
    let model =
        Arc::new(Model::load(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display())));
    let tokenizer = model.tokenizer();

    let text = std::fs::read_to_string(golden_dir().join("texts").join("mixed.txt")).unwrap();
    assert_same_tokens(
        &tokenizer.encode(&text, true, false),
        &golden.tokens_plain,
        "plain tokens",
    );
    assert_same_tokens(
        &tokenizer.encode(&text, true, true),
        &golden.tokens_special,
        "special tokens",
    );

    let prompt =
        std::fs::read_to_string(golden_dir().join("prompts").join(&golden.prompt)).unwrap();
    let context = tokenizer.encode(&prompt, true, true);
    assert_same_tokens(&context, &golden.context, "prompt tokens");

    let config = SessionConfig {
        n_ctx: context.len() + golden.greedy.len() + 8,
        threads: 4,
        ..Default::default()
    };
    let mut session = Session::new(Arc::clone(&model), config.clone()).unwrap();
    session.eval(&context).unwrap();
    let mut ties = 0;
    let mut alone = Vec::new();
    for (step, &expected) in golden.greedy.iter().enumerate() {
        let logits = session.logits();
        let chosen = argmax(logits);
        if chosen != expected {
            let margin = logits[chosen as usize] - logits[expected as usize];
            assert!(
                margin <= TIE_MARGIN,
                "step {step}: chose token {chosen}, the reference chose {expected}, {margin:.3} logits lower"
            );
            ties += 1;
        }
        if tokenizer.is_end(expected) {
            break;
        }
        // Continue along the reference's path, so one tie does not turn
        // every later step into a comparison of different texts.
        session.eval(&[expected]).unwrap();
        alone.push(digest(session.logits()));
    }
    assert!(
        ties <= MAX_TIES,
        "{ties} steps differed from the reference within the tie margin"
    );

    // Guesses are evaluated many at a time, and get what they got alone. A
    // model whose state cannot go back takes no guesses.
    let mut session = Session::new(model, config).unwrap();
    session.eval(&context).unwrap();
    let rows = session.max_rows();
    let steps = golden.greedy.chunks(rows).zip(alone.chunks(rows));
    for (tokens, alone) in steps.filter(|_| rows > 1) {
        session.eval_rows(&tokens[..alone.len()]).unwrap();
        for (row, &alone) in alone.iter().enumerate() {
            assert_eq!(digest(session.row_logits(row)), alone, "row {row}");
        }
    }
}

/// A number that changes with any bit of `logits`.
fn digest(logits: &[f32]) -> u64 {
    logits.iter().fold(0xcbf2_9ce4_8422_2325, |hash, logit| {
        (hash ^ u64::from(logit.to_bits())).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
fn stories_260k() {
    check("stories260K");
}

/// How far the odds of a token may be from the reference's. The model has
/// 32-bit floats, so its logits differ in late digits, which a low
/// temperature brings forward.
const ODDS_MARGIN: f32 = 0.004;

/// The odds of the first token after a few prompts are llama.cpp's, whatever
/// the sampling settings: each step alone, and several in other orders.
#[test]
fn sampling_steps_leave_the_odds_of_the_reference() {
    let Some(path) = find_model("stories260K", "stories260K.gguf") else {
        return;
    };
    let model = Arc::new(Model::load(&path).unwrap());
    let config = SessionConfig {
        n_ctx: 512,
        threads: 2,
        ..Default::default()
    };
    let mut session = Session::new(Arc::clone(&model), config).unwrap();
    let text = std::fs::read_to_string(golden_dir().join("sampling.json")).unwrap();
    let golden = Json::parse(&text).unwrap();
    let list = |json: &Json, name: &str| json.get(name).and_then(Json::as_array).unwrap().to_vec();
    let prompts = list(&golden, "prompts");
    for case in list(&golden, "cases") {
        let settings = case.get("settings").unwrap();
        for (prompt, expected) in prompts.iter().zip(list(&case, "odds")) {
            let Json::Object(mut body) = settings.clone() else {
                panic!("the settings are an object")
            };
            body.push(("prompt".to_string(), prompt.clone()));
            for (name, number) in [("n_predict", 1.0), ("n_probs", 512.0)] {
                body.push((name.to_string(), Json::Number(number)));
            }
            body.push(("post_sampling_probs".to_string(), Json::Bool(true)));
            let defaults = SamplerConfig::default();
            let mut job =
                Job::from_json(&Json::Object(body), Kind::Text, &defaults, Some(1)).unwrap();
            // The token may end the text, and is wanted all the same.
            job.options.every = true;
            let tokens = job.prompt(&model, None, 512, Overflow::Stop, None).unwrap();
            let mut odds = Vec::new();
            run_tokens_with(&mut session, &tokens, &job.options, |piece| {
                for choice in piece.tokens {
                    odds = choice
                        .top
                        .iter()
                        .map(|&(token, p)| (token, p.exp()))
                        .collect();
                }
                true
            })
            .unwrap();
            let odds_of = |wanted: u32| {
                let found = odds.iter().find(|&&(token, _)| token == wanted);
                found.map_or(0.0, |&(_, chance)| chance)
            };
            let what = || format!("{} after {}", settings.to_text(), prompt.to_text());
            let mut rest = 1.0;
            for pair in expected.as_array().unwrap() {
                let pair = pair.as_array().unwrap();
                let token = pair[0].as_usize().unwrap() as u32;
                let chance = pair[1].as_f64().unwrap() as f32;
                let ours = odds_of(token);
                assert!(
                    (ours - chance).abs() < ODDS_MARGIN,
                    "{}: token {token} has {ours}, not {chance}",
                    what()
                );
                rest -= ours;
            }
            // The file has the 12 best tokens, and what others have together
            // fits what these leave.
            let listed = expected.as_array().unwrap().iter();
            let listed: f64 = listed.filter_map(|pair| pair.as_array()?[1].as_f64()).sum();
            assert!(
                (rest - (1.0 - listed as f32)).abs() < 3.0 * ODDS_MARGIN,
                "{}",
                what()
            );
        }
    }
}

#[test]
fn stories_15m_q4_0() {
    check("stories15M-q4_0");
}

#[test]
fn smollm2_135m_q4_k_m() {
    check("SmolLM2-135M-Instruct-Q4_K_M");
}

#[test]
fn qwen2_5_0_5b_q4_k_m() {
    check("qwen2.5-0.5b-instruct-q4_k_m");
}

#[test]
fn qwen3_0_6b_q4_k_m() {
    check("Qwen3-0.6B-Q4_K_M");
}

#[test]
fn gemma_3_270m_q4_k_m() {
    check("gemma-3-270m-it-Q4_K_M");
}

#[test]
fn llama_3_2_1b_q4_k_m() {
    check("Llama-3.2-1B-Instruct-Q4_K_M");
}

#[test]
fn tinyllama_1_1b_q4_k_m() {
    check("tinyllama-1.1b-chat-v1.0.Q4_K_M");
}

#[test]
fn lfm2_5_350m_q4_k_m() {
    check("LFM2.5-350M-Q4_K_M");
}

#[test]
fn lfm2_5_1_2b_q4_k_m() {
    check("LFM2.5-1.2B-Instruct-Q4_K_M");
}

#[test]
fn gemma_4_e2b_q4_0() {
    check("gemma-4-E2B-it-Q4_0");
}

#[test]
fn lfm2_8b_a1b_q4_k_m() {
    check("LFM2-8B-A1B-Q4_K_M");
}

#[test]
fn granite_3_1_1b_a400m_q4_k_m() {
    check("granite-3.1-1b-a400m-instruct-Q4_K_M");
}

#[test]
fn gemma_2_2b_q4_k_m() {
    check("gemma-2-2b-it-Q4_K_M");
}

#[test]
fn phi_4_mini_q4_k_m() {
    check("microsoft_Phi-4-mini-instruct-Q4_K_M");
}

#[test]
fn phi_2_q4_k_m() {
    check("phi-2.Q4_K_M");
}

/// Inkling 2 Mini is newer than the llama.cpp the other golden files come
/// from. Its golden file comes from llama.cpp b12711.
#[test]
fn inkling_2_mini_ud_q2_k_xl() {
    check("Inkling-2-Mini-UD-Q2_K_XL");
}

#[test]
fn gpt_oss_20b_mxfp4() {
    check("gpt-oss-20b-MXFP4");
}

#[test]
fn mamba_370m_q8_0() {
    check("mamba-370m-hf.Q8_0");
}

#[test]
fn mamba2_130m_q8_0() {
    check("mamba2-130m-hf-q8_0");
}

#[test]
fn granite_4_0_h_350m_q4_k_m() {
    check("granite-4.0-h-350m-Q4_K_M");
}

#[test]
fn granite_4_0_h_tiny_q4_k_m() {
    check("granite-4.0-h-tiny-Q4_K_M");
}

#[test]
fn rwkv7_g1d_0_1b_q8_0() {
    check("rwkv7-g1d-0.1b-Q8_0");
}

#[test]
fn rwkv_6_world_1_6b_q4_k() {
    check("rwkv-6-world-1.6b-Q4_K");
}

#[test]
fn deepseek_coder_v2_lite_q4_k_m() {
    check("DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M");
}

#[test]
fn moonlight_16b_a3b_q4_k_m() {
    check("Moonlight-16B-A3B-Instruct-Q4_K_M");
}

#[test]
fn deepseek_moe_16b_q4_k_m() {
    check("deepseek-moe-16b-chat.Q4_K_M");
}

#[test]
fn qwen3_5_0_8b_q4_k_m() {
    check("Qwen3.5-0.8B-Q4_K_M");
}

#[test]
fn ernie_4_5_0_3b_q4_k_m() {
    check("ERNIE-4.5-0.3B-PT-Q4_K_M");
}

#[test]
fn falcon_h1_0_5b_q4_k_m() {
    check("Falcon-H1-0.5B-Instruct-Q4_K_M");
}

#[test]
fn hunyuan_0_5b_q4_k_m() {
    check("tencent_Hunyuan-0.5B-Instruct-Q4_K_M");
}

#[test]
fn olmo_2_1b_q4_k_m() {
    check("OLMo-2-0425-1B-Instruct-Q4_K_M");
}

#[test]
fn pythia_160m_q4_k_m() {
    check("pythia-160m.Q4_K_M");
}

#[test]
fn gemma_3n_e2b_q4_k_m() {
    check("gemma-3n-E2B-it-Q4_K_M");
}

/// Ternary weights that are folded, of which 128 take 28 bytes.
#[test]
fn ternary_bonsai_2_2b_ptq1_0() {
    check("Ternary-Bonsai-2-2B-PTQ1_0");
}

/// A model that writes DNA, whose tokens are six bases each.
#[test]
fn carbon_500m_q4_k_m() {
    check("carbon-500m-q4_k_m");
}

#[test]
fn quark_150m_q4_k_m() {
    check("Quark-150M-1M-RL-Q4_K_M");
}

#[test]
fn every_golden_file_has_a_test() {
    let tested = [
        "Ternary-Bonsai-2-2B-PTQ1_0",
        "carbon-500m-q4_k_m",
        "Quark-150M-1M-RL-Q4_K_M",
        "gemma-3n-E2B-it-Q4_K_M",
        "Qwen3.5-0.8B-Q4_K_M",
        "ERNIE-4.5-0.3B-PT-Q4_K_M",
        "Falcon-H1-0.5B-Instruct-Q4_K_M",
        "tencent_Hunyuan-0.5B-Instruct-Q4_K_M",
        "OLMo-2-0425-1B-Instruct-Q4_K_M",
        "pythia-160m.Q4_K_M",
        "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M",
        "Moonlight-16B-A3B-Instruct-Q4_K_M",
        "deepseek-moe-16b-chat.Q4_K_M",
        "gpt-oss-20b-MXFP4",
        "phi-2.Q4_K_M",
        "gemma-2-2b-it-Q4_K_M",
        "microsoft_Phi-4-mini-instruct-Q4_K_M",
        "LFM2-8B-A1B-Q4_K_M",
        "granite-3.1-1b-a400m-instruct-Q4_K_M",
        "LFM2.5-350M-Q4_K_M",
        "LFM2.5-1.2B-Instruct-Q4_K_M",
        "gemma-4-E2B-it-Q4_0",
        "stories260K",
        "stories15M-q4_0",
        "SmolLM2-135M-Instruct-Q4_K_M",
        "qwen2.5-0.5b-instruct-q4_k_m",
        "Qwen3-0.6B-Q4_K_M",
        "gemma-3-270m-it-Q4_K_M",
        "Llama-3.2-1B-Instruct-Q4_K_M",
        "tinyllama-1.1b-chat-v1.0.Q4_K_M",
        "mamba-370m-hf.Q8_0",
        "mamba2-130m-hf-q8_0",
        "granite-4.0-h-350m-Q4_K_M",
        "granite-4.0-h-tiny-Q4_K_M",
        "rwkv7-g1d-0.1b-Q8_0",
        "rwkv-6-world-1.6b-Q4_K",
        "Inkling-2-Mini-UD-Q2_K_XL",
    ];
    for entry in std::fs::read_dir(golden_dir()).unwrap() {
        let path = entry.unwrap().path();
        if path
            .extension()
            .is_some_and(|extension| extension == "golden")
        {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            assert!(
                tested.contains(&name.as_str()),
                "{name}.golden has no test in tests/golden.rs"
            );
            // Every golden file must also be well formed.
            let golden = read_golden(&name);
            assert!(
                !golden.context.is_empty()
                    && !golden.greedy.is_empty()
                    && !golden.tokens_plain.is_empty()
            );
        }
    }
}

/// The numbers of a list.
fn numbers(list: &Json) -> Vec<f32> {
    let values = list.as_array().unwrap().iter();
    values.map(|value| value.as_f64().unwrap() as f32).collect()
}

/// Embeddings and the scores of rerankers are those of llama.cpp on a graphics card. Each
/// text is read alone and together with the others, which gives the same.
#[test]
fn embeddings_and_scores_match_the_reference() {
    let text = std::fs::read_to_string(golden_dir().join("embed.json")).unwrap();
    let golden = Json::parse(&text).unwrap();
    let texts = |name: &str| -> Vec<String> {
        let list = golden.get(name).and_then(Json::as_array).unwrap();
        let texts = list.iter().map(|text| text.as_str().unwrap().to_string());
        texts.collect()
    };
    let (inputs, documents) = (texts("texts"), texts("documents"));
    let query = golden.get("query").and_then(Json::as_str).unwrap();
    let models = |name: &str| match golden.get(name) {
        Some(Json::Object(models)) => models.clone(),
        _ => panic!("{name}"),
    };
    let open = |name: &str| {
        let path = find_model(name, &format!("embed/{name}.gguf"))?;
        Some(Embedder::new(Arc::new(Model::load(path).unwrap()), 4).unwrap())
    };

    for (name, vectors) in models("vectors") {
        let Some(mut embedder) = open(&name) else {
            continue;
        };
        let tokens: Vec<_> = inputs.iter().map(|text| embedder.tokens(text)).collect();
        let together = embedder.embed_all(&tokens).unwrap();
        let vectors = vectors.as_array().unwrap();
        assert_eq!(
            (together.len(), vectors.len()),
            (inputs.len(), inputs.len())
        );
        for (index, (mut got, expected)) in together.into_iter().zip(vectors).enumerate() {
            let expected = numbers(expected);
            normalize(&mut got);
            let mut alone = embedder.embed(&tokens[index]).unwrap();
            normalize(&mut alone);
            for (how, vector) in [("together", &got), ("alone", &alone)] {
                let (mut error, mut size) = (0.0f32, 0.0f32);
                for (value, expected) in vector.iter().zip(&expected) {
                    error += (value - expected).powi(2);
                    size += expected * expected;
                }
                let error = (error / size).sqrt();
                println!("{name}, text {index} {how}: {error:.4}");
                assert!(error < 0.1, "{name}, text {index} {how}: {error}");
            }
        }
    }

    for (name, scores) in models("scores") {
        let Some(mut embedder) = open(&name) else {
            continue;
        };
        let pairs = documents.iter().map(|text| embedder.pair(query, text));
        let pairs: Vec<_> = pairs.collect();
        let together = embedder.embed_all(&pairs).unwrap();
        let expected = numbers(&scores);
        assert_eq!(
            (together.len(), expected.len()),
            (documents.len(), documents.len())
        );
        let (low, high) = expected
            .iter()
            .fold((f32::MAX, f32::MIN), |(low, high), &score| {
                (low.min(score), high.max(score))
            });
        for (index, expected) in expected.iter().enumerate() {
            let alone = embedder.embed(&pairs[index]).unwrap();
            for (how, score) in [("together", together[index][0]), ("alone", alone[0])] {
                let error = (score - expected).abs() / (high - low);
                println!("{name}, document {index} {how}: {score:.4} for {expected:.4}");
                assert!(
                    error < 0.05,
                    "{name}, document {index} {how}: {score}, not {expected}"
                );
            }
        }
    }
}

/// What decision models answer about texts, images and sounds, against
/// llama.cpp's server. The models are tiny ones with random weights, one of
/// every family. `golden/decide.json` comes from `tools/reference/decide.py`.
#[test]
fn tiny_models_decide() {
    use smallm::decide::Decider;
    use smallm::media::Projector;
    let text = std::fs::read_to_string(golden_dir().join("decide.json")).unwrap();
    let golden = Json::parse(&text).unwrap();
    let questions = golden.get("questions").unwrap();
    let cases = golden.get("cases").and_then(Json::as_array).unwrap();
    let requests = cases.iter().map(|case| {
        let Json::Object(mut request) = with_files(case, "") else {
            panic!("a case is an object")
        };
        let names = case.get("asked").and_then(Json::as_array).unwrap();
        let names = names.iter().filter_map(Json::as_str);
        let asked = names.map(|name| {
            let question = questions.get(name).unwrap();
            (name.to_string(), with_files(question, ""))
        });
        // These say which questions are asked, and of which models.
        request.retain(|(name, _)| name != "asked" && name != "for");
        request.push(("questions".to_string(), Json::Object(asked.collect())));
        Json::Object(request)
    });
    let requests: Vec<Json> = requests.collect();
    let Some(Json::Object(models)) = golden.get("models") else {
        panic!("models")
    };
    let mut wrong = Vec::new();
    for (name, about) in models {
        let weights = about.get("weights").and_then(Json::as_str).unwrap();
        let file = format!("decide/{name}-for-testing-{weights}.gguf");
        let Some(model) = find_model(name, &file) else {
            continue;
        };
        let config = SessionConfig {
            n_ctx: 8192,
            threads: 4,
            ..Default::default()
        };
        let mut decider = Decider::new(Arc::new(Model::load(&model).unwrap()), config).unwrap();
        if about.get("sees") == Some(&Json::Bool(true)) {
            let file = format!("decide/mmproj-{name}-for-testing-Q8_0.gguf");
            let encoders = Projector::open(find_model(name, &file).unwrap()).unwrap();
            decider.set_encoders(Arc::new(encoders)).unwrap();
        }
        // How the two engines round rows of quantized weights shows in the
        // answers of models with random weights, in those of some most of all.
        // With the weights as floats they agree to 0.00004.
        let mut own = Differences {
            within: match name.as_str() {
                "tiny-clef" | "tiny-d1-Omni-2B" | "tinyopenjev" => 0.006,
                "tiny-MiniCPM-OCR-Jev" => 0.004,
                _ => 0.002,
            },
            ..Differences::default()
        };
        let answers = about.get("answers").and_then(Json::as_array).unwrap();
        assert_eq!(answers.len(), requests.len(), "{name}");
        for ((case, request), expected) in cases.iter().zip(&requests).zip(answers) {
            let what = format!("{name}: {}", case.to_text());
            let answer = match (decider.answer(request), expected) {
                // A case for other models.
                (_, Json::Null) | (Err(_), Json::String(_)) => continue,
                (Ok(_), Json::String(_)) => {
                    own.lines.push(format!("{what} was answered"));
                    continue;
                }
                (Err(error), _) => {
                    own.lines.push(format!("{what}: {error}"));
                    continue;
                }
                (Ok(answer), _) => answer,
            };
            let [tokens, answers] = expected.as_array().unwrap() else {
                panic!("{what}")
            };
            if Some(answer.input_tokens) != tokens.as_usize() {
                let (ours, theirs) = (answer.input_tokens, tokens.to_text());
                own.lines
                    .push(format!("{what}: {ours} tokens, not {theirs}"));
            }
            let Json::Object(answers) = answers else {
                panic!("{what}")
            };
            let Json::Object(got) = &answer.answers else {
                panic!("{what}")
            };
            assert_eq!(got.len(), answers.len(), "{what}");
            for (name, expected) in answers {
                own.step = step_of(questions.get(name).unwrap());
                let got = answer.answers.get(name).unwrap_or(&Json::Null);
                own.compare(got, expected, &format!("{what} {name}"));
            }
        }
        println!("{name}: {:.6} at most", own.largest);
        wrong.append(&mut own.lines);
    }
    let shown: Vec<&str> = wrong.iter().map(|line| line.as_str()).take(40).collect();
    assert!(
        wrong.is_empty(),
        "{} differences:\n{}",
        wrong.len(),
        shown.join("\n")
    );
}

/// The distance between two values that a question for a number can have as
/// its answer: 128 at most, from one end of the range to the other.
fn step_of(question: &Json) -> f64 {
    let Some([low, high]) = question.get("range").and_then(Json::as_array) else {
        return 0.0;
    };
    let range = high.as_f64().unwrap() - low.as_f64().unwrap();
    let step = question.get("step").and_then(Json::as_f64);
    step.unwrap_or(0.0).max(range / 127.0)
}

/// `value` with the files of the golden folder that it names in place of
/// their paths: as data URLs, and a sound in a message, under `data`, as the
/// data alone.
fn with_files(value: &Json, key: &str) -> Json {
    let path = match value {
        Json::Object(members) => {
            let members = members.iter();
            let filled = members.map(|(name, part)| (name.clone(), with_files(part, name)));
            return Json::Object(filled.collect());
        }
        Json::Array(parts) => {
            return Json::Array(parts.iter().map(|part| with_files(part, key)).collect());
        }
        Json::String(path) => path,
        _ => return value.clone(),
    };
    let kind = match path.rsplit_once('.') {
        Some((_, "jpeg")) => "image/jpeg",
        Some((_, "png")) => "image/png",
        Some((_, "wav")) => "audio/wav",
        _ => return value.clone(),
    };
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut data = String::new();
    for group in std::fs::read(golden_dir().join(path)).unwrap().chunks(3) {
        let byte = |at: usize| group.get(at).map_or(0, |&byte| u32::from(byte));
        let bits = byte(0) << 16 | byte(1) << 8 | byte(2);
        for digit in 0..4 {
            data.push(match digit <= group.len() {
                true => DIGITS[(bits >> (18 - 6 * digit)) as usize % 64] as char,
                false => '=',
            });
        }
    }
    Json::string(match key {
        "data" => data,
        _ => format!("data:{kind};base64,{data}"),
    })
}

/// Where answers differ from those that are expected.
#[derive(Default)]
struct Differences {
    /// How far apart two numbers may be.
    within: f64,
    /// How far apart they may be where they are values of a scale: a step.
    step: f64,
    /// How far apart any others were.
    largest: f64,
    /// What is wrong, a line for each.
    lines: Vec<String>,
}

impl Differences {
    /// Compares an answer with what it should be. It has the same members, in
    /// any order. `what` says what it is about.
    fn compare(&mut self, got: &Json, expected: &Json, what: &str) {
        if let (Some(a), Some(b)) = (got.as_f64(), expected.as_f64()) {
            self.largest = self.largest.max((a - b).abs());
            if (a - b).abs() > self.within {
                self.lines.push(format!("{what}: {a}, not {b}"));
            }
            return;
        }
        match (got, expected) {
            (Json::Object(a), Json::Object(b)) if a.len() == b.len() => {
                for (name, part) in b {
                    let ours = got.get(name).unwrap_or(&Json::Null);
                    if name == "choice" && self.as_likely(ours, expected) {
                        continue;
                    }
                    let kept = (self.within, self.largest);
                    let scale = matches!(name.as_str(), "number" | "interval");
                    if scale {
                        self.within += self.step;
                    }
                    self.compare(ours, part, &format!("{what} {name}"));
                    if scale {
                        (self.within, self.largest) = kept;
                    }
                }
            }
            (Json::Array(a), Json::Array(b)) if a.len() == b.len() => {
                for (at, (ours, part)) in a.iter().zip(b).enumerate() {
                    self.compare(ours, part, &format!("{what} {at}"));
                }
            }
            _ if got == expected => {}
            _ => {
                let (ours, theirs) = (got.to_text(), expected.to_text());
                self.lines.push(format!("{what}: {ours}, not {theirs}"));
            }
        }
    }

    /// Whether the option that was chosen is as likely as the one of the
    /// `expected` answer, but for rounding.
    fn as_likely(&self, chosen: &Json, expected: &Json) -> bool {
        let share = |name: &Json| expected.get("probabilities")?.get(name.as_str()?)?.as_f64();
        let best = expected.get("choice").and_then(share);
        let own = share(chosen);
        own.zip(best)
            .is_some_and(|(own, best)| (own - best).abs() <= 2.0 * self.within)
    }
}

/// The speech that llama.cpp's `tts` tool makes of a text with OuteTTS:
/// the prompt, the greedy tokens after it, and the wave of some of their
/// codes. The files in `golden/speech` come from `tools/reference/tts.cpp`.
#[test]
fn outetts_0_2_500m_q8_0_speaks() {
    check_speech("OuteTTS-0.2-500M-Q8_0");
}

/// What a voice says is heard as it is made, piece by piece, and it is the
/// sound that it makes all at once: the same samples, but for the rounding of
/// a codec that convolves a few frames at a time. Models are run for a second
/// or two of speech each.
#[test]
fn voices_stream_what_they_say_at_once() {
    use smallm::media::Projector;
    use smallm::speech::{Options, Voice};
    const WITH_ENCODER: &str = "mmproj-Qwen3-TTS-12Hz-1.7B-Base-enc-bf16";
    // The model, its mmproj file, the tokens to write and whether its sound
    // comes before the end.
    let voices = [
        // Kokoro says as many sentences at once as it can read.
        ("Kokoro-82M-F32", "mmproj-Kokoro-82M-F16", 0, false),
        ("tiny-voca-F32", "mmproj-tiny-voca-F32", 0, false),
        (
            "Soprano-1.1-80M-Q8_0",
            "mmproj-Soprano-1.1-80M-F16",
            0,
            true,
        ),
        (
            "tinyLFM3-Omni-for-testing-Q2_K",
            "mmproj-tinyLFM3-Omni-for-testing-Q2_K",
            24,
            true,
        ),
        (
            "pocket-tts-multilingual-q8_0",
            "mmproj-pocket-tts-multilingual-f32",
            24,
            true,
        ),
        ("phonon-31m-en-Q8_0", "mmproj-phonon-31m-en-F32", 0, true),
        ("ZONOS3-Mini.Q2_K", "ZONOS3-Mini.mmproj-bf16", 40, true),
        (
            "Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M",
            "mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0",
            20,
            true,
        ),
        // A file of the same synthesizer that also has the encoder with which
        // it reads a recording and its words. It goes on from those.
        ("Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M", WITH_ENCODER, 20, true),
        ("VoxCPM2-Q8_0", "mmproj-VoxCPM2-BF16", 7, true),
        ("s2-pro.Q3_K_M", "s2-pro.mmproj-bf16", 20, true),
        // Reverb says as much at once as lasts half a minute.
        ("Reverb-TTS-Q8_0", "mmproj-Reverb-TTS-F16", 0, false),
    ];
    let recording = std::fs::read(golden_dir().join("hear/jfk.wav")).unwrap();
    let recording = wav::read(&recording).unwrap();
    let said = "And so, my fellow Americans, ask not what your country can do for you, \
                ask what you can do for your country.";
    for (name, projector, max_tokens, early) in voices {
        let find = |file: &str| find_model(name, &format!("speech/{file}.gguf"));
        let (Some(model), Some(synth)) = (find(name), find(projector)) else {
            continue;
        };
        let reads_words = projector == WITH_ENCODER;
        let model = Arc::new(Model::load(&model).unwrap());
        let file = smallm::gguf::Gguf::open(&synth).unwrap();
        let projector = Arc::new(Projector::from_gguf(file, 0).unwrap());
        let mut voice = Voice::new(Arc::clone(&model), projector).unwrap();
        if voice.kind() == "pockettts_gen" && voice.voices().is_empty() {
            // This file has no voice of its own.
            voice.clone_voice(&recording).unwrap();
        }
        if reads_words {
            voice.clone_voice_saying(&recording, said).unwrap();
        }
        let mut session = voice.needs_session().then(|| {
            let config = SessionConfig {
                n_ctx: 1024,
                ..Default::default()
            };
            Session::new(Arc::clone(&model), config).unwrap()
        });
        let mut say = |stream: bool| {
            let mut options = Options {
                max_tokens,
                stream,
                ..voice.options()
            };
            options.sampler.seed = 7;
            let (mut heard, mut pieces) = (Vec::new(), 0);
            let text = "It was a bright cold day in April. The clocks were striking thirteen.";
            let listen = |progress: smallm::speech::Progress<'_>| {
                heard.extend_from_slice(progress.samples);
                pieces += usize::from(!progress.samples.is_empty());
                true
            };
            let spoken = match &mut session {
                Some(session) => {
                    // With the prompt still in the context, its last token
                    // would be read alone, by the kernels of small batches,
                    // whose sums end in other digits.
                    session.truncate(0);
                    voice.speak(session, text, &options, listen)
                }
                None => voice.say(text, &options, listen),
            };
            assert_eq!(heard, spoken.unwrap().samples, "{name}: what was heard");
            (heard, pieces)
        };
        let ((whole, _), (stream, pieces)) = (say(false), say(true));
        assert_eq!(whole.len(), stream.len(), "{name}: the length");
        assert_eq!(pieces > 1, early, "{name}: {pieces} pieces");
        let power: f64 = whole.iter().map(|&x| f64::from(x).powi(2)).sum();
        let apart = whole.iter().zip(&stream).map(|(&x, &y)| f64::from(x - y));
        let apart: f64 = apart.map(|by| by.powi(2)).sum();
        let decibels = 10.0 * (power / apart.max(1e-30)).log10();
        println!("{name}: {pieces} pieces, {decibels:.0} dB");
        assert!(
            decibels > 80.0,
            "{name}: the stream is off, {decibels:.1} dB"
        );
    }
}

/// Draft models that were made for a model guess most of what it writes, and
/// know how often they are right.
#[test]
fn draft_models_guess_what_their_targets_write() {
    use smallm::model::Next;
    let prompt = "Here is a Python function that says whether a number is prime:\n\n```python\n";
    // Qwen3.5 has a block in its own file that guesses.
    for (name, draft, least) in [
        (
            "LFM2.5-1.2B-Instruct-Q4_K_M",
            Some("LFM2.5-1.2B-Instruct-DSpark-Q8_0"),
            0.85,
        ),
        ("LFM3-1.7B-Q4_K_M", Some("LFM3-1.7B-DSpark-Q8_0"), 0.75),
        ("mtp/Qwen3.5-0.8B-MTP-Q4_K_M", None, 0.75),
        ("mtp/Qwen3.5-2B-MTP-Q4_K_M", None, 0.75),
    ] {
        let draft = draft.map(|draft| find_model(name, &format!("dspark/{draft}.gguf")));
        let (Some(model), false) = (
            find_model(name, &format!("{name}.gguf")),
            matches!(draft, Some(None)),
        ) else {
            continue;
        };
        let load = |path: &Path| Arc::new(Model::load(path).unwrap());
        let config = SessionConfig {
            n_ctx: 1024,
            ..Default::default()
        };
        let mut session = Session::new(load(&model), config.clone()).unwrap();
        match draft.flatten() {
            Some(draft) => {
                let drafter = Session::for_drafting(load(&draft), config).unwrap();
                session.set_drafter(drafter).unwrap();
            }
            None => assert!(session.use_predictor().unwrap()),
        }
        let context = session.model().tokenizer().encode(prompt, true, false);
        session.eval(&context).unwrap();
        let answer: Vec<u32> = (0..80)
            .map(|_| {
                let token = argmax(session.logits());
                session.eval(&[token]).unwrap();
                token
            })
            .collect();
        session.truncate(context.len());
        // Guesses three tokens after each one of the answer.
        let (mut right, mut tried, mut sure) = (0, 0, 0.0);
        for (at, &token) in answer.iter().enumerate() {
            let mut guess = Vec::new();
            let mut chances = Vec::new();
            session.draft(token, 3, &mut guess, &mut |place| {
                let best = argmax(place.scores);
                // DSpark says how sure it is. The scores of others tell.
                chances.push(place.sure.unwrap_or_else(|| {
                    let top = place.scores[best as usize];
                    let powers = place.scores.iter().map(|score| (score - top).exp());
                    1.0 / powers.sum::<f32>()
                }));
                Next::Token(best as usize)
            });
            // What comes after a wrong one says nothing.
            let pairs = guess.iter().zip(&answer[at + 1..]);
            for ((guess, token), chance) in pairs.zip(chances) {
                tried += 1;
                sure += chance;
                if guess != token {
                    break;
                }
                right += 1;
            }
            session.eval(&[token]).unwrap();
        }
        let (share, sure) = (right as f32 / tried as f32, sure / tried as f32);
        println!("{name}: {right} of {tried} guesses are right, and it said {sure:.2}");
        assert!(share > least, "{name}: {share}");
        assert!((share - sure).abs() < 0.12, "{name}: {share} and {sure}");
    }
}

/// Hibiki answers a stream of sound the same however it comes in, a few
/// samples or seconds at a time, and goes on when its context is full.
#[test]
fn hibiki_hears_a_stream() {
    use smallm::media::Projector;
    use smallm::speech::Listener;
    let name = "hibiki-1b-Q8_0";
    let (Some(model), Some(synth)) = (
        find_model(name, "speech/hibiki-1b-Q8_0.gguf"),
        find_model(name, "speech/mmproj-hibiki-1b-BF16.gguf"),
    ) else {
        return;
    };
    let model = Arc::new(Model::load(&model).unwrap());
    let file = smallm::gguf::Gguf::open(&synth).unwrap();
    let projector = Arc::new(Projector::from_gguf(file, 0).unwrap());
    let listener = Listener::new(Arc::clone(&model), projector).unwrap();
    assert_eq!(listener.context(), 1500);
    let recording = std::fs::read(golden_dir().join("hear/jfk.wav")).unwrap();
    let recording = wav::read(&recording).unwrap().at_rate(Listener::RATE);
    // Two seconds, 25 frames, and a part of another.
    let heard = &recording.samples[..50_000];
    let mut options = listener.options();
    options.sampler.seed = 3;
    // The tokens and the sound of what it answers, in a context of `n_ctx`,
    // where the sound comes in pieces of these lengths by turns.
    let answer = |n_ctx: usize, lengths: &[usize]| {
        let config = SessionConfig {
            n_ctx,
            ..Default::default()
        };
        let mut session = Session::new(Arc::clone(&model), config).unwrap();
        let mut exchange = listener.listen(&mut session, &options).unwrap();
        let (mut text, mut samples, mut rest) = (Vec::new(), Vec::new(), heard);
        for length in lengths.iter().cycle() {
            let (piece, after) = rest.split_at(rest.len().min(*length));
            let goes_on = listener.hear(&mut session, &mut exchange, piece, |said| {
                text.push(said.token);
                samples.extend_from_slice(said.samples);
                assert_eq!(said.frames, text.len());
                true
            });
            assert!(goes_on.unwrap());
            rest = after;
            if rest.is_empty() {
                break;
            }
        }
        assert!(session.tokens().len() <= n_ctx);
        (text, samples)
    };
    let (text, whole) = answer(1500, &[usize::MAX]);
    // A token for each whole frame, and the sound two frames late.
    assert_eq!((text.len(), whole.len()), (26, 24 * 1920));
    let (same, pieces) = answer(1500, &[1, 1919, 700, 5000]);
    assert_eq!(same, text);
    let power: f32 = whole.iter().map(|x| x * x).sum();
    let apart: f32 = whole
        .iter()
        .zip(&pieces)
        .map(|(x, y)| (x - y).powi(2))
        .sum();
    assert!(apart < 1e-8 * power, "{apart} of {power}");
    let (longer, _) = answer(16, &[usize::MAX]);
    assert_eq!(longer.len(), 26);
    assert_eq!(longer[..16], text[..16]);
}

/// LFM3-Omni answers a conversation in speech and its text by turns, and what
/// it said goes into the next turn's prompt: the context goes on from it, and
/// one that has lost it reads it again.
#[test]
fn lfm3_omni_2b_answers_aloud() {
    use smallm::chat::{Message, Role};
    use smallm::generate::{Finish, Options, chat_prompt};
    use smallm::media::{Attachment, Piece, Projector};
    use smallm::model::Prompt;
    use smallm::speech::{Form, Voice};
    let name = "LFM3-Omni-2B";
    let (Some(model), Some(synth)) = (
        find_model(name, "LFM3-Omni-2B-Q4_K_M.gguf"),
        find_model(name, "mmproj-LFM3-Omni-2B-Q8_0.gguf"),
    ) else {
        return;
    };
    let model = Arc::new(Model::load(&model).unwrap());
    let file = smallm::gguf::Gguf::open(&synth).unwrap();
    let projector = Arc::new(Projector::from_gguf(file, 0).unwrap());
    let voice = Voice::new(Arc::clone(&model), projector).unwrap();
    assert!(voice.replies());
    let format = model.chat_format().unwrap();
    let session = || Session::new(Arc::clone(&model), SessionConfig::default()).unwrap();
    let options = |max_tokens: usize| Options {
        max_tokens,
        sampler: SamplerConfig {
            temperature: 0.0,
            seed: 1,
            ..Default::default()
        },
        ..Options::default()
    };
    let system = voice.system_prompt("", Form::Speech);
    let mut messages = vec![
        Message::new(Role::System, system),
        Message::new(Role::User, "Name a famous bridge in San Francisco."),
    ];
    let prompt = |messages: &[Message], media: &[Attachment]| {
        chat_prompt(model.tokenizer(), &format, messages, media).unwrap()
    };
    let first = prompt(&messages, &[]);
    // Text and samples of an answer, and how it went.
    let answer = |session: &mut Session, prompt: &Prompt, form: Form, most: usize| {
        let (mut text, mut samples) = (String::new(), 0);
        let reply = voice.reply(session, prompt, form, &options(most), |piece| {
            text.push_str(piece.text);
            samples += piece.samples.len();
            true
        });
        (text, samples, reply.unwrap())
    };
    let mut talk = session();
    let (text, samples, reply) = answer(&mut talk, &first, Form::Speech, 400);
    assert!(text.contains("Golden Gate"), "{text}");
    assert_eq!(reply.stats.finish, Finish::End);
    // A row for each frame of 80 ms, and one for the end of the speech.
    let pieces = reply.said.pieces();
    let rows = pieces.iter().filter(|p| matches!(p, Piece::Media(_)));
    assert_eq!(samples, (rows.count() - 1) * 1920);
    // The opening token is said, and does not count.
    assert_eq!(pieces.len(), reply.stats.generated_tokens + 1);

    // The next turn goes on from what was said.
    messages.push(Message::new(Role::Assistant, reply.said.marker()));
    messages.push(Message::new(Role::User, "In which country is it?"));
    let second = prompt(&messages, std::slice::from_ref(&reply.said));
    let held = first.len() + pieces.len();
    let (text, _, reply) = answer(&mut talk, &second, Form::Speech, 400);
    assert_eq!(reply.stats.reused_tokens, held);
    assert!(text.contains("United States"), "{text}");
    // Read anew, it says the same, for as long as no codes are drawn.
    let (again, _, reply) = answer(&mut session(), &second, Form::Speech, 6);
    assert_eq!(reply.stats.reused_tokens, 0);
    assert!(!again.is_empty() && text.starts_with(&again), "{again}");

    // The model goes by the system prompt where the form is its own to pick,
    // and is held to text where it is not.
    let (_, samples, _) = answer(&mut talk, &first, Form::Any, 40);
    assert!(samples > 0);
    assert_eq!(voice.system_prompt("", Form::Text), "");
    let plain = prompt(&messages[1..2], &[]);
    let (text, samples, reply) = answer(&mut talk, &plain, Form::Text, 40);
    assert!(text.contains("Golden Gate") && samples == 0, "{text}");
    assert!(reply.said.media().next().is_none());

    // A limit ends an answer within its speech, and so does whoever hears it.
    let (_, samples, reply) = answer(&mut talk, &first, Form::Speech, 10);
    assert_eq!(reply.stats.finish, Finish::Length);
    assert_eq!((reply.stats.generated_tokens, samples), (10, 4 * 1920));
    let canceled = voice.reply(&mut talk, &first, Form::Speech, &options(400), |piece| {
        piece.samples.is_empty()
    });
    assert_eq!(canceled.unwrap().stats.finish, Finish::Canceled);
}

/// Chatterbox Turbo's sound comes a sentence at a time when it is streamed.
/// A text of one sentence is the same sound either way, and one that is too
/// long for its talker is said to the end.
#[test]
fn chatterbox_streams_sentences() {
    use smallm::media::Projector;
    use smallm::speech::{Options, Voice};
    let name = "chatterbox-turbo-Q8_0";
    let (Some(model), Some(synth)) = (
        find_model(name, "speech/chatterbox-turbo-Q8_0.gguf"),
        find_model(name, "speech/mmproj-chatterbox-turbo-F16.gguf"),
    ) else {
        return;
    };
    let model = Arc::new(Model::load(&model).unwrap());
    let file = smallm::gguf::Gguf::open(&synth).unwrap();
    let projector = Arc::new(Projector::from_gguf(file, 0).unwrap());
    let voice = Voice::new(Arc::clone(&model), projector).unwrap();
    let config = SessionConfig {
        n_ctx: 2048,
        ..Default::default()
    };
    let mut session = Session::new(Arc::clone(&model), config).unwrap();
    // The sound of a text, how many pieces it came in, and why it ended.
    let mut say = |text: &str, stream: bool, max_tokens: usize| {
        let mut options = Options {
            stream,
            max_tokens,
            ..voice.options()
        };
        options.sampler.seed = 7;
        let (mut heard, mut pieces) = (Vec::new(), 0);
        let spoken = voice.speak(&mut session, text, &options, |progress| {
            heard.extend_from_slice(progress.samples);
            pieces += usize::from(!progress.samples.is_empty());
            true
        });
        let spoken = spoken.unwrap();
        assert_eq!(heard, spoken.samples);
        (heard, pieces, spoken.written.finish)
    };
    let first = "It was a bright cold day in April, and the wind was up.";
    let second = "The clocks were striking thirteen in the tower.";
    let one = say(first, false, 0);
    assert_eq!((one.1, one.2), (1, Finish::End));
    assert!(
        say(first, true, 0) == one,
        "a sentence is the same streamed"
    );
    let two = say(&format!("{first} {second}"), true, 0);
    assert_eq!((two.1, two.2), (2, Finish::End));
    // The first of two is the one alone, and the second follows it.
    assert!(two.0.starts_with(&one.0));
    assert!(two.0.len() > one.0.len() + 24_000);
    // The limit is for all of the parts.
    let cut = say(&format!("{first} {second}"), true, 20);
    assert_eq!((cut.1, cut.2), (1, Finish::Length));
}

/// How many steps of a speech may differ within the margin. Thousands of
/// codes compete at each step, so near ties are more common than in text:
/// five of 282 steps on an i7-14700K.
const MAX_SPEECH_TIES: usize = 15;

/// How close a wave must be to llama.cpp's, in decibels of signal to
/// difference. The vocoders round differently, and llama.cpp's wave is
/// rounded to 16 bits. A wrong transform scores near zero.
const WAVE_AGREEMENT: f64 = 55.0;

/// Replays a speech golden file against the engine.
fn check_speech(name: &str) {
    let folder = golden_dir().join("speech");
    let path = folder.join(format!("{name}.speech"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let field = |prefix: &str| {
        let line = text.lines().find_map(|line| line.strip_prefix(prefix));
        line.unwrap_or_else(|| panic!("{} has no '{prefix}' line", path.display()))
    };
    let (Some(model_path), Some(vocoder_path)) = (
        find_model(name, field("model ")),
        find_model(name, field("vocoder ")),
    ) else {
        return;
    };
    let model = Arc::new(Model::load(&model_path).unwrap());
    let mut vocoder = Vocoder::load(&vocoder_path, 4).unwrap();
    let speech = Speech::new(Arc::clone(&model), &vocoder, None).unwrap();
    let prompt = speech.prompt(field("text ")).unwrap();
    assert_same_tokens(&prompt, &ids(field("context ")), "speech prompt");

    // The codes, step by step along the reference's path.
    let greedy = ids(field("greedy "));
    let config = SessionConfig {
        n_ctx: prompt.len() + greedy.len() + 8,
        threads: 4,
        ..Default::default()
    };
    let mut session = Session::new(Arc::clone(&model), config).unwrap();
    session.eval(&prompt).unwrap();
    let mut ties = 0;
    for (step, &expected) in greedy.iter().enumerate() {
        let logits = session.logits();
        let chosen = argmax(logits);
        if chosen != expected {
            let margin = logits[chosen as usize] - logits[expected as usize];
            assert!(
                margin <= TIE_MARGIN,
                "step {step}: chose token {chosen}, the reference chose {expected}, {margin:.3} logits lower"
            );
            ties += 1;
        }
        if model.tokenizer().is_end(expected) {
            break;
        }
        session.eval(&[expected]).unwrap();
    }
    assert!(
        ties <= MAX_SPEECH_TIES,
        "{ties} steps differed within the tie margin"
    );

    // The wave of some codes, rounded to 16 bits as llama.cpp's is.
    let wave = vocoder.wave(&ids(field("wave "))).unwrap();
    let ours = wav::read(&wav::write(&wave, vocoder.sample_rate())).unwrap();
    let file = std::fs::read(folder.join(format!("{name}.wav"))).unwrap();
    let theirs = wav::read(&file).unwrap();
    assert_eq!(ours.samples.len(), theirs.samples.len(), "samples");
    let (mut signal, mut difference) = (0.0, 0.0);
    for (a, b) in ours.samples.iter().zip(&theirs.samples) {
        signal += (*b as f64).powi(2);
        difference += (*a as f64 - *b as f64).powi(2);
    }
    let agreement = 10.0 * (signal / difference.max(1e-30)).log10();
    eprintln!("the waves agree to {agreement:.1} dB");
    assert!(
        agreement > WAVE_AGREEMENT,
        "the waves agree to {agreement:.1} dB, less than {WAVE_AGREEMENT}"
    );
}

/// What a model answers about a sound, through the encoders of a llama.cpp
/// `mmproj` file: the pieces of the prompt, text and rows of media, and the
/// greedy tokens after it. The files in `golden/hear` come from
/// `tools/reference/media.c greedy`. Each test has a prompt with `<__media__>`
/// where the sound goes, and the reference's results. They share a sound:
/// the first seconds of John F. Kennedy's inaugural address, from
/// whisper.cpp's samples, as 8-bit samples at 16 kHz.
#[test]
fn ultravox_v0_5_llama_3_2_1b_hears() {
    check_hearing("ultravox-v0_5-llama-3_2-1b");
}

#[test]
fn voxtral_mini_3b_2507_hears() {
    check_hearing("Voxtral-Mini-3B-2507");
}

#[test]
fn qwen3_asr_0_6b_hears() {
    check_hearing("Qwen3-ASR-0.6B");
}

/// LFM3's encoder of sounds, wrapped as LFM3-Omni wraps its images.
#[test]
fn lfm3_omni_2b_hears() {
    check_hearing("LFM3-Omni-2B");
}

/// NVIDIA's FastConformer, with relative positions, under LFM2.5-Audio.
#[test]
fn lfm2_5_audio_1_5b_hears() {
    check_hearing("LFM2.5-Audio-1.5B");
}

/// Granite Speech's Conformer with Shaw's relative positions, a CTC head
/// in the middle and a Q-Former.
#[test]
fn granite_speech_hears() {
    check_hearing("granite-speech-4.1-2b");
}

/// Whisper's encoder with GLM-ASR's projector and its own first and last
/// rows.
#[test]
fn glm_asr_nano_hears() {
    check_hearing("GLM-ASR-Nano-2512");
}

/// Whisper's encoder on pieces of 4 seconds, with Higgs Audio's projector.
#[test]
fn higgs_audio_v3_stt_hears() {
    check_hearing("higgs-audio-v3-stt");
}

/// Whisper's encoder with MERaLiON's stacks and gated projector.
#[test]
fn meralion_2_3b_hears() {
    check_hearing("MERaLiON-2-3B");
}

/// Gemma 4's Conformer, with local attention and relative positions.
#[test]
fn gemma_4_e2b_hears() {
    check_hearing("gemma-4-E2B-it");
}

/// Cohere Transcribe's Conformer, whose rows the decoder attends to.
#[test]
fn cohere_transcribe_2_nano_hears() {
    check_hearing("cohere-transcribe-2.0-nano");
}

/// What models write while they listen, always with the likeliest token. The
/// files in `golden/live` come from `tools/reference/live.c`, and the sound is
/// the one of `golden/hear`.
#[test]
fn voxtral_mini_4b_realtime_writes_as_it_listens() {
    check_live("Voxtral-Mini-4B-Realtime-2602");
}

#[test]
fn lfm3_audio_2b_writes_as_it_listens() {
    check_live("LFM3-Audio-2B");
}

/// This one writes only after it heard a piece, in the same words as when the
/// sound is in a prompt.
#[test]
fn cohere_transcribe_2_nano_writes_after_it_listened() {
    check_live("cohere-transcribe-2.0-nano");
}

/// Speech is heard after a long silence, and a silence has no words. llama.cpp
/// starts its context anew there, so its text is no measure.
#[test]
fn lfm3_audio_2b_waits_through_a_silence() {
    use smallm::media::{Projector, Scribe, Until};
    let name = "LFM3-Audio-2B";
    let (Some(model), Some(projector)) = (
        find_model(name, "speech/LFM3-Audio-2B-Q4_K_M.gguf"),
        find_model(name, "speech/mmproj-LFM3-Audio-2B-Q8_0.gguf"),
    ) else {
        return;
    };
    let model = Arc::new(Model::load(&model).unwrap());
    let projector = Projector::open(&projector).unwrap();
    let speech = std::fs::read(golden_dir().join("hear/jfk.wav")).unwrap();
    let speech = wav::read(&speech).unwrap().samples;
    let mut session = live_session(&model);
    let mut scribe = Scribe::new(&model, &projector).unwrap();
    let mut text = String::new();
    let mut each = |piece: &str| {
        text.push_str(piece);
        true
    };
    // Longer than all that the context holds.
    for part in [&speech[..], &vec![0.0; 40 * 16_000], &speech[..]] {
        let more = scribe.hear(&mut session, part, Until::More, &mut each);
        assert!(more.unwrap());
    }
    scribe
        .hear(&mut session, &[], Until::End, &mut each)
        .unwrap();
    let times = text.matches("fellow American").count();
    assert!(times == 2 && text.len() < 100, "{text}");
}

/// What a model answers about an image, as [`check_hearing`] replays a
/// sound: the files in `golden/see` come from `tools/reference/media.c
/// greedy`. They share two images: a photo from llama.cpp's tests of mtmd,
/// and a picture of 1,100 by 900 pixels, which encoders that cut large
/// images into tiles cut.
#[test]
fn lfm2_vl_450m_sees() {
    check_seeing("LFM2-VL-450M");
}

#[test]
fn lfm2_vl_450m_sees_tiles() {
    check_seeing("LFM2-VL-450M-tiles");
}

#[test]
fn gemma_4_e2b_sees() {
    check_seeing("gemma-4-E2B-it");
}

#[test]
fn internvl3_1b_sees() {
    check_seeing("InternVL3-1B-Instruct");
}

/// LFM3's encoder of images: gated convolutions and attention in turn.
#[test]
fn lfm3_omni_2b_sees() {
    check_seeing("LFM3-Omni-2B");
}

/// MobileNetV5, a convolutional network with attention in its last stages.
#[test]
fn gemma_3n_e2b_sees() {
    check_seeing("gemma-3n-E2B-it");
}

/// Granite Vision 4.1: SigLIP, eight Q-Former streams, and the language
/// model's deepstack, which adds seven of them before its blocks.
#[test]
fn granite_vision_4_1_sees() {
    check_seeing("granite-vision-4.1-4b");
}

/// MiniCPM-V 4's slices and resampler, as its own processor cuts them,
/// with the image's number before it.
#[test]
fn minicpm_v_4_sees() {
    check_seeing("MiniCPM-V-4");
}

/// Janus Pro's SigLIP and GELU network on a square of gray.
#[test]
fn janus_pro_1b_sees() {
    check_seeing("Janus-Pro-1B");
}

/// LLaVA's graph with MobileVLM's first projector: blocks of MobileNet.
#[test]
fn mobilevlm_1_7b_sees() {
    check_seeing("MobileVLM-1.7B");
}

/// LLaVA's graph with CLIP's class row and MobileVLM V2's projector.
#[test]
fn mobilevlm_v2_1_7b_sees() {
    check_seeing("MobileVLM_V2-1.7B");
}

/// dots.ocr's encoder of 42 blocks with RMS norms and a 2D rope, reading
/// the text of `text.png`.
#[test]
fn dots_ocr_reads() {
    check_seeing("dots.ocr");
}

/// MiniCPM-OCR 1.0: MiniCPM-V's SigLIP and slices, and a merger of 2 by 2
/// patches, reading the text of `text.png`.
#[test]
fn minicpm_ocr_1_0_reads() {
    check_seeing("MiniCPM-OCR-1.0");
}

/// PaddleOCR-VL's SigLIP with a 2D rope, under its M-RoPE model, reading
/// the text of `text.png`.
#[test]
fn paddleocr_vl_1_8_reads() {
    check_seeing("PaddleOCR-VL-1.8");
}

/// Pixtral's encoder, with Mistral Small 3.1's merge of patches, under an
/// OCR model that reads the text of `text.png`.
#[test]
fn lightonocr_2_1b_reads() {
    check_seeing("LightOnOCR-2-1B");
}

/// DeepSeek-OCR: SAM's ViT-B with relative positions, whose places stand
/// in for the patches of a CLIP ViT-L, on four tiles and the whole image,
/// reading the text of `text.png`.
#[test]
fn deepseek_ocr_reads() {
    check_seeing("DeepSeek-OCR");
}

/// DeepSeek-OCR 2: SAM again, and a Qwen2 whose learned queries read its
/// places, reading the text of `text.png`.
#[test]
fn deepseek_ocr_2_reads() {
    check_seeing("DeepSeek-OCR-2");
}

/// HunyuanOCR: a ViT with resized positions and a projector of
/// convolutions, whose rows its model places by column and line, reading
/// the text of `text.png`.
#[test]
fn hunyuan_ocr_reads() {
    check_seeing("HunyuanOCR");
}

/// MiniCPM-V 4.6: SigLIP with a merger of 2 by 2 patches within it and
/// another after it, reading the text of `text.png`.
#[test]
fn minicpm_v_4_6_reads() {
    check_seeing("MiniCPM-V-4.6");
}

/// Mage-VL: a ViT whose pairs turn by two angles each, read in squares of 2
/// by 2 patches, reading the text of `text.png`.
#[test]
fn mage_vl_reads() {
    check_seeing("Mage-VL");
}

/// Youtu-VL: SigLIP 2's blocks in Qwen2.5-VL's windows, before a model
/// with latent attention, reading the text of `text.png`.
#[test]
fn youtu_vl_reads() {
    check_seeing("Youtu-VL-4B-Instruct");
}

/// Replays a golden file of hearing against the engine.
fn check_hearing(name: &str) {
    check_media("hear", name);
}

/// A session for a transcript, with room for a minute of it.
fn live_session(model: &Arc<Model>) -> Session {
    let config = SessionConfig {
        n_ctx: 1024,
        threads: 4,
        ..SessionConfig::default()
    };
    Session::new(Arc::clone(model), config).unwrap()
}

/// Replays a golden file of `golden/live` against the engine: the text and the
/// tokens of a sound that comes at once, and of one that comes in pieces.
fn check_live(name: &str) {
    use smallm::media::{Projector, Scribe, Until};
    let path = golden_dir().join("live").join(format!("{name}.live"));
    let golden = std::fs::read_to_string(&path).unwrap();
    let field = |prefix: &str| {
        let line = golden.lines().find_map(|line| line.strip_prefix(prefix));
        line.unwrap_or_else(|| panic!("{} has no '{prefix}' line", path.display()))
    };
    let (Some(model), Some(projector)) = (
        find_model(name, field("model ")),
        find_model(name, field("mmproj ")),
    ) else {
        return;
    };
    let model = Arc::new(Model::load(&model).unwrap());
    let projector = Projector::open(&projector).unwrap();
    assert!(Scribe::knows(&model, &projector));
    let sound = std::fs::read(golden_dir().join("hear").join(field("sound "))).unwrap();
    let sound = wav::read(&sound).unwrap();
    assert_eq!(sound.rate, Scribe::RATE);
    let mut session = live_session(&model);
    for piece in [sound.samples.len(), 1600, 1111] {
        session.clear();
        let mut scribe = Scribe::new(&model, &projector).unwrap();
        let mut text = String::new();
        let mut each = |piece: &str| {
            text.push_str(piece);
            true
        };
        for samples in sound.samples.chunks(piece) {
            let more = scribe.hear(&mut session, samples, Until::More, &mut each);
            assert!(more.unwrap());
        }
        scribe
            .hear(&mut session, &[], Until::End, &mut each)
            .unwrap();
        let tokens = scribe.tokens();
        assert_eq!(text, field("text "), "in pieces of {piece} samples");
        assert_eq!(tokens.to_string(), field("tokens "), "tokens");
        // There is nothing after the end.
        let late = scribe.hear(&mut session, &[0.0], Until::More, &mut |_| true);
        assert!(late.is_err());
    }
}

/// Replays a golden file of seeing against the engine.
fn check_seeing(name: &str) {
    check_media("see", name);
}

/// Replays a golden file of `golden/{kind}`, `hear` or `see`, against the
/// engine: the pieces of the prompt, and the answer step by step.
fn check_media(kind: &str, name: &str) {
    use smallm::media::{Attachment, Projector};
    use smallm::model::is_media;
    let folder = golden_dir().join(kind);
    let path = folder.join(format!("{name}.{kind}"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let field = |prefix: &str| {
        let line = text.lines().find_map(|line| line.strip_prefix(prefix));
        line.unwrap_or_else(|| panic!("{} has no '{prefix}' line", path.display()))
    };
    let (Some(model_path), Some(projector_path)) = (
        find_model(name, field("model ")),
        find_model(name, field("mmproj ")),
    ) else {
        return;
    };
    let model = Arc::new(Model::load(&model_path).unwrap());
    let projector = Projector::open(&projector_path).unwrap();
    let attachment = match kind {
        "hear" => {
            let sound = std::fs::read(folder.join(field("sound "))).unwrap();
            let sound = wav::read(&sound).unwrap();
            Attachment::new(projector.hear(&sound).unwrap())
        }
        _ => {
            let image = smallm::image::open(folder.join(field("image "))).unwrap();
            projector.attach_image(&image).unwrap()
        }
    };
    let prompt = std::fs::read_to_string(folder.join(format!("{name}.prompt"))).unwrap();
    let prompt = prompt.replace("<__media__>", attachment.marker());
    let prompt = smallm::generate::text_prompt(model.tokenizer(), &prompt, &[attachment]);

    // A decoder that attends to a sound reads the text after it alone, from a
    // token that it always starts with.
    let mut read = prompt.tokens().to_vec();
    let apart = model.attends_to_media().then(|| prompt.media()[0].end());
    if let Some(rows) = apart {
        read.insert(rows, model.decoder_start().unwrap());
    }

    // The pieces of the prompt: runs of text, and the rows of each piece of
    // media, which may follow each other (InternVL's tiles).
    let starts: Vec<usize> = prompt.media().iter().map(|placed| placed.start).collect();
    let mut pieces: Vec<String> = Vec::new();
    for (place, &token) in read.iter().enumerate() {
        let media = is_media(token);
        let last = pieces.last_mut();
        let joins = |piece: &&mut String| {
            piece.starts_with("media") == media && !(media && starts.contains(&place))
        };
        match last.filter(joins) {
            Some(piece) if media => {
                let rows: usize = piece["media ".len()..].parse().unwrap();
                *piece = format!("media {}", rows + 1);
            }
            Some(piece) => piece.push_str(&format!(" {token}")),
            None if media => pieces.push("media 1".to_string()),
            None => pieces.push(format!("text {token}")),
        }
    }
    let expected: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with("text ") || line.starts_with("media "))
        .collect();
    assert_eq!(pieces, expected, "the pieces of the prompt");

    // The answer, step by step along the reference's path.
    let greedy = ids(field("greedy "));
    let config = SessionConfig {
        n_ctx: prompt.len() + greedy.len() + 8,
        threads: 4,
        ..Default::default()
    };
    let mut session = Session::new(Arc::clone(&model), config).unwrap();
    match apart {
        Some(rows) => {
            session.encode_media(&prompt.media()[0].media).unwrap();
            session.eval(&read[rows..]).unwrap();
        }
        None => session.eval_prompt(&prompt, 0).unwrap(),
    }
    let mut ties = 0;
    for (step, &expected) in greedy.iter().enumerate() {
        let logits = session.logits();
        let chosen = argmax(logits);
        if chosen != expected {
            let margin = logits[chosen as usize] - logits[expected as usize];
            assert!(
                margin <= TIE_MARGIN,
                "step {step}: chose token {chosen}, the reference chose {expected}, {margin:.3} logits lower"
            );
            ties += 1;
        }
        if model.tokenizer().is_end(expected) {
            break;
        }
        session.eval(&[expected]).unwrap();
    }
    assert!(
        ties <= MAX_TIES,
        "{ties} steps differed within the tie margin"
    );
}

/// The prompts that a speech model's "tts" template writes for texts in
/// several languages and scripts, with numbers, symbols and none at all,
/// against llama.cpp's. The files in `golden/tts` come from
/// `tools/reference/prompt.cpp`, built with the engine of a llama.cpp that
/// has `standard.patch`. A file names the model whose template and
/// dictionaries it is, and the mmproj file whose letter-to-sound network
/// says the other words where it was used, or a template of its own beside
/// it. Then come a line for each case (`case`, the language, the voice and
/// the text, with tabs between) and one for what llama.cpp made of it: `=`
/// and the prompt, or `!` and an error, which is to be an error here too.
fn check_tts(name: &str) {
    use smallm::speech::TtsTemplate;
    let folder = golden_dir().join("tts");
    let path = folder.join(format!("{name}.tts"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let mut lines = text.lines();
    let head = lines.next().unwrap_or_default();
    let (head, mmproj) = match head.split(' ').collect::<Vec<_>>()[..] {
        [kind, file, mmproj] => (format!("{kind} {file}"), Some(mmproj)),
        _ => (head.to_string(), None),
    };
    let synth = match mmproj.map(|file| find_model(name, file)) {
        None => None,
        Some(None) => return,
        Some(Some(file)) => {
            use smallm::media::synth::Synth;
            let projector = smallm::media::Projector::open(&file).unwrap();
            let Synth::TinyVoca(synth) = Synth::bind(&projector).unwrap() else {
                panic!("only tiny-voca has a letter-to-sound network");
            };
            Some(synth)
        }
    };
    let sounds = |word: &str| synth.as_ref()?.sounds(word);
    let template = match head.split_once(' ') {
        Some(("template", file)) => {
            let source = std::fs::read_to_string(folder.join(file)).unwrap();
            TtsTemplate::parse(&source, "", "").unwrap()
        }
        Some(("model", file)) => {
            let Some(model) = find_model(name, file) else {
                return;
            };
            let model = Model::load(&model).unwrap();
            let tokenizer = model.tokenizer();
            let text_of = |token: Option<u32>| {
                let text = token.map(|token| tokenizer.token_text(token));
                String::from_utf8_lossy(text.unwrap_or_default()).into_owned()
            };
            let (bos, eos) = (text_of(tokenizer.bos()), text_of(tokenizer.eos()));
            let template = TtsTemplate::of(model.gguf(), &bos, &eos).unwrap();
            template.expect("the model has a tts template")
        }
        _ => panic!("{} names no model or template", path.display()),
    };
    // A newline of a text is `\n` in the file, and a backslash `\\`.
    let unescape = |line: &str| {
        let mut out = String::new();
        let mut chars = line.chars();
        while let Some(c) = chars.next() {
            match (c, c == '\\') {
                (_, true) => match chars.next() {
                    Some('n') => out.push('\n'),
                    Some(next) => out.push(next),
                    None => out.push(c),
                },
                _ => out.push(c),
            }
        }
        out
    };
    let mut differ = Vec::new();
    let mut count = 0;
    while let (Some(case), Some(expected)) = (lines.next(), lines.next()) {
        let case = case.strip_prefix("case ").expect("a case");
        let mut fields = case.splitn(3, '\t');
        let (language, voice) = (fields.next().unwrap(), fields.next().unwrap());
        let text = unescape(fields.next().unwrap());
        let ours = template.render(&text, language, voice, Some(&sounds));
        let same = match (expected.split_at(2), &ours) {
            (("= ", prompt), Ok(ours)) => unescape(prompt) == ours.as_str(),
            (("! ", _), Err(_)) => true,
            _ => false,
        };
        if !same {
            let ours = ours.map(|prompt| prompt.as_str().to_string());
            differ.push(format!(
                "{text:?} ({language}, {voice}): {ours:?}, not {expected}"
            ));
        }
        count += 1;
    }
    assert!(count > 0, "{} has no cases", path.display());
    assert!(
        differ.is_empty(),
        "{} prompts differ:\n{}",
        differ.len(),
        differ.join("\n")
    );
}

/// Kokoro's template, a port of misaki: English to phonemes, with a
/// lexicon, a tagger of parts of speech and a model of the sounds of
/// letters in its file, for American and British voices.
#[test]
fn kokoro_tts_template() {
    check_tts("Kokoro-82M");
}

/// tiny-voca's template, a port of dizione: English to its phonemes, a
/// sentence at a time.
#[test]
fn tiny_voca_tts_template() {
    check_tts("tiny-voca");
}

/// The same for words that no dictionary has, which the letter-to-sound
/// network of its mmproj file says.
#[test]
fn tiny_voca_letter_sounds() {
    check_tts("tiny-voca-sounds");
}

/// ZONOS3's template, which spells out numbers in eight languages.
#[test]
fn zonos3_tts_template() {
    check_tts("ZONOS3-Mini");
}

/// MiniMax Music 3's template, which cleans up a caption and lyrics. Its
/// file is beside the golden one, as the model is too large to test with.
#[test]
fn music3_tts_template() {
    check_tts("MiniMax-Music3");
}

/// YuE2's template, which tells the model whether to write a score before a
/// song, or gives it one.
#[test]
fn yue2_tts_template() {
    check_tts("YuE2-3B");
}
