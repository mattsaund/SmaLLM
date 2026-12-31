//! Goes on with an answer from the context that an earlier run of it left.
//!
//! The context (`model/kept.rs`) has the prompt, or the start of it, and the
//! tokens of the answer up to the last but one. That one is still to be
//! evaluated. The note beside it says which it is, how long the prompt is, and
//! what the sampler had come to when the token was picked.
//!
//! All else follows from the tokens: the text, what is reasoning and what a call
//! of a tool, and where the grammar stands. So the tokens go through the loop once
//! more, without a look at the model.

use crate::model::{Applied, Kept, Prompt, Session};
use crate::sampler::{self, Sampler};

/// What an earlier run left of an answer.
#[derive(Default)]
pub(super) struct Left {
    /// The tokens of the answer. The context has all but the last. None if the
    /// prompt was still being read.
    pub tokens: Vec<u32>,
    /// What the sampler had come to.
    sampler: Option<[u8; sampler::STATE]>,
}

impl Left {
    /// Has `sampler` go on from where it was.
    pub fn resume(&self, sampler: &mut Sampler) {
        if let Some(state) = &self.sampler {
            sampler.go_on_from(state);
        }
    }
}

/// The note for a context that is kept before `token` is evaluated, which
/// `sampler` picked last. The prompt has `prompt` tokens.
pub(super) fn note(prompt: usize, token: u32, sampler: &Sampler) -> Vec<u8> {
    let mut note = (prompt as u64).to_le_bytes().to_vec();
    note.extend(token.to_le_bytes());
    note.extend(sampler.state());
    note
}

/// Puts what was kept into `session`, if that is the context of `prompt` or of
/// an answer to it, read with the adapters as `applied` has them. Otherwise the
/// session is empty, and what was kept is deleted.
pub(super) fn find(
    kept: &Kept,
    session: &mut Session,
    prompt: &Prompt,
    applied: &Applied,
) -> Option<Left> {
    let note = kept.restore(session)?;
    let left = read(&note, session, prompt, applied);
    if left.is_none() {
        session.clear();
        kept.clear();
    }
    left
}

fn read(note: &[u8], session: &Session, prompt: &Prompt, applied: &Applied) -> Option<Left> {
    let (have, want) = (session.tokens(), prompt.tokens());
    if applied.same(session.applied()) < have.len() {
        return None;
    }
    if note.is_empty() {
        let is_start = have.len() < want.len() && want.starts_with(have);
        return (is_start && prompt.floor(have.len()) == have.len()).then(Left::default);
    }
    let mut tokens = have.strip_prefix(want)?.to_vec();
    let (len, note) = note.split_first_chunk()?;
    if u64::from_le_bytes(*len) != want.len() as u64 {
        return None;
    }
    let (token, state) = note.split_first_chunk()?;
    tokens.push(u32::from_le_bytes(*token));
    let n_vocab = session.model().config().n_vocab;
    let sampler = Some(state.try_into().ok()?);
    let are_tokens = tokens.iter().all(|&token| (token as usize) < n_vocab);
    are_tokens.then_some(Left { tokens, sampler })
}

#[cfg(test)]
mod tests {
    use super::super::tests::kinds_of_answers;
    use super::super::*;
    use crate::chat::tools::Syntax;
    use crate::json::Json;
    use crate::model::{Keeping, Model, SessionConfig};
    use crate::tensor::TensorType;
    use crate::testing::TinyModel;
    use std::path::PathBuf;
    use std::sync::Mutex;

    const THINK: u32 = 30;
    const CLOSE: u32 = 31;
    const CALL: u32 = 32;
    const END: u32 = 2;

    /// A model that knows how to reason and how to call a tool.
    fn model(arch: &'static str) -> Arc<Model> {
        let mut spec = TinyModel::new(arch, TensorType::Q8_0);
        spec.controls = vec![
            (THINK as usize, "<think>"),
            (CLOSE as usize, "</think>"),
            (CALL as usize, "[TOOL_CALLS]"),
            (33, "[ARGS]"),
        ];
        spec.words = vec![(10, "look"), (11, "{\"city\":\""), (12, "\"}")];
        Arc::new(Model::from_bytes(spec.build()).unwrap())
    }

    /// Answers that take note of more than their text while they are written.
    fn with_states() -> Vec<Options> {
        let tool = r#"{"type":"function","function":{"name":"look","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"#;
        let marker = || "[TOOL_CALLS]".to_string();
        let tools = ToolUse {
            syntax: Syntax::Named {
                open: marker(),
                between: "[ARGS]".to_string(),
                again: marker(),
            },
            tools: Arc::new(vec![Json::parse(tool).unwrap()]),
            begun: String::new(),
            live: true,
            one: false,
        };
        let tools = Arc::new(tools);
        let sampled = |seed: u64, calls: f32| SamplerConfig {
            temperature: 1.5,
            seed,
            logit_bias: vec![(THINK, f32::NEG_INFINITY), (END, -1.0), (CALL, calls)],
            ..Default::default()
        };
        let calls = [(1, 4.0), (2, 6.0), (3, 3.0)].map(|(seed, calls)| Options {
            max_tokens: 45,
            sampler: sampled(seed, calls),
            reasoning: true,
            reasoning_budget: Some(7),
            tools: Some(Arc::clone(&tools)),
            ..Default::default()
        });
        let grammar =
            Grammar::parse("root ::= \"w5\" \" \"? \"w\" [1-9] ([w0-9 ]{2,4} \"w7\"){2,9}")
                .unwrap();
        // What is no word does not fit after the one that it waits for.
        let marks = [0, 1, THINK, CLOSE, CALL, 33].map(|token| (token, f32::NEG_INFINITY));
        let waits = Options {
            max_tokens: 45,
            sampler: SamplerConfig {
                logit_bias: marks.into_iter().chain([(END, -1.0), (5, 2.0)]).collect(),
                ..sampled(4, 0.0)
            },
            grammar: Some(Arc::new(grammar)),
            triggers: vec![Trigger::Word("w5".to_string())],
            ..Default::default()
        };
        // More than the context has room for. It keeps the prompt, or less.
        let long = [Some(41), Some(1)].map(|keep| Options {
            max_tokens: 150,
            sampler: SamplerConfig {
                logit_bias: vec![(END, f32::NEG_INFINITY)],
                ..sampled(5, 0.0)
            },
            keep,
            ..Default::default()
        });
        calls.into_iter().chain([waits]).chain(long).collect()
    }

    /// All that is seen of an answer.
    #[derive(Debug, PartialEq)]
    struct Seen {
        /// The text, the reasoning, and the calls as they grow.
        said: [String; 3],
        ids: Vec<u32>,
        finish: Finish,
        counts: [usize; 4],
        context: Vec<u32>,
    }

    fn answer(session: &mut Session, prompt: &Prompt, options: &Options) -> (Seen, Stats) {
        let mut said = [String::new(), String::new(), String::new()];
        let mut ids = Vec::new();
        let stats = run_prompt_with(session, prompt, options, |piece| {
            said[usize::from(piece.reasoning)].push_str(piece.text);
            // Each call gets a number at random.
            for call in piece.begun.iter().chain(piece.calls) {
                said[2].push_str(&format!("{} {}\n", call.name, call.arguments));
            }
            ids.extend_from_slice(piece.ids);
            true
        });
        let stats = stats.unwrap();
        let seen = Seen {
            said,
            ids,
            finish: stats.finish,
            counts: [
                stats.generated_tokens,
                stats.reasoning_tokens,
                stats.context_tokens,
                stats.dropped_tokens,
            ],
            context: session.tokens().to_vec(),
        };
        (seen, stats)
    }

    #[test]
    fn an_answer_goes_on_from_the_context_that_was_kept() {
        let name = format!("smallm-left-{}", std::process::id());
        let path: PathBuf = std::env::temp_dir().join(name);
        let config = SessionConfig {
            n_ctx: 160,
            threads: 2,
            batch: 16,
            ..Default::default()
        };
        // Two batches and more, with a mark that opens the reasoning.
        let mut prompt: Vec<u32> = (0..40).map(|i| 3 + (i * 7 + i / 5) % 26).collect();
        prompt.push(THINK);
        let prompt = Prompt::from_tokens(prompt);
        let (mut within, mut calls, mut slid) = (0, 0, 0);
        for arch in [
            "llama", "gemma3", "lfm2", "olmoe", "rwkv7", "mamba2", "qwen35",
        ] {
            let model = model(arch);
            for options in kinds_of_answers().into_iter().chain(with_states()) {
                let options = Options {
                    ids: true,
                    exact: true,
                    ..options
                };
                // Each run is one of a program that has just started.
                let run = |options: &Options| {
                    let session = Session::new(Arc::clone(&model), config.clone());
                    answer(&mut session.unwrap(), &prompt, options)
                };
                let (whole, stats) = run(&options);
                calls += usize::from(!whole.said[2].is_empty());
                slid += usize::from(stats.dropped_tokens > 0);
                let keeping = |is_whole| Keeping {
                    every: Duration::ZERO,
                    rest: 0,
                    limit: u64::MAX,
                    is_whole,
                };
                // The file as it is in the middle of each save, and at the end.
                let files = Arc::new(Mutex::new(Vec::new()));
                let (to, from) = (Arc::clone(&files), path.clone());
                let look: crate::model::IsWhole = Arc::new(move || {
                    to.lock().unwrap().extend(std::fs::read(&from));
                    true
                });
                let kept = Kept::new(path.clone(), 5, keeping(Some(look)));
                let record = Record::new(Vec::new());
                let keeps = Options {
                    kept: Some(kept),
                    record: Some(Arc::clone(&record)),
                    // The number of saves is that of the tokens then.
                    guess: Some(0),
                    ..options.clone()
                };
                assert!(run(&keeps).0 == whole, "{arch}");
                let (_, tokens) = record.take().unwrap_or_default();
                let mut files = std::mem::take(&mut *files.lock().unwrap());
                files.push(std::fs::read(&path).unwrap());
                let saves = files.len();
                for at in [0, 1, 2, 3, 5, 8, 9, 12, 19, 30, 41, saves - 1] {
                    let Some(file) = files.get(at) else {
                        continue;
                    };
                    // The journal has a little more of the answer, or less.
                    for more in [0, 3, 20] {
                        std::fs::write(&path, file).unwrap();
                        let begun = tokens[..(at + more).min(tokens.len())].to_vec();
                        let again = Options {
                            kept: Some(Kept::new(path.clone(), 5, keeping(None))),
                            record: Some(Record::new(begun)),
                            ..options.clone()
                        };
                        let (seen, stats) = run(&again);
                        assert!(seen == whole, "{arch}: save {at} of {saves}, {more} more");
                        assert!(stats.reused_tokens >= 16, "{arch} {at}: {stats:?}");
                        within += usize::from(stats.reused_tokens == prompt.len());
                    }
                }
                let _ = std::fs::remove_file(&path);
            }
        }
        assert!(within > 500, "{within} from within the answer");
        assert!(calls > 10, "{calls} with calls");
        assert!(slid > 3, "{slid} that dropped a part");
    }

    #[test]
    fn a_context_of_something_else_is_not_gone_on_from() {
        let name = format!("smallm-left-other-{}", std::process::id());
        let path: PathBuf = std::env::temp_dir().join(name);
        let config = SessionConfig {
            threads: 1,
            batch: 8,
            ..Default::default()
        };
        let model = model("llama");
        let run = |prompt: Vec<u32>, probabilities| {
            let keeping = Keeping {
                every: Duration::ZERO,
                rest: 0,
                limit: u64::MAX,
                is_whole: None,
            };
            let options = Options {
                max_tokens: 9,
                ids: true,
                kept: Some(Kept::new(path.clone(), 5, keeping)),
                probabilities,
                sampler: SamplerConfig {
                    temperature: 0.0,
                    logit_bias: vec![(END, f32::NEG_INFINITY)],
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut session = Session::new(Arc::clone(&model), config.clone()).unwrap();
            let (seen, stats) = answer(&mut session, &Prompt::from_tokens(prompt), &options);
            (seen, stats.reused_tokens)
        };
        let prompt: Vec<u32> = (3..23).collect();
        let (first, reused) = run(prompt.clone(), None);
        assert_eq!(reused, 0);
        assert_eq!(run(prompt.clone(), None), (first, prompt.len()));
        // One that was cut short, one that goes on, and one that parts from it.
        let longer = [&prompt[..], &[4, 5]].concat();
        let other = [&prompt[..12], &[4, 5]].concat();
        for prompt in [prompt[..18].to_vec(), longer, other] {
            let (_, reused) = run(prompt.clone(), None);
            assert_eq!(reused, 0, "{prompt:?}");
            assert_eq!(run(prompt.clone(), None).1, prompt.len());
        }
        // How likely tokens were is only known while they are picked. So the
        // context is kept up to the last whole batch of the prompt.
        std::fs::remove_file(&path).unwrap();
        let (first, _) = run(prompt.clone(), Some(2));
        assert_eq!(run(prompt.clone(), Some(2)), (first, 16));
        std::fs::remove_file(&path).unwrap();
    }
}
