//! Filling in answers, checked against a plain loop over the same scores.
//! The scores themselves are checked in `model/tests.rs`.

use std::collections::BTreeMap;

use super::*;
use crate::tensor::TensorType;
use crate::testing::TinyModel;

/// The token masks are in the test models.
const MASK: u32 = 39;

fn diffuser(arch: &'static str) -> Diffuser {
    let model = Model::from_bytes(TinyModel::new(arch, TensorType::F32).build()).unwrap();
    let config = SessionConfig {
        threads: 2,
        ..Default::default()
    };
    Diffuser::new(Arc::new(model), config).unwrap()
}

/// Options that always take the most likely token.
fn greedy(algorithm: Algorithm, schedule: Schedule, canvas: usize, steps: usize) -> Options {
    Options {
        canvas,
        steps,
        algorithm,
        schedule: Some(schedule),
        sampler: SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        },
    }
}

fn softmax(logits: &[f32]) -> Vec<f64> {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let shares: Vec<f64> = logits.iter().map(|&v| (v as f64 - top).exp()).collect();
    let sum: f64 = shares.iter().sum();
    shares.iter().map(|share| share / sum).collect()
}

/// What the canvas holds before every step, and at the end.
fn plain(diffuser: &mut Diffuser, prompt: &[u32], options: &Options) -> Vec<Vec<u32>> {
    let shifted = diffuser.model.config().diffusion.unwrap().shifted;
    let (len, schedule) = (options.canvas, options.schedule.unwrap());
    let mut canvas = [prompt, &vec![MASK; len - prompt.len()]].concat();
    let mut seen = vec![canvas.clone()];
    let (parts, steps) = match schedule {
        Schedule::Timesteps { .. } => (vec![(0, len)], options.steps),
        Schedule::Blocks { length } => {
            let count = len / length;
            let blocks = (0..count).map(|block| prompt.len() + block * length);
            let blocks = blocks.map(|start| (start, (start + length).min(len)));
            (blocks.collect(), options.steps / count)
        }
    };
    for (start, end) in parts {
        let masks = |canvas: &[u32]| -> Vec<usize> {
            (start..end.max(start))
                .filter(|&i| canvas[i] == MASK)
                .collect()
        };
        let all = masks(&canvas).len();
        for step in 0..steps {
            let left = masks(&canvas);
            let count = match schedule {
                Schedule::Timesteps { eps } => {
                    let t = 1.0 - step as f64 / steps as f64 * (1.0 - eps as f64);
                    let s = 1.0 - (step + 1) as f64 / steps as f64 * (1.0 - eps as f64);
                    match step + 1 == steps {
                        true => left.len(),
                        // Away from where rounding could go either way.
                        false => (left.len() as f64 * (1.0 - s / t) + 1e-7) as usize,
                    }
                }
                Schedule::Blocks { .. } => all / steps + usize::from(step < all % steps),
            };
            let mut scores = BTreeMap::new();
            let rows: Vec<usize> = (0..len).collect();
            diffuser
                .read(&canvas, &rows, |row, logits| {
                    scores.insert(row, softmax(logits));
                })
                .unwrap();
            // How sure it is, then the earliest.
            let mut guesses: Vec<(f64, usize, u32)> = left
                .iter()
                .map(|&place| {
                    let row = if shifted { place.max(1) - 1 } else { place };
                    let odds = &scores[&row];
                    let mut order: Vec<usize> = (0..odds.len()).collect();
                    order.sort_by(|&a, &b| odds[b].total_cmp(&odds[a]));
                    let sure = match options.algorithm {
                        Algorithm::Confidence => odds[order[0]],
                        Algorithm::Margin => odds[order[0]] - odds[order[1]],
                        Algorithm::Entropy => odds.iter().map(|p| p * p.ln()).sum(),
                        _ => unreachable!("not up to chance here"),
                    };
                    (sure, place, order[0] as u32)
                })
                .collect();
            guesses.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for &(_, place, token) in guesses.iter().take(count) {
                canvas[place] = token;
            }
            if count.min(left.len()) > 0 {
                seen.push(canvas.clone());
            }
        }
    }
    seen
}

#[test]
fn a_canvas_is_filled_in_like_a_plain_loop_does_it() {
    let prompt = [1, 5, 9, 12, 7, 30, 8];
    for arch in ["dream", "llada", "llada-moe", "rnd1"] {
        let mut diffuser = diffuser(arch);
        for algorithm in [Algorithm::Confidence, Algorithm::Margin, Algorithm::Entropy] {
            for (schedule, canvas, steps) in [
                (Schedule::Timesteps { eps: 1e-3 }, 48, 12),
                (Schedule::Timesteps { eps: 0.25 }, 40, 40),
                (Schedule::Blocks { length: 8 }, 48, 24),
                (Schedule::Blocks { length: 16 }, 32, 64),
            ] {
                let options = greedy(algorithm, schedule, canvas, steps);
                let expected = plain(&mut diffuser, &prompt, &options);
                let what = format!("{arch} {algorithm:?} {schedule:?}");
                let mut seen = Vec::new();
                let answer = diffuser
                    .fill(&prompt, &options, |progress| {
                        assert!(progress.step < progress.steps && progress.mask == MASK);
                        seen.push([&prompt[..], progress.answer].concat());
                        true
                    })
                    .unwrap();
                // It may end early, when the answer does.
                assert_eq!(seen, expected[..seen.len()], "{what}");
                assert_eq!(answer.steps, seen.len(), "{what}");
                let last = &expected[answer.steps];
                let end = |&&token: &&u32| !diffuser.model.tokenizer().is_end(token);
                let text = last[prompt.len()..].iter().take_while(end);
                let text: Vec<u32> = text.copied().collect();
                let ended = text.len() < canvas - prompt.len();
                assert!(ended || answer.steps + 1 == expected.len(), "{what}");
                let text: Vec<u32> = text.into_iter().filter(|&token| token != MASK).collect();
                assert_eq!(answer.tokens, text, "{what}");
                assert!(!answer.canceled);
            }
        }
    }
}

#[test]
fn schedules_put_in_every_mask() {
    for masks in [1, 2, 5, 31, 32, 100, 505] {
        for steps in [1, 2, 7, 8, 128, 300] {
            for schedule in [
                Schedule::Timesteps { eps: 1e-3 },
                Schedule::Timesteps { eps: 0.0 },
                Schedule::Timesteps { eps: 0.9 },
                // Nonsense, which still has to end.
                Schedule::Timesteps { eps: 3.0 },
                Schedule::Timesteps { eps: f32::NAN },
                Schedule::Blocks { length: 32 },
            ] {
                let mut left = masks;
                for step in 0..steps {
                    left -= schedule.count(step, steps, left, masks);
                }
                assert_eq!(left, 0, "{schedule:?}: {masks} masks in {steps} steps");
            }
        }
    }
    // Half of the steps fill half of the canvas.
    let schedule = Schedule::Timesteps { eps: 0.0 };
    let mut left = 512;
    for step in 0..64 {
        left -= schedule.count(step, 128, left, 512);
    }
    assert!((250..=275).contains(&left), "{left}");
    // llama.cpp's defaults: 16 blocks of 8 steps, of which the prompt saves
    // some.
    let schedule = Schedule::Blocks { length: 32 };
    let (blocks, steps) = schedule.parts(100, 512, 128);
    assert_eq!((blocks.len(), steps), (13, 8));
    assert_eq!(
        (blocks[0].clone(), blocks[12].clone()),
        (100..132, 484..512)
    );
    // What does not divide is rounded up.
    assert_eq!(schedule.parts(10, 50, 1), (vec![10..42, 42..50], 1));
}

/// Options that leave guesses to chance.
fn chance(algorithm: Algorithm, schedule: Schedule, seed: u64) -> Options {
    Options {
        sampler: SamplerConfig {
            temperature: 0.8,
            seed,
            ..Default::default()
        },
        ..greedy(algorithm, schedule, 64, 16)
    }
}

#[test]
fn a_seed_repeats_its_answer() {
    let prompt = [1, 5, 9];
    let mut diffuser = diffuser("dream");
    for algorithm in Algorithm::ALL {
        for schedule in [
            Schedule::Timesteps { eps: 1e-3 },
            Schedule::Blocks { length: 32 },
        ] {
            let mut fill = |seed| {
                let options = chance(algorithm, schedule, seed);
                let answer = diffuser.fill(&prompt, &options, |_| true).unwrap();
                assert!(answer.steps > 0 && answer.canvas == 64);
                answer.tokens
            };
            let (first, again, other) = (fill(3), fill(3), fill(4));
            assert_eq!(first, again, "{algorithm:?}");
            assert_ne!(first, other, "{algorithm:?}");
        }
    }
}

#[test]
fn one_candidate_is_put_in_from_the_left() {
    // It is as sure of every guess, and the first masks go first.
    let mut diffuser = diffuser("dream");
    let mut options = chance(Algorithm::Confidence, Schedule::Timesteps { eps: 1e-3 }, 1);
    options.sampler.top_k = 1;
    let mut masks = Vec::new();
    diffuser
        .fill(&[1, 5, 9], &options, |progress| {
            let first = progress.answer.iter().position(|&token| token == MASK);
            masks.push(first.unwrap());
            true
        })
        .unwrap();
    assert!(masks.windows(2).all(|pair| pair[0] < pair[1]), "{masks:?}");
}

#[test]
fn an_answer_ends_at_its_end_token() {
    let mut diffuser = diffuser("llada");
    let mut options = chance(Algorithm::Confidence, Schedule::Blocks { length: 8 }, 1);
    options.sampler.logit_bias = vec![(2, 1000.0)];
    let answer = diffuser.fill(&[1, 5, 9], &options, |_| true).unwrap();
    // The first block is full of them, so that the others can be left alone.
    assert!(answer.tokens.is_empty());
    assert_eq!(answer.steps, 2);
    // Stopped, it has what was put in by then.
    options.sampler.logit_bias = vec![(2, -1000.0), (MASK, -1000.0)];
    let mut left = 5;
    let answer = diffuser
        .fill(&[1, 5, 9], &options, |_| {
            left -= 1;
            left > 0
        })
        .unwrap();
    assert!(answer.canceled && answer.steps == 4);
    assert_eq!(answer.tokens.len(), 16);
}

#[test]
fn what_cannot_be_filled_in_is_refused() {
    let mut diffuser = diffuser("dream");
    let schedule = Schedule::Timesteps { eps: 1e-3 };
    let options = greedy(Algorithm::Confidence, schedule, 8, 4);
    for prompt in [&[][..], &[1; 8], &[1; 9], &[40]] {
        assert!(diffuser.fill(prompt, &options, |_| true).is_err());
    }
    let full = diffuser.fill(&[1; 9], &options, |_| true);
    assert!(matches!(full, Err(Error::ContextFull { .. })));
    let blocks = Schedule::Blocks { length: 0 };
    let options = greedy(Algorithm::Confidence, blocks, 8, 4);
    assert!(diffuser.fill(&[1], &options, |_| true).is_err());
    // No steps count as one, and a canvas that is too large for a batch is
    // no canvas.
    let options = greedy(Algorithm::Confidence, schedule, 8, 0);
    assert_eq!(diffuser.fill(&[1], &options, |_| true).unwrap().steps, 1);
    let options = greedy(Algorithm::Confidence, schedule, 1 << 20, 4);
    assert!(diffuser.fill(&[1], &options, |_| true).is_err());
    // It still works afterwards.
    let options = greedy(Algorithm::Confidence, schedule, 8, 4);
    assert!(diffuser.fill(&[1], &options, |_| true).is_ok());
    let llama = Model::from_bytes(TinyModel::new("llama", TensorType::F32).build()).unwrap();
    assert!(Diffuser::new(Arc::new(llama), SessionConfig::default()).is_err());
    // A mask outside of the vocabulary is none.
    let mut bytes = TinyModel::new("dream", TensorType::F32).build();
    let key = b"tokenizer.ggml.mask_token_id";
    let found = bytes.windows(key.len()).position(|window| window == key);
    bytes[found.unwrap() + key.len() + 4] = 40;
    let model = Arc::new(Model::from_bytes(bytes).unwrap());
    let mut diffuser = Diffuser::new(model, SessionConfig::default()).unwrap();
    assert!(diffuser.fill(&[1], &options, |_| true).is_err());
}

#[test]
fn algorithms_go_by_name_and_by_number() {
    for (number, algorithm) in Algorithm::ALL.into_iter().enumerate() {
        assert_eq!(Algorithm::from_name(algorithm.name()), Some(algorithm));
        assert_eq!(Algorithm::from_name(&number.to_string()), Some(algorithm));
    }
    assert_eq!(Algorithm::from_name("5"), None);
    assert_eq!(Algorithm::default(), Algorithm::ALL[4]);
}
