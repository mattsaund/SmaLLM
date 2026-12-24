//! T5 against a plain reimplementation, and what a context of one keeps.
//! `tests/media.rs` has the same for a decoder that attends to a sound.

use std::sync::Arc;

use super::super::plain::{Plain, Small, T5Shape, VOCAB, damaged, relative_error};
use super::super::tests::adapters::{adapter_and_merged, gguf};
use super::super::{CacheType, Embedder, Model, Pooling, Session, SessionConfig};
use crate::error::Error;
use crate::generate::{self, Finish, Options};
use crate::sampler::SamplerConfig;
use crate::tensor::TensorType;

mod media;

const START: u32 = 2;

/// A small T5.
#[derive(Clone)]
struct Spec {
    shape: T5Shape,
    ty: TensorType,
    /// Blocks of the decoder.
    decoder: usize,
    tied: bool,
}

impl Spec {
    fn new() -> Spec {
        Spec {
            shape: T5Shape {
                d: 32,
                heads: 4,
                head_dim: 8,
                layers: 3,
                ff: 48,
                gated: true,
                distances: 1,
                eps: 1e-5,
            },
            ty: TensorType::F32,
            decoder: 3,
            tied: false,
        }
    }

    /// Flan-T5's shape, and the others there are.
    fn all() -> Vec<Spec> {
        let mut plain = Spec::new();
        plain.shape.gated = false;
        plain.shape.head_dim = 12;
        plain.tied = true;
        let mut deeper = Spec::new();
        deeper.decoder = 5;
        deeper.shape.distances = 2;
        let mut shallow = Spec::new();
        shallow.decoder = 1;
        vec![Spec::new(), plain, deeper, shallow]
    }

    fn file(&self) -> Small {
        let s = &self.shape;
        let mut file = Small::new("t5", self.ty, 23);
        for (key, value) in [
            ("context_length", 256),
            ("embedding_length", s.d),
            ("block_count", s.layers),
            ("decoder_block_count", self.decoder),
            ("feed_forward_length", s.ff),
            ("attention.head_count", s.heads),
            ("attention.key_length", s.head_dim),
            ("attention.value_length", s.head_dim),
            ("attention.relative_buckets_count", 32),
            ("decoder_start_token_id", START as usize),
        ] {
            file.set(key, value);
        }
        file.set_f32("attention.layer_norm_rms_epsilon", s.eps as f32);
        file.scaled("token_embd.weight", VOCAB, s.d, 1.0);
        if !self.tied {
            file.matrix("output.weight", VOCAB, s.d);
        }
        s.write(&mut file, "enc", s.layers);
        s.write(&mut file, "dec", self.decoder);
        file
    }

    fn load(&self) -> Arc<Model> {
        Arc::new(Model::from_bytes(self.file().build()).unwrap())
    }

    /// The logits after each of `written`, about `read`, computed plainly.
    fn logits(&self, model: &Model, read: &[u32], written: &[u32]) -> Vec<Vec<f64>> {
        let file = Plain(model.gguf());
        let s = &self.shape;
        let encoded = s.run(&file, "enc", s.layers, read, None);
        let states = s.run(&file, "dec", self.decoder, written, Some(&encoded));
        let output = if self.tied { "token_embd" } else { "output" };
        states.iter().map(|row| file.apply(output, row)).collect()
    }
}

fn tokens(n: usize, salt: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i * 7 + i / 5 + salt) % VOCAB) as u32)
        .collect()
}

fn session(model: &Arc<Model>, threads: usize, batch: usize) -> Session {
    let config = SessionConfig {
        n_ctx: 400,
        threads,
        batch,
        cache: CacheType::F32,
        ..Default::default()
    };
    Session::new(Arc::clone(model), config).unwrap()
}

#[test]
fn the_decoder_matches_a_plain_one() {
    for spec in Spec::all() {
        let model = spec.load();
        assert_eq!(model.decoder_start(), Some(START));
        // Long enough for distances that share a bucket, in both stacks.
        for (read, written) in [(1, 1), (9, 5), (150, 20), (12, 140)] {
            let (read, written) = (tokens(read, 0), tokens(written, 3));
            let expected = spec.logits(&model, &read, &written);
            for (threads, batch) in [(1, 64), (3, 8), (2, 1)] {
                let mut session = session(&model, threads, batch);
                session.encode(&read).unwrap();
                assert_eq!(session.encoded(), &read[..]);
                let mut all = Vec::new();
                session
                    .eval_each(&written, |_, logits| all.push(logits.to_vec()))
                    .unwrap();
                assert_eq!(all.len(), written.len());
                for (got, expected) in all.iter().zip(&expected) {
                    let error = relative_error(got, expected);
                    let what = (spec.shape.gated, spec.decoder, read.len(), written.len());
                    assert!(error < 2e-4, "{what:?} batch {batch}: error {error}");
                }
                // One by one, after another prompt and another answer.
                session.encode(&tokens(20, 9)).unwrap();
                session.eval(&tokens(4, 1)).unwrap();
                session.encode(&read).unwrap();
                assert!(session.tokens().is_empty());
                for &token in &written {
                    session.eval(&[token]).unwrap();
                }
                let error = relative_error(session.logits(), expected.last().unwrap());
                assert!(error < 2e-4, "one by one: error {error}");
            }
        }
    }
}

#[test]
fn quantized_models_and_smaller_caches_stay_close_to_a_plain_one() {
    for mut spec in Spec::all() {
        let (read, written) = (tokens(30, 0), tokens(12, 3));
        for (ty, cache, limit) in [
            (TensorType::Q8_0, CacheType::F32, 0.1),
            (TensorType::F32, CacheType::F16, 0.02),
            (TensorType::F32, CacheType::Q8, 0.2),
            (TensorType::F32, CacheType::Q4, 0.2),
        ] {
            spec.ty = ty;
            let model = spec.load();
            let expected = spec.logits(&model, &read, &written).pop().unwrap();
            let config = SessionConfig {
                n_ctx: 64,
                threads: 2,
                cache,
                ..Default::default()
            };
            let mut session = Session::new(Arc::clone(&model), config).unwrap();
            session.encode(&read).unwrap();
            session.eval(&written).unwrap();
            let error = relative_error(session.logits(), &expected);
            assert!(error < limit, "{ty:?} {cache:?}: error {error}");
        }
    }
}

#[test]
fn a_context_goes_back_and_is_saved_with_what_was_read() {
    let spec = Spec::new();
    let model = spec.load();
    let (read, written) = (tokens(300, 0), tokens(30, 3));
    let expected = spec.logits(&model, &read, &written);
    let mut session = session(&model, 2, 8);
    session.encode(&read).unwrap();
    session.eval(&written).unwrap();
    // Back into what was written, and on from there.
    session.truncate(11);
    session.eval(&written[11..20]).unwrap();
    assert!(relative_error(session.logits(), &expected[19]) < 2e-4);
    // Another session goes on with both.
    let mut file = Vec::new();
    session.save(&mut file, b"note").unwrap();
    let mut other = self::session(&model, 1, 64);
    other.encode(&tokens(5, 1)).unwrap();
    assert_eq!(other.restore(&mut &file[..]).unwrap(), b"note");
    assert_eq!(other.encoded(), &read[..]);
    assert_eq!(other.tokens(), &written[..20]);
    other.eval(&written[20..]).unwrap();
    assert!(relative_error(other.logits(), &expected[29]) < 2e-4);
    // A file that ends early leaves nothing behind.
    for len in [file.len() - 1, file.len() - 100, file.len() / 2, 200] {
        assert!(other.restore(&mut &file[..len]).is_err());
        assert!(other.tokens().is_empty() && other.encoded().is_empty());
        assert!(other.eval(&written[..1]).is_err());
    }
    // Clearing keeps what the encoder read.
    session.clear();
    session.eval(&written).unwrap();
    assert!(relative_error(session.logits(), &expected[29]) < 2e-4);
    // It is part of what a context costs.
    let held = session.cache_bytes();
    session.encode(&read[..10]).unwrap();
    assert!(session.cache_bytes() < held);
    // Contexts about other prompts cannot go on from this one.
    assert!(session.start().is_none());
}

#[test]
fn a_context_shifts_without_losing_its_prompt() {
    let spec = Spec {
        decoder: 1,
        ..Spec::new()
    };
    let model = spec.load();
    let (read, written) = (tokens(20, 0), tokens(40, 3));
    let mut session = session(&model, 1, 64);
    session.encode(&read).unwrap();
    session.eval(&written[..30]).unwrap();
    session.shift(4, 10);
    session.eval(&written[30..]).unwrap();
    // In one block, a key only depends on its token.
    let kept: Vec<u32> = [&written[..4], &written[14..]].concat();
    assert_eq!(session.tokens(), &kept[..]);
    let expected = spec.logits(&model, &read, &kept).pop().unwrap();
    assert!(relative_error(session.logits(), &expected) < 2e-4);
}

#[test]
fn the_encoder_reads_again_for_other_scales_of_adapters() {
    let bytes = Spec::new().file().build();
    let pick = |name: &str| name.contains("attn_q") || name.contains("ffn_up");
    let (adapter, merged) = adapter_and_merged(&bytes, 0.5, 1, pick);
    let base = Arc::new(Model::from_bytes(bytes.clone()).unwrap());
    let merged = Arc::new(Model::from_bytes(merged).unwrap());
    let mut model = Model::from_bytes(bytes).unwrap();
    model.adapt_from(gguf(adapter), 1.0).unwrap();
    let model = Arc::new(model);
    let read = tokens(30, 1);
    // How many tokens were not read again, and what was written.
    let answer = |session: &mut Session| {
        let stats = generate::run_tokens(session, &read, &greedy(6), |_| true).unwrap();
        (stats.reused_tokens, session.tokens().to_vec())
    };
    let of_base = answer(&mut session(&base, 1, 16)).1;
    let of_merged = answer(&mut session(&merged, 1, 16)).1;
    assert_ne!(of_base, of_merged);
    let mut session = session(&model, 1, 16);
    for (scale, reused, expected) in [
        (0.5, 0, &of_merged),
        (0.5, read.len(), &of_merged),
        (0.0, 0, &of_base),
        (0.0, read.len(), &of_base),
        (0.5, 0, &of_merged),
    ] {
        session.set_adapters(&[scale]).unwrap();
        assert_eq!(answer(&mut session), (reused, expected.clone()), "{scale}");
    }
}

#[test]
fn several_conversations_read_their_own_prompts() {
    let spec = Spec::new();
    let model = spec.load();
    let first = session(&model, 2, 16);
    let sessions: Vec<Session> = (0..3).map(|_| first.sibling()).collect();
    let threads: Vec<_> = sessions
        .into_iter()
        .enumerate()
        .map(|(index, mut session)| {
            std::thread::spawn(move || {
                let (read, written) = (tokens(10 + 9 * index, index), tokens(15, index));
                session.encode(&read).unwrap();
                let mut all = Vec::new();
                for &token in &written {
                    session.eval(&[token]).unwrap();
                    all.push(session.logits().to_vec());
                }
                (read, written, all)
            })
        })
        .collect();
    for thread in threads {
        let (read, written, all) = thread.join().unwrap();
        let expected = spec.logits(&model, &read, &written);
        for (got, expected) in all.iter().zip(&expected) {
            assert!(relative_error(got, expected) < 2e-4);
        }
    }
}

/// Options that always give the same answer.
fn greedy(max_tokens: usize) -> Options {
    Options {
        max_tokens,
        sampler: SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        },
        ..Options::default()
    }
}

#[test]
fn generation_reads_with_the_encoder_and_writes_with_the_decoder() {
    let spec = Spec::new();
    let model = spec.load();
    let prompt = tokens(12, 0);
    // What a plain loop writes.
    let mut written = vec![START];
    for _ in 0..8 {
        let logits = spec.logits(&model, &prompt, &written).pop().unwrap();
        let best = (0..VOCAB).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
        written.push(best.unwrap() as u32);
    }
    let ended = written[1..]
        .iter()
        .position(|&token| model.tokenizer().is_end(token));
    let steps = ended.unwrap_or(8);
    let mut session = session(&model, 1, 16);
    for guess in [Some(0), None] {
        let mut options = greedy(steps.max(1));
        options.guess = guess;
        let mut answer = String::new();
        let stats = generate::run_tokens(&mut session, &prompt, &options, |text| {
            answer.push_str(text);
            true
        })
        .unwrap();
        assert_eq!(stats.prompt_tokens, prompt.len());
        assert_eq!(session.encoded(), &prompt[..]);
        assert_eq!(stats.generated_tokens, steps);
        let expected = model.tokenizer().decode(&written[1..=steps], false);
        assert_eq!(answer, expected);
    }
    // The same prompt again is not read again, and another one is.
    let stats = generate::run_tokens(&mut session, &prompt, &greedy(2), |_| true).unwrap();
    assert_eq!(stats.reused_tokens, prompt.len());
    let stats = generate::run_tokens(&mut session, &tokens(9, 2), &greedy(2), |_| true).unwrap();
    assert_eq!((stats.reused_tokens, stats.prompt_tokens), (0, 9));
    // The answer has the whole window, whatever the prompt took of its own.
    let config = SessionConfig {
        n_ctx: 24,
        threads: 1,
        ..Default::default()
    };
    let mut small = Session::new(Arc::clone(&model), config).unwrap();
    let mut options = greedy(60);
    // An end token would cut the answer short.
    options.sampler.logit_bias = vec![(2, f32::NEG_INFINITY)];
    let stats = generate::run_tokens(&mut small, &tokens(24, 0), &options, |_| true).unwrap();
    assert_eq!(stats.finish, Finish::Length);
    assert!(stats.dropped_tokens > 0);
    assert_eq!(small.tokens()[0], START);
    // A prompt that is too long loses its oldest tokens.
    let long = tokens(50, 0);
    let stats = generate::run_tokens(&mut small, &long, &options, |_| true).unwrap();
    assert_eq!(small.encoded().len(), 24);
    assert_eq!(stats.prompt_tokens, 24);
    options.overflow = generate::Overflow::Stop;
    let error = generate::run_tokens(&mut small, &long, &options, |_| true);
    assert!(matches!(error, Err(Error::ContextFull { .. })));
}

#[test]
fn what_cannot_be_read_is_refused() {
    let model = Spec::new().load();
    let mut session = session(&model, 1, 16);
    // Nothing to write about yet.
    assert!(session.eval(&[START]).is_err());
    assert!(session.encode(&[]).is_err());
    assert!(session.encode(&[VOCAB as u32]).is_err());
    assert!(session.encode(&tokens(401, 0)).is_err());
    session.encode(&tokens(400, 0)).unwrap();
    session.eval(&[START]).unwrap();
    assert!(Embedder::with_pooling(Arc::clone(&model), 1, Pooling::Mean).is_err());
    assert!(Embedder::new(model, 1).is_err());
    // A model without an encoder.
    let spec = crate::testing::TinyModel::new("llama", TensorType::F32);
    let llama = Arc::new(Model::from_bytes(spec.build()).unwrap());
    assert_eq!(llama.decoder_start(), None);
    let mut session = self::session(&llama, 1, 16);
    assert!(session.encode(&[1]).is_err());
}

#[test]
fn damaged_files_do_no_harm() {
    for spec in Spec::all() {
        damaged(&spec.file().build());
    }
}

#[test]
fn files_with_faults_are_refused() {
    let bytes = Spec::new().file().build();
    let changed = |key: &str, value: u32| {
        let mut bytes = bytes.clone();
        let key = format!("t5.{key}");
        let at = bytes
            .windows(key.len())
            .position(|window| window == key.as_bytes())
            .unwrap()
            + key.len()
            + 4;
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        Model::from_bytes(bytes)
    };
    for buckets in [0, 1, 31, 4096, u32::MAX] {
        assert!(changed("attention.relative_buckets_count", buckets).is_err());
    }
    for start in [VOCAB as u32, u32::MAX] {
        assert!(changed("decoder_start_token_id", start).is_err());
    }
    for blocks in [0, 4, 1 << 20, u32::MAX] {
        assert!(changed("decoder_block_count", blocks).is_err());
        assert!(changed("block_count", blocks).is_err());
    }
    for key in [
        "embedding_length",
        "feed_forward_length",
        "attention.head_count",
        "attention.key_length",
        "attention.value_length",
    ] {
        for value in [0, 1, 3, 5, 1 << 19, u32::MAX] {
            assert!(changed(key, value).is_err(), "{key} {value}");
        }
    }
    // A stack that is shorter runs, and leaves tensors unused.
    let model = Arc::new(changed("decoder_block_count", 2).unwrap());
    let mut session = session(&model, 1, 16);
    session.encode(&tokens(3, 0)).unwrap();
    session.eval(&[START]).unwrap();
    for name in [
        "enc.blk.1.attn_q",
        "dec.blk.2.cross_attn_v",
        "dec.output_norm",
    ] {
        let mut renamed = bytes.clone();
        let at = renamed
            .windows(name.len())
            .position(|window| window == name.as_bytes())
            .unwrap();
        renamed[at] = b'x';
        assert!(Model::from_bytes(renamed).is_err(), "{name}");
    }
    // The first block of each stack must have its biases.
    for name in ["enc.blk.0.attn_rel_b", "dec.blk.0.attn_rel_b"] {
        let mut renamed = bytes.clone();
        let at = renamed
            .windows(name.len())
            .position(|window| window == name.as_bytes())
            .unwrap();
        renamed[at] = b'x';
        assert!(Model::from_bytes(renamed).is_err(), "{name}");
    }
}
