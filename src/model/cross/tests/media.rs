//! The decoder of Cohere Transcribe against a plain reimplementation: what it
//! writes about the rows of a sound, and what a context keeps of those.

use std::sync::Arc;

use super::super::super::plain::{Plain, Small, VOCAB, add, attend, damaged, relative_error};
use super::super::super::tests::adapters::{adapter_and_merged, gguf};
use super::super::super::{CacheType, Layout, Media, Model, Prompt, Session, SessionConfig};
use super::{greedy, session, tokens};
use crate::error::Error;
use crate::generate::{self, Overflow};
use crate::tensor::TensorType;
use crate::testing::{Rng, TinyModel};

const START: u32 = 5;
const EPS: f64 = 1e-5;
const BASE: f64 = 1_000.0;

/// A small decoder that attends to rows of media.
#[derive(Clone)]
struct Spec {
    d: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    layers: usize,
    ff: usize,
    ty: TensorType,
}

impl Spec {
    fn new() -> Spec {
        Spec {
            d: 32,
            heads: 4,
            kv_heads: 2,
            head_dim: 8,
            layers: 3,
            ff: 48,
            ty: TensorType::F32,
        }
    }

    /// Cohere's shape, and others that a file may have.
    fn all() -> Vec<Spec> {
        let wide = Spec {
            kv_heads: 4,
            head_dim: 12,
            layers: 2,
            ..Spec::new()
        };
        let shared = Spec {
            kv_heads: 1,
            layers: 1,
            ..Spec::new()
        };
        vec![Spec::new(), wide, shared]
    }

    fn file(&self) -> Small {
        let &Spec { d, heads, ff, .. } = self;
        let (inner, shared) = (heads * self.head_dim, self.kv_heads * self.head_dim);
        let mut file = Small::new("cohere_asr_v2", self.ty, 29);
        for (key, value) in [
            ("context_length", 256),
            ("embedding_length", d),
            ("block_count", self.layers),
            ("feed_forward_length", ff),
            ("attention.head_count", heads),
            ("attention.head_count_kv", self.kv_heads),
            ("attention.key_length", self.head_dim),
            ("attention.value_length", self.head_dim),
            ("decoder_start_token_id", START as usize),
        ] {
            file.set(key, value);
        }
        file.set_f32("attention.layer_norm_rms_epsilon", EPS as f32);
        file.set_f32("rope.freq_base", BASE as f32);
        file.scaled("token_embd.weight", VOCAB, d, 1.0);
        file.norm("output_norm", d, false);
        for layer in 0..self.layers {
            let own = |part: &str| format!("blk.{layer}.{part}");
            let cross = |part: &str| format!("dec.blk.{layer}.cross_attn_{part}");
            file.norm(&own("attn_norm"), d, false);
            file.linear(&own("attn_q"), inner, d, false);
            file.linear(&own("attn_k"), shared, d, false);
            file.linear(&own("attn_v"), shared, d, false);
            file.linear(&own("attn_output"), d, inner, false);
            file.norm(&cross("norm"), d, false);
            for part in ["q", "k", "v"] {
                file.linear(&cross(part), inner, d, false);
            }
            file.linear(&cross("o"), d, inner, false);
            for part in [own("attn_q_norm"), own("attn_k_norm"), cross("q_norm")] {
                file.norm(&part, self.head_dim, false);
            }
            file.norm(&cross("k_norm"), self.head_dim, false);
            file.norm(&own("ffn_norm"), d, false);
            file.linear(&own("ffn_gate"), ff, d, false);
            file.linear(&own("ffn_up"), ff, d, false);
            file.linear(&own("ffn_down"), d, ff, false);
        }
        file
    }

    fn load(&self) -> Arc<Model> {
        Arc::new(Model::from_bytes(self.file().build()).unwrap())
    }

    /// The logits after each of `written`, about the rows of `sound`.
    fn logits(&self, model: &Model, sound: &Media, written: &[u32]) -> Vec<Vec<f64>> {
        let file = Plain(model.gguf());
        let floats = |row: &[f32]| row.iter().map(|&v| f64::from(v)).collect::<Vec<f64>>();
        let sound: Vec<Vec<f64>> = sound.rows().chunks(self.d).map(floats).collect();
        let embedded = |&token: &u32| file.row("token_embd.weight", token as usize);
        let mut x: Vec<Vec<f64>> = written.iter().map(embedded).collect();
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        for layer in 0..self.layers {
            let own = |part: &str| format!("blk.{layer}.{part}");
            let cross = |part: &str| format!("dec.blk.{layer}.cross_attn_{part}");
            let normed = |name: String, x: &[Vec<f64>]| -> Vec<Vec<f64>> {
                x.iter().map(|x| file.rms_norm(&name, x, EPS)).collect()
            };
            let project = |name: String, x: &[Vec<f64>]| -> Vec<Vec<f64>> {
                x.iter().map(|x| file.apply(&name, x)).collect()
            };
            // Every head of every row by itself.
            let each_head = |rows: Vec<Vec<f64>>, change: &dyn Fn(usize, &[f64]) -> Vec<f64>| {
                let one = |(place, row): (usize, Vec<f64>)| {
                    let heads = row.chunks(self.head_dim);
                    heads.flat_map(|head| change(place, head)).collect()
                };
                rows.into_iter()
                    .enumerate()
                    .map(one)
                    .collect::<Vec<Vec<f64>>>()
            };
            let even = |name: String, rows: Vec<Vec<f64>>| {
                each_head(rows, &|_, head| file.rms_norm(&name, head, EPS))
            };
            // Heads that share keys and values see the same ones.
            let share = |rows: Vec<Vec<f64>>| -> Vec<Vec<f64>> {
                let times = self.heads / self.kv_heads;
                let one = |row: &Vec<f64>| {
                    let heads = row.chunks(self.head_dim);
                    heads.flat_map(|head| head.repeat(times)).collect()
                };
                rows.iter().map(one).collect()
            };

            let h = normed(own("attn_norm"), &x);
            let q = even(own("attn_q_norm"), project(own("attn_q"), &h));
            let k = even(own("attn_k_norm"), project(own("attn_k"), &h));
            let (q, k) = (each_head(q, &turned), each_head(k, &turned));
            let v = project(own("attn_v"), &h);
            let back = |_: usize, token: usize, key: usize| match key > token {
                true => f64::NEG_INFINITY,
                false => 0.0,
            };
            let attended = attend(&q, &share(k), &share(v), self.head_dim, scale, back);
            for (row, attended) in x.iter_mut().zip(&attended) {
                add(row, &file.apply(&own("attn_output"), attended));
            }

            let q = project(cross("q"), &normed(cross("norm"), &x));
            let q = even(cross("q_norm"), q);
            let k = even(cross("k_norm"), project(cross("k"), &sound));
            let v = project(cross("v"), &sound);
            let attended = attend(&q, &k, &v, self.head_dim, scale, |_, _, _| 0.0);
            for (row, attended) in x.iter_mut().zip(&attended) {
                add(row, &file.apply(&cross("o"), attended));
            }

            for row in x.iter_mut() {
                let h = file.rms_norm(&own("ffn_norm"), row, EPS);
                let (gate, up) = (
                    file.apply(&own("ffn_gate"), &h),
                    file.apply(&own("ffn_up"), &h),
                );
                let silu = |g: f64| g / (1.0 + (-g).exp());
                let h: Vec<f64> = gate.iter().zip(&up).map(|(&g, u)| silu(g) * u).collect();
                add(row, &file.apply(&own("ffn_down"), &h));
            }
        }
        let output = |row: &Vec<f64>| {
            let row = file.rms_norm("output_norm", row, EPS);
            file.apply("token_embd", &row)
        };
        x.iter().map(output).collect()
    }
}

/// A head at `place` in NEOX's layout: its first half pairs with its second.
fn turned(place: usize, head: &[f64]) -> Vec<f64> {
    let half = head.len() / 2;
    let mut out = head.to_vec();
    for pair in 0..half {
        let angle = place as f64 * BASE.powf(-(pair as f64) / half as f64);
        let (a, b) = (head[pair], head[half + pair]);
        out[pair] = a * angle.cos() - b * angle.sin();
        out[half + pair] = a * angle.sin() + b * angle.cos();
    }
    out
}

/// Rows of a sound, `d` wide.
fn sound(rows: usize, d: usize, id: u64) -> Arc<Media> {
    let floats = Rng(id + 1).floats(rows * d, -1.0, 1.0);
    Arc::new(Media::new(floats, d, Layout::Line, id).unwrap())
}

#[test]
fn the_decoder_matches_a_plain_one() {
    for spec in Spec::all() {
        let model = spec.load();
        assert_eq!(model.decoder_start(), Some(START));
        assert!(model.attends_to_media());
        for (rows, written) in [(1, 1), (9, 5), (150, 20), (12, 140)] {
            let (heard, written) = (sound(rows, spec.d, 3), tokens(written, 3));
            let expected = spec.logits(&model, &heard, &written);
            for (threads, batch) in [(1, 64), (3, 8), (2, 1)] {
                let mut session = session(&model, threads, batch);
                session.encode_media(&heard).unwrap();
                assert!(session.encoded().iter().copied().eq(heard.tokens()));
                let mut all = Vec::new();
                session
                    .eval_each(&written, |_, logits| all.push(logits.to_vec()))
                    .unwrap();
                assert_eq!(all.len(), written.len());
                for (got, expected) in all.iter().zip(&expected) {
                    let error = relative_error(got, expected);
                    let what = (spec.kv_heads, rows, written.len());
                    assert!(error < 2e-4, "{what:?} batch {batch}: error {error}");
                }
                // One by one, after another sound and another text.
                session.encode_media(&sound(20, spec.d, 4)).unwrap();
                session.eval(&tokens(4, 1)).unwrap();
                session.encode_media(&heard).unwrap();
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
        let (heard, written) = (sound(30, spec.d, 1), tokens(12, 3));
        for (ty, cache, limit) in [
            (TensorType::Q8_0, CacheType::F32, 0.1),
            (TensorType::F32, CacheType::F16, 0.02),
            (TensorType::F32, CacheType::Q8, 0.2),
            (TensorType::F32, CacheType::Q4, 0.25),
        ] {
            spec.ty = ty;
            let model = spec.load();
            let expected = spec.logits(&model, &heard, &written).pop().unwrap();
            let config = SessionConfig {
                n_ctx: 64,
                threads: 2,
                cache,
                ..Default::default()
            };
            let mut session = Session::new(Arc::clone(&model), config).unwrap();
            session.encode_media(&heard).unwrap();
            session.eval(&written).unwrap();
            let error = relative_error(session.logits(), &expected);
            assert!(error < limit, "{ty:?} {cache:?}: error {error}");
        }
    }
}

#[test]
fn a_context_is_saved_with_what_it_attends_to() {
    let spec = Spec::new();
    let model = spec.load();
    let (heard, written) = (sound(200, spec.d, 2), tokens(30, 3));
    let expected = spec.logits(&model, &heard, &written);
    let mut session = session(&model, 2, 8);
    session.encode_media(&heard).unwrap();
    session.eval(&written).unwrap();
    session.truncate(11);
    session.eval(&written[11..20]).unwrap();
    assert!(relative_error(session.logits(), &expected[19]) < 2e-4);
    let mut file = Vec::new();
    session.save(&mut file, b"").unwrap();
    let mut other = super::session(&model, 1, 64);
    other.restore(&mut &file[..]).unwrap();
    assert!(other.encoded().iter().copied().eq(heard.tokens()));
    other.eval(&written[20..]).unwrap();
    assert!(relative_error(other.logits(), &expected[29]) < 2e-4);
    // A token that the vocabulary does not have stands for no row.
    let first = heard.tokens().next().unwrap();
    let at = file.windows(4).position(|four| four == first.to_le_bytes());
    let at = at.unwrap();
    file[at..at + 4].copy_from_slice(&(VOCAB as u32).to_le_bytes());
    assert!(other.restore(&mut &file[..]).is_err());
    assert!(other.eval(&written[..1]).is_err());
}

#[test]
fn an_answer_is_written_about_the_sound_of_its_prompt() {
    let spec = Spec::new();
    let model = spec.load();
    let (first, second) = (sound(12, spec.d, 6), sound(9, spec.d, 7));
    let about = |media: &[&Arc<Media>]| {
        let mut prompt = Prompt::from_tokens(vec![6, 7]);
        media
            .iter()
            .for_each(|&media| prompt.push_media(Arc::clone(media)));
        prompt.push_tokens(&[8, 9, 10]);
        prompt
    };
    let begin = [START, 6, 7, 8, 9, 10];
    let mut session = session(&model, 1, 16);
    let mut answer = |media: &Arc<Media>| {
        // What a plain loop writes.
        let mut written = begin.to_vec();
        for _ in 0..6 {
            let logits = spec.logits(&model, media, &written).pop().unwrap();
            let best = (0..VOCAB).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
            written.push(best.unwrap() as u32);
        }
        let mut options = greedy(6);
        options.sampler.logit_bias = vec![(2, 0.0)];
        let prompt = about(&[media]);
        let stats = generate::run_prompt(&mut session, &prompt, &options, |_| true).unwrap();
        let made = begin.len() + stats.generated_tokens;
        let held = session.tokens();
        assert_eq!(held, &written[..held.len()]);
        assert!(held.len() + 1 >= made);
        assert_eq!(stats.prompt_tokens, media.len() + 5);
        stats.reused_tokens
    };
    assert_eq!(answer(&first), 0);
    // The same sound is not read again, nor is the start of the text.
    assert_eq!(answer(&first), 12 + 4);
    assert_eq!(answer(&second), 0);
    // It takes one sound at a time.
    for media in [&[][..], &[&first, &second][..]] {
        let prompt = about(media);
        let result = generate::run_prompt(&mut session, &prompt, &greedy(2), |_| true);
        assert!(matches!(result, Err(Error::Invalid(_))), "{}", media.len());
    }

    // The text shares the window with the answer, and the sound does not.
    let config = SessionConfig {
        n_ctx: 32,
        threads: 1,
        ..Default::default()
    };
    let mut small = Session::new(Arc::clone(&model), config).unwrap();
    let mut options = greedy(60);
    options.sampler.logit_bias = vec![(2, f32::NEG_INFINITY)];
    let mut prompt = about(&[&sound(32, spec.d, 8)]);
    let stats = generate::run_prompt(&mut small, &prompt, &options, |_| true).unwrap();
    assert_eq!(stats.generated_tokens, 60);
    assert_eq!(&small.tokens()[..6], &begin);
    // A text that is too long loses its oldest tokens, but not the sound.
    prompt.push_tokens(&tokens(50, 0));
    let stats = generate::run_prompt(&mut small, &prompt, &options, |_| true).unwrap();
    assert_eq!(stats.prompt_tokens, 32 + 24);
    options.overflow = Overflow::Stop;
    let result = generate::run_prompt(&mut small, &prompt, &options, |_| true);
    assert!(matches!(result, Err(Error::ContextFull { .. })));
}

#[test]
fn the_sound_is_read_again_for_other_scales_of_adapters() {
    let spec = Spec::new();
    let bytes = spec.file().build();
    let pick = |name: &str| name.contains("cross_attn_k") && !name.contains("norm");
    let (adapter, merged) = adapter_and_merged(&bytes, 0.5, 1, pick);
    let base = Arc::new(Model::from_bytes(bytes.clone()).unwrap());
    let merged = Arc::new(Model::from_bytes(merged).unwrap());
    let mut model = Model::from_bytes(bytes).unwrap();
    model.adapt_from(gguf(adapter), 1.0).unwrap();
    let model = Arc::new(model);
    let mut prompt = Prompt::from_tokens(Vec::new());
    prompt.push_media(sound(20, spec.d, 1));
    let answer = |session: &mut Session| {
        let options = greedy(6);
        let stats = generate::run_prompt(session, &prompt, &options, |_| true).unwrap();
        (stats.reused_tokens, session.logits().to_vec())
    };
    let of_base = answer(&mut session(&base, 1, 16)).1;
    let of_merged = answer(&mut session(&merged, 1, 16)).1;
    assert_ne!(of_base, of_merged);
    let mut session = session(&model, 1, 16);
    for (scale, reused, expected) in [
        (0.5, 0, &of_merged),
        (0.5, 20, &of_merged),
        (0.0, 0, &of_base),
        (0.5, 0, &of_merged),
    ] {
        session.set_adapters(&[scale]).unwrap();
        let (again, logits) = answer(&mut session);
        assert_eq!(again, reused, "{scale}");
        let expected: Vec<f64> = expected.iter().map(|&v| f64::from(v)).collect();
        assert!(relative_error(&logits, &expected) < 1e-4, "{scale}");
    }
}

#[test]
fn what_cannot_be_attended_to_is_refused() {
    let spec = Spec::new();
    let model = spec.load();
    let mut session = session(&model, 1, 16);
    // Nothing to write about yet, and no encoder to read text with.
    assert!(session.eval(&[START]).is_err());
    assert!(session.encode(&[1, 2]).is_err());
    assert!(session.encode_media(&sound(3, spec.d / 2, 1)).is_err());
    let long = session.encode_media(&sound(401, spec.d, 1));
    assert!(matches!(long, Err(Error::ContextFull { .. })));
    assert!(session.eval(&[START]).is_err());
    session.encode_media(&sound(400, spec.d, 1)).unwrap();
    session.eval(&[START]).unwrap();
    // Rows in the prompt itself are for other models.
    let mut prompt = Prompt::from_tokens(vec![START]);
    prompt.push_media(sound(3, spec.d, 1));
    assert!(session.eval_prompt(&prompt, 0).is_err());
    // Those read them there.
    let llama = TinyModel::new("llama", TensorType::F32);
    let width = llama.n_embd;
    let llama = Arc::new(Model::from_bytes(llama.build()).unwrap());
    assert!(!llama.attends_to_media());
    let mut session = super::session(&llama, 1, 16);
    assert!(session.encode_media(&sound(3, width, 1)).is_err());
    let t5 = super::Spec::new().load();
    assert!(!t5.attends_to_media());
    let mut session = super::session(&t5, 1, 16);
    assert!(session.encode_media(&sound(3, spec.d, 1)).is_err());
}

#[test]
fn damaged_files_do_no_harm() {
    for spec in Spec::all() {
        damaged(&spec.file().build());
    }
}

#[test]
fn a_file_without_a_tensor_or_a_start_is_refused() {
    let bytes = Spec::new().file().build();
    for name in [
        "dec.blk.1.cross_attn_v",
        "dec.blk.2.cross_attn_k_norm",
        "dec.blk.0.cross_attn_norm",
        "cohere_asr_v2.decoder_start_token_id",
    ] {
        let mut renamed = bytes.clone();
        let mut found = renamed.windows(name.len());
        let at = found.position(|window| window == name.as_bytes()).unwrap();
        renamed[at] = b'x';
        assert!(Model::from_bytes(renamed).is_err(), "{name}");
    }
}
