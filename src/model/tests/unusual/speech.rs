//! The text sides of speech models, and rows in the place of embeddings, which
//! is how most of them are read.

use super::slow::{
    File, Row, add, attend, best, convolve, dot, each, head_norm, map, rms, rotate_all, scaled,
    sigmoid, silu, softmax, softplus, times,
};
use super::*;

/// Codes that the output matrix of Qwen3-TTS scores.
const SCORED: usize = 12;

/// Its output matrix scores the last tokens alone.
pub fn qwen3tts(t: &mut Tiny) {
    t.start(2, KV);
    t.tensor("token_embd.weight", &[D, VOCAB], None, 1.0);
    t.vector("output_norm.weight", &[D], 1.0, 0.3);
    t.matrix("output", SCORED, D);
    for i in 0..2 {
        t.norms(i, &NORMS);
        t.attention(i, KV);
        t.network(i);
        for part in ["q", "k"] {
            let name = format!("blk.{i}.attn_{part}_norm.weight");
            t.vector(&name, &[WIDTH], 1.0, 0.3);
        }
    }
}

/// Logits of some tokens among those of all.
fn padded(scores: Row, first: usize) -> Row {
    let mut out = vec![f64::NEG_INFINITY; VOCAB];
    out[first..first + scores.len()].copy_from_slice(&scores);
    out
}

pub fn slow_qwen3tts(f: &File, tokens: &[u32]) -> Row {
    let mut x = f.embed(tokens);
    for i in 0..2 {
        let name = |part: &str| format!("blk.{i}.attn_{part}");
        let mix = |h: &[Row]| {
            let mut qkv = f.qkv(i, h);
            for (rows, part) in qkv.iter_mut().zip(["q_norm.weight", "k_norm.weight"]) {
                let gains = f.tensor(&name(part));
                *rows = each(rows, |row| head_norm(row, &gains, f.eps()));
                rotate_all(rows, WIDTH, false);
            }
            let y = attend(&qkv, 1.0 / (WIDTH as f64).sqrt(), 0);
            each(&y, |y| f.times(&name("output"), y))
        };
        f.block(i, &mut x, mix, |_, h| f.network(i, h));
    }
    padded(f.finish(&x), VOCAB - SCORED)
}

/// A window in every layer, and an output matrix without the last tokens.
pub fn moshi(t: &mut Tiny) {
    t.start(2, HEADS);
    t.set("attention.sliding_window", 4);
    t.tensor("token_embd.weight", &[D, VOCAB], None, 1.0);
    t.vector("output_norm.weight", &[D], 1.0, 0.3);
    t.matrix("output", VOCAB - 2, D);
    for i in 0..2 {
        t.norms(i, &NORMS);
        t.attention(i, HEADS);
        t.network(i);
    }
}

pub fn slow_moshi(f: &File, tokens: &[u32]) -> Row {
    let mut x = f.embed(tokens);
    for i in 0..2 {
        let mix = |h: &[Row]| {
            let mut qkv = f.qkv(i, h);
            qkv[..2]
                .iter_mut()
                .for_each(|rows| rotate_all(rows, WIDTH, true));
            let y = attend(&qkv, 1.0 / (WIDTH as f64).sqrt(), 4);
            each(&y, |y| f.times(&format!("blk.{i}.attn_output"), y))
        };
        f.block(i, &mut x, mix, |_, h| f.network(i, h));
    }
    padded(f.finish(&x), 0)
}

/// LayerNorms with biases, plain networks, and the embeddings as the output
/// matrix.
pub fn pockettts(t: &mut Tiny) {
    t.start(2, HEADS);
    t.float("attention.layer_norm_epsilon", 1e-5);
    t.tensor("token_embd.weight", &[D, VOCAB], None, 1.0);
    let norm = |t: &mut Tiny, name: &str| {
        t.vector(&format!("{name}.weight"), &[D], 1.0, 0.3);
        t.bias(name, D);
    };
    norm(t, "output_norm");
    for i in 0..2 {
        norm(t, &format!("blk.{i}.attn_norm"));
        norm(t, &format!("blk.{i}.ffn_norm"));
        t.attention(i, HEADS);
        t.matrix(&format!("blk.{i}.ffn_up"), FF, D);
        t.matrix(&format!("blk.{i}.ffn_down"), D, FF);
    }
}

pub fn slow_pockettts(f: &File, tokens: &[u32]) -> Row {
    let norm = |name: &str, x: &[f64]| {
        let mean = x.iter().sum::<f64>() / D as f64;
        let x = map(x, |x| x - mean);
        let x = rms(&x, f.float("attention.layer_norm_epsilon"));
        let mut x = times(&x, &f.tensor(&format!("{name}.weight")));
        add(&mut x, &f.tensor(&format!("{name}.bias")));
        x
    };
    let gelu = |x: f64| {
        let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
        0.5 * x * (1.0 + inner.tanh())
    };
    let mut x = f.embed(tokens);
    for i in 0..2 {
        let name = |part: &str| format!("blk.{i}.{part}");
        let h = each(&x, |x| norm(&name("attn_norm"), x));
        let mixed = f.attention(i, &h, WIDTH, true);
        for (x, y) in x.iter_mut().zip(&mixed) {
            add(x, y);
            let up = f.times(&name("ffn_up"), &norm(&name("ffn_norm"), x));
            add(x, &f.times(&name("ffn_down"), &map(&up, gelu)));
        }
    }
    f.times("token_embd", &norm("output_norm", &x[x.len() - 1]))
}

/// Gated delta nets and attention take turns. The first block has a plain
/// network, and the others experts in a space of 32.
pub fn zonos3(t: &mut Tiny) {
    t.start(4, KV);
    for (key, value) in [
        ("ssm.conv_kernel", 4),
        ("ssm.inner_size", D),
        ("ssm.state_size", WIDTH),
        ("ssm.time_step_rank", HEADS),
        ("ssm.group_count", HEADS),
        ("full_attention_interval", 2),
        ("leading_dense_block_count", 1),
        ("expert_count", EXPERTS),
        ("expert_used_count", 2),
        ("moe_latent_size", 32),
    ] {
        t.set(key, value);
    }
    t.tensor("token_embd.weight", &[D, VOCAB], None, 1.0);
    t.vector("output_norm.weight", &[D], 1.0, 0.3);
    t.vector("output_res_score.weight", &[D], 0.0, 0.2);
    for i in 0..4 {
        let name = |part: &str| format!("blk.{i}.{part}");
        t.norms(i, &NORMS);
        for half in ["attn", "ffn"] {
            t.vector(&name(&format!("{half}_res_score.weight")), &[D], 0.0, 0.2);
        }
        if i % 2 == 0 {
            t.matrix(&name("attn_qkv"), 3 * D, D);
            t.matrix(&name("attn_gate"), D, D);
            t.matrix(&name("ssm_alpha"), HEADS, D);
            t.matrix(&name("ssm_beta"), HEADS, D);
            t.vector(&name("ssm_conv1d.weight"), &[4, 3 * D], 0.0, 0.5);
            t.bias(&name("ssm_dt"), HEADS);
            t.vector(&name("ssm_a"), &[HEADS], -1.5, 0.3);
            t.vector(&name("ssm_norm.weight"), &[WIDTH], 1.0, 0.3);
            t.matrix(&name("ssm_out"), D, D);
        } else {
            t.attention(i, KV);
            t.matrix(&name("attn_gate"), HEADS, D);
            t.vector(&name("attn_q_norm.weight"), &[WIDTH, HEADS], 2.0, 0.5);
        }
        if i == 0 {
            t.network(i);
        } else {
            t.matrix(&name("ffn_gate_inp"), EXPERTS, D);
            t.bias(&name("exp_probs_b"), EXPERTS);
            t.matrix(&name("ffn_latent_down"), 32, D);
            t.matrix(&name("ffn_latent_up"), D, 32);
            t.stack(&name("ffn_gate_exps"), FF, 32);
            t.stack(&name("ffn_up_exps"), FF, 32);
            t.stack(&name("ffn_down_exps"), 32, FF);
        }
    }
}

pub fn slow_zonos3(f: &File, tokens: &[u32]) -> Row {
    let eps = f.eps();
    // What the embeddings and each half of a block put out, and how a half
    // reads all of it.
    let mut bank = vec![each(&f.embed(tokens), |x| rms(x, eps))];
    let read = |bank: &[Vec<Row>], query: &str| -> Vec<Row> {
        let query = f.tensor(query);
        let mixed = |token: usize| {
            let scores = bank.iter().map(|rows| dot(&rms(&rows[token], eps), &query));
            let mut out = vec![0.0; D];
            for (rows, share) in bank.iter().zip(softmax(&scores.collect::<Row>())) {
                add(&mut out, &scaled(&rows[token], share));
            }
            out
        };
        (0..tokens.len()).map(mixed).collect()
    };
    for i in 0..4 {
        let name = |part: &str| format!("blk.{i}.{part}");
        let x = read(&bank, &name("attn_res_score.weight"));
        let h = each(&x, |x| f.norm(&name("attn_norm"), x));
        bank.push(match i % 2 {
            0 => delta_net(f, i, &h),
            _ => gated_attention(f, i, &h),
        });
        let x = read(&bank, &name("ffn_res_score.weight"));
        let h = each(&x, |x| f.norm(&name("ffn_norm"), x));
        let experts = |h: &Row| {
            let scores = f.times(&name("ffn_gate_inp"), &rms(h, eps));
            let chosen = best(&scores, &f.tensor(&name("exp_probs_b.bias")), 2);
            let picked: Row = chosen.iter().map(|&expert| scores[expert]).collect();
            let chosen: Vec<_> = chosen.into_iter().zip(softmax(&picked)).collect();
            let latent = f.times(&name("ffn_latent_down"), h);
            f.times(&name("ffn_latent_up"), &f.experts(i, &latent, &chosen))
        };
        bank.push(each(&h, |h| match i {
            0 => f.network(i, h),
            _ => experts(h),
        }));
    }
    let x = read(&bank, "output_res_score.weight");
    f.times("token_embd", &f.norm("output_norm", &x[x.len() - 1]))
}

/// Attention with a gate per head, and queries with gains of each head's own.
fn gated_attention(f: &File, i: usize, h: &[Row]) -> Vec<Row> {
    let name = |part: &str| format!("blk.{i}.attn_{part}");
    let mut qkv = f.qkv(i, h);
    let gains = f.tensor(&name("q_norm.weight"));
    qkv[0] = each(&qkv[0], |q| head_norm(q, &gains, 1e-6));
    qkv[1] = each(&qkv[1], |k| head_norm(k, &[1.0], 1e-6));
    qkv[..2]
        .iter_mut()
        .for_each(|rows| rotate_all(rows, WIDTH, true));
    let y = attend(&qkv, 1.0 / (WIDTH as f64).sqrt(), 0);
    let gated = |(y, h): (&Row, &Row)| {
        let gates = map(&f.times(&name("gate"), h), sigmoid);
        let heads = y.chunks(WIDTH).zip(gates);
        let y: Row = heads.flat_map(|(y, gate)| scaled(y, gate)).collect();
        f.times(&name("output"), &y)
    };
    y.iter().zip(h).map(gated).collect()
}

/// A gated delta net, whose heads each keep a matrix with keys along its
/// columns.
fn delta_net(f: &File, i: usize, h: &[Row]) -> Vec<Row> {
    let name = |part: &str| format!("blk.{i}.{part}");
    let qkv = each(h, |h| f.times(&name("attn_qkv"), h));
    let signal = convolve(&qkv, &f.tensor(&name("ssm_conv1d.weight")), &[], 4);
    let (bias, rates) = (f.tensor(&name("ssm_dt.bias")), f.tensor(&name("ssm_a")));
    let gains = f.tensor(&name("ssm_norm.weight"));
    let unit = |x: &[f64]| scaled(x, 1.0 / (dot(x, x) + 1e-6).sqrt());
    let mut states = vec![vec![vec![0.0; WIDTH]; WIDTH]; HEADS];
    let token = |(h, signal): (&Row, &Row)| {
        let signal = map(signal, silu);
        let (alphas, betas) = (
            f.times(&name("ssm_alpha"), h),
            f.times(&name("ssm_beta"), h),
        );
        let mut y = Row::new();
        for (head, state) in states.iter_mut().enumerate() {
            let part = |of: usize| &signal[of * D + head * WIDTH..][..WIDTH];
            let (q, k, v) = (unit(part(0)), unit(part(1)), part(2));
            let decay = (rates[head] * softplus(alphas[head] + bias[head])).exp();
            let read = |(row, v): (&mut Row, &f64)| {
                *row = scaled(row, decay);
                let missing = sigmoid(betas[head]) * (v - dot(row, &k));
                add(row, &scaled(&k, missing));
                dot(row, &q) / (WIDTH as f64).sqrt()
            };
            let read: Row = state.iter_mut().zip(v).map(read).collect();
            y.extend(times(&rms(&read, f.eps()), &gains));
        }
        let z = map(&f.times(&name("attn_gate"), h), silu);
        f.times(&name("ssm_out"), &times(&y, &z))
    };
    h.iter().zip(&signal).map(token).collect()
}

/// The rows of the embedding matrix that stand for `tokens`.
fn embeddings(model: &Model, tokens: &[u32]) -> Vec<f32> {
    let (config, weights) = (model.config(), model.weights());
    let d = config.n_embd;
    let mut rows = vec![0.0; tokens.len() * d];
    for (row, &token) in rows.chunks_exact_mut(d).zip(tokens) {
        let map = model.gguf().mapping();
        forward::read_row(map, &weights.token_embd, token as usize, row);
        if config.scales_tokens {
            row.iter_mut().for_each(|x| *x *= config.embedding_scale);
        }
    }
    rows
}

/// Models that can read either, and whether what they make of it is the same.
/// Gemma's blocks have an input of their own for every token.
fn readers() -> Vec<(Arc<Model>, bool)> {
    let mut models: Vec<Arc<Model>> = CASES.iter().map(|c| open(c, TensorType::Q8_0)).collect();
    models.extend(ARCHS.map(|arch| load(&TinyModel::new(arch, TensorType::Q8_0))));
    models.extend(mamba_models(TensorType::Q8_0).iter().map(load));
    models.retain(|model| model.takes_embeddings());
    let same = |model: Arc<Model>| {
        let own = model.weights().per_layer_inputs.is_some();
        (model, !own)
    };
    models.into_iter().map(same).collect()
}

#[test]
fn embeddings_take_the_place_of_tokens() {
    for (model, same) in readers() {
        let arch = &model.config().arch;
        let (head, rest) = PROMPT.split_at(2);
        let (middle, tail) = rest.split_at(5);
        let rows = embeddings(&model, middle);
        let mut read = [session(&model, 2, 4, None), session(&model, 2, 4, None)];
        for (session, given) in read.iter_mut().zip([false, true]) {
            session.eval(head).unwrap();
            match given {
                true => session.eval_embeddings(&rows).unwrap(),
                false => session.eval(middle).unwrap(),
            }
        }
        let [tokens, given] = &mut read;
        assert_eq!(given.tokens()[..2], *head);
        assert_eq!(given.tokens()[2..], [NO_TOKEN; 5]);
        if same {
            assert_eq!(tokens.logits(), given.logits(), "{arch}");
        }
        // One row at a time, as speech is made.
        given
            .eval_embeddings(&rows[..model.config().n_embd])
            .unwrap();
        tokens.eval(&middle[..1]).unwrap();
        for session in [&mut *tokens, given] {
            session.eval(tail).unwrap();
        }
        if same {
            assert_eq!(tokens.logits(), given.logits(), "{arch}");
        }
        // A saved context knows which positions they took.
        let file = saved(given);
        let mut loaded = session(&model, 1, 4, None);
        loaded.restore(&mut &file[..]).unwrap();
        assert_eq!(loaded.tokens(), given.tokens());
        for session in [&mut *given, &mut loaded] {
            session.eval(&[3, 4]).unwrap();
        }
        assert_eq!(given.logits(), loaded.logits(), "{arch}");

        // Going back keeps what is left of them where it can be kept, and
        // reads nothing where it cannot.
        given.truncate(5);
        let left = given.tokens().len();
        assert!(left == 5 || left <= 2, "{arch}: {left}");
        assert_eq!(
            given.tokens()[left.min(2)..],
            vec![NO_TOKEN; left.saturating_sub(2)]
        );
        given
            .eval_embeddings(&rows[..model.config().n_embd])
            .unwrap();
        let mut fresh = session(&model, 2, 4, None);
        fresh.eval(&head[..left.min(2)]).unwrap();
        if left > 2 {
            fresh
                .eval_embeddings(&rows[..(left - 2) * model.config().n_embd])
                .unwrap();
        }
        fresh
            .eval_embeddings(&rows[..model.config().n_embd])
            .unwrap();
        let expected: Vec<f64> = fresh.logits().iter().map(|&x| x as f64).collect();
        assert!(relative_error(given.logits(), &expected) < 0.02, "{arch}");
    }
}

#[test]
fn hidden_states_have_the_logits_that_follow() {
    for (model, _) in readers() {
        let arch = &model.config().arch;
        let rows = embeddings(&model, &PROMPT);
        let mut both = [session(&model, 2, 4, None), session(&model, 2, 4, None)];
        for (session, input) in both
            .iter_mut()
            .zip([Input::Tokens(&PROMPT), Input::Embeddings(&rows)])
        {
            let mut states = Vec::new();
            let mut count = 0;
            session
                .eval_hidden(input, |index, state| {
                    assert_eq!(index, count);
                    count += 1;
                    states.extend_from_slice(state);
                })
                .unwrap();
            assert_eq!(count, PROMPT.len());
            let d = model.config().n_embd;
            let last = session.logits_of(&states[states.len() - d..]).unwrap();
            // The same as without the hidden states, but for where the
            // last of them was computed with the others.
            session.clear();
            match input {
                Input::Tokens(tokens) => session.eval(tokens).unwrap(),
                Input::Embeddings(rows) => session.eval_embeddings(rows).unwrap(),
            }
            assert_eq!(last, session.logits(), "{arch}");
            assert!(session.logits_of(&states[1..]).is_err());
        }
    }
}

#[test]
fn what_embeddings_cannot_stand_for_is_refused() {
    let model = load(&TinyModel::new("llama", TensorType::F32));
    let d = model.config().n_embd;
    let config = SessionConfig {
        n_ctx: 4,
        threads: 1,
        ..Default::default()
    };
    let mut session = Session::new(Arc::clone(&model), config).unwrap();
    assert!(matches!(
        session.eval_embeddings(&vec![0.5; d + 1]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        session.eval_embeddings(&vec![0.5; 5 * d]),
        Err(Error::ContextFull {
            n_ctx: 4,
            needed: 5
        })
    ));
    assert!(session.tokens().is_empty());
    session.eval_embeddings(&vec![0.5; 4 * d]).unwrap();
    // A token is one of the vocabulary's.
    session.truncate(2);
    assert_eq!(session.tokens(), [NO_TOKEN; 2]);
    assert!(session.eval(&[NO_TOKEN]).is_err());
    // Models that read their tokens in other places too.
    for arch in ["limite", "graniteswitch"] {
        let case = CASES.iter().find(|case| case.0 == arch).unwrap();
        let model = open(case, TensorType::F32);
        let mut session = super::session(&model, 1, 4, None);
        let rows = vec![0.5; D];
        assert!(matches!(
            session.eval_embeddings(&rows),
            Err(Error::Unsupported(_))
        ));
    }
}
