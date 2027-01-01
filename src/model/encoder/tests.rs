//! Encoders against a plain reimplementation, and files with faults.

use std::sync::Arc;

use super::super::plain::{self, Plain, Small, T5Shape, VOCAB, add, relative_error};
use super::super::{Embedder, Input, Model, Pooling, Session, SessionConfig};
use crate::gguf::Gguf;
use crate::gguf::testing::Builder;
use crate::gpu::{self, DeviceChoice};
use crate::tensor::TensorType;
use crate::testing::Rng;

const EPS: f64 = 1e-5;

/// A small encoder of the BERT family or of T5.
#[derive(Clone)]
struct Spec {
    arch: &'static str,
    ty: TensorType,
    d: usize,
    heads: usize,
    head_dim: usize,
    layers: usize,
    ff: usize,
    /// How the networks are gated: "none", "apart" or "fused".
    gate: &'static str,
    fused: bool,
    bias: bool,
    experts: usize,
    /// Norms of queries and keys, and a second one after attention.
    more_norms: bool,
    /// Blocks of T5 that have biases of their own.
    distances: usize,
    dense: usize,
    /// Classes of a reranker, and whether it averages.
    classes: Option<usize>,
    averaged: bool,
    activation: &'static str,
    pooling: usize,
    /// A token of its own ends a text.
    ends: bool,
}

impl Spec {
    fn new(arch: &'static str) -> Spec {
        Spec {
            arch,
            ty: TensorType::F32,
            d: 32,
            heads: 4,
            head_dim: 8,
            layers: 3,
            ff: 48,
            gate: match arch {
                "nomic-bert" | "t5encoder" => "apart",
                _ => "none",
            },
            fused: false,
            bias: arch != "nomic-bert" && arch != "t5encoder",
            experts: if arch == "nomic-bert-moe" { 5 } else { 0 },
            more_norms: false,
            distances: 1,
            dense: 0,
            classes: None,
            averaged: false,
            activation: "tanh",
            pooling: match arch {
                "kokoro" | "tiny-voca" => 0,
                _ => 1,
            },
            ends: false,
        }
    }

    fn is_voca(&self) -> bool {
        self.arch == "tiny-voca"
    }

    fn rotates(&self) -> bool {
        let others = ["nomic-bert", "nomic-bert-moe", "jina-bert-v3"];
        self.is_voca() || others.contains(&self.arch)
    }

    /// What the norms of a block are called.
    fn norms(&self) -> [&'static str; 2] {
        match self.is_voca() {
            true => ["attn_norm", "ffn_norm"],
            false => ["attn_output_norm", "layer_output_norm"],
        }
    }

    /// Width of the embeddings, and blocks in the file.
    fn narrow(&self) -> (usize, usize) {
        match self.arch {
            "kokoro" => (24, 1),
            _ => (self.d, self.layers),
        }
    }

    fn is_t5(&self) -> bool {
        self.arch == "t5encoder"
    }

    fn build(&self) -> Vec<u8> {
        let (d, inner) = (self.d, self.heads * self.head_dim);
        let mut file = Small::new(self.arch, self.ty, 11);
        for (key, value) in [
            ("context_length", 256),
            ("embedding_length", d),
            ("block_count", self.layers),
            ("feed_forward_length", self.ff),
            ("attention.head_count", self.heads),
            ("attention.key_length", self.head_dim),
            ("attention.value_length", self.head_dim),
        ] {
            file.set(key, value);
        }
        file.set_f32("attention.layer_norm_epsilon", EPS as f32);
        file.set_f32("attention.layer_norm_rms_epsilon", EPS as f32);
        let key = "tokenizer.ggml.add_eos_token";
        file.builder.bool(key, self.ends);
        if self.classes.is_none() {
            file.set("pooling_type", self.pooling);
        }
        if self.dense > 0 {
            file.set("embedding_length_out", self.dense);
            file.linear("dense_2", self.dense, d, false);
        }
        if let Some(classes) = self.classes {
            let key = format!("{}.classifier.activation", self.arch);
            file.builder.string(&key, self.activation);
            file.set("classifier.pooling_type", if self.averaged { 1 } else { 2 });
            file.linear("cls", if classes > 0 { d } else { 1 }, d, true);
            if classes > 0 {
                file.linear("cls.output", classes, d, true);
            }
        }
        file.scaled("token_embd.weight", VOCAB, d, 1.0);
        if self.is_t5() {
            file.set("attention.relative_buckets_count", 32);
            self.t5().write(&mut file, "enc", self.layers);
            return file.build();
        }
        let (width, blocks) = self.narrow();
        match self.is_voca() {
            true => file.norm("output_norm", d, true),
            false => file.norm("token_embd_norm", width, true),
        }
        match self.arch {
            "kokoro" => file.linear("token_embd_proj", d, width, true),
            "tiny-voca" => {}
            _ => file.scaled("token_types.weight", 2, d, 0.5),
        }
        if matches!(self.arch, "bert" | "kokoro") {
            file.scaled("position_embd.weight", 256, width, 0.5);
        }
        if self.rotates() {
            file.set_f32("rope.freq_base", 1000.0);
        }
        if self.experts > 0 {
            file.set("expert_count", self.experts);
            file.set("expert_used_count", 2);
            file.set("moe_every_n_layers", 2);
        }
        for layer in 0..blocks {
            let name = |part: &str| format!("blk.{layer}.{part}");
            for norm in self.norms() {
                file.norm(&name(norm), d, true);
            }
            if self.is_voca() {
                file.vector(&name("ssm_conv1d.weight"), 7 * d, 0.0);
                file.vector(&name("ssm_conv1d.bias"), d, 0.0);
            }
            if self.more_norms {
                file.norm(&name("attn_q_norm"), inner, true);
                file.norm(&name("attn_k_norm"), inner, true);
                file.norm(&name("attn_norm_2"), d, true);
            }
            if self.fused {
                file.linear(&name("attn_qkv"), 3 * inner, d, self.bias);
            } else {
                for part in ["attn_q", "attn_k", "attn_v"] {
                    file.linear(&name(part), inner, d, self.bias);
                }
            }
            file.linear(&name("attn_output"), d, inner, self.bias);
            if self.experts > 0 && layer % 2 == 1 {
                file.linear(&name("ffn_gate_inp"), self.experts, d, false);
                file.stacked(&name("ffn_up_exps.weight"), self.experts, self.ff, d);
                file.stacked(&name("ffn_down_exps.weight"), self.experts, d, self.ff);
                continue;
            }
            let up = if self.gate == "fused" { 2 } else { 1 } * self.ff;
            file.linear(&name("ffn_up"), up, d, self.bias && self.gate == "none");
            if self.gate == "apart" {
                file.linear(&name("ffn_gate"), self.ff, d, false);
            }
            file.linear(&name("ffn_down"), d, self.ff, self.bias);
        }
        file.build()
    }

    /// What the model makes of `tokens`, computed plainly.
    fn plain(&self, model: &Model, tokens: &[u32]) -> Vec<f64> {
        let file = Plain(model.gguf());
        let states = match self.is_t5() {
            true => self.t5().run(&file, "enc", self.layers, tokens, None),
            false => self.plain_bert(&file, tokens),
        };
        let n = states.len();
        let mean = || {
            let mut sum = vec![0.0; self.d];
            states.iter().for_each(|state| add(&mut sum, state));
            sum.iter().map(|v| v / n as f64).collect::<Vec<f64>>()
        };
        if let Some(classes) = self.classes {
            let pooled = if self.averaged {
                mean()
            } else {
                states[0].clone()
            };
            let mut out = file.apply("cls", &pooled);
            for value in &mut out {
                *value = match self.activation {
                    "gelu" => plain::gelu_exact(*value),
                    "silu" => *value / (1.0 + (-*value).exp()),
                    _ => value.tanh(),
                };
            }
            return match classes {
                0 => out,
                _ => file.apply("cls.output", &out),
            };
        }
        let pooled = match self.pooling {
            0 => return states.concat(),
            1 => mean(),
            2 => states[0].clone(),
            _ => states[n - 1].clone(),
        };
        match self.dense {
            0 => pooled,
            _ => file.apply("dense_2", &pooled),
        }
    }

    fn plain_bert(&self, file: &Plain<'_>, tokens: &[u32]) -> Vec<Vec<f64>> {
        let inner = self.heads * self.head_dim;
        let (width, blocks) = self.narrow();
        let embedded = |(position, &token): (usize, &u32)| {
            let mut row = file.row("token_embd.weight", token as usize);
            if self.is_voca() {
                return row;
            }
            row.truncate(width);
            if self.arch != "kokoro" {
                add(&mut row, &file.row("token_types.weight", 0));
            }
            if matches!(self.arch, "bert" | "kokoro") {
                add(&mut row, &file.row("position_embd.weight", position));
            }
            let row = file.layer_norm("token_embd_norm", &row, EPS);
            match self.arch {
                "kokoro" => file.apply("token_embd_proj", &row),
                _ => row,
            }
        };
        let mut x: Vec<Vec<f64>> = tokens.iter().enumerate().map(embedded).collect();
        for layer in 0..self.layers {
            let name = |part: &str| format!("blk.{}.{part}", layer % blocks);
            let [attn_norm, ffn_norm] = self.norms();
            // Some normalize what the halves of a block read.
            let normed = |x: &[Vec<f64>], norm: &str| -> Vec<Vec<f64>> {
                let one = |row: &Vec<f64>| file.layer_norm(&name(norm), row, EPS);
                x.iter().map(one).collect()
            };
            let before = x.clone();
            if self.is_voca() {
                x = normed(&x, attn_norm);
            }
            let project = |part: &str, at: usize| -> Vec<Vec<f64>> {
                let one = |row: &Vec<f64>| match self.fused {
                    true => {
                        let all = file.apply(&name("attn_qkv"), row);
                        all[at * inner..(at + 1) * inner].to_vec()
                    }
                    false => file.apply(&name(part), row),
                };
                x.iter().map(one).collect()
            };
            let mut q = project("attn_q", 0);
            let mut k = project("attn_k", 1);
            let v = project("attn_v", 2);
            for (rows, part) in [(&mut q, "attn_q_norm"), (&mut k, "attn_k_norm")] {
                for (position, row) in rows.iter_mut().enumerate() {
                    if self.more_norms {
                        *row = file.layer_norm(&name(part), row, EPS);
                    }
                    if self.rotates() {
                        rotate(row, self.head_dim, position, self.is_voca());
                    }
                }
            }
            // Four heads: a quarter, and that again for each of the others.
            let slope = |head: usize| 0.25f64.powi(head as i32 + 1);
            let bias = |head: usize, token: usize, key: usize| match self.arch {
                "jina-bert-v2" => -slope(head) * token.abs_diff(key) as f64,
                _ => 0.0,
            };
            let scale = 1.0 / (self.head_dim as f64).sqrt();
            let attended = plain::attend(&q, &k, &v, self.head_dim, scale, bias);
            if self.is_voca() {
                x = before;
                for (row, attended) in x.iter_mut().zip(&attended) {
                    add(row, &file.apply(&name("attn_output"), attended));
                }
                let h = normed(&x, ffn_norm);
                for (position, row) in x.iter_mut().enumerate() {
                    let h = convolved(file, &name("ssm_conv1d"), &h, position);
                    add(row, &self.plain_network(file, layer, &h));
                }
                continue;
            }
            for (row, attended) in x.iter_mut().zip(&attended) {
                let input = row.clone();
                add(row, &file.apply(&name("attn_output"), attended));
                *row = file.layer_norm(&name(attn_norm), row, EPS);
                if self.more_norms {
                    add(row, &input);
                    *row = file.layer_norm(&name("attn_norm_2"), row, EPS);
                }
                let out = match self.experts > 0 && layer % 2 == 1 {
                    true => self.plain_experts(file, layer, row),
                    false => self.plain_network(file, layer, row),
                };
                add(row, &out);
                *row = file.layer_norm(&name(ffn_norm), row, EPS);
            }
        }
        match self.is_voca() {
            true => x
                .iter()
                .map(|row| file.layer_norm("output_norm", row, EPS))
                .collect(),
            false => x,
        }
    }

    fn plain_network(&self, file: &Plain<'_>, layer: usize, x: &[f64]) -> Vec<f64> {
        let layer = layer % self.narrow().1;
        let name = |part: &str| format!("blk.{layer}.{part}");
        let act = |x: f64| match self.arch {
            "nomic-bert" => x / (1.0 + (-x).exp()),
            "tiny-voca" => plain::gelu_exact(x),
            _ => plain::gelu(x),
        };
        let up = file.apply(&name("ffn_up"), x);
        let (gate, up) = match self.gate {
            "none" => (up, vec![1.0; self.ff]),
            "apart" => (file.apply(&name("ffn_gate"), x), up),
            _ => (up[..self.ff].to_vec(), up[self.ff..].to_vec()),
        };
        let h: Vec<f64> = gate.iter().zip(&up).map(|(g, u)| act(*g) * u).collect();
        file.apply(&name("ffn_down"), &h)
    }

    fn plain_experts(&self, file: &Plain<'_>, layer: usize, x: &[f64]) -> Vec<f64> {
        let name = |part: &str| format!("blk.{layer}.{part}");
        let weights = plain::softmax(&file.apply(&name("ffn_gate_inp"), x));
        let mut order: Vec<usize> = (0..self.experts).collect();
        order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]));
        let up = file.tensor(&name("ffn_up_exps.weight"));
        let down = file.tensor(&name("ffn_down_exps.weight"));
        let size = self.ff * self.d;
        let mut out = vec![0.0; self.d];
        for &expert in &order[..2] {
            let part = expert * size..(expert + 1) * size;
            let h = plain::product(&up[part.clone()], x);
            let h: Vec<f64> = h.into_iter().map(plain::gelu).collect();
            for (sum, value) in out.iter_mut().zip(plain::product(&down[part], &h)) {
                *sum += weights[expert] * value;
            }
        }
        out
    }

    /// The shape of a T5, for what its blocks do.
    fn t5(&self) -> T5Shape {
        T5Shape {
            d: self.d,
            heads: self.heads,
            head_dim: self.head_dim,
            layers: self.layers,
            ff: self.ff,
            gated: self.gate == "apart",
            distances: self.distances,
            eps: EPS,
        }
    }
}

/// Rotates the halves of each head by the angles of a position, or its pairs.
fn rotate(row: &mut [f64], head_dim: usize, position: usize, pairs: bool) {
    for head in row.chunks_mut(head_dim) {
        let half = head_dim / 2;
        for i in 0..half {
            let angle = position as f64 * 1000f64.powf(-2.0 * i as f64 / head_dim as f64);
            let (first, second) = match pairs {
                true => (2 * i, 2 * i + 1),
                false => (i, half + i),
            };
            let (a, b) = (head[first], head[second]);
            head[first] = a * angle.cos() - b * angle.sin();
            head[second] = a * angle.sin() + b * angle.cos();
        }
    }
}

/// What a convolution of seven taps makes of the rows around a position.
fn convolved(file: &Plain<'_>, name: &str, x: &[Vec<f64>], position: usize) -> Vec<f64> {
    let kernel = file.tensor(&format!("{name}.weight"));
    let mut out = file.tensor(&format!("{name}.bias"));
    for (channel, out) in out.iter_mut().enumerate() {
        for tap in 0..7 {
            let Some(row) = (position + tap).checked_sub(3).and_then(|at| x.get(at)) else {
                continue;
            };
            *out += kernel[channel * 7 + tap] * row[channel];
        }
    }
    out
}

/// Every kind of encoder there is.
fn specs() -> Vec<Spec> {
    let mut specs: Vec<Spec> = super::ENCODERS.into_iter().map(Spec::new).collect();
    let with = |arch: &'static str, change: &dyn Fn(&mut Spec)| {
        let mut spec = Spec::new(arch);
        change(&mut spec);
        spec
    };
    for pooling in [2, 3] {
        specs.push(with("bert", &|spec| {
            (spec.pooling, spec.fused, spec.dense) = (pooling, true, 24);
        }));
    }
    for (classes, averaged, activation) in
        [(0, false, "tanh"), (1, true, "gelu"), (3, false, "silu")]
    {
        specs.push(with("bert", &|spec| {
            (spec.classes, spec.averaged) = (Some(classes), averaged);
            spec.activation = activation;
        }));
    }
    specs.push(with("jina-bert-v2", &|spec| spec.gate = "apart"));
    specs.push(with("jina-bert-v2", &|spec| {
        (spec.gate, spec.more_norms) = ("fused", true);
    }));
    specs.push(with("t5encoder", &|spec| {
        (spec.gate, spec.distances) = ("none", spec.layers);
    }));
    // Heads that are wider together than the hidden state.
    specs.push(with("t5encoder", &|spec| spec.head_dim = 12));
    specs
}

/// Enough tokens for several blocks of queries, and for distances that share
/// a bucket.
fn tokens(n: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 7 + i / 5) % VOCAB) as u32).collect()
}

fn embed(model: &Arc<Model>, tokens: &[u32], threads: usize) -> Vec<f32> {
    let mut embedder = Embedder::new(Arc::clone(model), threads).unwrap();
    embedder.embed(tokens).unwrap()
}

#[test]
fn encoders_match_a_plain_one() {
    for spec in specs() {
        let model = Arc::new(Model::from_bytes(spec.build()).unwrap());
        for n in [1, 9, 150] {
            let tokens = tokens(n);
            let expected = spec.plain(&model, &tokens);
            for threads in [1, 3] {
                let got = embed(&model, &tokens, threads);
                let error = relative_error(&got, &expected);
                let what = (spec.arch, spec.gate, spec.classes, n);
                assert!(error < 2e-4, "{what:?}: error {error}");
            }
        }
    }
}

#[test]
fn quantized_encoders_stay_close_to_a_plain_one() {
    for mut spec in specs() {
        spec.ty = TensorType::Q8_0;
        let model = Arc::new(Model::from_bytes(spec.build()).unwrap());
        let tokens = tokens(40);
        let expected = spec.plain(&model, &tokens);
        let error = relative_error(&embed(&model, &tokens, 2), &expected);
        let what = (spec.arch, spec.gate, spec.classes);
        assert!(error < 0.1, "{what:?}: error {error}");
    }
}

/// Several texts at once give what each of them gives alone.
#[test]
fn several_texts_are_read_as_each_is_alone() {
    let texts = [9, 1, 70, 40].map(tokens);
    for spec in specs() {
        let model = Arc::new(Model::from_bytes(spec.build()).unwrap());
        let mut embedder = Embedder::new(Arc::clone(&model), 2).unwrap();
        let together = embedder.embed_all(&texts).unwrap();
        let alone = texts.iter().map(|text| embedder.embed(text).unwrap());
        assert_eq!(together, alone.collect::<Vec<_>>(), "{}", spec.arch);
        assert!(embedder.embed_all(&[]).unwrap().is_empty());
        // One that cannot be read has all of them refused.
        assert!(embedder.embed_all(&[tokens(3), Vec::new()]).is_err());
    }
}

/// A graphics card makes of texts what the plain encoder does, several in one batch
/// and more than one batch of them. What its shaders do not know stays on the CPU.
#[test]
#[ignore = "needs a GPU"]
fn a_card_reads_texts_as_a_plain_encoder_does() {
    let Some(info) = gpu::test_device(0) else {
        return;
    };
    let units = gpu::open(&info).unwrap().multiplies_matrices();
    let few = [5, 90, 1, 64, 33];
    let many = [90, 64, 200].repeat(8);
    let lists = [&few[..1], &few[..], &many[..]];
    let types = [TensorType::F16, TensorType::Q8_0, TensorType::Q4_0];
    let specs = types.into_iter().flat_map(|ty| {
        specs().into_iter().map(move |spec| Spec {
            ty,
            d: 64,
            head_dim: 16,
            ff: 128,
            ..spec
        })
    });
    for spec in specs {
        let known = matches!(
            spec.arch,
            "bert" | "nomic-bert" | "jina-bert-v2" | "jina-bert-v3"
        );
        let what = (spec.arch, spec.gate, spec.ty, spec.classes, spec.dense);
        // The maps after pooling run on the CPU, with rows of 8 bits if their weights
        // are quantized.
        let maps = spec.classes.is_some() || spec.dense > 0;
        let within = match maps && spec.ty != TensorType::F16 {
            true => 0.1,
            false => 0.01,
        };
        let model = Arc::new(Model::from_bytes(spec.build()).unwrap());
        let config = SessionConfig {
            threads: 2,
            device: DeviceChoice::Devices(vec![info.clone()]),
            ..Default::default()
        };
        let pooling = model.pooling().unwrap();
        let embedder = Embedder::with_config(Arc::clone(&model), &config, pooling);
        let mut embedder = embedder.unwrap();
        let on_card = |embedder: &Embedder| embedder.on_gpus() == 1.0;
        let runs = units && known && !spec.more_norms;
        assert_eq!(on_card(&embedder), runs, "{what:?}");
        let fits = |margin: u64| Session::fits_on_gpus(&model, &config, margin);
        let room = (known && !spec.more_norms).then_some(());
        assert_eq!(fits(0), room.map(|()| true), "{what:?}");
        assert_eq!(fits(1 << 50), room.map(|()| false), "{what:?}");
        if !runs {
            assert!(embedder.places().is_empty());
            continue;
        }
        let lens = few.iter().chain(&many).copied();
        let lens: std::collections::BTreeSet<usize> = lens.collect();
        let expected = lens
            .iter()
            .map(|&len| (len, spec.plain(&model, &tokens(len))));
        let expected: std::collections::BTreeMap<usize, Vec<f64>> = expected.collect();
        // The score of a reranker may be near zero.
        let off = |got: &[f32], expected: &[f64]| match spec.classes {
            None => relative_error(got, expected),
            Some(_) => {
                let pairs = got.iter().zip(expected);
                let off = pairs.map(|(got, expected)| (f64::from(*got) - expected).abs());
                off.fold(0.0, f64::max)
            }
        };
        for list in lists {
            let texts: Vec<Vec<u32>> = list.iter().map(|&len| tokens(len)).collect();
            let got = embedder.embed_all(&texts).unwrap();
            assert_eq!(got.len(), texts.len());
            let errors = list.iter().zip(&got);
            let errors = errors.map(|(len, got)| off(got, &expected[len]));
            let most = errors.fold(0.0, f64::max);
            println!("{what:?}, {} texts: {most:.6}", texts.len());
            assert!(most < within, "{what:?}: error {most}");
        }
        assert!(on_card(&embedder), "{what:?}: it failed");
    }
}

#[test]
fn an_embedder_pools_as_it_is_told() {
    let model = Arc::new(Model::from_bytes(Spec::new("bert").build()).unwrap());
    let tokens = tokens(12);
    for (pooling, code) in [
        (Pooling::Each, 0),
        (Pooling::Mean, 1),
        (Pooling::Cls, 2),
        (Pooling::Last, 3),
    ] {
        let mut spec = Spec::new("bert");
        spec.pooling = code;
        let expected = spec.plain(&model, &tokens);
        let mut embedder = Embedder::with_pooling(Arc::clone(&model), 1, pooling).unwrap();
        assert!(relative_error(&embedder.embed(&tokens).unwrap(), &expected) < 2e-4);
    }
    assert!(Embedder::with_pooling(Arc::clone(&model), 1, Pooling::Rank).is_err());
}

/// What the model wants after a text stays there.
#[test]
fn a_text_that_is_too_long_loses_its_end() {
    const END: u32 = 2;
    for ends in [false, true] {
        let mut spec = Spec::new("bert");
        spec.ends = ends;
        let model = Arc::new(Model::from_bytes(spec.build()).unwrap());
        let mut embedder = Embedder::new(model, 1).unwrap();
        let most = embedder.max_tokens();
        assert_eq!(most, 256);
        let mut whole = embedder.tokens("");
        assert_eq!(whole, [1, END][..1 + usize::from(ends)]);
        whole.splice(1..1, [7; 300]);
        assert!(embedder.embed(&whole).is_err());
        let mut cut = whole.clone();
        embedder.cut(&mut cut);
        let text = most - usize::from(ends);
        assert_eq!((cut.len(), &cut[..text]), (most, &whole[..text]));
        assert_eq!(cut[most - 1] == END, ends);
        assert!(embedder.embed(&cut).is_ok());
        // One that fits stays as it is.
        let short = whole[whole.len() - 9..].to_vec();
        let mut same = short.clone();
        embedder.cut(&mut same);
        assert_eq!(same, short);
    }
}

#[test]
fn a_stack_of_tiny_vocas_blocks_reads_as_its_text_model() {
    use super::{Stack, StackShape};
    let spec = Spec::new("tiny-voca");
    let model = Arc::new(Model::from_bytes(spec.build()).unwrap());
    let rows = Rng(6).floats(9 * spec.d, -1.0, 1.0);
    let mut embedder = Embedder::with_pooling(Arc::clone(&model), 2, Pooling::Each).unwrap();
    let whole = embedder.embed_input(Input::Embeddings(&rows)).unwrap();
    let shape = StackShape {
        layers: spec.layers,
        width: spec.d,
        n_ff: spec.ff,
        heads: spec.heads,
        eps: EPS as f32,
        rope_base: 1000.0,
    };
    let file = model.gguf();
    let stack = Stack::tiny_voca(file, "", shape).unwrap();
    let pool = crate::threads::ThreadPool::new(2);
    let read = stack.read(crate::kernels::best(), &pool, file.mapping(), &rows);
    assert_eq!(read, whole);
    // A block that the file does not have, and heads that do not divide it.
    let more = StackShape { layers: 4, ..shape };
    assert!(Stack::tiny_voca(file, "", more).is_err());
    let odd = StackShape { heads: 5, ..shape };
    assert!(Stack::tiny_voca(file, "", odd).is_err());
}

#[test]
fn encoders_read_rows_in_the_place_of_embeddings() {
    for spec in specs() {
        let model = Arc::new(Model::from_bytes(spec.build()).unwrap());
        let file = Plain(model.gguf());
        let tokens = tokens(12);
        let rows = tokens
            .iter()
            .flat_map(|&token| file.row("token_embd.weight", token as usize));
        let rows: Vec<f32> = rows.map(|value| value as f32).collect();
        let mut embedder = Embedder::new(Arc::clone(&model), 2).unwrap();
        let expected = embedder.embed(&tokens).unwrap();
        let got = embedder.embed_input(Input::Embeddings(&rows)).unwrap();
        assert_eq!(got, expected, "{}", spec.arch);
        for wrong in [&rows[1..], &[]] {
            assert!(embedder.embed_input(Input::Embeddings(wrong)).is_err());
        }
    }
}

/// A LoRA adapter for `arch` with one pair of matrices, in rows of `rank`.
fn adapter(arch: &str, name: &str, a: &[f32], b: &[f32], rank: usize) -> Gguf {
    let mut file = Builder::new();
    let rows = |matrix: &[f32]| [rank as u64, (matrix.len() / rank) as u64];
    file.string("general.type", "adapter")
        .string("general.architecture", arch)
        .string("adapter.type", "lora")
        .f32("adapter.lora.alpha", 6.0)
        .tensor_f32(&format!("{name}.lora_a"), &rows(a), a)
        .tensor_f32(&format!("{name}.lora_b"), &rows(b), b);
    Gguf::from_bytes(file.build()).unwrap()
}

#[test]
fn an_adapter_of_the_embeddings_is_added_to_them() {
    const RANK: usize = 4;
    let spec = Spec::new("jina-bert-v3");
    let (bytes, d, name) = (spec.build(), spec.d, "token_embd.weight");
    let mut rng = Rng(5);
    // A row per token, and a row per channel.
    let a = rng.floats(VOCAB * RANK, -0.5, 0.5);
    let b = rng.floats(d * RANK, -0.5, 0.5);
    let mut adapted = Model::from_bytes(bytes.clone()).unwrap();
    let file = adapter(spec.arch, name, &a, &b, RANK);
    adapted.adapt_from(file, 0.5).unwrap();
    // The same model with the changes in its weights.
    let mut changed = bytes;
    let start = adapted.gguf().tensor(name).unwrap().offset;
    for token in 0..VOCAB {
        for channel in 0..d {
            let at = start + (token * d + channel) * 4;
            let (a, b) = (&a[token * RANK..], &b[channel * RANK..]);
            let product: f32 = (0..RANK).map(|i| a[i] * b[i]).sum();
            let value = f32::from_le_bytes(changed[at..at + 4].try_into().unwrap());
            let value = value + 0.5 * 6.0 / RANK as f32 * product;
            changed[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    let (adapted, changed) = (Arc::new(adapted), Model::from_bytes(changed).unwrap());
    let tokens = tokens(20);
    let expected = spec.plain(&changed, &tokens);
    let error = relative_error(&embed(&adapted, &tokens, 2), &expected);
    assert!(error < 2e-4, "error {error}");
    // It does not fit one that lies the usual way.
    let mut model = Model::from_bytes(spec.build()).unwrap();
    let wrong = adapter(spec.arch, name, &b, &a, RANK);
    assert!(model.adapt_from(wrong, 1.0).is_err());
}

#[test]
fn inputs_that_cannot_be_read_are_refused() {
    let model = Arc::new(Model::from_bytes(Spec::new("bert").build()).unwrap());
    let mut embedder = Embedder::new(model, 1).unwrap();
    assert!(embedder.embed(&[]).is_err());
    assert!(embedder.embed(&[VOCAB as u32]).is_err());
    assert!(embedder.embed(&tokens(256)).is_ok());
    // One more than there are learned positions.
    assert!(embedder.embed(&tokens(257)).is_err());
    let rows = vec![0.5; 257 * 32];
    assert!(embedder.embed_input(Input::Embeddings(&rows)).is_err());
    let within = Input::Embeddings(&rows[32..]);
    assert!(embedder.embed_input(within).is_ok());
}

/// The bytes of a file with one 32-bit number of its metadata changed.
fn changed(bytes: &[u8], key: &str, value: u32) -> Vec<u8> {
    let mut bytes = bytes.to_vec();
    let at = bytes
        .windows(key.len())
        .position(|window| window == key.as_bytes())
        .unwrap_or_else(|| panic!("no key {key}"));
    let at = at + key.len() + 4;
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    bytes
}

#[test]
fn damaged_files_do_no_harm() {
    for spec in specs() {
        plain::damaged(&spec.build());
    }
}

#[test]
fn files_with_faults_are_refused() {
    let fails = |bytes: Vec<u8>| {
        Model::from_bytes(bytes)
            .err()
            .map(|error| error.to_string())
    };
    for spec in specs() {
        let bytes = spec.build();
        assert!(fails(bytes.clone()).is_none(), "{}", spec.arch);
        for key in [
            "context_length",
            "embedding_length",
            "block_count",
            "feed_forward_length",
            "attention.head_count",
            "attention.key_length",
            "attention.value_length",
        ] {
            let key = format!("{}.{key}", spec.arch);
            for value in [0, 1, 3, 5, 1 << 19, u32::MAX] {
                // Some of the changes leave a model that can be run.
                let Ok(model) = Model::from_bytes(changed(&bytes, &key, value)) else {
                    continue;
                };
                let mut embedder = Embedder::new(Arc::new(model), 1).unwrap();
                let _ = embedder.embed(&tokens(5));
            }
        }
        // A tensor that goes by another name.
        for tensor in ["token_embd.weight", "ffn_down.weight", "attn_o"] {
            let mut renamed = bytes.clone();
            let found = renamed
                .windows(tensor.len())
                .position(|window| window == tensor.as_bytes());
            if let Some(at) = found {
                renamed[at] = b'x';
                assert!(fails(renamed).is_some(), "{} {tensor}", spec.arch);
            }
        }
    }
    let t5 = Spec::new("t5encoder").build();
    for buckets in [0, 1, 2, 31, 33, 4096, u32::MAX] {
        let key = "t5encoder.attention.relative_buckets_count";
        assert!(fails(changed(&t5, key, buckets)).is_some(), "{buckets}");
    }
    let moe = Spec::new("nomic-bert-moe").build();
    for used in [0, 6, u32::MAX] {
        let key = "nomic-bert-moe.expert_used_count";
        assert!(fails(changed(&moe, key, used)).is_some(), "{used}");
    }
    assert!(fails(changed(&moe, "nomic-bert-moe.expert_count", 4)).is_some());
    // Experts in no block at all leave blocks without a network.
    assert!(fails(changed(&moe, "nomic-bert-moe.moe_every_n_layers", 0)).is_some());
}
