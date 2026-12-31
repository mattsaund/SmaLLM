//! The heads of decision models against plain ones, on what the blocks put
//! out. The blocks are checked with the models they are taken from.

use std::sync::Arc;

use super::super::plain::{
    Plain, Small, VOCAB, add, attend, damaged, dot, gelu_exact, relative_error, softmax,
};
use super::super::{Embedder, Input, Layout, Media, Model, Pooling, Session, SessionConfig};
use super::*;
use crate::tensor::TensorType;

const EPS: f64 = 1e-4;
const D: usize = 32;
const WIDTH: usize = 24;
const HEADS: usize = 3;
const FF: usize = 40;

/// A model with one block of attention, and a head: Clef with these routing
/// and joint blocks, or Decision 2.
fn file(blocks: Option<(usize, usize)>, ty: TensorType) -> Small {
    let arch = blocks.map_or("vllm-decision2", |_| "clef");
    let mut file = Small::new(arch, ty, 5);
    for (key, value) in [
        ("context_length", 1024),
        ("embedding_length", D),
        ("block_count", 1),
        ("feed_forward_length", 48),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("full_attention_interval", 1),
        ("ssm.conv_kernel", 4),
        ("ssm.inner_size", 32),
        ("ssm.state_size", 16),
        ("ssm.time_step_rank", 2),
        ("ssm.group_count", 2),
    ] {
        file.set(key, value);
    }
    file.set_f32("attention.layer_norm_rms_epsilon", 1e-6);
    file.set_f32("attention.layer_norm_epsilon", EPS as f32);
    file.scaled("token_embd.weight", VOCAB, D, 1.0);
    file.matrix("output.weight", VOCAB, D);
    file.norm("output_norm", D, false);
    file.norm("blk.0.attn_norm", D, false);
    // Clef's queries come with a gate for every output.
    let queries = if blocks.is_some() { 2 * D } else { D };
    for (name, rows) in [("q", queries), ("k", D / 2), ("v", D / 2), ("output", D)] {
        file.linear(&format!("blk.0.attn_{name}"), rows, D, false);
    }
    file.norm("blk.0.attn_q_norm", D / 4, false);
    file.norm("blk.0.attn_k_norm", D / 4, false);
    let ffn_norm = blocks.map_or("ffn_norm", |_| "post_attention_norm");
    file.norm(&format!("blk.0.{ffn_norm}"), D, false);
    for (name, rows, cols) in [("gate", 48, D), ("up", 48, D), ("down", D, 48)] {
        file.linear(&format!("blk.0.ffn_{name}"), rows, cols, false);
    }
    let Some((routing, joint)) = blocks else {
        for name in ["option_norm", "query_norm"] {
            file.norm(&format!("decision.{name}"), D, true);
        }
        for name in ["key", "query", "query_mlp", "option_mlp"] {
            file.linear(&format!("decision.{name}"), WIDTH, D, name == "option_mlp");
        }
        file.linear("decision.scorer_out", 1, WIDTH, false);
        return file;
    };
    file.set("decision.routing_block_count", routing);
    file.set("decision.block_count", joint);
    file.set("decision.head_count", HEADS);
    file.norm("decision.hidden_norm", D, true);
    for name in ["option_summary_norm", "field_norm", "option_norm"] {
        file.norm(&format!("decision.{name}"), WIDTH, true);
    }
    for name in [
        "memory",
        "question",
        "option_question",
        "global",
        "option_context",
        "option_lexical",
    ] {
        file.linear(&format!("decision.proj_{name}"), WIDTH, D, false);
    }
    file.vector("decision.scales", 3, 1.0);
    file.matrix("token_types.weight", 3, WIDTH);
    file.linear("decision.scorer", WIDTH, 4 * WIDTH, true);
    file.linear("decision.scorer_out", 1, WIDTH, true);
    for block in 0..routing + joint {
        let name = |part: &str| format!("dec.blk.{block}.{part}");
        let parts: &[&str] = match block < routing {
            true => &["cross_attn"],
            false => &["attn", "cross_attn"],
        };
        for part in parts {
            file.norm(&name(&format!("{part}_norm")), WIDTH, true);
            for matrix in ["q", "k", "v", "o"] {
                file.linear(&name(&format!("{part}_{matrix}")), WIDTH, WIDTH, true);
            }
        }
        if block < routing {
            file.norm(&name("cross_attn_norm_kv"), WIDTH, true);
        }
        file.norm(&name("ffn_norm"), WIDTH, true);
        file.linear(&name("ffn_up"), FF, WIDTH, true);
        file.linear(&name("ffn_down"), WIDTH, FF, true);
    }
    file
}

fn load(blocks: Option<(usize, usize)>, ty: TensorType) -> Arc<Model> {
    Arc::new(Model::from_bytes(file(blocks, ty).build()).unwrap())
}

pub(super) fn session(model: &Arc<Model>, threads: usize, batch: usize) -> Session {
    let config = SessionConfig {
        threads,
        batch,
        ..Default::default()
    };
    Session::unchecked(Arc::clone(model), config).unwrap()
}

pub(super) fn tokens(n: usize, salt: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i * 7 + i / 5 + salt) % VOCAB) as u32)
        .collect()
}

/// A prompt of text alone.
pub(super) fn text(tokens: &[u32]) -> Prompt {
    Prompt::from_tokens(tokens.to_vec())
}

/// What comes out of the blocks for every token.
pub(super) fn states(model: &Arc<Model>, tokens: &[u32]) -> Vec<Vec<f64>> {
    let mut rows = Vec::new();
    session(model, 1, 32)
        .eval_hidden(Input::Tokens(tokens), |_, row| {
            rows.push(row.iter().map(|&v| v as f64).collect())
        })
        .unwrap();
    rows
}

fn mean(rows: &[Vec<f64>]) -> Vec<f64> {
    let mut sum = vec![0.0; rows[0].len()];
    rows.iter().for_each(|row| add(&mut sum, row));
    sum.iter().map(|v| v / rows.len() as f64).collect()
}

fn unit(row: &[f64]) -> Vec<f64> {
    let len = dot(row, row).sqrt();
    row.iter().map(|v| v / len).collect()
}

/// Decision 2's scores, computed plainly.
fn plain_each(file: &Plain<'_>, hidden: &[Vec<f64>], asked: &Asked) -> Vec<f64> {
    let norm = |name: &str, row: &[f64]| file.layer_norm(&format!("decision.{name}"), row, EPS);
    let map = |name: &str, row: &[f64]| file.apply(&format!("decision.{name}"), row);
    let query = norm("query_norm", &hidden[asked.text.end - 1]);
    let scores = asked.options.iter().map(|option| {
        let option = norm("option_norm", &hidden[option.end - 1]);
        let near = dot(&map("key", &option), &map("query", &query)) / (WIDTH as f64).sqrt();
        let mut mixed = map("option_mlp", &option);
        add(&mut mixed, &map("query_mlp", &query));
        let mixed: Vec<f64> = mixed.into_iter().map(gelu_exact).collect();
        near + map("scorer_out", &mixed)[0]
    });
    scores.collect()
}

/// Clef's scores, computed plainly.
fn plain_joint(
    file: &Plain<'_>,
    hidden: &[Vec<f64>],
    tokens: &[u32],
    asked: &[Asked],
    (routing, joint): (usize, usize),
) -> Vec<f64> {
    let norm = |name: &str, row: &[f64]| file.layer_norm(name, row, EPS);
    let own = |name: &str, row: &[f64]| norm(&format!("decision.{name}"), row);
    let map = |name: &str, row: &[f64]| file.apply(&format!("decision.{name}"), row);
    let read = |name: &str, rows: &[Vec<f64>], memory: &[Vec<f64>]| -> Vec<Vec<f64>> {
        let part = |part: &str, rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
            let one = |row: &Vec<f64>| file.apply(&format!("{name}_{part}"), row);
            rows.iter().map(one).collect()
        };
        let (q, k, v) = (part("q", rows), part("k", memory), part("v", memory));
        let dim = WIDTH / HEADS;
        let scale = 1.0 / (dim as f64).sqrt();
        part("o", &attend(&q, &k, &v, dim, scale, |_, _, _| 0.0))
    };
    let each = |name: &str, rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
        rows.iter().map(|row| norm(name, row)).collect()
    };
    let network = |block: usize, rows: &mut [Vec<f64>]| {
        for row in rows {
            let name = |part: &str| format!("dec.blk.{block}.{part}");
            let h = file.apply(&name("ffn_up"), &norm(&name("ffn_norm"), row));
            let h: Vec<f64> = h.into_iter().map(gelu_exact).collect();
            add(row, &file.apply(&name("ffn_down"), &h));
        }
    };
    let hidden: Vec<Vec<f64>> = hidden.iter().map(|row| own("hidden_norm", row)).collect();
    let memory: Vec<Vec<f64>> = hidden.iter().map(|row| map("proj_memory", row)).collect();
    let global = hidden.last().unwrap();
    let questions: Vec<Vec<f64>> = asked
        .iter()
        .map(|question| mean(&hidden[question.text.clone()]))
        .collect();
    let mut owners = Vec::new();
    let (mut options, mut lexical) = (Vec::new(), Vec::new());
    for (owner, question) in asked.iter().enumerate() {
        for span in &question.options {
            let words = tokens[span.clone()].iter();
            let words: Vec<Vec<f64>> = words
                .map(|&token| file.row("output.weight", token as usize))
                .collect();
            lexical.push(mean(&words));
            let mut row = map("proj_option_context", &mean(&hidden[span.clone()]));
            add(
                &mut row,
                &map("proj_option_lexical", lexical.last().unwrap()),
            );
            add(&mut row, &map("proj_option_question", &questions[owner]));
            options.push(row);
            owners.push(owner);
        }
    }
    for block in 0..routing {
        let name = |part: &str| format!("dec.blk.{block}.{part}");
        let queries = each(&name("cross_attn_norm"), &options);
        let memory = each(&name("cross_attn_norm_kv"), &memory);
        let taken = read(&name("cross_attn"), &queries, &memory);
        options.iter_mut().zip(&taken).for_each(|(a, b)| add(a, b));
        network(block, &mut options);
    }
    let mut fields: Vec<Vec<f64>> = Vec::new();
    for (index, question) in asked.iter().enumerate() {
        let mut field = map("proj_question", &questions[index]);
        let own_options: Vec<&Vec<f64>> = (0..options.len())
            .filter(|&at| owners[at] == index)
            .map(|at| &options[at])
            .collect();
        let near: Vec<f64> = own_options
            .iter()
            .map(|option| dot(option, &field) / (WIDTH as f64).sqrt())
            .collect();
        let mut summary = vec![0.0; WIDTH];
        for (share, option) in softmax(&near).iter().zip(own_options) {
            let part: Vec<f64> = option.iter().map(|v| v * share).collect();
            add(&mut summary, &part);
        }
        add(&mut field, &own("option_summary_norm", &summary));
        add(&mut field, &map("proj_global", global));
        let kinds = [
            QuestionKind::Noul,
            QuestionKind::Choice,
            QuestionKind::Score,
        ];
        let kind = kinds.iter().position(|kind| *kind == question.kind);
        add(&mut field, &file.row("token_types.weight", kind.unwrap()));
        fields.push(field);
    }
    for block in routing..routing + joint {
        let name = |part: &str| format!("dec.blk.{block}.{part}");
        let queries = each(&name("attn_norm"), &fields);
        let taken = read(&name("attn"), &queries, &queries);
        fields.iter_mut().zip(&taken).for_each(|(a, b)| add(a, b));
        let queries = each(&name("cross_attn_norm"), &fields);
        let taken = read(&name("cross_attn"), &queries, &memory);
        fields.iter_mut().zip(&taken).for_each(|(a, b)| add(a, b));
        network(block, &mut fields);
    }
    let scales = file.tensor("decision.scales");
    let scores = (0..options.len()).map(|at| {
        let owner = owners[at];
        let mut anchor = questions[owner].clone();
        add(&mut anchor, global);
        let prior = dot(&unit(&lexical[at]), &unit(&anchor));
        let field = own("field_norm", &fields[owner]);
        let option = own("option_norm", &options[at]);
        let cosine = dot(&unit(&field), &unit(&option));
        let pairs = || field.iter().zip(&option);
        let features = [
            field.clone(),
            option.clone(),
            pairs().map(|(a, b)| a * b).collect(),
            pairs().map(|(a, b)| (a - b).abs()).collect(),
        ];
        let mixed = map("scorer", &features.concat());
        let mixed: Vec<f64> = mixed.into_iter().map(gelu_exact).collect();
        let residual = map("scorer_out", &mixed)[0];
        prior * scales[0] + (cosine * scales[1] + residual) * scales[2]
    });
    scores.collect()
}

#[test]
fn each_option_is_scored_like_a_plain_head_does_it() {
    let model = load(None, TensorType::F32);
    let file = Plain(model.gguf());
    let mut held = session(&model, 2, 16);
    // The options come before their question, and prompts share their start.
    for (salt, n, options) in [
        (0, 40, &[(10, 14), (15, 16), (20, 31)][..]),
        (0, 60, &[(10, 14), (30, 33)]),
        (0, 40, &[(5, 6), (7, 9)]),
        (3, 300, &[(200, 240)]),
    ] {
        let tokens = tokens(n, salt);
        let asked = Asked {
            kind: QuestionKind::Choice,
            text: n - 5..n,
            options: options.iter().map(|&(start, end)| start..end).collect(),
        };
        let expected = plain_each(&file, &states(&model, &tokens), &asked);
        for (threads, batch) in [(1, 64), (3, 7), (2, 1)] {
            let asked = std::slice::from_ref(&asked);
            let got = session(&model, threads, batch).decide(&text(&tokens), asked);
            assert!(relative_error(&got.unwrap(), &expected) < 1e-3);
            let got = held.decide(&text(&tokens), asked).unwrap();
            assert!(relative_error(&got, &expected) < 1e-3);
            assert_eq!(held.tokens(), &tokens[..]);
        }
    }
}

#[test]
fn questions_are_decided_together_like_a_plain_head_does_it() {
    for blocks in [(2, 1), (0, 1), (1, 0), (1, 3)] {
        let model = load(Some(blocks), TensorType::F32);
        let file = Plain(model.gguf());
        let mut held = session(&model, 2, 16);
        // The second prompt is longer than what is read at once.
        for n in [64, 600] {
            let tokens = tokens(n, n);
            let end = n - 20;
            let ask = |kind, text: Range<usize>, options: &[Range<usize>]| Asked {
                kind,
                text,
                options: options.to_vec(),
            };
            let asked = [
                ask(QuestionKind::Choice, 3..9, &[10..12, 13..14, 15..20]),
                ask(QuestionKind::Noul, 21..22, &[23..25, 26..30]),
                ask(
                    QuestionKind::Score,
                    31..end,
                    &[end + 1..end + 3, end + 4..n],
                ),
            ];
            for asked in [&asked[..], &asked[1..], &asked[..1]] {
                let hidden = states(&model, &tokens);
                let expected = plain_joint(&file, &hidden, &tokens, asked, blocks);
                for (threads, batch) in [(1, 64), (3, 7)] {
                    let got = session(&model, threads, batch).decide(&text(&tokens), asked);
                    let error = relative_error(&got.unwrap(), &expected);
                    assert!(error < 1e-3, "{blocks:?} {n}: error {error}");
                }
                let got = held.decide(&text(&tokens), asked).unwrap();
                assert!(relative_error(&got, &expected) < 1e-3);
                // Nothing is kept of it.
                assert_eq!(held.cache_bytes(), 0);
            }
        }
    }
}

#[test]
fn quantized_heads_run_in_batches_of_any_size() {
    let asked = [Asked {
        kind: QuestionKind::Score,
        text: 20..30,
        options: vec![5..8, 10..12, 13..19],
    }];
    let prompt = text(&tokens(40, 1));
    for blocks in [None, Some((1, 1))] {
        let model = load(blocks, TensorType::Q8_0);
        let one = session(&model, 1, 1).decide(&prompt, &asked).unwrap();
        let one: Vec<f64> = one.iter().map(|&v| v as f64).collect();
        let all = session(&model, 2, 64).decide(&prompt, &asked).unwrap();
        assert!(relative_error(&all, &one) < 0.1);
    }
}

/// The head reads the rows of images and sounds as it reads tokens: rows
/// that are the embeddings of tokens are worth as much as those tokens.
#[test]
fn media_is_read_like_the_tokens_it_could_be() {
    let asked = [
        Asked {
            kind: QuestionKind::Choice,
            text: 320..330,
            options: vec![332..335, 336..340],
        },
        Asked {
            kind: QuestionKind::Noul,
            text: 341..342,
            options: vec![343..345, 346..350],
        },
    ];
    let model = load(Some((1, 1)), TensorType::F32);
    let file = Plain(model.gguf());
    let tokens = tokens(352, 3);
    let expected = session(&model, 2, 32).decide(&text(&tokens), &asked);
    let expected: Vec<f64> = expected.unwrap().iter().map(|&v| v as f64).collect();
    // Two in a row, after more tokens than are read at once, and one before.
    let places = [2..5, 270..300, 300..311];
    let prompt = |salt: f32| {
        let mut prompt = Prompt::default();
        let mut at = 0;
        for (id, place) in places.iter().enumerate() {
            prompt.push_tokens(&tokens[at..place.start]);
            let own = tokens[place.clone()].iter();
            let rows = own.flat_map(|&token| file.row("token_embd.weight", token as usize));
            let rows = rows.map(|value| value as f32 + salt).collect();
            let media = Media::new(rows, D, Layout::Line, id as u64).unwrap();
            prompt.push_media(Arc::new(media));
            at = place.end;
        }
        prompt.push_tokens(&tokens[at..]);
        prompt
    };
    for (threads, batch) in [(1, 64), (3, 7)] {
        let mut session = session(&model, threads, batch);
        let got = session.decide(&prompt(0.0), &asked).unwrap();
        assert!(relative_error(&got, &expected) < 1e-4);
        let other = session.decide(&prompt(0.5), &asked).unwrap();
        assert!(relative_error(&other, &expected) > 1e-2);
    }
    // What is asked is text.
    let ask = |text: Range<usize>, option: Range<usize>| {
        let asked = Asked {
            kind: QuestionKind::Noul,
            text,
            options: vec![option],
        };
        session(&model, 1, 32).decide(&prompt(0.0), &[asked])
    };
    assert!(ask(311..320, 0..2).is_ok());
    assert!(ask(310..320, 0..2).is_err());
    assert!(ask(311..320, 0..3).is_err());
    assert!(ask(311..320, 280..281).is_err());
    // Decision 2 keeps what prompts share, and has no encoders.
    let model = load(None, TensorType::F32);
    let mut session = session(&model, 1, 32);
    assert!(session.decide(&prompt(0.0), &asked[..1]).is_err());
    assert!(session.decide(&text(&tokens), &asked[..1]).is_ok());
}

/// A model with one layer, which reads prompts both ways unless `causal` is
/// true. With `window` positions of attention, it looks back in any case.
fn both_ways(causal: bool, window: usize) -> Arc<Model> {
    let mut file = crate::testing::TinyModel::new("llama", TensorType::F32);
    file.n_layer = 1;
    let mut model = Model::from_bytes(file.build()).unwrap();
    model.config.causal = causal;
    model.config.windows_look_back = true;
    model.config.layers[0].window = window;
    Arc::new(model)
}

/// What comes out for every row of `prompt` in one pass.
pub(super) fn whole(
    model: &Arc<Model>,
    threads: usize,
    prompt: &Prompt,
    sight: Sight<'_>,
) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    let mut session = session(model, threads, 16);
    let each = |place: usize, row: &[f32]| {
        assert_eq!(place, rows.len());
        rows.push(row.to_vec());
    };
    session.read_whole(prompt, sight, each).unwrap();
    // Nothing of it is left for what comes next.
    assert!(session.tokens().is_empty());
    rows
}

/// In a model of one layer, a row depends on the tokens that it sees and on no
/// others, to the last bit.
#[test]
fn rows_of_a_whole_prompt_depend_on_what_they_see() {
    let model = both_ways(false, 0);
    let vocab = model.config().n_vocab;
    let own: Vec<u32> = (0..40)
        .map(|at| (3 + at * 7 % (vocab - 3)) as u32)
        .collect();
    let ends = [17, 18, 40];
    /// Whether a row sees a place.
    type Sees<'a> = &'a dyn Fn(usize, usize) -> bool;
    let all = |_: usize, _: usize| true;
    let first = |row: usize, place: usize| row >= 12 || place < 12;
    let groups = |row: usize, place: usize| {
        let group = |row: usize| ends.iter().filter(|&&end| end <= row).count();
        row < 10 || place < 10 || group(row) == group(place)
    };
    let sees: [(Sight<'_>, Sees<'_>); 3] = [
        (Sight::All, &all),
        (Sight::First(12), &first),
        (Sight::Groups(10, &ends), &groups),
    ];
    for (sight, sees) in sees {
        let before = whole(&model, 1, &text(&own), sight);
        assert_eq!(before.len(), own.len());
        assert_eq!(whole(&model, 3, &text(&own), sight), before);
        for place in [0, 9, 10, 11, 12, 16, 17, 18, 30, 39] {
            let mut other = own.clone();
            other[place] = if own[place] == 5 { 6 } else { 5 };
            let after = whole(&model, 2, &text(&other), sight);
            for (row, (before, after)) in before.iter().zip(&after).enumerate() {
                let same = before == after;
                assert_eq!(
                    same,
                    !sees(row, place),
                    "{sight:?}: row {row}, place {place}"
                );
            }
        }
    }
}

/// Layers with a window look back only, in a model whose others look both
/// ways: they do what they do where all of them look back.
#[test]
fn windows_look_back_in_a_whole_prompt() {
    let own = tokens(60, 0);
    let own: Vec<u32> = own.iter().map(|token| 3 + token % 30).collect();
    let mut expected = Vec::new();
    session(&both_ways(true, 5), 2, 64)
        .eval_hidden(Input::Tokens(&own), |_, row| expected.push(row.to_vec()))
        .unwrap();
    assert_eq!(
        whole(&both_ways(false, 5), 2, &text(&own), Sight::All),
        expected
    );
    assert_ne!(
        whole(&both_ways(false, 0), 2, &text(&own), Sight::All),
        expected
    );
}

/// Rows of media are read among the text: those that are the embeddings of
/// tokens give what the tokens do.
#[test]
fn media_in_a_whole_prompt_is_read_in_its_place() {
    let model = both_ways(false, 0);
    let own = tokens(30, 2);
    let own: Vec<u32> = own.iter().map(|token| 3 + token % 30).collect();
    let file = Plain(model.gguf());
    let rows = |tokens: &[u32]| -> Arc<Media> {
        let rows = tokens
            .iter()
            .flat_map(|&token| file.row("token_embd.weight", token as usize));
        let rows: Vec<f32> = rows.map(|value| value as f32).collect();
        Arc::new(Media::new(rows, model.config().n_embd, Layout::Line, 7).unwrap())
    };
    let mut mixed = Prompt::from_tokens(own[..4].to_vec());
    mixed.push_media(rows(&own[4..11]));
    mixed.push_tokens(&own[11..20]);
    mixed.push_media(rows(&own[20..21]));
    mixed.push_tokens(&own[21..]);
    assert_eq!(mixed.len(), own.len());
    for sight in [Sight::All, Sight::First(11), Sight::Groups(11, &[20, 30])] {
        let expected = whole(&model, 2, &text(&own), sight);
        assert_eq!(whole(&model, 2, &mixed, sight), expected, "{sight:?}");
    }
    // Longer than the context, and nothing at all.
    let mut session = session(&model, 1, 16);
    let long = text(&vec![5; session.n_ctx() + 1]);
    for bad in [long, Prompt::default()] {
        assert!(session.read_whole(&bad, Sight::All, |_, _| {}).is_err());
    }
}

/// Questions that share a prompt get the logits of their labels where they
/// are answered.
#[test]
fn questions_of_a_set_are_scored_where_they_are_answered() {
    let model = both_ways(false, 0);
    let own: Vec<u32> = tokens(30, 4).iter().map(|token| 3 + token % 30).collect();
    let labels: [Arc<[Vec<u32>]>; 2] = [
        vec![vec![3], vec![4, 9]].into(),
        vec![vec![30, 3], vec![17], vec![5]].into(),
    ];
    let packed = Packed {
        prompt: text(&own),
        shared: 8,
        ends: vec![15, 30],
        places: vec![
            (14, Arc::clone(&labels[0])),
            (20, Arc::clone(&labels[1])),
            (29, Arc::clone(&labels[0])),
        ],
    };
    let mut held = session(&model, 2, 16);
    let got = held.decide_packed(&packed).unwrap();
    let states = whole(&model, 1, &packed.prompt, Sight::Groups(8, &[15, 30]));
    let expected: Vec<Vec<f32>> = packed
        .places
        .iter()
        .map(|(place, labels)| held.label_scores(&states[*place], labels).unwrap())
        .collect();
    assert_eq!(got, expected);
    // Groups that do not follow each other, or not to the end, and a place
    // that is not there.
    for (ends, place) in [
        (vec![15, 15, 30], 14),
        (vec![15, 29], 14),
        (vec![8, 30], 14),
        (vec![], 14),
        (vec![15, 30], 30),
    ] {
        let mut bad = packed.clone();
        (bad.ends, bad.places[0].0) = (ends, place);
        assert!(held.decide_packed(&bad).is_err());
    }
    assert!(
        session(&both_ways(true, 0), 1, 16)
            .decide_packed(&packed)
            .is_err()
    );

    // A question alone is scored at the end of its prompt.
    let asked = [(9, 0), (30, 1)].map(|(len, at): (usize, usize)| Labeled {
        prompt: text(&own[..len]),
        labels: labels[at].to_vec(),
    });
    let got = held.decide_by_labels(&asked).unwrap();
    for (asked, got) in asked.iter().zip(&got) {
        let states = whole(&model, 1, &asked.prompt, Sight::All);
        let expected = held.label_scores(states.last().unwrap(), &asked.labels);
        assert_eq!(*got, expected.unwrap());
    }
    assert!(
        held.decide_by_labels(&[Labeled {
            prompt: text(&[]),
            labels: vec![]
        }])
        .is_err()
    );
}

/// The scores of labels are the logits after the prompt, whatever a prompt has
/// in common with the ones before it, and also where the blocks keep more than
/// keys and values of what they read. The cache rounds to 16 bits, so now and
/// then a last digit in it goes the other way.
#[test]
fn labels_are_scored_by_the_logits_after_their_prompts() {
    let labels = [vec![3], vec![4, 9, 5], vec![30, 3], vec![17]];
    for arch in ["llama", "qwen35", "lfm2"] {
        let file = crate::testing::TinyModel::new(arch, TensorType::F32);
        let model = Arc::new(Model::from_bytes(file.build()).unwrap());
        let text = |n: usize, salt: usize| -> Vec<u32> {
            let ids = (0..n).map(|i| 3 + (i * 7 + i / 5 + salt) % (file.n_vocab - 3));
            ids.map(|id| id as u32).collect()
        };
        let prompt = |start: &[u32], end: &[u32]| Labeled {
            prompt: Prompt::from_tokens([start, end].concat()),
            labels: labels.to_vec(),
        };
        let (long, short) = (text(90, 0), text(7, 5));
        let requests = [
            // One alone, and several that begin alike, one of which is the
            // start of another.
            vec![prompt(&long, &[8])],
            vec![
                prompt(&long, &text(20, 1)),
                prompt(&long, &text(3, 2)),
                prompt(&long, &text(20, 1)[..9]),
                prompt(&long, &text(20, 1)),
            ],
            // Nothing in common, and what the last request left behind.
            vec![prompt(&short, &[4]), prompt(&text(9, 3), &[4])],
            vec![prompt(&long, &text(20, 1)), prompt(&long, &[5])],
        ];
        let mut held = session(&model, 2, 16);
        for asked in &requests {
            let expected = asked.iter().map(|own| {
                let mut alone = session(&model, 1, 64);
                alone.eval(own.prompt.tokens()).unwrap();
                let logits = alone.logits();
                let label = |tokens: &Vec<u32>| {
                    let scores = tokens
                        .iter()
                        .map(|&token| f64::from(logits[token as usize]));
                    scores.fold(f64::NEG_INFINITY, f64::max)
                };
                own.labels.iter().map(label).collect::<Vec<f64>>()
            });
            let expected: Vec<Vec<f64>> = expected.collect();
            for (threads, batch) in [(1, 64), (3, 7)] {
                let got = session(&model, threads, batch).decide_by_labels(asked);
                for (got, expected) in got.unwrap().iter().zip(&expected) {
                    let error = relative_error(got, expected);
                    assert!(error < 1e-3, "{arch}: error {error}");
                }
            }
            let got = held.decide_by_labels(asked).unwrap();
            assert_eq!(got.len(), expected.len());
            for (got, expected) in got.iter().zip(&expected) {
                assert!(relative_error(got, expected) < 1e-3, "{arch}");
            }
            let last = asked.last().unwrap();
            assert_eq!(held.tokens(), last.prompt.tokens());
        }
        assert!(held.decide_by_labels(&[]).unwrap().is_empty());
        for bad in [prompt(&[], &[]), prompt(&text(9000, 0), &[])] {
            assert!(held.decide_by_labels(&[bad]).is_err());
        }
        let outside = Labeled {
            labels: vec![vec![file.n_vocab as u32]],
            ..prompt(&short, &[])
        };
        assert!(held.decide_by_labels(&[outside]).is_err());
    }
}

#[test]
fn what_cannot_be_decided_is_refused() {
    // Options from a token up to another.
    let ask = |text: Range<usize>, options: &[(usize, usize)]| Asked {
        kind: QuestionKind::Noul,
        text,
        options: options.iter().map(|&(start, end)| start..end).collect(),
    };
    for blocks in [None, Some((1, 1))] {
        let model = load(blocks, TensorType::F32);
        assert!(Session::new(Arc::clone(&model), SessionConfig::default()).is_err());
        assert!(Embedder::with_pooling(Arc::clone(&model), 1, Pooling::Mean).is_err());
        let mut session = session(&model, 1, 32);
        let good = [ask(2..4, &[(5, 6), (7, 9)])];
        for (n, asked) in [
            (0, &good[..]),
            (8, &good[..]),
            (20, &[][..]),
            (20, &[ask(2..2, &[(5, 6)])][..]),
            (20, &[ask(2..4, &[(5, 5)])][..]),
            (20, &[ask(2..4, &[])][..]),
            (20, &[ask(2..21, &[(5, 6)])][..]),
            (20, &[ask(2..4, &[(usize::MAX - 1, usize::MAX)])][..]),
            (1025, &good[..]),
        ] {
            assert!(session.decide(&text(&tokens(n, 0)), asked).is_err(), "{n}");
        }
        let mut outside = tokens(20, 0);
        outside[6] = VOCAB as u32;
        let outside = text(&outside);
        assert!(session.decide(&outside, &[ask(2..4, &[(6, 7)])]).is_err());
        assert!(session.decide(&text(&tokens(20, 0)), &good).is_ok());
        // Decision 2 has one question in a prompt.
        let two = [good[0].clone(), ask(10..12, &[(13, 14)])];
        assert_eq!(
            session.decide(&text(&tokens(20, 0)), &two).is_ok(),
            blocks.is_some()
        );
    }
    let llama = crate::testing::TinyModel::new("llama", TensorType::F32).build();
    let llama = Arc::new(Model::from_bytes(llama).unwrap());
    assert!(session(&llama, 1, 32).decide(&text(&[1, 2]), &[]).is_err());
}

#[test]
fn damaged_files_do_no_harm() {
    for blocks in [None, Some((1, 1))] {
        damaged(&file(blocks, TensorType::F32).build());
    }
}

#[test]
fn files_with_faults_are_refused() {
    for blocks in [None, Some((1, 1))] {
        let bytes = file(blocks, TensorType::F32).build();
        let find = |text: &str| {
            let text = text.as_bytes();
            let mut windows = bytes.windows(text.len());
            windows.position(|window| window == text).unwrap()
        };
        let mut missing = vec!["decision.option_norm.bias", "decision.scorer_out.weight"];
        if blocks.is_some() {
            missing.extend(["dec.blk.0.cross_attn_q.bias", "dec.blk.1.attn_norm.weight"]);
            missing.extend([
                "decision.scales",
                "token_types.weight",
                "decision.scorer.bias",
            ]);
            missing.extend(["dec.blk.0.ffn_up.weight", "decision.proj_memory.weight"]);
        } else {
            missing.extend(["decision.key.weight", "decision.option_mlp.bias"]);
        }
        for name in missing {
            let mut renamed = bytes.clone();
            renamed[find(name)] = b'x';
            assert!(Model::from_bytes(renamed).is_err(), "{name}");
        }
        if blocks.is_some() {
            for (key, value) in [
                ("head_count", 0),
                ("head_count", 5),
                ("head_count", u32::MAX),
                ("routing_block_count", 2),
                ("routing_block_count", u32::MAX),
                ("block_count", 2),
                ("block_count", u32::MAX),
            ] {
                let mut changed = bytes.clone();
                let key = format!("clef.decision.{key}");
                let at = find(&key) + key.len() + 4;
                changed[at..at + 4].copy_from_slice(&u32::to_le_bytes(value));
                assert!(Model::from_bytes(changed).is_err(), "{key} {value}");
            }
        }
    }
}
