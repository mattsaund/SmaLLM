//! The heads that score every option at a token of its own.
//!
//! - Kev's is one map. What comes out at the last token of the prompt gives a
//!   query, and what comes out at the last token of each option a key.
//! - Laya's and that of D1 Omni on LFM2 have a few blocks more, which read
//!   what comes out of the model at every token. What they make of the mask
//!   token before each option is its score. They do not know where a token is,
//!   and are told what kind of question it is.

use super::{Marked, QuestionKind, add, biased, norm, normalize, rows};
use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::kernels;
use crate::model::Session;
use crate::model::config::{Config, Decision};
use crate::model::encoder::{Stack, StackShape};
use crate::model::weights::{Linear, Norm, vector, whole};

/// The head of Kev.
pub struct PointerHead {
    query: Linear,
    key: Linear,
}

impl PointerHead {
    pub(super) fn bind(file: &Gguf, d: usize) -> Result<PointerHead> {
        let both = rows(file, "cls.output.weight")?;
        if both % 2 != 0 {
            return Err(Error::format(format!(
                "a query and a key of {both} numbers together"
            )));
        }
        let map = whole(file, "cls.output", both, d)?;
        Ok(PointerHead {
            query: map.part(0, both / 2),
            key: map.part(both / 2, both / 2),
        })
    }

    /// The score of every row of `options` against the row of the question.
    pub(super) fn scores(&self, session: &Session, options: &[f32], question: &[f32]) -> Vec<f32> {
        let width = self.key.rows;
        let query = session.apply(&self.query, question);
        let keys = session.apply(&self.key, options);
        let scale = 1.0 / (width as f32).sqrt();
        let keys = keys.chunks_exact(width);
        keys.map(|key| kernels::best().dot(&query, key) * scale)
            .collect()
    }
}

/// The head of Laya and of D1 Omni on LFM2.
pub struct MarkedHead {
    /// A row for each kind of question. It joins all that the blocks read.
    kinds: Vec<f32>,
    blocks: Stack,
    norm: Norm,
    mix: Linear,
    score: Linear,
}

impl MarkedHead {
    /// Binds the head, whose blocks come after those of the model.
    pub(super) fn bind(file: &Gguf, config: &Config, decision: &Decision) -> Result<MarkedHead> {
        let (d, first) = (config.n_embd, config.n_layer);
        let shape = StackShape {
            layers: decision.blocks,
            width: d,
            n_ff: rows(file, &format!("blk.{first}.ffn_up.weight"))?,
            heads: decision.heads,
            eps: decision.eps,
            rope_base: 0.0,
        };
        Ok(MarkedHead {
            kinds: vector(file, "token_types.weight", 3 * d)?,
            blocks: Stack::head(file, first, shape)?,
            norm: norm(file, "cls.norm", d)?,
            mix: biased(file, "cls", d, d)?,
            score: biased(file, "cls.output", 1, d)?,
        })
    }

    /// The scores of the options of `asked`. `rows` are what came out of the
    /// model from place `first` of the prompt on.
    pub(super) fn scores(
        &self,
        session: &Session,
        eps: f32,
        asked: &Marked,
        first: usize,
        mut rows: Vec<f32>,
    ) -> Vec<f32> {
        let d = self.norm.gain.len();
        let kind = match asked.kind {
            QuestionKind::Choice => 0,
            QuestionKind::Score => 1,
            QuestionKind::Noul => 2,
        };
        let kind = &self.kinds[kind * d..][..d];
        rows.chunks_exact_mut(d).for_each(|row| add(row, kind));
        let read = session.read_stack(&self.blocks, &rows);
        let mut marked = Vec::with_capacity(asked.marks.len() * d);
        for &mark in &asked.marks {
            marked.extend_from_slice(&read[(mark - first) * d..][..d]);
        }
        normalize(&mut marked, &self.norm, eps);
        let mut mixed = session.apply(&self.mix, &marked);
        kernels::best().gelu_exact(&mut mixed);
        session.apply(&self.score, &mixed)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::tests::{session, states, text, tokens, whole};
    use super::*;
    use crate::model::config::DecisionFamily;
    use crate::model::forward::Sight;
    use crate::model::plain::{
        Plain, Small, VOCAB, add, attend, damaged, dot, gelu_exact, relative_error,
    };
    use crate::model::{Layout, Media, Model, Prompt};
    use crate::tensor::TensorType;

    const D: usize = 32;
    const TAPS: usize = 3;
    /// The head's blocks, and the attention heads and the networks of them.
    const BLOCKS: usize = 2;
    const HEADS: usize = 2;
    const FF: usize = 40;
    const EPS: f64 = 1e-4;
    const RMS_EPS: f64 = 1e-5;

    /// A model of this family: an LFM2 with a convolution and, unless it is
    /// `short`, a block of attention, and its head.
    fn file(family: DecisionFamily, short: bool, ty: TensorType) -> Small {
        let mut file = Small::new("lfm2", ty, 9);
        let own = if short { 1 } else { 2 };
        let added = if family.adds_blocks() { BLOCKS } else { 0 };
        for (key, value) in [
            ("context_length", 512),
            ("embedding_length", D),
            ("block_count", own + added),
            ("feed_forward_length", 48),
            ("shortconv.l_cache", TAPS),
            ("decision.block_count", added),
        ] {
            file.set(key, value);
        }
        file.set_f32("attention.layer_norm_rms_epsilon", RMS_EPS as f32);
        file.set_f32("attention.layer_norm_epsilon", EPS as f32);
        file.set_f32("rope.freq_base", 10000.0);
        let list = |own: &[i32]| [own, &[HEADS as i32; BLOCKS][..added]].concat();
        file.builder
            .i32s("lfm2.attention.head_count", &list(&[4, 4][..own]))
            .i32s("lfm2.attention.head_count_kv", &list(&[0, 2][..own]))
            .string("lfm2.decision.type", family.name())
            .bool("lfm2.attention.causal", !family.adds_blocks());
        file.scaled("token_embd.weight", VOCAB, D, 1.0);
        file.norm("token_embd_norm", D, false);
        for block in 0..own {
            let name = |part: &str| format!("blk.{block}.{part}");
            file.norm(&name("attn_norm"), D, false);
            file.norm(&name("ffn_norm"), D, false);
            for (part, rows, cols) in [("gate", 48, D), ("up", 48, D), ("down", D, 48)] {
                file.linear(&name(&format!("ffn_{part}")), rows, cols, false);
            }
            if block == 0 {
                file.linear(&name("shortconv.in_proj"), 3 * D, D, false);
                file.linear(&name("shortconv.out_proj"), D, D, false);
                let taps: Vec<f32> = (0..TAPS * D)
                    .map(|at| ((at * 7 % 19) as f32 - 9.0) / 9.0)
                    .collect();
                let dims = [TAPS as u64, D as u64];
                let conv = name("shortconv.conv.weight");
                file.builder.tensor_f32(&conv, &dims, &taps);
                continue;
            }
            for (part, rows) in [("q", D), ("k", D / 2), ("v", D / 2), ("output", D)] {
                file.linear(&name(&format!("attn_{part}")), rows, D, false);
            }
            file.norm(&name("attn_q_norm"), D / 4, false);
            file.norm(&name("attn_k_norm"), D / 4, false);
        }
        match family {
            // A query and a key.
            DecisionFamily::Kev => file.linear("cls.output", 2 * 24, D, true),
            DecisionFamily::MiniCpmOcrJev => file.linear("cls.output", 2, D, true),
            _ => {
                file.matrix("token_types.weight", 3, D);
                for block in own..own + added {
                    let name = |part: &str| format!("blk.{block}.{part}");
                    file.norm(&name("attn_norm"), D, true);
                    file.norm(&name("ffn_norm"), D, true);
                    file.linear(&name("attn_qkv"), 3 * D, D, true);
                    file.linear(&name("attn_output"), D, D, true);
                    file.linear(&name("ffn_up"), FF, D, true);
                    file.linear(&name("ffn_down"), D, FF, true);
                }
                file.norm("cls.norm", D, true);
                file.linear("cls", D, D, true);
                file.linear("cls.output", 1, D, true);
            }
        }
        file
    }

    fn load(family: DecisionFamily, short: bool, ty: TensorType) -> Arc<Model> {
        Arc::new(Model::from_bytes(file(family, short, ty).build()).unwrap())
    }

    fn doubles(rows: &[Vec<f32>]) -> Vec<Vec<f64>> {
        let row = |row: &Vec<f32>| row.iter().map(|&value| value as f64).collect();
        rows.iter().map(row).collect()
    }

    fn marked(prompt: Prompt, kind: QuestionKind, marks: &[usize]) -> Marked {
        Marked {
            prompt,
            kind,
            marks: marks.to_vec(),
        }
    }

    /// Kev's scores, computed plainly.
    fn plain_pointer(file: &Plain<'_>, hidden: &[Vec<f64>], marks: &[usize]) -> Vec<f64> {
        let map = |row: &[f64]| file.apply("cls.output", row);
        let query = map(hidden.last().unwrap());
        let half = query.len() / 2;
        let score = |&mark: &usize| {
            let key = map(&hidden[mark]);
            dot(&query[..half], &key[half..]) / (half as f64).sqrt()
        };
        marks.iter().map(score).collect()
    }

    /// The scores of a head with blocks, computed plainly from the rows that
    /// it reads.
    fn plain_marked(
        file: &Plain<'_>,
        hidden: &[Vec<f64>],
        first: usize,
        asked: &Marked,
    ) -> Vec<f64> {
        let kind = match asked.kind {
            QuestionKind::Choice => 0,
            QuestionKind::Score => 1,
            QuestionKind::Noul => 2,
        };
        let kind = file.row("token_types.weight", kind);
        let mut x = hidden[first..].to_vec();
        x.iter_mut().for_each(|row| add(row, &kind));
        let own = file.0.get_usize("lfm2.block_count").unwrap() - BLOCKS;
        for block in own..own + BLOCKS {
            let name = |part: &str| format!("blk.{block}.{part}");
            let read = |row: &Vec<f64>| {
                let h = file.layer_norm(&name("attn_norm"), row, EPS);
                file.apply(&name("attn_qkv"), &h)
            };
            let all: Vec<Vec<f64>> = x.iter().map(read).collect();
            let part = |index: usize| -> Vec<Vec<f64>> {
                let own = |row: &Vec<f64>| row[index * D..(index + 1) * D].to_vec();
                all.iter().map(own).collect()
            };
            let dim = D / HEADS;
            let scale = 1.0 / (dim as f64).sqrt();
            let taken = attend(&part(0), &part(1), &part(2), dim, scale, |_, _, _| 0.0);
            for (row, taken) in x.iter_mut().zip(&taken) {
                add(row, &file.apply(&name("attn_output"), taken));
                let h = file.layer_norm(&name("ffn_norm"), row, EPS);
                let h = file.apply(&name("ffn_up"), &h);
                let h: Vec<f64> = h.into_iter().map(|value| value.max(0.0)).collect();
                add(row, &file.apply(&name("ffn_down"), &h));
            }
        }
        let score = |&mark: &usize| {
            let row = file.layer_norm("cls.norm", &x[mark - first], EPS);
            let row = file.apply("cls", &row).into_iter();
            file.apply("cls.output", &row.map(gelu_exact).collect::<Vec<f64>>())[0]
        };
        asked.marks.iter().map(score).collect()
    }

    /// Prompts that begin alike share what they have in common, and are read
    /// as if each were alone.
    #[test]
    fn the_ends_of_options_are_compared_with_the_end_of_the_prompt() {
        let model = load(DecisionFamily::Kev, false, TensorType::F32);
        let file = Plain(model.gguf());
        let mut held = session(&model, 2, 16);
        let start = tokens(50, 0);
        let prompt = |end: &[u32], marks: &[usize]| {
            let tokens = [&start[..], end].concat();
            marked(text(&tokens), QuestionKind::Choice, marks)
        };
        let other = tokens(20, 7);
        let requests = [
            vec![prompt(&tokens(9, 3), &[52, 55, 57])],
            // The second one has a mark before the place where they part, and
            // the last one ends where another goes on.
            vec![
                prompt(&tokens(30, 1), &[60, 70]),
                prompt(&tokens(12, 2), &[20, 55, 61]),
                prompt(&tokens(30, 1)[..5], &[51, 54]),
            ],
            vec![marked(text(&other), QuestionKind::Noul, &[3, 19])],
        ];
        for asked in &requests {
            let expected = asked.iter().map(|own| {
                let hidden = states(&model, own.prompt.tokens());
                plain_pointer(&file, &hidden, &own.marks)
            });
            let expected: Vec<Vec<f64>> = expected.collect();
            for (threads, batch) in [(1, 64), (3, 7), (2, 1)] {
                let got = session(&model, threads, batch).decide_marked(asked);
                for (got, expected) in got.unwrap().iter().zip(&expected) {
                    assert!(relative_error(got, expected) < 1e-3);
                }
            }
            let got = held.decide_marked(asked).unwrap();
            for (got, expected) in got.iter().zip(&expected) {
                assert!(relative_error(got, expected) < 1e-3);
            }
            let last = asked.last().unwrap();
            assert_eq!(held.tokens(), last.prompt.tokens());
        }
    }

    #[test]
    fn blocks_of_a_head_read_what_the_model_puts_out() {
        for family in [DecisionFamily::Laya, DecisionFamily::Lfm2D1Omni] {
            let model = load(family, false, TensorType::F32);
            // The blocks of the head are none of the model's.
            assert_eq!(model.config().n_layer, 2);
            let file = Plain(model.gguf());
            let kinds = [
                QuestionKind::Choice,
                QuestionKind::Score,
                QuestionKind::Noul,
            ];
            let asked = kinds.map(|kind| marked(text(&tokens(45, 2)), kind, &[7, 20, 21, 44]));
            let hidden = doubles(&whole(&model, 1, &asked[0].prompt, Sight::All));
            for (threads, batch) in [(1, 64), (3, 7)] {
                let mut session = session(&model, threads, batch);
                let got = session.decide_marked(&asked).unwrap();
                for (got, own) in got.iter().zip(&asked) {
                    let expected = plain_marked(&file, &hidden, 0, own);
                    let error = relative_error(got, &expected);
                    assert!(error < 1e-3, "{family:?} {:?}: error {error}", own.kind);
                }
                assert!(session.tokens().is_empty());
            }
            assert_ne!(
                plain_marked(&file, &hidden, 0, &asked[0]),
                plain_marked(&file, &hidden, 0, &asked[1])
            );
        }
    }

    /// Media sees itself alone, and the head reads the text after it.
    #[test]
    fn a_head_reads_the_text_after_the_media() {
        let model = load(DecisionFamily::Lfm2D1Omni, false, TensorType::F32);
        let file = Plain(model.gguf());
        let own = tokens(40, 5);
        let rows = |tokens: &[u32]| -> Arc<Media> {
            let rows = tokens
                .iter()
                .flat_map(|&token| file.row("token_embd.weight", token as usize));
            let rows = rows.map(|value| value as f32).collect();
            Arc::new(Media::new(rows, D, Layout::Line, 7).unwrap())
        };
        let mut prompt = Prompt::default();
        prompt.push_media(rows(&own[..9]));
        prompt.push_media(rows(&own[9..14]));
        prompt.push_tokens(&own[14..]);
        let asked = marked(prompt, QuestionKind::Choice, &[14, 30]);
        // Rows that are the embeddings of tokens are worth as much as those.
        let hidden = doubles(&whole(&model, 1, &text(&own), Sight::First(14)));
        let expected = plain_marked(&file, &hidden, 14, &asked);
        let mut session = session(&model, 2, 16);
        let got = session.decide_marked(std::slice::from_ref(&asked)).unwrap();
        assert!(relative_error(&got[0], &expected) < 1e-3);
        // A mark in the media, media after text, and no marks.
        let mut inside = asked.clone();
        inside.marks[0] = 13;
        let mut late = asked.clone();
        late.prompt = text(&own[..3]);
        late.prompt.push_media(rows(&own[3..14]));
        late.prompt.push_tokens(&own[14..]);
        let none = marked(asked.prompt.clone(), QuestionKind::Choice, &[]);
        let outside = marked(asked.prompt.clone(), QuestionKind::Choice, &[40]);
        for bad in [inside, late, none, outside] {
            assert!(session.decide_marked(&[bad]).is_err());
        }
    }

    /// A convolution in the middle of its taps, against plain sums. Behind
    /// what a row sees there are zeros.
    #[test]
    fn centered_convolutions_read_both_neighbors() {
        let model = load(DecisionFamily::Lfm2D1Omni, true, TensorType::F32);
        assert_eq!(model.config().n_layer, 1);
        let file = Plain(model.gguf());
        let norm = |name: &str, row: &[f64]| file.rms_norm(name, row, RMS_EPS);
        let own = tokens(23, 1);
        let taps = file.tensor("blk.0.shortconv.conv.weight");
        for (first, sight) in [(0, Sight::All), (8, Sight::First(8)), (1, Sight::First(1))] {
            let mut x: Vec<Vec<f64>> = own
                .iter()
                .map(|&token| file.row("token_embd.weight", token as usize))
                .collect();
            let project = |row: &Vec<f64>| {
                let h = norm("blk.0.attn_norm", row);
                file.apply("blk.0.shortconv.in_proj", &h)
            };
            let all: Vec<Vec<f64>> = x.iter().map(project).collect();
            for (place, row) in x.iter_mut().enumerate() {
                let end = if place < first { first } else { own.len() };
                let channel = |at: usize| {
                    let tap = |tap: usize| {
                        let from = (place + tap).checked_sub(TAPS / 2);
                        let from = from.filter(|&from| from < end).map(|from| &all[from]);
                        from.map_or(0.0, |own| own[at] * own[2 * D + at] * taps[at * TAPS + tap])
                    };
                    (0..TAPS).map(tap).sum::<f64>() * all[place][D + at]
                };
                let mixed: Vec<f64> = (0..D).map(channel).collect();
                add(row, &file.apply("blk.0.shortconv.out_proj", &mixed));
                let h = norm("blk.0.ffn_norm", row);
                let gate = file.apply("blk.0.ffn_gate", &h);
                let up = file.apply("blk.0.ffn_up", &h);
                let gated = gate.iter().zip(up);
                let gated: Vec<f64> = gated.map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
                add(row, &file.apply("blk.0.ffn_down", &gated));
            }
            for threads in [1, 3] {
                let got = whole(&model, threads, &text(&own), sight);
                for (place, (got, row)) in got.iter().zip(&x).enumerate() {
                    let error = relative_error(got, &norm("token_embd_norm", row));
                    assert!(error < 1e-3, "{sight:?}, place {place}: error {error}");
                }
            }
        }
    }

    #[test]
    fn classes_are_scored_at_the_end_of_a_prompt() {
        let model = load(DecisionFamily::MiniCpmOcrJev, false, TensorType::F32);
        let file = Plain(model.gguf());
        let mut session = session(&model, 2, 16);
        for (n, salt) in [(30, 0), (30, 0), (9, 4)] {
            let own = tokens(n, salt);
            let expected = file.apply("cls.output", states(&model, &own).last().unwrap());
            let got = session.decide_class(&text(&own)).unwrap();
            assert_eq!(got.len(), 2);
            assert!(relative_error(&got, &expected) < 1e-3);
        }
        assert!(session.decide_class(&Prompt::default()).is_err());
        let asked = marked(text(&tokens(9, 0)), QuestionKind::Noul, &[3]);
        assert!(session.decide_marked(&[asked]).is_err());
    }

    const ALL: [DecisionFamily; 4] = [
        DecisionFamily::Kev,
        DecisionFamily::Laya,
        DecisionFamily::Lfm2D1Omni,
        DecisionFamily::MiniCpmOcrJev,
    ];

    #[test]
    fn quantized_heads_are_close_to_whole_ones() {
        let asked = [marked(
            text(&tokens(40, 1)),
            QuestionKind::Score,
            &[5, 12, 39],
        )];
        for family in &ALL[..3] {
            let scores = |ty: TensorType, batch: usize| {
                let model = load(*family, false, ty);
                session(&model, 2, batch).decide_marked(&asked).unwrap()
            };
            let one = scores(TensorType::Q8_0, 1);
            let one: Vec<f64> = one[0].iter().map(|&value| value as f64).collect();
            assert!(relative_error(&scores(TensorType::Q8_0, 64)[0], &one) < 0.1);
        }
    }

    #[test]
    fn damaged_files_do_no_harm() {
        for family in ALL {
            damaged(&file(family, false, TensorType::F32).build());
        }
    }

    #[test]
    fn heads_that_lack_a_part_are_refused() {
        for (family, missing) in [
            (DecisionFamily::Kev, &["cls.output.weight"][..]),
            (DecisionFamily::MiniCpmOcrJev, &["cls.output.weight"]),
            (
                DecisionFamily::Laya,
                &[
                    "token_types.weight",
                    "blk.2.attn_qkv.weight",
                    "blk.3.ffn_up.weight",
                    "blk.2.ffn_norm.weight",
                    "cls.norm.bias",
                    "cls.bias",
                    "cls.output.bias",
                ],
            ),
        ] {
            let bytes = file(family, false, TensorType::F32).build();
            for name in missing {
                // The length of a name comes before it.
                let mut entry = (name.len() as u64).to_le_bytes().to_vec();
                entry.extend(name.as_bytes());
                let mut windows = bytes.windows(entry.len());
                let at = windows.position(|window| window == entry).unwrap();
                let mut renamed = bytes.clone();
                renamed[at + 8] = b'!';
                assert!(Model::from_bytes(renamed).is_err(), "{family:?} {name}");
            }
        }
        // An odd number of rows is no query and key.
        let mut odd = Small::new("lfm2", TensorType::F32, 9);
        odd.linear("cls.output", 3, D, true);
        let odd = Gguf::from_bytes(odd.build()).unwrap();
        assert!(PointerHead::bind(&odd, D).is_err());
    }
}
