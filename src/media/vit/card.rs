//! The blocks of an encoder on a graphics card.
//!
//! `model/device/blocks.rs` runs them there. This is what decides whether it
//! can: which card, and whether these blocks have parts that only the CPU
//! knows. They are loaded when the first image comes, since a model may never
//! see one.

use std::ops::Range;
use std::sync::MutexGuard;

use super::{
    Activation, Block, Clamp, DOWN, End, Extras, GATE, K, Network, Norms, OUT, Pass, Q, UP, V, Vit,
};
use crate::error::Result;
use crate::gpu::DeviceChoice;
use crate::media::Projector;
use crate::model::{
    self, BlockWeights, BlocksPass, BlocksShape, DeviceBlocks, EndWeights, Given, Limits, Norm,
    RowNorm, Scaled, Stages, Turns,
};

/// Rows from which a card runs the blocks. The way to it and back takes longer
/// than fewer rows do on the CPU.
pub(in crate::media) const CARD_FROM: usize = 16;

/// The blocks of an encoder on a graphics card.
#[derive(Default)]
pub(in crate::media) enum Card {
    /// No image came yet.
    #[default]
    Untried,
    /// No card runs them.
    None,
    Runs(Box<DeviceBlocks>),
}

impl Vit {
    /// Runs blocks `range` on a graphics card, if one is asked for and can run
    /// them. Returns the block from which on the CPU has to.
    pub(super) fn run_on_card(
        &self,
        projector: &Projector,
        x: &mut [f32],
        pass: &Pass<'_>,
        range: Range<usize>,
        tap: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<usize> {
        let count = x.len() / self.width;
        let Some((mut card, seen)) = self.card_for(projector, pass, count, &[]) else {
            return Ok(range.start);
        };
        let Card::Runs(blocks) = &mut *card else {
            return Ok(range.start);
        };
        let pass = BlocksPass {
            blocks: range,
            angles: pass.rope.unwrap_or_default(),
            sees: &|row| seen.get(row).cloned().unwrap_or(0..count),
            taps: pass.taps,
        };
        let next = blocks.run(x, &pass, tap);
        if blocks.has_failed() {
            *card = Card::None;
        }
        next
    }

    /// Runs all blocks and the `ends` after them on a graphics card. `None` where the
    /// CPU has to do some of it, or all: then nothing has been done.
    pub(super) fn run_to_ends_on_card(
        &self,
        projector: &Projector,
        x: &[f32],
        pass: &Pass<'_>,
        order: Option<&[usize]>,
        ends: &[End<'_>],
    ) -> Option<Vec<Vec<f32>>> {
        let count = x.len() / self.width;
        let (mut card, seen) = self.card_for(projector, pass, count, ends)?;
        let Card::Runs(blocks) = &mut *card else {
            return None;
        };
        // The order of all rows: those that no end reads come last. Windows are of
        // rows that follow each other, so they allow no other order.
        let order = match order {
            Some(order) => {
                let mut read = vec![false; count];
                for &row in order {
                    *read.get_mut(row)? = true;
                }
                let others = (0..count).filter(|&row| !read[row]);
                let all: Vec<usize> = order.iter().copied().chain(others).collect();
                if all.len() != count || !seen.is_empty() {
                    return None;
                }
                Some((all, order.len()))
            }
            None => None,
        };
        let joined = order.as_ref().map_or(count, |(_, joined)| *joined);
        let whole = |end: &End<'_>| joined > 0 && joined % (end.averaged.max(1) * end.joined) == 0;
        if !blocks.has_ends(ends.len()) || !ends.iter().all(whole) {
            return None;
        }
        let pass = BlocksPass {
            blocks: 0..self.blocks.len(),
            angles: pass.rope.unwrap_or_default(),
            sees: &|row| seen.get(row).cloned().unwrap_or(0..count),
            taps: &[],
        };
        let order = order.as_ref().map(|(all, _)| &all[..]);
        let with = (projector.pool(), projector.kernels());
        let made = blocks.run_to_ends(Given::Rows(x), &pass, (order, joined), with);
        if blocks.has_failed() {
            *card = Card::None;
        }
        made
    }

    /// The blocks on a graphics card, if one is asked for and can run them in this
    /// pass over `count` rows, with the rows that each row sees in the blocks that do
    /// not see all of them. They are loaded with `ends` when the first pass comes.
    fn card_for(
        &self,
        projector: &Projector,
        pass: &Pass<'_>,
        count: usize,
        ends: &[End<'_>],
    ) -> Option<(MutexGuard<'_, Card>, Vec<Range<usize>>)> {
        if matches!(projector.device().0, DeviceChoice::Cpu) || count < CARD_FROM {
            return None;
        }
        let turns = self.on_card(pass, count)?;
        // The blocks that see only a part of the rows, and what each row sees
        // there: its window, or the rows near it.
        let blocks = 0..self.blocks.len();
        let (windowed, seen): (Vec<bool>, Vec<Range<usize>>) = match (pass.windows, pass.band) {
            (Some((windows, whole)), _) if whole.contains(&false) => {
                let mut seen: Vec<Range<usize>> = (0..count).map(|row| row..row + 1).collect();
                for window in windows {
                    seen[window.clone()].fill(window.clone());
                }
                (blocks.map(|index| !whole[index]).collect(), seen)
            }
            (_, Some(((before, after), banded))) => {
                let near = |row: usize| {
                    let end = row.saturating_add(after).saturating_add(1);
                    row.saturating_sub(before)..end.min(count)
                };
                let banded = blocks.map(|index| banded[index]).collect();
                (banded, (0..count).map(near).collect())
            }
            _ => (vec![false; blocks.len()], Vec::new()),
        };
        // After a panic elsewhere the blocks are still the same ones.
        let mut card = self.card.lock().unwrap_or_else(|card| card.into_inner());
        if matches!(*card, Card::Untried) {
            let how = (turns.clone(), windowed.clone());
            *card = match self.load(projector, how, count, ends) {
                Ok(Some(blocks)) => {
                    projector.runs_on(&blocks.info().name);
                    Card::Runs(Box::new(blocks))
                }
                // The CPU can always run them.
                _ => Card::None,
            };
        }
        match &*card {
            Card::Runs(blocks) if blocks.takes(&turns, &windowed) => Some((card, seen)),
            _ => None,
        }
    }

    /// How the heads turn in a pass over `count` rows that a graphics card can
    /// run. `None` where these blocks or the pass have parts that only the CPU
    /// knows: experts, biases on scores, and norms elsewhere than before attention
    /// and the network.
    fn on_card(&self, pass: &Pass<'_>, count: usize) -> Option<Turns> {
        let head_dim = self.head_dim;
        let all_heads = self.heads * head_dim;
        let kv_heads = self.kv_heads * head_dim;
        // The shaders know RMS norms without biases there.
        let plain = |norm: &Option<Norm>, widths: [usize; 2]| match norm {
            Some(norm) => self.rms && norm.bias.is_empty() && widths.contains(&norm.gain.len()),
            None => true,
        };
        let block_runs = |block: &Block| {
            let (extras, w) = (&block.extras, self.width);
            let gated = matches!(&block.network, Network::Dense { gate: Some(_), .. });
            let dense = matches!(&block.network, Network::Dense { .. });
            dense
                && (gated || self.swiglu_clamp.is_none())
                && plain(&extras.q_norm, [head_dim, all_heads])
                && plain(&extras.k_norm, [head_dim, kv_heads])
                && plain(&extras.attn_post_norm, [w, w])
                && plain(&extras.ffn_post_norm, [w, w])
                && (extras.ls1.is_none() || extras.attn_post_norm.is_none())
                && (extras.ls2.is_none() || extras.ffn_post_norm.is_none())
                && extras.ls_out.is_none()
                && extras.first_bias.is_none()
                && limits_of(extras, gated).is_ok()
        };
        let runs = self.norms == Norms::Inputs
            && head_dim % 2 == 0
            && pass.bias.is_none()
            && !pass.rope_split
            && !(pass.windows.is_some() && pass.band.is_some())
            && self.blocks.iter().all(block_runs);
        let turns = match pass.rope {
            None => Turns::None,
            Some(_) if pass.rope_pairs => Turns::Neighbors,
            Some(_) => Turns::Halves {
                span: pass.rope_span.clone().unwrap_or(0..head_dim),
                parts: pass.rope_parts.max(1),
            },
        };
        let given = pass.rope.map_or(0, <[f32]>::len);
        (runs && given == count * turns.count(head_dim)).then_some(turns)
    }

    /// Whether a card runs the blocks.
    #[cfg(test)]
    fn is_on_card(&self) -> bool {
        matches!(*self.card.lock().unwrap(), Card::Runs(_))
    }

    /// Loads the blocks onto a graphics card that has room for them and for
    /// images of `count` rows.
    fn load(
        &self,
        projector: &Projector,
        how: (Turns, Vec<bool>),
        count: usize,
        ends: &[End<'_>],
    ) -> Result<Option<DeviceBlocks>> {
        let activation = match (self.activation, self.swiglu_clamp) {
            (Activation::Silu, Some(limit)) => model::Activation::SiluClamped {
                gate: limit,
                up: limit,
            },
            (activation, _) => of_model(activation),
        };
        let shape = BlocksShape {
            width: self.width,
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            layer_norm: !self.rms,
            eps: self.eps,
            value_norm: self.value_norm,
            score_scale: self.score_scale(),
            alibi: 0.0,
            norms_stay: false,
            activation,
            sines: None,
        };
        fn after<'a>(norm: &'a Option<Norm>, gains: &'a Option<Vec<f32>>) -> Option<Scaled<'a>> {
            let norm = norm.as_ref().map(|norm| Scaled::Norm(&norm.gain));
            norm.or(gains.as_deref().map(Scaled::Gains))
        }
        fn gains(norm: &Option<Norm>) -> Option<&[f32]> {
            norm.as_ref().map(|norm| norm.gain.as_slice())
        }
        let weights = self.blocks.iter().filter_map(|block| {
            let Network::Dense { up, gate, down } = &block.network else {
                return None;
            };
            let extras = &block.extras;
            Some(BlockWeights {
                norms: [Some(&block.norm1), Some(&block.norm2)],
                q: &block.q,
                k: &block.k,
                v: &block.v,
                out: &block.out,
                qk_gains: [gains(&extras.q_norm), gains(&extras.k_norm)],
                up,
                gate: gate.as_ref(),
                down,
                after: [
                    after(&extras.attn_post_norm, &extras.ls1),
                    after(&extras.ffn_post_norm, &extras.ls2),
                ],
                limits: limits_of(extras, gate.is_some()).unwrap_or_default(),
                conformer: None,
            })
        });
        let weights: Vec<BlockWeights<'_>> = weights.collect();
        let ends = self.ends_on_card(ends).unwrap_or_default();
        let (file, device) = (projector.gguf(), projector.device());
        let opened = &mut projector.opened();
        let stages = Stages {
            ends: &ends,
            ..Stages::blocks(&weights)
        };
        DeviceBlocks::open(file, opened, device, &shape, stages, how, count)
    }

    /// The ends as a card takes them. `None` if it cannot run one of them. The norm
    /// after the last block is that of each row which the ends after it read.
    fn ends_on_card<'a>(&'a self, ends: &[End<'a>]) -> Option<Vec<EndWeights<'a>>> {
        let blocks = self.blocks.len();
        let weights = ends.iter().map(|end| {
            let after = self.post_norm.as_ref().map(|norm| RowNorm {
                norm,
                rms: self.rms,
                eps: self.eps,
            });
            let each = match after.filter(|_| end.block.is_none()) {
                // That norm comes before an average, and the end's own after it.
                Some(_) if end.each.is_some() || end.averaged > 1 => return None,
                Some(after) => Some(after),
                None => end.each,
            };
            let maps = end.maps.iter();
            let maps = maps.map(|(map, after)| (*map, after.map(of_model)));
            let end = EndWeights {
                block: end.block.unwrap_or(blocks - 1),
                averaged: end.averaged,
                each,
                joined: end.joined,
                interleaved: end.interleaved,
                whole: end.whole,
                maps: maps.collect(),
            };
            end.runs(self.width, blocks).then_some(end)
        });
        let weights: Vec<EndWeights<'_>> = weights.collect::<Option<_>>()?;
        // One that writes over the rows it reads has them to itself.
        let last = weights.iter().filter(|end| end.block + 1 == blocks);
        let alone = last.count() == 1 || !weights.iter().any(EndWeights::writes);
        alone.then_some(weights)
    }
}

/// An activation as the models have it.
fn of_model(activation: Activation) -> model::Activation {
    match activation {
        Activation::Silu => model::Activation::Silu,
        Activation::Gelu => model::Activation::Gelu,
        Activation::GeluQuick => model::Activation::GeluQuick,
        Activation::GeluErf => model::Activation::GeluExact,
        Activation::Relu => model::Activation::Relu,
        Activation::ReluSquared => model::Activation::ReluSquared,
    }
}

/// The clamps of a block's maps as the shaders take them, if it has any. An error
/// where maps that read the same rows clamp them to different limits. No encoder
/// is known to.
fn limits_of(extras: &Extras, gated: bool) -> std::result::Result<Option<Limits>, ()> {
    if extras.clamps.iter().all(Option::is_none) {
        return Ok(None);
    }
    let [q, k, v, out, up, gate, down] =
        [Q, K, V, OUT, UP, GATE, DOWN].map(|map| extras.clamps[map].unwrap_or(Clamp::NONE));
    let alike = q.input == k.input && q.input == v.input && (!gated || up.input == gate.input);
    if !alike {
        return Err(());
    }
    Ok(Some(Limits {
        heads: q.input,
        q: q.output,
        k: k.output,
        v: v.output,
        attended: out.input,
        out: out.output,
        network: up.input,
        up: up.output,
        gate: gate.output,
        act: down.input,
        down: down.output,
    }))
}

#[cfg(test)]
mod tests {
    use super::super::ends::squares;
    use super::super::ends::tests::{Bound, Tail, tails};
    use super::*;
    use crate::gguf::testing::Builder;
    use crate::gpu::{self, DeviceInfo};
    use crate::media::projector::tests::tiny_with;
    use crate::tensor::TensorType;
    use crate::testing::{Rng, random_weights};

    /// Blocks of the encoders here.
    const BLOCKS: usize = 3;

    /// Which rows a row sees in the first and the last block. In the second one
    /// it sees all of them.
    #[derive(Clone, Copy)]
    enum Sees {
        All,
        /// Those of its window of so many.
        Window(usize),
        /// So many before it and after it.
        Near(usize, usize),
    }

    /// What the encoders to test differ in.
    #[derive(Clone)]
    struct Form {
        name: &'static str,
        ty: TensorType,
        width: usize,
        /// Heads of the queries, and of the keys and values, and their width.
        heads: (usize, usize, usize),
        n_ff: usize,
        activation: Activation,
        rms: bool,
        gated: bool,
        biased: bool,
        /// The other vectors of a block, with their lengths.
        vectors: Vec<(&'static str, usize)>,
        turns: Turns,
        sees: Sees,
        value_norm: bool,
        score_scale: Option<f32>,
        clamp: Option<f32>,
        /// Whether what the maps read and make is clamped.
        limits: bool,
        /// Whether a norm follows the last block.
        post_norm: bool,
    }

    impl Form {
        /// A SigLIP encoder with another name.
        fn siglip(name: &'static str) -> Form {
            Form {
                name,
                ty: TensorType::F16,
                width: 64,
                heads: (4, 4, 16),
                n_ff: 128,
                activation: Activation::Gelu,
                rms: false,
                gated: false,
                biased: true,
                vectors: Vec::new(),
                turns: Turns::None,
                sees: Sees::All,
                value_norm: false,
                score_scale: None,
                clamp: None,
                limits: false,
                post_norm: false,
            }
        }

        /// One with RMS norms, a gated network of SiLU and a rope.
        fn qwen(name: &'static str) -> Form {
            Form {
                activation: Activation::Silu,
                rms: true,
                gated: true,
                turns: halves(0..16, 1),
                ..Form::siglip(name)
            }
        }

        /// The encoder, in a file with that of [`tiny_with`], whose own blocks
        /// have other names.
        fn build(&self) -> (Projector, Vit) {
            self.build_with(&[])
        }

        /// The same with the weights of `tails`, each under `a.end` and its number.
        fn build_with(&self, tails: &[Tail]) -> (Projector, Vit) {
            let mut rng = Rng(17);
            let (heads, kv_heads, head_dim) = self.heads;
            let (inner, kv_inner) = (heads * head_dim, kv_heads * head_dim);
            let (width, n_ff) = (self.width, self.n_ff);
            let write = |builder: &mut Builder| {
                builder.u32("clip.audio.attention.head_count_kv", kv_heads as u32);
                builder.u32("clip.audio.attention.head_dim", head_dim as u32);
                for block in 0..BLOCKS {
                    let name = |part: &str| format!("a.blk.{block}.{part}");
                    let mut maps = vec![
                        ("attn_q", width, inner),
                        ("attn_k", width, kv_inner),
                        ("attn_v", width, kv_inner),
                        ("attn_out", inner, width),
                        ("ffn_up", width, n_ff),
                        ("ffn_down", n_ff, width),
                    ];
                    if self.gated {
                        maps.push(("ffn_gate", width, n_ff));
                    }
                    // Random weights of these formats are 5 and 18 times as
                    // large as those of Q8_0, since their scales are random
                    // as well.
                    let factor = match self.ty {
                        TensorType::Q4K => 0.125,
                        TensorType::Q6K => 0.03,
                        _ => 1.0,
                    };
                    for (map, cols, rows) in maps {
                        let magnitude = factor * 2.0 / (cols as f32).sqrt();
                        let data = random_weights(&mut rng, self.ty, rows * cols, magnitude);
                        let dims = [cols as u64, rows as u64];
                        builder.weights(&name(&format!("{map}.weight")), &dims, self.ty, data);
                        if self.biased {
                            let bias = rng.floats(rows, -0.3, 0.3);
                            let name = name(&format!("{map}.bias"));
                            builder.tensor_f32(&name, &[rows as u64], &bias);
                        }
                    }
                    let mut vectors = self.vectors.clone();
                    vectors.extend([("ln1.weight", width), ("ln2.weight", width)]);
                    if !self.rms {
                        vectors.extend([("ln1.bias", width), ("ln2.bias", width)]);
                    }
                    for (vector, len) in vectors {
                        let values = rng.floats(len, 0.5, 1.5);
                        builder.tensor_f32(&name(vector), &[len as u64], &values);
                    }
                }
                for (number, tail) in tails.iter().enumerate() {
                    let name = format!("a.end{number}");
                    tail.write(builder, &mut rng, (&name, width), self.ty);
                }
            };
            let projector = tiny_with(2, write);
            let activation = self.activation;
            let bound = Vit::bind_in(
                &projector, "a", BLOCKS, width, n_ff, heads, 1e-5, activation,
            );
            let mut bound = bound.unwrap();
            if self.limits {
                bound.blocks.iter_mut().for_each(|block| {
                    block.extras.clamps = clamps(self.gated);
                });
            }
            let post_norm = self.post_norm.then(|| Norm {
                gain: rng.floats(width, 0.5, 1.5),
                bias: match self.rms {
                    true => Vec::new(),
                    false => rng.floats(width, -0.3, 0.3),
                },
            });
            let vit = Vit {
                post_norm,
                rms: self.rms,
                value_norm: self.value_norm,
                score_scale: self.score_scale,
                swiglu_clamp: self.clamp,
                ..bound
            };
            (projector, vit)
        }
    }

    /// Clamps that each change some of the numbers: of the query, key, value,
    /// output, up, gate and down maps.
    fn clamps(gated: bool) -> [Option<Clamp>; 7] {
        let of = |input: f32, output: f32| {
            Some(Clamp {
                input: (-input, input),
                output: (-output, 0.75 * output),
            })
        };
        let gate = of(1.25, 1.5).filter(|_| gated);
        let maps = [of(1.5, 2.0), of(1.5, 1.75), of(1.5, 1.5), of(0.75, 1.0)];
        let [q, k, v, out] = maps;
        [q, k, v, out, of(1.25, 2.0), gate, of(1.0, 1.75)]
    }

    fn halves(span: Range<usize>, parts: usize) -> Turns {
        Turns::Halves { span, parts }
    }

    /// The encoders that a card runs.
    fn forms() -> Vec<Form> {
        let norms = |head_dim: usize, width: usize| {
            vec![
                ("attn_q_norm.weight", head_dim),
                ("attn_k_norm.weight", head_dim),
                ("attn_post_norm.weight", width),
                ("ffn_post_norm.weight", width),
            ]
        };
        let mut forms = vec![
            Form::siglip("SigLIP"),
            Form {
                width: 144,
                heads: (2, 2, 72),
                n_ff: 300,
                ..Form::siglip("SigLIP, heads of 72")
            },
            Form {
                activation: Activation::GeluQuick,
                ..Form::siglip("CLIP")
            },
            Form {
                activation: Activation::Relu,
                heads: (2, 2, 32),
                ..Form::siglip("ReLU")
            },
            Form {
                activation: Activation::GeluErf,
                vectors: vec![("ls1.weight", 64), ("ls2.weight", 64)],
                ..Form::siglip("InternVL")
            },
            Form {
                width: 144,
                heads: (2, 2, 72),
                turns: halves(0..72, 1),
                ..Form::siglip("Qwen3-VL")
            },
            Form {
                sees: Sees::Window(16),
                ..Form::qwen("Qwen2.5-VL")
            },
            Form {
                biased: false,
                turns: Turns::Neighbors,
                ..Form::qwen("Pixtral")
            },
            Form {
                biased: false,
                vectors: norms(16, 64),
                turns: halves(0..16, 2),
                value_norm: true,
                score_scale: Some(0.5),
                activation: Activation::GeluQuick,
                limits: true,
                ..Form::qwen("Gemma 4")
            },
            Form {
                limits: true,
                ..Form::siglip("SigLIP with limits")
            },
            Form {
                turns: halves(4..12, 2),
                ..Form::siglip("MiniMax-M3")
            },
            Form {
                heads: (4, 2, 24),
                turns: halves(0..24, 1),
                vectors: vec![("attn_q_norm.weight", 96), ("attn_k_norm.weight", 48)],
                ..Form::qwen("two heads for a key")
            },
            Form {
                clamp: Some(0.4),
                ..Form::qwen("GLM-5.3-Flash")
            },
            Form {
                sees: Sees::Near(9, 0),
                turns: halves(0..16, 1),
                ..Form::siglip("Fish Realtime")
            },
            Form {
                sees: Sees::Near(5, 7),
                ..Form::qwen("MiMo-V2.5")
            },
        ];
        // The formats of weights, those of 256 at a time with wider rows.
        for (ty, width) in [
            (TensorType::F32, 64),
            (TensorType::BF16, 64),
            (TensorType::Q8_0, 64),
            (TensorType::Q4_0, 64),
            (TensorType::Q4K, 256),
            (TensorType::Q6K, 256),
        ] {
            let heads = (4, 4, width / 4);
            forms.push(Form {
                ty,
                width,
                heads,
                n_ff: 256,
                turns: halves(0..width / 4, 2),
                ..Form::qwen("another format")
            });
        }
        forms
    }

    /// Rows of an image, and the angles of a rope for each.
    fn image(form: &Form, count: usize) -> (Vec<f32>, Vec<f32>) {
        let mut rng = Rng(count as u64);
        let turning = form.turns.count(form.heads.2);
        let angles = rng.floats(count * turning / 2, -3.0, 3.0);
        let angles = angles.iter().flat_map(|angle| [angle.cos(), angle.sin()]);
        (
            rng.floats(count * form.width, -1.0, 1.0),
            angles.collect::<Vec<f32>>(),
        )
    }

    /// Runs `with` with the pass of an encoder over `count` rows.
    fn pass_over<T>(
        form: &Form,
        count: usize,
        rope: &[f32],
        with: impl FnOnce(&Pass<'_>) -> T,
    ) -> T {
        let in_part = [true, false, true];
        let whole = in_part.map(|part| !part);
        let windows: Vec<Range<usize>> = match form.sees {
            Sees::Window(size) => (0..count)
                .step_by(size)
                .map(|start| start..(start + size).min(count))
                .collect(),
            _ => Vec::new(),
        };
        let (span, parts) = match &form.turns {
            Turns::Halves { span, parts } => (Some(span.clone()), *parts),
            _ => (None, 1),
        };
        with(&Pass {
            rope: (form.turns != Turns::None).then_some(rope),
            rope_parts: parts,
            rope_span: span,
            rope_pairs: form.turns == Turns::Neighbors,
            windows: match form.sees {
                Sees::Window(_) => Some((&windows, &whole)),
                _ => None,
            },
            band: match form.sees {
                Sees::Near(before, after) => Some(((before, after), &in_part)),
                _ => None,
            },
            taps: &[0],
            ..Pass::default()
        })
    }

    /// The greatest difference, by the greatest number.
    fn difference(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let most = |values: &mut dyn Iterator<Item = f32>| {
            values.fold(0.0f32, |most, value| match value.is_nan() {
                true => f32::INFINITY,
                false => most.max(value.abs()),
            })
        };
        let off = most(&mut a.iter().zip(b).map(|(a, b)| a - b));
        off / most(&mut a.iter().copied())
    }

    /// A card computes with halves of floats in places.
    const NEAR: f32 = 0.01;

    #[test]
    #[ignore = "needs a GPU"]
    fn a_card_computes_what_the_cpu_does() {
        let Some(info) = gpu::test_device(0) else {
            return;
        };
        for form in forms() {
            let (projector, vit) = form.build();
            let projector = projector.run_on(DeviceChoice::Devices(vec![info.clone()]), 0);
            // A larger image than the first one needs more room, and a small one
            // takes a part of it.
            for count in [70, 300, 20] {
                let what = format!("{} in {:?}, {count} rows", form.name, form.ty);
                let (start, rope) = image(&form, count);
                let mut runs = Vec::new();
                for on_card in [false, true] {
                    let mut x = start.clone();
                    let mut tapped = Vec::new();
                    let mut tap = |block: usize, rows: &[f32]| {
                        tapped.push((block, rows.to_vec()));
                        Ok(())
                    };
                    pass_over(&form, count, &rope, |pass| match on_card {
                        true => {
                            let run = vit.run_on_card(&projector, &mut x, pass, 0..3, &mut tap);
                            assert_eq!(run.unwrap(), BLOCKS, "{what}: not on the card");
                        }
                        false => {
                            let run = vit.run_blocks(&projector, &mut x, pass, 0..3, &mut tap);
                            run.unwrap();
                        }
                    });
                    runs.push((x, tapped));
                }
                let [(cpu, cpu_tapped), (card, card_tapped)] = &runs[..] else {
                    unreachable!("two runs");
                };
                let off = difference(cpu, card);
                assert_eq!((cpu_tapped.len(), card_tapped.len()), (1, 1), "{what}");
                assert_eq!(cpu_tapped[0].0, card_tapped[0].0);
                let tap = difference(&cpu_tapped[0].1, &card_tapped[0].1);
                println!("{what}: {off:.6}, after a block {tap:.6}");
                assert!(off < NEAR && tap < NEAR, "{what}: {off}, {tap}");
                assert!(difference(&start, cpu) > 0.1, "{what}: nothing was done");
            }
        }
    }

    /// What follows the blocks of each encoder runs on the card with them: after the
    /// last one and after ones in the middle, for rows in another order than that of
    /// the blocks, and with rows that no end reads.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_card_runs_the_ends_too() {
        let Some(info) = gpu::test_device(0) else {
            return;
        };
        let forms = [
            Form::siglip("SigLIP"),
            Form {
                ty: TensorType::Q8_0,
                ..Form::qwen("Qwen")
            },
            Form {
                sees: Sees::Window(24),
                ..Form::qwen("Qwen with windows")
            },
        ];
        for (number, (name, tails)) in tails().into_iter().enumerate() {
            // The encoder's own norm after the last block, where the end there does
            // not begin with something else.
            let begins = |tail: &Tail| tail.each.is_some() || tail.averaged > 1;
            let mut last = tails.iter().filter(|tail| tail.block.is_none());
            let form = &Form {
                post_norm: !last.any(begins),
                ..forms[number % 3].clone()
            };
            let bind = |on_card: bool| {
                let (projector, vit) = form.build_with(&tails);
                let choice = match on_card {
                    true => DeviceChoice::Devices(vec![info.clone()]),
                    false => DeviceChoice::Cpu,
                };
                let projector = projector.run_on(choice, 0);
                let bound = tails.iter().cloned().enumerate().map(|(number, tail)| {
                    let name = format!("a.end{number}");
                    tail.bind(&projector, &name, form.width)
                });
                let bound: Vec<Bound> = bound.collect();
                (projector, vit, bound)
            };
            let (cpu, card) = (bind(false), bind(true));
            let scale = (1..4).find(|scale| scale * scale == tails[0].joined);
            let scale = scale.expect("a square");
            // Rows in windows, and pairs of rows, are read in the order they have.
            let in_order = matches!(form.sees, Sees::Window(_)) || tails[0].averaged > 1;
            for (across, down) in [(12, 6), (24, 12), (6, 12)] {
                let before = if in_order { 0 } else { 3 };
                let count = before + across * down;
                let order = (!in_order).then(|| squares(across, down, scale, before));
                let what = format!("{name} after {}, {count} rows", form.name);
                let (x, rope) = image(form, count);
                let order = order.as_deref();
                let run = |(projector, vit, bound): &(Projector, Vit, Vec<Bound>)| {
                    let ends: Vec<End<'_>> = bound.iter().map(Bound::end).collect();
                    pass_over(form, count, &rope, |pass| match vit.is_on_card() {
                        true => vit.run_to_ends_on_card(projector, &x, pass, order, &ends),
                        false => {
                            let made = vit.run_to_ends(projector, x.clone(), pass, order, &ends);
                            Some(made.unwrap())
                        }
                    })
                };
                let want = run(&cpu).unwrap();
                // The first image loads the blocks.
                run(&card);
                assert!(card.1.is_on_card() && !cpu.1.is_on_card(), "{what}");
                let got = run(&card).expect("the card runs the ends");
                assert_eq!((got.len(), want.len()), (tails.len(), tails.len()));
                for (got, want) in got.iter().zip(&want) {
                    let off = difference(want, got);
                    println!("{what}: {off:.6}");
                    assert!(off < NEAR, "{what}: {off}");
                }
            }
            // A square with a place that no patch fills is left to the CPU.
            if scale > 1 && !in_order {
                let order = squares(7, 5, scale, 0);
                let (x, rope) = image(form, 35);
                let (projector, vit, bound) = &card;
                let ends: Vec<End<'_>> = bound.iter().map(Bound::end).collect();
                let order = Some(&order[..]);
                let made = pass_over(form, 35, &rope, |pass| {
                    let on_card = vit.run_to_ends_on_card(projector, &x, pass, order, &ends);
                    assert!(on_card.is_none(), "{name}: zeros on the card");
                    vit.run_to_ends(projector, x.clone(), pass, order, &ends)
                });
                let (projector, vit, bound) = &cpu;
                let ends: Vec<End<'_>> = bound.iter().map(Bound::end).collect();
                let want = pass_over(form, 35, &rope, |pass| {
                    vit.run_to_ends(projector, x.clone(), pass, order, &ends)
                });
                for (got, want) in made.unwrap().iter().zip(&want.unwrap()) {
                    assert!(difference(want, got) < NEAR, "{name}, with zeros");
                }
            }
        }
    }

    /// The norm after the last block is for the rows that leave the encoder, and not for
    /// an end of that block.
    #[test]
    fn an_end_of_the_last_block_reads_its_rows_as_they_are() {
        let form = Form::siglip("SigLIP");
        let (_, tails) = tails().pop().expect("the ends to test");
        let (projector, mut vit) = form.build_with(&tails);
        let bound = tails[0].clone().bind(&projector, "a.end0", form.width);
        let (x, _) = image(&form, 30);
        let run = |vit: &Vit, end: End<'_>| {
            let pass = Pass::default();
            vit.run_to_end(&projector, x.clone(), &pass, None, end)
                .unwrap()
        };
        let plain = run(&vit, bound.end());
        let post_norm = norm(form.width, form.width);
        vit.post_norm = Some(norm(form.width, form.width));
        let of_block = |each, whole| End {
            block: Some(BLOCKS - 1),
            each,
            whole,
            ..bound.end()
        };
        let after = RowNorm {
            norm: &post_norm,
            rms: false,
            eps: vit.eps,
        };
        assert!(run(&vit, of_block(None, None)) == plain);
        let normed = run(&vit, bound.end());
        assert!(normed != plain && normed == run(&vit, of_block(Some(after), None)));

        // A card writes the results of the first of two norms over the rows. So no other
        // end may read them.
        let twice = || End {
            whole: Some(after),
            ..bound.end()
        };
        let takes = |ends: &[End<'_>]| vit.ends_on_card(ends).is_some();
        assert!(takes(&[twice()]) && takes(&[of_block(None, None), bound.end()]));
        assert!(!takes(&[of_block(None, None), twice()]));
    }

    /// A device without matrix units, as many older ones are, leaves all blocks to the
    /// CPU.
    #[test]
    #[ignore = "needs a GPU"]
    fn encoders_want_matrix_units() {
        let Some(info) = gpu::test_device(0) else {
            return;
        };
        let units = gpu::open(&info).unwrap().multiplies_matrices();
        let form = Form::siglip("SigLIP");
        let (projector, vit) = form.build();
        let projector = projector.run_on(DeviceChoice::Devices(vec![info]), 0);
        let (start, rope) = image(&form, 70);
        let mut x = start.clone();
        let next = pass_over(&form, 70, &rope, |pass| {
            vit.run_on_card(&projector, &mut x, pass, 0..BLOCKS, &mut |_, _| Ok(()))
        });
        assert_eq!(next.unwrap(), if units { BLOCKS } else { 0 });
        assert_eq!((vit.is_on_card(), x != start), (units, units));
    }

    /// Large products go to the card and back, by several maps at once, whatever
    /// their weights are stored as. Each map goes there once.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_card_multiplies_single_maps() {
        let Some(info) = gpu::test_device(0) else {
            return;
        };
        let units = gpu::open(&info).unwrap().multiplies_matrices();
        let (cols, sizes) = (256, [90, 300]);
        for ty in [
            TensorType::F32,
            TensorType::F16,
            TensorType::BF16,
            TensorType::Q8_0,
            TensorType::Q4_0,
            TensorType::Q6K,
        ] {
            let write = |builder: &mut Builder| {
                let mut rng = Rng(23);
                for (name, rows) in ["a.one.weight", "a.two.weight"].into_iter().zip(sizes) {
                    let data = random_weights(&mut rng, ty, rows * cols, 0.1);
                    builder.weights(name, &[cols as u64, rows as u64], ty, data);
                }
                let bias = rng.floats(sizes[1], -0.3, 0.3);
                builder.tensor_f32("a.two.bias", &[sizes[1] as u64], &bias);
            };
            let on_cpu = tiny_with(2, write);
            let device = DeviceChoice::Devices(vec![info.clone()]);
            let on_card = tiny_with(2, write).run_on(device, 0);
            for count in [70, 300, 20] {
                let x = Rng(count as u64).floats(count * cols, -1.0, 1.0);
                let products = |projector: &Projector| {
                    let [one, two] = sizes;
                    let one_map = projector.linear("a.one", one, cols).unwrap();
                    let two_map = projector.linear("a.two", two, cols).unwrap();
                    let (mut first, mut second) = (vec![0.0; count * one], vec![0.0; count * two]);
                    let targets = &mut [(&one_map, &mut first[..]), (&two_map, &mut second[..])];
                    super::super::multiply(projector, &x, cols, targets);
                    [first, second]
                };
                let (cpu, card) = (products(&on_cpu), products(&on_card));
                for (cpu, card) in cpu.iter().zip(&card) {
                    let off = difference(cpu, card);
                    println!("{ty:?}, {count} rows: {off:.6}");
                    assert!(off < 0.002, "{ty:?}, {count} rows: {off}");
                }
            }
            assert_eq!(on_card.maps_on_card(), units.then_some(2), "{ty:?}");
            assert_eq!(on_cpu.maps_on_card(), None);
        }
    }

    /// Some blocks at a time are the same as all of them, and so is a run with the
    /// norms around them.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_card_may_run_some_of_the_blocks() {
        let Some(info) = gpu::test_device(0) else {
            return;
        };
        let form = Form::qwen("Qwen");
        let (projector, mut vit) = form.build();
        vit.pre_norm = Some(projector.norm("a.blk.0.ln1", form.width).unwrap());
        vit.post_norm = Some(projector.norm("a.blk.0.ln2", form.width).unwrap());
        let (start, rope) = image(&form, 100);
        // In parts that end before the blocks `ends`.
        let run = |projector: &Projector, ends: &[usize]| {
            let (mut x, mut from) = (start.clone(), 0);
            for &end in ends {
                pass_over(&form, 100, &rope, |pass| {
                    let pass = Pass {
                        rope: pass.rope,
                        blocks: Some(from..end),
                        ..Pass::default()
                    };
                    vit.run(projector, &mut x, &pass, |_, _| Ok(())).unwrap();
                });
                from = end;
            }
            x
        };
        let cpu = run(&projector, &[3]);
        assert_eq!(cpu, run(&projector, &[1, 3]));
        let projector = projector.run_on(DeviceChoice::Devices(vec![info]), 0);
        for ends in [&[3][..], &[1, 3], &[2, 3]] {
            let card = run(&projector, ends);
            assert!(vit.is_on_card());
            let off = difference(&cpu, &card);
            assert!(off < NEAR, "{ends:?}: {off}");
        }
    }

    /// Whether a card takes a form is known without one.
    #[test]
    fn a_card_takes_what_its_shaders_know() {
        let takes = |form: &Form, change: &dyn Fn(&mut Vit), other: &dyn Fn(&mut Pass<'_>)| {
            let (_, mut vit) = form.build();
            change(&mut vit);
            let (_, rope) = image(form, 20);
            pass_over(form, 20, &rope, |pass| {
                let mut pass = Pass {
                    rope: pass.rope,
                    windows: pass.windows,
                    taps: pass.taps,
                    rope_parts: pass.rope_parts,
                    rope_span: pass.rope_span.clone(),
                    rope_pairs: pass.rope_pairs,
                    band: pass.band,
                    ..Pass::default()
                };
                other(&mut pass);
                vit.on_card(&pass, 20)
            })
        };
        let (same, plain) = (|_: &mut Vit| {}, |_: &mut Pass<'_>| {});
        for form in forms() {
            assert_eq!(takes(&form, &same, &plain), Some(form.turns.clone()));
        }
        let form = Form::qwen("Qwen");
        let extras =
            |change: fn(&mut Extras)| move |vit: &mut Vit| change(&mut vit.blocks[1].extras);
        let refused: [&dyn Fn(&mut Vit); 7] = [
            &|vit| vit.norms = Norms::Outputs,
            &extras(|extras| extras.ls_out = Some(vec![1.0; 64])),
            &extras(|extras| extras.first_bias = Some(vec![1.0; 4])),
            // Scales and a norm at once, and norms of other widths or with biases.
            &extras(|extras| {
                extras.ls1 = Some(vec![1.0; 64]);
                extras.attn_post_norm = Some(norm(64, 0));
            }),
            &extras(|extras| extras.q_norm = Some(norm(32, 0))),
            &extras(|extras| extras.q_norm = Some(norm(16, 16))),
            // Other limits for what the keys are made of than for the queries.
            &extras(|extras| extras.clamps[K] = clamps(true)[OUT]),
        ];
        for (number, change) in refused.iter().enumerate() {
            assert_eq!(takes(&form, change, &plain), None, "change {number}");
        }
        assert_eq!(takes(&form, &same, &|pass| pass.rope_split = true), None);
        let bias: super::super::Bias<'_> = &|_, _, _, _| {};
        assert_eq!(takes(&form, &same, &|pass| pass.bias = Some(bias)), None);
        // Norms of heads are RMS norms there.
        let form = Form::siglip("SigLIP");
        let change = extras(|extras| extras.q_norm = Some(norm(16, 0)));
        assert_eq!(takes(&form, &change, &plain), None);
    }

    fn norm(gains: usize, biases: usize) -> Norm {
        Norm {
            gain: vec![1.0; gains],
            bias: vec![0.0; biases],
        }
    }

    /// Without a card, and with one that has no room, the CPU does it all.
    #[test]
    fn the_cpu_runs_what_no_card_does() {
        let form = Form::siglip("SigLIP");
        let (projector, vit) = form.build();
        let (start, _) = image(&form, 40);
        let run = |projector: &Projector| {
            let mut x = start.clone();
            vit.run(projector, &mut x, &Pass::default(), |_, _| Ok(()))
                .unwrap();
            x
        };
        let cpu = run(&projector);
        let none = DeviceInfo {
            backend: "none",
            index: 99,
            name: "no card".to_string(),
            kind: gpu::DeviceKind::Card,
            memory: 0,
            available: 0,
        };
        let projector = projector.run_on(DeviceChoice::Devices(vec![none]), 0);
        assert_eq!(cpu, run(&projector));
        assert!(!vit.is_on_card());
    }
}
