//! What follows the blocks of an encoder on the way to the model.
//!
//! Most encoders of images end alike: a norm of each row, a few rows side by
//! side in one (the four patches of a square, say), a norm of that, and two or three
//! maps with an activation between them. Some have such an end after blocks in the
//! middle as well (Qwen3-VL's deepstack). A graphics card that runs the blocks runs
//! their ends with them, so that the rows do not come back in between.

use std::borrow::Cow;

use super::{Activation, Pass, Vit, activate, add, in_pieces, layer_norm_rows, multiply};
use super::{rms_norm_rows, whole_rows};
use crate::error::Result;
use crate::media::Projector;
use crate::model::{Linear, RowNorm};

/// An end of an encoder.
#[derive(Default)]
pub(crate) struct End<'a> {
    /// The block whose rows it reads, as that left them. `None` for the rows that
    /// leave the encoder, which went through the norm after the last block as well.
    pub block: Option<usize>,
    /// So many of them that follow each other become their average, if it is more
    /// than one.
    pub averaged: usize,
    /// The norm of each of them.
    pub each: Option<RowNorm<'a>>,
    /// So many of them stand side by side in one.
    pub joined: usize,
    /// Whether there the first numbers of all of them come first, then the second
    /// ones, and so on (`im2col`), and not one row after the other.
    pub interleaved: bool,
    /// The norm of those.
    pub whole: Option<RowNorm<'a>>,
    /// The maps, each with the activation of what it makes.
    pub maps: Vec<(&'a Linear, Option<Activation>)>,
}

impl<'a> End<'a> {
    /// The end that most encoders have: `joined` rows side by side, and two maps with
    /// an activation between them. Norms are to be added.
    pub fn network(
        joined: usize,
        (up, activation, down): (&'a Linear, Activation, &'a Linear),
    ) -> End<'a> {
        End {
            joined,
            maps: vec![(up, Some(activation)), (down, None)],
            ..End::default()
        }
    }
}

/// A place of an order that has no row, but zeros.
pub(crate) const NO_ROW: usize = usize::MAX;

/// The order in which the rows of a grid of `across` by `down` patches stand side
/// by side in squares of `scale` by `scale` patches: the patches of a square a line
/// after another, and the squares a line after another. The grid's rows come after
/// `before` other ones. A grid that `scale` does not divide is padded with zeros, as
/// llama.cpp's pixel shuffle pads it.
pub(crate) fn squares(across: usize, down: usize, scale: usize, before: usize) -> Vec<usize> {
    let mut order =
        Vec::with_capacity(across.div_ceil(scale) * down.div_ceil(scale) * scale * scale);
    for top in (0..down).step_by(scale) {
        for left in (0..across).step_by(scale) {
            for y in top..top + scale {
                order.extend((left..left + scale).map(|x| match x < across && y < down {
                    true => before + y * across + x,
                    false => NO_ROW,
                }));
            }
        }
    }
    order
}

impl End<'_> {
    /// What it makes of `rows`, each `width` wide, as its block left them. They stand
    /// side by side in `order`, where one is given.
    fn run(
        &self,
        projector: &Projector,
        rows: Cow<'_, [f32]>,
        width: usize,
        order: Option<&[usize]>,
    ) -> Vec<f32> {
        let mut x = match order {
            Some(order) => {
                let read = gather(projector, &rows, width, order);
                // Nothing reads the others any more, and they take room.
                drop(rows);
                read
            }
            None => rows.into_owned(),
        };
        let mut cols = width * self.joined;
        if self.averaged > 1 {
            x = average(projector, &x, width, self.averaged);
        }
        normalize(projector, &mut x, width, self.each);
        if self.interleaved {
            x = interleave(projector, &x, width, self.joined);
        }
        normalize(projector, &mut x, cols, self.whole);
        let count = x.len() / cols;
        for (map, activation) in &self.maps {
            let mut out = vec![0.0f32; count * map.rows];
            multiply(projector, &x, cols, &mut [(map, &mut out)]);
            if let Some(activation) = activation {
                activate(projector, *activation, &mut out);
            }
            (x, cols) = (out, map.rows);
        }
        x
    }
}

/// The averages of every `count` rows of `x`, which are `width` wide.
fn average(projector: &Projector, x: &[f32], width: usize, count: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len() / count];
    in_pieces(projector, &mut out, width, &|index, out| {
        for row in x[index * count * width..][..count * width].chunks(width) {
            add(out, row);
        }
        let count = count as f32;
        out.iter_mut().for_each(|value| *value /= count);
    });
    out
}

/// Every `joined` rows of `x`, each `width` wide, as one that has the first number
/// of each of them first, then the second of each, and so on.
fn interleave(projector: &Projector, x: &[f32], width: usize, joined: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    let cols = width * joined;
    in_pieces(projector, &mut out, cols, &|index, out| {
        let rows = &x[index * cols..][..cols];
        for (place, row) in rows.chunks(width).enumerate() {
            for (to, &value) in out[place..].iter_mut().step_by(joined).zip(row) {
                *to = value;
            }
        }
    });
    out
}

/// The rows of `x`, each `width` wide, in an `order`.
fn gather(projector: &Projector, x: &[f32], width: usize, order: &[usize]) -> Vec<f32> {
    let mut out = vec![0.0f32; order.len() * width];
    let piece = whole_rows(width);
    in_pieces(projector, &mut out, piece, &|index, rows| {
        let order = &order[index * piece / width..];
        for (to, &row) in rows.chunks_mut(width).zip(order) {
            if row != NO_ROW {
                to.copy_from_slice(&x[row * width..][..width]);
            }
        }
    });
    out
}

/// Normalizes each row of `x`, which are `width` wide, where there is a norm. One
/// without gains adds its bias alone, as llama.cpp does.
fn normalize(projector: &Projector, x: &mut [f32], width: usize, norm: Option<RowNorm<'_>>) {
    let Some(RowNorm { norm, rms, eps }) = norm else {
        return;
    };
    match rms {
        _ if norm.gain.is_empty() => {
            if !norm.bias.is_empty() {
                x.chunks_mut(width).for_each(|row| add(row, &norm.bias));
            }
        }
        true => rms_norm_rows(projector, x, width, Some(&norm.gain), eps),
        false => {
            let input = x.to_vec();
            layer_norm_rows(projector, &input, norm, eps, x);
        }
    }
}

impl Vit {
    /// Runs all blocks over the rows `x`, and returns what each of `ends` makes of
    /// them. Those read the rows in `order`, where one is given, and all of them as
    /// they are otherwise. The taps of `pass` do not matter.
    pub fn run_to_ends(
        &self,
        projector: &Projector,
        mut x: Vec<f32>,
        pass: &Pass<'_>,
        order: Option<&[usize]>,
        ends: &[End<'_>],
    ) -> Result<Vec<Vec<f32>>> {
        let blocks = self.blocks.len();
        self.normalize_first(projector, &mut x);
        if let Some(made) = self.run_to_ends_on_card(projector, &x, pass, order, ends) {
            return Ok(made);
        }
        let mut made = vec![Vec::new(); ends.len()];
        let mut reach = |block: usize, rows: &[f32]| {
            for (end, made) in ends.iter().zip(&mut made) {
                if end.block == Some(block) {
                    *made = end.run(projector, rows.into(), self.width, order);
                }
            }
            Ok(())
        };
        let taps: Vec<usize> = ends.iter().filter_map(|end| end.block).collect();
        let pass = Pass {
            taps: &taps,
            ..pass.clone()
        };
        self.run_rest(projector, &mut x, &pass, 0..blocks, &mut reach)?;
        let ends = ends.iter().zip(&mut made);
        let mut last = ends.filter(|(end, _)| end.block.is_none()).peekable();
        while let Some((end, made)) = last.next() {
            // The last of them may have the rows themselves.
            let rows = match last.peek() {
                Some(_) => Cow::from(&x),
                None => Cow::from(std::mem::take(&mut x)),
            };
            *made = end.run(projector, rows, self.width, order);
        }
        Ok(made)
    }

    /// The same where there is one end.
    pub fn run_to_end(
        &self,
        projector: &Projector,
        x: Vec<f32>,
        pass: &Pass<'_>,
        order: Option<&[usize]>,
        end: End<'_>,
    ) -> Result<Vec<f32>> {
        let mut made = self.run_to_ends(projector, x, pass, order, &[end])?;
        Ok(made.pop().unwrap_or_default())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::gguf::testing::Builder;
    use crate::media::projector::tests::tiny_with;
    use crate::media::vision::merge_patches;
    use crate::model::Norm;
    use crate::tensor::TensorType;
    use crate::testing::{Rng, gelu_exact, random_weights};

    /// An end to test, without its weights.
    #[derive(Clone)]
    pub struct Tail {
        pub block: Option<usize>,
        pub averaged: usize,
        /// The norms of each row and of those side by side, and whether they are RMS
        /// norms.
        pub each: Option<bool>,
        whole: Option<bool>,
        pub joined: usize,
        interleaved: bool,
        /// What follows each map but the last.
        after: Vec<Option<Activation>>,
    }

    /// The same with its weights.
    pub struct Bound {
        tail: Tail,
        norms: [Norm; 2],
        maps: Vec<Linear>,
    }

    impl Tail {
        /// Two maps with an activation between them after the last block.
        fn network(joined: usize, activation: Activation) -> Tail {
            Tail {
                block: None,
                averaged: 1,
                each: None,
                whole: None,
                joined,
                interleaved: false,
                after: vec![Some(activation)],
            }
        }

        /// The widths of the rows that its maps read, and of those that the last one
        /// makes. Some are no whole groups of 32.
        fn widths(&self, width: usize) -> Vec<usize> {
            let made = [112, 76, 64];
            let read = [width * self.joined];
            let count = self.after.len() + 1;
            read.into_iter().chain(made).take(count + 1).collect()
        }

        /// Writes its weights under `name`, for blocks of `width`.
        pub fn write(
            &self,
            builder: &mut Builder,
            rng: &mut Rng,
            (name, width): (&str, usize),
            ty: TensorType,
        ) {
            for (number, pair) in self.widths(width).windows(2).enumerate() {
                let (cols, rows) = (pair[0], pair[1]);
                // Formats with blocks need whole ones of them.
                let ty = match cols % 32 {
                    0 => ty,
                    _ => TensorType::F16,
                };
                let data = random_weights(rng, ty, rows * cols, 2.0 / (cols as f32).sqrt());
                let dims = [cols as u64, rows as u64];
                builder.weights(&format!("{name}.{number}.weight"), &dims, ty, data);
                let bias = rng.floats(rows, -0.3, 0.3);
                builder.tensor_f32(&format!("{name}.{number}.bias"), &[rows as u64], &bias);
            }
        }

        pub fn bind(self, projector: &Projector, name: &str, width: usize) -> Bound {
            let maps = self.widths(width);
            let maps = maps.windows(2).enumerate().map(|(number, pair)| {
                let name = format!("{name}.{number}");
                projector.linear(&name, pair[1], pair[0]).unwrap()
            });
            let maps = maps.collect();
            let mut rng = Rng(7);
            let mut norm = |rms: Option<bool>, width: usize| Norm {
                gain: rng.floats(width, 0.5, 1.5),
                bias: match rms {
                    Some(false) => rng.floats(width, -0.3, 0.3),
                    _ => Vec::new(),
                },
            };
            let norms = [
                norm(self.each, width),
                norm(self.whole, width * self.joined),
            ];
            Bound {
                tail: self,
                norms,
                maps,
            }
        }
    }

    impl Bound {
        pub fn end(&self) -> End<'_> {
            let tail = &self.tail;
            let norm = |rms: Option<bool>, norm| {
                rms.map(|rms| RowNorm {
                    norm,
                    rms,
                    eps: 1e-5,
                })
            };
            let after = tail.after.iter().copied().chain([None]);
            End {
                block: tail.block,
                averaged: tail.averaged,
                each: norm(tail.each, &self.norms[0]),
                joined: tail.joined,
                interleaved: tail.interleaved,
                whole: norm(tail.whole, &self.norms[1]),
                maps: self.maps.iter().zip(after).collect(),
            }
        }

        /// What it makes of `rows`, by the definition of each step.
        fn plain(&self, projector: &Projector, rows: &[Vec<f64>]) -> Vec<f64> {
            let tail = &self.tail;
            let normed = |row: Vec<f64>, rms: Option<bool>, norm: &Norm| -> Vec<f64> {
                let Some(rms) = rms else {
                    return row;
                };
                let count = row.len() as f64;
                let mean = match rms {
                    true => 0.0,
                    false => row.iter().sum::<f64>() / count,
                };
                let spread = row.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / count;
                let scale = 1.0 / (spread + f64::from(1e-5f32)).sqrt();
                let one = |(index, x): (usize, f64)| {
                    let bias = norm.bias.get(index).copied().unwrap_or(0.0);
                    (x - mean) * scale * f64::from(norm.gain[index]) + f64::from(bias)
                };
                row.into_iter().enumerate().map(one).collect()
            };
            let averaged = rows.chunks(tail.averaged).map(|rows| {
                let sum = |index: usize| rows.iter().map(|row| row[index]).sum::<f64>();
                let row = (0..rows[0].len()).map(|index| sum(index) / rows.len() as f64);
                normed(row.collect(), tail.each, &self.norms[0])
            });
            let averaged: Vec<Vec<f64>> = averaged.collect();
            let mut out = Vec::new();
            for rows in averaged.chunks(tail.joined) {
                let mut x: Vec<f64> = match tail.interleaved {
                    false => rows.concat(),
                    true => {
                        let columns = 0..rows[0].len();
                        let column = |index: usize| rows.iter().map(move |row| row[index]);
                        columns.flat_map(column).collect()
                    }
                };
                x = normed(x, tail.whole, &self.norms[1]);
                for (number, map) in self.maps.iter().enumerate() {
                    let bias = map.bias.as_ref().unwrap();
                    let mut weights = vec![0.0f32; map.matrix.cols];
                    let product = (0..map.rows).map(|row| {
                        map.matrix
                            .read(projector.gguf().mapping(), row, &mut weights);
                        let terms = weights.iter().zip(&x).map(|(w, x)| f64::from(*w) * x);
                        terms.sum::<f64>() + f64::from(bias[row])
                    });
                    let product: Vec<f64> = product.collect();
                    let activation = tail.after.get(number).copied().flatten();
                    let activated = product.into_iter().map(|x| match activation {
                        None => x,
                        Some(Activation::Gelu) => {
                            let inner = x + 0.044715 * x.powi(3);
                            0.5 * x * (1.0 + (std::f64::consts::FRAC_2_PI.sqrt() * inner).tanh())
                        }
                        Some(Activation::GeluErf) => gelu_exact(x),
                        Some(Activation::ReluSquared) => x.max(0.0).powi(2),
                        Some(other) => unreachable!("{other:?} is not among the ends"),
                    });
                    x = activated.collect();
                }
                out.extend(x);
            }
            out
        }
    }

    /// The ends that the encoders have.
    pub fn tails() -> Vec<(&'static str, Vec<Tail>)> {
        let network = Tail::network;
        let (gelu, exact) = (Activation::Gelu, Activation::GeluErf);
        let (layer, rms) = (Some(false), Some(true));
        let deep = |block: usize| Tail {
            block: Some(block),
            whole: layer,
            ..network(4, gelu)
        };
        let sound = Tail {
            averaged: 2,
            each: layer,
            ..network(4, exact)
        };
        vec![
            (
                "InternVL",
                vec![Tail {
                    whole: layer,
                    ..network(4, gelu)
                }],
            ),
            (
                "the last block's rows with and without its norm",
                vec![deep(0), deep(2), network(4, exact)],
            ),
            (
                "Qwen3-VL",
                vec![
                    deep(0),
                    deep(1),
                    Tail {
                        each: layer,
                        ..network(4, gelu)
                    },
                ],
            ),
            (
                "Pixtral",
                vec![Tail {
                    each: rms,
                    interleaved: true,
                    after: vec![None, Some(gelu)],
                    ..network(4, gelu)
                }],
            ),
            ("Voxtral", vec![sound.clone()]),
            (
                "Qwen2-Audio",
                vec![Tail {
                    joined: 1,
                    after: Vec::new(),
                    ..sound
                }],
            ),
            (
                "SigLIP 2, norms of each row and of nine",
                vec![Tail {
                    each: layer,
                    whole: layer,
                    ..network(9, exact)
                }],
            ),
            (
                "Nemotron",
                vec![Tail {
                    whole: rms,
                    ..network(4, Activation::ReluSquared)
                }],
            ),
            (
                "Llama 4",
                vec![Tail {
                    after: vec![Some(gelu), Some(gelu)],
                    ..network(4, gelu)
                }],
            ),
            ("Phi-4", vec![network(1, exact)]),
        ]
    }

    #[test]
    fn squares_are_those_of_a_merge() {
        let projector = tiny_with(3, |_| {});
        let width = 5;
        for (across, down, scale) in [(6, 4, 2), (5, 3, 2), (7, 7, 3), (4, 2, 1)] {
            let mut rng = Rng((across * down) as u64);
            let x = rng.floats((across * down + 1) * width, -1.0, 1.0);
            let order = squares(across, down, scale, 1);
            let merged = merge_patches(&x[width..], width, across, down, scale);
            assert!(gather(&projector, &x, width, &order) == merged);
        }
    }

    /// Every step of an end does what it says, and the rows that no end reads make no
    /// difference.
    #[test]
    fn an_end_is_what_its_steps_say() {
        let (width, count) = (32, 72);
        for (name, tails) in tails() {
            let projector = tiny_with(3, |builder| {
                let mut rng = Rng(3);
                for (number, tail) in tails.iter().enumerate() {
                    let name = format!("end{number}");
                    tail.write(builder, &mut rng, (&name, width), TensorType::F32);
                }
            });
            let x = Rng(5).floats((count + 3) * width, -2.0, 2.0);
            let order: Vec<usize> = (3..count + 3).rev().collect();
            let rows = |order: &mut dyn Iterator<Item = usize>| -> Vec<Vec<f64>> {
                let row = |row: usize| x[row * width..][..width].iter().map(|&x| f64::from(x));
                order.map(|index| row(index).collect()).collect()
            };
            for (number, tail) in tails.into_iter().enumerate() {
                let bound = tail.bind(&projector, &format!("end{number}"), width);
                let got = bound
                    .end()
                    .run(&projector, (&x).into(), width, Some(&order));
                let want = bound.plain(&projector, &rows(&mut order.iter().copied()));
                assert_eq!(got.len(), want.len(), "{name}");
                let most = want.iter().fold(0.0f64, |most, x| most.max(x.abs()));
                for (got, want) in got.iter().zip(&want) {
                    let off = (f64::from(*got) - want).abs();
                    assert!(off < 2e-5 * most, "{name}: {got} for {want} of {most}");
                }
                // Without an order all rows are read as they are.
                let all = Cow::from(&x[..count * width]);
                let got = bound.end().run(&projector, all, width, None);
                let want = bound.plain(&projector, &rows(&mut (0..count)));
                let near = |(got, want): (&f32, &f64)| (f64::from(*got) - want).abs() < 2e-5 * most;
                assert!(got.iter().zip(&want).all(near), "{name}, without an order");
            }
        }
    }
}
