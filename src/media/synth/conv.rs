//! Convolutions over time, as Chatterbox's synthesizer and its encoders of
//! speakers run them: rows of channels, one row a step of time.
//!
//! A convolution of `taps` taps from `inputs` channels to `outputs` is the
//! matrix the file keeps, `outputs` rows of `inputs * taps` weights, the
//! taps of an input channel side by side (PyTorch's `[out, in, taps]`). For
//! each step of time, the inputs its taps reach are gathered into a row in
//! that order, and the rows meet the matrix in the matrix multiply of
//! `gemm.rs`, in floats whatever the weights are. llama.cpp's `conv_1d`
//! rounds the gathered inputs to 16 bits, even for a kernel of 32-bit
//! floats, where PyTorch keeps them as floats. This follows PyTorch.
//!
//! A transposed convolution, which makes `stride` steps of each, is the
//! other way around: each step of time meets a matrix of `taps * outputs`
//! rows of `inputs` weights, and the rows it makes are added where each
//! tap lands. The file keeps that matrix the other way, so it is turned
//! once, when it is bound.

use super::super::{Projector, gemm, vit};
use crate::error::{Error, Result};
use crate::gguf::Mapping;
use crate::model::{Linear, Matrix};
use crate::tensor::TensorType;

/// The floats a piece of gathered rows takes at most: 16 MiB. Pieces this
/// size keep many units of work for every thread of the multiply.
const PIECE_FLOATS: usize = 4 << 20;

/// How a convolution walks over time: the steps between outputs, between
/// taps, and the zeros put before and after the rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Walk {
    pub stride: usize,
    pub dilation: usize,
    pub left: usize,
    pub right: usize,
}

impl Walk {
    /// One step at a time, with `left` and `right` zeros around the rows.
    pub(crate) fn padded(left: usize, right: usize) -> Walk {
        Walk {
            stride: 1,
            dilation: 1,
            left,
            right,
        }
    }

    /// The padding of PyTorch's `padding=(taps - 1) / 2 * dilation`, which
    /// keeps as many rows as there were for an odd kernel.
    pub(crate) fn same(taps: usize, dilation: usize) -> Walk {
        let pad = (taps - 1) / 2 * dilation;
        Walk {
            stride: 1,
            dilation,
            left: pad,
            right: pad,
        }
    }

    /// A causal convolution: all the padding before, so that no output
    /// reads a step after its own.
    pub(crate) fn causal(taps: usize) -> Walk {
        Walk::padded(taps - 1, 0)
    }
}

/// A convolution of the file over time.
pub(crate) struct Conv {
    /// `outputs` rows of `inputs * taps`, with the bias where there is one.
    weights: Linear,
    inputs: usize,
    taps: usize,
}

impl Conv {
    /// Binds the convolution `{name}.weight`, of `inputs` channels to
    /// `outputs`, with the bias `{name}.bias` where the file has one. The
    /// file keeps the kernel as `[taps, inputs, outputs]`, innermost first,
    /// or as a matrix `[inputs, outputs]` for a kernel of one tap.
    pub(crate) fn bind(
        projector: &Projector,
        name: &str,
        inputs: usize,
        outputs: usize,
    ) -> Result<Conv> {
        let full = format!("{name}.weight");
        let tensor = projector
            .gguf()
            .tensor(&full)
            .ok_or_else(|| Error::format(format!("missing tensor: {full}")))?;
        let taps = match tensor.shape() {
            Some([i, o, 1]) if i == inputs && o == outputs => 1,
            Some([taps, i, o]) if i == inputs && o == outputs && taps > 0 => taps,
            _ => {
                return Err(Error::format(format!(
                    "tensor {full} has shape {:?}, not a convolution of {inputs} channels to \
                     {outputs}",
                    tensor.dims
                )));
            }
        };
        let mut weights = vit::matrix_of(projector, &full, outputs)?;
        weights.bias =
            crate::model::optional_vector(projector.gguf(), &format!("{name}.bias"), outputs)?;
        Ok(Conv {
            weights,
            inputs,
            taps,
        })
    }

    /// The channels it makes.
    pub(crate) fn outputs(&self) -> usize {
        self.weights.rows
    }

    /// The taps of its kernel.
    pub(crate) fn taps(&self) -> usize {
        self.taps
    }

    /// The rows it makes of `rows` rows, walking as `walk` says. Zero where
    /// the kernel does not fit.
    pub(crate) fn rows_of(&self, rows: usize, walk: Walk) -> usize {
        let reach = walk.dilation * (self.taps - 1) + 1;
        let padded = rows + walk.left + walk.right;
        match padded >= reach {
            true => (padded - reach) / walk.stride.max(1) + 1,
            false => 0,
        }
    }

    /// The convolution of `x`, rows of [`inputs`](Self::inputs) channels,
    /// walking as `walk` says: rows of [`outputs`](Self::outputs).
    pub(crate) fn apply(&self, projector: &Projector, x: &[f32], walk: Walk) -> Vec<f32> {
        let (inputs, taps) = (self.inputs, self.taps);
        let rows = x.len() / inputs;
        let count = self.rows_of(rows, walk);
        let outputs = self.outputs();
        let mut out = vec![0.0; count * outputs];
        if count == 0 {
            return out;
        }
        // A kernel of one tap over every row is a matrix multiply.
        if taps == 1 && walk.stride == 1 && walk.left == 0 && walk.right == 0 {
            vit::multiply(projector, x, inputs, &mut [(&self.weights, &mut out)]);
            return out;
        }
        let cols = inputs * taps;
        let piece = (PIECE_FLOATS / cols).max(1);
        let mut gathered = vec![0.0f32; piece.min(count) * cols];
        for (index, out) in out.chunks_mut(piece * outputs).enumerate() {
            let first = index * piece;
            let len = out.len() / outputs;
            let gathered = &mut gathered[..len * cols];
            gather(x, inputs, taps, walk, first, gathered);
            vit::multiply(projector, gathered, cols, &mut [(&self.weights, out)]);
        }
        out
    }
}

/// The inputs that the taps of outputs `first..` reach, a row of `inputs *
/// taps` for each, the taps of a channel side by side as the kernel keeps
/// them. Zero where a tap falls in the padding.
fn gather(x: &[f32], inputs: usize, taps: usize, walk: Walk, first: usize, gathered: &mut [f32]) {
    let rows = x.len() / inputs;
    let cols = inputs * taps;
    for (at, row) in gathered.chunks_exact_mut(cols).enumerate() {
        let start = (first + at) * walk.stride;
        for tap in 0..taps {
            let from = (start + tap * walk.dilation).checked_sub(walk.left);
            let source = from.filter(|&from| from < rows);
            let lanes = row[tap..].iter_mut().step_by(taps);
            match source {
                Some(from) => {
                    let values = &x[from * inputs..(from + 1) * inputs];
                    lanes.zip(values).for_each(|(lane, &value)| *lane = value);
                }
                None => lanes.for_each(|lane| *lane = 0.0),
            }
        }
    }
}

/// A transposed convolution of the file over time, PyTorch's
/// `ConvTranspose1d`: each row makes `stride` rows, its taps added from
/// `stride` rows apart, and `padding` rows cut from each end.
pub(crate) struct ConvTranspose {
    /// The kernel turned: a row of `inputs` weights for each tap and output
    /// channel, tap after tap.
    map: Mapping,
    weights: Linear,
    bias: Vec<f32>,
    inputs: usize,
    outputs: usize,
    taps: usize,
    stride: usize,
    padding: usize,
}

impl ConvTranspose {
    /// Binds `{name}.weight` and `{name}.bias`, of `inputs` channels to
    /// `outputs`, which the file keeps as `[taps, outputs, inputs]`,
    /// innermost first (PyTorch's `[in, out, taps]`).
    pub(crate) fn bind(
        projector: &Projector,
        name: &str,
        inputs: usize,
        outputs: usize,
        stride: usize,
        padding: usize,
    ) -> Result<ConvTranspose> {
        let full = format!("{name}.weight");
        let tensor = projector
            .gguf()
            .tensor(&full)
            .ok_or_else(|| Error::format(format!("missing tensor: {full}")))?;
        let taps = match tensor.shape() {
            Some([taps, o, i]) if o == outputs && i == inputs && taps > 0 => taps,
            _ => {
                return Err(Error::format(format!(
                    "tensor {full} has shape {:?}, not a transposed convolution of {inputs} \
                     channels to {outputs}",
                    tensor.dims
                )));
            }
        };
        if stride == 0 || 2 * padding >= taps + stride {
            return Err(Error::format(format!(
                "{full} cannot walk by {stride} cutting {padding}"
            )));
        }
        let stored = projector.vector(&full, taps * outputs * inputs)?;
        // Half floats stay half floats, which loses nothing. Others are
        // kept as floats.
        let half = tensor.ty == Some(TensorType::F16);
        let ty = if half {
            TensorType::F16
        } else {
            TensorType::F32
        };
        let width = if half { 2 } else { 4 };
        let mut bytes = vec![0u8; taps * outputs * inputs * width];
        for input in 0..inputs {
            for output in 0..outputs {
                for tap in 0..taps {
                    let value = stored[(input * outputs + output) * taps + tap];
                    let at = ((tap * outputs + output) * inputs + input) * width;
                    match half {
                        true => bytes[at..at + 2]
                            .copy_from_slice(&crate::tensor::f16::f32_to_f16(value).to_le_bytes()),
                        false => bytes[at..at + 4].copy_from_slice(&value.to_le_bytes()),
                    }
                }
            }
        }
        let weights = Linear {
            matrix: Matrix {
                ty,
                rows: taps * outputs,
                cols: inputs,
                offset: 0,
                row_bytes: inputs * width,
                scales: None,
                fold: None,
            },
            first_row: 0,
            rows: taps * outputs,
            bias: None,
        };
        Ok(ConvTranspose {
            map: Mapping::from_vec(bytes),
            weights,
            bias: projector.vector(&format!("{name}.bias"), outputs)?,
            inputs,
            outputs,
            taps,
            stride,
            padding,
        })
    }

    /// The channels it makes.
    pub(crate) fn outputs(&self) -> usize {
        self.outputs
    }

    /// The transposed convolution of `x`, rows of `inputs` channels: `(rows
    /// - 1) * stride + taps - 2 * padding` rows of `outputs`.
    pub(crate) fn apply(&self, projector: &Projector, x: &[f32]) -> Vec<f32> {
        let (inputs, outputs, taps) = (self.inputs, self.outputs, self.taps);
        let rows = x.len() / inputs;
        if rows == 0 {
            return Vec::new();
        }
        let full = (rows - 1) * self.stride + taps;
        let count = full - 2 * self.padding;
        let mut out: Vec<f32> = (0..count).flat_map(|_| self.bias.iter().copied()).collect();
        let made = taps * outputs;
        let piece = (PIECE_FLOATS / made).max(1);
        let mut y = vec![0.0f32; piece.min(rows) * made];
        for (index, x) in x.chunks(piece * inputs).enumerate() {
            let len = x.len() / inputs;
            let y = &mut y[..len * made];
            gemm::multiply(projector, &self.map, x, inputs, &self.weights, y);
            for (at, made) in y.chunks_exact(made).enumerate() {
                let start = (index * piece + at) * self.stride;
                for (tap, values) in made.chunks_exact(outputs).enumerate() {
                    let Some(to) = (start + tap)
                        .checked_sub(self.padding)
                        .filter(|&to| to < count)
                    else {
                        continue;
                    };
                    let target = &mut out[to * outputs..(to + 1) * outputs];
                    target.iter_mut().zip(values).for_each(|(o, v)| *o += v);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::testing::Rng;

    /// A file of a convolution `c` of 3 taps from 4 channels to 5, and a
    /// transposed one `t` of 5 taps from 4 channels to 3, with random
    /// weights, in floats and in half floats.
    fn file(half: bool) -> (Projector, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut rng = Rng(9);
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        builder.bool("clip.has_gen_audio_encoder", true);
        builder.string("clip.gen.audio.projector_type", "chatterbox");
        let round = |values: Vec<f32>| -> Vec<f32> {
            match half {
                true => values
                    .into_iter()
                    .map(|v| crate::tensor::f16::f16_to_f32(crate::tensor::f16::f32_to_f16(v)))
                    .collect(),
                false => values,
            }
        };
        let c = round(rng.floats(3 * 4 * 5, -1.0, 1.0));
        let t = round(rng.floats(5 * 3 * 4, -1.0, 1.0));
        let (c_bias, t_bias) = (rng.floats(5, -0.5, 0.5), rng.floats(3, -0.5, 0.5));
        let mut put = |name: &str, dims: &[u64], values: &[f32]| match half {
            true => {
                let bytes = values
                    .iter()
                    .flat_map(|&v| crate::tensor::f16::f32_to_f16(v).to_le_bytes())
                    .collect();
                builder.tensor(name, dims, TensorType::F16 as u32, bytes);
            }
            false => {
                builder.tensor_f32(name, dims, values);
            }
        };
        put("c.weight", &[3, 4, 5], &c);
        put("t.weight", &[5, 3, 4], &t);
        builder.tensor_f32("c.bias", &[5], &c_bias);
        builder.tensor_f32("t.bias", &[3], &t_bias);
        let projector =
            Projector::from_gguf(Gguf::from_bytes(builder.build()).unwrap(), 2).unwrap();
        (projector, c, c_bias, t, t_bias)
    }

    #[test]
    fn convolutions_follow_pytorch() {
        let mut rng = Rng(4);
        for half in [false, true] {
            let (projector, c, c_bias, t, t_bias) = file(half);
            let conv = Conv::bind(&projector, "c", 4, 5).unwrap();
            assert_eq!((conv.outputs(), conv.taps()), (5, 3));
            for rows in [1, 2, 7, 30] {
                let x = rng.floats(rows * 4, -1.0, 1.0);
                for walk in [
                    Walk::same(3, 1),
                    Walk::same(3, 2),
                    Walk::causal(3),
                    Walk::padded(0, 3),
                    Walk {
                        stride: 2,
                        dilation: 1,
                        left: 1,
                        right: 1,
                    },
                    Walk {
                        stride: 3,
                        dilation: 2,
                        left: 0,
                        right: 2,
                    },
                ] {
                    let got = conv.apply(&projector, &x, walk);
                    let count = conv.rows_of(rows, walk);
                    assert_eq!(got.len(), count * 5, "{rows} {walk:?}");
                    for o in 0..count {
                        for oc in 0..5 {
                            let mut want = f64::from(c_bias[oc]);
                            for ic in 0..4 {
                                for k in 0..3 {
                                    let at = (o * walk.stride + k * walk.dilation) as isize
                                        - walk.left as isize;
                                    if at >= 0 && (at as usize) < rows {
                                        want += f64::from(c[(oc * 4 + ic) * 3 + k])
                                            * f64::from(x[at as usize * 4 + ic]);
                                    }
                                }
                            }
                            let got = f64::from(got[o * 5 + oc]);
                            assert!((got - want).abs() < 1e-5, "{rows} {walk:?}: {got} {want}");
                        }
                    }
                }
            }
            let up = ConvTranspose::bind(&projector, "t", 4, 3, 2, 1).unwrap();
            assert_eq!(up.outputs(), 3);
            for rows in [1, 4, 9] {
                let x = rng.floats(rows * 4, -1.0, 1.0);
                let got = up.apply(&projector, &x);
                let count = (rows - 1) * 2 + 5 - 2;
                assert_eq!(got.len(), count * 3);
                // Every tap of every row, before the ends are cut.
                let mut full = vec![0.0f64; ((rows - 1) * 2 + 5) * 3];
                for r in 0..rows {
                    for k in 0..5 {
                        for oc in 0..3 {
                            for ic in 0..4 {
                                full[(r * 2 + k) * 3 + oc] +=
                                    f64::from(t[(ic * 3 + oc) * 5 + k]) * f64::from(x[r * 4 + ic]);
                            }
                        }
                    }
                }
                for o in 0..count {
                    for oc in 0..3 {
                        let want = full[(o + 1) * 3 + oc] + f64::from(t_bias[oc]);
                        let got = f64::from(got[o * 3 + oc]);
                        assert!((got - want).abs() < 1e-5, "{rows}: {got} {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn shapes_that_are_no_convolution_are_refused() {
        let (projector, ..) = file(false);
        assert!(Conv::bind(&projector, "c", 5, 4).is_err());
        assert!(Conv::bind(&projector, "missing", 4, 5).is_err());
        assert!(ConvTranspose::bind(&projector, "t", 3, 4, 2, 1).is_err());
        assert!(ConvTranspose::bind(&projector, "t", 4, 3, 2, 4).is_err());
        let conv = Conv::bind(&projector, "c", 4, 5).unwrap();
        // Too few rows for the kernel makes none.
        assert_eq!(conv.rows_of(2, Walk::padded(0, 0)), 0);
        assert!(
            conv.apply(&projector, &[0.0; 8], Walk::padded(0, 0))
                .is_empty()
        );
    }
}
