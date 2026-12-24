//! The layers that the decoders of sound in VAEs and codecs are made of: the
//! SnakeBeta activation, convolutions over time and transposed ones.
//! VoxCPM2's AudioVAE, YuE2's VAE and MiniMax Music 3's DAC stack them.
//!
//! A signal is rows in time order, a row a step and a float a channel. A
//! convolution of `k` taps `d` rows apart makes each output row of the
//! channels of the rows around it. A causal one reads only the rows before,
//! and carries the last of them from one piece of a signal to the next, so
//! that a long signal decoded a piece at a time is the signal decoded at
//! once. A centered one reads as many rows after a row as before it, with
//! zeros past the ends.
//!
//! The weights are as PyTorch keeps them, with the weight norms applied by
//! llama.cpp's converter: a convolution's `[outputs][inputs][taps]` and a
//! transposed one's `[inputs][outputs][taps]`. A dense convolution gathers
//! the taps of each input channel side by side, as its weights hold them,
//! and multiplies them as rows by the map. A transposed one is a map of its
//! own, laid out when it is bound ([`UpConv`]).

use super::super::gemm;
use super::super::vit;
use super::super::{Projector, SharedOut};
use crate::error::{Error, Result};
use crate::gguf::{Mapping, TensorInfo};
use crate::model::{Linear, Matrix};
use crate::tensor::TensorType;

/// The floats of the taps gathered at once for a dense convolution: rows
/// of the taps of every input, as many as fit in sixteen megabytes.
const GATHERED: usize = 1 << 22;

/// Rows of `x` below which a matrix of floats meets them in the engine's
/// multiply, as [`vit::multiply`] decides for the file's own maps.
const GEMM_FROM: usize = 16;

/// The SnakeBeta activation, `x + beta * sin(alpha * x)^2`, a pair of
/// numbers a channel. Snake's `1 / alpha` and SnakeBeta's `1 / exp(beta)`
/// are folded into `beta` by llama.cpp's converter, and `exp(alpha)` into
/// `alpha`.
pub(super) struct Snake {
    alpha: Vec<f32>,
    beta: Vec<f32>,
}

impl Snake {
    /// Binds `{name}.alpha` and `{name}.beta`, `channels` floats each.
    pub fn bind(projector: &Projector, name: &str, channels: usize) -> Result<Snake> {
        Ok(Snake {
            alpha: projector.vector(&format!("{name}.alpha"), channels)?,
            beta: projector.vector(&format!("{name}.beta"), channels)?,
        })
    }

    /// Applies it to every row of `x`, in place, on the projector's threads.
    /// It computes as ggml does, in floats and in the same order: the
    /// product, its sine, squared, times beta, plus `x`.
    pub fn apply(&self, projector: &Projector, x: &mut [f32]) {
        let channels = self.alpha.len();
        let rows = x.len() / channels;
        let shared = SharedOut(x.as_mut_ptr());
        projector.pool().ranges(rows, 64, &|range| {
            // SAFETY: each range of rows is written by one thread, inside `x`.
            let rows = unsafe { shared.slice(range.start * channels, range.len() * channels) };
            for row in rows.chunks_exact_mut(channels) {
                for ((value, alpha), beta) in row.iter_mut().zip(&self.alpha).zip(&self.beta) {
                    let sine = (*value * alpha).sin();
                    *value += sine * sine * beta;
                }
            }
        });
    }
}

/// How the weights of a convolution meet the rows.
enum Weights {
    /// Every output channel of every input channel: a map of the taps of
    /// all inputs, each input's taps together, as the file keeps them, or in
    /// memory of its own where the file keeps them in another order.
    Dense(Linear, Option<Mapping>),
    /// The same, but a map of the inputs for each tap, as some files keep
    /// them. The first map has the bias.
    ByTap(Vec<Linear>),
    /// Each channel of itself alone: a tap's weights for every channel, one
    /// tap after another, and a bias for each channel.
    Depthwise { taps: Vec<f32>, bias: Vec<f32> },
}

/// A convolution over time: `taps` taps `dilation` rows apart, every
/// `stride` rows, from `inputs` channels to `outputs`.
pub(super) struct Conv {
    weights: Weights,
    inputs: usize,
    outputs: usize,
    taps: usize,
    dilation: usize,
    stride: usize,
}

/// The rows a convolution reads: rows of zeros, the rows carried from the
/// piece before, the piece, and rows of zeros again.
struct Rows<'a> {
    zeros_before: usize,
    carried: &'a [f32],
    piece: &'a [f32],
    zeros_after: usize,
    width: usize,
}

impl Rows<'_> {
    /// How many rows there are.
    fn len(&self) -> usize {
        self.zeros_before + (self.carried.len() + self.piece.len()) / self.width + self.zeros_after
    }

    /// Row `index`, or `None` for a row of zeros.
    fn row(&self, index: usize) -> Option<&[f32]> {
        let width = self.width;
        let index = index.checked_sub(self.zeros_before)?;
        let carried = self.carried.len() / width;
        match index.checked_sub(carried) {
            None => Some(&self.carried[index * width..(index + 1) * width]),
            Some(at) if at < self.piece.len() / width => {
                Some(&self.piece[at * width..(at + 1) * width])
            }
            Some(_) => None,
        }
    }
}

impl Conv {
    /// Binds the dense convolution `{name}.weight` and its bias, whose taps
    /// come from the tensor, `[taps, inputs, outputs]` innermost first.
    pub fn dense(
        projector: &Projector,
        name: &str,
        inputs: usize,
        outputs: usize,
        dilation: usize,
        stride: usize,
    ) -> Result<Conv> {
        let full = format!("{name}.weight");
        let tensor = projector
            .gguf()
            .tensor(&full)
            .ok_or_else(|| Error::format(format!("missing tensor: {full}")))?;
        let taps = tensor.cols();
        let bind = |tensor: &TensorInfo| {
            let (ty, cols) = (tensor.ty?, taps.checked_mul(inputs)?);
            if tensor.shape() != Some([taps, inputs, outputs]) || !gemm::reads(ty) {
                return None;
            }
            Some(Matrix {
                ty,
                rows: outputs,
                cols,
                offset: tensor.offset,
                row_bytes: ty.row_bytes(cols)?,
                scales: None,
                fold: None,
            })
        };
        let matrix = bind(tensor).ok_or_else(|| {
            Error::format(format!(
                "{full} is not a convolution of {inputs} channels to {outputs}"
            ))
        })?;
        let bias = match projector.gguf().tensor(&format!("{name}.bias")) {
            Some(_) => Some(projector.vector(&format!("{name}.bias"), outputs)?),
            None => None,
        };
        Conv::checked(Conv {
            weights: Weights::Dense(
                Linear {
                    matrix,
                    first_row: 0,
                    rows: outputs,
                    bias,
                },
                None,
            ),
            inputs,
            outputs,
            taps,
            dilation,
            stride,
        })
    }

    /// Binds the convolution `{name}.weight` of a file that keeps a map of
    /// the `inputs` for each tap, `[inputs, outputs, taps]` innermost first,
    /// and its bias where it has one.
    pub fn by_tap(
        projector: &Projector,
        name: &str,
        inputs: usize,
        dilation: usize,
        stride: usize,
    ) -> Result<Conv> {
        let weight = format!("{name}.weight");
        let [reads, outputs, taps] = projector.shape(&weight)?;
        if reads != inputs || outputs == 0 || taps == 0 {
            return Err(Error::format(format!(
                "{weight} is not a convolution of {inputs} channels"
            )));
        }
        let bias = format!("{name}.bias");
        let bias = match projector.gguf().tensor(&bias) {
            Some(_) => Some(projector.vector(&bias, outputs)?),
            None => None,
        };
        let weights = match inputs {
            // A map of one number for each tap is little work for what it
            // costs. The weights of a wave are few, so they are laid out as
            // one map of all the taps instead.
            1 => {
                let stored = projector.vector(&weight, outputs * taps)?;
                let bytes = (0..outputs)
                    .flat_map(|output| stored[output..].iter().step_by(outputs))
                    .flat_map(|value| value.to_le_bytes());
                let matrix = Matrix {
                    ty: TensorType::F32,
                    rows: outputs,
                    cols: taps,
                    offset: 0,
                    row_bytes: taps * 4,
                    scales: None,
                    fold: None,
                };
                let map = Mapping::from_vec(bytes.collect());
                let linear = Linear {
                    matrix,
                    first_row: 0,
                    rows: outputs,
                    bias,
                };
                Weights::Dense(linear, Some(map))
            }
            _ => {
                let all = vit::matrix_of(projector, &weight, outputs * taps)?;
                let maps = (0..taps).map(|tap| all.part(tap * outputs, outputs));
                let mut maps: Vec<Linear> = maps.collect();
                maps[0].bias = bias;
                Weights::ByTap(maps)
            }
        };
        Conv::checked(Conv {
            weights,
            inputs,
            outputs,
            taps,
            dilation,
            stride,
        })
    }

    /// Binds the convolution `{name}.weight` of `channels` in groups, each of
    /// which sees no other: `[inputs, outputs, groups, taps]` innermost first,
    /// of a group's channels, and its bias. A convolution for each group.
    pub fn in_groups(projector: &Projector, name: &str, channels: usize) -> Result<Vec<Conv>> {
        let weight = format!("{name}.weight");
        let [inputs, outputs, groups, taps] = projector.shape(&weight)?;
        if inputs * groups != channels || outputs != inputs || channels == 0 || taps == 0 {
            return Err(Error::format(format!(
                "{weight} is not a convolution of {channels} channels in groups"
            )));
        }
        let all = vit::matrix_of(projector, &weight, outputs * groups * taps)?;
        let bias = projector.vector(&format!("{name}.bias"), channels)?;
        let group = |(group, bias): (usize, &[f32])| {
            let maps = (0..taps).map(|tap| all.part((tap * groups + group) * outputs, outputs));
            let mut maps: Vec<Linear> = maps.collect();
            maps[0].bias = Some(bias.to_vec());
            Conv::checked(Conv {
                weights: Weights::ByTap(maps),
                inputs,
                outputs,
                taps,
                dilation: 1,
                stride: 1,
            })
        };
        bias.chunks_exact(outputs).enumerate().map(group).collect()
    }

    /// Binds the depthwise convolution `{name}.weight` of `channels`, each
    /// channel of itself, `[taps, 1, channels]` innermost first, and its
    /// bias.
    pub fn depthwise(
        projector: &Projector,
        name: &str,
        channels: usize,
        dilation: usize,
    ) -> Result<Conv> {
        let full = format!("{name}.weight");
        let tensor = projector
            .gguf()
            .tensor(&full)
            .ok_or_else(|| Error::format(format!("missing tensor: {full}")))?;
        let taps = tensor.cols();
        if tensor.shape() != Some([taps, 1, channels]) {
            return Err(Error::format(format!(
                "{full} is no depthwise convolution of {channels} channels"
            )));
        }
        let stored = projector.vector(&full, taps * channels)?;
        let mut weights = vec![0.0; stored.len()];
        for channel in 0..channels {
            for tap in 0..taps {
                weights[tap * channels + channel] = stored[channel * taps + tap];
            }
        }
        Conv::checked(Conv {
            weights: Weights::Depthwise {
                taps: weights,
                bias: projector.vector(&format!("{name}.bias"), channels)?,
            },
            inputs: channels,
            outputs: channels,
            taps,
            dilation,
            stride: 1,
        })
    }

    /// The convolution, if it has taps and reaches back far enough for its
    /// stride: a causal one carries what the rows it skips do not hold.
    fn checked(conv: Conv) -> Result<Conv> {
        if conv.taps == 0 || conv.dilation == 0 || conv.stride == 0 {
            return Err(Error::format("a convolution without taps, or of no step"));
        }
        if (conv.taps - 1) * conv.dilation + 1 < conv.stride {
            return Err(Error::format("a convolution whose stride skips rows"));
        }
        Ok(conv)
    }

    /// The rows before a piece that a causal convolution reads: as far as
    /// its taps reach back, less the rows its stride steps over.
    pub fn context(&self) -> usize {
        (self.taps - 1) * self.dilation + 1 - self.stride
    }

    /// The causal convolution of `piece`, rows of its inputs, whose length is
    /// a multiple of the stride: a row out for each `stride` rows in, of the
    /// rows up to the last of them. `carried` holds the rows before the
    /// piece, zeros before the first, and is left holding the last rows for
    /// the next piece.
    pub fn causal(&self, projector: &Projector, piece: &[f32], carried: &mut Vec<f32>) -> Vec<f32> {
        let context = self.context() * self.inputs;
        if carried.len() != context {
            carried.clear();
            carried.resize(context, 0.0);
        }
        let rows = Rows {
            zeros_before: 0,
            carried,
            piece,
            zeros_after: 0,
            width: self.inputs,
        };
        let out = self.run(projector, &rows);
        carry(carried, piece, context);
        out
    }

    /// Whether it can be centered: every row out has as many rows after it as
    /// before it, and there is one for each row in.
    pub fn is_centered(&self) -> bool {
        self.stride == 1 && self.context() % 2 == 0
    }

    /// The centered convolution of a signal that comes in pieces: over all of
    /// them a row out for each row in, of as many rows after it as before it,
    /// with zeros past the two ends of the signal. A row out waits for the
    /// rows after it, so that a piece may give fewer rows than it has, or
    /// none. The `last` piece gives those that still wait. `held` keeps the
    /// rows that the next rows out read, and is `None` before the first
    /// piece. Any way to cut the signal gives the same rows.
    pub fn centered(
        &self,
        projector: &Projector,
        piece: &[f32],
        held: &mut Option<Vec<f32>>,
        last: bool,
    ) -> Vec<f32> {
        debug_assert!(self.is_centered());
        let half = self.context() / 2;
        self.padded(projector, piece, held, (half, half), last)
    }

    /// The convolution of a signal that comes in pieces, with so many rows of
    /// zeros `before` it and `after` it, as [`centered`](Self::centered) has
    /// it for as many on both sides. A row out waits for all the rows it reads.
    pub fn padded(
        &self,
        projector: &Projector,
        piece: &[f32],
        held: &mut Option<Vec<f32>>,
        (before, after): (usize, usize),
        last: bool,
    ) -> Vec<f32> {
        let held = held.get_or_insert_with(|| vec![0.0; before * self.inputs]);
        let rows = Rows {
            zeros_before: 0,
            carried: held,
            piece,
            zeros_after: if last { after } else { 0 },
            width: self.inputs,
        };
        let out = self.run(projector, &rows);
        // The next row out begins with the rows from here on.
        let used = out.len() / self.outputs * self.stride * self.inputs;
        let kept = (held.len() + piece.len()).saturating_sub(used);
        carry(held, piece, kept);
        out
    }

    /// The channels out.
    pub fn outputs(&self) -> usize {
        self.outputs
    }

    /// How many taps it has.
    pub fn taps(&self) -> usize {
        self.taps
    }

    /// The rows in for each row out.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The rows out of all of `rows`.
    fn run(&self, projector: &Projector, rows: &Rows<'_>) -> Vec<f32> {
        let span = (self.taps - 1) * self.dilation + 1;
        let count = (rows.len() + self.stride).saturating_sub(span) / self.stride;
        let mut out = vec![0.0; count * self.outputs];
        match &self.weights {
            Weights::Dense(linear, own) => {
                self.dense_rows(projector, linear, own.as_ref(), rows, &mut out)
            }
            Weights::ByTap(maps) => self.tap_rows(projector, maps, rows, &mut out),
            Weights::Depthwise { taps, bias } => {
                self.depthwise_rows(projector, taps, bias, rows, &mut out)
            }
        }
        out
    }

    /// A dense convolution's rows out: the taps of every input gathered for
    /// a few rows at a time, times the map, which is in the file or in memory
    /// of its `own`.
    fn dense_rows(
        &self,
        projector: &Projector,
        linear: &Linear,
        own: Option<&Mapping>,
        rows: &Rows<'_>,
        out: &mut [f32],
    ) {
        let (taps, inputs) = (self.taps, self.inputs);
        let cols = taps * inputs;
        let multiply = |x: &[f32], out: &mut [f32]| match own {
            Some(map) => multiply_in(projector, map, x, cols, linear, out),
            None => vit::multiply(projector, x, cols, &mut [(linear, out)]),
        };
        // A map of one tap and stride one reads the piece as it is.
        if taps == 1 && self.stride == 1 && rows.zeros_before == 0 && rows.carried.is_empty() {
            return multiply(rows.piece, out);
        }
        let count = out.len() / self.outputs;
        let piece = (GATHERED / cols).clamp(1, count.max(1));
        let mut gathered = vec![0.0f32; piece * cols];
        for (index, out) in out.chunks_mut(piece * self.outputs).enumerate() {
            let first = index * piece;
            let n = out.len() / self.outputs;
            let gathered = &mut gathered[..n * cols];
            let shared = SharedOut(gathered.as_mut_ptr());
            projector.pool().ranges(n, 16, &|range| {
                for row in range {
                    // SAFETY: each gathered row is written by one thread.
                    let place = unsafe { shared.slice(row * cols, cols) };
                    let at = (first + row) * self.stride;
                    for tap in 0..taps {
                        let values = rows.row(at + tap * self.dilation);
                        // Each input's taps lie together, as in the weights.
                        for (input, place) in place[tap..].iter_mut().step_by(taps).enumerate() {
                            *place = values.map_or(0.0, |values| values[input]);
                        }
                    }
                }
            });
            multiply(gathered, out);
        }
    }

    /// A dense convolution's rows out, where each tap has a map of its own:
    /// the sum over the taps of the rows that each meets, times its map.
    fn tap_rows(&self, projector: &Projector, maps: &[Linear], rows: &Rows<'_>, out: &mut [f32]) {
        let inputs = self.inputs;
        let count = out.len() / self.outputs;
        if count == 0 {
            return;
        }
        let mut joined = vec![0.0f32; rows.len() * inputs];
        let from = rows.zeros_before * inputs;
        let (carried, piece) = joined[from..].split_at_mut(rows.carried.len());
        carried.copy_from_slice(rows.carried);
        piece[..rows.piece.len()].copy_from_slice(rows.piece);
        let mut picked = vec![0.0f32; if self.stride > 1 { count * inputs } else { 0 }];
        let mut part = vec![0.0f32; if maps.len() > 1 { out.len() } else { 0 }];
        for (tap, map) in maps.iter().enumerate() {
            let met = &joined[tap * self.dilation * inputs..];
            // The rows of a stride are brought together.
            let met = match self.stride {
                1 => &met[..count * inputs],
                stride => {
                    let steps = met.chunks(stride * inputs);
                    for (row, step) in picked.chunks_exact_mut(inputs).zip(steps) {
                        row.copy_from_slice(&step[..inputs]);
                    }
                    &picked[..]
                }
            };
            match tap {
                0 => vit::multiply(projector, met, inputs, &mut [(map, &mut *out)]),
                _ => {
                    vit::multiply(projector, met, inputs, &mut [(map, &mut part)]);
                    vit::add_all(projector, out, &part);
                }
            }
        }
    }

    /// A depthwise convolution's rows out, each channel of its own taps,
    /// summed as ggml sums them: the taps first, then the bias.
    fn depthwise_rows(
        &self,
        projector: &Projector,
        weights: &[f32],
        bias: &[f32],
        rows: &Rows<'_>,
        out: &mut [f32],
    ) {
        let channels = self.outputs;
        let count = out.len() / channels;
        let shared = SharedOut(out.as_mut_ptr());
        projector.pool().ranges(count, 32, &|range| {
            for row in range {
                // SAFETY: each row out is written by one thread, inside `out`.
                let out = unsafe { shared.slice(row * channels, channels) };
                for tap in 0..self.taps {
                    let Some(values) = rows.row(row + tap * self.dilation) else {
                        continue;
                    };
                    let weights = &weights[tap * channels..(tap + 1) * channels];
                    for ((out, value), weight) in out.iter_mut().zip(values).zip(weights) {
                        *out += weight * value;
                    }
                }
                for (out, bias) in out.iter_mut().zip(bias) {
                    *out += bias;
                }
            }
        });
    }
}

/// Leaves the last `count` floats of `carried` and the piece after it in
/// `carried`, for the next piece, or all of them where there are fewer.
fn carry(carried: &mut Vec<f32>, piece: &[f32], count: usize) {
    if piece.len() >= count {
        carried.clear();
        carried.extend_from_slice(&piece[piece.len() - count..]);
        return;
    }
    let before = (count - piece.len()).min(carried.len());
    carried.drain(..carried.len() - before);
    carried.extend_from_slice(piece);
}

/// A transposed convolution whose kernel is twice its stride, as the
/// decoders' upsamplers have: each row in makes `stride` rows out, of it
/// and the row before. Row `m * stride + p` out is the sum over the inputs
/// of row `m` times tap `p` and row `m - 1` times tap `p + stride`.
///
/// That is a map of the two rows side by side, `stride` rows out of
/// `outputs` a row, which is laid out once from the file's weights into
/// memory of its own. Its multiply then meets many rows at once, where the
/// file's layout, the inputs outermost, would take a product by the
/// transpose. It costs a copy of the weights, in floats.
pub(super) struct UpConv {
    map: Mapping,
    linear: Linear,
    inputs: usize,
    outputs: usize,
    stride: usize,
    /// Whether a centered signal keeps its length where the stride is odd
    /// ([`whole`](Self::whole)).
    whole: bool,
}

impl UpConv {
    /// Binds `{name}.weight`, `[taps, outputs, inputs]` innermost first with
    /// twice as many taps as the stride, and its bias.
    pub fn bind(
        projector: &Projector,
        name: &str,
        inputs: usize,
        outputs: usize,
    ) -> Result<UpConv> {
        let full = format!("{name}.weight");
        let tensor = projector
            .gguf()
            .tensor(&full)
            .ok_or_else(|| Error::format(format!("missing tensor: {full}")))?;
        let taps = tensor.cols();
        let stride = taps / 2;
        if tensor.shape() != Some([taps, outputs, inputs]) || stride == 0 || taps % 2 != 0 {
            return Err(Error::format(format!(
                "{full} is no transposed convolution of {inputs} channels to {outputs} with twice \
                 as many taps as its stride"
            )));
        }
        let stored = projector.vector(&full, taps * outputs * inputs)?;
        let bias = projector.vector(&format!("{name}.bias"), outputs)?;
        // Row `p * outputs + o` of the map: tap `p` of each input for output
        // `o`, then tap `p + stride`.
        let cols = 2 * inputs;
        let mut values = vec![0.0f32; stride * outputs * cols];
        for (row, values) in values.chunks_exact_mut(cols).enumerate() {
            let (phase, output) = (row / outputs, row % outputs);
            for input in 0..inputs {
                let at = (input * outputs + output) * taps;
                values[input] = stored[at + phase];
                values[inputs + input] = stored[at + phase + stride];
            }
        }
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let rows = stride * outputs;
        let linear = Linear {
            matrix: Matrix {
                ty: TensorType::F32,
                rows,
                cols,
                offset: 0,
                row_bytes: cols * 4,
                scales: None,
                fold: None,
            },
            first_row: 0,
            rows,
            bias: Some(bias.repeat(stride)),
        };
        Ok(UpConv {
            map: Mapping::from_vec(bytes),
            linear,
            inputs,
            outputs,
            stride,
            whole: false,
        })
    }

    /// The same, but [`centered`](Self::centered) gives `stride` rows out for
    /// each row in whatever the stride. PyTorch's `output_padding` of one
    /// does that where the stride is odd.
    pub fn whole(self) -> UpConv {
        UpConv {
            whole: true,
            ..self
        }
    }

    /// Whether it keeps a centered signal [`whole`](Self::whole).
    #[cfg(test)]
    pub fn is_whole(&self) -> bool {
        self.whole
    }

    /// The rows out of each row in.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The causal transposed convolution of `piece`: `stride` rows out for
    /// each row in, each of it and the row before. `last` holds the row
    /// before the piece, zeros before the first, and is left holding the
    /// piece's last row. The rows that the last row in adds to after the
    /// piece wait for the next piece, as the causal decoders keep them.
    pub fn causal(&self, projector: &Projector, piece: &[f32], last: &mut Vec<f32>) -> Vec<f32> {
        if last.len() != self.inputs {
            last.clear();
            last.resize(self.inputs, 0.0);
        }
        self.run(projector, piece, last, false)
    }

    /// The centered transposed convolution of a signal that comes in pieces:
    /// what all of its rows add up to, less half the stride at each end,
    /// rounded up, which is PyTorch's `padding` in the decoders that center.
    /// That is `stride` rows out for each row in, or one less over the whole
    /// signal where the stride is odd, unless it keeps the signal
    /// [`whole`](Self::whole). `last` holds the row before the piece, `None`
    /// before the first piece, and the piece that is the `end` gives the rows
    /// that the signal's last row still adds to.
    pub fn centered(
        &self,
        projector: &Projector,
        piece: &[f32],
        last: &mut Option<Vec<f32>>,
        end: bool,
    ) -> Vec<f32> {
        if piece.is_empty() && last.is_none() {
            return Vec::new();
        }
        let cut = self.stride.div_ceil(2) * self.outputs;
        let starts = last.is_none();
        let last = last.get_or_insert_with(|| vec![0.0; self.inputs]);
        let mut out = self.run(projector, piece, last, end);
        if end {
            let cut = match self.whole {
                true => self.stride / 2 * self.outputs,
                false => cut,
            };
            out.truncate(out.len().saturating_sub(cut));
        }
        if starts {
            out.drain(..cut.min(out.len()));
        }
        out
    }

    /// The rows out of the rows of `piece`, each of it and the row before,
    /// and those of one more row of zeros where the signal `ends`. `last` is
    /// the row before the piece, and is left holding the piece's last row.
    fn run(&self, projector: &Projector, piece: &[f32], last: &mut [f32], ends: bool) -> Vec<f32> {
        let inputs = self.inputs;
        let n = piece.len() / inputs;
        let cols = 2 * inputs;
        let mut gathered = vec![0.0f32; (n + usize::from(ends)) * cols];
        for (row, place) in gathered.chunks_exact_mut(cols).enumerate() {
            let (now, before) = place.split_at_mut(inputs);
            if row < n {
                now.copy_from_slice(&piece[row * inputs..(row + 1) * inputs]);
            }
            match row {
                0 => before.copy_from_slice(last),
                _ => before.copy_from_slice(&piece[(row - 1) * inputs..row * inputs]),
            }
        }
        if n > 0 {
            last.copy_from_slice(&piece[(n - 1) * inputs..]);
        }
        let mut out = vec![0.0f32; gathered.len() / cols * self.stride * self.outputs];
        multiply_in(
            projector,
            &self.map,
            &gathered,
            cols,
            &self.linear,
            &mut out,
        );
        out
    }
}

/// Multiplies the rows of `x` by `linear`, a map in memory of its own: the
/// matrix multiply of `gemm.rs` for many rows, the engine's for a few, as
/// [`vit::multiply`] does with the file's maps.
fn multiply_in(
    projector: &Projector,
    map: &Mapping,
    x: &[f32],
    cols: usize,
    linear: &Linear,
    out: &mut [f32],
) {
    match x.len() / cols < GEMM_FROM {
        true => projector.multiply_in(map, x, cols, &mut [(linear, out)]),
        false => gemm::multiply(projector, map, x, cols, linear, out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::testing::Rng;

    /// A file of a dense convolution `dense` of 5 channels to 3 over 4 taps,
    /// a depthwise one `dw` of 5 channels over 3 taps, a transposed one `up`
    /// of 5 channels to 2 over 6 taps, and a Snake `act` of 5 channels. Then
    /// three over 4 taps with a map for each tap: `tap` of 5 channels to 3,
    /// `wave` of one to 3, and `groups` of 6 in groups of 2.
    fn file() -> Projector {
        let mut rng = Rng(41);
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        builder.bool("clip.has_gen_audio_encoder", true);
        builder.string("clip.gen.audio.projector_type", "voxcpm2_gen");
        let mut floats = |name: &str, dims: &[u64]| {
            let count = dims.iter().product::<u64>() as usize;
            builder.tensor_f32(name, dims, &rng.floats(count, -0.8, 0.8));
        };
        floats("dense.weight", &[4, 5, 3]);
        floats("dense.bias", &[3]);
        floats("dw.weight", &[3, 1, 5]);
        floats("dw.bias", &[5]);
        floats("up.weight", &[6, 2, 5]);
        floats("up.bias", &[2]);
        floats("act.alpha", &[5]);
        floats("act.beta", &[5]);
        floats("tap.weight", &[5, 3, 4]);
        floats("tap.bias", &[3]);
        floats("wave.weight", &[1, 3, 4]);
        floats("groups.weight", &[2, 2, 3, 4]);
        floats("groups.bias", &[6]);
        let file = Gguf::from_bytes(builder.build()).unwrap();
        Projector::from_gguf(file, 3).unwrap()
    }

    /// The tensor `name` as doubles.
    fn doubles(projector: &Projector, name: &str) -> Vec<f64> {
        let tensor = projector.gguf().tensor(name).unwrap();
        let values = projector.vector(name, tensor.n_elements()).unwrap();
        values.into_iter().map(f64::from).collect()
    }

    /// A convolution in doubles from its definition, over `x`, rows of
    /// `inputs`, with `before` rows of zeros before it and `after` after:
    /// output `o` of row `m` is the bias and the sum over inputs and taps of
    /// weight `[o][i][k]` times row `m * stride + k * dilation`, input `i`.
    #[allow(clippy::too_many_arguments)]
    fn plain(
        weights: &[f64],
        bias: &[f64],
        x: &[f64],
        (inputs, outputs, taps): (usize, usize, usize),
        (dilation, stride): (usize, usize),
        (before, after): (usize, usize),
        depthwise: bool,
    ) -> Vec<f64> {
        let n = x.len() / inputs;
        let total = before + n + after;
        let span = (taps - 1) * dilation + 1;
        let count = (total + stride - span) / stride;
        let value = |row: usize, input: usize| match row.checked_sub(before) {
            Some(at) if at < n => x[at * inputs + input],
            _ => 0.0,
        };
        let mut out = vec![0.0; count * outputs];
        for m in 0..count {
            for o in 0..outputs {
                let mut sum = bias[o];
                for k in 0..taps {
                    let row = m * stride + k * dilation;
                    match depthwise {
                        true => sum += weights[o * taps + k] * value(row, o),
                        false => {
                            for i in 0..inputs {
                                sum += weights[(o * inputs + i) * taps + k] * value(row, i);
                            }
                        }
                    }
                }
                out[m * outputs + o] = sum;
            }
        }
        out
    }

    fn close(got: &[f32], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: lengths");
        for (index, (got, want)) in got.iter().zip(want).enumerate() {
            let error = (f64::from(*got) - want).abs();
            assert!(
                error < 1e-5 * (1.0 + want.abs()),
                "{what}, value {index}: {got} for {want}"
            );
        }
    }

    #[test]
    fn convolutions_follow_their_definition() {
        let projector = file();
        let mut rng = Rng(7);
        let weights = doubles(&projector, "dense.weight");
        let bias = doubles(&projector, "dense.bias");
        for (dilation, stride) in [(1, 1), (2, 1), (1, 2)] {
            let conv = Conv::dense(&projector, "dense", 5, 3, dilation, stride).unwrap();
            let context = conv.context();
            // Causal, in pieces: the same as all at once after the context
            // of zeros.
            let x = rng.floats(12 * 5, -1.0, 1.0);
            let doubles: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
            let want = plain(
                &weights,
                &bias,
                &doubles,
                (5, 3, 4),
                (dilation, stride),
                (context, 0),
                false,
            );
            let mut carried = Vec::new();
            let mut got = Vec::new();
            for piece in x.chunks(4 * 5) {
                got.extend(conv.causal(&projector, piece, &mut carried));
            }
            close(&got, &want, "causal");
        }
        let weights = doubles(&projector, "dw.weight");
        let bias = doubles(&projector, "dw.bias");
        for dilation in [1, 3] {
            let conv = Conv::depthwise(&projector, "dw", 5, dilation).unwrap();
            let x = rng.floats(10 * 5, -1.0, 1.0);
            let doubles: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
            let want = plain(
                &weights,
                &bias,
                &doubles,
                (5, 5, 3),
                (dilation, 1),
                (2 * dilation, 0),
                true,
            );
            let mut carried = Vec::new();
            let mut got = conv.causal(&projector, &x[..3 * 5], &mut carried);
            got.extend(conv.causal(&projector, &x[3 * 5..], &mut carried));
            close(&got, &want, "depthwise");
        }
    }

    #[test]
    fn transposed_convolutions_follow_their_definition() {
        let projector = file();
        let up = UpConv::bind(&projector, "up", 5, 2).unwrap();
        assert_eq!(up.stride(), 3);
        let weights = doubles(&projector, "up.weight");
        let bias = doubles(&projector, "up.bias");
        let x = Rng(3).floats(7 * 5, -1.0, 1.0);
        // Each row in adds tap `k` of its product to row `m * 3 + k` out,
        // and the rows past the last come with the next piece.
        let mut full = vec![0.0f64; (7 * 3 + 3) * 2];
        for m in 0..7 {
            for k in 0..6 {
                for o in 0..2 {
                    for i in 0..5 {
                        full[(m * 3 + k) * 2 + o] +=
                            weights[(i * 2 + o) * 6 + k] * f64::from(x[m * 5 + i]);
                    }
                }
            }
        }
        let want: Vec<f64> = full[..7 * 3 * 2]
            .iter()
            .enumerate()
            .map(|(index, value)| value + bias[index % 2])
            .collect();
        let mut last = Vec::new();
        let mut got = up.causal(&projector, &x[..2 * 5], &mut last);
        got.extend(up.causal(&projector, &x[2 * 5..], &mut last));
        close(&got, &want, "transposed");
    }

    /// Cuts `x`, rows of `width`, into pieces of the lengths `cuts`, the rest
    /// last, and joins what `run` makes of each. It is told which is last.
    fn in_pieces(
        x: &[f32],
        width: usize,
        cuts: &[usize],
        mut run: impl FnMut(&[f32], bool) -> Vec<f32>,
    ) -> Vec<f32> {
        let mut out = Vec::new();
        let mut rest = x;
        for &cut in cuts {
            let (piece, more) = rest.split_at(cut * width);
            out.extend(run(piece, false));
            rest = more;
        }
        out.extend(run(rest, true));
        out
    }

    #[test]
    fn centered_convolutions_follow_their_definition_in_any_pieces() {
        let projector = file();
        let mut rng = Rng(8);
        let x = rng.floats(23 * 5, -1.0, 1.0);
        let wide: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let cuts: [&[usize]; 4] = [&[], &[1, 1, 1, 1, 1], &[0, 9, 2, 0], &[22, 1]];
        let weights = doubles(&projector, "dw.weight");
        let bias = doubles(&projector, "dw.bias");
        for dilation in [1, 3, 4] {
            let conv = Conv::depthwise(&projector, "dw", 5, dilation).unwrap();
            assert!(conv.is_centered());
            let ends = (dilation, dilation);
            let want = plain(&weights, &bias, &wide, (5, 5, 3), (dilation, 1), ends, true);
            assert_eq!(want.len(), wide.len());
            for cuts in cuts {
                let mut held = None;
                let got = in_pieces(&x, 5, cuts, |piece, last| {
                    conv.centered(&projector, piece, &mut held, last)
                });
                close(&got, &want, "centered");
            }
        }
        // Four taps have no middle, unless the rows between them give one.
        let four = |dilation| Conv::dense(&projector, "dense", 5, 3, dilation, 1).unwrap();
        assert!(!four(1).is_centered());
        assert!(four(2).is_centered());
        // A signal shorter than the convolution reaches.
        let short = &x[..2 * 5];
        let weights = doubles(&projector, "dense.weight");
        let bias = doubles(&projector, "dense.bias");
        let want = plain(
            &weights,
            &bias,
            &wide[..10],
            (5, 3, 4),
            (2, 1),
            (3, 3),
            false,
        );
        let mut held = None;
        let got = in_pieces(short, 5, &[1], |piece, last| {
            four(2).centered(&projector, piece, &mut held, last)
        });
        close(&got, &want, "short");
    }

    #[test]
    fn convolutions_by_tap_follow_their_definition_in_any_pieces() {
        let projector = file();
        // Weights by output, input and tap, of those by tap, output and input.
        let turned = |stored: &[f64], inputs: usize| {
            let (block, taps) = (stored.len() / 4, 4);
            let mut weights = vec![0.0; stored.len()];
            for (index, value) in stored.iter().enumerate() {
                weights[index % block * taps + index / block] = *value;
            }
            assert_eq!(block % inputs, 0);
            weights
        };
        // Through `conv` in pieces of so many rows.
        let run = |conv: &Conv, x: &[f32], piece: usize, ends: (usize, usize)| {
            let (mut held, mut out) = (None, Vec::new());
            let pieces = x.chunks(piece * conv.inputs);
            let last = pieces.len() - 1;
            for (index, piece) in pieces.enumerate() {
                out.extend(conv.padded(&projector, piece, &mut held, ends, index == last));
            }
            out
        };
        let floats = Rng(9).floats(40 * 6, -1.0, 1.0);
        let wide = |x: &[f32]| -> Vec<f64> { x.iter().map(|&x| f64::from(x)).collect() };
        for (name, inputs) in [("tap", 5), ("wave", 1)] {
            let weights = turned(&doubles(&projector, &format!("{name}.weight")), inputs);
            let bias = match name {
                "tap" => doubles(&projector, "tap.bias"),
                _ => vec![0.0; 3],
            };
            let x = &floats[..40 * inputs];
            for (dilation, stride) in [(1, 1), (1, 2), (1, 4), (3, 1), (3, 5)] {
                let conv = Conv::by_tap(&projector, name, inputs, dilation, stride).unwrap();
                let shape = (inputs, 3, 4);
                assert_eq!((conv.outputs(), conv.taps(), conv.stride()), (3, 4, stride));
                for ends in [(0, 0), (2, 1), (5, 4)] {
                    let steps = (dilation, stride);
                    let want = plain(&weights, &bias, &wide(x), shape, steps, ends, false);
                    for piece in [1, 3, 7, 40] {
                        let got = run(&conv, x, piece, ends);
                        let what = format!("{name}, {steps:?} {ends:?} by {piece}");
                        close(&got, &want, &what);
                    }
                }
            }
        }
        let groups = Conv::in_groups(&projector, "groups", 6).unwrap();
        assert_eq!(groups.len(), 3);
        let (stored, bias) = (
            doubles(&projector, "groups.weight"),
            doubles(&projector, "groups.bias"),
        );
        for (group, conv) in groups.iter().enumerate() {
            // The weights of this group for each tap.
            let of_group = |tap: usize| stored[(tap * 3 + group) * 4..][..4].to_vec();
            let weights = turned(&(0..4).flat_map(of_group).collect::<Vec<_>>(), 2);
            let x = &floats[..80];
            let bias = &bias[group * 2..][..2];
            let want = plain(&weights, bias, &wide(x), (2, 2, 4), (1, 1), (2, 1), false);
            assert_eq!(want.len(), 80, "an even number of taps keeps the length");
            close(&run(conv, x, 40, (2, 1)), &want, "a group");
        }
        assert!(Conv::by_tap(&projector, "tap", 4, 1, 1).is_err());
        assert!(Conv::by_tap(&projector, "tap", 5, 1, 5).is_err());
        assert!(Conv::in_groups(&projector, "groups", 5).is_err());
    }

    #[test]
    fn centered_transposed_convolutions_follow_their_definition_in_any_pieces() {
        let projector = file();
        let up = UpConv::bind(&projector, "up", 5, 2).unwrap();
        let weights = doubles(&projector, "up.weight");
        let bias = doubles(&projector, "up.bias");
        let x = Rng(5).floats(9 * 5, -1.0, 1.0);
        let mut full = vec![0.0f64; (9 * 3 + 3) * 2];
        for (at, value) in x.iter().enumerate() {
            let (m, i) = (at / 5, at % 5);
            for k in 0..6 {
                for o in 0..2 {
                    full[(m * 3 + k) * 2 + o] += weights[(i * 2 + o) * 6 + k] * f64::from(*value);
                }
            }
        }
        for (index, value) in full.iter_mut().enumerate() {
            *value += bias[index % 2];
        }
        // Two rows are cut off each end, half of three rounded up.
        let want = &full[4..full.len() - 4];
        assert_eq!(want.len(), (9 * 3 - 1) * 2);
        for cuts in [&[][..], &[1, 1, 1], &[0, 4, 0, 5], &[8]] {
            let mut last = None;
            let got = in_pieces(&x, 5, cuts, |piece, end| {
                up.centered(&projector, piece, &mut last, end)
            });
            close(&got, want, "transposed");
        }
    }

    #[test]
    fn snake_follows_its_definition() {
        let projector = file();
        let snake = Snake::bind(&projector, "act", 5).unwrap();
        let (alpha, beta) = (
            doubles(&projector, "act.alpha"),
            doubles(&projector, "act.beta"),
        );
        let mut x = Rng(9).floats(40 * 5, -2.0, 2.0);
        let want: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(index, &v)| {
                let (v, c) = (f64::from(v), index % 5);
                v + beta[c] * (alpha[c] * v).sin().powi(2)
            })
            .collect();
        snake.apply(&projector, &mut x);
        close(&x, &want, "snake");
    }

    #[test]
    fn what_cannot_be_a_convolution_is_refused() {
        let projector = file();
        assert!(Conv::dense(&projector, "dense", 4, 3, 1, 1).is_err());
        assert!(Conv::dense(&projector, "missing", 5, 3, 1, 1).is_err());
        assert!(Conv::depthwise(&projector, "dense", 5, 1).is_err());
        assert!(UpConv::bind(&projector, "up", 2, 5).is_err());
        // Taps of one that step over rows.
        assert!(Conv::dense(&projector, "dense", 5, 3, 1, 5).is_err());
    }
}
