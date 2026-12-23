//! Mamba blocks: a short convolution, then a selective scan.
//!
//! A Mamba block widens the normalized hidden state `h` into a signal of
//! `inner` channels and an output gate `z`. Each channel of the signal is
//! convolved with its last few positions, and a scan then carries a state
//! of `state` floats per channel from one position to the next:
//!
//! ```text
//! x z    = h * Wx, h * Wz
//! x      = silu(conv(x) + bias)            over the last few positions
//! dt     = softplus(time step)             one per head, for each token
//! s      = s * exp(dt * A) + dt * x * B    one row of the state per channel
//! y      = s . C + D * x
//! mix    = [norm] (y * silu(z)) * Wout
//! ```
//!
//! Mamba 1 makes every channel a head, gives each element of the state its
//! own decay rate in `A`, and computes the time step, `B` and `C` from the
//! convolved signal (Falcon Mamba normalizes them). Mamba 2 groups the
//! channels into heads with one decay rate and one time step each, which
//! the input projection yields directly. Its `B` and `C`, one pair per
//! group of heads, go through the convolution with the signal. It also
//! normalizes the gated output in groups before the output projection.
//!
//! PLaMo 2 mixes the two. It computes the time step, `B` and `C` as Mamba 1
//! does, normalized, and its channels form heads that decay as in Mamba 2.
//!
//! The scan is sequential over positions but independent between heads, so
//! the threads split it by heads, and each runs every token of the batch
//! through its share while that share of the state stays in its cache. The
//! projections around the scan go through the matrix engine with the whole
//! batch at once.
//!
//! The state lives in the session's [`RecurrentState`]: per block, the
//! convolution's inputs at the last `conv_kernel - 1` positions, then the
//! scan's state. Mamba 2 keeps one row of `state` floats per channel.
//! Mamba 1 keeps one row of `inner` floats per element of the state, which
//! suits its loops (see [`Scan::mamba1`]).
//!
//! [`RecurrentState`]: crate::model::recurrent::RecurrentState

use std::ops::Range;

use super::{LayerRun, Pass, Phase, SharedOutput, rms_norm_in_place, rms_norm_unit};
use crate::kernels::{Kernels, exp_approx};
use crate::model::config::{Mixer, Ssm};
use crate::model::matmul::Target;
use crate::model::recurrent::{move_on, take};
use crate::model::weights::MambaWeights;
use crate::threads::ThreadPool;

/// Floats of state that one parallel piece of a loop handles at least.
/// Smaller pieces cost more to hand to a thread than to compute.
const MIN_PIECE: usize = 16 * 1024;

/// Channels a piece of Mamba 1's scan takes through the tokens together.
/// Their state, a few kilobytes, stays in the core's own cache.
const BLOCK: usize = 64;

/// Buffers of the Mamba blocks, sized for a full batch. Empty for models
/// without them.
#[derive(Default)]
pub(super) struct MambaScratch {
    /// The convolution's inputs: the saved ones, then one row per token.
    history: Vec<f32>,
    /// The convolution's output, one row per token: the signal, and in
    /// Mamba 2 also each group's B and C.
    signal: Vec<f32>,
    /// Mamba 1's time step in low-rank form, B and C, one row per token.
    low: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    /// Each head's time step before the softplus, one row per token.
    dt: Vec<f32>,
    /// The output gate of each active token, then the gated output.
    z: Vec<f32>,
    /// The scan's output for each active token.
    y: Vec<f32>,
    /// PLaMo 2's gates and signals of every token, as the projection yields
    /// them.
    mixed: Vec<f32>,
}

impl MambaScratch {
    /// Buffers for batches of `batch` tokens through blocks of shape `ssm`.
    pub fn new(ssm: &Ssm, batch: usize) -> MambaScratch {
        let (rows, channels) = (ssm.conv_kernel - 1, ssm.conv_channels());
        let (low, b_c) = if ssm.mamba2 {
            (0, 0)
        } else {
            (ssm.dt_rank, ssm.state)
        };
        MambaScratch {
            history: vec![0.0; (rows + batch) * channels],
            signal: vec![0.0; batch * channels],
            low: vec![0.0; batch * low],
            b: vec![0.0; batch * b_c],
            c: vec![0.0; batch * b_c],
            dt: vec![0.0; batch * ssm.heads()],
            z: vec![0.0; batch * ssm.inner],
            y: vec![0.0; batch * ssm.inner],
            mixed: match ssm.plamo_heads {
                0 => Vec::new(),
                _ => vec![0.0; batch * 2 * ssm.inner],
            },
        }
    }
}

/// Takes apart PLaMo 2's projection of one token: each head's gate, then its
/// signal, `width` channels both. The gate is left out where it is not needed.
fn split_heads(mixed: &[f32], width: usize, z: Option<&mut [f32]>, x: &mut [f32]) {
    let heads = || mixed.chunks_exact(2 * width);
    for (head, x) in heads().zip(x.chunks_exact_mut(width)) {
        x.copy_from_slice(&head[width..]);
    }
    for (head, z) in heads().zip(z.into_iter().flat_map(|z| z.chunks_exact_mut(width))) {
        z.copy_from_slice(&head[..width]);
    }
}

impl Pass<'_, '_> {
    /// A Mamba block. Reads the normalized inputs in `h`, folds every token
    /// into the block's state, and leaves the block's output for the active
    /// rows at the start of `h`.
    pub(super) fn mamba(
        &mut self,
        run: &LayerRun,
        w: &MambaWeights,
        h: &mut [f32],
        s: &mut MambaScratch,
    ) {
        let ssm = match (run.spec.mixer, run.spec.beside) {
            (Mixer::Mamba(ssm), _) | (_, Some(ssm)) => ssm,
            _ => unreachable!("Mamba weights belong to a Mamba block"),
        };
        let (kernels, pool) = (self.engine.kernels, self.engine.pool);
        let (d, eps) = (self.config.n_embd, self.config.norm_eps);
        let (count, n_active) = (self.count, run.active.len());
        let (inner, rows, channels) = (ssm.inner, ssm.conv_kernel - 1, ssm.conv_channels());
        let heads = ssm.heads();

        // The signal of every token goes into the convolution's history,
        // after the inputs saved from earlier positions. Mamba 2's time
        // steps are needed for every token too, the gate for active ones.
        let history = &mut s.history[..(rows + count) * channels];
        let dt = &mut s.dt[..count * heads];
        let z = &mut s.z[..n_active * inner];
        if ssm.plamo_heads > 0 {
            let mixed = &mut s.mixed[..count * 2 * inner];
            self.multiply(&h[..count * d], d, &mut [Target::new(&w.x, &mut *mixed)]);
            let signals = history[rows * channels..].chunks_exact_mut(inner);
            for (token, (mixed, x)) in mixed.chunks_exact(2 * inner).zip(signals).enumerate() {
                let at = token.checked_sub(run.active.start);
                let at = at.filter(|_| token < run.active.end);
                let z = at.map(|at| &mut z[at * inner..(at + 1) * inner]);
                split_heads(mixed, inner / heads, z, x);
            }
        } else {
            let mut kept = vec![Target::new(&w.x, &mut history[rows * channels..])];
            if ssm.mamba2 {
                kept.push(Target::new(&w.dt, &mut *dt));
            }
            self.project(h, run, kept, vec![Target::new(&w.z, &mut *z)]);
        }
        self.lap(Phase::Project);

        let signal = &mut s.signal[..count * channels];
        for part in self.parts.iter_mut() {
            let block = part.context.recurrent.block(run.index);
            let kernel = (&w.conv[..], &w.conv_bias[..]);
            let state = &mut block.state[..rows * channels];
            let kept = &mut block.kept.inputs;
            move_on(state, kept.array(0, channels, block.certain));
            let guesses = block.guesses;
            let later = guesses.then(|| kept.room(part.rows.len(), channels));
            convolve_part(pool, &part.rows, history, kernel, 1, (state, later), signal);
        }
        self.lap(Phase::Attention);

        // Mamba 1 projects the convolved signal to the time step in
        // low-rank form, and to B and C, then the time step back up.
        let (b, c) = match &w.low_rank {
            Some(low_rank) => {
                let rank = ssm.dt_rank;
                let low = &mut s.low[..count * rank];
                let b = &mut s.b[..count * ssm.state];
                let c = &mut s.c[..count * ssm.state];
                self.multiply(
                    signal,
                    inner,
                    &mut [
                        Target::new(&low_rank.dt, &mut *low),
                        Target::new(&low_rank.b, &mut *b),
                        Target::new(&low_rank.c, &mut *c),
                    ],
                );
                if let Some([dt_gain, b_gain, c_gain]) = &low_rank.gains {
                    for (values, gain) in
                        [(&mut *low, dt_gain), (&mut *b, b_gain), (&mut *c, c_gain)]
                    {
                        for row in values.chunks_exact_mut(gain.len()) {
                            rms_norm_in_place(kernels, row, gain, eps);
                        }
                    }
                } else if ssm.dt_b_c_norm {
                    let rows = low
                        .chunks_exact_mut(rank)
                        .chain(b.chunks_exact_mut(ssm.state))
                        .chain(c.chunks_exact_mut(ssm.state));
                    for row in rows {
                        rms_norm_unit(kernels, row, eps);
                    }
                }
                self.multiply(low, rank, &mut [Target::new(&w.dt, &mut *dt)]);
                self.lap(Phase::Project);
                (&s.b[..count * ssm.state], &s.c[..count * ssm.state])
            }
            None => (&[][..], &[][..]),
        };

        let y = &mut s.y[..n_active * inner];
        for part in self.parts.iter_mut() {
            let tokens = part.rows.clone();
            let of = |width: usize| tokens.start * width..tokens.end * width;
            let per = if ssm.mamba2 { 0 } else { ssm.state };
            let (active, outputs) = active_rows(&tokens, &run.active);
            let block = part.context.recurrent.block(run.index);
            let scan = Scan {
                kernels,
                ssm,
                signal: &signal[of(channels)],
                b: &b[of(per)],
                c: &c[of(per)],
                dt: &dt[of(heads)],
                a: &w.a,
                d: &w.d,
                count: tokens.len(),
                active,
                guesses: block.guesses,
            };
            let kept = |before, width| block.kept.scan.array(before, width, block.certain);
            let certain = Scan {
                signal: kept(0, channels),
                b: kept(channels, per),
                c: kept(channels + per, per),
                dt: kept(channels + 2 * per, heads),
                count: block.certain,
                active: 0..0,
                guesses: false,
                ..scan
            };
            let state = &mut block.state[rows * channels..];
            let y = &mut y[outputs.start * inner..outputs.end * inner];
            if ssm.decays_by_head() {
                scan.mamba2(&certain, pool, state, y);
            } else {
                scan.mamba1(&certain, pool, state, y);
            }
            if block.guesses {
                let kept = &mut block.kept.scan;
                let mut room = kept.room(tokens.len(), channels + 2 * per + heads);
                for rows in [scan.signal, scan.b, scan.c, scan.dt] {
                    take(&mut room, rows.len()).copy_from_slice(rows);
                }
            }
        }

        // The output, gated by the SiLU of z. Mamba 2 normalizes each
        // group's share of it.
        kernels.silu_mul(z, y);
        if let Some(gain) = &w.norm {
            let (width, eps) = (inner / ssm.groups, w.norm_eps.unwrap_or(eps));
            for row in z.chunks_exact_mut(inner) {
                for (group, gain) in row.chunks_exact_mut(width).zip(gain.chunks_exact(width)) {
                    rms_norm_in_place(kernels, group, gain, eps);
                }
            }
        }
        self.lap(Phase::Attention);
        self.multiply(z, inner, &mut [Target::new(&w.out, &mut h[..n_active * d])]);
        self.lap(Phase::AttentionOut);
    }
}

/// The rows of a conversation, `tokens` of the batch, whose output is wanted,
/// counted from its first one, and the rows of the output they are.
pub(super) fn active_rows(
    tokens: &Range<usize>,
    active: &Range<usize>,
) -> (Range<usize>, Range<usize>) {
    let start = tokens.start.max(active.start);
    let end = tokens.end.min(active.end).max(start);
    (
        start - tokens.start..end - tokens.start,
        start - active.start..end - active.start,
    )
}

/// [`convolve`] for the rows of one conversation, `tokens` of the batch.
///
/// `history` has room for the inputs a conversation keeps, then one row per
/// token of the batch. Those kept are read from `state` and written back. If
/// the tokens are guesses, `later` takes their inputs instead. A later
/// conversation's take the place of the last rows of the one before it, which
/// is done with them by then.
pub(super) fn convolve_part(
    pool: &ThreadPool,
    tokens: &Range<usize>,
    history: &mut [f32],
    kernel: (&[f32], &[f32]),
    stride: usize,
    (state, later): (&mut [f32], Option<&mut [f32]>),
    signal: &mut [f32],
) {
    let (channels, kept) = (kernel.1.len(), state.len());
    let from = tokens.start * channels;
    let history = &mut history[from..from + kept + tokens.len() * channels];
    history[..kept].copy_from_slice(state);
    let signal = &mut signal[from..tokens.end * channels];
    convolve(pool, history, kernel, stride, signal);
    match later {
        Some(later) => later.copy_from_slice(&history[kept..]),
        None => state.copy_from_slice(&history[tokens.len() * channels..]),
    }
}

/// Splits `units` independent units of `work` floats each into pieces for
/// the threads: several per thread, so that a slow core does not hold up
/// the rest, but none below [`MIN_PIECE`] floats. A small job stays on the
/// calling thread.
pub(super) fn split(
    pool: &ThreadPool,
    units: usize,
    work: usize,
    body: &(dyn Fn(Range<usize>) + Sync),
) {
    let smallest = MIN_PIECE.div_ceil(work.max(1));
    let balanced = units.div_ceil(pool.threads() * 4);
    pool.ranges(units, smallest.max(balanced), body);
}

/// The convolution of every token, through a SiLU. Row `t` of `out` is
/// `silu(bias + sum over taps k of kernel[k] * history[t + k * stride])`, per
/// channel. `history` holds the saved inputs, then one row per token.
///
/// The channels are independent, so threads split them.
fn convolve(
    pool: &ThreadPool,
    history: &[f32],
    (kernel, bias): (&[f32], &[f32]),
    stride: usize,
    out: &mut [f32],
) {
    let channels = bias.len();
    let (count, taps) = (out.len() / channels, kernel.len() / channels);
    let output = SharedOutput(out.as_mut_ptr());
    split(pool, channels, count * taps, &|range| {
        for token in 0..count {
            // SAFETY: the pieces are disjoint ranges of channels, so each
            // writes its own part of every row, and the rows lie in `out`.
            let out = unsafe { output.slice(token * channels + range.start, range.len()) };
            out.fill(0.0);
            for (tap, weights) in kernel.chunks_exact(channels).enumerate() {
                let input = &history[(token + tap * stride) * channels..][range.clone()];
                for ((sum, weight), value) in out.iter_mut().zip(&weights[range.clone()]).zip(input)
                {
                    *sum += weight * value;
                }
            }
            // The bias comes after the sum, as in llama.cpp.
            for (value, bias) in out.iter_mut().zip(&bias[range.clone()]) {
                let x = *value + bias;
                *value = x / (1.0 + exp_approx(-x));
            }
        }
    });
}

/// `ln(1 + e^x)`, which turns a raw time step into a positive one.
///
/// It is computed as `max(x, 0) + ln(1 + e^-|x|)`, without branches, so
/// that a loop of them vectorizes. Large inputs come out unchanged, as in
/// llama.cpp.
#[inline(always)]
pub(super) fn softplus(x: f32) -> f32 {
    x.max(0.0) + ln_1p_unit(exp_approx(-x.abs()))
}

/// `ln(1 + t)` for `t` between 0 and 1, with a relative error near 1e-7.
///
/// It sums the series of `2 atanh(u)` with `u = t / (2 + t)`, which is at
/// most a third, so seven terms reach float precision.
#[inline(always)]
fn ln_1p_unit(t: f32) -> f32 {
    let u = t / (2.0 + t);
    let u2 = u * u;
    let mut p = 1.0 / 13.0;
    p = p * u2 + 1.0 / 11.0;
    p = p * u2 + 1.0 / 9.0;
    p = p * u2 + 1.0 / 7.0;
    p = p * u2 + 1.0 / 5.0;
    p = p * u2 + 1.0 / 3.0;
    p = p * u2 + 1.0;
    2.0 * u * p
}

/// What a scan over one batch reads. Every thread shares it.
struct Scan<'a> {
    kernels: &'static Kernels,
    ssm: Ssm,
    /// The convolved signal of every token, `conv_channels` floats each.
    signal: &'a [f32],
    /// Mamba 1's B and C of every token. Mamba 2 reads them from `signal`.
    b: &'a [f32],
    c: &'a [f32],
    /// Each head's time step for every token, before the softplus.
    dt: &'a [f32],
    /// The decay rates and the skip weights, as [`MambaWeights`] has them.
    a: &'a [f32],
    d: &'a [f32],
    /// Tokens in the batch.
    count: usize,
    /// Tokens whose output is wanted.
    active: Range<usize>,
    /// Whether the state is to stay without the tokens. They go through a copy
    /// of a part of it at a time, which stays in the core's cache.
    guesses: bool,
}

impl Scan<'_> {
    /// Mamba 1's scan. Every channel is a head of its own, and each element
    /// of its state decays at its own rate: `s = s * exp(dt * a) + dt * x
    /// * B`. Writes `y = s . C + D * x` of the active tokens to `y`.
    ///
    /// The state and the rates are stored element by element, so the loops
    /// run along channels: the same arithmetic on neighboring floats, which
    /// vectorizes, with no sums across lanes. Each channel still adds up
    /// its elements in order, as llama.cpp does. Threads split the
    /// channels, and take them in blocks through every token, so that a
    /// block's state stays in the core's cache. The state takes in `certain`
    /// tokens first.
    fn mamba1(&self, certain: &Scan, pool: &ThreadPool, state: &mut [f32], y: &mut [f32]) {
        let (inner, width) = (self.ssm.inner, self.ssm.state);
        let states = SharedOutput(state.as_mut_ptr());
        let outputs = SharedOutput(y.as_mut_ptr());
        // An element costs an exponential, about four of Mamba 2's.
        let count = certain.count + self.count;
        split(pool, inner, 4 * count * width, &|range| {
            let mut copy = vec![0.0f32; if self.guesses { BLOCK * width } else { 0 }];
            let mut deltas = [0.0f32; BLOCK];
            let mut inputs = [0.0f32; BLOCK];
            let mut sums = [0.0f32; BLOCK];
            for first in range.clone().step_by(BLOCK) {
                let block = first..(first + BLOCK).min(range.end);
                let n = block.len();
                let (deltas, inputs, sums) = (&mut deltas[..n], &mut inputs[..n], &mut sums[..n]);
                // Runs tokens through the block's state, whose elements are
                // `stride` floats apart in `states`.
                let mut run = |scan: &Scan, states: &SharedOutput, start, stride| {
                    for token in 0..scan.count {
                        let x = &scan.signal[token * inner..][block.clone()];
                        let dt = &scan.dt[token * inner..][block.clone()];
                        for (((delta, input), &dt), &x) in
                            deltas.iter_mut().zip(&mut *inputs).zip(dt).zip(x)
                        {
                            *delta = softplus(dt);
                            *input = x * *delta;
                        }
                        sums.fill(0.0);
                        let b = &scan.b[token * width..(token + 1) * width];
                        let c = &scan.c[token * width..(token + 1) * width];
                        for (element, (&b, &c)) in b.iter().zip(c).enumerate() {
                            // SAFETY: each piece updates the state of its own
                            // channels only, and the block lies inside a row.
                            let state = unsafe { states.slice(start + element * stride, n) };
                            let rates = &self.a[element * inner..][block.clone()];
                            let kernels = self.kernels;
                            kernels.selective_step(state, rates, deltas, inputs, sums, [b, c]);
                        }
                        if scan.active.contains(&token) {
                            let at = (token - scan.active.start) * inner + first;
                            // SAFETY: as above, for the outputs of the block.
                            let out = unsafe { outputs.slice(at, n) };
                            let skips = self.d[block.clone()].iter().zip(x);
                            for ((out, &sum), (&d, &x)) in out.iter_mut().zip(&*sums).zip(skips) {
                                *out = sum + d * x;
                            }
                        }
                    }
                };
                run(certain, &states, first, inner);
                if !self.guesses {
                    run(self, &states, first, inner);
                    continue;
                }
                for (element, copy) in copy.chunks_exact_mut(BLOCK).enumerate() {
                    // SAFETY: as above.
                    let state = unsafe { states.slice(element * inner + first, n) };
                    copy[..n].copy_from_slice(state);
                }
                run(self, &SharedOutput(copy.as_mut_ptr()), 0, BLOCK);
            }
        });
    }

    /// Mamba 2's scan. The state of a head decays by one rate per token,
    /// `s = s * exp(dt * a) + dt * x * B`, with the B and C of the head's
    /// group. Writes `y = s . C + D * x` of the active tokens to `y`. PLaMo
    /// 2's B and C are the same for all heads and not part of the signal.
    ///
    /// Threads split the heads. Each takes its heads one at a time through
    /// every token, so that the head's state stays in the cache. The state
    /// takes in `certain` tokens first.
    fn mamba2(&self, certain: &Scan, pool: &ThreadPool, state: &mut [f32], y: &mut [f32]) {
        let ssm = self.ssm;
        let (inner, width, heads) = (ssm.inner, ssm.state, ssm.heads());
        let (channels, head_dim) = (ssm.conv_channels(), inner / heads);
        let per_group = heads / ssm.groups;
        let states = SharedOutput(state.as_mut_ptr());
        let outputs = SharedOutput(y.as_mut_ptr());
        let count = certain.count + self.count;
        split(pool, heads, count * head_dim * width, &|range| {
            let mut copy = Vec::new();
            for head in range {
                let first = head * head_dim;
                let group = head / per_group;
                // Runs tokens through the head's rows of a state.
                let run = |scan: &Scan, rows: &mut [f32]| {
                    for token in 0..scan.count {
                        let delta = softplus(scan.dt[token * heads + head]);
                        let decay = (delta * self.a[head]).exp();
                        let signal = &scan.signal[token * channels..(token + 1) * channels];
                        let (b, c) = match ssm.mamba2 {
                            true => (
                                &signal[inner + group * width..][..width],
                                &signal[inner + (ssm.groups + group) * width..][..width],
                            ),
                            false => (
                                &scan.b[token * width..(token + 1) * width],
                                &scan.c[token * width..(token + 1) * width],
                            ),
                        };
                        let x = &signal[first..first + head_dim];
                        let active = scan.active.contains(&token);
                        for (index, (row, &x)) in rows.chunks_exact_mut(width).zip(x).enumerate() {
                            let sum = self.kernels.scan_row(row, b, c, decay, x * delta);
                            if active {
                                let at = (token - scan.active.start) * inner + first + index;
                                // SAFETY: each piece writes the outputs of its
                                // own heads only.
                                unsafe { outputs.slice(at, 1)[0] = sum + self.d[head] * x };
                            }
                        }
                    }
                };
                // SAFETY: as above, for the state.
                let rows = unsafe { states.slice(first * width, head_dim * width) };
                run(certain, rows);
                if self.guesses {
                    copy.clear();
                    copy.extend_from_slice(rows);
                    run(self, &mut copy);
                } else {
                    run(self, rows);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softplus_is_accurate_everywhere() {
        let mut worst = 0.0f64;
        for step in 0..200_000 {
            let x = -40.0 + step as f32 * 0.0004;
            let exact = (x as f64).exp().ln_1p();
            worst = worst.max(((softplus(x) as f64 - exact) / exact).abs());
        }
        assert!(worst < 4e-7, "relative error {worst}");
        // Large time steps pass through, as llama.cpp's do.
        for x in [20.5f32, 50.0, 1e4] {
            assert_eq!(softplus(x), x);
        }
    }
}
