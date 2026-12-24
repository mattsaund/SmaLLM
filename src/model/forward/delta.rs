//! Delta nets: linear attention with a state that forgets and is corrected.
//!
//! A block projects the normalized hidden state `h` to queries, keys and
//! values, and runs each of their channels through a short convolution over
//! the last few positions. Each head keeps a square matrix `S`, which maps
//! keys to values. A token first decays it, then moves what it answers for
//! the token's key toward the token's value, and then reads it with the
//! token's query. In the gated delta nets of Qwen3-Next and Qwen3.5:
//!
//! ```text
//! q k v  = silu(conv(h * Wqkv))            q and k of unit length per head
//! S      = S * exp(a * softplus(h * Walpha + bias))
//! S      = S + beta * (v - S k) k^T        beta = sigmoid(h * Wbeta)
//! y      = S q / sqrt(width)
//! mix    = norm(y) * silu(h * Wz) * Wout       a sigmoid in Qwen 4 Exp
//! ```
//!
//! Kimi's delta attention (Kimi Linear, Ling 3) differs in two places. Every
//! element of the keys decays by a factor of its own, so each column of `S`
//! does, and the gate on the output is a sigmoid:
//!
//! ```text
//! x      = h * Wf + bias                   one per element of the keys
//! S      = S * exp(a * softplus(x))        or exp(bound * sigmoid(a * x))
//! mix    = norm(y) * sigmoid(h * Wg) * Wout
//! ```
//!
//! Its queries, keys and values have maps and convolutions of their own. `Wf`
//! and `Wg` may be products of two narrow matrices. In Raon 1, what a token
//! writes goes through a gate of its own, and only what it erases through
//! beta.
//!
//! NemoChonk's delta products correct `S` several times for a token, each time
//! with a key, a value and a beta of its own, so that it moves in as many
//! directions. The decay comes before the first correction, and the query reads
//! after the last. Values are half as wide as keys, and the gate comes before
//! the norm, which has gains for every head:
//!
//! ```text
//! S      = S * exp(max(a * softplus(h * Walpha + bias), floor))
//! S      = S + beta_i * (v_i - S k_i) k_i^T        for i = 1, 2, 3
//! mix    = norm((S q / sqrt(width)) * silu(h * Wg)) * Wout
//! ```
//!
//! The scan is sequential over positions but independent between heads, so
//! the threads split it by heads, and each runs every token of the batch
//! through its heads one at a time. A head's matrix, 64 KB at a width of
//! 128, then stays in the core's cache.
//!
//! The state lives in the session's [`RecurrentState`]: per block, the
//! convolutions' inputs at the last `conv_kernel - 1` positions, then each
//! head's matrix, one row per element of the value.
//!
//! [`RecurrentState`]: crate::model::recurrent::RecurrentState

use std::ops::Range;

use super::mamba::{active_rows, convolve_part, softplus, split};
use super::{LayerRun, Pass, Phase, SharedOutput, rms_norm_in_place};
use crate::kernels::{Kernels, exp_approx};
use crate::model::config::{Decay, DeltaKind, DeltaNet, Mixer};
use crate::model::matmul::Target;
use crate::model::recurrent::{move_on, take};
use crate::model::weights::{DeltaGates, DeltaWeights, Linear};
use crate::threads::ThreadPool;

/// Buffers of the delta nets, sized for a full batch. Empty for models
/// without them.
#[derive(Default)]
pub(super) struct DeltaScratch {
    /// The convolutions' inputs, for each input map: the saved ones, then one
    /// row per token.
    history: Vec<f32>,
    /// Their outputs, for each input map one row per token.
    signal: Vec<f32>,
    /// What each head's corrections and decays are made of: the betas of all
    /// heads and tokens, then the alphas. In Kimi's, the scan replaces the
    /// alphas with the decays.
    gates: Vec<f32>,
    /// The same for models that store them in another order.
    ordered: Vec<f32>,
    /// How much further each token opens its write gates, where it does.
    writes: Vec<f32>,
    /// What maps in low-rank form compute first.
    low: Vec<f32>,
    /// The output gate of each active token, then the gated output.
    z: Vec<f32>,
    /// The scan's output for each active token.
    y: Vec<f32>,
}

impl DeltaScratch {
    /// Buffers for batches of `batch` tokens through blocks of this shape.
    pub fn new(shape: &DeltaNet, batch: usize) -> DeltaScratch {
        let (rows, channels) = (shape.conv_kernel - 1, shape.conv_channels());
        let (ordered, low) = match shape.kind {
            DeltaKind::Gated => (2 * shape.heads, 0),
            DeltaKind::Kimi { .. } => (0, 2 * shape.rank),
            DeltaKind::Products { .. } => (0, 0),
        };
        DeltaScratch {
            history: vec![0.0; (rows + batch) * channels],
            signal: vec![0.0; batch * channels],
            gates: vec![0.0; batch * (shape.betas() + shape.decays())],
            ordered: vec![0.0; batch * ordered],
            writes: Vec::new(),
            low: vec![0.0; batch * low],
            z: vec![0.0; batch * shape.value_dim()],
            y: vec![0.0; batch * shape.value_dim()],
        }
    }
}

/// Where the queries, the keys or the values lie in the convolved signal.
#[derive(Clone, Copy)]
struct Lane {
    /// Where the first token's are, and the distance to the next one's.
    first: usize,
    stride: usize,
    /// How wide they are, all heads together.
    width: usize,
}

impl Lane {
    /// The lanes of the queries, keys and values of `count` tokens. They are
    /// side by side in a token's row when one map yields them, and otherwise
    /// one after the other, each with rows of its own. Where a token has
    /// several keys and values, all heads' of the first come first.
    fn of(shape: &DeltaNet, side_by_side: bool, count: usize) -> [Lane; 3] {
        let (key_dim, updates) = (shape.key_heads * shape.width, shape.updates());
        let mut before = 0;
        [key_dim, updates * key_dim, updates * shape.value_dim()].map(|width| {
            let lane = match side_by_side {
                true => Lane {
                    first: before,
                    stride: shape.conv_channels(),
                    width,
                },
                false => Lane {
                    first: before * count,
                    stride: width,
                    width,
                },
            };
            before += width;
            lane
        })
    }

    /// Where token `token`'s start.
    fn at(&self, token: usize) -> usize {
        self.first + token * self.stride
    }
}

impl Pass<'_, '_> {
    /// A delta net. Reads the normalized inputs in `h`, folds every token
    /// into the block's state, and leaves the block's output for the active
    /// rows at the start of `h`.
    pub(super) fn delta_net(
        &mut self,
        run: &LayerRun,
        w: &DeltaWeights,
        h: &mut [f32],
        s: &mut DeltaScratch,
    ) {
        let Mixer::DeltaNet(shape) = run.spec.mixer else {
            unreachable!("delta weights belong to a delta net");
        };
        let (kernels, pool) = (self.engine.kernels, self.engine.pool);
        let (d, eps) = (self.config.n_embd, self.config.norm_eps);
        let (count, n_active) = (self.count, run.active.len());
        let (rows, channels, heads) = (shape.conv_kernel - 1, shape.conv_channels(), shape.heads);
        let (value_dim, decays) = (shape.value_dim(), shape.decays());
        let corrections = shape.betas();

        // The queries, keys and values of every token go into the
        // convolutions' histories, after the saved inputs. The state needs
        // the gates of every token too, the output gate only active ones.
        let history = &mut s.history[..(rows + count) * channels];
        let gates = &mut s.gates[..count * (corrections + decays)];
        let z = &mut s.z[..n_active * value_dim];
        let mut kept = Vec::with_capacity(6);
        let mut queried = Vec::with_capacity(1);
        if let Some(write) = &w.write {
            s.writes.resize(count * heads, 0.0);
            kept.push(Target::new(write, &mut s.writes));
        }
        let mut rest = &mut *history;
        for input in &w.inputs {
            let width = input.map.rows;
            let own = take(&mut rest, (rows + count) * width);
            kept.push(Target::new(&input.map, &mut own[rows * width..]));
        }
        let (betas, alphas) = gates.split_at_mut(count * corrections);
        // Maps in low-rank form take a second multiply. What the first gives
        // lies in `low`: a row per token for the decays, then one per active
        // token for the output gate.
        let mut low = &mut s.low[..];
        let mut low_rows = 0;
        let mut first_low = 0;
        match &w.gates {
            DeltaGates::Apart(beta, alpha) => {
                kept.push(Target::new(beta, betas));
                match &alpha.down {
                    Some(down) => {
                        kept.push(Target::new(down, take(&mut low, count * down.rows)));
                        low_rows += count;
                        first_low = count;
                    }
                    None => kept.push(Target::new(&alpha.up, &mut *alphas)),
                }
            }
            DeltaGates::Grouped(both) => {
                kept.push(Target::new(both, &mut s.ordered[..count * 2 * heads]));
            }
        }
        match &w.z.down {
            Some(down) => {
                queried.push(Target::new(down, take(&mut low, n_active * down.rows)));
                low_rows += n_active;
            }
            None => queried.push(Target::new(&w.z.up, &mut *z)),
        }
        self.project(h, run, kept, queried);
        if low_rows > 0 {
            let mut up = Vec::with_capacity(2);
            let mut rank = 0;
            if let DeltaGates::Apart(_, alpha) = &w.gates {
                if alpha.down.is_some() {
                    rank = alpha.up.matrix.cols;
                    up.push(Target {
                        linear: &alpha.up,
                        out: &mut *alphas,
                        inputs: Some(0..count),
                    });
                }
            }
            if w.z.down.is_some() {
                rank = w.z.up.matrix.cols;
                up.push(Target {
                    linear: &w.z.up,
                    out: &mut *z,
                    inputs: Some(first_low..first_low + n_active),
                });
            }
            self.multiply(&s.low[..low_rows * rank], rank, &mut up);
        }
        self.lap(Phase::Project);
        if let DeltaGates::Grouped(_) = &w.gates {
            // Each key head's betas, then its alphas.
            let per_key = heads / shape.key_heads;
            for (token, row) in s.ordered[..count * 2 * heads]
                .chunks_exact(2 * heads)
                .enumerate()
            {
                for (group, both) in row.chunks_exact(2 * per_key).enumerate() {
                    let at = token * heads + group * per_key;
                    s.gates[at..at + per_key].copy_from_slice(&both[..per_key]);
                    let at = count * heads + at;
                    s.gates[at..at + per_key].copy_from_slice(&both[per_key..]);
                }
            }
        }

        let signal = &mut s.signal[..count * channels];
        for part in self.parts.iter_mut() {
            let block = part.context.recurrent.block(run.index);
            let (tokens, kept) = (part.rows.len(), &mut block.kept.inputs);
            let state = &mut block.state[..rows * channels];
            let mut before = 0;
            for input in &w.inputs {
                let width = input.map.rows;
                let saved = &mut state[rows * before..][..rows * width];
                move_on(saved, kept.array(before, width, block.certain));
                before += width;
            }
            let mut later = match block.guesses {
                true => kept.room(tokens, channels),
                false => &mut [],
            };
            let (mut history, mut signal, mut state) = (&mut *history, &mut *signal, state);
            for input in &w.inputs {
                let width = input.map.rows;
                let kernel = (&input.conv[..], &w.conv_bias[..width]);
                let inputs = take(&mut history, (rows + count) * width);
                let outputs = take(&mut signal, count * width);
                let saved = take(&mut state, rows * width);
                let later = block.guesses.then(|| take(&mut later, tokens * width));
                let kept = (saved, later);
                convolve_part(pool, &part.rows, inputs, kernel, 1, kept, outputs);
            }
        }

        // Queries and keys have unit length per head.
        let lanes = Lane::of(&shape, w.inputs.len() == 1, count);
        for lane in &lanes[..2] {
            for token in 0..count {
                let from = lane.at(token);
                let row = &mut signal[from..from + lane.width];
                for head in row.chunks_exact_mut(shape.width) {
                    let scale = 1.0 / (kernels.sum_squares(head) + shape.unit_eps).sqrt();
                    head.iter_mut().for_each(|value| *value *= scale);
                }
            }
        }
        let gates = &mut s.gates[..count * (corrections + decays)];
        let (betas, alphas) = gates.split_at_mut(count * corrections);
        let y = &mut s.y[..n_active * value_dim];
        for part in self.parts.iter_mut() {
            let tokens = part.rows.clone();
            let of = |width: usize| tokens.start * width..tokens.end * width;
            let (active, outputs) = active_rows(&tokens, &run.active);
            let block = part.context.recurrent.block(run.index);
            let scan = Scan {
                kernels,
                shape,
                signal: &*signal,
                lanes: lanes.map(|lane| Lane {
                    first: lane.at(tokens.start),
                    ..lane
                }),
                betas: &betas[of(corrections)],
                writes: w.write.as_ref().map(|_| &s.writes[of(heads)]),
                rates: &w.rates,
                alpha_bias: &w.alpha_bias,
                count: tokens.len(),
                active,
                guesses: block.guesses,
            };
            // The keys and values that were kept, then the betas, what the
            // decays are made of or the decays themselves, and the writes.
            let kept = &block.kept.scan;
            let [_, keys, values] = lanes.map(|lane| lane.width);
            let both = keys + values;
            let lane = |first, width| Lane {
                first,
                stride: width,
                width,
            };
            let before = both + corrections + decays;
            let writes = |_: &Linear| kept.array(before, heads, block.certain);
            let certain = Scan {
                signal: kept.array(0, both, kept.count()),
                // Nothing is read from the state for them, so any query does.
                lanes: [
                    lane(0, keys),
                    lane(0, keys),
                    lane(kept.count() * keys, values),
                ],
                betas: kept.array(both, corrections, block.certain),
                writes: w.write.as_ref().map(writes),
                count: block.certain,
                active: 0..0,
                guesses: false,
                ..scan
            };
            let factors = kept.array(both + corrections, decays, block.certain);
            let alphas = &mut alphas[of(decays)];
            let state = &mut block.state[rows * channels..];
            let y = &mut y[outputs.start * value_dim..outputs.end * value_dim];
            scan.run((&certain, factors), pool, alphas, state, y);
            if block.guesses {
                let written = scan.writes.unwrap_or(&[]);
                let width = before + written.len() / tokens.len();
                let mut room = block.kept.scan.room(tokens.len(), width);
                for lane in &lanes[1..] {
                    let rows = take(&mut room, tokens.len() * lane.width);
                    for (row, token) in rows.chunks_exact_mut(lane.width).zip(tokens.clone()) {
                        row.copy_from_slice(&signal[lane.at(token)..][..lane.width]);
                    }
                }
                for rows in [scan.betas, alphas, written] {
                    take(&mut room, rows.len()).copy_from_slice(rows);
                }
            }
        }

        // The output of each head, normalized, under its gate. That of delta
        // products is normalized after the gate.
        let products = matches!(shape.kind, DeltaKind::Products { .. });
        if products {
            kernels.silu_mul(z, y);
        }
        let outputs = if products { &mut *z } else { &mut *y };
        let gains = w.norm.chunks_exact(shape.value_width).cycle();
        for (head, gain) in outputs.chunks_exact_mut(shape.value_width).zip(gains) {
            rms_norm_in_place(kernels, head, gain, eps);
        }
        if products {
            // The gate is in there.
        } else if shape.sigmoid {
            for (gate, &value) in z.iter_mut().zip(y.iter()) {
                *gate = value / (1.0 + exp_approx(-*gate));
            }
        } else {
            kernels.silu_mul(z, y);
        }
        self.lap(Phase::Attention);
        self.multiply(
            z,
            value_dim,
            &mut [Target::new(&w.out, &mut h[..n_active * d])],
        );
        self.lap(Phase::AttentionOut);
    }
}

/// What a scan over one conversation's tokens reads. Every thread shares it.
struct Scan<'a> {
    kernels: &'static Kernels,
    shape: DeltaNet,
    /// The convolved queries, keys and values of the batch, and where those
    /// of this conversation are.
    signal: &'a [f32],
    lanes: [Lane; 3],
    /// Each head's correction for every token, before the sigmoid.
    betas: &'a [f32],
    /// How much further it opens the gate it writes by, where it does.
    writes: Option<&'a [f32]>,
    /// Each head's decay rate, and the bias on what the decays are made of.
    rates: &'a [f32],
    alpha_bias: &'a [f32],
    /// Tokens of the conversation.
    count: usize,
    /// Tokens whose output is wanted.
    active: Range<usize>,
    /// Whether the state is to stay without the tokens. They go through a copy
    /// of one head's matrix at a time, which stays in the core's cache.
    guesses: bool,
}

impl Scan<'_> {
    /// Runs every token through every head's matrix in `state`, and writes
    /// the active tokens' outputs to `y`. `alphas` is what the decays are
    /// made of. In Kimi's, the decays take its place. The state takes in the
    /// tokens of `certain` first, which come with theirs.
    fn run(
        &self,
        (certain, factors): (&Scan, &[f32]),
        pool: &ThreadPool,
        alphas: &mut [f32],
        state: &mut [f32],
        y: &mut [f32],
    ) {
        let (width, heads) = (self.shape.width, self.shape.heads);
        let (matrix, value_width) = (self.shape.matrix(), self.shape.value_width);
        let alphas = SharedOutput(alphas.as_mut_ptr());
        let states = SharedOutput(state.as_mut_ptr());
        let outputs = SharedOutput(y.as_mut_ptr());
        // Decays of one per element cost an exponential each, and a pass over
        // the matrix of their own.
        let passes = match self.shape.kind {
            DeltaKind::Gated => 2,
            DeltaKind::Kimi { .. } => 3,
            DeltaKind::Products { updates, .. } => 2 * updates,
        };
        let count = certain.count + self.count;
        split(pool, heads, passes * count * matrix, &|range| {
            let mut copy = Vec::new();
            for head in range {
                // SAFETY: each piece updates the matrices of its own heads,
                // and writes their outputs and decays only.
                let mut state = unsafe { states.slice(head * matrix, matrix) };
                for token in 0..certain.count {
                    let at = token * heads + head;
                    match self.shape.kind {
                        DeltaKind::Gated | DeltaKind::Products { .. } => {
                            certain.gated(head, token, factors[at], state, None)
                        }
                        DeltaKind::Kimi { .. } => {
                            let decays = &factors[at * width..][..width];
                            certain.kimi(head, token, decays, state, None);
                        }
                    }
                }
                if self.guesses {
                    copy.clear();
                    copy.extend_from_slice(state);
                    state = &mut copy;
                }
                for token in 0..self.count {
                    let out = match self.active.contains(&token) {
                        true => {
                            let row = (token - self.active.start) * heads;
                            let at = (row + head) * value_width;
                            // SAFETY: as above.
                            Some(unsafe { outputs.slice(at, value_width) })
                        }
                        false => None,
                    };
                    match self.shape.kind {
                        DeltaKind::Gated | DeltaKind::Products { .. } => {
                            // SAFETY: as above.
                            let alpha = unsafe { alphas.slice(token * heads + head, 1) };
                            self.gated(head, token, alpha[0], state, out);
                        }
                        DeltaKind::Kimi { decay } => {
                            let at = (token * heads + head) * width;
                            // SAFETY: as above.
                            let decays = unsafe { alphas.slice(at, width) };
                            self.decays(head, decay, decays);
                            self.kimi(head, token, decays, state, out);
                        }
                    }
                }
            }
        });
    }

    /// The query, key and value of a head for a token, and how far the token
    /// corrects its matrix. `update` is the number of the correction, which
    /// has a key, a value and a beta of its own.
    fn inputs(&self, head: usize, token: usize, update: usize) -> (&[f32], &[f32], &[f32], f32) {
        let (shape, width) = (self.shape, self.shape.width);
        let of = |lane: usize, head: usize, width: usize| {
            &self.signal[self.lanes[lane].at(token) + head * width..][..width]
        };
        let (query, value) = (shape.key_head(head), update * shape.heads + head);
        let key = update * shape.key_heads + query;
        let beta = 1.0 / (1.0 + (-self.betas[token * shape.betas() + value]).exp());
        (
            of(0, query, width),
            of(1, key, width),
            of(2, value, shape.value_width),
            beta,
        )
    }

    /// One token of a gated delta net, or of delta products, through one
    /// head's matrix.
    fn gated(
        &self,
        head: usize,
        token: usize,
        alpha: f32,
        state: &mut [f32],
        mut out: Option<&mut [f32]>,
    ) {
        let width = self.shape.width;
        let scale = 1.0 / (width as f32).sqrt();
        let floor = match self.shape.kind {
            DeltaKind::Products { floor, .. } => floor,
            _ => f32::NEG_INFINITY,
        };
        let exponent = self.rates[head] * softplus(alpha + self.alpha_bias[head]);
        let mut decay = exponent.max(floor).exp();
        // Each correction reads as well, and the last one's stays.
        for update in 0..self.shape.updates() {
            let (q, k, v, beta) = self.inputs(head, token, update);
            for (index, (row, &v)) in state.chunks_exact_mut(width).zip(v).enumerate() {
                let known = decay * self.kernels.dot(row, k);
                let gain = beta * (v - known);
                let read = self.kernels.scan_row(row, k, q, decay, gain);
                if let Some(out) = &mut out {
                    out[index] = read * scale;
                }
            }
            decay = 1.0;
        }
    }

    /// Turns what one head's decays are made of, for one token, into the
    /// factors.
    fn decays(&self, head: usize, decay: Decay, alphas: &mut [f32]) {
        let (width, rate) = (self.shape.width, self.rates[head]);
        let bias = &self.alpha_bias[head * width..(head + 1) * width];
        match decay {
            Decay::Softplus => {
                for (value, bias) in alphas.iter_mut().zip(bias) {
                    *value = exp_approx(rate * softplus(*value + bias));
                }
            }
            // The exponential of a softplus below zero is a sigmoid.
            Decay::Inside => {
                for (value, bias) in alphas.iter_mut().zip(bias) {
                    *value = 1.0 / (1.0 + exp_approx(rate * (*value + bias)));
                }
            }
            Decay::Bounded(bound) => {
                for (value, bias) in alphas.iter_mut().zip(bias) {
                    let x = rate * (*value + bias);
                    *value = exp_approx(bound / (1.0 + exp_approx(-x)));
                }
            }
        }
    }

    /// How much of a value a token writes for each part that it erases.
    fn writes(&self, head: usize, token: usize) -> f32 {
        let at = token * self.shape.heads + head;
        self.writes.map_or(1.0, |writes| {
            let beta = self.betas[at];
            (softplus(-beta) - softplus(-(beta + writes[at]))).exp()
        })
    }

    /// One token of Kimi's delta attention through one head's matrix.
    fn kimi(
        &self,
        head: usize,
        token: usize,
        decays: &[f32],
        state: &mut [f32],
        mut out: Option<&mut [f32]>,
    ) {
        let width = self.shape.width;
        let scale = 1.0 / (width as f32).sqrt();
        let (q, k, v, beta) = self.inputs(head, token, 0);
        let writes = self.writes(head, token);
        for (index, (row, &v)) in state.chunks_exact_mut(width).zip(v).enumerate() {
            let known = self.kernels.decay_row(row, decays, k);
            let gain = beta * (v * writes - known);
            let read = self.kernels.scan_row(row, k, q, 1.0, gain);
            if let Some(out) = &mut out {
                out[index] = read * scale;
            }
        }
    }
}
