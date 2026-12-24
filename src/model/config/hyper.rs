//! Hyper-connections, the settings of models that carry several residual
//! streams. `forward/hyper.rs` has the math.

use super::Config;
use super::meta::Meta;
use crate::error::{Error, Result};

/// The most streams a model may have.
pub const MAX_STREAMS: usize = 16;

/// How the streams of a model with hyper-connections are read, written and
/// mixed. A half of a block (attention, or the feed-forward network) reads a
/// weighted sum of them, and writes its output to each with a weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hyper {
    /// Residual streams.
    pub streams: usize,
    /// Epsilon of the size of all streams that the map's outputs are divided
    /// by.
    pub eps: f32,
    /// Added to each weight a half reads the streams with.
    pub read_floor: f32,
    /// The weights it writes them with are sigmoids times this, plus a floor.
    pub write_scale: f32,
    pub write_floor: f32,
    /// The narrow side of the maps that make a weight for every channel of
    /// every stream, to read it with (Qwen 4 Exp). The streams are then
    /// normalized as they are read, and nothing else has a norm. Zero for one
    /// weight per stream.
    pub rank: usize,
    pub mixing: Mixing,
    pub merge: Merge,
    /// A half reads with the weights that the half before it made, and the
    /// first one reads the first stream alone (DeepSeek V4.1).
    pub lagged: bool,
}

impl Hyper {
    /// What the map of a half makes for a token: the weights to read and to
    /// write the streams with, and those that mix them.
    pub fn outputs(&self) -> usize {
        let n = self.streams;
        match self.mixing {
            Mixing::None => 2 * n,
            Mixing::Fixed | Mixing::Sinkhorn { .. } => 2 * n + n * n,
            Mixing::Helmert => 2 * n + (n - 1) * (n - 1),
        }
    }
}

/// How the streams mix while a half writes to them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mixing {
    /// Each stream keeps what it has (Hy 4).
    None,
    /// By a matrix that the file has. The weights to read and to write with
    /// are in the file too, and nothing depends on the token (NemoChonk).
    Fixed,
    /// By a matrix of positive weights whose rows and columns each add up to
    /// one. The map's outputs become it by a softmax, and then by dividing
    /// the rows and the columns by their sums in turn (Sinkhorn).
    Sinkhorn {
        /// How often the columns are divided.
        rounds: usize,
        /// Added to what is divided by.
        eps: f32,
        /// The map's outputs are clamped to this before the softmax.
        limit: f32,
        /// The softmax is over the streams that mix into one. Otherwise it
        /// is over those that one mixes into.
        over_sources: bool,
    },
    /// By such a matrix that is near the one that keeps every stream (Raon
    /// 1). The map has one output less for a row and for a column than the
    /// matrix, since the rest of a row or a column is what makes it add up to
    /// one. See `forward/hyper.rs`.
    Helmert,
}

/// How the streams become one for the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Merge {
    /// Their average.
    Mean,
    /// Read as a half reads them, by a map of its own.
    Learned,
    /// A sum with the weights that the last half made (DeepSeek V4.1).
    Last,
}

impl Config {
    /// Residual streams are normalized as they are read, in blocks and for the
    /// output, and nothing else is.
    pub fn normed_streams(&self) -> bool {
        self.hyper.is_some_and(|hyper| hyper.rank > 0)
    }
}

impl Meta<'_> {
    /// The settings that every model with hyper-connections has, checked so
    /// that buffers and loops can rely on them.
    pub(super) fn hyper(&self) -> Result<Hyper> {
        let streams = self.required("hyper_connection.count")?;
        if !(2..=MAX_STREAMS).contains(&streams) {
            return Err(Error::format(format!("{streams} residual streams")));
        }
        Ok(Hyper {
            streams,
            eps: self.f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            read_floor: 0.0,
            write_scale: 2.0,
            write_floor: 0.0,
            rank: 0,
            mixing: Mixing::None,
            merge: Merge::Mean,
            lagged: false,
        })
    }

    /// The number added where hyper-connections divide, or to their weights.
    pub(super) fn hyper_eps(&self) -> Result<f32> {
        self.f32("hyper_connection.epsilon")
            .filter(|eps| eps.is_finite() && *eps >= 0.0)
            .ok_or_else(|| Error::format("missing or invalid hyper-connection epsilon"))
    }

    /// The same, for models whose streams mix by Sinkhorn's matrices.
    pub(super) fn sinkhorn(&self, eps: f32, limit: f32, over_sources: bool) -> Result<Mixing> {
        let rounds = self.required("hyper_connection.sinkhorn_iterations")?;
        if rounds > 1 << 10 {
            return Err(Error::format(format!("{rounds} Sinkhorn iterations")));
        }
        Ok(Mixing::Sinkhorn {
            rounds,
            eps,
            limit,
            over_sources,
        })
    }
}
