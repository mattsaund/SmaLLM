//! Where the time of a session's forward passes goes.

use std::time::{Duration, Instant};

/// The stages of a forward pass that [`Profile`] times separately.
///
/// Convolution blocks are timed with the attention stages: their input
/// projection as `Project`, the convolution as `Attention` and their output
/// projection as `AttentionOut`. Mamba blocks are timed the same way, with
/// their scan as `Attention`. RWKV blocks too, with the state update as
/// `Attention` and the work between projections and update as `Rotate`.
/// Their channel mixing is timed as the feed-forward stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Token embedding lookup and rotary tables.
    Embed,
    /// Normalizations and residual updates.
    Norm,
    /// The query, key and value projections.
    Project,
    /// Per-head norms, rotation and the cache write.
    Rotate,
    /// Scores, softmax and the weighted sum of values.
    Attention,
    /// The attention output projection.
    AttentionOut,
    /// The feed-forward gate and up projections.
    FeedForwardUp,
    /// The gate activation.
    Activation,
    /// The feed-forward down projection.
    FeedForwardDown,
    /// The final norm and the vocabulary projection.
    Logits,
}

impl Phase {
    /// Every phase, in the order a pass runs them.
    pub const ALL: [Phase; 10] = [
        Phase::Embed,
        Phase::Norm,
        Phase::Project,
        Phase::Rotate,
        Phase::Attention,
        Phase::AttentionOut,
        Phase::FeedForwardUp,
        Phase::Activation,
        Phase::FeedForwardDown,
        Phase::Logits,
    ];

    /// A short label for reports.
    pub fn name(self) -> &'static str {
        match self {
            Phase::Embed => "embed",
            Phase::Norm => "norm",
            Phase::Project => "q/k/v projection",
            Phase::Rotate => "rotate + cache",
            Phase::Attention => "attention",
            Phase::AttentionOut => "attention output",
            Phase::FeedForwardUp => "feed-forward up",
            Phase::Activation => "activation",
            Phase::FeedForwardDown => "feed-forward down",
            Phase::Logits => "logits",
        }
    }
}

/// Where the time of a session's forward passes went.
///
/// Off by default. Turn it on with
/// [`Session::set_profiling`](super::Session::set_profiling). The cost is
/// one clock read per stage.
#[derive(Clone, Debug)]
pub struct Profile {
    /// Total time per phase, indexed like [`Phase::ALL`].
    pub phases: [Duration; 10],
    /// Time spent quantizing activations, which is part of the projection
    /// phases above.
    pub quantize: Duration,
    pub(super) last: Instant,
}

impl Profile {
    pub(super) fn new() -> Profile {
        Profile {
            phases: [Duration::ZERO; 10],
            quantize: Duration::ZERO,
            last: Instant::now(),
        }
    }

    /// Time across all phases.
    pub fn total(&self) -> Duration {
        self.phases.iter().sum()
    }
}

/// Charges the time since the previous call to `phase`.
pub(super) fn lap(profile: &mut Option<Profile>, phase: Phase) {
    if let Some(profile) = profile {
        let now = Instant::now();
        profile.phases[phase as usize] += now - profile.last;
        profile.last = now;
    }
}
