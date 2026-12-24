//! The weights of hyper-connections. Their settings are in
//! `config/hyper.rs`, and the math is in `forward/hyper.rs`.

use crate::error::Result;
use crate::gguf::Gguf;

use super::config::{Config, Hyper, Merge, Mixing};
use super::weights::{Linear, vector, whole};

/// One place where a half of a block reads the residual streams and writes
/// to them.
pub struct HyperSite {
    /// Maps all streams of a token, end to end and normalized together, to
    /// what the weights are made of: one to read each stream with, one to
    /// write it with and, when the streams mix, one for each pair of them.
    /// `None` where the weights are the same for every token.
    pub map: Option<Linear>,
    /// Added to the map's outputs after they are scaled, one per output. The
    /// weights themselves where there is no map.
    pub base: Vec<f32>,
    /// What each of the kinds of outputs is scaled by.
    pub scale: Vec<f32>,
    /// What else there is where every channel has a weight of its own. The
    /// map then leads down to what these weights are made of.
    pub channels: Option<ChannelWeights>,
}

/// What a half has to read every channel of every stream with a weight.
pub struct ChannelWeights {
    /// The gains of the streams' norms, stream after stream.
    pub norm: Vec<f32>,
    /// Makes the weights of what the site's map puts out.
    pub up: Linear,
    /// Makes the weights to write each stream with of what that map reads.
    /// `None` for the output, which only reads.
    pub write: Option<Linear>,
}

/// The hyper-connections of a model.
pub struct HyperWeights {
    /// Those of each block: around attention, then around the feed-forward
    /// network if there is one.
    pub layers: Vec<(HyperSite, Option<HyperSite>)>,
    /// The weights that experts read the streams with as they were before the
    /// block, in the blocks whose experts do.
    pub early: Vec<Option<Vec<f32>>>,
    /// Where the output reads the streams, when it has weights of its own.
    /// It only reads.
    pub head: Option<HyperSite>,
}

impl HyperSite {
    /// Binds the site whose tensors start with `prefix`, the half of a block
    /// or the output, by the names that DeepSeek V4's files have for them.
    fn bind(file: &Gguf, prefix: &str, d: usize, hyper: &Hyper, half: bool) -> Result<HyperSite> {
        let (n, rank) = (hyper.streams, hyper.rank);
        let name = |part: &str| format!("{prefix}_{part}");
        if hyper.mixing == Mixing::Fixed {
            let mut base = vector(file, &name("read.weight"), n)?;
            if half {
                base.extend(vector(file, &name("write.weight"), n)?);
                base.extend(vector(file, &name("mix.weight"), n * n)?);
            }
            return Ok(HyperSite {
                map: None,
                base,
                scale: Vec::new(),
                channels: None,
            });
        }
        if rank == 0 {
            let (kinds, outputs) = match hyper.mixing {
                _ if !half => (1, n),
                Mixing::None | Mixing::Fixed => (2, hyper.outputs()),
                Mixing::Sinkhorn { .. } => (3, hyper.outputs()),
                // The last one says how far the matrix is from keeping
                // streams.
                Mixing::Helmert => (4, hyper.outputs()),
            };
            return Ok(HyperSite {
                map: Some(whole(file, &name("fn"), outputs, n * d)?),
                base: vector(file, &name("base.weight"), outputs)?,
                scale: vector(file, &name("scale.weight"), kinds)?,
                channels: None,
            });
        }
        // Where channels are weighed, two of the maps may be one.
        let fused = file.tensor(&name("down_inject.weight")).is_some();
        let (map, write) = if half && fused {
            let both = whole(file, &name("down_inject"), rank + n, n * d)?;
            (both.part(0, rank), Some(both.part(rank, n)))
        } else {
            let write = match half {
                true => Some(whole(file, &name("inject"), n, n * d)?),
                false => None,
            };
            (whole(file, &name("down"), rank, n * d)?, write)
        };
        Ok(HyperSite {
            map: Some(map),
            base: Vec::new(),
            scale: Vec::new(),
            channels: Some(ChannelWeights {
                norm: vector(file, &name("norm.weight"), n * d)?,
                up: whole(file, &name("up"), n * d, rank)?,
                write,
            }),
        })
    }
}

impl HyperWeights {
    /// Binds the hyper-connections of every block.
    pub(super) fn bind(file: &Gguf, config: &Config, hyper: &Hyper) -> Result<HyperWeights> {
        let site = |prefix: &str, half| HyperSite::bind(file, prefix, config.n_embd, hyper, half);
        let mut layers = Vec::with_capacity(config.n_layer);
        let mut early = Vec::with_capacity(config.n_layer);
        for (index, layer) in config.layers.iter().enumerate() {
            let half = |half: &str| site(&format!("blk.{index}.hc_{half}"), true);
            let second = match layer.bare {
                true => None,
                false => Some(half("ffn")?),
            };
            layers.push((half("attn")?, second));
            let part = |part: &str| format!("blk.{index}.{part}.weight");
            let reads = config.routing.is_some_and(|routing| routing.early)
                && file.tensor(&part("ffn_gate_inp")).is_some();
            early.push(match reads {
                true => Some(vector(file, &part("hc_moe_read"), hyper.streams)?),
                false => None,
            });
        }
        Ok(HyperWeights {
            layers,
            early,
            head: match (hyper.merge, hyper.mixing) {
                (Merge::Learned, Mixing::Fixed) => Some(site("hc_head", false)?),
                (Merge::Learned, _) => Some(site("output_hc", false)?),
                (Merge::Mean | Merge::Last, _) => None,
            },
        })
    }
}
