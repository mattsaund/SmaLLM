//! Which layers go to which GPU.

use std::ops::Range;

use super::bind::{bind_layer, bind_norm};
use super::cache::LayerShape;
use super::load::Loader;
use super::mixers::mixer_width;
use super::record::{expert_slots, expert_tile};
use super::runner::widest_window;
use super::states::StateLayout;
use super::support::{layer_lacks, model_lacks};
use crate::error::{Error, Result};
use crate::gpu::DeviceInfo;
use crate::model::Model;
use crate::model::config::Config;
use crate::model::kv::CHUNK_POSITIONS;
use crate::model::rope::RopeTables;
use crate::model::weights::FeedForward;

/// The most bytes of one block of weights that this reckons with.
const BLOCK: u64 = 1 << 30;

/// A part of the model on a device.
pub struct Share {
    pub info: DeviceInfo,
    pub layers: Range<usize>,
}

/// What the parts of a model take, in bytes of device memory.
struct Needs {
    /// Each layer's weights, and its cache for a whole context.
    layers: Vec<u64>,
    /// The output matrix and its norm.
    output: u64,
    /// What a device needs to work in.
    buffers: u64,
}

impl Needs {
    /// Bytes of the weights and caches of some layers, and of the output when
    /// they are the last.
    fn weights(&self, layers: &Range<usize>) -> u64 {
        let output = match layers.end == self.layers.len() {
            true => self.output,
            false => 0,
        };
        self.layers[layers.clone()].iter().sum::<u64>() + output
    }

    /// Bytes that some layers take on one device.
    fn of(&self, layers: &Range<usize>) -> u64 {
        self.weights(layers) + self.buffers
    }
}

/// Plans which layers the devices run: the last ones, as many as fit, or as
/// many as `wanted` says. Empty when none fits.
pub fn plan(
    model: &Model,
    devices: &[DeviceInfo],
    wanted: Option<usize>,
    n_ctx: usize,
    batch: usize,
    rope: &RopeTables,
) -> Result<Vec<Share>> {
    let (c, weights) = (model.config(), model.weights());
    let unsupported = |what: &str| Error::unsupported(format!("{what}, on a GPU"));
    if let Some(what) = model_lacks(c, weights) {
        return Err(unsupported(what));
    }
    if !model.adapters().is_empty() {
        return Err(unsupported("adapters"));
    }
    // The last layers, as far as the GPU knows them and a cut is possible.
    // Metal has no shaders for experts and recurrent blocks yet.
    let ported = devices.iter().all(|info| info.backend != "Metal");
    let mut first = c.n_layer;
    let mut lacks = None;
    for (index, layer) in weights.layers.iter().enumerate().rev() {
        lacks = layer_lacks(c, layer, &c.layers[index], ported);
        if lacks.is_some() {
            break;
        }
        first = index;
    }
    let first = (first..=c.n_layer)
        .find(|&cut| may_cut(c, cut))
        .unwrap_or(c.n_layer);
    if let (Some(what), true) = (lacks, first == c.n_layer) {
        return Err(unsupported(what));
    }
    let needs = needs(model, n_ctx, batch, rope, ported);
    if let Some(wanted) = wanted {
        // The caller knows better than what is reckoned here.
        let cut = c.n_layer - wanted.min(c.n_layer - first);
        let cut = (cut..=c.n_layer)
            .find(|&cut| may_cut(c, cut))
            .unwrap_or(c.n_layer);
        return Ok(split(c, &needs, devices, cut..c.n_layer));
    }
    // What fits on one device runs on one: the hidden state does not have to
    // travel then.
    for info in devices {
        if needs.of(&(first..c.n_layer)) <= budget(info) {
            return Ok(split(
                c,
                &needs,
                std::slice::from_ref(info),
                first..c.n_layer,
            ));
        }
    }
    // As many layers as fit on all of them.
    for cut in (first..c.n_layer).filter(|&cut| may_cut(c, cut)) {
        let shares = split(c, &needs, devices, cut..c.n_layer);
        let fits = |share: &Share| needs.of(&share.layers) <= budget(&share.info);
        if shares.iter().all(fits) {
            return Ok(shares);
        }
    }
    Ok(Vec::new())
}

/// Bytes that may be taken on a device. A part stays free for what the cache
/// of other conversations, and everyone else, needs.
fn budget(info: &DeviceInfo) -> u64 {
    info.available
        .saturating_sub((info.memory / 20).max(128 << 20))
}

/// Whether the layers from `cut` on can be on other devices than those before
/// it. Not when one of them reads the cache of an earlier one.
fn may_cut(config: &Config, cut: usize) -> bool {
    let after = config.layers.iter().skip(cut);
    after
        .flat_map(|layer| layer.kv_source)
        .all(|source| source >= cut)
}

/// Splits layers among devices, in proportion to what there is room for.
fn split(
    config: &Config,
    needs: &Needs,
    devices: &[DeviceInfo],
    layers: Range<usize>,
) -> Vec<Share> {
    let mut shares = Vec::new();
    let mut start = layers.start;
    for (at, info) in devices.iter().enumerate() {
        let room = |info: &DeviceInfo| budget(info).max(1) as f64;
        let all: f64 = devices[at..].iter().map(room).sum();
        let part = room(info) / all;
        let left = needs.weights(&(start..layers.end)) as f64;
        // The layers whose end is closest to this device's part.
        let distance = |end: &usize| {
            let own = needs.weights(&(start..*end)) as f64;
            ((own - part * left).abs() * 1e3) as u64
        };
        let ends = (start..=layers.end).filter(|&end| may_cut(config, end));
        let end = match at + 1 == devices.len() {
            true => layers.end,
            false => ends.min_by_key(distance).unwrap_or(layers.end),
        };
        if end > start {
            shares.push(Share {
                info: info.clone(),
                layers: start..end,
            });
        }
        start = end;
    }
    shares
}

/// What the parts of a model take.
fn needs(model: &Model, n_ctx: usize, batch: usize, rope: &RopeTables, ported: bool) -> Needs {
    let (config, weights) = (model.config(), model.weights());
    // Metal is the device whose kernels are not all ported, and the one that
    // reads weights in the file's own formats.
    let native = !ported;
    let chunks = n_ctx.div_ceil(CHUNK_POSITIONS).max(1) as u64;
    let rows = batch.next_multiple_of(256);
    // What experts sort their rows into, at most.
    let mut experts = 0;
    let states = StateLayout::new(config, 0..config.n_layer);
    let layers = weights.layers.iter().enumerate().map(|(index, layer)| {
        let spec = &config.layers[index];
        if layer_lacks(config, layer, spec, ported).is_some() {
            return 0;
        }
        if let FeedForward::Experts(w) = &layer.ffn {
            let pairs = rows * spec.experts_used;
            let slots = expert_slots(pairs, w.count(), expert_tile(pairs, w.count()));
            let floats = slots * (config.n_embd + 3 * w.up.rows / 2) + pairs * 8;
            experts = experts.max(floats);
        }
        let mut loader = Loader::default();
        bind_layer(&mut loader, index, layer, spec, rope);
        let shape = LayerShape {
            layer: index,
            heads: spec.n_head_kv,
            head_dim: spec.head_dim,
            window: widest_window(config, index),
        };
        let cache = match spec.owns_kv() {
            true => shape.bytes() * chunks,
            false => 0,
        };
        // A conversation's states, with the copies that are saved of them.
        loader.total(BLOCK, native) + cache + states.layer_bytes(index)
    });
    let layers = layers.collect();
    let mut loader = Loader::default();
    bind_norm(&mut loader, &weights.output_norm);
    loader.matrix(&weights.output);
    // The buffers of a batch, reckoned from the widest rows.
    let width = config
        .n_embd
        .max(config.max_q_dim())
        .max(mixer_width(config));
    let wide = config
        .layers
        .iter()
        .map(|layer| layer.n_ff)
        .max()
        .unwrap_or(0);
    let floats = rows * (10 * width + 3 * wide / 2) + 16 * config.n_vocab + experts;
    Needs {
        layers,
        output: loader.total(BLOCK, native),
        buffers: 4 * floats as u64 + (16 << 20),
    }
}
