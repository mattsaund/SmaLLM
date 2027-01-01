//! Which layers go to which GPU.

use std::ops::Range;

use super::adapters::room_between;
use super::bind::{bind_altup_layer, bind_inputs, bind_layer, bind_norm};
use super::cache::LayerShape;
use super::load::Loader;
use super::mixers::mixer_width;
use super::record::{MOST_EXPERT_TILE, expert_slots, expert_tile};
use super::runner::widest_window;
use super::states::StateLayout;
use super::support::{layer_lacks, model_lacks};
use crate::error::{Error, Result};
use crate::gpu::{self, DeviceInfo, DeviceKind, Feature};
use crate::model::Model;
use crate::model::config::Config;
use crate::model::kv::CacheType;
use crate::model::rope::RopeTables;
use crate::model::weights::FeedForward;

/// The most bytes of one block of weights that this reckons with.
pub(super) const BLOCK: u64 = 1 << 30;

/// How many times the rows of a usual batch a card's buffers may have room for. An RTX
/// 4070 reads prompts of 2,000 tokens 7 to 22 percent faster with 2,048 rows than with
/// 512.
const MORE_ROWS: usize = 4;

/// The part of the free memory that the buffers for those may take, as 1 / this.
const SMALL_PART: u64 = 16;

/// What a session asks of the devices.
#[derive(Clone, Copy)]
pub struct Wanted {
    /// How many layers they are to run, or as many as fit.
    pub layers: Option<usize>,
    pub n_ctx: usize,
    /// Rows of a batch.
    pub batch: usize,
    /// What the cache keeps keys and values as.
    pub cache: CacheType,
}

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
    wanted: Wanted,
    rope: &RopeTables,
) -> Result<Vec<Share>> {
    let (c, weights) = (model.config(), model.weights());
    let unsupported = |what: &str| Error::unsupported(format!("{what}, on a GPU"));
    if let Some(what) = model_lacks(c, weights) {
        return Err(unsupported(what));
    }
    let has = |feature| devices.iter().all(|info| gpu::has(info, feature));
    match wanted.cache {
        CacheType::F16 => {}
        CacheType::Q8 | CacheType::Q4 if has(Feature::SmallCache) => {}
        CacheType::Q8 | CacheType::Q4 => {
            return Err(unsupported("a cache of integers, with Metal"));
        }
        CacheType::F32 => return Err(unsupported("a cache of 32-bit floats")),
    }
    // The inputs that layers have of their own are made where the first layer
    // runs, and only that device would have them.
    let devices = match weights.per_layer_inputs {
        Some(_) => &devices[..devices.len().min(1)],
        None => devices,
    };
    let mut tensors = model.gguf().tensors().iter();
    if tensors.any(|tensor| tensor.fold.is_some()) {
        return Err(unsupported("weights that are stored folded"));
    }
    // The last layers, as far as the GPU knows them and a cut is possible.
    // A control vector adds to the output of blocks.
    let adapters = model.adapters();
    let steered = |index| adapters.direction(index).is_some() && !has(Feature::Steering);
    // So does what LoRA adapters add to the products of any layer.
    if !adapters.is_empty() {
        if !has(Feature::Adapters) {
            return Err(unsupported("adapters, with Metal"));
        }
        if c.logit_softcap != 0.0 && !adapters.of(&weights.output.matrix).is_empty() {
            return Err(unsupported("adapters of an output with a cap"));
        }
    }
    let mut first = c.n_layer;
    let mut lacks = None;
    for (index, layer) in weights.layers.iter().enumerate().rev() {
        lacks = layer_lacks(c, layer, &c.layers[index], &has);
        if steered(index) {
            lacks = lacks.or(Some("control vectors, with Metal"));
        }
        if lacks.is_none() && !adapters.is_empty() {
            let mut loader = Loader::with(adapters);
            bind_layer(&mut loader, index, layer, &c.layers[index], rope);
            bind_altup_layer(&mut loader, weights, index);
            if loader.misses_adapters() {
                lacks = Some("adapters of the matrices of experts or of single heads");
            }
        }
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
    // Metal reads weights in the file's own formats.
    let native = devices.iter().any(|info| info.backend == "Metal");
    let needs = needs(model, wanted, rope, (native, &has));
    if let Some(wanted) = wanted.layers {
        // The caller knows better than what is reckoned here.
        let cut = c.n_layer - wanted.min(c.n_layer - first);
        let cut = (cut..=c.n_layer)
            .find(|&cut| may_cut(c, cut))
            .unwrap_or(c.n_layer);
        if c.altup && cut > 0 {
            return Err(unsupported("residual streams in some of the layers"));
        }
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

/// Whether the devices have room for as many layers as they could run, with `margin` bytes
/// more. An error where they run none.
pub fn has_room(
    model: &Model,
    devices: &[DeviceInfo],
    wanted: Wanted,
    rope: &RopeTables,
    margin: u64,
) -> Result<bool> {
    let with = |available: &dyn Fn(u64) -> u64| -> Vec<DeviceInfo> {
        let mut devices = devices.to_vec();
        for info in &mut devices {
            info.available = available(info.available);
        }
        devices
    };
    // As if they had more memory than there is.
    let most = plan(model, &with(&|_| 1 << 60), wanted, rope)?;
    let left = with(&|available| available.saturating_sub(margin));
    let now = plan(model, &left, wanted, rope)?;
    if wanted.layers.is_none() {
        let first = |shares: &[Share]| shares.first().map(|share| share.layers.start);
        return Ok(first(&now) == first(&most));
    }
    // A number that somebody chose is not compared with what there is.
    let native = devices.iter().any(|info| info.backend == "Metal");
    let has = |feature| devices.iter().all(|info| gpu::has(info, feature));
    let needs = needs(model, wanted, rope, (native, &has));
    let fits = |share: &Share| needs.of(&share.layers) <= budget(&share.info);
    Ok(now.iter().all(fits))
}

/// The rows that the buffers of the devices of `shares` are made for, where a batch has
/// as many as `wanted` says as long as others wait. A card reads a long prompt faster in larger
/// ones, so there is room for up to [`MORE_ROWS`] times as many where that is a small part
/// of what is free there. The CPU gains nothing by it, so all layers have to be on cards.
pub fn most_rows(model: &Model, shares: &[Share], wanted: Wanted, rope: &RopeTables) -> usize {
    let batch = wanted.batch;
    let cards = shares
        .iter()
        .all(|share| share.info.kind == DeviceKind::Card);
    if !cards || shares.first().is_none_or(|share| share.layers.start > 0) {
        return batch;
    }
    let has = |feature| shares.iter().all(|share| gpu::has(&share.info, feature));
    let needs = |batch: usize| needs(model, Wanted { batch, ..wanted }, rope, (false, &has));
    let usual = needs(batch);
    let small = |rows: &usize| {
        let needs = needs(*rows);
        shares.iter().all(|share| {
            let (info, layers) = (&share.info, &share.layers);
            // The buffers grow, and so does what a cache of 4-bit integers has in 8 bits.
            let more = needs.of(layers).saturating_sub(usual.of(layers));
            needs.of(layers) <= budget(info) && more <= info.available / SMALL_PART
        })
    };
    let more = [MORE_ROWS, MORE_ROWS / 2].map(|times| times * batch);
    more.into_iter().find(small).unwrap_or(batch)
}

/// Bytes that may be taken on a device. A part stays free for what the cache
/// of other conversations, and everyone else, needs.
pub(super) fn budget(info: &DeviceInfo) -> u64 {
    info.available
        .saturating_sub((info.memory / 20).max(128 << 20))
}

/// Whether the layers from `cut` on can be on other devices than those before
/// it. Not when one of them reads the cache of an earlier one, nor anywhere
/// but at the ends in Gemma 3n, whose residual streams are made where the
/// first layer runs.
fn may_cut(config: &Config, cut: usize) -> bool {
    if config.altup && cut != 0 && cut != config.n_layer {
        return false;
    }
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

/// What the parts of a model take, on a device that reads weights in the
/// file's own formats (`native`) or on one that reads them packed, which
/// have the features that `has` says.
fn needs(
    model: &Model,
    wanted: Wanted,
    rope: &RopeTables,
    (native, has): (bool, &dyn Fn(Feature) -> bool),
) -> Needs {
    let (config, weights) = (model.config(), model.weights());
    let rows = wanted.batch.next_multiple_of(256);
    // What experts sort their rows into, at most.
    let mut experts = 0;
    let states = StateLayout::new(config, 0..config.n_layer);
    let layers = weights.layers.iter().enumerate().map(|(index, layer)| {
        let spec = &config.layers[index];
        if layer_lacks(config, layer, spec, has).is_some() {
            return 0;
        }
        if let FeedForward::Experts(w) = &layer.ffn {
            let pairs = rows * spec.experts_used;
            let tile = expert_tile(pairs, w.count(), MOST_EXPERT_TILE);
            let slots = expert_slots(pairs, w.count(), tile);
            let floats = slots * (config.n_embd + 3 * w.up.rows / 2) + pairs * 8;
            experts = experts.max(floats);
        }
        let mut loader = Loader::with(model.adapters());
        bind_layer(&mut loader, index, layer, spec, rope);
        let shape = LayerShape {
            layer: index,
            heads: spec.n_head_kv,
            head_dim: spec.head_dim,
            window: widest_window(config, index),
            values: spec.mla.is_none(),
            ty: wanted.cache,
        };
        let cache = match spec.owns_kv() {
            true => shape.bytes_for(wanted.n_ctx.max(1), wanted.batch),
            false => 0,
        };
        // A conversation's states, with the copies that are saved of them.
        loader.total(BLOCK, native) + cache + states.layer_bytes(index)
    });
    let layers = layers.collect();
    let mut loader = Loader::with(model.adapters());
    bind_norm(&mut loader, &weights.output_norm);
    loader.matrix(&weights.output);
    // The projection that the inputs of layers are made of, and those inputs.
    let mut inputs = Loader::with(model.adapters());
    bind_inputs(&mut inputs, config, weights, 0);
    let per_layer = config.per_layer_embd * config.n_layer;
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
        .unwrap_or(0)
        .max(per_layer);
    let between = room_between(model.adapters().width(32), rows, rows);
    let floats = rows * (10 * width + 3 * wide / 2 + 2 * per_layer)
        + 16 * config.n_vocab
        + experts
        + between;
    Needs {
        layers,
        output: loader.total(BLOCK, native),
        buffers: 4 * floats as u64 + inputs.total(BLOCK, native) + (16 << 20),
    }
}
