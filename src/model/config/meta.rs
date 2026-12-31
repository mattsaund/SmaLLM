//! Reads a model's metadata, under its architecture's prefix.

use super::{
    Activation, Decay, DecisionFamily, DeltaKind, DeltaNet, Gating, Inkling, Loop, MAX_STREAMS,
    Metis, Mla, Routing, Ssm, Switch, Yarn,
};
use crate::error::{Error, Result};
use crate::gguf::Gguf;

/// Reads metadata keys under the architecture's prefix.
pub(super) struct Meta<'a> {
    pub(super) file: &'a Gguf,
    pub(super) arch: &'a str,
}

impl Meta<'_> {
    pub(super) fn key(&self, suffix: &str) -> String {
        format!("{}.{suffix}", self.arch)
    }

    pub(super) fn usize(&self, suffix: &str) -> Option<usize> {
        self.file.get_usize(&self.key(suffix))
    }

    pub(super) fn f32(&self, suffix: &str) -> Option<f32> {
        self.file.get_f32(&self.key(suffix))
    }

    pub(super) fn text(&self, suffix: &str) -> Option<&str> {
        self.file.get_str(&self.key(suffix))
    }

    pub(super) fn bool(&self, suffix: &str) -> Option<bool> {
        self.file.get_bool(&self.key(suffix))
    }

    /// The number of the token of the vocabulary spelled `text`, if any.
    pub(super) fn token_named(&self, text: &str) -> Option<u32> {
        let tokens = self.file.get_array("tokenizer.ggml.tokens")?;
        let mut tokens = tokens.strings();
        let index = tokens.position(|token| token == text.as_bytes())?;
        u32::try_from(index).ok()
    }

    /// An array of numbers, when the file has one.
    pub(super) fn usize_array(&self, suffix: &str) -> Option<Vec<usize>> {
        let array = self.file.get_array(&self.key(suffix))?;
        (0..array.len())
            .map(|index| array.number(index).map(|value| value as usize))
            .collect()
    }

    /// Granite Vision 4.1's deepstack: for each block, which of the rows a
    /// row of media carries after its embedding the block adds after it
    /// (the file names the one added before each block, as llama.cpp reads
    /// it), zero for none, and how many there are. `None` when the file has
    /// no mapping.
    pub(super) fn deepstack_mapping(&self, n_layer: usize) -> Result<Option<(Vec<usize>, usize)>> {
        let Some(array) = self.file.get_array(&self.key("deepstack_mapping")) else {
            return Ok(None);
        };
        let mut after = vec![0usize; n_layer];
        let mut streams = std::collections::BTreeSet::new();
        for layer in 0..array.len().min(n_layer) {
            let value = array.number(layer).unwrap_or(-1.0);
            if value < 0.0 {
                continue;
            }
            let stream = value as usize;
            streams.insert(stream);
            // Before the first block, the embedding itself is the input.
            if layer > 0 {
                after[layer - 1] = stream;
            }
        }
        let count = streams.len();
        if streams.iter().any(|&stream| stream > count) {
            return Err(Error::format("a deepstack row past the others"));
        }
        Ok(Some((after, count)))
    }

    /// An array of integers, exactly, when the file has one.
    pub(super) fn u64s(&self, suffix: &str) -> Option<Vec<u64>> {
        let array = self.file.get_array(&self.key(suffix))?;
        (0..array.len())
            .map(|index| array.unsigned(index))
            .collect()
    }

    /// Which layers are recurrent, in models where attention takes the last
    /// place of every `interval` layers, unless the file says otherwise. A
    /// block for multi-token prediction always has attention.
    pub(super) fn recurrent_layers(&self, n_layer: usize, interval: usize) -> Vec<bool> {
        let interval = self.usize("full_attention_interval").unwrap_or(interval);
        match self.usize_array("attention.recurrent_layers") {
            Some(flags) => (0..n_layer)
                .map(|layer| flags.get(layer).is_some_and(|flag| *flag != 0))
                .collect(),
            None => {
                let trained = self.predictor().unwrap_or(n_layer);
                let recurrent =
                    |layer| layer < trained && (interval == 0 || (layer + 1) % interval != 0);
                (0..n_layer).map(recurrent).collect()
            }
        }
    }

    /// One flag per layer, all set when the file has none.
    pub(super) fn flags(&self, suffix: &str, n_layer: usize) -> Vec<bool> {
        let flags = self.file.get_array(&self.key(suffix));
        (0..n_layer)
            .map(|layer| {
                flags
                    .as_ref()
                    .and_then(|flags| flags.number(layer))
                    .is_none_or(|flag| flag != 0.0)
            })
            .collect()
    }

    /// One flag per layer, or one for all of them. None is set when the file
    /// has none.
    pub(super) fn marks(&self, suffix: &str, n_layer: usize) -> Vec<bool> {
        match self.file.get_array(&self.key(suffix)) {
            Some(flags) => (0..n_layer)
                .map(|layer| flags.number(layer).is_some_and(|flag| flag != 0.0))
                .collect(),
            None => vec![self.bool(suffix).unwrap_or(false); n_layer],
        }
    }

    /// A number under the architecture's prefix that is one value for every
    /// layer or an array with one per layer. `None` when the file has none.
    pub(super) fn layer_floats(&self, suffix: &str, n_layer: usize) -> Result<Option<Vec<f32>>> {
        let key = self.key(suffix);
        match self.file.get(&key) {
            Some(_) => self.floats(&key, n_layer).map(Some),
            None => Ok(None),
        }
    }

    /// A number under a key of its own, without the architecture's prefix,
    /// that is one value for every layer or an array with one per layer.
    pub(super) fn floats(&self, key: &str, n_layer: usize) -> Result<Vec<f32>> {
        let values = match self.file.get_array(key) {
            Some(array) => (0..n_layer)
                .map(|layer| array.number(layer).map(|value| value as f32))
                .collect(),
            None => self.file.get_f32(key).map(|value| vec![value; n_layer]),
        };
        values.ok_or_else(|| Error::format(format!("missing or invalid metadata: {key}")))
    }

    /// Inkling's settings, checked as llama.cpp checks them. `looped` reads
    /// the loop of Inkling 2 Mini.
    pub(super) fn inkling(&self, n_vocab: usize, n_layer: usize, looped: bool) -> Result<Inkling> {
        let bad = |what: &str| Error::format(format!("Inkling: invalid {what}"));
        let positive = |suffix: &str| {
            self.f32(suffix)
                .filter(|value| value.is_finite() && *value > 0.0)
                .ok_or_else(|| bad(suffix))
        };
        let inkling = Inkling {
            rel_len: self.required("attention.relative_length")?,
            rel_extent: self.required("attention.relative_extent")?,
            qk_clip: positive("attention.qk_clip")?,
            rel_clip: positive("attention.relative_clip")?,
            log_floor: self.required("attention.log_scale_floor")? as f32,
            log_alpha: self
                .f32("attention.log_scale_alpha")
                .filter(|alpha| alpha.is_finite() && *alpha >= 0.0)
                .ok_or_else(|| bad("logarithmic scale"))?,
            block: self.required("attn_res.block_size")?,
            conv_taps: self.required("shortconv.l_cache")?,
            n_vocab_padded: self.required("vocab_size")?,
            looped: None,
        };
        // The bias table and the convolutions are read into memory, so
        // their sizes are bounded.
        if inkling.rel_len > 1024 || inkling.rel_extent > 1 << 20 {
            return Err(bad("relative-position bias size"));
        }
        if !(2..=64).contains(&inkling.conv_taps) {
            return Err(bad("convolution width"));
        }
        let unpadded = self.usize("vocab_size_unpadded").unwrap_or(0);
        if unpadded != n_vocab || n_vocab > inkling.n_vocab_padded {
            return Err(bad(
                "vocabulary size: the tokenizer must have the unpadded size",
            ));
        }
        if !looped {
            return Ok(inkling);
        }
        if self
            .file
            .get_bool(&self.key("loop.varying"))
            .unwrap_or(false)
        {
            return Err(Error::unsupported("Inkling loops of varying length"));
        }
        let lp = Loop {
            start: self.required("loop.start")?,
            end: self.required("loop.end")?,
            passes: self.required("loop.count")?,
            rank: self.required("loop.gate_rank")?,
        };
        let block = inkling.block;
        if lp.passes < 2
            || lp.passes > 64
            || lp.start >= lp.end
            || lp.end > n_layer
            || lp.start % block != 0
            || lp.end % block != 0
        {
            return Err(bad("loop"));
        }
        Ok(Inkling {
            looped: Some(lp),
            ..inkling
        })
    }

    /// Metis 16's settings, checked so that the forward pass can rely on
    /// them.
    pub(super) fn metis(&self) -> Result<Metis> {
        let float = |suffix: &str| {
            self.f32(suffix)
                .filter(|value| value.is_finite() && *value >= 0.0)
                .ok_or_else(|| {
                    Error::format(format!("missing or invalid metadata: {}", self.key(suffix)))
                })
        };
        let metis = Metis {
            streams: self.required("hyper_connection.count")?,
            memory: self.required("metis.memory_length")?,
            route: self.required("metis.route_length")?,
            latent: self.required("moe_latent_size")?,
            rank: self.required("attention.pass_lora_rank")?,
            limit: float("metis.continuation_logit_limit")?,
            ssm_norm_eps: float("ssm.norm_epsilon")?,
        };
        let widths = [metis.memory, metis.route, metis.latent, metis.rank];
        if metis.streams > MAX_STREAMS || widths.iter().any(|&width| width > 1 << 16) {
            return Err(Error::format(format!("{metis:?}")));
        }
        Ok(metis)
    }

    pub(super) fn required(&self, suffix: &str) -> Result<usize> {
        self.usize(suffix)
            .filter(|&value| value > 0)
            .ok_or_else(|| {
                Error::format(format!("missing or invalid metadata: {}", self.key(suffix)))
            })
    }

    /// The narrow side of maps that come as two, which the file must have. It
    /// is checked, so that buffers can be made for it.
    pub(super) fn rank(&self, suffix: &str) -> Result<usize> {
        let rank = self.required(suffix)?;
        match rank <= 1 << 16 {
            true => Ok(rank),
            false => Err(Error::format(format!("{}: {rank}", self.key(suffix)))),
        }
    }

    /// A number that the file must have, finite and not zero.
    pub(super) fn number(&self, suffix: &str) -> Result<f32> {
        self.f32(suffix)
            .filter(|value| value.is_finite() && *value != 0.0)
            .ok_or_else(|| {
                Error::format(format!("missing or invalid metadata: {}", self.key(suffix)))
            })
    }

    /// The steepest bias by distance on attention scores (ALiBi), zero for
    /// none.
    pub(super) fn alibi(&self) -> Result<f32> {
        let steepest = self.f32("attention.max_alibi_bias").unwrap_or(0.0);
        match steepest.is_finite() {
            true => Ok(steepest.max(0.0)),
            false => Err(Error::format("the bias by distance is not a number")),
        }
    }

    /// How many pairs of each head rotate by each of a position's numbers, in
    /// the image models that do (M-RoPE). `None` where the file says nothing
    /// of it, or leaves the first two without pairs.
    pub(super) fn rope_sections(&self) -> Result<Option<[usize; 4]>> {
        let Some(sections) = self.usize_array("rope.dimension_sections") else {
            return Ok(None);
        };
        let pairs: [usize; 4] =
            std::array::from_fn(|axis| sections.get(axis).copied().unwrap_or(0));
        if pairs.iter().any(|&pairs| pairs > 1 << 16) {
            return Err(Error::format("rotary sections wider than any head"));
        }
        Ok(Some(pairs).filter(|pairs| pairs[0] > 0 && pairs[1] > 0))
    }

    /// A number that is either one value for every layer, or an array with
    /// one value per layer.
    pub(super) fn per_layer(&self, suffix: &str, n_layer: usize) -> Result<Vec<usize>> {
        let key = self.key(suffix);
        if let Some(array) = self.file.get_array(&key) {
            if array.len() < n_layer {
                return Err(Error::format(format!("{key} has fewer values than layers")));
            }
            return (0..n_layer)
                .map(|layer| {
                    array
                        .number(layer)
                        .filter(|value| *value >= 0.0 && *value <= u32::MAX as f64)
                        .map(|value| value as usize)
                        .ok_or_else(|| Error::format(format!("{key} holds a bad value")))
                })
                .collect();
        }
        self.file
            .get_usize(&key)
            .map(|value| vec![value; n_layer])
            .ok_or_else(|| Error::format(format!("missing or invalid metadata: {key}")))
    }

    /// Which layers use the sliding window. The file holds one flag per
    /// layer, or a period: in every run of `period` layers, all but the last
    /// are windowed. `default_period` applies when it holds neither, and
    /// zero then means no layer is windowed.
    pub(super) fn window_pattern(&self, n_layer: usize, default_period: usize) -> Vec<bool> {
        let key = self.key("attention.sliding_window_pattern");
        if let Some(flags) = self.file.get_array(&key) {
            return (0..n_layer)
                .map(|layer| flags.number(layer).unwrap_or(0.0) != 0.0)
                .collect();
        }
        match self.file.get_usize(&key).unwrap_or(default_period) {
            0 => vec![false; n_layer],
            period => (0..n_layer)
                .map(|layer| layer % period < period - 1)
                .collect(),
        }
    }

    /// How many of a file's `blocks` blocks are for multi-token prediction.
    /// DeepSeek V4's files may name some that they do not count. Gemma 4's
    /// assistant is nothing but such blocks.
    pub(super) fn prediction_blocks(&self, blocks: usize) -> usize {
        if self.arch == "gemma4-assistant" {
            return 0;
        }
        let named = self.usize("nextn_predict_layers").unwrap_or(0);
        let first = blocks.saturating_sub(named);
        let projection = format!("blk.{first}.nextn.eh_proj.weight");
        let optional = matches!(self.arch, "deepseek4" | "deepseek41");
        match optional && self.file.tensor(&projection).is_none() {
            true => 0,
            false => named,
        }
    }

    /// How many of a file's blocks are those of a decision model's head. They
    /// come after the model's own.
    pub(super) fn decision_blocks(&self) -> usize {
        let family = self.text("decision.type");
        let family = family.and_then(DecisionFamily::from_name);
        match family.is_some_and(DecisionFamily::adds_blocks) {
            true => self.usize("decision.block_count").unwrap_or(0),
            false => 0,
        }
    }

    /// The first block for multi-token prediction, if the file has one.
    pub(super) fn predictor(&self) -> Option<usize> {
        let blocks = self.usize("block_count")?;
        let first = blocks.checked_sub(self.prediction_blocks(blocks))?;
        let projection = format!("blk.{first}.nextn.eh_proj.weight");
        self.file.tensor(&projection).map(|_| first)
    }

    /// Which layers use the sliding window, for models that begin with one
    /// that does not. The file holds one flag per layer, or a period: in
    /// every run of `period` layers, all but the first are windowed. A
    /// period of zero windows them all.
    pub(super) fn windows_after_first(&self, n_layer: usize, default_period: usize) -> Vec<bool> {
        let key = self.key("attention.sliding_window_pattern");
        if self.file.get_array(&key).is_some() {
            return self.window_pattern(n_layer, 0);
        }
        let period = self.file.get_usize(&key).unwrap_or(default_period);
        (0..n_layer)
            .map(|layer| period == 0 || layer % period != 0)
            .collect()
    }

    /// Experts in each mixture layer, zero for a model without any. Some of
    /// Hunyuan's dense models count one.
    fn expert_count(&self) -> usize {
        match self.usize("expert_count").unwrap_or(0) {
            1 if matches!(self.arch, "hunyuan-dense" | "hunyuan_vl") => 0,
            count => count,
        }
    }

    /// How many experts each layer's tokens go through: one value for every
    /// layer or an array with one per layer. Zeros for a model without
    /// experts.
    pub(super) fn experts_used(&self, n_layer: usize) -> Result<Vec<usize>> {
        match self.expert_count() {
            0 => Ok(vec![0; n_layer]),
            _ => self.per_layer("expert_used_count", n_layer),
        }
    }

    /// The expert settings, when the model has experts. The defaults are
    /// those of each architecture in llama.cpp. `experts_used` is what each
    /// layer uses.
    pub(super) fn routing(&self, experts_used: &[usize]) -> Result<Option<Routing>> {
        let count = self.expert_count();
        if count == 0 {
            return Ok(None);
        }
        let used = experts_used.iter().copied().max().unwrap_or(0);
        let gating = match self.usize("expert_gating_func") {
            None | Some(0) | Some(1) => Gating::Softmax,
            Some(2) => Gating::Sigmoid,
            Some(3) => Gating::SoftmaxChosen,
            Some(4) => Gating::SqrtSoftplus,
            Some(other) => {
                return Err(Error::unsupported(format!(
                    "expert gating function {other}"
                )));
            }
        };
        let normalize = self
            .file
            .get_bool(&self.key("expert_weights_norm"))
            .unwrap_or(!matches!(
                self.arch,
                "qwen2moe"
                    | "olmoe"
                    | "gpt-oss"
                    | "deepseek"
                    | "deepseek2"
                    | "deepseek2-ocr"
                    | "mistral4"
                    | "xing4_0"
                    | "hy_v4"
                    | "hy_v4_flash"
                    | "glm4moe"
                    | "hy_v3"
                    | "bailingmoe"
                    | "bailingmoe2"
                    | "afmoe"
                    | "dots1"
                    | "mellum"
                    | "k2-horizon"
                    | "zaya1"
            ));
        Ok(Some(Routing {
            normalize,
            scale: self
                .f32("expert_weights_scale")
                .filter(|&scale| scale != 0.0)
                .unwrap_or(1.0),
            weigh_inputs: self.arch == "llama4",
            groups: self.usize("expert_group_count").unwrap_or(0),
            groups_used: self.usize("expert_group_used_count").unwrap_or(0),
            ..Routing::plain(count, used, gating)
        }))
    }

    /// The adapters that are part of a Granite Switch model.
    pub(super) fn switch(&self, n_vocab: usize) -> Result<Switch> {
        let adapters = self.required("adapters.count")?;
        let rank = self.required("adapters.lora_rank")?;
        if adapters > 4096 || rank > 4096 {
            return Err(Error::format(format!(
                "{adapters} adapters of rank {rank} in the model"
            )));
        }
        let ids = |suffix: &str| -> Result<Vec<u32>> {
            let key = self.key(suffix);
            let array = self.file.get_array(&key);
            let array = array.filter(|array| array.len() == adapters);
            array
                .and_then(|array| {
                    let id = |index| array.number(index).filter(|id| (0.0..4e9).contains(id));
                    (0..adapters)
                        .map(|index| id(index).map(|id| id as u32))
                        .collect()
                })
                .ok_or_else(|| Error::format(format!("missing or invalid metadata: {key}")))
        };
        let controls = ids("adapters.token_ids_activate")?;
        let embedded = ids("adapters.token_ids_substitute")?;
        if embedded.iter().any(|&token| token as usize >= n_vocab) {
            return Err(Error::format("an adapter's token is not in the vocabulary"));
        }
        // The last adapter of a token that several have is the one.
        let mut tokens: Vec<(u32, usize, u32)> = Vec::with_capacity(adapters);
        for (slot, (&control, &embedded)) in controls.iter().zip(&embedded).enumerate().rev() {
            if tokens.iter().all(|(token, ..)| *token != control) {
                tokens.push((control, slot + 1, embedded));
            }
        }
        tokens.sort_unstable();
        Ok(Switch {
            tokens,
            adapters,
            rank,
            gain: self.f32("adapters.router_gain").unwrap_or(15.0),
        })
    }

    /// How K2 Horizon's values are routed, when they are: as the experts of
    /// its feed-forward networks, which `routing` describes.
    pub(super) fn value_routing(&self, routing: &Routing) -> Result<Option<Routing>> {
        let count = self.usize("attention.value_expert_count").unwrap_or(0);
        let used = self.usize("attention.value_expert_used_count").unwrap_or(0);
        if count == 0 && used == 0 {
            return Ok(None);
        }
        if used == 0 || used > count || count > 1 << 16 {
            return Err(Error::format(format!("{used} of {count} value experts")));
        }
        if routing.gating == Gating::SoftmaxChosen {
            return Err(Error::unsupported("value experts weighed among the chosen"));
        }
        Ok(Some(Routing {
            count,
            used,
            groups: 0,
            groups_used: 0,
            ..*routing
        }))
    }

    /// The layers that each layer taps (Limite): `mudd.tap_count` entries per
    /// layer, negative for a layer without any.
    pub(super) fn taps(&self, n_layer: usize, most: usize) -> Result<Vec<Vec<usize>>> {
        let count = self.usize("mudd.tap_count").unwrap_or(0);
        if count == 0 {
            return Ok(vec![Vec::new(); n_layer]);
        }
        let key = self.key("mudd.tap_indices");
        let array = self.file.get_array(&key);
        let entries = array.filter(|array| array.len() == n_layer.saturating_mul(count));
        let entries = entries.filter(|_| count <= most);
        let bad = || Error::format(format!("invalid metadata: {key}"));
        let entries = entries.ok_or_else(bad)?;
        (0..n_layer)
            .map(|layer| {
                let tap = |index: usize| entries.number(layer * count + index);
                if tap(0).is_some_and(|first| first < 0.0) {
                    return Ok(Vec::new());
                }
                // A layer can only tap what ran before it, and itself.
                (0..count)
                    .map(|index| tap(index).filter(|tap| (0.0..=layer as f64).contains(tap)))
                    .map(|tap| tap.map(|tap| tap as usize).ok_or_else(bad))
                    .collect()
            })
            .collect()
    }

    /// The latent attention shape of a DeepSeek V2 model, whose heads share
    /// the last `shared_dims` elements of their keys. Older files give the
    /// widths of a key and a value head as `key_length` and `value_length`.
    /// Newer ones, which store the up-projection in two halves, give the
    /// cache's widths there and the heads' widths as `key_length_mla` and
    /// `value_length_mla`. MiniCPM 3's leave out the value's, which is the
    /// heads' share of the embedding.
    pub(super) fn mla(&self, shared_dims: usize) -> Result<Mla> {
        let kv_rank = self.required("attention.kv_lora_rank")?;
        let (key, value) = match self.usize("attention.key_length_mla") {
            Some(key) => (key, self.required("attention.value_length_mla")?),
            None => (
                self.required("attention.key_length")?,
                match self.usize("attention.value_length") {
                    Some(value) => value,
                    None => {
                        self.required("embedding_length")?
                            / self.required("attention.head_count")?
                    }
                },
            ),
        };
        latent(kv_rank, key, value, shared_dims)
    }

    /// DeepSeek V2's YaRN corrections, made as llama.cpp makes them.
    /// Returns YaRN's factor on rotated values and the scale on attention
    /// scores.
    ///
    /// The file's `yarn_log_multiplier` is a tenth of the model's
    /// `mscale_all_dim`. `llama-context.cpp` picks a rotary factor that
    /// cancels the magnitude YaRN adds to rotated values, for DeepSeek V2
    /// and V3 entirely. `deepseek2.cpp` takes that factor back out and puts
    /// `mscale` on both sides of the query-key product instead, as the
    /// square in the score scale. `stretch` is the YaRN or linear factor,
    /// one for none, and `key_width` the width of a key head.
    pub(super) fn deepseek2_scales(
        &self,
        stretch: f32,
        key_width: usize,
        rope_attn_factor: f32,
        yarn: bool,
    ) -> (f32, f32) {
        // llama.cpp does not read it for GLM 5.
        let log_mul = self
            .f32("rope.scaling.yarn_log_multiplier")
            .filter(|_| self.arch != "glm-dsa")
            .map_or(0.0, |tenth| tenth / 0.1);
        // llama.cpp reads DeepSeek V2's `mscale` as equal to its
        // `mscale_all_dim`, unless that is one.
        let mscale = match self.arch {
            "deepseek2" if log_mul != 1.0 => log_mul,
            _ => 1.0,
        };
        let rotary = if yarn {
            self.yarn_magnitude(stretch, mscale, log_mul)
        } else {
            1.0
        };
        let original = rotary * rope_attn_factor * (1.0 + 0.1 * stretch.ln());
        let mscale = original * (1.0 + 0.1 * log_mul * stretch.ln());
        (rotary, mscale * mscale / (key_width as f32).sqrt())
    }

    /// YaRN's factor on rotated values, as `llama-context.cpp` computes it.
    /// It cancels the magnitude the rotation itself adds. `log_mul` is the
    /// model's `mscale_all_dim`, zero when the file has none, and `mscale`
    /// counts only next to one.
    pub(super) fn yarn_magnitude(&self, stretch: f32, mscale: f32, log_mul: f32) -> f32 {
        let magnitude = |mscale: f32| {
            if stretch <= 1.0 {
                1.0
            } else {
                0.1 * mscale * stretch.ln() + 1.0
            }
        };
        let ratio = if log_mul != 0.0 {
            magnitude(mscale) / magnitude(log_mul)
        } else {
            magnitude(1.0)
        };
        ratio * (1.0 / (1.0 + 0.1 * stretch.ln()))
    }

    /// The shape of the model's Mamba blocks, checked so that the buffers
    /// and loops of the forward pass can rely on it.
    pub(super) fn ssm(&self, mamba2: bool) -> Result<Ssm> {
        let ssm = Ssm {
            mamba2,
            inner: self.required("ssm.inner_size")?,
            state: self.required("ssm.state_size")?,
            conv_kernel: self.required("ssm.conv_kernel")?,
            dt_rank: self.required("ssm.time_step_rank")?,
            groups: if mamba2 {
                self.required("ssm.group_count")?
            } else {
                1
            },
            dt_b_c_norm: self
                .file
                .get_bool(&self.key("ssm.dt_b_c_rms"))
                .unwrap_or(false),
            plamo_heads: 0,
        };
        checked_ssm(ssm)
    }

    /// The shape of PLaMo 2's blocks. Its files give the heads in the place
    /// of the time step's rank, and llama.cpp derives that from the width of
    /// the model.
    pub(super) fn plamo_ssm(&self, n_embd: usize) -> Result<Ssm> {
        if self.usize("ssm.group_count").unwrap_or(0) != 0 {
            return Err(Error::unsupported("PLaMo 2 blocks with groups"));
        }
        checked_ssm(Ssm {
            dt_rank: (n_embd / 16).max(64),
            plamo_heads: self.required("ssm.time_step_rank")?,
            dt_b_c_norm: false,
            ..self.ssm(false)?
        })
    }

    /// The shape of the model's gated delta nets, checked like
    /// [`ssm`](Self::ssm).
    pub(super) fn delta_net(&self, unit_eps: f32) -> Result<DeltaNet> {
        let shape = checked_delta(DeltaNet {
            heads: self.required("ssm.time_step_rank")?,
            key_heads: self.required("ssm.group_count")?,
            grouped: self.arch == "qwen3next",
            width: self.required("ssm.state_size")?,
            value_width: self.required("ssm.state_size")?,
            conv_kernel: self.required("ssm.conv_kernel")?,
            rank: 0,
            unit_eps,
            sigmoid: false,
            kind: DeltaKind::Gated,
        })?;
        match self.required("ssm.inner_size")? == shape.value_dim() {
            true => Ok(shape),
            false => Err(misshapen(&shape)),
        }
    }

    /// The shape of Kimi's delta attention in `heads` heads, checked as well.
    /// The file may have a bound on its decays. `without` is what they are
    /// when it has none.
    pub(super) fn kimi_delta(
        &self,
        heads: usize,
        without: Decay,
        unit_eps: f32,
    ) -> Result<DeltaNet> {
        let bound = self.f32("kda.gate_lower_bound");
        let decay = bound.map_or(without, Decay::Bounded);
        if bound.is_some_and(|bound| !bound.is_finite() || bound >= 0.0) {
            return Err(Error::format("the bound on decays must be below zero"));
        }
        let width = self.required("kda.head_dim")?;
        checked_delta(DeltaNet {
            heads,
            key_heads: heads,
            grouped: false,
            width,
            value_width: width,
            conv_kernel: self.required("ssm.conv_kernel")?,
            rank: width,
            unit_eps,
            sigmoid: true,
            kind: DeltaKind::Kimi { decay },
        })
    }

    /// The shape of delta products with `updates` corrections, checked as
    /// well. The file gives the width of all values together.
    pub(super) fn delta_products(&self, updates: usize) -> Result<DeltaNet> {
        let heads = self.required("ssm.group_count")?;
        let values = self.required("ssm.inner_size")?;
        let floor = self.f32("ssm.decay_min").filter(|&floor| floor < 0.0);
        let shape = checked_delta(DeltaNet {
            heads,
            key_heads: heads,
            grouped: false,
            width: self.required("ssm.state_size")?,
            value_width: values / heads,
            conv_kernel: self.required("ssm.conv_kernel")?,
            rank: 0,
            unit_eps: 1e-6,
            sigmoid: false,
            kind: DeltaKind::Products {
                updates,
                floor: floor.unwrap_or(f32::NEG_INFINITY),
            },
        })?;
        match shape.value_dim() == values && self.required("ssm.time_step_rank")? == heads {
            true => Ok(shape),
            false => Err(misshapen(&shape)),
        }
    }

    /// The SiTU activation.
    pub(super) fn situ(&self) -> Result<Activation> {
        let beta = self.f32("activation.situ_beta").unwrap_or(0.0);
        let linear = self.f32("activation.situ_linear_beta").unwrap_or(0.0);
        match beta.is_finite() && beta > 0.0 && linear.is_finite() && linear >= 0.0 {
            true => Ok(Activation::Situ { beta, linear }),
            false => Err(Error::format("invalid SiTU activation settings")),
        }
    }

    /// The rotary scaling type the file names, linear by default.
    pub(super) fn rope_scaling(&self) -> &str {
        self.file
            .get_str(&self.key("rope.scaling.type"))
            .unwrap_or("linear")
    }

    /// How much of YaRN's ramp the file asks for: all of it, unless it names
    /// another scaling or another factor. Zero for no YaRN.
    fn yarn_share(&self) -> f32 {
        let usual = if self.rope_scaling() == "yarn" {
            1.0
        } else {
            0.0
        };
        let share = self.f32("rope.scaling.yarn_ext_factor");
        share.filter(|share| *share >= 0.0).unwrap_or(usual)
    }

    /// Multiplier on rotated values besides YaRN's own. A factor that files
    /// give for YaRN only counts without it, as llama.cpp reads them.
    pub(super) fn rope_attn_factor(&self) -> f32 {
        let factor = |key: &str| self.f32(key).unwrap_or(1.0);
        let unstretched = match self.yarn_share() {
            0.0 => factor("rope.scaling.yarn_attn_factor"),
            _ => 1.0,
        };
        factor("rope.scaling.attn_factor") * unstretched
    }

    /// YaRN's settings, when the file asks for it. `n_ctx_train` is the
    /// original context when the file does not give one.
    pub(super) fn yarn(&self, n_ctx_train: usize) -> Option<Yarn> {
        let share = self.yarn_share();
        (share != 0.0).then(|| Yarn {
            original_context: self
                .usize("rope.scaling.original_context_length")
                .unwrap_or(n_ctx_train),
            beta_fast: self.f32("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
            beta_slow: self.f32("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
            share,
            attn_factor: 1.0,
        })
    }

    /// The position scaling, as a multiplier on rotary angles. YaRN scales
    /// angles too, and adds a ramp that `yarn` describes.
    pub(super) fn rope_scale(&self) -> Result<f32> {
        match self.rope_scaling() {
            "none" => Ok(1.0),
            "linear" | "yarn" | "longrope" => {
                let factor = self
                    .f32("rope.scaling.factor")
                    .or_else(|| self.f32("rope.scale_linear"))
                    .unwrap_or(0.0);
                Ok(if factor != 0.0 { 1.0 / factor } else { 1.0 })
            }
            other => Err(Error::unsupported(format!(
                "rotary position scaling '{other}'"
            ))),
        }
    }
}

/// A Mamba block's shape, if the forward pass can rely on it.
fn checked_ssm(ssm: Ssm) -> Result<Ssm> {
    let heads = ssm.heads();
    let fits = ssm.inner <= 1 << 16
        && ssm.state <= 1 << 12
        && ssm.inner * ssm.state <= 1 << 24
        && ssm.conv_kernel <= 64
        && (ssm.dt_rank <= ssm.inner || ssm.plamo_heads > 0)
        && ssm.dt_rank <= 1 << 16
        && ssm.inner % heads == 0
        && heads % ssm.groups == 0;
    if !fits {
        return Err(Error::format(format!(
            "a Mamba block of {} channels with a state of {}, a convolution of {}, \
             {} heads and {} groups",
            ssm.inner, ssm.state, ssm.conv_kernel, heads, ssm.groups
        )));
    }
    Ok(ssm)
}

/// The shape of a delta net, if buffers can be made for it.
fn checked_delta(shape: DeltaNet) -> Result<DeltaNet> {
    let fits = shape.heads > 0
        && shape.heads <= 1 << 12
        && shape.width <= 1 << 12
        && (1..=1 << 12).contains(&shape.value_width)
        && shape.heads * shape.width.max(shape.value_width) <= 1 << 18
        && shape.conv_kernel <= 64
        && shape.heads % shape.key_heads == 0;
    match fits {
        true => Ok(shape),
        false => Err(misshapen(&shape)),
    }
}

/// The error for a delta net whose sizes do not fit.
fn misshapen(shape: &DeltaNet) -> Error {
    Error::format(format!(
        "a delta net of {} heads, {} key heads, {} wide, with a convolution of {}",
        shape.heads, shape.key_heads, shape.width, shape.conv_kernel
    ))
}

/// The shape of latent attention with key heads of `key`, if buffers can be
/// made for it.
pub(super) fn latent(kv_rank: usize, key: usize, value: usize, shared_dims: usize) -> Result<Mla> {
    let mla = Mla {
        kv_rank,
        nope_dims: key.saturating_sub(shared_dims),
        shared_dims,
        value_dims: value,
    };
    let sizes = [mla.kv_rank, mla.nope_dims, mla.value_dims];
    if sizes.iter().any(|&size| size == 0 || size > 1 << 16) || shared_dims > 1 << 16 {
        return Err(Error::format(format!(
            "latent attention of rank {kv_rank} with keys of {key} and values of {value}"
        )));
    }
    Ok(mla)
}
