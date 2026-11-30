//! Reads a model's metadata, under its architecture's prefix.

use super::{DeltaNet, Gating, Inkling, Loop, Mla, Routing, Ssm, Yarn};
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

    /// An array of numbers, when the file has one.
    pub(super) fn usize_array(&self, suffix: &str) -> Option<Vec<usize>> {
        let array = self.file.get_array(&self.key(suffix))?;
        (0..array.len())
            .map(|index| array.number(index).map(|value| value as usize))
            .collect()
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

    pub(super) fn required(&self, suffix: &str) -> Result<usize> {
        self.usize(suffix)
            .filter(|&value| value > 0)
            .ok_or_else(|| {
                Error::format(format!("missing or invalid metadata: {}", self.key(suffix)))
            })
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

    /// The expert settings, when the model has experts. The defaults are
    /// those of each architecture in llama.cpp.
    pub(super) fn routing(&self) -> Result<Option<Routing>> {
        let count = self.usize("expert_count").unwrap_or(0);
        if count == 0 {
            return Ok(None);
        }
        let used = self.required("expert_used_count")?;
        let gating = match self.usize("expert_gating_func") {
            None | Some(0) | Some(1) => Gating::Softmax,
            Some(2) => Gating::Sigmoid,
            Some(3) => Gating::SoftmaxChosen,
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
                    | "mistral4"
                    | "glm4moe"
                    | "hy_v3"
                    | "bailingmoe"
                    | "bailingmoe2"
                    | "afmoe"
                    | "dots1"
                    | "mellum"
            ));
        Ok(Some(Routing {
            count,
            used,
            gating,
            normalize,
            scale: self
                .f32("expert_weights_scale")
                .filter(|&scale| scale != 0.0)
                .unwrap_or(1.0),
            weigh_inputs: self.arch == "llama4",
            groups: self.usize("expert_group_count").unwrap_or(0),
            groups_used: self.usize("expert_group_used_count").unwrap_or(0),
        }))
    }

    /// The latent attention shape of a DeepSeek V2 model. Older files give
    /// the widths of a key and a value head as `key_length` and
    /// `value_length`. Newer ones, which store the up-projection in two
    /// halves, give the cache's widths there and the heads' widths as
    /// `key_length_mla` and `value_length_mla`.
    pub(super) fn mla(&self, rope_dims: usize) -> Result<Mla> {
        let kv_rank = self.required("attention.kv_lora_rank")?;
        let (key, value) = match self.usize("attention.key_length_mla") {
            Some(key) => (key, self.required("attention.value_length_mla")?),
            None => (
                self.required("attention.key_length")?,
                self.required("attention.value_length")?,
            ),
        };
        let mla = Mla {
            kv_rank,
            nope_dims: key.saturating_sub(rope_dims),
            value_dims: value,
        };
        let sizes = [mla.kv_rank, mla.nope_dims, mla.value_dims];
        if sizes.iter().any(|&size| size == 0 || size > 1 << 16) {
            return Err(Error::format(format!(
                "latent attention of rank {kv_rank} with keys of {key} and values of {value}"
            )));
        }
        Ok(mla)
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
        let log_mul = self
            .f32("rope.scaling.yarn_log_multiplier")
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
        };
        let heads = ssm.heads();
        let fits = ssm.inner <= 1 << 16
            && ssm.state <= 1 << 12
            && ssm.inner * ssm.state <= 1 << 24
            && ssm.conv_kernel <= 64
            && ssm.dt_rank <= ssm.inner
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

    /// The shape of the model's gated delta nets, checked like
    /// [`ssm`](Self::ssm).
    pub(super) fn delta_net(&self) -> Result<DeltaNet> {
        let shape = DeltaNet {
            heads: self.required("ssm.time_step_rank")?,
            key_heads: self.required("ssm.group_count")?,
            grouped: self.arch == "qwen3next",
            width: self.required("ssm.state_size")?,
            conv_kernel: self.required("ssm.conv_kernel")?,
        };
        let fits = shape.heads <= 1 << 12
            && shape.width <= 1 << 12
            && shape.heads * shape.width <= 1 << 18
            && shape.conv_kernel <= 64
            && shape.heads % shape.key_heads == 0
            && self.required("ssm.inner_size")? == shape.value_dim();
        if !fits {
            return Err(Error::format(format!(
                "a delta net of {} heads, {} key heads, {} wide, with a convolution of {}",
                shape.heads, shape.key_heads, shape.width, shape.conv_kernel
            )));
        }
        Ok(shape)
    }

    /// The rotary scaling type the file names, linear by default.
    pub(super) fn rope_scaling(&self) -> &str {
        self.file
            .get_str(&self.key("rope.scaling.type"))
            .unwrap_or("linear")
    }

    /// YaRN's settings, when the file asks for it. `n_ctx_train` is the
    /// original context when the file does not give one.
    pub(super) fn yarn(&self, n_ctx_train: usize) -> Option<Yarn> {
        (self.rope_scaling() == "yarn").then(|| Yarn {
            original_context: self
                .usize("rope.scaling.original_context_length")
                .unwrap_or(n_ctx_train),
            beta_fast: self.f32("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
            beta_slow: self.f32("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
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
