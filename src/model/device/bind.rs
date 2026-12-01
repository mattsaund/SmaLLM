//! The weights of a block, by what they are for.

use super::load::Loader;
use super::record::{DeviceAttention, DeviceDense, DeviceLayer, DeviceNorm, NormKind};
use crate::model::config::LayerSpec;
use crate::model::head_norm::HeadNorm;
use crate::model::rope::RopeTables;
use crate::model::weights::{AttentionWeights, FeedForward, Layer, MixerWeights, Norm};

pub fn bind_norm(loader: &mut Loader, norm: &Norm) -> DeviceNorm {
    let mut vector = |values: &Vec<f32>| match values.is_empty() {
        true => None,
        false => Some(loader.floats(values)),
    };
    DeviceNorm {
        gain: vector(&norm.gain),
        bias: vector(&norm.bias),
    }
}

/// Adds the weights of a block to what is to be loaded. The block is one that
/// the GPU supports.
pub fn bind_layer(
    loader: &mut Loader,
    index: usize,
    layer: &Layer,
    spec: &LayerSpec,
    rope: &RopeTables,
) -> DeviceLayer {
    let MixerWeights::Attention(w) = &layer.mixer else {
        unreachable!("only attention blocks are supported");
    };
    let FeedForward::Dense(dense) = &layer.ffn else {
        unreachable!("only plain networks are supported");
    };
    let mut post_norm = |gain: &Option<Vec<f32>>| gain.as_ref().map(|gain| loader.floats(gain));
    let (attn_post_norm, ffn_post_norm) = (
        post_norm(&layer.attn_post_norm),
        post_norm(&layer.ffn_post_norm),
    );
    DeviceLayer {
        index,
        spec: spec.clone(),
        rope_kind: rope.kind(index),
        attn_norm: layer.attn_norm.as_ref().map(|norm| bind_norm(loader, norm)),
        attention: bind_attention(loader, w, spec),
        attn_post_norm,
        ffn_norm: layer.ffn_norm.as_ref().map(|norm| bind_norm(loader, norm)),
        ffn: DeviceDense {
            gate: dense.gate.as_ref().map(|gate| loader.matrix(gate)),
            up: loader.matrix(&dense.up),
            down: loader.matrix(&dense.down),
        },
        ffn_post_norm,
        attn_apart: None,
        ffn_apart: None,
    }
}

fn bind_attention(loader: &mut Loader, w: &AttentionWeights, spec: &LayerSpec) -> DeviceAttention {
    let mut norm = |norm: &Option<HeadNorm>| {
        let norm = norm.as_ref()?;
        let (of_head, shared) = (
            norm.width == spec.head_dim,
            norm.gain.len() == spec.head_dim,
        );
        let kind = match (of_head, shared) {
            (true, true) => NormKind::Head,
            (true, false) => NormKind::OwnGains,
            (false, _) => NormKind::Row,
        };
        Some((loader.floats(&norm.gain), kind))
    };
    let (q_norm, k_norm) = (norm(&w.q_norm), norm(&w.k_norm));
    DeviceAttention {
        q: loader.matrix(&w.q),
        kv: w.kv.as_ref().map(|(k, v)| {
            let k = loader.matrix(k);
            (k, v.as_ref().map(|v| loader.matrix(v)))
        }),
        q_norm,
        k_norm,
        gate: w.gate.as_ref().map(|gate| loader.matrix(gate)),
        sinks: w.sinks.as_ref().map(|sinks| loader.floats(sinks)),
        out: loader.matrix(&w.out),
    }
}
