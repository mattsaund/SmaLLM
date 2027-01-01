//! The weights of a block, by what they are for.

use super::latent::DeviceLatent;
use super::load::{Loaded, Loader};
use super::mixers::{
    DeviceConv, DeviceDelta, DeviceLightning, DeviceLowRank, DeviceMamba, LowNorms,
};
use super::record::{
    After, DeviceAltup, DeviceAltupLayer, DeviceAttention, DeviceDense, DeviceExperts, DeviceFfn,
    DeviceInputs, DeviceLayer, DeviceMixer, DeviceNorm, DevicePerLayer, ExpertMap, NormKind,
};
use crate::model::config::{Beside, Config, LayerSpec, Mixer, Ssm};
use crate::model::head_norm::HeadNorm;
use crate::model::rope::RopeTables;
use crate::model::weights::{
    Absorb, AttentionWeights, BesideWeights, ConvWeights, DeltaGates, DeltaWeights, Dense,
    ExpertMatrix, Experts, FeedForward, HeadMatrix, Layer, Linear, MambaWeights, MixerWeights,
    MlaWeights, Norm, Weights,
};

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
    let mut after = |gains: &Option<Vec<f32>>| {
        let gains = gains.as_ref()?;
        Some(After::Norm(loader.floats(gains)))
    };
    let (attn_after, ffn_after) = (after(&layer.attn_post_norm), after(&layer.ffn_post_norm));
    let mixer = match (&layer.mixer, spec.mixer) {
        (MixerWeights::Attention(w), _) => DeviceMixer::Attention(bind_attention(loader, w, spec)),
        (MixerWeights::ShortConv(w), _) => DeviceMixer::ShortConv(bind_conv(loader, w)),
        (MixerWeights::Mamba(w), Mixer::Mamba(ssm)) => {
            DeviceMixer::Mamba(bind_mamba(loader, w, ssm))
        }
        (MixerWeights::Delta(w), Mixer::DeltaNet(shape)) => {
            DeviceMixer::Delta(bind_delta(loader, w, shape))
        }
        (MixerWeights::Lightning(w), Mixer::Lightning(shape)) => {
            DeviceMixer::Lightning(DeviceLightning {
                shape,
                qkv: loader.matrix(&w.qkv),
                gate: loader.matrix(&w.gate),
                decays: loader.floats(&w.decays),
                norm: loader.floats(&w.norm),
                out: loader.matrix(&w.out),
            })
        }
        (MixerWeights::Mla(w), _) => DeviceMixer::Latent(Box::new(bind_latent(loader, w, spec))),
        (MixerWeights::None, _) => DeviceMixer::None,
        _ => unreachable!("only supported blocks are bound"),
    };
    let beside = match (&layer.beside, spec.beside) {
        (Some(BesideWeights::Mamba(w)), Some(Beside::Mamba(ssm))) => {
            Some(bind_mamba(loader, w, ssm))
        }
        _ => None,
    };
    let ffn = match &layer.ffn {
        FeedForward::Dense(dense) => Some(DeviceFfn::Dense(bind_dense(loader, dense))),
        FeedForward::Experts(experts) => Some(DeviceFfn::Experts(Box::new(bind_experts(
            loader, experts, spec,
        )))),
        FeedForward::None => None,
        _ => unreachable!("only plain networks and experts are supported"),
    };
    let per_layer = layer.per_layer.as_ref().map(|w| DevicePerLayer {
        gate: loader.matrix(&w.gate),
        proj: loader.matrix(&w.proj),
        post_norm: loader.floats(&w.post_norm),
    });
    DeviceLayer {
        index,
        spec: spec.clone(),
        rope_kind: rope.kind(index),
        attn_norm: layer.attn_norm.as_ref().map(|norm| bind_norm(loader, norm)),
        mixer,
        beside,
        attn_after,
        ffn_norm: layer.ffn_norm.as_ref().map(|norm| bind_norm(loader, norm)),
        ffn,
        ffn_after,
        attn_apart: None,
        ffn_apart: None,
        state: 0,
        per_layer,
        output_scale: layer.output_scale,
        altup: None,
        direction: None,
        windowed: false,
        limits: None,
    }
}

/// The weights of Gemma 3n's residual streams: how they are made and taken
/// back, and what layer `index` has for them, if the model has them.
pub fn bind_altup(loader: &mut Loader, weights: &Weights) -> Option<DeviceAltup> {
    let altup = weights.altup.as_ref()?;
    let maps = |loader: &mut Loader, maps: &[Linear]| {
        let loaded = maps.iter().map(|map| loader.matrix(map));
        loaded.collect::<Vec<Loaded>>()
    };
    Some(DeviceAltup {
        streams: altup.streams(),
        proj: maps(loader, &altup.proj),
        unembed: maps(loader, &altup.unembed),
    })
}

/// What layer `index` of Gemma 3n has for its residual streams. The small
/// matrices that the shader of the streams reads are rows of floats.
pub fn bind_altup_layer(
    loader: &mut Loader,
    weights: &Weights,
    index: usize,
) -> Option<DeviceAltupLayer> {
    let w = &weights.altup.as_ref()?.layers[index];
    Some(DeviceAltupLayer {
        router: loader.rows(&w.router.matrix),
        router_norm: loader.floats(&w.router_norm),
        predict: loader.rows(&w.predict.matrix),
        correct: loader.rows(&w.correct.matrix),
        correct_scale: loader.floats(&w.correct_scale),
        laurel_down: loader.matrix(&w.laurel_l),
        laurel_up: loader.matrix(&w.laurel_r),
        laurel_norm: loader.floats(&w.laurel_norm),
    })
}

/// How the inputs that layers have of their own are made, for a device
/// whose first layer is `first`. The device that runs the first layer makes
/// them from the embeddings. Otherwise the CPU does.
pub fn bind_inputs(
    loader: &mut Loader,
    config: &Config,
    weights: &Weights,
    first: usize,
) -> Option<DeviceInputs> {
    let inputs = weights.per_layer_inputs.as_ref()?;
    let projection = (first == 0).then(|| {
        let gain = loader.floats(&inputs.proj_norm);
        (loader.matrix(&inputs.model_proj), gain)
    });
    Some(DeviceInputs {
        width: config.per_layer_embd,
        projection,
        embedded: inputs.token_embd.is_some(),
    })
}

/// The weights of a latent attention block. The rows of the projection that
/// makes the rows of the cache are loaded with the key first, as the cache
/// keeps it. Each head's matrices are one matrix, as the experts' are.
fn bind_latent(loader: &mut Loader, w: &MlaWeights, spec: &LayerSpec) -> DeviceLatent {
    let shape = spec.mla.expect("a latent attention block has its shape");
    let kv = w.kv_a.as_ref().map(|(linear, gains)| {
        let rank = shape.kv_rank;
        let rows = (rank..rank + shape.shared_dims).chain(0..rank).collect();
        (loader.gathered(linear, rows), loader.floats(gains))
    });
    let heads = |loader: &mut Loader, matrices: &HeadMatrix| ExpertMap {
        matrix: loader.matrix(&Linear {
            matrix: matrices.matrix,
            first_row: 0,
            rows: matrices.matrix.rows,
            bias: None,
        }),
        rows: matrices.rows,
        stride: matrices.stride,
        offset: matrices.offset,
    };
    let absorb = match &w.absorb {
        Absorb::Rows(matrices) => heads(loader, matrices),
        // Older files have each head's map turned over. It is loaded turned
        // back, as floats.
        Absorb::Columns(matrices) => {
            let rank = matrices.matrix.cols;
            let place = (matrices.rows, matrices.stride, matrices.offset);
            ExpertMap {
                matrix: loader.turned(&matrices.matrix, spec.n_head, place),
                rows: rank,
                stride: rank,
                offset: 0,
            }
        }
    };
    let values = heads(loader, &w.values);
    let q = loader.matrix(&w.q);
    let out = loader.matrix(&w.out);
    DeviceLatent {
        kv,
        key_norm: w.k_norm.as_ref().map(|gains| loader.floats(gains)),
        compressed: w
            .q_a
            .as_ref()
            .map(|(linear, gains)| (loader.matrix(linear), loader.floats(gains))),
        q,
        absorb,
        values,
        out,
        // What attention reads of these is whether there is a cache to
        // write, the queries and the output being those above.
        attention: DeviceAttention {
            q,
            kv: kv.map(|(map, _)| (map, None)),
            q_norm: None,
            k_norm: None,
            gate: None,
            sinks: None,
            out,
        },
        shape,
    }
}

/// The rows of a matrix from those of `linear` on, as one map without a
/// bias.
fn rows_from(linear: &Linear, rows: usize) -> Linear {
    Linear {
        matrix: linear.matrix,
        first_row: linear.first_row,
        rows,
        bias: None,
    }
}

/// A short convolution block. Its three maps are rows of one matrix.
fn bind_conv(loader: &mut Loader, w: &ConvWeights) -> DeviceConv {
    let input = rows_from(&w.b, w.b.rows + w.c.rows + w.x.rows);
    DeviceConv {
        input: loader.matrix(&input),
        kernel: loader.floats(&w.kernel),
        out: loader.matrix(&w.out_proj),
    }
}

/// A Mamba block. Its input projection is one matrix, which yields the gate
/// and the signal, and in Mamba 2 also the time steps. Each of the others has
/// a matrix of its own.
fn bind_mamba(loader: &mut Loader, w: &MambaWeights, ssm: Ssm) -> DeviceMamba {
    let input = all_rows(&w.z);
    let bias = w.dt.bias.clone().unwrap_or_else(|| vec![0.0; ssm.heads()]);
    let low = w.low_rank.as_ref().map(|low| DeviceLowRank {
        x: loader.matrix(&all_rows(&low.dt)),
        steps: low.dt.first_row..low.dt.first_row + low.dt.rows,
        bc: low.b.first_row..low.c.first_row + low.c.rows,
        norms: match &low.gains {
            Some(gains) => LowNorms::Gains(gains.each_ref().map(|gain| loader.floats(gain))),
            None if ssm.dt_b_c_norm => LowNorms::Unit,
            None => LowNorms::None,
        },
        // The bias goes to the scan, which adds it to the time steps.
        dt: loader.matrix(&rows_from(&w.dt, w.dt.rows)),
    });
    DeviceMamba {
        ssm,
        input: loader.matrix(&input),
        z_column: w.z.first_row,
        x_column: w.x.first_row,
        conv: loader.floats(&w.conv),
        conv_bias: loader.floats(&w.conv_bias),
        dt_bias: loader.floats(&bias),
        a: loader.floats(&w.a),
        d: loader.floats(&w.d),
        norm: w.norm.as_ref().map(|norm| loader.floats(norm)),
        low,
        out: loader.matrix(&w.out),
    }
}

/// Every row of the matrix that a map is part of, as one map without a
/// bias.
fn all_rows(linear: &Linear) -> Linear {
    Linear {
        matrix: linear.matrix,
        first_row: 0,
        rows: linear.matrix.rows,
        bias: None,
    }
}

/// A gated delta net.
fn bind_delta(
    loader: &mut Loader,
    w: &DeltaWeights,
    shape: crate::model::config::DeltaNet,
) -> DeviceDelta {
    let (beta, alpha): (Loaded, Option<Loaded>) = match &w.gates {
        DeltaGates::Apart(beta, alpha) => (loader.matrix(beta), Some(loader.matrix(&alpha.up))),
        DeltaGates::Grouped(both) => (loader.matrix(both), None),
    };
    DeviceDelta {
        shape,
        qkv: loader.matrix(&w.inputs[0].map),
        conv: loader.floats(&w.inputs[0].conv),
        conv_bias: loader.floats(&w.conv_bias),
        z: loader.matrix(&w.z.up),
        beta,
        alpha,
        alpha_bias: loader.floats(&w.alpha_bias),
        rates: loader.floats(&w.rates),
        norm: loader.floats(&w.norm),
        out: loader.matrix(&w.out),
    }
}

fn bind_dense(loader: &mut Loader, dense: &Dense) -> DeviceDense {
    DeviceDense {
        gate: dense.gate.as_ref().map(|gate| loader.matrix(gate)),
        up: loader.matrix(&dense.up),
        down: loader.matrix(&dense.down),
    }
}

/// The weights of a mixture of experts. Each projection of all experts is
/// one matrix, loaded once even where gates and up projections share it.
fn bind_experts(loader: &mut Loader, w: &Experts, spec: &LayerSpec) -> DeviceExperts {
    let mut map = |experts: &ExpertMatrix| ExpertMap {
        matrix: loader.matrix(&Linear {
            matrix: experts.matrix,
            first_row: 0,
            rows: experts.matrix.rows,
            bias: None,
        }),
        rows: experts.rows,
        stride: experts.stride,
        offset: experts.offset,
    };
    let gate = w.gate.as_ref().map(&mut map);
    let up = map(&w.up);
    let down = map(&w.down);
    DeviceExperts {
        router: loader.matrix(&w.router),
        choice_bias: w.choice_bias.as_ref().map(|bias| loader.floats(bias)),
        gate,
        up,
        down,
        biases: w
            .biases
            .as_ref()
            .map(|biases| biases.each_ref().map(|bias| loader.rows(bias))),
        shared: w.shared.as_ref().map(|(dense, gate)| {
            let gate = gate.as_ref().map(|gate| loader.matrix(gate));
            (bind_dense(loader, dense), gate)
        }),
        count: w.count(),
        used: spec.experts_used,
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
    // Each head's query may come with a gate for each of its outputs, which
    // then follows it in the matrix (Qwen3-Next). Its rows become a map of
    // their own.
    let (q, gate) = match &w.gate {
        None if w.q.rows == 2 * spec.q_dim() => {
            let width = spec.head_dim;
            let rows = |offset: usize| {
                let heads = 0..spec.n_head;
                let rows = heads.flat_map(|head| {
                    let first = 2 * head * width + offset;
                    first..first + width
                });
                rows.collect::<Vec<usize>>()
            };
            let q = loader.gathered(&w.q, rows(0));
            (q, Some(loader.gathered(&w.q, rows(width))))
        }
        gate => (
            loader.matrix(&w.q),
            gate.as_ref().map(|gate| loader.matrix(gate)),
        ),
    };
    DeviceAttention {
        q,
        kv: w.kv.as_ref().map(|(k, v)| {
            let k = loader.matrix(k);
            (k, v.as_ref().map(|v| loader.matrix(v)))
        }),
        q_norm,
        k_norm,
        gate,
        sinks: w.sinks.as_ref().map(|sinks| loader.floats(sinks)),
        out: loader.matrix(&w.out),
    }
}
