//! Blocks of an encoder that another file keeps under names of its own,
//! and that read rows of floats: tiny-voca's frame stacks, in its mmproj
//! file. llama.cpp builds them as text models of their own from the
//! tensors under a prefix (`mtmd_tiny_voca_stack_load` in
//! `tools/mtmd/mtmd.cpp`), with the sizes of the synthesizer. Here they are
//! bound as the blocks of an encoder of that architecture, and run by the
//! same pass as the text model.
//!
//! The rest of a synthesizer is `media/synth`'s, which hands its rows over.

use super::{ClassifierActivation, Encoder, Head, Network, Places, bert_layer, bert_network};
use crate::error::{Error, Result};
use crate::gguf::{Gguf, Mapping};
use crate::kernels::Kernels;
use crate::model::adapter::Adapters;
use crate::model::config::{Activation, Config, LayerSpec, Rope};
use crate::model::embed::Pooling;
use crate::model::matmul::{ActScratch, Engine};
use crate::model::session::Input;
use crate::model::weights::{Matrix, norm};
use crate::tensor::TensorType;
use crate::threads::ThreadPool;

/// The sizes of a stack, which its file gives elsewhere.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StackShape {
    pub layers: usize,
    pub width: usize,
    pub n_ff: usize,
    pub heads: usize,
    pub eps: f32,
    pub rope_base: f32,
}

/// A stack of tiny-voca's blocks, bound to the tensors of its file.
pub(crate) struct Stack {
    config: Config,
    encoder: Encoder,
}

impl Stack {
    /// Binds `shape.layers` blocks of tiny-voca under `prefix` in `file`:
    /// `{prefix}blk.N.*` and `{prefix}output_norm`. Its heads turn by their
    /// places as the text model's do, and its attention sees every row.
    pub(crate) fn tiny_voca(file: &Gguf, prefix: &str, shape: StackShape) -> Result<Stack> {
        let StackShape {
            layers,
            width: d,
            n_ff,
            heads,
            eps,
            rope_base,
        } = shape;
        if layers == 0 || heads == 0 || d % heads != 0 || d == 0 {
            return Err(Error::format(format!(
                "a stack of {layers} blocks of {d} in {heads} heads"
            )));
        }
        let head_dim = d / heads;
        let mut blocks = Vec::with_capacity(layers);
        for index in 0..layers {
            let name = |part: &str| format!("{prefix}blk.{index}.{part}");
            let network = Network::Dense(Box::new(bert_network(file, &name("ffn"), d, n_ff)?));
            blocks.push(bert_layer(file, &name, true, d, d, network)?);
        }
        let layer = LayerSpec {
            rope_dims: head_dim,
            rope_base,
            rope_factors: false,
            n_ff,
            ..LayerSpec::plain(heads, heads, head_dim)
        };
        let config = Config {
            norm_eps: eps,
            activation: Activation::GeluExact,
            layer_norm: true,
            ..Config::plain(file, "tiny-voca", 0, usize::MAX, d, vec![layer; layers])
        };
        // The rows take the place of tokens, so there are no embeddings.
        let nothing = Matrix {
            ty: TensorType::F32,
            rows: 0,
            cols: d,
            offset: 0,
            row_bytes: d * 4,
            scales: None,
            fold: None,
        };
        let encoder = Encoder {
            n_head: heads,
            head_dim,
            n_ff,
            scale: 1.0 / (head_dim as f32).sqrt(),
            pre_norms: true,
            activation: Activation::GeluExact,
            places: Places::Rotated {
                dims: head_dim,
                base: rope_base,
                scale: 1.0,
                rope: Rope::Pairs,
            },
            token_embd: nothing,
            token_type: None,
            embd_norm: None,
            projection: None,
            layers: blocks,
            runs: layers,
            output_norm: Some(norm(file, &format!("{prefix}output_norm"), d)?),
            routing: None,
            head: Head {
                pooling: Pooling::Each,
                dense: Vec::new(),
                classifier: None,
                classifier_out: None,
                classifier_activation: ClassifierActivation::Tanh,
                averaged: false,
            },
        };
        Ok(Stack { config, encoder })
    }

    /// What the blocks make of `rows`, each as wide as the stack, which all
    /// see each other: a row of the same width for each.
    pub(crate) fn read(
        &self,
        kernels: &'static Kernels,
        pool: &ThreadPool,
        map: &Mapping,
        rows: &[f32],
    ) -> Vec<f32> {
        let adapters = Adapters::default();
        let engine = Engine {
            kernels,
            pool,
            map,
            adapters: &adapters,
            scales: &[],
            tiles: true,
        };
        let mut acts = ActScratch::default();
        let input = Input::Embeddings(rows);
        super::read(&engine, &mut acts, &self.config, &self.encoder, input)
    }
}
