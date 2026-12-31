//! Blocks of an encoder that read rows of floats, and not the tokens of a
//! model. There are two kinds.
//!
//! - Tiny Voca's frame stacks, in its mmproj file. llama.cpp builds them as
//!   text models of their own from the tensors under a prefix
//!   (`mtmd_tiny_voca_stack_load` in `tools/mtmd/mtmd.cpp`), with the sizes of
//!   the synthesizer. The rest of that is `media/synth`'s, which hands its
//!   rows over.
//! - The last blocks of some decision models, which are their heads and read
//!   what the model puts out (`model/decide/marked.rs`).
//!
//! They are bound as the blocks of an encoder, and run by the same pass.

use super::{
    ClassifierActivation, Encoder, EncoderLayer, Head, Network, Places, bert_layer, bert_network,
};
use crate::error::{Error, Result};
use crate::gguf::{Gguf, Mapping};
use crate::kernels::Kernels;
use crate::model::adapter::Adapters;
use crate::model::config::{Activation, Config, LayerSpec, Rope};
use crate::model::embed::Pooling;
use crate::model::matmul::{ActScratch, Engine};
use crate::model::session::Input;
use crate::model::weights::{Matrix, Norm, norm};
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
    /// What the angles of its heads are made from. Unused in a head.
    pub rope_base: f32,
}

impl StackShape {
    /// The width of an attention head.
    fn head_dim(&self) -> Result<usize> {
        let (d, heads) = (self.width, self.heads);
        match self.layers == 0 || heads == 0 || d % heads != 0 || d == 0 {
            true => Err(Error::format(format!(
                "a stack of {} blocks of {d} in {heads} heads",
                self.layers
            ))),
            false => Ok(d / heads),
        }
    }
}

/// A stack of blocks, bound to the tensors of its file.
pub(crate) struct Stack {
    config: Config,
    encoder: Encoder,
}

impl Stack {
    /// Binds `shape.layers` blocks of tiny-voca under `prefix` in `file`:
    /// `{prefix}blk.N.*` and `{prefix}output_norm`. Its heads turn by their
    /// places as the text model's do, and its attention sees every row.
    pub(crate) fn tiny_voca(file: &Gguf, prefix: &str, shape: StackShape) -> Result<Stack> {
        let places = Places::Rotated {
            dims: shape.head_dim()?,
            base: shape.rope_base,
            scale: 1.0,
            rope: Rope::Pairs,
        };
        let d = shape.width;
        let blocks = (0..shape.layers).map(|index| {
            let name = |part: &str| format!("{prefix}blk.{index}.{part}");
            let network = bert_network(file, &name("ffn"), d, shape.n_ff)?;
            let network = Network::Dense(Box::new(network));
            bert_layer(file, &name, (true, true), d, d, network)
        });
        let blocks = blocks.collect::<Result<_>>()?;
        let last = norm(file, &format!("{prefix}output_norm"), d)?;
        Stack::of(
            file,
            shape,
            blocks,
            Activation::GeluExact,
            places,
            Some(last),
        )
    }

    /// Binds the blocks of a decision model's head, which are `blk.N.*` from
    /// `first` on. They do not know where a row is, and their networks are
    /// plain ones with a ReLU. A norm comes before each half and none at the
    /// end.
    pub(crate) fn head(file: &Gguf, first: usize, shape: StackShape) -> Result<Stack> {
        let d = shape.width;
        let blocks = (first..first + shape.layers).map(|index| {
            let name = |part: &str| format!("blk.{index}.{part}");
            let network = bert_network(file, &name("ffn"), d, shape.n_ff)?;
            let network = Network::Dense(Box::new(network));
            bert_layer(file, &name, (true, false), d, d, network)
        });
        let blocks = blocks.collect::<Result<_>>()?;
        Stack::of(file, shape, blocks, Activation::Relu, Places::Unknown, None)
    }

    /// A stack of these blocks, whose norms come before their halves.
    fn of(
        file: &Gguf,
        shape: StackShape,
        blocks: Vec<EncoderLayer>,
        activation: Activation,
        places: Places,
        output_norm: Option<Norm>,
    ) -> Result<Stack> {
        let head_dim = shape.head_dim()?;
        let StackShape {
            layers,
            width: d,
            n_ff,
            heads,
            eps,
            rope_base,
        } = shape;
        let layer = LayerSpec {
            rope_dims: match places {
                Places::Rotated { dims, .. } => dims,
                _ => 0,
            },
            rope_base,
            rope_factors: false,
            n_ff,
            ..LayerSpec::plain(heads, heads, head_dim)
        };
        let config = Config {
            norm_eps: eps,
            activation,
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
            activation,
            places,
            token_embd: nothing,
            token_type: None,
            embd_norm: None,
            projection: None,
            layers: blocks,
            runs: layers,
            output_norm,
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
