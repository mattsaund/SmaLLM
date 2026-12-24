//! Norms of queries and keys.
//!
//! Most models that have them normalize each head with an RMS norm, whose
//! gains all heads share. Some normalize all heads at once, or the halves of
//! a head on their own, some have gains of each head's own, and some
//! normalize with a LayerNorm. [`HeadNorm`] is any of these.

use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::kernels::Kernels;

use super::config::QkNorms;
use super::forward::rms_norm_in_place;
use super::rwkv::layer_norm;
use super::weights::{optional_vector, vector};

/// A norm of queries or of keys.
pub struct HeadNorm {
    /// Elements that are normalized together.
    pub width: usize,
    /// One factor for each element of a head, which every head uses, or one
    /// for each element of all heads.
    pub gain: Vec<f32>,
    /// What a LayerNorm adds after that, as long as the gains. Empty for RMS
    /// norms.
    pub bias: Vec<f32>,
    /// The epsilon of a LayerNorm. `None` for RMS norms, which use the model's.
    pub layer_eps: Option<f32>,
}

impl HeadNorm {
    /// An RMS norm of each head, without gains.
    pub(super) fn unit(head_dim: usize) -> HeadNorm {
        HeadNorm {
            width: head_dim,
            gain: vec![1.0; head_dim],
            bias: Vec::new(),
            layer_eps: None,
        }
    }

    /// Binds the norm `name` of the queries or keys of `heads` heads, when the
    /// model has it. What its gains are for shows in their shape:
    ///
    /// | Gains               | The norm is of                                  |
    /// |---------------------|-------------------------------------------------|
    /// | `head_dim`          | each head                                       |
    /// | `head_dim` by heads | each head, with its own gains (Chameleon)       |
    /// | 1 by heads          | each head, with one gain for all of it (Talkie) |
    /// | all heads' elements | all heads together (OLMoE), unless the model is |
    /// |                     | one that keeps the gains of each head this way  |
    pub(super) fn bind(
        file: &Gguf,
        name: &str,
        kind: QkNorms,
        heads: usize,
        head_dim: usize,
    ) -> Result<Option<HeadNorm>> {
        let weight = format!("{name}.weight");
        let Some(tensor) = file.tensor(&weight) else {
            return Ok(match kind {
                QkNorms::RmsOfBoth => Some(HeadNorm::unit(head_dim)),
                _ => None,
            });
        };
        let all = heads * head_dim;
        let mut width = head_dim;
        let gain = if tensor.shape() == Some([1, heads]) && head_dim > 1 {
            let gains = vector(file, &weight, heads)?;
            let each = |&gain: &f32| std::iter::repeat_n(gain, head_dim);
            gains.iter().flat_map(each).collect()
        } else if tensor.shape() == Some([head_dim, heads]) {
            vector(file, &weight, all)?
        } else if tensor.n_elements() == all {
            if kind != QkNorms::RmsOfHeads {
                width = all;
            }
            vector(file, &weight, all)?
        } else {
            vector(file, &weight, head_dim)?
        };
        let mut norm = HeadNorm {
            width,
            gain,
            bias: Vec::new(),
            layer_eps: None,
        };
        match kind {
            QkNorms::Rms | QkNorms::RmsOfBoth | QkNorms::RmsOfHeads => {}
            QkNorms::RmsOfHalves => {
                if norm.width != head_dim || head_dim % 2 != 0 {
                    return Err(Error::format(format!(
                        "tensor {weight} is not a norm of half heads"
                    )));
                }
                norm.width = head_dim / 2;
            }
            QkNorms::Layer(eps) => {
                let len = norm.gain.len();
                let bias = optional_vector(file, &format!("{name}.bias"), len)?;
                norm.bias = bias.unwrap_or_else(|| vec![0.0; len]);
                norm.layer_eps = Some(eps);
            }
        }
        Ok(Some(norm))
    }

    /// Normalizes `row`, all heads side by side, in place. `eps` is the
    /// epsilon of the model's RMS norms.
    pub(super) fn apply(&self, kernels: &Kernels, row: &mut [f32], eps: f32) {
        // A head's gains come around again for every head.
        let gains = self.gain.chunks_exact(self.width).cycle();
        let parts = row.chunks_exact_mut(self.width).zip(gains);
        match self.layer_eps {
            None => {
                for (part, gain) in parts {
                    rms_norm_in_place(kernels, part, gain, eps);
                }
            }
            Some(eps) => {
                let biases = self.bias.chunks_exact(self.width).cycle();
                for ((part, gain), bias) in parts.zip(biases) {
                    layer_norm(part, gain, bias, eps);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::testing::Builder;

    /// The numbers from zero on.
    fn counted(count: u64) -> Vec<f32> {
        (0..count).map(|at| at as f32).collect()
    }

    /// Binds a norm of three heads, four elements wide, with gains of one
    /// shape and biases of another, if any.
    fn bind(gains: &[u64], biases: &[u64], kind: QkNorms) -> Result<HeadNorm> {
        let mut builder = Builder::new();
        builder.tensor_f32("norm.weight", gains, &counted(gains.iter().product()));
        if !biases.is_empty() {
            builder.tensor_f32("norm.bias", biases, &counted(biases.iter().product()));
        }
        let file = Gguf::from_bytes(builder.build()).unwrap();
        HeadNorm::bind(&file, "norm", kind, 3, 4).map(|norm| norm.expect("a norm"))
    }

    #[test]
    fn the_shape_of_the_gains_tells_what_they_are_for() {
        let layer = QkNorms::Layer(0.5);
        for kind in [QkNorms::Rms, QkNorms::RmsOfBoth, layer] {
            for (dims, width, gains) in [
                (&[4][..], 4, counted(4)),
                (&[4, 3], 4, counted(12)),
                (&[12], 12, counted(12)),
                (&[1, 3], 4, [[0.0; 4], [1.0; 4], [2.0; 4]].concat()),
            ] {
                let norm = bind(dims, &[], kind).unwrap();
                assert_eq!((norm.width, &norm.gain), (width, &gains), "{dims:?}");
                assert_eq!(norm.layer_eps.is_some(), kind == layer);
            }
            for dims in [&[3][..], &[5], &[4, 2], &[24]] {
                assert!(bind(dims, &[], kind).is_err(), "{dims:?}");
            }
        }
        // The biases of a LayerNorm are zeros without a tensor, and otherwise
        // as many as the gains.
        assert_eq!(bind(&[4, 3], &[], layer).unwrap().bias, [0.0; 12]);
        assert_eq!(bind(&[4, 3], &[4, 3], layer).unwrap().bias, counted(12));
        assert!(bind(&[4, 3], &[4], layer).is_err());
        // Gains of each head's own may lie in one vector.
        let heads = bind(&[12], &[], QkNorms::RmsOfHeads).unwrap();
        assert_eq!((heads.width, heads.gain), (4, counted(12)));
        // The halves of a head have the gains of a head between them.
        let halves = bind(&[4], &[], QkNorms::RmsOfHalves).unwrap();
        assert_eq!((halves.width, halves.gain.len()), (2, 4));
        assert!(bind(&[12], &[], QkNorms::RmsOfHalves).is_err());
        assert!(bind(&[2], &[], QkNorms::RmsOfHalves).is_err());
    }

    #[test]
    fn a_norm_the_file_leaves_out_may_still_be_one() {
        let mut builder = Builder::new();
        builder.tensor_f32("other.weight", &[4], &[1.0; 4]);
        let file = Gguf::from_bytes(builder.build()).unwrap();
        let bind = |kind| HeadNorm::bind(&file, "norm", kind, 3, 4).unwrap();
        let norm = bind(QkNorms::RmsOfBoth).unwrap();
        assert_eq!((norm.width, norm.gain), (4, vec![1.0; 4]));
        for kind in [QkNorms::Rms, QkNorms::RmsOfHalves, QkNorms::Layer(1.0)] {
            assert!(bind(kind).is_none());
        }
    }
}
