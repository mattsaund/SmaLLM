//! The weights of Engram. Its settings are in `config/engram.rs`, and the
//! math is in `forward/engram.rs`.

use crate::error::{Error, Result};
use crate::gguf::Gguf;

use super::config::{Config, Engram};
use super::weights::{Linear, Matrix, matrix, optional_vector, taps_first, vector, whole};

/// The type of tensors of 8-bit floats (E4M3) in files. Only tables may have
/// it, which nothing is multiplied by.
const E4M3: u32 = 43;

/// What one layer makes of the rows it looks up.
pub struct EngramLayerWeights {
    /// Maps a token's rows, side by side, to a key for every stream.
    pub key: Linear,
    /// The same for the value.
    pub value: Linear,
    /// Weighs the channels of every stream against those of its key.
    pub gate: Vec<f32>,
    /// What the form that normalizes has beside that.
    pub norms: Option<EngramNorms>,
    /// What the form with a convolution has.
    pub conv: Option<EngramConv>,
}

/// Qwen 4 Exp's part of Engram.
pub struct EngramConv {
    /// The gains of the norm of what goes to each stream, stream after
    /// stream.
    pub norm: Vec<f32>,
    /// The kernel, tap by tap. The last one is for the token itself.
    pub kernel: Vec<f32>,
    /// Zeros, the bias that the convolution does not have.
    pub bias: Vec<f32>,
}

/// Hy 4 Flash's part of Engram.
pub struct EngramNorms {
    /// The gains of each row's norm, row after row.
    pub rows: Vec<f32>,
    /// The gains of the value's norm.
    pub value: Vec<f32>,
    /// Added to the gates, for every stream and channel.
    pub offset: Vec<f32>,
}

/// The table. It stays in the file, and only the rows that are looked up are
/// read.
pub enum EngramTable {
    Rows(Matrix),
    /// Of 8-bit floats, whose first is this byte of the file.
    Bytes(usize),
}

impl EngramTable {
    /// Binds the table, of which `rows` rows are looked up that are `width`
    /// wide.
    fn bind(file: &Gguf, rows: usize, width: usize) -> Result<EngramTable> {
        let name = "per_layer_token_embd.weight";
        let tensor = file.tensor(name);
        let there = match tensor.map(|tensor| &tensor.dims[..]) {
            Some(&[_, rows]) => rows,
            _ => 0,
        };
        if there < rows {
            return Err(Error::format(format!(
                "{name} has {there} rows, and {rows} are looked up"
            )));
        }
        let Some(tensor) = tensor.filter(|tensor| tensor.type_id == E4M3) else {
            return Ok(EngramTable::Rows(matrix(file, name, there, width)?));
        };
        // The file reader does not know the size of these.
        let end = rows.checked_mul(width);
        let end = end.and_then(|len| tensor.offset.checked_add(len));
        let held = file.mapping().as_slice().len();
        match tensor.cols() == width && end.is_some_and(|end| end <= held) {
            true => Ok(EngramTable::Bytes(tensor.offset)),
            false => Err(Error::format(format!(
                "tensor {name} has rows of another width, or extends past the end of the file"
            ))),
        }
    }
}

/// The weights of Engram.
pub struct EngramWeights {
    pub table: EngramTable,
    /// What its rows are multiplied by.
    pub scale: f32,
    /// One per layer that has it, in order.
    pub layers: Vec<EngramLayerWeights>,
}

impl EngramLayerWeights {
    /// Binds what layer `layer` has, with streams that are `d` wide and `wide`
    /// together.
    fn bind(
        file: &Gguf,
        layer: usize,
        (d, wide): (usize, usize),
        engram: &Engram,
    ) -> Result<EngramLayerWeights> {
        let inputs = engram.columns() * engram.width;
        let form = if engram.taps > 0 { "ple" } else { "engram" };
        let name = |part: &str| format!("blk.{layer}.{form}_{part}");
        let gains = |part: &str, len: usize| vector(file, &name(part), len);
        if engram.taps > 0 {
            let mut gate = gains("norm_key.weight", wide)?;
            let of_streams = gains("norm_query.weight", wide)?;
            let pairs = gate.iter_mut().zip(of_streams);
            pairs.for_each(|(gate, gain)| *gate *= gain);
            return Ok(EngramLayerWeights {
                key: whole(file, &name("key"), wide, inputs)?,
                value: whole(file, &name("value"), d, inputs)?,
                gate,
                norms: None,
                conv: Some(EngramConv {
                    norm: gains("norm_conv.weight", wide)?,
                    kernel: taps_first(file, &name("conv1d.weight"), engram.taps, wide)?,
                    bias: vec![0.0; wide],
                }),
            });
        }
        let mut kv = whole(file, &name("kv"), wide + d, inputs)?;
        let mut norms = None;
        if engram.normalized {
            kv.bias = Some(gains("kv_b.weight", wide + d)?);
            norms = Some(EngramNorms {
                rows: gains("lookup_norm.weight", inputs)?,
                value: gains("pre_gamma.weight", d)?,
                offset: gains("hc_scale.weight", wide)?,
            });
        }
        Ok(EngramLayerWeights {
            key: kv.part(0, wide),
            value: kv.part(wide, d),
            gate: gains("gate.weight", wide)?,
            norms,
            conv: None,
        })
    }
}

impl EngramWeights {
    pub(super) fn bind(file: &Gguf, config: &Config, engram: &Engram) -> Result<EngramWeights> {
        let d = config.n_embd;
        let wide = config.hyper.as_ref().map_or(1, |hyper| hyper.streams) * d;
        let mut layers = Vec::with_capacity(engram.layers.len());
        for own in &engram.layers {
            let own = EngramLayerWeights::bind(file, own.layer, (d, wide), engram)?;
            layers.push(own);
        }
        let scale = optional_vector(file, "per_layer_token_embd.scale", 1)?;
        Ok(EngramWeights {
            table: EngramTable::bind(file, engram.rows(), engram.width)?,
            scale: scale.map_or(1.0, |scale| scale[0]),
            layers,
        })
    }
}
