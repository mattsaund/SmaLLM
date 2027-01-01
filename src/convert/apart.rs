//! Takes tensors apart whose parts have a name each in a GGUF file.
//!
//! Some models have the matrices of several experts in one tensor, two matrices one after
//! the other, or two of them in turns. Others have rows where a GGUF file has columns.

use super::config::{plus, times};
use super::experts::ShortHeads;
use super::family::Kind;
use super::packed::Packed;
use super::rows::Rows;
use super::tensors::{Parts, Values};
use crate::error::{Error, Result};

/// What experts have in one tensor: their matrices `gate` and `up`.
const GATE_AND_UP: &[&str] = &["ffn_gate_exps", "ffn_up_exps"];

impl Parts<'_> {
    /// Makes other tensors of the one at `place`, if it is one of those that have to be
    /// taken apart or turned. Returns whether it is.
    pub fn take_apart(&mut self, index: usize, layer: usize, place: &str) -> Result<bool> {
        let settings = self.settings;
        let kind = settings.family.kind;
        let shape = &self.weights.list[index].shape;
        match (kind, place) {
            (Kind::QwenLinear, "linear_attn.in_proj_qkvz.weight") => {
                let parts = settings.parts_of_linear(index, shape)?;
                let cols = shape[1];
                for (new, from) in ["attn_qkv", "attn_gate"].iter().zip(parts) {
                    let dims = vec![cols, from.len()];
                    let rows = Rows::new(from, 1, cols);
                    self.add(
                        format!("blk.{layer}.{new}.weight"),
                        dims,
                        Values::Read(rows),
                    );
                }
                return Ok(true);
            }
            (Kind::QwenExperts, _) if settings.name == "qwen3vlmoe" => {
                return self.turn_experts(index, layer, place, false);
            }
            (Kind::GptOss, _) => return self.turn_experts(index, layer, place, true),
            (Kind::DeepSeek2, "self_attn.kv_b_proj.weight") => {
                self.split_short_heads(index, layer)?;
                return Ok(true);
            }
            (Kind::Gpt2, _) => return self.turn_matrix(index, layer, place),
            _ => {}
        }
        let has_experts = settings.experts() > 0;
        let names: &[&str] = match place {
            "mlp.experts.gate_up_proj.weight" | "block_sparse_moe.input_linear.weight" => {
                GATE_AND_UP
            }
            "shared_mlp.input_linear.weight" if has_experts => &["ffn_gate_shexp", "ffn_up_shexp"],
            // A Granite without experts only has the shared one, which is a plain feed
            // forward part then.
            "shared_mlp.input_linear.weight" | "mlp.up_gate_proj.weight" => &["ffn_gate", "ffn_up"],
            "self_attn.qkv_proj.weight" if kind == Kind::Ernie => &["attn_q", "attn_k", "attn_v"],
            _ => return Ok(false),
        };
        // How many shares of the rows each of them gets.
        let shares = match names.len() {
            3 => vec![
                settings.heads()?,
                settings.key_heads()?,
                settings.key_heads()?,
            ],
            _ => vec![1; names.len()],
        };
        self.split(index, layer, names, &shares)?;
        Ok(true)
    }

    /// Makes several tensors of one that has the rows of all, one after the other for each
    /// expert. `shares` says how the rows are shared out.
    fn split(
        &mut self,
        index: usize,
        layer: usize,
        names: &[&str],
        shares: &[usize],
    ) -> Result<()> {
        let weight = &self.weights.list[index];
        let (experts, rows, cols) = match weight.shape[..] {
            [experts, rows, cols] => (experts, rows, cols),
            [rows, cols] => (1, rows, cols),
            _ => (0, 0, 0),
        };
        let all: usize = shares.iter().sum();
        if rows == 0 || all == 0 || rows % all != 0 {
            return Err(Error::format(format!(
                "tensor {} has {rows} rows, which cannot be shared out among {}",
                weight.name,
                names.join(", ")
            )));
        }
        let mut start = 0;
        for (name, share) in names.iter().zip(shares) {
            let each = rows / all * share;
            let mut dims = vec![cols, each];
            if weight.shape.len() == 3 {
                dims.push(experts);
            }
            let from = (0..experts).map(|expert| (index, expert * rows + start));
            let from = Rows::new(from.collect(), each, cols);
            let name = format!("blk.{layer}.{name}.weight");
            self.add(name, dims, Values::Read(from));
            start += each;
        }
        Ok(())
    }

    /// Adds the experts of a Qwen3-VL or a gpt-oss. They are in one tensor for each layer
    /// already, but with the rows for columns. The columns of `gate` and `up` are one
    /// after the other, or `by_turns`. Returns whether the tensor at `place` is one of
    /// them.
    fn turn_experts(
        &mut self,
        index: usize,
        layer: usize,
        place: &str,
        by_turns: bool,
    ) -> Result<bool> {
        let (names, ending): (&[&str], _) = match place {
            "mlp.experts.gate_up_proj.weight" => (GATE_AND_UP, "weight"),
            "mlp.experts.down_proj.weight" => (&["ffn_down_exps"], "weight"),
            "mlp.experts.gate_up_proj.bias" => (GATE_AND_UP, "bias"),
            "mlp.experts.down_proj.bias" => (&["ffn_down_exps"], "bias"),
            _ => return Ok(false),
        };
        let count = names.len();
        let weight = &self.weights.list[index];
        let is_bias = ending == "bias";
        let (experts, rows, cols) = match weight.shape[..] {
            [experts, cols] if is_bias && cols % count == 0 => (experts, 1, cols),
            [experts, rows, cols] if !is_bias && cols % count == 0 => (experts, rows, cols),
            _ => {
                return Err(Error::format(format!(
                    "tensor {} has the shape {:?}, which is none for experts",
                    weight.name, weight.shape
                )));
            }
        };
        let each = cols / count;
        // How far the first column of `up` is from that of `gate`, and a column from the
        // one before it.
        let (other, next) = if by_turns { (1, count) } else { (each, 1) };
        for (at, name) in names.iter().enumerate() {
            let from = (0..experts).map(|expert| (index, expert * rows * cols + at * other));
            let (dims, from) = match is_bias {
                true => (
                    vec![each, experts],
                    Rows::stepped(from.collect(), 1, [cols, next]),
                ),
                false => (
                    vec![rows, each, experts],
                    Rows::stepped(from.collect(), each, [next, cols]),
                ),
            };
            let name = format!("blk.{layer}.{name}.{ending}");
            self.add(name, dims, Values::Read(from));
        }
        Ok(true)
    }

    /// Adds the experts of a gpt-oss whose weights are packed. They come before all other
    /// tensors.
    pub fn add_packed(&mut self) -> Result<()> {
        let packed = |name: &str, end: &str| -> Option<(usize, String)> {
            let (layer, place) = super::names::layer_of(name)?;
            let place = place.strip_prefix("mlp.experts.")?.strip_suffix(end)?;
            Some((layer, place.to_string()))
        };
        for (scales, weight) in self.weights.list.iter().enumerate() {
            let Some((layer, matrix)) = packed(&weight.name, "_scales") else {
                continue;
            };
            let blocks = weight.name.replace("_scales", "_blocks");
            let blocks = self.weights.find(&blocks).ok_or_else(|| {
                Error::format(format!("tensor {blocks} is missing, to go with its scales"))
            })?;
            let names: &[&str] = match &matrix[..] {
                "gate_up_proj" => GATE_AND_UP,
                "down_proj" => &["ffn_down_exps"],
                _ => continue,
            };
            let matrices = Packed::of(self.weights, [blocks, scales], names.len())?;
            for (name, (matrix, dims)) in names.iter().zip(matrices) {
                let name = format!("blk.{layer}.{name}.weight");
                self.add(name, dims, Values::Packed(matrix));
            }
        }
        Ok(())
    }

    /// Adds the two matrices of a DeepSeek 2 that make keys and values of a short vector.
    /// The model has them in one, with the rows for the key and for the value of each head.
    ///
    /// The one for keys is turned. The engine multiplies the queries with it, and has to
    /// make no keys then.
    fn split_short_heads(&mut self, index: usize, layer: usize) -> Result<()> {
        let ShortHeads {
            heads,
            key: [key, _],
            value,
            rank,
        } = self.settings.short_heads()?;
        let weight = &self.weights.list[index];
        let head = plus(key, value)?;
        let all = times(heads, head)?;
        if weight.shape != [all, rank] {
            return Err(Error::format(format!(
                "tensor {} has the shape {:?}, and {heads} heads need {:?}",
                weight.name,
                weight.shape,
                [all, rank]
            )));
        }
        let keys = (0..heads).map(|at| (index, at * head * rank)).collect();
        let values = (0..heads).map(|at| (index, at * head + key)).collect();
        for (name, dims, rows) in [
            (
                "attn_k_b",
                [key, rank, heads],
                Rows::turned(keys, rank, rank),
            ),
            (
                "attn_v_b",
                [rank, value, heads],
                Rows::new(values, value, rank),
            ),
        ] {
            let name = format!("blk.{layer}.{name}.weight");
            self.add(name, dims.to_vec(), Values::Read(rows));
        }
        Ok(())
    }

    /// Adds a matrix of a GPT-2, which has rows for columns. Returns whether the tensor at
    /// `place` is one.
    fn turn_matrix(&mut self, index: usize, layer: usize, place: &str) -> Result<bool> {
        let name = match place {
            "attn.c_attn.weight" => "attn_qkv",
            "attn.c_proj.weight" => "attn_output",
            "mlp.c_fc.weight" => "ffn_up",
            "mlp.c_proj.weight" => "ffn_down",
            _ => return Ok(false),
        };
        let weight = &self.weights.list[index];
        let &[rows, cols] = &weight.shape[..] else {
            return Err(Error::format(format!(
                "tensor {} has the shape {:?}, which is that of no matrix",
                weight.name, weight.shape
            )));
        };
        let turned = Rows::turned(vec![(index, 0)], cols, cols);
        let name = format!("blk.{layer}.{name}.weight");
        self.add(name, vec![rows, cols], Values::Read(turned));
        Ok(true)
    }
}
