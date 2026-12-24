//! Weights that are stored folded: multiplied by signs and by a Hadamard
//! matrix before they were rounded to a few values.
//!
//! When each weight becomes -1, 0 or 1 times a scale that a group shares, one
//! that stands out takes the others with it. Every entry of a Hadamard matrix
//! has the same size, so a row times such a matrix has each weight spread over
//! a whole block, and none stands out.
//!
//! The matrix `W` is stored as `F = W D H`. `D` changes the signs of some
//! inputs, and `H` has a Hadamard matrix for each block of them, divided by the
//! root of its length. Both undo themselves, so `W x = F (H (D x))`: the input
//! is folded the same way, and the weights are used as they are. That takes one
//! addition per element for each time a block can be halved, which is little
//! beside the product.
//!
//! The ternary models of Prism ML are stored like this (Bonsai 2). The metadata
//! under `prism.hadamard` names the matrices and has the signs.

use std::collections::HashMap;
use std::num::{NonZeroU16, NonZeroU32};
use std::ops::Range;

use super::{Gguf, Mapping, ValueType};
use crate::error::{Error, Result};
use crate::kernels::Kernels;

/// How the rows of a matrix are folded. Every matrix of a model has room for
/// one, so it is kept small.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Fold {
    /// Elements that are transformed together, a power of two.
    block: NonZeroU32,
    /// Where the signs are, one for each column: the byte offset from the
    /// start of the file to 32-bit integers of 1 and -1. `None` when all
    /// inputs keep theirs.
    signs: Option<NonZeroU32>,
    /// For the output of a gated delta net, whose heads were in another order
    /// when the weights were folded.
    heads: Option<Heads>,
}

/// Value heads of a gated delta net that share key heads. GGUF files have the
/// first value head of every key head, then the second of each. The weights
/// were folded with all value heads of a key head side by side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Heads {
    /// Elements of a value head.
    width: NonZeroU16,
    /// How many key heads there are.
    keys: NonZeroU16,
}

impl Heads {
    /// Goes through the heads of a vector. Gives `each` the elements that a
    /// head has for the folded weights, then those it has in the file's order.
    fn pair(&self, len: usize, mut each: impl FnMut(Range<usize>, Range<usize>)) {
        let (width, keys) = (self.width.get() as usize, self.keys.get() as usize);
        let shared = len / width / keys;
        let head = |index: usize| index * width..(index + 1) * width;
        for key in 0..keys {
            for value in 0..shared {
                each(head(key * shared + value), head(value * keys + key));
            }
        }
    }
}

impl Fold {
    /// Folds `x`, an input of the matrix, so that the stored rows can be
    /// multiplied by it. `map` is the file's.
    pub(crate) fn input(&self, kernels: &Kernels, map: &Mapping, x: &[f32], out: &mut [f32]) {
        match self.heads {
            Some(heads) => heads.pair(x.len(), |folded, own| {
                out[folded].copy_from_slice(&x[own]);
            }),
            None => out.copy_from_slice(x),
        }
        self.sign(map, out);
        kernels.hadamard(out, self.block.get() as usize);
    }

    /// Turns a stored row into the row of the matrix that it stands for.
    pub(crate) fn undo(&self, kernels: &Kernels, map: &Mapping, row: &mut [f32]) {
        kernels.hadamard(row, self.block.get() as usize);
        self.sign(map, row);
        if let Some(heads) = self.heads {
            let folded_row = row.to_vec();
            heads.pair(row.len(), |folded, own| {
                row[own].copy_from_slice(&folded_row[folded]);
            });
        }
    }

    /// Changes the signs of the inputs that the file says.
    fn sign(&self, map: &Mapping, values: &mut [f32]) {
        let Some(start) = self.signs else {
            return;
        };
        let signs = &map.as_slice()[start.get() as usize..][..4 * values.len()];
        for (value, sign) in values.iter_mut().zip(signs.chunks_exact(4)) {
            // The highest bit is set in -1 and not in 1, and a float has its
            // sign there.
            let sign = u32::from_le_bytes([sign[0], sign[1], sign[2], sign[3]]) & 1 << 31;
            *value = f32::from_bits(value.to_bits() ^ sign);
        }
    }
}

/// Marks the tensors of `file` that are stored folded. Fails for a file that
/// folds them in a way that is not known here, since such weights mean nothing
/// without it.
pub(super) fn mark(file: &mut Gguf) -> Result<()> {
    let folds = read(file)?;
    for (index, fold) in folds {
        file.tensors[index].fold = Some(fold);
    }
    Ok(())
}

/// The folded tensors that the metadata names, by their place in the table.
fn read(file: &Gguf) -> Result<HashMap<usize, Fold>> {
    let mut folds = HashMap::new();
    let key = |name: &str| format!("prism.hadamard.{name}");
    let Some(version) = file.get(&key("version")) else {
        return Ok(folds);
    };
    let unknown = |what: &str, value: &str| {
        Error::unsupported(format!(
            "weights folded with the {what} \"{value}\" (prism.hadamard)"
        ))
    };
    let wrong = |what: String| Error::format(format!("prism.hadamard: {what}"));
    if !matches!(version.as_u64(), Some(1 | 2)) {
        let version = version.as_u64().unwrap_or_default().to_string();
        return Err(unknown("version", &version));
    }
    for (name, known) in [
        ("transform", "normalized-sylvester-walsh-hadamard"),
        ("axis", "input-last-dimension"),
    ] {
        let value = file.get_str(&key(name)).unwrap_or_default();
        if value != known {
            return Err(unknown(name, value));
        }
    }
    let columns = file.get_usize(&key("block_size")).unwrap_or(0);
    let block = match u32::try_from(columns).map(NonZeroU32::new) {
        Ok(Some(block)) if block.is_power_of_two() => block,
        _ => return Err(wrong(format!("a block of {columns} is no power of two"))),
    };
    let signs = match file.get_str(&key("sign_mode")).unwrap_or_default() {
        "identity" => None,
        "explicit" => Some(signs(file, columns).map_err(wrong)?),
        other => return Err(unknown("sign_mode", other)),
    };
    let grouped = file.get_bool(&key("gdn_v_grouped")).unwrap_or(false);
    if file.get_bool(&key("tied_output")) == Some(true) && file.tensor("output.weight").is_some() {
        return Err(wrong(
            "the output is tied, and the file has another one".to_string(),
        ));
    }

    // Matrices that multiply, then tables whose rows are looked up. Both are
    // folded alike.
    for list in ["weight_names", "inverse_weight_names"] {
        let names = file.get_array(&key(list));
        for name in names.iter().flat_map(|names| names.strings()) {
            let name = String::from_utf8_lossy(name);
            let index = *file
                .tensor_index
                .get(&*name)
                .ok_or_else(|| wrong(format!("there is no tensor {name}")))?;
            let width = file.tensors[index].cols();
            if width == 0 || width % columns != 0 {
                return Err(wrong(format!(
                    "blocks of {columns} do not divide the {width} columns of {name}"
                )));
            }
            let sign = |signs: &HashMap<usize, NonZeroU32>| {
                let found = signs.get(&width).copied();
                found.ok_or_else(|| wrong(format!("there are no signs for {width} columns")))
            };
            let fold = Fold {
                block,
                signs: signs.as_ref().map(sign).transpose()?,
                heads: match grouped && name.contains(".ssm_out.") {
                    true => heads(file, width).map_err(wrong)?,
                    false => None,
                },
            };
            if folds.insert(index, fold).is_some() {
                return Err(wrong(format!("{name} is named twice")));
            }
        }
    }
    match folds.is_empty() {
        true => Err(wrong("no weights are named".to_string())),
        false => Ok(folds),
    }
}

/// Where the signs of the matrices of each width are, as in [`Fold::signs`].
/// The file has them one after another, 1 or -1 for each column.
fn signs(file: &Gguf, block: usize) -> std::result::Result<HashMap<usize, NonZeroU32>, String> {
    let array = |name: &str| {
        let array = file.get_array(&format!("prism.hadamard.{name}"));
        array.filter(|array| array.elem_type() == ValueType::I32)
    };
    let (Some(widths), Some(values)) = (array("sign_widths"), array("sign_values")) else {
        return Err("the signs are missing".to_string());
    };
    let mut places = HashMap::new();
    let mut taken = 0;
    for index in 0..widths.len() {
        let width = widths.unsigned(index).unwrap_or(0) as usize;
        let fits = width > 0 && width % block == 0 && width <= values.len() - taken;
        // The metadata of a file is at its start.
        let place = match u32::try_from(values.file_offset() + 4 * taken).map(NonZeroU32::new) {
            Ok(Some(place)) if fits => place,
            _ => return Err(format!("there cannot be signs for {width} columns")),
        };
        if places.insert(width, place).is_some() {
            return Err(format!("there are two sets of signs for {width} columns"));
        }
        taken += width;
    }
    let one = |value: &[u8]| matches!(value, [1, 0, 0, 0] | [255, 255, 255, 255]);
    match taken == values.len() && taken > 0 && values.raw().chunks_exact(4).all(one) {
        true => Ok(places),
        false => Err("the signs are not 1 or -1, or not as many as they should be".to_string()),
    }
}

/// The heads of the gated delta nets, whose outputs are `width` wide. `None`
/// when each key head has one value head, since their order is the same then.
fn heads(file: &Gguf, width: usize) -> std::result::Result<Option<Heads>, String> {
    let arch = file.get_str("general.architecture").unwrap_or_default();
    let number = |name: &str| file.get_usize(&format!("{arch}.ssm.{name}")).unwrap_or(0);
    let (values, keys) = (number("time_step_rank"), number("group_count"));
    let small = |number: usize| NonZeroU16::new(u16::try_from(number).ok()?);
    let heads = match values != 0 && keys != 0 && values % keys == 0 && width % values == 0 {
        true => small(width / values).zip(small(keys)),
        false => None,
    };
    match heads {
        Some((width, keys)) => Ok((values > keys.get().into()).then_some(Heads { width, keys })),
        None => Err(format!(
            "{width} outputs of a delta net are not {values} heads over {keys} others"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::Builder;
    use super::*;
    use crate::kernels;
    use crate::testing::Rng;

    /// A file with a folded matrix of 64 columns, one of 32, a table and the
    /// output of a delta net with four value heads over two key heads.
    fn builder(signs: &[i32]) -> Builder {
        let mut builder = Builder::new();
        let names: [&[u8]; 3] = [b"a.weight", b"blk.0.ssm_out.weight", b"b.weight"];
        builder
            .string("general.architecture", "test")
            .u32("test.ssm.time_step_rank", 4)
            .u32("test.ssm.group_count", 2)
            .u32("prism.hadamard.version", 1)
            .u32("prism.hadamard.block_size", 16)
            .string(
                "prism.hadamard.transform",
                "normalized-sylvester-walsh-hadamard",
            )
            .string("prism.hadamard.axis", "input-last-dimension")
            .string("prism.hadamard.sign_mode", "explicit")
            .bool("prism.hadamard.gdn_v_grouped", true)
            .i32s("prism.hadamard.sign_widths", &[64, 32])
            .i32s("prism.hadamard.sign_values", signs)
            .strings("prism.hadamard.weight_names", &names)
            .strings("prism.hadamard.inverse_weight_names", &[b"table.weight"]);
        let mut rng = Rng(5);
        for (name, cols) in [
            ("a.weight", 64),
            ("blk.0.ssm_out.weight", 64),
            ("b.weight", 32),
            ("table.weight", 32),
            ("plain.weight", 32),
        ] {
            builder.tensor_f32(name, &[cols, 3], &rng.floats(3 * cols as usize, -1.0, 1.0));
        }
        builder
    }

    fn random_signs() -> Vec<i32> {
        let mut rng = Rng(9);
        let floats = rng.floats(96, -1.0, 1.0);
        floats
            .iter()
            .map(|v| if *v < 0.0 { -1 } else { 1 })
            .collect()
    }

    /// The matrix that a stored one stands for, by the definition: each of its
    /// entries is a sum over a block of the stored row.
    fn unfolded(stored: &[f32], signs: &[i32], block: usize) -> Vec<f64> {
        let cols = signs.len();
        let entry = |row: &[f32], j: usize| {
            let start = j / block * block;
            let of = |k: usize| {
                let minus = (k & (j % block)).count_ones() % 2 == 1;
                let value = f64::from(row[start + k]);
                if minus { -value } else { value }
            };
            let sum: f64 = (0..block).map(of).sum();
            sum / (block as f64).sqrt() * f64::from(signs[j])
        };
        let rows = stored.chunks_exact(cols);
        rows.flat_map(|row| (0..cols).map(move |j| entry(row, j)))
            .collect()
    }

    #[test]
    fn folded_inputs_meet_folded_rows_as_the_weights_meet_the_input() {
        let signs = random_signs();
        let file = Gguf::from_bytes(builder(&signs).build()).unwrap();
        assert!(file.tensor("plain.weight").unwrap().fold.is_none());
        let mut rng = Rng(3);
        for (name, signs, grouped) in [
            ("a.weight", &signs[..64], false),
            ("blk.0.ssm_out.weight", &signs[..64], true),
            ("b.weight", &signs[64..], false),
            ("table.weight", &signs[64..], false),
        ] {
            let tensor = file.tensor(name).unwrap();
            let fold = tensor.fold.unwrap();
            let data = file.tensor_data(tensor).chunks_exact(4);
            let stored: Vec<f32> = data
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let cols = signs.len();
            let x = rng.floats(cols, -1.0, 1.0);
            // The heads of the delta net in the order of the folded weights:
            // the file's 0, 2, 1 and 3.
            let order = |j: usize| match grouped {
                true => [0, 2, 1, 3][j / 16] * 16 + j % 16,
                false => j,
            };
            let weights = unfolded(&stored, signs, 16);
            for kernels in kernels::available() {
                let mut folded = vec![0.0; cols];
                fold.input(kernels, file.mapping(), &x, &mut folded);
                for (stored, weights) in stored.chunks(cols).zip(weights.chunks(cols)) {
                    let pairs = |j: usize| weights[j] * f64::from(x[order(j)]);
                    let expected: f64 = (0..cols).map(pairs).sum();
                    let sum = stored.iter().zip(&folded).map(|(a, b)| a * b).sum::<f32>();
                    assert!((f64::from(sum) - expected).abs() < 1e-5, "{name}");
                    // The row itself, with the heads in the file's order.
                    let mut row = stored.to_vec();
                    fold.undo(kernels, file.mapping(), &mut row);
                    for (j, weight) in weights.iter().enumerate() {
                        let own = f64::from(row[order(j)]);
                        assert!((own - weight).abs() < 1e-6, "{name}");
                    }
                }
            }
        }
    }

    #[test]
    fn folds_that_are_wrong_or_unknown_are_refused() {
        let signs = random_signs();
        let refused = |change: &dyn Fn(&mut Builder), said: &str| {
            let mut builder = builder(&signs);
            change(&mut builder);
            let error = Gguf::from_bytes(builder.build()).err().expect(said);
            assert!(error.to_string().contains(said), "{error}, not {said}");
        };
        // The first entry of a name counts.
        let first = |entries: Builder| {
            move |builder: &mut Builder| {
                builder.put_before(&entries);
            }
        };
        let text = |name: &str, value: &str| {
            let mut entries = Builder::new();
            entries.string(&format!("prism.hadamard.{name}"), value);
            entries
        };
        let number = |name: &str, value: u32| {
            let mut entries = Builder::new();
            entries.u32(&format!("prism.hadamard.{name}"), value);
            entries
        };
        refused(&first(number("version", 3)), "version \"3\"");
        refused(&first(number("block_size", 24)), "24 is no power of two");
        refused(&first(number("block_size", 0)), "0 is no power of two");
        refused(&first(text("transform", "haar")), "transform \"haar\"");
        refused(&first(text("axis", "output")), "axis \"output\"");
        refused(&first(text("sign_mode", "random")), "sign_mode \"random\"");
        // Blocks that are longer than the narrow matrices.
        refused(&first(number("block_size", 64)), "signs for 32 columns");
        let list = |name: &str, values: &[&[u8]]| {
            let mut entries = Builder::new();
            entries.strings(&format!("prism.hadamard.{name}"), values);
            entries
        };
        let names = |values: &[&[u8]]| list("weight_names", values);
        refused(&first(names(&[b"c.weight"])), "no tensor c.weight");
        refused(
            &first(names(&[b"a.weight", b"a.weight"])),
            "a.weight is named twice",
        );
        refused(
            &first(names(&[b"table.weight"])),
            "table.weight is named twice",
        );
        let integers = |name: &str, values: &[i32]| {
            let mut entries = Builder::new();
            entries.i32s(&format!("prism.hadamard.{name}"), values);
            entries
        };
        let mut zero = signs.clone();
        zero[70] = 0;
        refused(&first(integers("sign_values", &zero)), "not 1 or -1");
        refused(
            &first(integers("sign_values", &signs[1..])),
            "for 32 columns",
        );
        refused(&first(integers("sign_widths", &[64])), "not as many");
        refused(&first(integers("sign_widths", &[32, 32, 32])), "two sets");
        refused(&first(integers("sign_widths", &[96])), "no signs for 64");
        refused(&first(integers("sign_widths", &[-32])), "for 0 columns");
        // Three value heads over two key heads.
        let mut entries = Builder::new();
        entries.u32("test.ssm.time_step_rank", 3);
        refused(&first(entries), "not 3 heads over 2");
        // An output beside the table that is said to be the output.
        refused(
            &|builder| {
                builder.bool("prism.hadamard.tied_output", true);
                builder.tensor_f32("output.weight", &[32], &[0.0; 32]);
            },
            "the output is tied",
        );
        // Without signs, all inputs keep theirs.
        let mut plain = builder(&signs);
        plain.put_before(&text("sign_mode", "identity"));
        let file = Gguf::from_bytes(plain.build()).unwrap();
        assert_eq!(file.tensor("a.weight").unwrap().fold.unwrap().signs, None);
    }
}
