//! Makes importance matrices: runs a model over a text, and adds up what each of its
//! weight matrices is multiplied with.
//!
//! The files are those of llama.cpp's `llama-imatrix`, for its `llama-quantize` too.
//! For each matrix they have the sum of the squares in each column, the sum itself, and
//! how many rows were added up. So the sums of several files can be added, and a long
//! text can be measured in parts.
//!
//! The text is read in chunks as for its perplexity ([`crate::evaluate`]), each on its
//! own. All of a chunk's tokens go through all of the layers, where a prompt would only
//! need the last one in the last layer.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use super::importance::{Contents, name_of};
use crate::error::{Error, Result};
use crate::evaluate::as_a_text;
use crate::files;
use crate::gguf::{Array, Header, Value, ValueType, strings};
use crate::model::{Session, Sums};
use crate::tensor::TensorType;

/// An importance matrix in the making.
pub struct Measure {
    /// The names of the files with the text.
    datasets: Vec<String>,
    /// Tokens in a chunk of it.
    chunk: usize,
    /// Whether the matrix that scores the tokens is measured too.
    output: bool,
    /// The sums, by the names of the tensors.
    tensors: BTreeMap<String, Tensor>,
}

/// The sums of a tensor.
struct Tensor {
    /// The rows that its matrix was multiplied with. One with the matrices of all
    /// experts has a count for each of them.
    counts: Vec<u64>,
    /// The sums of the squares in each column, matrix after matrix.
    squares: Vec<f64>,
    /// The sums of the numbers. Empty if some of them came from a file without these.
    values: Vec<f64>,
}

impl Tensor {
    fn new(cols: usize, matrices: usize) -> Tensor {
        Tensor {
            counts: vec![0; matrices],
            squares: vec![0.0; cols * matrices],
            values: vec![0.0; cols * matrices],
        }
    }

    /// Adds what one of its matrices was multiplied with.
    fn add(&mut self, matrix: usize, sums: &Sums) {
        self.counts[matrix] += sums.rows;
        let cols = sums.squares.len();
        add_all(&mut self.squares[matrix * cols..], &sums.squares);
        if !self.values.is_empty() {
            add_all(&mut self.values[matrix * cols..], &sums.values);
        }
    }
}

/// Adds each of `numbers` to the sum in its place.
fn add_all<T: Copy + Into<f64>>(sums: &mut [f64], numbers: &[T]) {
    let pairs = sums.iter_mut().zip(numbers);
    pairs.for_each(|(sum, &number)| *sum += number.into());
}

/// Is called with the logits before a token, and with the token.
pub type Score<'a> = &'a mut dyn FnMut(&[f32], u32);

/// Experts that no token of the text has chosen.
#[derive(Debug, PartialEq)]
pub struct Unused<'a> {
    /// The name of the tensor with their matrices.
    pub tensor: &'a str,
    pub experts: usize,
    /// How many experts there are.
    pub of: usize,
}

impl Measure {
    /// One without any text yet, which comes in chunks of `chunk` tokens. With `output`
    /// the matrix that scores the tokens is measured too. It mostly stays large anyway.
    pub fn new(chunk: usize, output: bool) -> Measure {
        Measure {
            datasets: Vec::new(),
            chunk: chunk.max(1),
            output,
            tensors: BTreeMap::new(),
        }
    }

    /// Notes that some of the text is from the file at `path`. Only the name goes into
    /// the result.
    pub fn add_dataset(&mut self, path: &str) {
        let name = name_of(path);
        if !self.datasets.contains(&name) {
            self.datasets.push(name);
        }
    }

    /// Reads a chunk of the text. The layers of the model have to be on the CPU. If
    /// `score` is given it is called for every token in the second half.
    pub fn read(
        &mut self,
        session: &mut Session,
        chunk: &[u32],
        mut score: Option<Score<'_>>,
    ) -> Result<()> {
        let model = session.model().clone();
        let chunk = as_a_text(model.tokenizer(), chunk);
        let half = chunk.len() / 2;
        let scored = match (self.output, &score) {
            (true, _) => 0..chunk.len(),
            // The last token has none after it.
            (false, Some(_)) => half..chunk.len() - 1,
            (false, None) => 0..0,
        };
        let scored: Vec<usize> = scored.collect();
        session.clear();
        session.start_prompt();
        session.add_up_inputs(true);
        let read = session.eval_some(&chunk, &scored, |row, logits| {
            if let (Some(score), Some(&next)) = (&mut score, chunk.get(row + 1)) {
                if row >= half {
                    score(logits, next);
                }
            }
        });
        let inputs = session.add_up_inputs(false);
        read?;

        let mut inputs = inputs.unwrap_or_default();
        let mut found = false;
        for tensor in model.gguf().tensors() {
            if !self.wants(&tensor.name) || tensor.dims.len() < 2 {
                continue;
            }
            let matrices = tensor.dims[2..].iter().product::<usize>();
            for matrix in 0..matrices {
                let place = tensor.offset + matrix * (tensor.size / matrices);
                let Some(sums) = inputs.take(place) else {
                    continue;
                };
                let is_wrong = |sum: &f64| !(*sum as f32).is_finite();
                if sums.squares.iter().any(is_wrong) {
                    return Err(Error::format(format!(
                        "{} is multiplied with values that are no numbers",
                        tensor.name
                    )));
                }
                let entry = self.tensors.entry(tensor.name.clone());
                let entry = entry.or_insert_with(|| Tensor::new(tensor.dims[0], matrices));
                if entry.squares.len() != tensor.dims[0] * matrices {
                    return Err(other_model(&tensor.name));
                }
                // One of the old form has one count for all experts.
                if entry.counts.len() < matrices {
                    entry.counts = vec![entry.counts[0]; matrices];
                }
                entry.add(matrix, &sums);
                found = true;
            }
        }
        match found {
            true => Ok(()),
            false => Err(Error::invalid(
                "nothing was measured. The layers have to run on the CPU",
            )),
        }
    }

    /// Whether the tensor with this name is measured.
    fn wants(&self, name: &str) -> bool {
        let is_layer = ["blk.", "enc.blk.", "dec.blk."]
            .iter()
            .any(|start| name.starts_with(start));
        is_layer || self.output && matches!(name, "output.weight" | "token_embd.weight")
    }

    /// Adds the sums of another importance matrix of the same model, the file at `path`.
    pub fn add_file(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.add(Contents::read(path.as_ref())?)
    }

    fn add(&mut self, contents: Contents) -> Result<()> {
        // The older form counts chunks, and its sums are for one token of each.
        let scale = if contents.is_old { self.chunk } else { 1 };
        for sums in &contents.sums {
            let (columns, matrices) = (sums.squares.len(), sums.counts.len());
            let entry = self.tensors.entry(sums.name.clone());
            let entry = entry.or_insert_with(|| Tensor::new(columns / matrices, matrices));
            if entry.squares.len() != columns {
                return Err(other_model(&sums.name));
            }
            if entry.counts.len() < matrices {
                entry.counts = vec![entry.counts[0]; matrices];
            }
            // One count for all experts holds for each of them.
            let counts = sums.counts.iter().cycle();
            for (count, more) in entry.counts.iter_mut().zip(counts) {
                *count += more.round() as u64 * scale as u64;
            }
            let squares = sums
                .squares
                .iter()
                .map(|square| f64::from(*square) * scale as f64);
            add_all(&mut entry.squares, &squares.collect::<Vec<f64>>());
            match sums.values.is_empty() {
                true => entry.values = Vec::new(),
                false if entry.values.is_empty() => {}
                false => add_all(&mut entry.values, &sums.values),
            }
        }
        contents
            .datasets
            .iter()
            .for_each(|name| self.add_dataset(name));
        Ok(())
    }

    /// How many chunks were read, with those of the files that were added.
    pub fn chunks(&self) -> usize {
        let counts = self.tensors.values().flat_map(|tensor| &tensor.counts);
        let most = counts.max().map_or(0, |count| *count as usize);
        (most + self.chunk / 2) / self.chunk
    }

    /// How many tensors were measured.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether nothing was.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// The experts that no token has chosen. All of their weights will count alike.
    pub fn unused(&self) -> impl Iterator<Item = Unused<'_>> {
        self.tensors.iter().filter_map(|(name, tensor)| {
            let experts = tensor.counts.iter().filter(|count| **count == 0).count();
            (experts > 0).then_some(Unused {
                tensor: name,
                experts,
                of: tensor.counts.len(),
            })
        })
    }

    /// Writes the file at `path`. It takes the place of an old one when it is whole.
    /// Returns its size.
    pub fn write(&self, path: &Path) -> Result<u64> {
        files::replace(path, &mut |out| self.write_to(out))
    }

    fn write_to(&self, out: &mut dyn Write) -> Result<()> {
        let datasets = strings(&self.datasets);
        let mut header = Header::new();
        let count = |number: usize| Value::U32(u32::try_from(number).unwrap_or(u32::MAX));
        let names = Array::of_bytes(ValueType::String, self.datasets.len(), &datasets);
        header.set("general.type", Value::Str(b"imatrix"));
        header.set("imatrix.datasets", Value::Array(names));
        header.set("imatrix.chunk_count", count(self.chunks()));
        header.set("imatrix.chunk_size", count(self.chunk));
        // The numbers of a tensor, by the ends of their names.
        let parts = |tensor: &Tensor| {
            let floats = |sums: &[f64]| sums.iter().map(|sum| *sum as f32).collect::<Vec<f32>>();
            let counts = tensor.counts.iter().map(|count| *count as f32).collect();
            [
                ("in_sum2", floats(&tensor.squares)),
                ("counts", counts),
                ("in_sum", floats(&tensor.values)),
            ]
            .into_iter()
            .filter(|(_, numbers)| !numbers.is_empty())
        };
        for (name, tensor) in &self.tensors {
            let matrices = tensor.counts.len();
            for (end, numbers) in parts(tensor) {
                let dims = [numbers.len() / matrices, matrices];
                let name = format!("{name}.{end}");
                header.add(&name, &dims, TensorType::F32.id(), 4 * numbers.len());
            }
        }
        out.write_all(&header.bytes())?;
        for tensor in self.tensors.values() {
            for (_, numbers) in parts(tensor) {
                let mut bytes: Vec<u8> = numbers.iter().flat_map(|n| n.to_le_bytes()).collect();
                bytes.resize(bytes.len() + header.zeros_after(bytes.len()), 0);
                out.write_all(&bytes)?;
            }
        }
        Ok(())
    }
}

/// What is wrong when sums of matrices of other sizes are added.
fn other_model(name: &str) -> Error {
    Error::invalid(format!(
        "the importance matrices are of different models: {name} has another size"
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::importance::Sums as Read;
    use super::*;
    use crate::gguf::Gguf;
    use crate::model::{Model, SessionConfig};
    use crate::testing::TinyModel;

    /// Tokens in a chunk.
    const CHUNK: usize = 16;

    fn session(spec: &TinyModel) -> Session {
        let model = Model::from_bytes(spec.build());
        let config = SessionConfig {
            threads: 2,
            batch: 5,
            ..Default::default()
        };
        Session::new(Arc::new(model.unwrap()), config).unwrap()
    }

    /// A text of some chunks.
    fn text(chunks: usize) -> Vec<u32> {
        (0..chunks * CHUNK)
            .map(|i| 3 + (i * i % 37) as u32)
            .collect()
    }

    /// What the file of `measure` says.
    fn contents(measure: &Measure) -> Contents {
        let mut bytes = Vec::new();
        measure.write_to(&mut bytes).unwrap();
        Contents::of_gguf(&Gguf::from_bytes(bytes).unwrap()).unwrap()
    }

    #[test]
    fn a_file_says_what_each_matrix_has_read() {
        let spec = TinyModel::new("qwen3moe", TensorType::F32);
        let mut session = session(&spec);
        let mut measure = Measure::new(CHUNK, false);
        measure.add_dataset("/home/somebody/text.txt");
        assert!(measure.is_empty());
        let mut scored = 0;
        for chunk in text(3).chunks(CHUNK) {
            let mut each = |logits: &[f32], token: u32| {
                assert!((token as usize) < logits.len());
                scored += 1;
            };
            measure.read(&mut session, chunk, Some(&mut each)).unwrap();
        }
        // The second half of each, but for the last token, which none follows.
        assert_eq!(scored, 3 * (CHUNK / 2 - 1));
        assert_eq!(measure.chunks(), 3);

        let read = contents(&measure);
        assert_eq!(
            (&read.datasets[..], read.chunks),
            (&["text.txt".to_string()][..], 3)
        );
        assert_eq!((read.sums.len(), read.is_old), (measure.len(), false));
        let tokens = (3 * CHUNK) as f32;
        for sums in &read.sums {
            let is_stacked = sums.name.ends_with("_exps.weight");
            let used = if is_stacked { spec.experts_used } else { 1 };
            assert_eq!(sums.counts.len(), if is_stacked { spec.experts } else { 1 });
            assert_eq!(
                sums.counts.iter().sum::<f32>(),
                tokens * used as f32,
                "{}",
                sums.name
            );
            assert_eq!(sums.values.len(), sums.squares.len());
        }
        let named = |name: &str| read.sums.iter().any(|sums| sums.name == name);
        assert!(named("blk.1.attn_output.weight") && named("blk.0.ffn_down_exps.weight"));
        assert!(!named("output.weight") && !named("token_embd.weight"));
    }

    #[test]
    fn what_scores_the_tokens_is_measured_on_demand() {
        let mut session = session(&TinyModel::new("llama", TensorType::F32));
        let mut measure = Measure::new(CHUNK, true);
        measure.read(&mut session, &text(1), None).unwrap();
        let read = contents(&measure);
        let output = read.sums.iter().find(|sums| sums.name == "output.weight");
        assert_eq!(output.unwrap().counts, [CHUNK as f32]);
    }

    #[test]
    fn sums_of_two_files_are_those_of_both_texts() {
        let mut session = session(&TinyModel::new("qwen3moe", TensorType::F32));
        let text = text(2);
        let mut both = Measure::new(CHUNK, false);
        let mut parts = [Measure::new(CHUNK, false), Measure::new(CHUNK, false)];
        for (part, chunk) in parts.iter_mut().zip(text.chunks(CHUNK)) {
            part.read(&mut session, chunk, None).unwrap();
            both.read(&mut session, chunk, None).unwrap();
        }
        let [first, mut second] = parts;
        second.add(contents(&first)).unwrap();
        assert_eq!((second.chunks(), second.len()), (2, both.len()));
        for (sum, expected) in contents(&second).sums.iter().zip(&contents(&both).sums) {
            assert_eq!((&sum.name, &sum.counts), (&expected.name, &expected.counts));
            let pairs = sum.squares.iter().chain(&sum.values);
            for (sum, expected) in pairs.zip(expected.squares.iter().chain(&expected.values)) {
                assert!((sum - expected).abs() <= 1e-4 * expected.abs().max(1.0));
            }
        }
        // Those of another model are none of this one.
        let mut other = Measure::new(CHUNK, false);
        other
            .add(of("blk.0.attn_q.weight", &[1.0], &[1.0], false))
            .unwrap();
        assert!(second.add(contents(&other)).is_err());
    }

    /// The contents of a file with one tensor.
    fn of(name: &str, squares: &[f32], counts: &[f32], is_old: bool) -> Contents {
        Contents {
            datasets: Vec::new(),
            chunks: 0,
            sums: vec![Read {
                name: name.into(),
                squares: squares.into(),
                values: if is_old { Vec::new() } else { squares.into() },
                counts: counts.into(),
            }],
            is_old,
        }
    }

    /// The older form has sums for one token of each chunk, no sums of the numbers
    /// themselves, and one count for all experts.
    #[test]
    fn the_older_form_can_be_added() {
        let mut measure = Measure::new(CHUNK, false);
        measure
            .add(of("a", &[32.0, 64.0], &[16.0, 0.0], false))
            .unwrap();
        let unused: Vec<_> = measure.unused().collect();
        let expected = Unused {
            tensor: "a",
            experts: 1,
            of: 2,
        };
        assert_eq!(unused, [expected]);
        measure.add(of("a", &[1.0, 2.0], &[3.0], true)).unwrap();
        let read = contents(&measure);
        assert_eq!(read.sums[0].counts, [64.0, 48.0]);
        assert_eq!(read.sums[0].squares, [48.0, 96.0]);
        assert!(read.sums[0].values.is_empty());
        assert_eq!((measure.chunks(), measure.unused().count()), (4, 0));
    }
}
