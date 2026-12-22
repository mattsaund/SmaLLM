//! tiny-voca's letter-to-sound network: how a word that no dictionary has
//! is said. It is dizione's (`g2p.py`), and llama.cpp runs it for the
//! `tts_g2p` of the model's "tts" template.
//!
//! ```text
//! x    = embedding of a letter + that of its place    two places a letter
//! x    = GRU forward and backward over x, two layers
//! best = the best of 69 sounds, or none, at each place
//! ```
//!
//! A sound that stays the best over neighboring places counts once, and
//! places without one part two of the same (CTC, read greedily). The sounds
//! are those of the CMU dictionary, with the stress as a digit.
//!
//! Two sounds are sometimes almost as likely, and the order in which floats
//! are added would decide between them. The products are summed in double
//! precision, as llama.cpp sums them. Each input adds its column of weights
//! to every sum at once, which the compiler turns into vector instructions.

use super::super::Projector;
use crate::error::{Error, Result};

/// The tensors of the network.
const PREFIX: &str = "a.gen.g2p";

/// The letters it reads, whose rows follow that of no letter.
const LETTERS: &str = "abcdefghijklmnopqrstuvwxyz'";

/// The places each letter takes, so that it may have two sounds.
const PLACES: usize = 2;

/// The sounds, in the order of the network's outputs after that of none.
const SOUNDS: [&str; 69] = [
    "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1", "AO2", "AW0",
    "AW1", "AW2", "AY0", "AY1", "AY2", "B", "CH", "D", "DH", "EH0", "EH1", "EH2", "ER0", "ER1",
    "ER2", "EY0", "EY1", "EY2", "F", "G", "HH", "IH0", "IH1", "IH2", "IY0", "IY1", "IY2", "JH",
    "K", "L", "M", "N", "NG", "OW0", "OW1", "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH", "T",
    "TH", "UH0", "UH1", "UH2", "UW0", "UW1", "UW2", "V", "W", "Y", "Z", "ZH",
];

/// A map from `inputs` values to as many as its biases, kept by columns.
struct Columns {
    inputs: usize,
    /// The weights of the first input for every output, then the second's.
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl Columns {
    /// Binds the matrix `weight`, a row of `inputs` weights for each of
    /// `outputs`, and its biases.
    fn bind(
        projector: &Projector,
        weight: &str,
        bias: &str,
        inputs: usize,
        outputs: usize,
    ) -> Result<Columns> {
        let rows = projector.vector(weight, inputs * outputs)?;
        let mut weights = vec![0.0; rows.len()];
        for (output, row) in rows.chunks_exact(inputs).enumerate() {
            for (input, &value) in row.iter().enumerate() {
                weights[input * outputs + output] = value;
            }
        }
        Ok(Columns {
            inputs,
            weights,
            bias: projector.vector(bias, outputs)?,
        })
    }

    /// The map of `x` into `out`, summed in `sums`, which is as long.
    fn apply(&self, x: &[f32], sums: &mut [f64], out: &mut [f32]) {
        sums.fill(0.0);
        for (&x, column) in x.iter().zip(self.weights.chunks_exact(self.bias.len())) {
            let x = f64::from(x);
            for (sum, &weight) in sums.iter_mut().zip(column) {
                *sum += f64::from(weight) * x;
            }
        }
        for ((out, &sum), &bias) in out.iter_mut().zip(&*sums).zip(&self.bias) {
            *out = sum as f32 + bias;
        }
    }
}

/// One direction of a GRU layer: the maps of its input and of its state to
/// the sums of its gates, PyTorch's three: reset, update and new.
struct Gru {
    input: Columns,
    state: Columns,
}

impl Gru {
    /// Binds the direction of a layer that the ending `at` names, such as
    /// `l0_reverse`.
    fn bind(projector: &Projector, at: &str, inputs: usize, width: usize) -> Result<Gru> {
        let bind = |part: &str, cols: usize| {
            let (weight, bias) = (format!("weight_{part}_{at}"), format!("bias_{part}_{at}"));
            let name = |name: &str| format!("{PREFIX}.gru.{name}");
            Columns::bind(projector, &name(&weight), &name(&bias), cols, 3 * width)
        };
        Ok(Gru {
            input: bind("ih", inputs)?,
            state: bind("hh", width)?,
        })
    }

    /// Reads the rows of `x` in order, or from the last to the first, and
    /// writes its state after each into the row of `out`, `stride` long,
    /// from `offset` on.
    fn run(&self, x: &[f32], backward: bool, out: &mut [f32], offset: usize, stride: usize) {
        let width = self.state.inputs;
        let rows = x.len() / self.input.inputs;
        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
        let mut sums = vec![0.0f64; 3 * width];
        let (mut given, mut kept) = (vec![0.0f32; 3 * width], vec![0.0f32; 3 * width]);
        let mut state = vec![0.0f32; width];
        for step in 0..rows {
            let row = if backward { rows - 1 - step } else { step };
            let x = &x[row * self.input.inputs..][..self.input.inputs];
            self.input.apply(x, &mut sums, &mut given);
            self.state.apply(&state, &mut sums, &mut kept);
            for (i, state) in state.iter_mut().enumerate() {
                let reset = sigmoid(given[i] + kept[i]);
                let update = sigmoid(given[width + i] + kept[width + i]);
                let new = (given[2 * width + i] + reset * kept[2 * width + i]).tanh();
                *state = (1.0 - update) * new + update * *state;
            }
            out[row * stride + offset..][..width].copy_from_slice(&state);
        }
    }
}

/// The network, bound to the weights of its file.
pub struct LetterSounds {
    /// The width of its embeddings, and of a direction's state.
    embedded: usize,
    width: usize,
    letters: Vec<f32>,
    places: Vec<f32>,
    /// Each layer's two directions.
    layers: Vec<[Gru; 2]>,
    out: Columns,
}

impl LetterSounds {
    /// Binds the network of `projector`. `None` where the file has none.
    pub fn bind(projector: &Projector) -> Result<Option<LetterSounds>> {
        let file = projector.gguf();
        let name = |part: &str| format!("{PREFIX}.{part}");
        let count = |part: &str| file.tensor(&name(part)).map(|tensor| tensor.n_elements());
        let Some(letters) = count("embed.weight") else {
            return Ok(None);
        };
        let rows = 1 + LETTERS.len();
        let embedded = letters / rows;
        let width = count("gru.bias_hh_l0").unwrap_or(0) / 3;
        if embedded == 0 || width == 0 {
            return Err(Error::format(
                "the letter-to-sound network has no letters or no layers",
            ));
        }
        let mut layers = Vec::new();
        let mut inputs = embedded;
        while count(&format!("gru.weight_ih_l{}", layers.len())).is_some() {
            let layer = format!("l{}", layers.len());
            let back = format!("{layer}_reverse");
            layers.push([
                Gru::bind(projector, &layer, inputs, width)?,
                Gru::bind(projector, &back, inputs, width)?,
            ]);
            inputs = 2 * width;
        }
        let (weight, bias) = (name("out.weight"), name("out.bias"));
        Ok(Some(LetterSounds {
            embedded,
            width,
            letters: projector.vector(&name("embed.weight"), rows * embedded)?,
            places: projector.vector(&name("slot"), PLACES * embedded)?,
            layers,
            out: Columns::bind(projector, &weight, &bias, inputs, 1 + SOUNDS.len())?,
        }))
    }

    /// The sounds of `word` with spaces between, `None` for one without a
    /// letter. Characters that are no letters are passed over.
    pub fn sounds(&self, word: &str) -> Option<String> {
        let letters: Vec<usize> = word
            .chars()
            .filter_map(|c| LETTERS.find(c.to_ascii_lowercase()))
            .collect();
        if letters.is_empty() {
            return None;
        }
        let mut x = Vec::with_capacity(letters.len() * PLACES * self.embedded);
        for letter in letters {
            let letter = &self.letters[(letter + 1) * self.embedded..][..self.embedded];
            for place in self.places.chunks_exact(self.embedded) {
                x.extend(
                    letter
                        .iter()
                        .zip(place)
                        .map(|(letter, place)| letter + place),
                );
            }
        }
        let rows = x.len() / self.embedded;
        let stride = 2 * self.width;
        for [forward, backward] in &self.layers {
            let mut out = vec![0.0; rows * stride];
            forward.run(&x, false, &mut out, 0, stride);
            backward.run(&x, true, &mut out, self.width, stride);
            x = out;
        }
        let outputs = self.out.bias.len();
        let (mut sums, mut scores) = (vec![0.0f64; outputs], vec![0.0f32; outputs]);
        let best = x.chunks_exact(self.out.inputs).map(|row| {
            self.out.apply(row, &mut sums, &mut scores);
            // The first of the best, as llama.cpp and numpy pick it.
            let mut best = 0;
            for (index, &score) in scores.iter().enumerate() {
                if score > scores[best] {
                    best = index;
                }
            }
            best
        });
        Some(collapsed(best).join(" "))
    }
}

/// The sounds that the best output of each place spells: none for output
/// zero, and one for each run of the same.
fn collapsed(best: impl Iterator<Item = usize>) -> Vec<&'static str> {
    let mut before = 0;
    let mut sounds = Vec::new();
    for index in best {
        if index != before && index != 0 {
            sounds.push(SOUNDS[index - 1]);
        }
        before = index;
    }
    sounds
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::testing::Rng;

    /// A network of two layers, 4 wide with states of 3, whose weights are
    /// drawn from `seed`, and those weights by name.
    fn tiny(seed: u64) -> Projector {
        let mut file = Builder::new();
        file.string("general.architecture", "clip");
        file.bool("clip.has_gen_audio_encoder", true);
        file.string("clip.gen.audio.projector_type", "tiny_voca");
        let mut rng = Rng(seed);
        let mut put = |name: &str, dims: &[u64]| {
            let n = dims.iter().product::<u64>() as usize;
            file.tensor_f32(&format!("{PREFIX}.{name}"), dims, &rng.floats(n, -1.5, 1.5));
        };
        put("embed.weight", &[4, 28]);
        put("slot", &[4, 2]);
        for (layer, inputs) in [(0, 4), (1, 6)] {
            for back in ["", "_reverse"] {
                put(&format!("gru.weight_ih_l{layer}{back}"), &[inputs, 9]);
                put(&format!("gru.weight_hh_l{layer}{back}"), &[3, 9]);
                put(&format!("gru.bias_ih_l{layer}{back}"), &[9]);
                put(&format!("gru.bias_hh_l{layer}{back}"), &[9]);
            }
        }
        put("out.weight", &[6, 70]);
        put("out.bias", &[70]);
        Projector::from_gguf(Gguf::from_bytes(file.build()).unwrap(), 1).unwrap()
    }

    /// `rows` of `weight` times `x`, plus `bias`, a row at a time.
    fn map(projector: &Projector, part: &str, at: &str, x: &[f64]) -> Vec<f64> {
        let get = |kind: &str, len: usize| {
            projector
                .vector(&format!("{PREFIX}.gru.{kind}_{part}_{at}"), len)
                .unwrap()
        };
        let (weight, bias) = (get("weight", x.len() * 9), get("bias", 9));
        weight
            .chunks(x.len())
            .zip(bias)
            .map(|(row, bias)| {
                let sum: f64 = row.iter().zip(x).map(|(&w, x)| f64::from(w) * x).sum();
                sum + f64::from(bias)
            })
            .collect()
    }

    #[test]
    fn a_layer_is_pytorchs_gru() {
        let projector = tiny(3);
        let gru = Gru::bind(&projector, "l0_reverse", 4, 3).unwrap();
        let x = Rng(8).floats(5 * 4, -1.0, 1.0);
        let mut out = vec![0.0f32; 5 * 7];
        gru.run(&x, true, &mut out, 2, 7);
        // The equations of PyTorch's documentation, from the last row on.
        let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
        let mut h = vec![0.0f64; 3];
        for row in (0..5).rev() {
            let wide: Vec<f64> = x[row * 4..][..4].iter().map(|&v| f64::from(v)).collect();
            let given = map(&projector, "ih", "l0_reverse", &wide);
            let kept = map(&projector, "hh", "l0_reverse", &h);
            h = (0..3)
                .map(|i| {
                    let r = sigmoid(given[i] + kept[i]);
                    let z = sigmoid(given[3 + i] + kept[3 + i]);
                    let n = (given[6 + i] + r * kept[6 + i]).tanh();
                    (1.0 - z) * n + z * h[i]
                })
                .collect();
            for (got, want) in out[row * 7 + 2..][..3].iter().zip(&h) {
                assert!((f64::from(*got) - want).abs() < 1e-6, "{got}, not {want}");
            }
        }
        // Nothing else of the rows is written.
        assert!(
            out.chunks(7)
                .all(|row| row[..2] == [0.0; 2] && row[5..] == [0.0; 2])
        );
    }

    #[test]
    fn a_run_of_a_sound_counts_once() {
        let sounds = collapsed([0, 1, 1, 0, 1, 19, 19, 69, 0].into_iter());
        assert_eq!(sounds, ["AA0", "AA0", "B", "ZH"]);
        assert!(collapsed([0, 0].into_iter()).is_empty());
    }

    #[test]
    fn words_have_sounds_and_signs_have_none() {
        let network = LetterSounds::bind(&tiny(5)).unwrap().expect("a network");
        let word = network.sounds("Zyx").expect("it has letters");
        assert_eq!(network.sounds("z-y.x"), Some(word));
        assert_eq!(network.sounds("42!"), None);
        // A file without the network has none, and one that lacks a part of
        // it is broken.
        let mut file = Builder::new();
        file.string("general.architecture", "clip");
        file.bool("clip.has_gen_audio_encoder", true);
        file.string("clip.gen.audio.projector_type", "tiny_voca");
        let bare = |file: &Builder| {
            Projector::from_gguf(Gguf::from_bytes(file.build()).unwrap(), 1).unwrap()
        };
        assert!(LetterSounds::bind(&bare(&file)).unwrap().is_none());
        file.tensor_f32("a.gen.g2p.embed.weight", &[4, 28], &[0.0; 112]);
        assert!(LetterSounds::bind(&bare(&file)).is_err());
    }
}
