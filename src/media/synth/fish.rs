//! Fish Audio S2 Pro's synthesizer (`fish_s2_gen`): what makes speech of the
//! semantic codes its backbone writes. llama.cpp runs it in
//! `tools/mtmd/models/fish-s2-gen.cpp`.
//!
//! The backbone, a Qwen3 that SmaLLM runs as `qwen3`, picks the first code of
//! each frame as a token of its own, one of 4,096 semantic codes. The fast AR
//! picks the other nine ([`FishS2::frame`]), one from each residual codebook.
//! It is a small transformer of its own: its first row is the backbone's
//! hidden state after its last norm (S2 Pro's `norm_fastlayer_input`), and
//! each row after that the fast AR's row of the code picked last. One head
//! scores the codes at every place. The backbone then reads the sum of the
//! frame's rows in its own tables, over the root of 11. Fish's DAC
//! ([`Dac`]) makes 2,048 samples at 44.1 kHz of each frame.
//!
//! llama.cpp picks the nine codes greedily, as sglang-omni does. Fish
//! Audio's own code (`decode_one_token_ar`) draws them as it draws the
//! semantic code, with its SDK's defaults: temperature 0.7, top-p 0.7 and
//! top-k 30. This follows the model.

use super::super::Projector;
use super::super::vision::read_row;
use super::dac::{Dac, DacFamily};
use super::predictor::{self, CodeFrame, CodeSampling, Nucleus, Stack};
use crate::error::{Error, Result};
use crate::model::Linear;

/// The rotary base of the fast AR, the backbone's (`rope_base`), which the
/// mmproj files do not hold.
const ROPE_BASE: f64 = 1_000_000.0;

/// Fish S2 Pro's synthesizer, bound to the tensors of a file.
pub struct FishS2 {
    predictor: Stack,
    /// The fast AR's row of each code.
    inputs: Linear,
    /// The head that scores the residual codes at every place.
    head: Linear,
    /// The backbone's rows of each codebook's codes, `entries` each,
    /// stacked, and its own rows of the semantic codes.
    tables: Linear,
    entries: usize,
    first: Linear,
    codec: Dac,
}

impl FishS2 {
    /// How Fish Audio's code draws the fast AR's codes, and the semantic
    /// code too: its SDK's defaults (`fish_speech/models/text2semantic/
    /// sampling.py`), top-k and top-p before the temperature, the code that
    /// crosses top-p left out.
    pub const SAMPLING: CodeSampling = CodeSampling {
        temperature: 0.7,
        top_k: 30,
        top_p: 0.7,
        nucleus: Nucleus::Untempered,
    };

    /// Binds the synthesizer of a file whose kind is `fish_s2_gen`.
    pub fn bind(projector: &Projector) -> Result<FishS2> {
        FishS2::bind_with(projector, Dac::bind(projector, DacFamily::Fish)?)
    }

    /// [`bind`](Self::bind) with a decoder bound already, which tests make
    /// small.
    pub(crate) fn bind_with(projector: &Projector, codec: Dac) -> Result<FishS2> {
        let predictor = Stack::bind(projector, ROPE_BASE)?;
        let (inputs, input_width, _) = predictor::stacked(projector, "a.gen.code.tok_embd.weight")?;
        let head = predictor::map(projector, "a.gen.code.head")?;
        let (tables, table_width, entries) =
            predictor::stacked(projector, "a.gen.code.embd.weight")?;
        let (first, first_width, _) = predictor::stacked(projector, "a.gen.code.out_embd.weight")?;
        let width = predictor.width();
        let fits = [input_width, head.matrix.cols, table_width, first_width]
            .iter()
            .all(|&w| w == width)
            && tables.rows / entries == codec.groups()
            && head.rows <= codec.entries().1
            && head.rows <= inputs.rows;
        if !fits {
            return Err(Error::format("the fast AR's tables and head do not fit it"));
        }
        Ok(FishS2 {
            predictor,
            inputs,
            head,
            tables,
            entries,
            first,
            codec,
        })
    }

    /// The width of the backbone's rows, which [`frame`](Self::frame) reads
    /// and makes.
    pub fn width(&self) -> usize {
        self.predictor.width()
    }

    /// The decoder of its codes.
    pub fn codec(&self) -> &Dac {
        &self.codec
    }

    /// The codes of a frame whose semantic code the backbone picked,
    /// `code0`, after the backbone's hidden state `hidden`, and the row the
    /// backbone reads next. Each of the nine codes is drawn by a number from
    /// `draw`, in `[0, 1)`, one for each code even where `sampling` picks
    /// the best.
    pub fn frame(
        &self,
        projector: &Projector,
        hidden: &[f32],
        code0: u32,
        sampling: &CodeSampling,
        draw: &mut dyn FnMut() -> f32,
    ) -> Result<CodeFrame> {
        let width = self.width();
        if hidden.len() != width {
            return Err(Error::invalid(format!(
                "a hidden state of {} values for a backbone of {width}",
                hidden.len()
            )));
        }
        let known = self.entries.min(self.first.rows).min(self.inputs.rows);
        if code0 as usize >= known {
            return Err(Error::invalid(format!(
                "code {code0} is not one of the {known} semantic codes"
            )));
        }
        let map = projector.gguf().mapping();
        let mut cache = self.predictor.cache();
        // The hidden state fills the first place, and scores no code.
        self.predictor.step(projector, &mut cache, hidden.to_vec());
        let mut codes = vec![code0];
        let mut row = vec![0.0f32; width];
        for _ in 1..self.codec.groups() {
            let last = *codes.last().expect("the semantic code at least");
            read_row(map, &self.inputs.matrix, last as usize, &mut row);
            let out = self.predictor.step(projector, &mut cache, row.clone());
            let scores = self.predictor.multiply(projector, &out, &self.head);
            codes.push(predictor::sample(&scores, sampling, draw()));
        }
        let row = self.row(projector, &codes);
        Ok(CodeFrame { codes, row })
    }

    /// The row the backbone reads for a frame of `codes`: its row of the
    /// semantic code, and of each code in its codebook's table, over the root
    /// of their count. The codes must be in their tables.
    pub fn row(&self, projector: &Projector, codes: &[u32]) -> Vec<f32> {
        let map = projector.gguf().mapping();
        let mut row = vec![0.0f32; self.width()];
        let mut sum = vec![0.0f32; self.width()];
        read_row(map, &self.first.matrix, codes[0] as usize, &mut sum);
        for (group, &code) in codes.iter().enumerate() {
            read_row(
                map,
                &self.tables.matrix,
                group * self.entries + code as usize,
                &mut row,
            );
            sum.iter_mut().zip(&row).for_each(|(s, r)| *s += r);
        }
        let scale = 1.0 / ((codes.len() + 1) as f32).sqrt();
        sum.iter_mut().for_each(|s| *s *= scale);
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::testing::Builder;
    use crate::media::synth::dac::tests::{REST, SHAPE, tensor, tiny_with};
    use crate::media::synth::predictor::tests::{WIDTH, stack_oracle, tiny_stack};
    use crate::testing::Rng;

    /// The semantic codes of the tiny fast AR, the entries of its tables.
    const CODES: usize = 7;

    /// A tiny Fish S2: the tiny decoder of `codec.rs` for Fish, three codes
    /// a frame, and a fast AR as wide as its backbone.
    fn tiny(seed: u64) -> (Projector, FishS2) {
        let mut rng = Rng(seed);
        let projector = tiny_with(DacFamily::Fish, seed, |file: &mut Builder| {
            tiny_stack(file, &mut rng);
            let mut put = |name: &str, dims: &[u64]| {
                let n = dims.iter().product::<u64>() as usize;
                file.tensor_f32(name, dims, &rng.floats(n, -1.0, 1.0));
            };
            let (w, e) = (WIDTH as u64, CODES as u64);
            put("a.gen.code.tok_embd.weight", &[w, e]);
            put("a.gen.code.head.weight", &[w, REST as u64]);
            put("a.gen.code.embd.weight", &[w, e, 3]);
            put("a.gen.code.out_embd.weight", &[w, e]);
        });
        let codec = Dac::bind_shaped(&projector, DacFamily::Fish, SHAPE).unwrap();
        let synth = FishS2::bind_with(&projector, codec).unwrap();
        (projector, synth)
    }

    #[test]
    fn a_frame_is_the_fast_ars_best_codes_and_the_mean_of_their_rows() {
        let (projector, synth) = tiny(3);
        let file = projector.gguf();
        let hidden = Rng(4).floats(WIDTH, -1.0, 1.0);
        let mut draws = 0;
        let frame = synth
            .frame(&projector, &hidden, 5, &CodeSampling::GREEDY, &mut || {
                draws += 1;
                0.5
            })
            .unwrap();
        assert_eq!(draws, 2, "a draw for each code the fast AR picks");
        let row = |name: &str, entries: usize, index: usize| -> Vec<f64> {
            let all = tensor(file, name);
            let width = all.len() / entries;
            all[index * width..(index + 1) * width].to_vec()
        };
        let input = |code: usize| row("a.gen.code.tok_embd.weight", CODES, code);
        let mut ins = vec![hidden.iter().map(|&v| f64::from(v)).collect(), input(5)];
        let mut codes = vec![5u32];
        for place in 1..3 {
            let outs = stack_oracle(file, &ins, ROPE_BASE);
            let head = tensor(file, "a.gen.code.head.weight");
            let scores: Vec<f64> = head
                .chunks(WIDTH)
                .map(|h| h.iter().zip(&outs[place]).map(|(a, b)| a * b).sum())
                .collect();
            let best = (0..REST).fold(0, |b, i| if scores[i] > scores[b] { i } else { b });
            codes.push(best as u32);
            ins.push(input(best));
        }
        assert_eq!(frame.codes, codes);
        let mut sum = row("a.gen.code.out_embd.weight", CODES, 5);
        for (group, &code) in codes.iter().enumerate() {
            let table = row(
                "a.gen.code.embd.weight",
                3 * CODES,
                group * CODES + code as usize,
            );
            sum.iter_mut().zip(&table).for_each(|(s, t)| *s += t);
        }
        for (got, want) in frame.row.iter().zip(&sum) {
            assert!((f64::from(*got) - want / 2.0).abs() < 1e-5);
        }
        let wave = synth
            .codec()
            .decode(&projector, &mut synth.codec().state(), &frame.codes)
            .unwrap();
        assert_eq!(wave.len(), synth.codec().samples_per_frame());
        assert!(wave.iter().all(|v| v.abs() < 1.0), "a tanh at the end");
    }

    #[test]
    fn a_frame_takes_a_backbone_row_and_a_semantic_code() {
        let (projector, synth) = tiny(5);
        let hidden = vec![0.1; WIDTH];
        let mut draw = || 0.5;
        let greedy = CodeSampling::GREEDY;
        assert!(
            synth
                .frame(&projector, &hidden[1..], 0, &greedy, &mut draw)
                .is_err()
        );
        let past = CODES as u32;
        assert!(
            synth
                .frame(&projector, &hidden, past, &greedy, &mut draw)
                .is_err()
        );
        let mut rng = Rng(8);
        for _ in 0..20 {
            let frame = synth
                .frame(&projector, &hidden, 1, &FishS2::SAMPLING, &mut || {
                    rng.range(0.0, 1.0)
                })
                .unwrap();
            assert!(frame.codes[1..].iter().all(|&c| (c as usize) < REST));
        }
    }
}
