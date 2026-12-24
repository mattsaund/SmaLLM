//! Qwen3-TTS's synthesizer (`qwen3tts_gen`): what makes speech of the codes
//! its talker writes.
//!
//! The talker, a language model that SmaLLM runs as `qwen3tts`, picks the
//! first code of each frame, one of the first codebook's 2,048. The code
//! predictor picks the other 15 ([`Qwen3Tts::frame`]): its first row is the
//! talker's hidden state, its second the talker's row of the first code, and
//! each row after that the row of the code picked last in that code's own
//! table, mapped from the talker's width to its own. Each of its 15 places
//! has a head of its own. The talker then reads the sum of the frame's 16
//! rows. Twelve and a half frames make a second, which the decoder
//! ([`Dac`]) turns into 1,920 samples at 24 kHz each.
//!
//! llama.cpp draws the 15 codes in its graph from the best 50 without a
//! temperature (`mtmd_gen_inp_default`: "TODO: handle this on graph"). The
//! model's code draws them at its `subtalker_temperature` of 0.9, and this
//! follows the model.
//!
//! Files made since llama.cpp knows it also hold the encoder of the model's
//! codec, a Mimi of 16 codebooks, which reads a recording as codes
//! ([`Qwen3Tts::codes_of`]). A voice is cloned more closely with them: the
//! talker reads the recording's words and frames as if it had just spoken
//! them.

use super::super::Projector;
use super::dac::{Dac, DacFamily};
use super::mimi::{Encoder, Gelu, Rope, SplitRvq};
use super::predictor::{self, Cache, CodeFrame, CodeSampling, Nucleus, Stack};
use crate::error::{Error, Result};
use crate::model::Linear;

/// The rotary base of the code predictor, from the model's
/// `code_predictor_config`. The files do not hold it.
const ROPE_BASE: f64 = 1_000_000.0;

/// The heads of the encoder's transformer, which the files do not hold
/// either.
const ENCODER_HEADS: usize = 8;

/// Qwen3-TTS's synthesizer, bound to the tensors of a file.
pub struct Qwen3Tts {
    predictor: Stack,
    /// The map from the talker's width to the predictor's, which a model
    /// whose two widths are one has none of.
    proj_in: Option<Linear>,
    /// The heads of the 15 places, and the tables of the codes they pick,
    /// `entries` rows each, stacked.
    heads: Linear,
    tables: Linear,
    entries: usize,
    /// The talker's rows of its own codes, the first codebook's among them.
    first: Linear,
    codec: Dac,
}

impl Qwen3Tts {
    /// How the model's code predictor draws its codes, from the model's
    /// `generation_config.json` (`subtalker_temperature`, `subtalker_top_k`,
    /// `subtalker_top_p`).
    pub const SAMPLING: CodeSampling = CodeSampling {
        temperature: 0.9,
        top_k: 50,
        top_p: 1.0,
        nucleus: Nucleus::Tempered,
    };

    /// Binds the synthesizer of a file whose kind is `qwen3tts_gen`.
    pub fn bind(projector: &Projector) -> Result<Qwen3Tts> {
        Qwen3Tts::bind_with(projector, Dac::bind(projector, DacFamily::Qwen3Tts)?)
    }

    /// [`bind`](Self::bind) with a decoder bound already, which tests make
    /// small.
    pub(crate) fn bind_with(projector: &Projector, codec: Dac) -> Result<Qwen3Tts> {
        let predictor = Stack::bind(projector, ROPE_BASE)?;
        let (heads, head_width, entries) = predictor::stacked(projector, "a.gen.code.head.weight")?;
        let (tables, talker, table_entries) =
            predictor::stacked(projector, "a.gen.code.embd.weight")?;
        let (first, first_width, _) = predictor::stacked(projector, "a.gen.code.out_embd.weight")?;
        let proj_in = match projector.gguf().tensor("a.gen.code.proj_in.weight") {
            Some(_) => Some(predictor::map(projector, "a.gen.code.proj_in")?),
            None => None,
        };
        let width = predictor.width();
        let mapped = match &proj_in {
            Some(map) => map.matrix.cols == talker && map.rows == width,
            None => talker == width,
        };
        let places = heads.rows / entries;
        let fits = mapped
            && head_width == width
            && table_entries == entries
            && tables.rows == heads.rows
            && first_width == talker
            && places + 1 == codec.groups()
            && entries <= codec.entries().1;
        if !fits {
            return Err(Error::format(
                "the code predictor's tables and heads do not fit it",
            ));
        }
        Ok(Qwen3Tts {
            predictor,
            proj_in,
            heads,
            tables,
            entries,
            first,
            codec,
        })
    }

    /// The width of the talker's rows, which [`frame`](Self::frame) reads
    /// and makes.
    pub fn width(&self) -> usize {
        self.first.matrix.cols
    }

    /// The decoder of its codes.
    pub fn codec(&self) -> &Dac {
        &self.codec
    }

    /// Whether the file has the encoder that [`codes_of`](Self::codes_of)
    /// runs.
    pub fn reads_sound(projector: &Projector) -> bool {
        let file = projector.gguf();
        file.tensor("a.gen.enc.quant.rest.codebook.weight")
            .is_some()
    }

    /// The codes of `samples`, a recording at 24 kHz: a frame of them for
    /// each 80 ms, the last one filled up.
    pub fn codes_of(&self, projector: &Projector, samples: &[f32]) -> Result<Vec<u32>> {
        let encoder = Encoder::bind_with(
            projector,
            "a.gen.enc.tfm",
            ENCODER_HEADS,
            Gelu::Erf,
            Rope::Halves,
        )?;
        let quantizer = SplitRvq::bind(projector, "a.gen.enc.quant", encoder.width())?;
        if quantizer.count() != self.codec.groups()
            || quantizer.bins() > self.entries.min(self.first.rows)
            || encoder.frame_samples() != self.codec.samples_per_frame()
        {
            return Err(Error::format("the codec's encoder is not the decoder's"));
        }
        quantizer.encode(projector, &encoder.encode_clip(projector, samples))
    }

    /// The row that the talker reads of the frame of `codes`: the sum of the
    /// rows of its codes, the first in the talker's table and each other in
    /// that of its place.
    pub fn row(&self, projector: &Projector, codes: &[u32]) -> Vec<f32> {
        let map = projector.gguf().mapping();
        let mut sum = vec![0.0f32; self.width()];
        let mut row = sum.clone();
        super::super::vision::read_row(map, &self.first.matrix, codes[0] as usize, &mut sum);
        for (place, &code) in codes[1..].iter().enumerate() {
            let at = place * self.entries + code as usize;
            super::super::vision::read_row(map, &self.tables.matrix, at, &mut row);
            sum.iter_mut().zip(&row).for_each(|(s, r)| *s += r);
        }
        sum
    }

    /// The codes of a frame whose first code the talker picked, `code0`,
    /// after the talker's hidden state `hidden`, and the row the talker
    /// reads next: the sum of the frame's 16 rows. Each of the 15 codes is
    /// drawn by a number from `draw`, in `[0, 1)`, one for each code even
    /// where `sampling` picks the best, as llama.cpp draws them.
    pub fn frame(
        &self,
        projector: &Projector,
        hidden: &[f32],
        code0: u32,
        sampling: &CodeSampling,
        draw: &mut dyn FnMut() -> f32,
    ) -> Result<CodeFrame> {
        let talker = self.width();
        if hidden.len() != talker {
            return Err(Error::invalid(format!(
                "a hidden state of {} values for a talker of {talker}",
                hidden.len()
            )));
        }
        if code0 as usize >= self.first.rows {
            return Err(Error::invalid(format!(
                "code {code0} is not one of the talker's {}",
                self.first.rows
            )));
        }
        let map = projector.gguf().mapping();
        let mut cache = self.predictor.cache();
        // The talker's hidden state fills the first place, and scores no
        // code.
        self.predictor
            .step(projector, &mut cache, self.mapped_in(projector, hidden));
        let mut row = vec![0.0f32; talker];
        super::super::vision::read_row(map, &self.first.matrix, code0 as usize, &mut row);
        let mut sum = row.clone();
        let mut codes = vec![code0];
        let places = self.heads.rows / self.entries;
        for place in 0..places {
            let code = self.next_code(projector, &mut cache, &row, place, sampling, draw());
            let at = place * self.entries + code as usize;
            super::super::vision::read_row(map, &self.tables.matrix, at, &mut row);
            sum.iter_mut().zip(&row).for_each(|(s, r)| *s += r);
            codes.push(code);
        }
        Ok(CodeFrame { codes, row: sum })
    }

    /// The code that the head of `place` picks after the talker's row
    /// `row`, which goes through the predictor at the next place of
    /// `cache`.
    fn next_code(
        &self,
        projector: &Projector,
        cache: &mut Cache,
        row: &[f32],
        place: usize,
        sampling: &CodeSampling,
        draw: f32,
    ) -> u32 {
        let out = self
            .predictor
            .step(projector, cache, self.mapped_in(projector, row));
        let head = self.heads.part(place * self.entries, self.entries);
        let scores = self.predictor.multiply(projector, &out, &head);
        predictor::sample(&scores, sampling, draw)
    }

    /// A row of the talker's width in the predictor's.
    fn mapped_in(&self, projector: &Projector, row: &[f32]) -> Vec<f32> {
        match &self.proj_in {
            Some(map) => self.predictor.multiply(projector, row, map),
            None => row.to_vec(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::testing::Builder;
    use crate::media::synth::dac::tests::{REST, SHAPE, apply, tensor, tiny_with};
    use crate::media::synth::predictor::tests::{WIDTH, stack_oracle, tiny_stack};
    use crate::testing::Rng;

    /// The width of the tiny talker's rows, and its codes.
    const TALKER: usize = 6;
    const TALKER_CODES: usize = 7;

    /// A tiny Qwen3-TTS: the tiny decoder of `codec.rs`, three codes a
    /// frame, and a predictor of two places between maps from the talker's
    /// width.
    fn tiny(seed: u64) -> (Projector, Qwen3Tts) {
        let mut rng = Rng(seed);
        let projector = tiny_with(DacFamily::Qwen3Tts, seed, |file: &mut Builder| {
            tiny_stack(file, &mut rng);
            let mut put = |name: &str, dims: &[u64], low: f32, high: f32| {
                let n = dims.iter().product::<u64>() as usize;
                file.tensor_f32(name, dims, &rng.floats(n, low, high));
            };
            let (t, w, e) = (TALKER as u64, WIDTH as u64, REST as u64);
            put("a.gen.code.proj_in.weight", &[t, w], -0.6, 0.6);
            put("a.gen.code.proj_in.bias", &[w], -0.1, 0.1);
            put("a.gen.code.head.weight", &[w, e, 2], -1.0, 1.0);
            put("a.gen.code.embd.weight", &[t, e, 2], -1.0, 1.0);
            put(
                "a.gen.code.out_embd.weight",
                &[t, TALKER_CODES as u64],
                -1.0,
                1.0,
            );
        });
        let codec = Dac::bind_shaped(&projector, DacFamily::Qwen3Tts, SHAPE).unwrap();
        let synth = Qwen3Tts::bind_with(&projector, codec).unwrap();
        (projector, synth)
    }

    #[test]
    fn a_frame_is_the_predictors_best_codes_and_the_sum_of_their_rows() {
        let (projector, synth) = tiny(3);
        let file = projector.gguf();
        let hidden = Rng(4).floats(TALKER, -1.0, 1.0);
        let mut draws = 0;
        let frame = synth
            .frame(&projector, &hidden, 2, &CodeSampling::GREEDY, &mut || {
                draws += 1;
                0.5
            })
            .unwrap();
        assert_eq!(draws, 2, "a draw for each code the predictor picks");
        // The oracle: the rows in, each place's head over what the blocks
        // make of its row, and the best code.
        let row = |name: &str, entries: usize, index: usize| -> Vec<f64> {
            let all = tensor(file, name);
            let width = all.len() / entries;
            all[index * width..(index + 1) * width].to_vec()
        };
        let wide = |v: &[f32]| v.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>();
        let first = row("a.gen.code.out_embd.weight", TALKER_CODES, 2);
        let proj = |r: &[f64]| apply(file, "a.gen.code.proj_in", &[r.to_vec()]).remove(0);
        let mut ins = vec![proj(&wide(&hidden)), proj(&first)];
        let mut sum = first.clone();
        let mut codes = vec![2u32];
        for place in 0..2 {
            let outs = stack_oracle(file, &ins, ROPE_BASE);
            let heads = tensor(file, "a.gen.code.head.weight");
            let head = &heads[place * REST * WIDTH..(place + 1) * REST * WIDTH];
            let scores: Vec<f64> = head
                .chunks(WIDTH)
                .map(|h| h.iter().zip(&outs[place + 1]).map(|(a, b)| a * b).sum())
                .collect();
            let best = (0..REST).fold(0, |b, i| if scores[i] > scores[b] { i } else { b });
            codes.push(best as u32);
            let table_row = row("a.gen.code.embd.weight", 2 * REST, place * REST + best);
            sum.iter_mut().zip(&table_row).for_each(|(s, r)| *s += r);
            ins.push(proj(&table_row));
        }
        assert_eq!(frame.codes, codes);
        for (got, want) in frame.row.iter().zip(&sum) {
            assert!((f64::from(*got) - want).abs() < 1e-5);
        }
        assert_eq!(synth.row(&projector, &frame.codes), frame.row);
        assert!(!Qwen3Tts::reads_sound(&projector));
        // The codes make a wave.
        let wave = synth
            .codec()
            .decode(&projector, &mut synth.codec().state(), &frame.codes)
            .unwrap();
        assert_eq!(wave.len(), synth.codec().samples_per_frame());
    }

    #[test]
    fn a_frame_takes_a_talker_row_and_one_of_its_codes() {
        let (projector, synth) = tiny(5);
        let hidden = vec![0.1; TALKER];
        let greedy = CodeSampling::GREEDY;
        let mut draw = || 0.5;
        assert!(
            synth
                .frame(&projector, &hidden[1..], 0, &greedy, &mut draw)
                .is_err()
        );
        let past = TALKER_CODES as u32;
        assert!(
            synth
                .frame(&projector, &hidden, past, &greedy, &mut draw)
                .is_err()
        );
        // Drawn codes are codes of the heads.
        let warm = CodeSampling {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            nucleus: Nucleus::Tempered,
        };
        let mut rng = Rng(8);
        for _ in 0..20 {
            let frame = synth
                .frame(&projector, &hidden, 1, &warm, &mut || rng.range(0.0, 1.0))
                .unwrap();
            assert!(frame.codes[1..].iter().all(|&c| (c as usize) < REST));
        }
    }
}
