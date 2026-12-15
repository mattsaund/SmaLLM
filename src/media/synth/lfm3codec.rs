//! LFM3's liquid codec, the half that makes sound of codes: the decoder of
//! `lfm3a_gen`, as llama.cpp's `mtmd` runs it and LFM3-Omni's own code does
//! (`modeling_liquid_codec.py`).
//!
//! A frame holds a code of each of 12 codebooks and makes 80 ms of sound.
//! Each code stands for four numbers of a finite scalar quantizer, whose
//! levels are 8, 7, 6 and 6, and the file holds the table of them. The 48
//! numbers of a frame are mapped to the quantizer's width and then to the
//! decoder's, and each frame becomes six rows. Eight LFM3 layers follow
//! (`lfm3speech.rs`): short convolutions, and attention of each row to
//! itself and the 29 rows before it, each half of a layer normed before and
//! after. An RMS norm and a map make each row the logs of the magnitudes
//! and the phases of a spectrum of 641 bins. The inverse short-time Fourier
//! transform of 1,280 points, a Hann window and 320 samples apart, makes
//! each row 320 samples at 24 kHz.
//!
//! A [`CodecStream`] keeps what the next frames need: the place of the next
//! row, the last inputs of each convolution, the last keys and values of
//! each attention, and the samples the transform has not finished. So
//! frames decoded one at a time give the samples that all of them at once
//! give, but for rounding, and speech can be heard while it is made.
//!
//! The shape of the decoder is fixed by the codec's configuration
//! (`LiquidCodecConfig`), not written in the file. llama.cpp has it built in
//! and its converter checks it, and so it is built in here.

use std::f64::consts::PI;

use super::super::{Projector, vit};
use super::lfm3speech::{Attention, Layer, Mixer, multiply};
use crate::audio::fft::{Complex, RealFft};
use crate::error::{Error, Result};
use crate::model::Linear;

/// The rows of each frame of the codec, one for each frame of the
/// transform.
const STACK: usize = 6;

/// The rows each row of the decoder's attention sees, its own among them.
const WINDOW: usize = 30;

/// The points of the transform, and the samples between its frames.
const N_FFT: usize = 1280;
const HOP: usize = 320;

/// The bins of a spectrum.
const BINS: usize = N_FFT / 2 + 1;

/// The samples dropped at the start and at the end: half of what the
/// windows overlap, so each frame of the transform stands for `HOP` of them.
const TRIM: usize = (N_FFT - HOP) / 2;

/// The epsilon of every norm of the decoder.
const EPS: f32 = 1e-5;

/// The samples a second of the sound it makes.
const RATE: u32 = 24_000;

/// The decoder of LFM3's liquid codec.
pub struct Codec {
    /// The finite scalar quantizer's numbers of each code, `dims` a code.
    table: Vec<f32>,
    dims: usize,
    /// The codes of the table: every codebook's but the end of the speech.
    codes: usize,
    codebooks: usize,
    /// A frame's numbers to the quantizer's width, and that to the
    /// decoder's.
    quantized: Linear,
    input: Linear,
    layers: Vec<(Layer, Mixer)>,
    norm: Vec<f32>,
    /// Each row to the logs of a spectrum's magnitudes and its phases.
    head: Linear,
    width: usize,
}

/// What a stream of frames keeps between calls: see the module's notes.
pub struct CodecStream {
    /// The place of the next row.
    place: usize,
    /// For each layer with a convolution, the products its last rows
    /// made, which the next rows read. Empty for attention.
    tails: Vec<Vec<f32>>,
    /// For each layer with attention, the keys and values of its last rows,
    /// which the next rows see. Empty for a convolution.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    istft: Istft,
}

impl Codec {
    /// Binds the decoder of a file whose generator of sounds is `lfm3a_gen`.
    /// Its tensors are under `a.gen.wav.`.
    pub fn bind(projector: &Projector) -> Result<Codec> {
        let file = projector.gguf();
        let name = "a.gen.wav.quant.first.codebook.weight";
        let (dims, codes) = match file.tensor(name) {
            Some(tensor) if tensor.dims.len() == 2 => (tensor.dims[0], tensor.dims[1]),
            _ => return Err(Error::format(format!("{name} is not a table of codes"))),
        };
        let rows = |name: &str| {
            file.tensor(name)
                .map(|tensor| (tensor.cols(), tensor.rows()))
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let (numbers, quantizer) = rows("a.gen.wav.quant.first.out_proj.weight")?;
        let (_, width) = rows("a.gen.wav.tfm.in_proj.weight")?;
        if dims == 0 || codes == 0 || numbers % dims != 0 || width == 0 {
            return Err(Error::format(
                "the codec's quantizer does not fit its table",
            ));
        }
        let prefix = "a.gen.wav.tfm";
        let mut layers = Vec::new();
        while file
            .tensor(&format!("{prefix}.blk.{}.ln1.weight", layers.len()))
            .is_some()
        {
            let index = layers.len();
            layers.push((
                Layer::bind(projector, prefix, index, width)?,
                Mixer::bind(projector, prefix, index, width)?,
            ));
        }
        if layers.is_empty() {
            return Err(Error::format("the codec's decoder has no layers"));
        }
        Ok(Codec {
            table: projector.vector(name, dims * codes)?,
            dims,
            codes,
            codebooks: numbers / dims,
            quantized: projector.linear("a.gen.wav.quant.first.out_proj", quantizer, numbers)?,
            input: projector.linear("a.gen.wav.tfm.in_proj", width, quantizer)?,
            layers,
            norm: projector.vector("a.gen.wav.tfm.output_norm.weight", width)?,
            head: projector.linear("a.gen.wav.tfm.out_proj", 2 * BINS, width)?,
            width,
        })
    }

    /// The codes of each frame, one of each codebook.
    pub fn codebooks(&self) -> usize {
        self.codebooks
    }

    /// The codes of each codebook that it decodes: all but the end of the
    /// speech.
    pub fn codes(&self) -> usize {
        self.codes
    }

    /// The samples each frame makes.
    pub fn samples_per_frame(&self) -> usize {
        STACK * HOP
    }

    /// The samples a second of the sound it makes.
    pub fn rate(&self) -> u32 {
        RATE
    }

    /// The start of a stream of frames.
    pub fn stream(&self) -> CodecStream {
        let mut stream = CodecStream {
            place: 0,
            tails: Vec::with_capacity(self.layers.len()),
            keys: vec![Vec::new(); self.layers.len()],
            values: vec![Vec::new(); self.layers.len()],
            istft: Istft::new(),
        };
        for (_, mixer) in &self.layers {
            stream.tails.push(match mixer {
                Mixer::Conv(conv) => vec![0.0; conv.history() * self.width],
                Mixer::Attention(_) => Vec::new(),
            });
        }
        stream
    }

    /// The spectra of the frames of `codes`, a code of each codebook a
    /// frame, after the frames `stream` has seen: six rows a frame, each the
    /// logs of 641 magnitudes and then their phases. This is what
    /// llama.cpp's graph makes, before the transform.
    pub fn spectra(
        &self,
        projector: &Projector,
        stream: &mut CodecStream,
        codes: &[u32],
    ) -> Result<Vec<f32>> {
        let per = self.codebooks;
        let whole = !codes.is_empty()
            && codes.len() % per == 0
            && codes.iter().all(|&code| (code as usize) < self.codes);
        if !whole {
            return Err(Error::invalid(format!(
                "the codec decodes whole frames of {per} codes below {}",
                self.codes
            )));
        }
        let ours = stream.tails.len() == self.layers.len()
            && self
                .layers
                .iter()
                .zip(&stream.tails)
                .all(|((_, mixer), tail)| match mixer {
                    Mixer::Conv(conv) => tail.len() == conv.history() * self.width,
                    Mixer::Attention(_) => tail.is_empty(),
                });
        if !ours {
            return Err(Error::invalid("the stream is another codec's"));
        }
        let (d, frames) = (self.width, codes.len() / per);
        let mut numbers = Vec::with_capacity(codes.len() * self.dims);
        for &code in codes {
            numbers.extend_from_slice(&self.table[code as usize * self.dims..][..self.dims]);
        }
        let mut latent = vec![0.0f32; frames * self.quantized.rows];
        let numbers_width = per * self.dims;
        multiply(
            projector,
            &numbers,
            numbers_width,
            &mut [(&self.quantized, &mut latent)],
        );
        let mut embedded = vec![0.0f32; frames * d];
        let quantizer = self.quantized.rows;
        multiply(
            projector,
            &latent,
            quantizer,
            &mut [(&self.input, &mut embedded)],
        );
        // Each frame becomes its rows, as `nearest-exact` interpolation by a
        // whole factor repeats it.
        let mut x = Vec::with_capacity(frames * STACK * d);
        for row in embedded.chunks(d) {
            for _ in 0..STACK {
                x.extend_from_slice(row);
            }
        }
        for (index, (layer, mixer)) in self.layers.iter().enumerate() {
            let normed = layer.mixer_input(&x, EPS);
            let mixed = match mixer {
                Mixer::Conv(conv) => conv.run(projector, &normed, d, &mut stream.tails[index]),
                Mixer::Attention(attention) => attend_window(
                    projector,
                    attention,
                    &normed,
                    d,
                    stream.place,
                    (&mut stream.keys[index], &mut stream.values[index]),
                ),
            };
            layer.finish(projector, &mut x, mixed, EPS);
        }
        stream.place += frames * STACK;
        for row in x.chunks_mut(d) {
            vit::rms_norm(row, &self.norm, EPS);
        }
        let mut spectra = vec![0.0f32; frames * STACK * 2 * BINS];
        multiply(projector, &x, d, &mut [(&self.head, &mut spectra)]);
        Ok(spectra)
    }

    /// The samples of the frames of `codes`, after those `stream` has seen.
    /// The transform holds back the samples that later frames still add to,
    /// which [`finish`](Self::finish) gives at the end. So the first call
    /// gives 480 samples fewer than its frames make, and the others as
    /// many.
    pub fn decode(
        &self,
        projector: &Projector,
        stream: &mut CodecStream,
        codes: &[u32],
    ) -> Result<Vec<f32>> {
        let spectra = self.spectra(projector, stream, codes)?;
        let mut samples = Vec::with_capacity(spectra.len() / (2 * BINS) * HOP);
        for frame in spectra.chunks_exact(2 * BINS) {
            let (logs, phases) = frame.split_at(BINS);
            stream.istft.push(logs, phases, &mut samples);
        }
        Ok(samples)
    }

    /// The last samples of a stream, and a new start for it: the stream
    /// forgets its frames, as llama.cpp's flush does. Nothing for a stream
    /// that had no frames.
    pub fn finish(&self, stream: &mut CodecStream) -> Vec<f32> {
        let mut samples = Vec::new();
        stream.istft.finish(&mut samples);
        *stream = self.stream();
        samples
    }
}

/// The attention of rows in the places from `place` on: each sees itself
/// and the rows before it in the window, those of this call and the last
/// of the calls before, whose keys and values `keys` and `values` hold.
/// They then hold the last of this call's, for the next.
fn attend_window(
    projector: &Projector,
    attention: &Attention,
    x: &[f32],
    width: usize,
    place: usize,
    (keys, values): (&mut Vec<f32>, &mut Vec<f32>),
) -> Vec<f32> {
    let projected = attention.project(projector, x, width, EPS, place);
    let kv = attention.kv_width();
    let cached = keys.len() / kv;
    keys.extend_from_slice(&projected.keys);
    values.extend_from_slice(&projected.values);
    // Query `q` is key `q + cached`, and sees the window that ends there.
    let attended = attention.attend(&projected, &keys[..], &values[..], |query| {
        (query + cached + 1).saturating_sub(WINDOW)..query + cached + 1
    });
    let total = keys.len() / kv;
    let dropped = total - total.min(WINDOW - 1);
    keys.drain(..dropped * kv);
    values.drain(..dropped * kv);
    attention.output(projector, &attended)
}

/// The inverse short-time Fourier transform, a frame at a time, as the
/// codec's `LiquidCodecISTFT` and its trims make it, and llama.cpp's
/// streaming one: each spectrum's inverse transform (PyTorch's `irfft`)
/// times a periodic Hann window, added where the frames overlap, and
/// divided by the sum of the squared windows. [`TRIM`] samples are dropped
/// at the start and at the end.
struct Istft {
    fft: RealFft,
    window: Vec<f32>,
    /// The windowed frames summed, and their squared windows, from the
    /// first sample not yet put out on.
    sum: Vec<f32>,
    envelope: Vec<f32>,
    /// The samples still to drop at the start.
    skip: usize,
    /// Whether a frame came since the start: the end is only put out after
    /// one.
    started: bool,
    spectrum: Vec<Complex>,
    signal: Vec<f32>,
}

impl Istft {
    fn new() -> Istft {
        // A periodic Hann window, computed as llama.cpp does.
        let window = (0..N_FFT)
            .map(|i| {
                let angle = (2.0 * PI * i as f64 / N_FFT as f64) as f32;
                (0.5 * (1.0 - f64::from(angle.cos()))) as f32
            })
            .collect();
        Istft {
            fft: RealFft::new(N_FFT),
            window,
            sum: vec![0.0; N_FFT],
            envelope: vec![0.0; N_FFT],
            skip: TRIM,
            started: false,
            spectrum: vec![Complex::default(); BINS],
            signal: vec![0.0; N_FFT],
        }
    }

    /// Adds the frame of `logs` of magnitudes and `phases`, and puts out the
    /// samples no later frame adds to.
    fn push(&mut self, logs: &[f32], phases: &[f32], out: &mut Vec<f32>) {
        for (bin, (log, phase)) in self.spectrum.iter_mut().zip(logs.iter().zip(phases)) {
            let magnitude = log.exp();
            *bin = Complex::new(magnitude * phase.cos(), magnitude * phase.sin());
        }
        self.fft.inverse(&self.spectrum, &mut self.signal);
        let windowed = self.signal.iter().zip(&self.window);
        for ((sum, envelope), (value, w)) in
            self.sum.iter_mut().zip(&mut self.envelope).zip(windowed)
        {
            *sum += value * w;
            *envelope += w * w;
        }
        self.started = true;
        self.put_out(HOP, out);
    }

    /// Puts out `count` samples, less those still to drop at the start, and
    /// moves the sums on.
    fn put_out(&mut self, count: usize, out: &mut Vec<f32>) {
        for (sum, envelope) in self.sum[..count].iter().zip(&self.envelope[..count]) {
            if self.skip > 0 {
                self.skip -= 1;
                continue;
            }
            // The windows' sum is never small where samples are kept. Where
            // it is nothing, at the very first sample, llama.cpp keeps the
            // sum rather than divide, which only matters to dropped samples.
            out.push(match *envelope > 1e-8 {
                true => sum / envelope,
                false => *sum,
            });
        }
        for buffer in [&mut self.sum, &mut self.envelope] {
            buffer.copy_within(count.., 0);
            buffer[N_FFT - count..].fill(0.0);
        }
    }

    /// The samples the last frames hold, less those dropped at the end, and
    /// a new start.
    fn finish(&mut self, out: &mut Vec<f32>) {
        if self.started {
            self.put_out(N_FFT - HOP - TRIM, out);
        }
        self.sum.fill(0.0);
        self.envelope.fill(0.0);
        self.skip = TRIM;
        self.started = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::media::synth::lfm3speech::tests::{Numbers, layer, plain, projector};

    /// The shape of the tiny codec of the tests: two codebooks of six codes
    /// of two numbers, a quantizer 4 wide, rows of 8.
    const CODEBOOKS: usize = 2;
    const DIMS: usize = 2;
    const CODES: usize = 6;
    const WIDTH: usize = 8;

    /// A tiny codec: a convolution of 3, attention with two heads of 4 over
    /// one of keys and values, and a convolution of 4, all with norms after
    /// both halves, and the real spectra.
    fn codec_file(builder: &mut Builder) {
        codec_file_of(builder, CODEBOOKS, CODES);
    }

    /// The same codec for frames of `codebooks` codes, each of `codes`.
    fn codec_file_of(builder: &mut Builder, codebooks: usize, codes: usize) {
        let mut numbers = Numbers::new(21);
        let prefix = "a.gen.wav.tfm";
        layer(builder, &mut numbers, prefix, 0, WIDTH, None, 3, true);
        layer(
            builder,
            &mut numbers,
            prefix,
            1,
            WIDTH,
            Some((2, 1, 4)),
            0,
            true,
        );
        layer(builder, &mut numbers, prefix, 2, WIDTH, None, 4, true);
        let mut tensor = |name: &str, dims: &[usize], around: f32, scale: f32| {
            let values: Vec<f32> = numbers
                .take(dims.iter().product(), scale)
                .into_iter()
                .map(|value| value + around)
                .collect();
            let dims: Vec<u64> = dims.iter().map(|&dim| dim as u64).collect();
            builder.tensor_f32(name, &dims, &values);
        };
        tensor(
            "a.gen.wav.quant.first.codebook.weight",
            &[DIMS, codes],
            0.0,
            1.0,
        );
        tensor(
            "a.gen.wav.quant.first.out_proj.weight",
            &[codebooks * DIMS, 4],
            0.0,
            0.7,
        );
        tensor("a.gen.wav.quant.first.out_proj.bias", &[4], 0.0, 0.1);
        tensor("a.gen.wav.tfm.in_proj.weight", &[4, WIDTH], 0.0, 0.7);
        tensor("a.gen.wav.tfm.in_proj.bias", &[WIDTH], 0.0, 0.1);
        tensor("a.gen.wav.tfm.output_norm.weight", &[WIDTH], 1.0, 0.2);
        tensor(
            "a.gen.wav.tfm.out_proj.weight",
            &[WIDTH, 2 * BINS],
            0.0,
            0.3,
        );
        tensor("a.gen.wav.tfm.out_proj.bias", &[2 * BINS], -1.0, 0.5);
    }

    /// The codes of `frames` frames that look random.
    fn codes(frames: usize) -> Vec<u32> {
        (0..frames * CODEBOOKS)
            .map(|i| ((i * 7 + i / 3) % CODES) as u32)
            .collect()
    }

    /// The spectra of `codes` by the plain math, all frames at once.
    fn plain_spectra(file: &Gguf, codes: &[u32]) -> Vec<Vec<f64>> {
        use plain::*;
        let (prefix, eps) = ("a.gen.wav.tfm", 1e-5);
        let table = values(file, "a.gen.wav.quant.first.codebook.weight");
        let mut rows = Rows::new();
        for frame in codes.chunks(CODEBOOKS) {
            let numbers: Vec<f64> = frame
                .iter()
                .flat_map(|&code| table[code as usize * DIMS..][..DIMS].to_vec())
                .collect();
            let latent = map(file, "a.gen.wav.quant.first.out_proj", &numbers);
            let embedded = map(file, "a.gen.wav.tfm.in_proj", &latent);
            rows.extend(std::iter::repeat_n(embedded, STACK));
        }
        for index in 0..3 {
            let convolved = file
                .tensor(&format!("{prefix}.blk.{index}.conv_dw.weight"))
                .is_some();
            layer(
                file,
                prefix,
                index,
                &mut rows,
                eps,
                |normed| match convolved {
                    true => {
                        let inputs: Vec<(Vec<f64>, Vec<f64>)> = normed
                            .iter()
                            .map(|row| conv_inputs(file, prefix, index, row))
                            .collect();
                        (0..normed.len())
                            .map(|t| {
                                let bx: Vec<&[f64]> =
                                    inputs[..=t].iter().map(|(bx, _)| &bx[..]).collect();
                                conv(file, prefix, index, &bx, &inputs[t].1)
                            })
                            .collect()
                    }
                    false => {
                        let projected: Vec<Row> = normed
                            .iter()
                            .enumerate()
                            .map(|(place, row)| project(file, prefix, index, row, place, eps))
                            .collect();
                        (0..normed.len())
                            .map(|t| {
                                let first = (t + 1).saturating_sub(WINDOW);
                                let seen: Vec<&Row> = projected[first..=t].iter().collect();
                                attend(file, prefix, index, &projected[t], &seen)
                            })
                            .collect()
                    }
                },
            );
        }
        let norm = values(file, "a.gen.wav.tfm.output_norm.weight");
        rows.iter()
            .map(|row| map(file, "a.gen.wav.tfm.out_proj", &rms(row, &norm, eps)))
            .collect()
    }

    /// The samples of spectra by the codec's own transform, in double
    /// precision: `irfft` by its definition, the window, the overlap, the
    /// envelope and the trims.
    fn plain_wave(spectra: &[Vec<f64>]) -> Vec<f64> {
        let n = N_FFT;
        let length = (spectra.len() - 1) * HOP + n;
        let (mut sum, mut envelope) = (vec![0.0; length], vec![0.0; length]);
        let turns: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let angle = 2.0 * PI * i as f64 / n as f64;
                (angle.cos(), angle.sin())
            })
            .collect();
        for (frame, spectrum) in spectra.iter().enumerate() {
            let (logs, phases) = spectrum.split_at(BINS);
            let bins: Vec<(f64, f64)> = logs
                .iter()
                .zip(phases)
                .map(|(log, phase)| (log.exp() * phase.cos(), log.exp() * phase.sin()))
                .collect();
            for j in 0..n {
                // The first and the last bin count once, and only their
                // real parts; the others stand for their mirrors as well.
                let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                let mut value = bins[0].0 + sign * bins[BINS - 1].0;
                for (k, &(re, im)) in bins.iter().enumerate().take(BINS - 1).skip(1) {
                    let (cos, sin) = turns[j * k % n];
                    value += 2.0 * (re * cos - im * sin);
                }
                let w = 0.5 * (1.0 - turns[j].0);
                sum[frame * HOP + j] += value / n as f64 * w;
                envelope[frame * HOP + j] += w * w;
            }
        }
        (TRIM..length - TRIM)
            .map(|i| sum[i] / envelope[i])
            .collect()
    }

    /// How far `got` is from `want`, as the ratio of the energy of the
    /// difference to that of `want`, in decibels.
    fn decibels(got: &[f32], want: &[f64]) -> f64 {
        assert_eq!(got.len(), want.len());
        let noise: f64 = got
            .iter()
            .zip(want)
            .map(|(a, b)| (f64::from(*a) - b).powi(2))
            .sum();
        let signal: f64 = want.iter().map(|b| b * b).sum();
        10.0 * (noise / signal).log10()
    }

    #[test]
    fn spectra_follow_the_plain_math() {
        let projector = projector(codec_file);
        let codec = Codec::bind(&projector).unwrap();
        assert_eq!((codec.codebooks(), codec.samples_per_frame()), (2, 1920));
        // Six frames are 36 rows, more than the attention's window.
        let codes = codes(6);
        let want = plain_spectra(projector.gguf(), &codes);
        let mut stream = codec.stream();
        let got = codec.spectra(&projector, &mut stream, &codes).unwrap();
        assert_eq!(got.len(), want.len() * 2 * BINS);
        for (row, (got, want)) in got.chunks(2 * BINS).zip(&want).enumerate() {
            for (bin, (got, want)) in got.iter().zip(want).enumerate() {
                assert!(
                    (f64::from(*got) - want).abs() < 1e-4 * (1.0 + want.abs()),
                    "row {row} value {bin}: {got} for {want}"
                );
            }
        }
    }

    #[test]
    fn a_stream_gives_what_all_frames_at_once_give() {
        let projector = projector(codec_file);
        let codec = Codec::bind(&projector).unwrap();
        let codes = codes(8);
        let mut stream = codec.stream();
        let mut whole = codec.decode(&projector, &mut stream, &codes).unwrap();
        // Each row puts out as many samples as it stands for, but the
        // stream drops the start of the first.
        assert_eq!(whole.len(), 8 * 1920 - TRIM);
        whole.extend(codec.finish(&mut stream));
        assert_eq!(whole.len(), 8 * 1920);
        // The same frames in parts, by a stream that finished before.
        codec.decode(&projector, &mut stream, &codes[..6]).unwrap();
        codec.finish(&mut stream);
        let mut parts = Vec::new();
        for range in [0..1, 1..4, 4..6, 6..8] {
            let part = &codes[range.start * CODEBOOKS..range.end * CODEBOOKS];
            parts.extend(codec.decode(&projector, &mut stream, part).unwrap());
        }
        parts.extend(codec.finish(&mut stream));
        let whole: Vec<f64> = whole.iter().map(|&v| f64::from(v)).collect();
        let apart = decibels(&parts, &whole);
        assert!(apart < -100.0, "the parts are {apart} dB from the whole");
        // A stream that had no frames ends with nothing.
        assert!(codec.finish(&mut stream).is_empty());
    }

    #[test]
    fn the_transform_is_the_codec_s() {
        let projector = projector(codec_file);
        let codec = Codec::bind(&projector).unwrap();
        let codes = codes(2);
        let spectra = codec
            .spectra(&projector, &mut codec.stream(), &codes)
            .unwrap();
        let mut stream = codec.stream();
        let mut samples = codec.decode(&projector, &mut stream, &codes).unwrap();
        samples.extend(codec.finish(&mut stream));
        let spectra: Vec<Vec<f64>> = spectra
            .chunks(2 * BINS)
            .map(|row| row.iter().map(|&v| f64::from(v)).collect())
            .collect();
        let want = plain_wave(&spectra);
        let apart = decibels(&samples, &want);
        assert!(
            apart < -100.0,
            "the samples are {apart} dB from the codec's transform"
        );
    }

    /// A file with both halves of LFM3's synthesizer binds as one, when
    /// they fit: the codec decodes every code of the depth decoder's
    /// codebooks but the end of the speech.
    #[test]
    fn both_halves_bind_as_the_synthesizer() {
        use crate::media::synth::Synth;
        use crate::media::synth::lfm3speech::tests::decoder_file;
        let whole = projector(|builder| {
            decoder_file(builder);
            codec_file_of(builder, 6, 4);
        });
        let synth = Synth::bind(&whole).unwrap();
        assert!(matches!(synth, Synth::Lfm3 { .. }));
        assert_eq!(
            (synth.kind(), synth.rate(), synth.channels()),
            ("lfm3a_gen", 24_000, 1)
        );
        // Codebooks of another count, and of other codes.
        for (codebooks, codes) in [(2, 4), (6, 5)] {
            let apart = projector(|builder| {
                decoder_file(builder);
                codec_file_of(builder, codebooks, codes);
            });
            assert!(
                Synth::bind(&apart).is_err(),
                "{codebooks} codebooks of {codes}"
            );
        }
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        let projector = projector(codec_file);
        let codec = Codec::bind(&projector).unwrap();
        let mut stream = codec.stream();
        // Part of a frame, a code past the table, and no codes.
        assert!(codec.decode(&projector, &mut stream, &[0, 1, 2]).is_err());
        assert!(codec.decode(&projector, &mut stream, &[0, 6]).is_err());
        assert!(codec.decode(&projector, &mut stream, &[]).is_err());
        // A stream of another shape.
        stream.tails.pop();
        assert!(codec.decode(&projector, &mut stream, &[0, 1]).is_err());
        // A layer with parts of both mixers.
        let mut numbers = Numbers::new(4);
        let mixed = super::super::lfm3speech::tests::projector(|builder| {
            codec_file(builder);
            let values = numbers.take(3 * WIDTH, 0.5);
            builder.tensor_f32(
                "a.gen.wav.tfm.blk.1.conv_dw.weight",
                &[3, WIDTH as u64],
                &values,
            );
        });
        assert!(Codec::bind(&mixed).is_err());
    }
}
