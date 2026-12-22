//! Resemble AI's encoder of voices, which tells Chatterbox's talker who is
//! speaking: speech at 16 kHz to a unit vector of 256 values
//! (`voice_encoder.py`, after CorentinJ's Real-Time-Voice-Cloning).
//!
//! ```text
//! mel  = power in 40 mel bands                  100 frames a second, no log
//! h    = the last state of 3 LSTM layers        over each window of 160 frames
//! e    = relu(linear(h)) / its length
//! v    = sum of e / its length                  windows start 77 frames apart
//! ```
//!
//! Silence at both ends is cut off first, and the last window is filled with
//! zeros where most of it has sound, or left out. The windows do not see each
//! other, so they go through the LSTM side by side, a row for each.

use super::super::{Projector, vit};
use crate::audio::loudness;
use crate::audio::mel::{MirroredMel, Scale, mel_filters};
use crate::error::{Error, Result};
use crate::model::Linear;

/// The tensors of the encoder, under `a.ve.`.
const PREFIX: &str = "a.ve";

/// The samples of a frame of the spectrogram and between frames, and its
/// bands.
const FFT: usize = 400;
const HOP: usize = 160;
const BANDS: usize = 40;

/// The frames of a window, and between the starts of two: Resemble's 1.3
/// windows a second.
const WINDOW: usize = 160;
const STEP: usize = 77;

/// How much of the last window must have sound for it to count.
const COVERAGE: f64 = 0.8;

/// How far below the loudest frame silence is, in decibels.
const SILENCE: f64 = 20.0;

/// The windows that go through the LSTM at once, which bounds the memory for
/// a long recording.
const SIDE_BY_SIDE: usize = 16;

/// A layer of the LSTM: the maps of its input and of its state to the four
/// gates, in PyTorch's order: input, forget, cell and output.
struct Layer {
    input: Linear,
    state: Linear,
}

/// The encoder of voices, bound to the weights of its file.
pub(crate) struct VoiceEncoder {
    layers: Vec<Layer>,
    projection: Linear,
    /// The width of the LSTM's state.
    width: usize,
    mel: MirroredMel,
}

impl VoiceEncoder {
    /// Binds the encoder of `projector`. Its widths come from its tensors.
    pub(crate) fn bind(projector: &Projector) -> Result<VoiceEncoder> {
        let file = projector.gguf();
        let map = |part: &str, bias: &str, rows: usize, cols: usize| -> Result<Linear> {
            let mut map = vit::matrix_of(projector, &format!("{PREFIX}.{part}"), rows)?;
            if map.matrix.cols != cols {
                return Err(Error::format(format!(
                    "{PREFIX}.{part} reads {} values, not {cols}",
                    map.matrix.cols
                )));
            }
            map.bias = Some(projector.vector(&format!("{PREFIX}.{bias}"), rows)?);
            Ok(map)
        };
        let first = format!("{PREFIX}.lstm.bias_ih_l0");
        let width = match file.tensor(&first) {
            Some(tensor) if tensor.n_elements() % 4 == 0 => tensor.n_elements() / 4,
            _ => return Err(Error::format(format!("missing tensor: {first}"))),
        };
        let mut layers = Vec::new();
        let mut cols = BANDS;
        for index in 0.. {
            let name = |part: &str| format!("lstm.{part}_l{index}");
            if file
                .tensor(&format!("{PREFIX}.{}", name("weight_ih")))
                .is_none()
            {
                break;
            }
            layers.push(Layer {
                input: map(&name("weight_ih"), &name("bias_ih"), 4 * width, cols)?,
                state: map(&name("weight_hh"), &name("bias_hh"), 4 * width, width)?,
            });
            cols = width;
        }
        let bias = format!("{PREFIX}.proj.bias");
        let out = file.tensor(&bias).map_or(0, |tensor| tensor.n_elements());
        let filters = mel_filters(BANDS, FFT, 16_000, Scale::Slaney, true);
        Ok(VoiceEncoder {
            layers,
            projection: map("proj.weight", "proj.bias", out, width)?,
            width,
            mel: MirroredMel::new(FFT, HOP, FFT / 2, filters),
        })
    }

    /// The width of the vectors it makes.
    pub(crate) fn output_width(&self) -> usize {
        self.projection.rows
    }

    /// The vector of the voice in `samples`, speech at 16 kHz. `None` for
    /// silence.
    pub(crate) fn embed(&self, projector: &Projector, samples: &[f32]) -> Option<Vec<f32>> {
        let samples = &samples[loudness::speech(samples, SILENCE)];
        if samples.is_empty() {
            return None;
        }
        let frames = 1 + samples.len() / HOP;
        let mel = self.mel.frames(samples, frames, |power| power);
        let (windows, frames) = windows_of(frames);
        let mut mel: Vec<f32> = mel.into_iter().map(|value| value as f32).collect();
        mel.resize(frames * BANDS, 0.0);
        let mut sum = vec![0.0f32; self.output_width()];
        for first in (0..windows).step_by(SIDE_BY_SIDE) {
            let count = SIDE_BY_SIDE.min(windows - first);
            let starts: Vec<usize> = (first..first + count).map(|w| w * STEP).collect();
            let mut out = self.last_states(projector, &mel, &starts);
            for row in out.chunks_exact_mut(self.output_width()) {
                row.iter_mut().for_each(|value| *value = value.max(0.0));
                make_unit(row);
                vit::add(&mut sum, row);
            }
        }
        make_unit(&mut sum);
        sum.iter().all(|value| value.is_finite()).then_some(sum)
    }

    /// The projection of the last state of the last layer, for the windows
    /// of `mel` that start at the frames `starts`: a row for each.
    fn last_states(&self, projector: &Projector, mel: &[f32], starts: &[usize]) -> Vec<f32> {
        let width = self.width;
        let count = starts.len();
        // The rows of a layer: every window's frame 0, then their frame 1,
        // and so on, so that a step reads one stretch.
        let mut x = Vec::with_capacity(WINDOW * count * BANDS);
        for frame in 0..WINDOW {
            for start in starts {
                let at = (start + frame) * BANDS;
                x.extend_from_slice(&mel[at..at + BANDS]);
            }
        }
        let mut cols = BANDS;
        let mut state = vec![0.0f32; count * width];
        for layer in &self.layers {
            let mut given = vec![0.0f32; WINDOW * count * 4 * width];
            vit::multiply(projector, &x, cols, &mut [(&layer.input, &mut given)]);
            let mut next = vec![0.0f32; WINDOW * count * width];
            let mut cell = vec![0.0f32; count * width];
            let mut gates = vec![0.0f32; count * 4 * width];
            state.fill(0.0);
            let steps = given.chunks_exact(count * 4 * width);
            for (given, out) in steps.zip(next.chunks_exact_mut(count * width)) {
                projector.multiply(&state, width, &mut [(&layer.state, &mut gates)]);
                vit::add(&mut gates, given);
                for (window, gates) in gates.chunks_exact(4 * width).enumerate() {
                    let at = window * width..(window + 1) * width;
                    step(gates, &mut cell[at.clone()], &mut state[at]);
                }
                out.copy_from_slice(&state);
            }
            x = next;
            cols = width;
        }
        let mut out = vec![0.0f32; count * self.output_width()];
        vit::multiply(
            projector,
            &state,
            width,
            &mut [(&self.projection, &mut out)],
        );
        out
    }
}

/// A step of an LSTM: the new cell and state of its four gates' sums.
fn step(gates: &[f32], cell: &mut [f32], state: &mut [f32]) {
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    let width = cell.len();
    let (input, rest) = gates.split_at(width);
    let (forget, rest) = rest.split_at(width);
    let (new, output) = rest.split_at(width);
    for i in 0..width {
        cell[i] = sigmoid(forget[i]) * cell[i] + sigmoid(input[i]) * new[i].tanh();
        state[i] = sigmoid(output[i]) * cell[i].tanh();
    }
}

/// The windows over `frames` frames, and the frames they need: the last
/// window counts where enough of it has sound (`get_num_wins`).
fn windows_of(frames: usize) -> (usize, usize) {
    let over = (frames + STEP).saturating_sub(WINDOW);
    let (mut windows, rest) = (over / STEP, over % STEP);
    if windows == 0 || (rest + WINDOW - STEP) as f64 / WINDOW as f64 >= COVERAGE {
        windows += 1;
    }
    (windows, WINDOW + STEP * (windows - 1))
}

/// Divides `row` by its length. One of zeros becomes no number, as in the
/// model's own code, and [`VoiceEncoder::embed`] gives nothing then.
fn make_unit(row: &mut [f32]) {
    let length = row
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    row.iter_mut()
        .for_each(|v| *v = (f64::from(*v) / length) as f32);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_are_counted_as_resembles_code_counts_them() {
        // Less than a window is one, filled with zeros.
        assert_eq!(windows_of(1), (1, 160));
        assert_eq!(windows_of(159), (1, 160));
        assert_eq!(windows_of(160), (1, 160));
        // The second window starts at frame 77 and ends at 237. It counts
        // from 128 of its 160 frames on.
        assert_eq!(windows_of(77 + 127), (1, 160));
        assert_eq!(windows_of(77 + 128), (2, 237));
        assert_eq!(windows_of(237), (2, 237));
        // Ten seconds: 1001 frames.
        assert_eq!(windows_of(1001), (12, 160 + 77 * 11));
    }

    #[test]
    fn a_step_opens_and_closes_its_gates() {
        // One value, all gates open wide: the cell keeps what it had and adds
        // the new value, and the state is its tanh.
        let (mut cell, mut state) = ([0.5f32], [0.0f32]);
        step(&[30.0, 30.0, 0.25, 30.0], &mut cell, &mut state);
        assert!((cell[0] - (0.5 + 0.25f32.tanh())).abs() < 1e-6);
        assert!((state[0] - cell[0].tanh()).abs() < 1e-6);
        // Closed: it forgets, takes nothing in and shows nothing.
        step(&[-30.0, -30.0, 5.0, -30.0], &mut cell, &mut state);
        assert!(cell[0].abs() < 1e-6 && state[0].abs() < 1e-6);
    }

    #[test]
    fn rows_become_units() {
        let mut row = [3.0f32, 4.0];
        make_unit(&mut row);
        assert_eq!(row, [0.6, 0.8]);
    }
}
