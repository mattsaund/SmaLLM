//! Qwen3-ASR's encoder of sounds (`qwen3a`), as llama.cpp's `mtmd` runs it, and
//! Fish Realtime's (`fish_rt_a`).
//!
//! The sound's log-mel spectrogram of 128 bands, made as Whisper's feature
//! extractor makes it without truncation (`LogMel::centered`), is read 800
//! frames at a time, each window media of its own. A window is cut into
//! chunks of 100 frames, the last one padded with zeros, and three
//! convolutions of 3 by 3 and stride 2 over time and bands, each followed
//! by GELU, make 13 rows of 16 bands by 480 channels of each chunk. A map
//! makes each row the encoder's width, and the positions 0 to 12 of the
//! learned ones are added in every chunk. The rows of the padding are left
//! out, and the encoder's blocks follow (`vit.rs`, under `a.blk.`), and a
//! GELU network maps them into the language model's embeddings.
//!
//! Fish Realtime's (`fish_rt_a`) is made of the same parts, so that it can hear
//! while someone speaks. Nothing depends on what comes later. A frame of its
//! spectrogram begins with its first sample, and the logs have a fixed scale.
//! There are no learned positions. Queries and keys turn by the place of their
//! row in the whole sound, and a row sees itself and a number of rows before it
//! (`clip.audio.window_size`). The language model reads a second at a time, 13
//! rows between marks of their own.

use std::sync::Arc;

use super::Projector;
use super::convolve::{Conv, Walk, rows_of_bands};
use super::hearing::name_of_piece;
use super::vit::{self, Activation, Pass, Vit};
use crate::audio::mel::LogMel;
use crate::error::{Error, Result};
use crate::model::{Layout, Linear, Media};

/// Frames a chunk of the convolutions takes.
const CHUNK: usize = 100;

/// Frames the encoder reads at a time (`n_window_infer`).
pub(crate) const WINDOW: usize = 800;

/// Rows a whole chunk makes: 100 frames halved three times.
const PER_CHUNK: usize = 13;

/// The log that Fish Realtime's spectrogram is scaled by, as if it were the
/// largest one, so that the least is its own -6.558402478694916.
const FISH_PEAK: f64 = 8.0 - 6.558_402_478_694_916;

/// Fish Realtime fills a sound up with silence to a multiple of so many samples.
const FISH_FILL: usize = 640;

/// The base of the angles that Fish Realtime's rows turn by.
const FISH_ROPE_BASE: f64 = 10_000.0;

/// The chunks that go through the convolutions together, where a whole sound is
/// read at once.
const CHUNKS_AT_ONCE: usize = WINDOW / CHUNK;

/// How the rows know their places.
enum Places {
    /// By the learned positions of a chunk's rows, added to them (Qwen3-ASR).
    Learned(Vec<f32>),
    /// By the angle that their queries and keys turn by. Each row sees itself
    /// and so many rows before it (Fish Realtime).
    Turned { back: usize },
}

/// Qwen3-ASR's encoder, or Fish Realtime's.
pub(crate) struct Qwen3Audio {
    bands: usize,
    convolutions: [Conv; 3],
    /// What makes each row of the convolutions the encoder's width.
    project: Linear,
    places: Places,
    vit: Vit,
    up: Linear,
    down: Linear,
}

/// The rows a window of `frames` frames makes: 13 for each whole chunk, and
/// the last chunk's frames halved three times, rounding up.
pub(crate) fn rows_for(frames: usize) -> usize {
    let tail = frames % CHUNK;
    let tail = if tail == 0 {
        0
    } else {
        tail.div_ceil(2).div_ceil(2).div_ceil(2)
    };
    frames / CHUNK * PER_CHUNK + tail
}

/// The frames of Fish Realtime's spectrogram of `samples` samples: those that
/// fit into the sound once it is filled up.
fn fish_frames(samples: usize) -> usize {
    let filled = samples.max(1).next_multiple_of(FISH_FILL);
    (filled - LogMel::FRAME) / LogMel::HOP + 1
}

/// How many rows of media Fish Realtime's encoder makes of `samples` samples.
pub(crate) fn fish_rows_for(samples: usize) -> usize {
    rows_for(fish_frames(samples))
}

/// The learned positions of the rows of a chunk, each `width` wide.
fn positions(projector: &Projector, width: usize) -> Result<Vec<f32>> {
    let file = projector.gguf();
    let table = file
        .tensor("a.position_embd.weight")
        .map(|tensor| tensor.rows())
        .filter(|&rows| rows >= PER_CHUNK)
        .ok_or_else(|| Error::format("the positions of the sound are missing or too few"))?;
    let matrix = vit::matrix_of(projector, "a.position_embd.weight", table)?.matrix;
    let mut positions = vec![0.0f32; PER_CHUNK * width];
    for (index, row) in positions.chunks_mut(width).enumerate() {
        super::vision::read_row(file.mapping(), &matrix, index, row);
    }
    Ok(positions)
}

impl Qwen3Audio {
    pub fn bind(projector: &Projector) -> Result<Qwen3Audio> {
        let settings = projector
            .settings(super::Kind::Sound)
            .ok_or_else(|| Error::invalid("this file has no encoder of sounds"))?;
        let file = projector.gguf();
        let bands = file.get_usize("clip.audio.num_mel_bins").unwrap_or(128);
        let width = settings.width;
        let convolution = |index: usize, inputs: usize| -> Result<Conv> {
            let name = format!("a.conv2d.{index}");
            let conv = Conv::bind(projector, &name, 3)?;
            match conv.inputs == inputs {
                true => Ok(conv),
                false => Err(Error::format(format!("{name} is not a 3 by 3 convolution"))),
            }
        };
        let first = convolution(1, 1)?;
        let second = convolution(2, first.kernels.rows)?;
        let third = convolution(3, second.kernels.rows)?;
        let features = third.kernels.rows * bands.div_ceil(2).div_ceil(2).div_ceil(2);
        let project = projector.linear("a.conv_out", width, features)?;
        let places = match settings.projector == "fish_rt_a" {
            true => {
                let seen = file.get_usize("clip.audio.window_size");
                let seen = seen.filter(|&rows| rows > 0);
                let missing = || Error::format("missing key: clip.audio.window_size");
                Places::Turned {
                    back: seen.ok_or_else(missing)? - 1,
                }
            }
            false => Places::Learned(positions(projector, width)?),
        };
        let vit = Vit::bind_in(
            projector,
            "a",
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            Activation::GeluErf,
        )?;
        if matches!(places, Places::Turned { .. }) && vit.head_dim % 2 != 0 {
            return Err(Error::format("the encoder's heads are not made of pairs"));
        }
        let hidden = file
            .tensor("mm.a.mlp.1.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.a.mlp.1.weight"))?;
        Ok(Qwen3Audio {
            bands,
            convolutions: [first, second, third],
            project,
            places,
            vit,
            up: projector.linear("mm.a.mlp.1", hidden, width)?,
            down: projector.linear("mm.a.mlp.2", settings.output, hidden)?,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The media of a sound at 16 kHz: one for each window of 800 frames, or
    /// for each second with Fish Realtime.
    pub fn encode(
        &self,
        projector: &Projector,
        samples: &[f32],
        id: u64,
    ) -> Result<Vec<Arc<Media>>> {
        let mel = LogMel::new(self.bands);
        let pieces: Vec<Vec<f32>> = match self.places {
            Places::Learned(_) => {
                let (mel, frames) = mel.centered(samples, projector.pool());
                let windows = (0..frames).step_by(WINDOW);
                let window = |first: usize| {
                    let count = WINDOW.min(frames - first);
                    let at = |band: usize, frame: usize| mel[band * frames + first + frame];
                    self.finish(projector, self.begin(projector, count, at))
                };
                windows.map(window).collect()
            }
            Places::Turned { .. } => {
                let rows = self.turned_rows(projector, &mel, samples);
                let second = PER_CHUNK * self.width();
                rows.chunks(second).map(<[f32]>::to_vec).collect()
            }
        };
        let media = |(index, rows): (usize, Vec<f32>)| {
            // Each piece is media of its own, told apart by its place.
            let id = name_of_piece(id, index);
            Ok(Arc::new(Media::new(rows, self.width(), Layout::Line, id)?))
        };
        pieces.into_iter().enumerate().map(media).collect()
    }

    /// The rows that Fish Realtime's encoder makes of a sound at 16 kHz.
    fn turned_rows(&self, projector: &Projector, mel: &LogMel, samples: &[f32]) -> Vec<f32> {
        let frames = fish_frames(samples.len());
        let lines = mel.following(samples, frames, FISH_PEAK, projector.pool());
        let mut h = Vec::with_capacity(rows_for(frames) * self.vit.width);
        for lines in lines.chunks(CHUNKS_AT_ONCE * CHUNK * self.bands) {
            let at = |band: usize, frame: usize| lines[frame * self.bands + band];
            h.extend(self.begin(projector, lines.len() / self.bands, at));
        }
        self.finish(projector, h)
    }

    /// What the convolutions make of `count` frames, rows of the encoder's
    /// width, with the learned positions if there are any. `mel` gives the value
    /// of a band and a frame.
    fn begin(
        &self,
        projector: &Projector,
        count: usize,
        mel: impl Fn(usize, usize) -> f32,
    ) -> Vec<f32> {
        let chunks = count.div_ceil(CHUNK);
        // The first input: a plane of bands by frames for every chunk,
        // zeros past the window. Planes are lines of bands, columns of
        // frames, with one channel.
        let (mut height, mut width, mut channels) = (self.bands, CHUNK, 1);
        let mut x = vec![0.0f32; chunks * height * width];
        for chunk in 0..chunks {
            for band in 0..height {
                for frame in 0..width {
                    let at = chunk * CHUNK + frame;
                    if at < count {
                        x[(chunk * height + band) * width + frame] = mel(band, at);
                    }
                }
            }
        }
        for conv in &self.convolutions {
            let sides = (width, height);
            let walk = Walk::padded(sides, conv.size, 2, 1);
            x = conv.apply(projector, &x, chunks, sides, walk);
            (width, height) = walk.out;
            vit::activate(projector, Activation::GeluErf, &mut x);
            channels = conv.kernels.rows;
        }
        // Each row of a chunk: its bands, channel after channel.
        let features = height * channels;
        let mut rows = vec![0.0f32; chunks * width * features];
        let place = |step: usize, band: usize| {
            let (chunk, column) = (step / width, step % width);
            (chunk * height + band) * width + column
        };
        rows_of_bands(projector, &x, height, channels, place, &mut rows);
        let d = self.vit.width;
        let mut h = vec![0.0f32; chunks * width * d];
        vit::multiply(projector, &rows, features, &mut [(&self.project, &mut h)]);
        if let Places::Learned(positions) = &self.places {
            for (index, row) in h.chunks_mut(d).enumerate() {
                let position = index % width;
                vit::add(row, &positions[position * d..(position + 1) * d]);
            }
        }
        h.truncate(rows_for(count) * d);
        h
    }

    /// Runs the blocks over the rows `h`, and maps them into the language
    /// model's embeddings.
    fn finish(&self, projector: &Projector, mut h: Vec<f32>) -> Vec<f32> {
        let d = self.vit.width;
        let n = h.len() / d;
        let rope;
        let everywhere = vec![true; self.vit.blocks.len()];
        let pass = match self.places {
            Places::Learned(_) => Pass::default(),
            Places::Turned { back } => {
                rope = vit::line_angles(n, self.vit.head_dim, FISH_ROPE_BASE);
                Pass {
                    rope: Some(&rope),
                    rope_pairs: true,
                    band: Some(((back, 0), &everywhere)),
                    ..Pass::default()
                }
            }
        };
        let blocks = self.vit.run(projector, &mut h, &pass, |_, _| Ok(()));
        blocks.expect("no taps");
        let mut hidden = vec![0.0f32; n * self.up.rows];
        vit::multiply(projector, &h, d, &mut [(&self.up, &mut hidden)]);
        vit::activate(projector, Activation::GeluErf, &mut hidden);
        let mut out = vec![0.0f32; n * self.down.rows];
        let hidden_width = self.up.rows;
        vit::multiply(
            projector,
            &hidden,
            hidden_width,
            &mut [(&self.down, &mut out)],
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::wav::Sound;
    use crate::gguf::Gguf;
    use crate::media::Piece;
    use crate::model::plain::{Plain, Small, add, attend, relative_error};
    use crate::tensor::TensorType;
    use crate::testing::{Rng, erf};
    use crate::threads::ThreadPool;

    const BANDS: usize = 16;
    const WIDTH: usize = 8;
    const HEADS: usize = 2;
    const CHANNELS: usize = 4;
    const N_FF: usize = 12;
    const BLOCKS: usize = 2;
    const OUTPUT: usize = 6;
    /// The rows that one of Fish Realtime's sees, itself among them.
    const SEEN: usize = 5;

    /// A small encoder of the kind that llama.cpp calls `kind`, with a window
    /// of `seen` rows and `heads` heads.
    fn file(kind: &'static str, seen: Option<usize>, heads: usize) -> Small {
        let mut file = Small::new("clip", TensorType::F32, 5);
        file.builder.bool("clip.has_audio_encoder", true);
        file.builder.string("clip.audio.projector_type", kind);
        for (key, value) in [
            ("embedding_length", WIDTH),
            ("feed_forward_length", N_FF),
            ("block_count", BLOCKS),
            ("attention.head_count", heads),
            ("projection_dim", OUTPUT),
            ("num_mel_bins", BANDS),
        ] {
            file.set(&format!("audio.{key}"), value);
        }
        if let Some(seen) = seen {
            file.set("audio.window_size", seen);
        }
        file.set_f32("audio.attention.layer_norm_epsilon", 1e-5);
        let mut rng = Rng(3);
        for (index, inputs) in [(1, 1), (2, CHANNELS), (3, CHANNELS)] {
            let dims = [3, 3, inputs as u64, CHANNELS as u64];
            let weights = rng.floats(9 * inputs * CHANNELS, -0.6, 0.6);
            let bias = rng.floats(CHANNELS, -0.3, 0.3);
            let name = format!("a.conv2d.{index}");
            let file = &mut file.builder;
            file.tensor_f32(&format!("{name}.weight"), &dims, &weights);
            file.tensor_f32(&format!("{name}.bias"), &[1, 1, dims[3]], &bias);
        }
        // Sixteen bands make two lines.
        file.linear("a.conv_out", WIDTH, 2 * CHANNELS, false);
        if kind == "qwen3a" {
            file.matrix("a.position_embd.weight", PER_CHUNK + 2, WIDTH);
        }
        for block in 0..BLOCKS {
            let name = |part: &str| format!("a.blk.{block}.{part}");
            for map in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                file.linear(&name(map), WIDTH, WIDTH, true);
            }
            file.linear(&name("ffn_up"), N_FF, WIDTH, true);
            file.linear(&name("ffn_down"), WIDTH, N_FF, true);
            file.norm(&name("ln1"), WIDTH, true);
            file.norm(&name("ln2"), WIDTH, true);
        }
        file.norm("a.post_ln", WIDTH, true);
        file.linear("mm.a.mlp.1", N_FF, WIDTH, true);
        file.linear("mm.a.mlp.2", OUTPUT, N_FF, true);
        file
    }

    fn open(file: &Small) -> Projector {
        Projector::from_gguf(Gguf::from_bytes(file.build()).unwrap(), 2).unwrap()
    }

    fn fish() -> Projector {
        open(&file("fish_rt_a", Some(SEEN), HEADS))
    }

    type Rows = Vec<Vec<f64>>;

    fn gelu(row: Vec<f64>) -> Vec<f64> {
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let one = |x: f64| 0.5 * x * (1.0 + erf(x * half));
        row.into_iter().map(one).collect()
    }

    /// The rows of a spectrogram by their definition, a number at a time.
    /// `turned` says whether they are Fish Realtime's.
    fn plain(projector: &Projector, frames: &[Vec<f64>], turned: bool) -> Vec<f64> {
        let file = Plain(projector.gguf());
        let mut x: Rows = Vec::new();
        for chunk in frames.chunks(CHUNK) {
            // A picture for each channel, lines of bands over the frames.
            let line = |band: usize| {
                let value = |frame: usize| chunk.get(frame).map_or(0.0, |bands| bands[band]);
                (0..CHUNK).map(value).collect()
            };
            let mut pictures: Vec<Rows> = vec![(0..BANDS).map(line).collect()];
            for index in 1..=3 {
                let weights = file.tensor(&format!("a.conv2d.{index}.weight"));
                let bias = file.tensor(&format!("a.conv2d.{index}.bias"));
                let (bands, frames) = (pictures[0].len(), pictures[0][0].len());
                let place = |to: usize, band: usize, frame: usize| {
                    let mut sum = bias[to];
                    for (from, picture) in pictures.iter().enumerate() {
                        let kernel = &weights[(to * pictures.len() + from) * 9..][..9];
                        for (tap, weight) in kernel.iter().enumerate() {
                            let line = (2 * band + tap / 3).checked_sub(1);
                            let column = (2 * frame + tap % 3).checked_sub(1);
                            if let (Some(line), Some(column)) = (line, column) {
                                let value = picture.get(line).and_then(|line| line.get(column));
                                sum += weight * value.unwrap_or(&0.0);
                            }
                        }
                    }
                    sum
                };
                let picture = |to: usize| -> Rows {
                    let line = |band: usize| {
                        let frames = 0..frames.div_ceil(2);
                        gelu(frames.map(|frame| place(to, band, frame)).collect())
                    };
                    (0..bands.div_ceil(2)).map(line).collect()
                };
                pictures = (0..CHANNELS).map(picture).collect();
            }
            let rows = rows_for(chunk.len());
            for time in 0..rows {
                let lines = pictures.iter().flatten();
                let flat: Vec<f64> = lines.map(|line| line[time]).collect();
                let mut row = file.apply("a.conv_out", &flat);
                if !turned {
                    add(&mut row, &file.row("a.position_embd.weight", time));
                }
                x.push(row);
            }
        }
        let eps = f64::from(1e-5f32);
        let head_dim = WIDTH / HEADS;
        for block in 0..BLOCKS {
            let name = |part: &str| format!("a.blk.{block}.{part}");
            let map = |map: &str, turned: bool| -> Rows {
                let one = |(place, row): (usize, &Vec<f64>)| {
                    let mut row = file.apply(&name(map), &file.layer_norm(&name("ln1"), row, eps));
                    for head in row.chunks_mut(head_dim).filter(|_| turned) {
                        for (pair, values) in head.chunks_mut(2).enumerate() {
                            let slowness = 1e4f64.powf(2.0 * pair as f64 / head_dim as f64);
                            let (sin, cos) = (place as f64 / slowness).sin_cos();
                            let (a, b) = (values[0], values[1]);
                            values[0] = a * cos - b * sin;
                            values[1] = a * sin + b * cos;
                        }
                    }
                    row
                };
                x.iter().enumerate().map(one).collect()
            };
            let (q, k, v) = (
                map("attn_q", turned),
                map("attn_k", turned),
                map("attn_v", false),
            );
            let hidden = |_, query: usize, key: usize| match turned
                && (key > query || query - key >= SEEN)
            {
                true => f64::NEG_INFINITY,
                false => 0.0,
            };
            let scale = 1.0 / (head_dim as f64).sqrt();
            let attended = attend(&q, &k, &v, head_dim, scale, hidden);
            for (row, attended) in x.iter_mut().zip(&attended) {
                add(row, &file.apply(&name("attn_out"), attended));
                let normed = file.layer_norm(&name("ln2"), row, eps);
                let up = gelu(file.apply(&name("ffn_up"), &normed));
                add(row, &file.apply(&name("ffn_down"), &up));
            }
        }
        let out = |row: &Vec<f64>| {
            let hidden = file.apply("mm.a.mlp.1", &file.layer_norm("a.post_ln", row, eps));
            file.apply("mm.a.mlp.2", &gelu(hidden))
        };
        x.iter().flat_map(out).collect()
    }

    /// The rows of all media, one after the other.
    fn rows(media: &[Arc<Media>]) -> Vec<f32> {
        media
            .iter()
            .flat_map(|media| media.rows().to_vec())
            .collect()
    }

    #[test]
    fn fish_realtime_matches_a_plain_encoder() {
        let projector = fish();
        let encoder = Qwen3Audio::bind(&projector).unwrap();
        // Less than a frame, less than a second, a second whose last frame is
        // not whole, one and a frame of the next, and more chunks than go
        // through the convolutions together.
        for samples in [1, 5_000, 16_000, 16_640, 16_000 * 9 + 123] {
            let sound = Rng(samples as u64).floats(samples, -0.5, 0.5);
            // A frame every 160 samples, each of 400, in the filled up sound.
            let mut filled = sound.clone();
            filled.resize(samples.next_multiple_of(640), 0.0);
            let frames = (filled.len() - 400) / 160 + 1;
            let mel = LogMel::new(BANDS).following(&filled, frames, FISH_PEAK, projector.pool());
            let line = |line: &[f32]| line.iter().map(|&v| f64::from(v)).collect();
            let lines: Rows = mel.chunks(BANDS).map(line).collect();
            let expected = plain(&projector, &lines, true);
            let media = encoder.encode(&projector, &sound, 1).unwrap();
            assert_eq!(expected.len(), fish_rows_for(samples) * OUTPUT);
            let error = relative_error(&rows(&media), &expected);
            assert!(error < 1e-4, "{samples} samples: error {error}");
        }
    }

    #[test]
    fn qwen3_asr_matches_a_plain_encoder() {
        let projector = open(&file("qwen3a", None, HEADS));
        let encoder = Qwen3Audio::bind(&projector).unwrap();
        // One window, and two.
        for samples in [16_000 + 77, 16_000 * 9] {
            let sound = Rng(samples as u64).floats(samples, -0.5, 0.5);
            let (mel, frames) = LogMel::new(BANDS).centered(&sound, projector.pool());
            let line = |frame: usize| {
                let bands = mel.chunks(frames).map(|band| f64::from(band[frame]));
                bands.collect::<Vec<f64>>()
            };
            let lines: Rows = (0..frames).map(line).collect();
            let windows = lines.chunks(WINDOW);
            let expected: Rows = windows.map(|w| plain(&projector, w, false)).collect();
            let media = encoder.encode(&projector, &sound, 1).unwrap();
            assert_eq!(media.len(), expected.len());
            let error = relative_error(&rows(&media), &expected.concat());
            assert!(error < 1e-4, "{samples} samples: error {error}");
        }
    }

    #[test]
    fn the_quietest_sound_has_the_least_log() {
        // The number of Fish Realtime's settings, plus four over four.
        let pool = ThreadPool::new(1);
        let lines = LogMel::new(BANDS).following(&[0.0; 640], 2, FISH_PEAK, &pool);
        for value in lines {
            assert!((value + 0.639_600_6).abs() < 1e-6, "{value}");
        }
    }

    #[test]
    fn each_second_stands_between_marks() {
        let projector = fish();
        let sound = Sound {
            rate: 16_000,
            samples: Rng(8).floats(16_000 * 2 + 5_000, -0.5, 0.5),
        };
        let mut said = String::new();
        let mut count = 0;
        for piece in projector.hear(&sound).unwrap() {
            match piece {
                Piece::Markup(text) => said.push_str(&text),
                Piece::Media(media) => {
                    let rows = media.rows().len() / OUTPUT;
                    said.push_str(&format!("[{rows}]"));
                    count += rows;
                }
                _ => unreachable!("nothing else is in a sound"),
            }
        }
        let expected = "<|audio_start|>[13]<|audio_end|><|audio_start|>[13]\
                        <|audio_end|><|audio_start|>[4]<|audio_end|>";
        assert_eq!(said, expected);
        assert_eq!(count, projector.heard_rows(&sound).unwrap());
    }

    #[test]
    fn settings_that_cannot_be_are_refused() {
        let refused = |seen: Option<usize>, heads: usize| {
            let projector = open(&file("fish_rt_a", seen, heads));
            Qwen3Audio::bind(&projector)
                .err()
                .map(|error| error.to_string())
        };
        assert_eq!(refused(Some(1), HEADS), None);
        // More rows than there can be, as many as a file can name.
        assert_eq!(refused(Some(u32::MAX as usize), HEADS), None);
        for seen in [None, Some(0)] {
            let error = refused(seen, HEADS).unwrap();
            assert!(error.contains("clip.audio.window_size"), "{error}");
        }
        // Heads of one number have no pairs to turn.
        let error = refused(Some(SEEN), WIDTH).unwrap();
        assert!(error.contains("pairs"), "{error}");
    }
}
