//! Checks the scalar kernels against the plain definition of each operation,
//! and every other backend against the scalar kernels.

use super::gemm_q8::{BLOCK, GROUP, Q8Block, SPLIT_ROWS};
use super::*;
use crate::tensor::f16::{bf16_to_f32, e4m3_to_f32, f16_to_f32, f32_to_f16};
use crate::tensor::quant::{Tile, dequantize_row};
use crate::testing::{Rng, erf, f32_to_e4m3, gelu_exact, random_weights, set_scales};

const QUANT_TYPES: [TensorType; 27] = [
    TensorType::Q4_0,
    TensorType::Q4_1,
    TensorType::Q5_0,
    TensorType::Q5_1,
    TensorType::Q8_0,
    TensorType::Iq4Nl,
    TensorType::Q2K,
    TensorType::Q3K,
    TensorType::Q4K,
    TensorType::Q5K,
    TensorType::Q6K,
    TensorType::Iq4Xs,
    TensorType::Iq3S,
    TensorType::Iq3Xxs,
    TensorType::Iq2S,
    TensorType::Iq2Xs,
    TensorType::Iq2Xxs,
    TensorType::Iq1M,
    TensorType::Iq1S,
    TensorType::Tq2_0,
    TensorType::Tq1_0,
    TensorType::Mxfp4,
    TensorType::Nvfp4,
    TensorType::Q1_0,
    TensorType::Q2_0,
    TensorType::Ptq1_0,
    TensorType::Pq2_0,
];

/// An activation vector quantized by one backend.
struct Acts {
    q: Vec<i8>,
    scale: Vec<f32>,
    sums: Vec<i16>,
    wsum: Vec<f32>,
    group: usize,
}

impl Acts {
    fn new(kernels: &Kernels, x: &[f32], group: usize) -> Acts {
        let n = x.len();
        let mut acts = Acts {
            q: vec![0; n],
            scale: vec![0.0; n / group],
            sums: vec![0; n / 16],
            wsum: vec![0.0; n / group],
            group,
        };
        kernels.quantize(
            x,
            group,
            &mut acts.q,
            &mut acts.scale,
            &mut acts.sums,
            &mut acts.wsum,
        );
        acts
    }

    fn as_ref(&self) -> ActRef {
        ActRef {
            q: self.q.as_ptr(),
            scale: self.scale.as_ptr(),
            sums: self.sums.as_ptr(),
            wsum: self.wsum.as_ptr(),
        }
    }

    /// The floats the quantized values stand for.
    fn reconstruct(&self) -> Vec<f32> {
        self.q
            .iter()
            .enumerate()
            .map(|(i, &q)| self.scale[i / self.group] * q as f32)
            .collect()
    }
}

/// The group size activations are quantized in for `ty`. It is the block
/// length of most formats, but not of the ones with blocks of 64 or 128.
fn group_of(ty: TensorType) -> usize {
    ty.family().group()
}

/// Runs a backend's row kernel for a quantized type.
fn row_dot(kernels: &Kernels, ty: TensorType, row: &[u8], n: usize, acts: &Acts) -> f32 {
    match kernels.row_dot(ty) {
        // SAFETY: `row` holds `n` weights and `acts` holds `n` activations.
        RowDot::Quant(dot) => unsafe { dot(row.as_ptr(), n, acts.as_ref()) },
        RowDot::Float(_) => panic!("{} is not a quantized type", ty.name()),
    }
}

/// The sums of an activation vector that tile offsets multiply: over 32
/// elements for a tile whose scales come in pairs, over 16 for others.
fn tile_sums(acts: &Acts, pairs: bool) -> Vec<f32> {
    let run = if pairs { 2 } else { 1 };
    let runs = acts.sums.chunks_exact(run);
    runs.map(|sums| sums.iter().map(|sum| *sum as f32).sum())
        .collect()
}

/// The tile heights to test a backend with. The portable kernel is the
/// definition for every height, so it is tested with both heights in use.
fn tile_heights(kernels: &Kernels) -> Vec<usize> {
    match kernels.tile_rows() {
        0 => vec![4, 8],
        height => vec![height],
    }
}

/// Reduces the rows stored in `matrix` against `acts` with a backend's tile
/// kernel, the way the batched multiply does. Returns one result per row.
fn tile_dots(
    kernels: &Kernels,
    height: usize,
    ty: TensorType,
    matrix: &[u8],
    n: usize,
    acts: &Acts,
) -> Vec<f32> {
    let row_bytes = ty.row_bytes(n).unwrap();
    let mut tile = Tile::default();
    let mut results = Vec::new();
    for rows in matrix.chunks(height * row_bytes) {
        // The portable kernel is tested on tiles from the portable fill.
        match kernels.tile_rows() {
            0 => tile.fill(ty, height, rows, row_bytes),
            _ => kernels.fill_tile(&mut tile, ty, rows, row_bytes),
        }
        assert_eq!((tile.cols, tile.height), (n, height));
        let mut out = vec![f32::NAN; height];
        // SAFETY: the tile and `acts` both describe `n` columns, the scaled
        // sums cover them, and `out` has one slot per tile row.
        unsafe {
            (kernels.tile_dot())(
                &tile,
                acts.as_ref(),
                tile_sums(acts, tile.pairs).as_ptr(),
                acts.group,
                out.as_mut_ptr(),
            )
        };
        // Rows the tile was padded with come out as zero.
        assert!(
            out[rows.len() / row_bytes..]
                .iter()
                .all(|value| *value == 0.0)
        );
        results.extend_from_slice(&out[..rows.len() / row_bytes]);
    }
    results
}

/// The dot product by definition: expand both sides to floats and multiply.
/// Returns the result and the sum of the magnitudes of its terms.
fn reference_dot(ty: TensorType, row: &[u8], x: &[f32]) -> (f64, f64) {
    let mut weights = vec![0.0f32; x.len()];
    dequantize_row(ty, row, &mut weights);
    let mut sum = 0.0f64;
    let mut magnitude = 0.0f64;
    for (w, v) in weights.iter().zip(x) {
        sum += *w as f64 * *v as f64;
        magnitude += (*w as f64 * *v as f64).abs();
    }
    (sum, magnitude)
}

fn assert_close(got: f32, expected: f64, magnitude: f64, what: &str) {
    let tolerance = 2e-5 * magnitude + 1e-6;
    assert!(
        (got as f64 - expected).abs() <= tolerance,
        "{what}: got {got}, expected {expected}, tolerance {tolerance}"
    );
}

#[test]
fn a_backend_is_selected() {
    let all = available();
    assert_eq!(all[0].name, "scalar");
    assert!(all.iter().any(|k| k.name == best().name));
}

#[test]
fn exp_is_accurate_across_its_range() {
    let mut worst = 0.0f64;
    let mut x = -87.0f32;
    while x < 88.0 {
        let got = scalar::exp_approx(x) as f64;
        let expected = (x as f64).exp();
        worst = worst.max(((got - expected) / expected).abs());
        x += 0.0137;
    }
    assert!(worst < 4e-7, "worst relative error {worst}");
    // Out of range inputs clamp instead of overflowing.
    assert!(scalar::exp_approx(1000.0).is_finite());
    assert!(scalar::exp_approx(-1000.0) > 0.0);
}

#[test]
fn tanh_stays_close_to_the_real_one() {
    let step = |i: i32| i as f32 * 1e-3;
    for x in (-12_000..=12_000)
        .map(step)
        .chain([1e-6, -1e-6, 1e-3, 0.3466, 100.0])
    {
        let got = scalar::tanh_approx(x) as f64;
        let expected = (x as f64).tanh();
        assert!(
            (got - expected).abs() <= 3e-7 * expected.abs(),
            "tanh({x}) is {expected}, got {got}"
        );
    }
    assert_eq!(scalar::tanh_approx(0.0), 0.0);
    assert_eq!(scalar::tanh_approx(f32::INFINITY), 1.0);
}

#[test]
fn float_kernels_match_the_definition() {
    let mut rng = Rng(11);
    for kernels in available() {
        for n in 0..70 {
            let a = rng.floats(n, -2.0, 2.0);
            let b = rng.floats(n, -2.0, 2.0);
            let expected: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
            assert_close(kernels.dot(&a, &b), expected, n as f64, kernels.name);

            let squares: f64 = a.iter().map(|x| *x as f64 * *x as f64).sum();
            assert_close(kernels.sum_squares(&a), squares, n as f64, kernels.name);

            let mut y = b.clone();
            kernels.axpy(0.75, &a, &mut y);
            for i in 0..n {
                assert_close(y[i], b[i] as f64 + 0.75 * a[i] as f64, 1.0, kernels.name);
            }

            let mut row = b.clone();
            let reader = rng.floats(n, -2.0, 2.0);
            let read = kernels.scan_row(&mut row, &a, &reader, 0.9, -0.5);
            let new: Vec<f64> = (0..n)
                .map(|i| b[i] as f64 * 0.9f32 as f64 - 0.5 * a[i] as f64)
                .collect();
            for i in 0..n {
                assert_close(row[i], new[i], 1.0, kernels.name);
            }
            let expected: f64 = new.iter().zip(&reader).map(|(x, y)| x * *y as f64).sum();
            assert_close(read, expected, n as f64, kernels.name);

            let mut row = b.clone();
            let decays = rng.floats(n, 0.0, 1.0);
            let read = kernels.decay_row(&mut row, &decays, &reader);
            let new: Vec<f64> = (0..n).map(|i| b[i] as f64 * decays[i] as f64).collect();
            for i in 0..n {
                assert_close(row[i], new[i], 1.0, kernels.name);
            }
            let expected: f64 = new.iter().zip(&reader).map(|(x, y)| x * *y as f64).sum();
            assert_close(read, expected, n as f64, kernels.name);

            // Mamba 1's step: rates below zero, deltas above.
            let mut state = b.clone();
            let rates = rng.floats(n, -8.0, -0.1);
            let deltas = rng.floats(n, 0.0, 2.0);
            let mut sums = rng.floats(n, -1.0, 1.0);
            let before = sums.clone();
            let (bc, inputs) = ([0.7, -1.3], &a);
            kernels.selective_step(&mut state, &rates, &deltas, inputs, &mut sums, bc);
            for i in 0..n {
                let decay = (deltas[i] as f64 * rates[i] as f64).exp();
                let new = b[i] as f64 * decay + 0.7 * inputs[i] as f64;
                assert_close(state[i], new, 4.0, kernels.name);
                assert_close(sums[i], before[i] as f64 - 1.3 * new, 4.0, kernels.name);
            }
        }
    }
}

/// `values` as rows of floats of type `ty`.
fn stored(ty: TensorType, values: &[f32]) -> Vec<u8> {
    match ty {
        TensorType::F32 => values.iter().flat_map(|w| w.to_le_bytes()).collect(),
        TensorType::F16 => {
            let halves = values.iter().map(|&w| f32_to_f16(w));
            halves.flat_map(|half| half.to_le_bytes()).collect()
        }
        TensorType::BF16 => {
            let brains = values.iter().map(|w| (w.to_bits() >> 16) as u16);
            brains.flat_map(|brain| brain.to_le_bytes()).collect()
        }
        TensorType::F8E4M3 => values.iter().map(|&w| f32_to_e4m3(w)).collect(),
        _ => panic!("{} is not a type of floats", ty.name()),
    }
}

/// The types of floats that weights have.
const FLOATS: [TensorType; 4] = [
    TensorType::F32,
    TensorType::F16,
    TensorType::BF16,
    TensorType::F8E4M3,
];

/// Every 8-bit float but the two that are not numbers becomes what it stands
/// for, and comes back from there.
#[test]
fn small_floats_are_widened_exactly() {
    let bytes: Vec<u8> = (0..=u8::MAX).filter(|byte| byte & 0x7f != 0x7f).collect();
    let values: Vec<f32> = bytes.iter().map(|&byte| e4m3_to_f32(byte)).collect();
    for kernels in available() {
        for n in [bytes.len(), 13, 5] {
            let mut wide = vec![0.0; n];
            kernels.widen(TensorType::F8E4M3, &bytes[..n], &mut wide);
            assert_eq!(wide, values[..n], "{}", kernels.name);
        }
    }
    assert_eq!(stored(TensorType::F8E4M3, &values), bytes);
    // Halfway between two, and beyond the largest.
    assert_eq!(f32_to_e4m3(1.0 + 1.0 / 16.0), 0x38);
    assert_eq!(f32_to_e4m3(1.0 + 3.0 / 16.0), 0x3a);
    assert_eq!(f32_to_e4m3(1.96), 0x40);
    assert_eq!(f32_to_e4m3(-1e9), 0xfe);
}

/// An output of rows of floats has the same bits whatever else is computed
/// with it, and whether its row is widened first, so that a token's results
/// never depend on its batch.
#[test]
fn float_rows_give_the_same_in_any_company() {
    let mut rng = Rng(29);
    let (most_rows, most_vectors) = (14, 9);
    for kernels in available() {
        for ty in FLOATS {
            let RowDot::Float(multiply) = kernels.row_dot(ty) else {
                panic!("{ty:?} is a float type");
            };
            for n in [1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 33, 40, 100, 300] {
                let what = format!("{} {ty:?} n={n}", kernels.name);
                let bytes = stored(ty, &rng.floats(most_rows * n, -2.0, 2.0));
                let mut wide = vec![0.0; most_rows * n];
                kernels.widen(ty, &bytes, &mut wide);
                let mut plain = vec![0.0; most_rows * n];
                dequantize_row(ty, &bytes, &mut plain);
                assert_eq!(wide, plain, "{what}");
                let x = rng.floats(most_vectors * n, -2.0, 2.0);
                let row_bytes = bytes.len() / most_rows;
                // Each output alone.
                let mut alone = Vec::new();
                for x in x.chunks(n) {
                    for (row, wide) in bytes.chunks(row_bytes).zip(wide.chunks(n)) {
                        let (mut one, mut widened) = ([0.0], [0.0]);
                        kernels.mul_floats(ty, row, x, &mut one);
                        let wide = stored(TensorType::F32, wide);
                        kernels.mul_floats(TensorType::F32, &wide, x, &mut widened);
                        assert_eq!(one[0].to_bits(), widened[0].to_bits(), "{what}");
                        alone.push(one[0]);
                    }
                }
                for rows in [1, 2, 3, 5, 8, most_rows] {
                    for vectors in 1..=most_vectors {
                        let mut out = vec![0.0f32; vectors * most_rows];
                        let a = FloatRows {
                            data: bytes.as_ptr(),
                            stride: row_bytes,
                            count: rows,
                        };
                        let b = Vectors {
                            data: x.as_ptr(),
                            stride: n,
                            count: vectors,
                        };
                        // SAFETY: the buffers hold that many rows, vectors
                        // and outputs.
                        unsafe { multiply(a, b, n, out.as_mut_ptr(), most_rows) };
                        for (at, got) in out.iter().enumerate() {
                            let expected = if at % most_rows < rows {
                                alone[at]
                            } else {
                                0.0
                            };
                            assert_eq!(*got, expected, "{what} {rows} x {vectors}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn attention_kernels_match_the_definition() {
    let mut rng = Rng(21);
    for kernels in available() {
        // Lengths with and without a tail, and every query group size.
        for len in [1, 7, 8, 9, 24, 32, 40, 64, 71] {
            for n_queries in 1..=6 {
                for n in [0, 1, 2, 5, 33] {
                    let queries = rng.floats(n_queries * len, -2.0, 2.0);
                    let rows = rng.floats(n * len, -2.0, 2.0);
                    let stride = n + 3;
                    let what = format!("{} len {len} queries {n_queries} rows {n}", kernels.name);

                    // Scores land at their slots and nowhere else.
                    let mut scores = vec![-7.0f32; n_queries * stride];
                    kernels.dot_rows(&queries, &rows, len, &mut scores, stride);
                    for h in 0..n_queries {
                        for j in 0..stride {
                            let got = scores[h * stride + j];
                            if j >= n {
                                assert_eq!(got, -7.0, "{what}: wrote past the rows");
                                continue;
                            }
                            let expected: f64 = (0..len)
                                .map(|i| queries[h * len + i] as f64 * rows[j * len + i] as f64)
                                .sum();
                            assert_close(got, expected, len as f64, &what);
                        }
                    }

                    let weights = rng.floats(n_queries * stride, -1.0, 1.0);
                    let start = rng.floats(n_queries * len, -1.0, 1.0);
                    let mut outs = start.clone();
                    kernels.mix_rows(&weights, &rows, len, &mut outs, stride);
                    for h in 0..n_queries {
                        for i in 0..len {
                            let mixed: f64 = (0..n)
                                .map(|j| weights[h * stride + j] as f64 * rows[j * len + i] as f64)
                                .sum();
                            assert_close(
                                outs[h * len + i],
                                start[h * len + i] as f64 + mixed,
                                n as f64 + 1.0,
                                &what,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn matrix_multiply_steps_match_the_definition() {
    let mut rng = Rng(33);
    for kernels in available() {
        for depth in [1, 2, 7, 16, 72, 257] {
            for rows in 1..=GEMM_ROWS {
                for cols in [1, 7, 8, 9, 15, 16] {
                    let (a_stride, c_stride) = (depth + 3, cols + 5);
                    let a = rng.floats((rows - 1) * a_stride + depth, -2.0, 2.0);
                    let panel = rng.floats(depth * GEMM_COLS, -1.0, 1.0);
                    let start = rng.floats(rows * c_stride, -1.0, 1.0);
                    let mut c = start.clone();
                    kernels.gemm(&a, a_stride, rows, &panel, &mut c, c_stride, cols);
                    let what = format!("{} depth {depth} rows {rows} cols {cols}", kernels.name);
                    for i in 0..rows {
                        for j in 0..c_stride {
                            let at = i * c_stride + j;
                            if j >= cols {
                                assert_eq!(c[at], start[at], "{what}: wrote past the outputs");
                                continue;
                            }
                            let sum: f64 = (0..depth)
                                .map(|k| {
                                    a[i * a_stride + k] as f64 * panel[k * GEMM_COLS + j] as f64
                                })
                                .sum();
                            assert_close(c[at], start[at] as f64 + sum, depth as f64 + 1.0, &what);
                        }
                    }
                    // Steps that lie apart give the same, to the bit.
                    let step = GEMM_COLS + 3;
                    let mut apart = rng.floats(depth * step, -1.0, 1.0);
                    for (to, from) in apart.chunks_mut(step).zip(panel.chunks(GEMM_COLS)) {
                        to[..GEMM_COLS].copy_from_slice(from);
                    }
                    let mut other = start.clone();
                    let panel = (&apart[..], step, depth);
                    kernels.gemm_apart(&a, a_stride, rows, panel, &mut other, c_stride, cols);
                    assert_eq!(other, c, "{what}: steps apart");
                }
            }
        }
    }
}

#[test]
fn gates_match_the_definition() {
    let mut rng = Rng(12);
    for kernels in available() {
        for n in [0, 1, 7, 8, 9, 33, 100] {
            let gate = rng.floats(n, -9.0, 9.0);
            let up = rng.floats(n, -2.0, 2.0);

            let mut silu = gate.clone();
            kernels.silu_mul(&mut silu, &up);
            let mut gelu = gate.clone();
            kernels.gelu_mul(&mut gelu, &up);
            for i in 0..n {
                let x = gate[i] as f64;
                let expected_silu = x / (1.0 + (-x).exp()) * up[i] as f64;
                assert_close(silu[i], expected_silu, 1.0, kernels.name);
                let z = (2.0 / std::f64::consts::PI).sqrt() * x * (1.0 + 0.044715 * x * x);
                let expected_gelu = 0.5 * x * (1.0 + z.tanh()) * up[i] as f64;
                assert_close(gelu[i], expected_gelu, 1.0, kernels.name);
            }
        }
        // Far out a gate is open or shut. Nothing comes through that is so small
        // that its product with a weight is denormal.
        let far: Vec<f32> = (-4000..=4000).map(|i| i as f32 * 0.05).collect();
        let ones = vec![1.0; far.len()];
        for gate in [Kernels::silu_mul, Kernels::gelu_mul] {
            let mut x = far.clone();
            gate(kernels, &mut x, &ones);
            let slow = x.iter().find(|x| **x != 0.0 && x.abs() < 1e-33);
            assert_eq!(slow, None, "{}", kernels.name);
            assert_eq!((x[0], x[8000]), (0.0, 200.0), "{}", kernels.name);
        }
    }
}

#[test]
fn the_exact_gelu_is_exact() {
    assert!((erf(0.5) - 0.520_499_877_813_046_5).abs() < 1e-13);
    assert!((erf(-3.5) + 0.999_999_256_901_627_7).abs() < 1e-13);
    let mut rng = Rng(31);
    for kernels in available() {
        for n in [0, 1, 3, 4, 7, 8, 9, 33, 1000] {
            let x = rng.floats(n, -9.0, 9.0);
            let mut gelu = x.clone();
            kernels.gelu_exact(&mut gelu);
            for (&x, &got) in x.iter().zip(&gelu) {
                let x = f64::from(x);
                let expected = gelu_exact(x);
                let error = (f64::from(got) - expected).abs();
                assert!(
                    error <= 2e-7 * x.abs().max(1e-3),
                    "{}: gelu({x}) = {got}, not {expected}",
                    kernels.name
                );
            }
        }
        // Far out it is the input or nothing, and it has no surprises.
        let mut x = [
            0.0,
            -0.0,
            50.0,
            -50.0,
            1e30,
            -1e30,
            1e-30,
            f32::INFINITY,
            f32::NAN,
        ];
        kernels.gelu_exact(&mut x);
        assert_eq!(x[..3], [0.0, 0.0, 50.0]);
        assert!(x[3].abs() < 1e-30 && x[4] == 1e30 && x[5].abs() < 1e-7);
        assert!((x[6] - 0.5e-30).abs() < 1e-36, "{x:?}");
        // Nor is anything denormal, which processors are slow with.
        let mut x: Vec<f32> = (-4000..4000).map(|i| i as f32 * 0.05).collect();
        kernels.gelu_exact(&mut x);
        let slow = x.iter().find(|x| x.is_subnormal());
        assert_eq!(slow, None, "{}", kernels.name);
    }
}

#[test]
fn rows_turn_into_panels() {
    let mut rng = Rng(32);
    for kernels in available() {
        for depth in [0, 1, 3, 4, 7, 8, 9, 16, 31, 64, 256] {
            for stride in [depth.max(1), depth + 5] {
                let rows = rng.floats(GEMM_COLS * stride, -1.0, 1.0);
                let mut panel = vec![0.0; depth * GEMM_COLS];
                kernels.to_panel(&rows, stride, &mut panel);
                for (at, &value) in panel.iter().enumerate() {
                    let (k, row) = (at / GEMM_COLS, at % GEMM_COLS);
                    assert_eq!(value, rows[row * stride + k], "{} {depth}", kernels.name);
                }
            }
        }
    }
}

/// Parts of rows turn into the floats that `dequantize_row` makes of them,
/// for a format with a kernel of its own and one without.
#[test]
fn rows_of_any_type_turn_into_floats() {
    let mut rng = Rng(33);
    for ty in [TensorType::Q8_0, TensorType::Q4_0, TensorType::F16] {
        for n in [32, 64, 320] {
            let bytes = match ty {
                TensorType::F16 => stored(ty, &rng.floats(n, -2.0, 2.0)),
                _ => {
                    let len = n / ty.block_len() * ty.block_bytes();
                    let mut bytes: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
                    // Scales that are numbers.
                    for block in bytes.chunks_mut(ty.block_bytes()) {
                        block[..2].copy_from_slice(&f32_to_f16(0.37).to_le_bytes());
                    }
                    bytes
                }
            };
            let mut plain = vec![0.0; n];
            dequantize_row(ty, &bytes, &mut plain);
            for kernels in available() {
                let mut floats = vec![0.0; n];
                kernels.floats(ty, &bytes, &mut floats);
                assert_eq!(floats, plain, "{} {ty:?} {n}", kernels.name);
            }
        }
    }
}

#[test]
fn softmax_matches_the_definition() {
    let mut rng = Rng(13);
    for kernels in available() {
        for n in [1, 2, 7, 8, 9, 31, 200] {
            let logits = rng.floats(n, -12.0, 12.0);
            let mut out = logits.clone();
            kernels.softmax(&mut out);
            let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let total: f64 = logits.iter().map(|v| (*v as f64 - max).exp()).sum();
            let mut sum = 0.0f64;
            for i in 0..n {
                let expected = (logits[i] as f64 - max).exp() / total;
                assert_close(out[i], expected, 1.0, kernels.name);
                sum += out[i] as f64;
            }
            assert!((sum - 1.0).abs() < 1e-5, "{}: sums to {sum}", kernels.name);
        }
        kernels.softmax(&mut []);
        // What is far below the highest score gets nothing, not even a
        // denormal number.
        let mut x: Vec<f32> = (0..4000).map(|i| i as f32 * -0.05).collect();
        x[1] = f32::NEG_INFINITY;
        kernels.softmax(&mut x);
        let slow = x.iter().find(|x| x.is_subnormal());
        assert_eq!((slow, x[1]), (None, 0.0), "{}", kernels.name);
        // A geometric series without its second term.
        let ratio = (-0.05f64).exp();
        let total = 1.0 / (1.0 - ratio) - ratio;
        assert_close(x[0], 1.0 / total, 1.0, kernels.name);
    }
}

/// Sixteen hidden scores more at the end change nothing about the others, not
/// in the last digit. A window that moves along with a sound has more or fewer
/// of them, depending on how many rows come at once.
#[test]
fn softmax_does_not_see_hidden_scores() {
    let mut rng = Rng(15);
    for kernels in available() {
        for n in [16, 32, 48, 80, 112, 208] {
            let given = rng.floats(n, -12.0, 12.0);
            let mut alone = given.clone();
            kernels.softmax(&mut alone);
            for more in [16, 32, 48, 112] {
                let mut scores = given.clone();
                scores.resize(n + more, f32::NEG_INFINITY);
                kernels.softmax(&mut scores);
                assert_eq!(scores[..n], alone, "{}: {n} and {more}", kernels.name);
                assert!(scores[n..].iter().all(|&score| score == 0.0));
            }
        }
    }
}

#[test]
fn a_softmax_in_parts_is_that_of_the_whole() {
    let mut rng = Rng(16);
    for kernels in available() {
        for (n, size) in [(1, 1), (7, 3), (64, 16), (131, 37), (200, 64)] {
            let scores = rng.floats(n, -12.0, 12.0);
            let mut whole = scores.clone();
            kernels.softmax(&mut whole);
            let mut parts = scores.clone();
            let (mut top, mut sum) = (f32::NEG_INFINITY, 0.0f32);
            for start in (0..n).step_by(size) {
                let part = start..(start + size).min(n);
                let (high, more) = kernels.softmax_part(&mut parts[part], top);
                let fade = softmax_power(top - high);
                parts[..start].iter_mut().for_each(|power| *power *= fade);
                (top, sum) = (high, sum * fade + more);
            }
            let highest = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(top, highest, "{}", kernels.name);
            for (part, whole) in parts.iter().zip(&whole) {
                assert_close(part / sum, *whole as f64, 1.0, kernels.name);
            }
        }
        // A part without scores, and one of hidden ones.
        assert_eq!(kernels.softmax_part(&mut [], 3.0), (3.0, 0.0));
        let mut hidden = [f32::NEG_INFINITY; 13];
        assert_eq!(kernels.softmax_part(&mut hidden, -2.0), (-2.0, 0.0));
        assert_eq!(hidden, [0.0; 13], "{}", kernels.name);
    }
}

#[test]
fn quantized_activations_reconstruct_their_input() {
    let mut rng = Rng(14);
    for group in [32, 256] {
        let mut x = rng.floats(group * 4, -3.0, 3.0);
        // One group of zeros, and one dominated by a single large value.
        x[group..group * 2].fill(0.0);
        x[group * 2 + 5] = 400.0;
        // Exact halves, which must round to the even neighbor.
        x[group * 3] = 3.0;
        x[group * 3 + 1] = 3.0 * 0.5 / 127.0;
        x[group * 3 + 2] = -3.0 * 2.5 / 127.0;
        let reference = Acts::new(scalar(), &x, group);

        for g in 0..4 {
            let q = &reference.q[g * group..(g + 1) * group];
            let largest = q.iter().map(|v| v.unsigned_abs()).max().unwrap();
            assert_eq!(largest, if g == 1 { 0 } else { 127 });
            let total: i32 = q.iter().map(|&v| v as i32).sum();
            assert!((reference.wsum[g] - reference.scale[g] * total as f32).abs() < 1e-4);
        }
        for (i, restored) in reference.reconstruct().iter().enumerate() {
            let step = reference.scale[i / group];
            assert!((restored - x[i]).abs() <= step * 0.5001, "element {i}");
        }
        for (i, sum) in reference.sums.iter().enumerate() {
            let expected: i32 = reference.q[i * 16..(i + 1) * 16]
                .iter()
                .map(|&v| v as i32)
                .sum();
            assert_eq!(*sum as i32, expected);
        }

        for kernels in available() {
            let acts = Acts::new(kernels, &x, group);
            assert_eq!(acts.q, reference.q, "{}", kernels.name);
            assert_eq!(acts.sums, reference.sums, "{}", kernels.name);
            assert_eq!(acts.scale, reference.scale, "{}", kernels.name);
            assert_eq!(acts.wsum, reference.wsum, "{}", kernels.name);
        }

        // Values that are not numbers, and infinities, quantize the same
        // way on every backend.
        let mut odd = rng.floats(group * 3, -3.0, 3.0);
        odd[3] = f32::NAN;
        odd[group + 7] = f32::INFINITY;
        odd[group + 9] = -1.0;
        odd[group * 2 + 1] = f32::NEG_INFINITY;
        odd[group * 2 + 2] = f32::NAN;
        let reference = Acts::new(scalar(), &odd, group);
        for kernels in available() {
            let acts = Acts::new(kernels, &odd, group);
            assert_eq!(acts.q, reference.q, "{}", kernels.name);
            assert_eq!(acts.sums, reference.sums, "{}", kernels.name);
            assert_eq!(acts.scale, reference.scale, "{}", kernels.name);
        }
    }
}

#[test]
fn scalar_rows_match_the_definition() {
    let mut rng = Rng(15);
    for ty in QUANT_TYPES {
        let n = 512;
        let row = random_weights(&mut rng, ty, n, 3.2);
        let x = rng.floats(n, -3.0, 3.0);
        let acts = Acts::new(scalar(), &x, group_of(ty));
        // The kernel sees the quantized activations, so compare against the
        // floats those stand for.
        let (expected, magnitude) = reference_dot(ty, &row, &acts.reconstruct());
        assert_close(
            row_dot(scalar(), ty, &row, n, &acts),
            expected,
            magnitude,
            ty.name(),
        );
    }
}

#[test]
fn every_backend_matches_scalar_rows() {
    let mut rng = Rng(16);
    for kernels in available() {
        for ty in QUANT_TYPES {
            // One, two, three and five blocks: odd counts exercise the tail
            // of kernels that work on two blocks at a time.
            for blocks in [1, 2, 3, 5] {
                let n = blocks * ty.block_len();
                let row = random_weights(&mut rng, ty, n, 3.2);
                let x = rng.floats(n, -3.0, 3.0);
                let acts = Acts::new(scalar(), &x, group_of(ty));
                let (expected, magnitude) = reference_dot(ty, &row, &acts.reconstruct());
                let got = row_dot(kernels, ty, &row, n, &acts);
                assert_close(
                    got,
                    expected,
                    magnitude,
                    &format!("{} {} n={n}", kernels.name, ty.name()),
                );
            }
        }
    }
}

#[test]
fn extreme_weights_and_activations_do_not_saturate() {
    let mut rng = Rng(17);
    for kernels in available() {
        for ty in QUANT_TYPES {
            let n = 2 * ty.block_len().max(32);
            for fill in [0x00u8, 0x7f, 0x80, 0xff] {
                let mut row = vec![fill; ty.row_bytes(n).unwrap()];
                set_scales(&mut rng, ty, &mut row, 0.05);
                // Constant activations quantize to +127 or -127 everywhere.
                for value in [2.5f32, -2.5] {
                    let x = vec![value; n];
                    let acts = Acts::new(scalar(), &x, group_of(ty));
                    assert!(acts.q.iter().all(|q| q.unsigned_abs() == 127));
                    let (expected, magnitude) = reference_dot(ty, &row, &acts.reconstruct());
                    let what = format!("{} {} fill {fill:#04x} x {value}", kernels.name, ty.name());
                    assert_close(
                        row_dot(kernels, ty, &row, n, &acts),
                        expected,
                        magnitude,
                        &what,
                    );
                    for height in tile_heights(kernels) {
                        let got = tile_dots(kernels, height, ty, &row, n, &acts);
                        assert_close(got[0], expected, magnitude, &format!("tile {what}"));
                    }
                }
            }
        }
    }
}

#[test]
fn every_nvfp4_scale_reads_the_same_on_every_backend() {
    // The random scales of the other tests are ordinary ones. Here 64 rows
    // of one block each hold all 256 scale bytes between them, among them
    // the subnormal ones and those that ggml reads in its own way. Each
    // row is checked on its own, so that a tiny scale read wrongly is not
    // lost next to a large one.
    let ty = TensorType::Nvfp4;
    let n = ty.block_len();
    let mut rng = Rng(24);
    let mut matrix = rng.bytes(64 * ty.block_bytes());
    for (b, block) in matrix.chunks_exact_mut(ty.block_bytes()).enumerate() {
        for (s, scale) in block[..4].iter_mut().enumerate() {
            *scale = (4 * b + s) as u8;
        }
    }
    let x = rng.floats(n, -3.0, 3.0);
    let acts = Acts::new(scalar(), &x, group_of(ty));
    for kernels in available() {
        let tiles: Vec<Vec<f32>> = tile_heights(kernels)
            .into_iter()
            .map(|height| tile_dots(kernels, height, ty, &matrix, n, &acts))
            .collect();
        for (b, row) in matrix.chunks_exact(ty.block_bytes()).enumerate() {
            let (expected, magnitude) = reference_dot(ty, row, &acts.reconstruct());
            let what = format!(
                "{} scales {:#04x} to {:#04x}",
                kernels.name,
                4 * b,
                4 * b + 3
            );
            assert_close(
                row_dot(kernels, ty, row, n, &acts),
                expected,
                magnitude,
                &what,
            );
            for got in &tiles {
                assert_close(got[b], expected, magnitude, &format!("tile {what}"));
            }
        }
    }
}

#[test]
fn tiles_match_the_definition() {
    let mut rng = Rng(21);
    for kernels in available() {
        for height in tile_heights(kernels) {
            for ty in QUANT_TYPES {
                // Full tiles, a tile with one row missing, and a lone row.
                for (blocks, rows) in [(1, height), (2, height - 1), (3, 1), (5, 2 * height + 3)] {
                    let n = blocks * ty.block_len();
                    let matrix = random_weights(&mut rng, ty, rows * n, 3.2);
                    let x = rng.floats(n, -3.0, 3.0);
                    let acts = Acts::new(scalar(), &x, group_of(ty));
                    let got = tile_dots(kernels, height, ty, &matrix, n, &acts);
                    assert_eq!(got.len(), rows);
                    let row_bytes = ty.row_bytes(n).unwrap();
                    for (r, row) in matrix.chunks_exact(row_bytes).enumerate() {
                        let (expected, magnitude) = reference_dot(ty, row, &acts.reconstruct());
                        let what = format!(
                            "tile {} {} n={n} row {r} of {rows}",
                            kernels.name,
                            ty.name()
                        );
                        assert_close(got[r], expected, magnitude, &what);
                    }
                }
            }
        }
    }
}

/// A kernel for four vectors must give exactly what four single calls give,
/// so that results never depend on how a batch is grouped.
#[test]
fn four_vector_tiles_match_one_vector_tiles_exactly() {
    let mut rng = Rng(29);
    for kernels in available() {
        let Some(dot4) = kernels.tile_dot4() else {
            continue;
        };
        let height = kernels.tile_rows();
        let mut tile = Tile::default();
        for ty in QUANT_TYPES {
            let group = group_of(ty);
            // Two groups or blocks, whichever is longer, so that sums cross
            // from one group to the next.
            let n = 2 * ty.block_len().max(group);
            let row_bytes = ty.row_bytes(n).unwrap();
            let matrix = random_weights(&mut rng, ty, height * n, 3.2);
            kernels.fill_tile(&mut tile, ty, &matrix, row_bytes);
            let acts: Vec<Acts> = (0..4)
                .map(|_| Acts::new(kernels, &rng.floats(n, -2.0, 2.0), group))
                .collect();
            let sums: Vec<Vec<f32>> = acts.iter().map(|a| tile_sums(a, tile.pairs)).collect();
            let mut expected = vec![f32::NAN; 4 * height];
            for (k, (act, sum)) in acts.iter().zip(&sums).enumerate() {
                // SAFETY: the tile and the activations both hold `n` columns,
                // and each output has room for a whole tile.
                unsafe {
                    (kernels.tile_dot())(
                        &tile,
                        act.as_ref(),
                        sum.as_ptr(),
                        group,
                        expected[k * height..].as_mut_ptr(),
                    )
                };
            }
            let mut got = vec![f32::NAN; 4 * height];
            let refs = [0, 1, 2, 3].map(|k| acts[k].as_ref());
            let pointers = [0, 1, 2, 3].map(|k| sums[k].as_ptr());
            // SAFETY: as above, for four vectors at once.
            unsafe { dot4(&tile, &refs, &pointers, group, got.as_mut_ptr()) };
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&got),
                bits(&expected),
                "{} {}",
                kernels.name,
                ty.name()
            );
        }
    }
}

/// A row kernel for four vectors must give exactly what four single calls
/// give, so that a token's results never depend on what it is computed with.
#[test]
fn four_vector_rows_match_one_vector_rows_exactly() {
    let mut rng = Rng(31);
    for kernels in available() {
        for ty in QUANT_TYPES {
            let Some(dot4) = kernels.row_dot4(ty) else {
                continue;
            };
            let group = group_of(ty);
            for blocks in [1, 2, 5] {
                let n = blocks * ty.block_len().max(group);
                let row = random_weights(&mut rng, ty, n, 3.2);
                let acts: Vec<Acts> = (0..4)
                    .map(|_| Acts::new(kernels, &rng.floats(n, -2.0, 2.0), group))
                    .collect();
                let single = [0, 1, 2, 3].map(|k| row_dot(kernels, ty, &row, n, &acts[k]));
                let refs = [0, 1, 2, 3].map(|k| acts[k].as_ref());
                // SAFETY: the row holds `n` weights, and each of the four
                // vectors `n` activations.
                let four = unsafe { dot4(row.as_ptr(), n, &refs) };
                assert_eq!(
                    four.map(f32::to_bits),
                    single.map(f32::to_bits),
                    "{} {}",
                    kernels.name,
                    ty.name()
                );
            }
        }
    }
}

/// Where every 32 weights have one scale, a row and a tile add the same
/// integers in the same float steps on RISC-V, so that a prompt gives the
/// same to the bit whatever its batch.
#[cfg(target_arch = "riscv64")]
#[test]
fn rows_and_tiles_agree_to_the_bit() {
    let mut rng = Rng(37);
    for kernels in available()
        .into_iter()
        .filter(|kernels| kernels.tile_run() == 1)
    {
        for ty in [
            TensorType::Q8_0,
            TensorType::Q4_0,
            TensorType::Iq4Nl,
            TensorType::Mxfp4,
        ] {
            let (n, height) = (256, kernels.tile_rows());
            let matrix = random_weights(&mut rng, ty, height * n, 3.2);
            let acts = Acts::new(kernels, &rng.floats(n, -2.0, 2.0), group_of(ty));
            let tiled = tile_dots(kernels, height, ty, &matrix, n, &acts);
            let rows = matrix.chunks_exact(ty.row_bytes(n).unwrap());
            let single: Vec<f32> = rows
                .map(|row| row_dot(kernels, ty, row, n, &acts))
                .collect();
            assert_eq!(tiled, single, "{} {}", kernels.name, ty.name());
        }
    }
}

#[test]
fn every_backend_fills_tiles_like_the_portable_fill() {
    let mut rng = Rng(23);
    for kernels in available() {
        let height = kernels.tile_rows();
        if height == 0 {
            continue;
        }
        let (mut expected, mut got) = (Tile::default(), Tile::default());
        for ty in QUANT_TYPES {
            // Every number of rows a tile can hold, on rows of two lengths,
            // with random bytes and with the extreme ones.
            for rows in 1..=height {
                for blocks in [1, 3] {
                    let n = blocks * ty.block_len();
                    let row_bytes = ty.row_bytes(n).unwrap();
                    let mut matrices = vec![random_weights(&mut rng, ty, rows * n, 3.2)];
                    for fill in [0x00u8, 0x7f, 0x80, 0xff] {
                        matrices.push(vec![fill; rows * row_bytes]);
                    }
                    for matrix in matrices {
                        match (kernels.signed_tiles(), kernels.tile_run()) {
                            (true, 1) => expected.fill_columns(ty, height, &matrix, row_bytes),
                            (true, _) => expected.fill_signed(ty, height, &matrix, row_bytes),
                            (false, _) => expected.fill(ty, height, &matrix, row_bytes),
                        }
                        kernels.fill_tile(&mut got, ty, &matrix, row_bytes);
                        let what = format!("{} {} {rows} rows of {n}", kernels.name, ty.name());
                        assert_eq!(
                            (got.height, got.cols, got.run, got.reach),
                            (expected.height, expected.cols, expected.run, expected.reach),
                            "{what}"
                        );
                        assert_eq!(
                            (got.signed, got.max, got.has_offset),
                            (expected.signed, expected.max, expected.has_offset),
                            "{what}"
                        );
                        assert_eq!(&got.q[..], &expected.q[..], "{what}: weights");
                        // Compared as bits, except that NaN equals NaN and
                        // the two zeros equal each other.
                        let same = |a: &[f32], b: &[f32]| {
                            a.iter()
                                .zip(b)
                                .all(|(a, b)| a == b || (a.is_nan() && b.is_nan()))
                        };
                        assert!(same(&got.scale, &expected.scale), "{what}: scales");
                        assert!(same(&got.offset, &expected.offset), "{what}: offsets");
                    }
                }
            }
        }
    }
}

#[test]
fn tile_kernels_handle_the_whole_byte_range() {
    // No weight format produces -128, but a signed tile may hold any byte.
    // Unsigned tiles hold weights up to their largest, next to activations
    // as large as they come, which is where sums of 16 bits would overflow.
    let mut rng = Rng(22);
    let kinds = [(true, 0u8, false), (true, 0, true), (false, 15, false)];
    let more = [(false, 15, true), (false, 31, true), (false, 63, false)];
    for kernels in available() {
        for height in tile_heights(kernels) {
            for (n, group) in [(32, 32), (160, 32), (256, 256), (768, 256)] {
                for (signed, max, pairs) in kinds.into_iter().chain(more) {
                    let levels = [-128i8, 127, -1, 0, 1, -127];
                    let q: Vec<i8> = (0..n * height)
                        .map(|i| match signed {
                            true => levels[(i * 7 + i / 5) % 6],
                            // The largest weight, and now and then none.
                            false => max as i8 * (i % 11 != 10) as i8,
                        })
                        .collect();
                    // Two sub-blocks have the same values in a tile of pairs.
                    let mut values = || -> Vec<f32> {
                        let random = rng.floats(n / 16 * height, -0.5, 0.5);
                        let sub = |i: usize| match pairs {
                            true => (i / height) & !1,
                            false => i / height,
                        };
                        let value = |i| random[sub(i) * height + i % height];
                        (0..random.len()).map(value).collect()
                    };
                    let tile = Tile {
                        height,
                        cols: n,
                        run: kernels.tile_run(),
                        q: q.as_slice().into(),
                        scale: values().as_slice().into(),
                        offset: values().as_slice().into(),
                        has_offset: true,
                        signed,
                        max,
                        pairs,
                        ..Tile::default()
                    };
                    let x: Vec<f32> = (0..n)
                        .map(|i| if i % 37 == 0 { -2.5 } else { 2.5 })
                        .collect();
                    let acts = Acts::new(scalar(), &x, group);
                    let sums = tile_sums(&acts, pairs);
                    let mut out = vec![0.0f32; height];
                    // SAFETY: the tile, `acts` and `sums` describe `n`
                    // columns, and `out` has one slot per row.
                    unsafe {
                        (kernels.tile_dot())(
                            &tile,
                            acts.as_ref(),
                            sums.as_ptr(),
                            group,
                            out.as_mut_ptr(),
                        )
                    };
                    for (r, got) in out.iter().enumerate() {
                        let mut expected = 0.0f64;
                        let mut magnitude = 0.0f64;
                        for col in 0..n {
                            let at = col / 16 * height + r;
                            let weight = tile.q[tile.at(col, r)] as f64;
                            let act = acts.q[col] as f64 * acts.scale[col / group] as f64;
                            for term in [
                                tile.scale[at] as f64 * weight * act,
                                tile.offset[at] as f64 * act,
                            ] {
                                expected += term;
                                magnitude += term.abs();
                            }
                        }
                        let what = format!(
                            "{} n={n} group={group} signed={signed} max={max} pairs={pairs} row {r}",
                            kernels.name
                        );
                        assert_close(*got, expected, magnitude, &what);
                    }
                    // Four vectors give exactly the same.
                    if let Some(dot4) = kernels.tile_dot4() {
                        let mut four = vec![0.0f32; 4 * height];
                        let refs = [0, 1, 2, 3].map(|_| acts.as_ref());
                        let pointers = [sums.as_ptr(); 4];
                        // SAFETY: as above, for four vectors.
                        unsafe { dot4(&tile, &refs, &pointers, group, four.as_mut_ptr()) };
                        for part in four.chunks(height) {
                            assert_eq!(part, out, "{}", kernels.name);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn float_rows_match_the_definition() {
    let mut rng = Rng(18);
    for kernels in available() {
        for n in 0..45 {
            let weights = rng.floats(n, -2.0, 2.0);
            let x = rng.floats(n, -2.0, 2.0);

            for ty in FLOATS {
                let row = stored(ty, &weights);
                let mut values = vec![0.0; n];
                dequantize_row(ty, &row, &mut values);
                let products = values.iter().zip(&x).map(|(w, v)| *w as f64 * *v as f64);
                // It adds to what is there.
                let mut got = [0.5];
                kernels.mul_floats(ty, &row, &x, &mut got);
                assert_close(
                    got[0],
                    0.5 + products.sum::<f64>(),
                    n as f64 + 1.0,
                    &format!("{} {} n={n}", kernels.name, ty.name()),
                );
            }
        }
    }
}

/// A microbenchmark of the float kernels, not a check. Run it with:
/// `cargo test --release --lib float_speed -- --ignored --nocapture`
///
/// Prints picoseconds per element of `axpy` and `scan_row` for each backend,
/// the portable one being the compiler's own vectors. Pin it to one core of
/// the kind to measure (`taskset -c 6` on the A733's Cortex-A76).
#[test]
#[ignore = "a benchmark, run on request"]
fn float_speed() {
    let mut rng = Rng(23);
    println!("picoseconds per element:");
    for n in [64, 256, 2048] {
        let x = rng.floats(n, -1.0, 1.0);
        let z = rng.floats(n, -1.0, 1.0);
        let mut y = rng.floats(n, -1.0, 1.0);
        let rounds = (1 << 25) / n;
        let mut axpy = format!("  axpy     n={n:<5}");
        let mut scan = format!("  scan_row n={n:<5}");
        for kernels in available() {
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                kernels.axpy(1e-7, std::hint::black_box(&x), &mut y);
            }
            std::hint::black_box(&mut y);
            let picos = start.elapsed().as_secs_f64() * 1e12 / (rounds * n) as f64;
            axpy.push_str(&format!("  {} {picos:>5.1}", kernels.name));
            let mut sink = 0.0;
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                sink += kernels.scan_row(&mut y, std::hint::black_box(&x), &z, 0.999, 1e-3);
            }
            std::hint::black_box(sink);
            let picos = start.elapsed().as_secs_f64() * 1e12 / (rounds * n) as f64;
            scan.push_str(&format!("  {} {picos:>5.1}", kernels.name));
        }
        println!("{axpy}\n{scan}");
    }
}

/// A microbenchmark, not a check. Run it with:
/// `cargo test --release --lib cached_rows_speed -- --ignored --nocapture`
///
/// Prints the time per element that the kernels of the key/value cache take
/// to write rows of each type, to score them, to add them up and to widen
/// them.
#[test]
#[ignore = "a benchmark, run on request"]
fn cached_rows_speed() {
    let (mut rng, n, len) = (Rng(47), 64, 128);
    let floats = rng.floats(n * len, -3.0, 3.0);
    let query = rng.floats(len, -1.0, 1.0);
    println!("picoseconds per element, {n} rows of {len}:");
    for kernels in available() {
        let time = |work: &mut dyn FnMut()| {
            let mut best = f64::MAX;
            for _ in 0..200 {
                let start = std::time::Instant::now();
                work();
                best = best.min(start.elapsed().as_secs_f64());
            }
            best * 1e12 / (n * len) as f64
        };
        let mut half = vec![0u16; n * len];
        let (mut bytes, mut scales) = (vec![0i8; n * len], vec![0.0f32; n * len / Q8_GROUP]);
        let (mut packed, mut halves) = (vec![0u8; n * len / 2], vec![0u16; n * len / Q8_GROUP]);
        let write = [
            time(&mut || kernels.to_half(&floats, &mut half)),
            time(&mut || {
                for (j, row) in floats.chunks(len).enumerate() {
                    let scales = &mut scales[j * len / Q8_GROUP..][..len / Q8_GROUP];
                    kernels.to_q8(row, scales, &mut bytes[j * len..][..len], true);
                }
            }),
            time(&mut || kernels.to_q4(&floats, &mut halves, &mut packed)),
        ];
        let q4 = Rows::Q4(PackedRows {
            values: &packed,
            scales: &halves,
            center: &query,
            kept: (&[], &[]),
            rotated: true,
        });
        let q8 = Rows::Q8 {
            values: &bytes,
            scales: &scales,
            rotated: true,
        };
        let types = [("f16", Rows::F16(&half)), ("q8", q8), ("q4", q4)];
        for ((name, rows), write) in types.into_iter().zip(write) {
            let (mut scores, mut wide) = (vec![0.0f32; n], vec![0.0f32; n * len]);
            let dot = time(&mut || kernels.dot_rows_any(&query, rows, len, &mut scores, n));
            let mix =
                time(&mut || kernels.mix_rows_any(&floats[..n], rows, len, &mut wide[..len], n));
            let widen = time(&mut || kernels.widen_rows(rows, len, &mut wide));
            println!(
                "  {:<14} {name:<4} write {write:>6.0}  score {dot:>5.0}  add up {mix:>5.0}  \
                 widen {widen:>5.0}",
                kernels.name
            );
        }
    }
}

/// A microbenchmark, not a check. Run it with:
/// `cargo test --release --lib kernel_speed -- --ignored --nocapture`
///
/// Prints the time per weight of every row kernel on a matrix small enough
/// to stay in the CPU cache, so the number reflects the kernel alone.
#[test]
#[ignore = "a benchmark, run on request"]
fn kernel_speed() {
    let mut rng = Rng(19);
    let (rows, cols) = (32, 1024);
    let x = rng.floats(cols, -3.0, 3.0);
    println!("picoseconds per weight, {rows} rows of {cols}:");
    for ty in QUANT_TYPES {
        let matrix = random_weights(&mut rng, ty, rows * cols, 3.2);
        let row_bytes = ty.row_bytes(cols).unwrap();
        let acts = Acts::new(scalar(), &x, group_of(ty));
        let mut line = format!("  {:<7}", ty.name());
        for kernels in available() {
            let mut sink = 0.0f32;
            let rounds = 2000;
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                for row in matrix.chunks_exact(row_bytes) {
                    sink += row_dot(kernels, ty, row, cols, &acts);
                }
            }
            let picos = start.elapsed().as_secs_f64() * 1e12 / (rounds * rows * cols) as f64;
            std::hint::black_box(sink);
            line.push_str(&format!("  {} {picos:>6.1}", kernels.name));
            // Four vectors at once, counted per weight and vector.
            if let Some(dot4) = kernels.row_dot4(ty) {
                let refs = [0, 1, 2, 3].map(|_| acts.as_ref());
                let start = std::time::Instant::now();
                for _ in 0..rounds {
                    for row in matrix.chunks_exact(row_bytes) {
                        // SAFETY: each row and vector holds `cols` values.
                        std::hint::black_box(unsafe { dot4(row.as_ptr(), cols, &refs) });
                    }
                }
                let count = 4 * rounds * rows * cols;
                let picos = start.elapsed().as_secs_f64() * 1e12 / count as f64;
                line.push_str(&format!("  row4 {picos:>5.1}"));
            }
        }

        // The tile route: filling a tile, then reducing it once. Both are
        // counted per weight of the tile.
        for kernels in available() {
            let height = kernels.tile_rows();
            if height == 0 {
                continue;
            }
            let mut tile = Tile::default();
            let rounds = 400;
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                for rows in matrix.chunks_exact(height * row_bytes) {
                    kernels.fill_tile(&mut tile, ty, std::hint::black_box(rows), row_bytes);
                }
            }
            let picos = start.elapsed().as_secs_f64() * 1e12 / (rounds * rows * cols) as f64;
            line.push_str(&format!("  fill {picos:>6.1}"));
            let sums = tile_sums(&acts, tile.pairs);
            let mut out = [0.0f32; 8];
            let rounds = 40000;
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                // SAFETY: the tile, `acts` and `sums` describe `cols`
                // columns, and `out` has room for a tile's rows.
                unsafe {
                    (kernels.tile_dot())(
                        &tile,
                        acts.as_ref(),
                        sums.as_ptr(),
                        acts.group,
                        out.as_mut_ptr(),
                    )
                };
                std::hint::black_box(&mut out);
            }
            let picos = start.elapsed().as_secs_f64() * 1e12 / (rounds * height * cols) as f64;
            line.push_str(&format!("  tile-{} {picos:>5.1}", kernels.name));
            // Four vectors at once, counted per weight and vector.
            if let Some(dot4) = kernels.tile_dot4() {
                let refs = [0, 1, 2, 3].map(|_| acts.as_ref());
                let pointers = [0, 1, 2, 3].map(|_| sums.as_ptr());
                let mut out = [0.0f32; 32];
                let rounds = 10000;
                let start = std::time::Instant::now();
                for _ in 0..rounds {
                    // SAFETY: as above, and `out` has room for four tiles.
                    unsafe { dot4(&tile, &refs, &pointers, acts.group, out.as_mut_ptr()) };
                    std::hint::black_box(&mut out);
                }
                let picos =
                    start.elapsed().as_secs_f64() * 1e12 / (rounds * 4 * height * cols) as f64;
                line.push_str(&format!("  tile4 {picos:>5.1}"));
            }
        }
        println!("{line}");
    }

    // The step of the matrix multiply that image encoders run, six rows by
    // a panel of sixteen outputs, all in the nearest cache. Picoseconds per
    // multiply-add.
    let depth = 256;
    let a = rng.floats(GEMM_ROWS * depth, -1.0, 1.0);
    let panel = rng.floats(depth * GEMM_COLS, -1.0, 1.0);
    let mut line = "  gemm step".to_string();
    for kernels in available() {
        let mut c = [0.0f32; GEMM_ROWS * GEMM_COLS];
        let rounds = 20000;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            kernels.gemm(&a, depth, GEMM_ROWS, &panel, &mut c, GEMM_COLS, GEMM_COLS);
            std::hint::black_box(&mut c);
        }
        let count = rounds * GEMM_ROWS * GEMM_COLS * depth;
        let picos = start.elapsed().as_secs_f64() * 1e12 / count as f64;
        line.push_str(&format!("  {} {picos:>5.2}", kernels.name));
    }
    println!("{line}");

    // The same for a matrix in Q8_0 with whole numbers, and what making a row and a
    // panel ready takes for each input.
    for kernels in available() {
        let Some(gemm) = kernels.gemm_q8 else {
            continue;
        };
        let rounds = 20000;
        let picos = |start: std::time::Instant, count: usize| {
            start.elapsed().as_secs_f64() * 1e12 / (rounds * count) as f64
        };
        let mut split = vec![0i8; SPLIT_ROWS * 2 * depth];
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            std::hint::black_box(gemm.split(&a[..depth], &mut split[..2 * depth]));
        }
        let of_split = picos(start, depth);
        let row = random_weights(&mut rng, TensorType::Q8_0, depth, 1.0);
        let mut panel = vec![Q8Block::EMPTY; depth / BLOCK];
        let start = std::time::Instant::now();
        for at in 0..rounds {
            gemm.pack([&row; GROUP], &mut panel, at % (GEMM_COLS / GROUP));
            std::hint::black_box(&mut panel);
        }
        let of_pack = picos(start, GROUP * depth);
        let mut c = [0.0f32; SPLIT_ROWS * GEMM_COLS];
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            let steps = &[1e-4; SPLIT_ROWS];
            gemm.multiply(&split, 2 * depth, steps, &panel, &mut c, GEMM_COLS);
            std::hint::black_box(&mut c);
        }
        let of_product = picos(start, SPLIT_ROWS * GEMM_COLS * depth);
        println!(
            "  gemm step in Q8_0  {} {of_product:>5.2}, a row {of_split:.0}, a panel {of_pack:.0}",
            kernels.name
        );
    }

    // Reading a prompt passes a whole batch of activations by each tile. For
    // wide matrices they no longer fit the nearest caches. Picoseconds per
    // weight and vector.
    for kernels in available() {
        let Some(dot4) = kernels.tile_dot4() else {
            continue;
        };
        let ty = TensorType::Q4_0;
        let vectors = 64;
        // Four distinct vectors stay in the nearest cache, 64 do not. Two
        // tiles per group of vectors, as the multiply takes them at this
        // width, read each group's activations from further out once.
        for (cols, distinct, count) in [(2048, 4, 1), (2048, 64, 1), (2048, 64, 2), (7680, 64, 1)] {
            let height = kernels.tile_rows();
            let row_bytes = ty.row_bytes(cols).unwrap();
            let tiles: Vec<Tile> = (0..count)
                .map(|_| {
                    let rows = random_weights(&mut rng, ty, height * cols, 3.2);
                    let mut tile = Tile::default();
                    kernels.fill_tile(&mut tile, ty, &rows, row_bytes);
                    tile
                })
                .collect();
            // `distinct` different vectors, repeated to make up the batch.
            let batch: Vec<Acts> = (0..distinct)
                .map(|_| Acts::new(scalar(), &rng.floats(cols, -3.0, 3.0), 32))
                .collect();
            let batch: Vec<&Acts> = (0..vectors).map(|v| &batch[v % distinct]).collect();
            let sums: Vec<Vec<f32>> = batch
                .iter()
                .map(|acts| tile_sums(acts, tiles[0].pairs))
                .collect();
            let mut out = [0.0f32; 32];
            let mut best = f64::MAX;
            for _ in 0..20 {
                let start = std::time::Instant::now();
                for group in 0..vectors / 4 {
                    let refs = [0, 1, 2, 3].map(|k| batch[group * 4 + k].as_ref());
                    let pointers = [0, 1, 2, 3].map(|k| sums[group * 4 + k].as_ptr());
                    for tile in &tiles {
                        // SAFETY: the tile and every vector hold `cols`
                        // columns, and `out` has room for four tiles.
                        unsafe { dot4(tile, &refs, &pointers, 32, out.as_mut_ptr()) };
                        std::hint::black_box(&mut out);
                    }
                }
                best = best.min(start.elapsed().as_secs_f64());
            }
            let picos = best * 1e12 / (vectors * count * height * cols) as f64;
            println!(
                "  {} Q4_0 tile4, a batch of {vectors} vectors of {cols}, {distinct} distinct, {count} tiles: {picos:.1}",
                kernels.name
            );
        }
    }

    // Generating reads every weight from memory once per token. A matrix
    // far larger than the caches shows what that costs.
    let (rows, cols) = (16384, 2048);
    let x = rng.floats(cols, -3.0, 3.0);
    println!("picoseconds per weight, {rows} rows of {cols}, read from memory:");
    for ty in [
        TensorType::Q4_0,
        TensorType::Q8_0,
        TensorType::Q4K,
        TensorType::Q6K,
    ] {
        let matrix = random_weights(&mut rng, ty, rows * cols, 3.2);
        let row_bytes = ty.row_bytes(cols).unwrap();
        let acts = Acts::new(scalar(), &x, group_of(ty));
        let mut line = format!("  {:<7}", ty.name());
        for kernels in available() {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let mut sink = 0.0f32;
                let start = std::time::Instant::now();
                for row in matrix.chunks_exact(row_bytes) {
                    sink += row_dot(kernels, ty, row, cols, &acts);
                }
                best = best.min(start.elapsed().as_secs_f64());
                std::hint::black_box(sink);
            }
            line.push_str(&format!(
                "  {} {:>6.1}",
                kernels.name,
                best * 1e12 / (rows * cols) as f64
            ));
        }
        println!("{line}");
    }
}

#[test]
fn half_attention_kernels_match_the_definition() {
    let mut rng = Rng(23);
    for kernels in available() {
        for len in [1, 7, 8, 9, 24, 32, 40, 64, 71, 576] {
            for n_queries in [1, 2, 3, 4, 5, 8] {
                for n in [0, 1, 2, 5, 33] {
                    let queries = rng.floats(n_queries * len, -2.0, 2.0);
                    let halves: Vec<u16> = rng
                        .floats(n * len, -2.0, 2.0)
                        .iter()
                        .map(|&value| f32_to_f16(value))
                        .collect();
                    let rows: Vec<f64> = halves.iter().map(|&h| f16_to_f32(h) as f64).collect();
                    let stride = n + 1;
                    let what = format!("{} len {len} queries {n_queries} rows {n}", kernels.name);

                    let mut scores = vec![-7.0f32; n_queries * stride];
                    kernels.dot_rows_any(&queries, Rows::F16(&halves), len, &mut scores, stride);
                    for h in 0..n_queries {
                        for j in 0..n {
                            let expected: f64 = (0..len)
                                .map(|i| queries[h * len + i] as f64 * rows[j * len + i])
                                .sum();
                            assert_close(scores[h * stride + j], expected, len as f64, &what);
                        }
                        assert_eq!(scores[h * stride + n], -7.0, "{what}: wrote past the rows");
                    }

                    let weights = rng.floats(n_queries * stride, -1.0, 1.0);
                    let start = rng.floats(n_queries * len, -1.0, 1.0);
                    let mut outs = start.clone();
                    kernels.mix_rows_any(&weights, Rows::F16(&halves), len, &mut outs, stride);
                    for h in 0..n_queries {
                        for i in 0..len {
                            let mixed: f64 = (0..n)
                                .map(|j| weights[h * stride + j] as f64 * rows[j * len + i])
                                .sum();
                            let expected = start[h * len + i] as f64 + mixed;
                            assert_close(outs[h * len + i], expected, n as f64 + 1.0, &what);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn attention_kernels_on_8_bit_rows_match_the_definition() {
    let mut rng = Rng(29);
    for kernels in available() {
        for len in [1usize, 7, 8, 9, 24, 32, 40, 64, 71, 128] {
            for n_queries in [1, 2, 3, 4, 5, 8] {
                for n in [0, 1, 2, 5, 33] {
                    let groups = len.div_ceil(Q8_GROUP);
                    let queries = rng.floats(n_queries * len, -2.0, 2.0);
                    let values: Vec<i8> = rng
                        .bytes(n * len)
                        .iter()
                        .map(|&b| (b as i8).max(-127))
                        .collect();
                    let scales = rng.floats(n * groups, 0.001, 0.02);
                    // What a query is rounded to.
                    let round = |query: &[f32]| {
                        let mut bytes = vec![0i8; len];
                        let (mut scales, mut out) = (vec![0.0; groups], vec![0.0; len]);
                        kernels.to_q8(query, &mut scales, &mut bytes, false);
                        from_q8(&bytes, &scales, &mut out, false);
                        out
                    };
                    let rounded: Vec<f32> = queries.chunks(len).flat_map(round).collect();
                    let row = |j: usize, i: usize| {
                        values[j * len + i] as f64 * scales[j * groups + i / Q8_GROUP] as f64
                    };
                    let rows = Rows::Q8 {
                        values: &values,
                        scales: &scales,
                        rotated: false,
                    };
                    let stride = n + 1;
                    let what = format!("{} len {len} queries {n_queries} rows {n}", kernels.name);

                    let mut scores = vec![-7.0f32; n_queries * stride];
                    kernels.dot_rows_any(&queries, rows, len, &mut scores, stride);
                    for h in 0..n_queries {
                        for j in 0..n {
                            let expected: f64 = (0..len)
                                .map(|i| rounded[h * len + i] as f64 * row(j, i))
                                .sum();
                            assert_close(scores[h * stride + j], expected, 3.0 * len as f64, &what);
                        }
                        assert_eq!(scores[h * stride + n], -7.0, "{what}: wrote past the rows");
                    }

                    let weights = rng.floats(n_queries * stride, -1.0, 1.0);
                    let start = rng.floats(n_queries * len, -1.0, 1.0);
                    let mut outs = start.clone();
                    kernels.mix_rows_any(&weights, rows, len, &mut outs, stride);
                    for h in 0..n_queries {
                        for i in 0..len {
                            let mixed: f64 = (0..n)
                                .map(|j| weights[h * stride + j] as f64 * row(j, i))
                                .sum();
                            let expected = start[h * len + i] as f64 + mixed;
                            assert_close(
                                outs[h * len + i],
                                expected,
                                3.0 * (n as f64 + 1.0),
                                &what,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Rows of 4-bit integers, some of them kept in 8 bits.
struct Packs {
    values: Vec<u8>,
    scales: Vec<u16>,
    center: Vec<f32>,
    kept: (Vec<i8>, Vec<f32>),
}

impl Packs {
    /// `n` rows of `len` elements that mean nothing, `kept` of them in 8 bits.
    fn any(rng: &mut Rng, (n, kept): (usize, usize), len: usize, centered: bool) -> Packs {
        let groups = len.div_ceil(Q8_GROUP);
        let scales = rng.floats(n * groups, -0.2, 0.2);
        let bytes = rng.bytes(kept * len);
        Packs {
            values: rng.bytes(n * groups * Q4_BYTES),
            scales: scales
                .iter()
                .map(|scale| (scale.to_bits() >> 16) as u16)
                .collect(),
            center: rng.floats(if centered { len } else { 0 }, -3.0, 3.0),
            kept: (
                bytes.iter().map(|&b| (b as i8).max(-127)).collect(),
                rng.floats(kept * groups, 0.001, 0.02),
            ),
        }
    }

    fn rows(&self, rotated: bool) -> Rows<'_> {
        Rows::Q4(PackedRows {
            values: &self.values,
            scales: &self.scales,
            center: &self.center,
            kept: (&self.kept.0, &self.kept.1),
            rotated,
        })
    }

    /// Element `i` of row `j` in two parts, of which the second is the same
    /// for all rows that have one.
    fn at(&self, len: usize, j: usize, i: usize) -> (f64, f64) {
        let groups = len.div_ceil(Q8_GROUP);
        let (group, place) = (j * groups + i / Q8_GROUP, i % Q8_GROUP);
        if let Some(&value) = self.kept.0.get(j * len + i) {
            return (value as f64 * self.kept.1[group] as f64, 0.0);
        }
        let byte = self.values[group * Q4_BYTES + place % Q4_BYTES];
        let code = if place < Q4_BYTES {
            byte & 15
        } else {
            byte >> 4
        };
        let scale = bf16_to_f32(self.scales[group]) as f64;
        let center = self.center.get(i).map_or(0.0, |&value| value as f64);
        ((code as f64 - 8.0) * scale, center)
    }
}

#[test]
fn attention_kernels_on_4_bit_rows_match_the_definition() {
    let mut rng = Rng(41);
    for kernels in available() {
        for len in [1usize, 7, 9, 32, 40, 64, 71, 128, 300, 4200] {
            for (n_queries, n, kept, centered) in [
                (1, 1, 0, false),
                (1, 33, 4, true),
                (2, 5, 0, true),
                (3, 37, 1, false),
                (4, 4, 4, true),
                (5, 2, 1, true),
                (8, 0, 0, true),
                (9, 6, 2, true),
            ] {
                let packs = Packs::any(&mut rng, (n, kept), len, centered);
                let rows = packs.rows(false);
                assert_eq!(rows.count(len), n);
                let groups = len.div_ceil(Q8_GROUP);
                let queries = rng.floats(n_queries * len, -2.0, 2.0);
                let round = |query: &[f32]| {
                    let (mut bytes, mut scales) = (vec![0i8; len], vec![0.0; groups]);
                    let mut out = vec![0.0; len];
                    kernels.to_q8(query, &mut scales, &mut bytes, false);
                    from_q8(&bytes, &scales, &mut out, false);
                    out
                };
                let rounded: Vec<f32> = queries.chunks(len).flat_map(round).collect();
                let stride = n + 1;
                let what = format!("{} len {len} queries {n_queries} rows {n}", kernels.name);

                let mut scores = vec![-7.0f32; n_queries * stride];
                kernels.dot_rows_any(&queries, rows, len, &mut scores, stride);
                for h in 0..n_queries {
                    for j in 0..n {
                        let expected: f64 = (0..len)
                            .map(|i| {
                                let (own, shared) = packs.at(len, j, i);
                                rounded[h * len + i] as f64 * own
                                    + queries[h * len + i] as f64 * shared
                            })
                            .sum();
                        let terms = 6.0 * len as f64;
                        assert_close(scores[h * stride + j], expected, terms, &what);
                    }
                    assert_eq!(scores[h * stride + n], -7.0, "{what}: wrote past the rows");
                }

                let weights = rng.floats(n_queries * stride, -1.0, 1.0);
                let start = rng.floats(n_queries * len, -1.0, 1.0);
                let mut outs = start.clone();
                kernels.mix_rows_any(&weights, rows, len, &mut outs, stride);
                for h in 0..n_queries {
                    for i in 0..len {
                        let mixed: f64 = (0..n)
                            .map(|j| {
                                let (own, shared) = packs.at(len, j, i);
                                weights[h * stride + j] as f64 * (own + shared)
                            })
                            .sum();
                        let expected = start[h * len + i] as f64 + mixed;
                        assert_close(outs[h * len + i], expected, 6.0 * (n as f64 + 1.0), &what);
                    }
                }

                // As floats, all of them and some from the middle.
                for part in [0..n, n / 3..n - n / 3] {
                    let mut wide = vec![-7.0f32; part.len() * len + 1];
                    kernels.widen_rows(rows.part(part.clone(), len), len, &mut wide);
                    assert_eq!(wide.pop(), Some(-7.0), "{what}");
                    for (at, value) in wide.iter().enumerate() {
                        let (own, shared) = packs.at(len, part.start + at / len, at % len);
                        assert_eq!(*value, own as f32 + shared as f32, "{what}");
                    }
                }
            }
        }
    }
}

#[test]
fn rows_round_to_4_bits_with_little_error() {
    let mut rng = Rng(43);
    let mut sums = (0.0, 0.0);
    for len in [1usize, 5, 32, 48, 64, 71, 128, 300, 4096] {
        let groups = len.div_ceil(Q8_GROUP);
        let mut row = rng.floats(len, -3.0, 3.0);
        // The furthest from zero is above it in one group and below in another.
        row[0] = 4.0;
        row[len - 1] = -4.5;
        let (mut values, mut scales) = (vec![0u8; groups * Q4_BYTES], vec![0u16; groups]);
        scalar().to_q4(&row, &mut scales, &mut values);
        for kernels in available() {
            let (mut own, mut own_scales) = (vec![7u8; values.len()], vec![7u16; groups]);
            kernels.to_q4(&row, &mut own_scales, &mut own);
            assert_eq!((&own, &own_scales), (&values, &scales), "{}", kernels.name);
        }
        let packed = Rows::Q4(PackedRows {
            values: &values,
            scales: &scales,
            center: &[],
            kept: (&[], &[]),
            rotated: false,
        });
        let mut back = vec![0.0f32; len];
        scalar().widen_rows(packed, len, &mut back);
        for (group, back) in row.chunks(Q8_GROUP).zip(back.chunks(Q8_GROUP)) {
            // The best of the scales that let -8 reach the furthest element or
            // cut some of it off, tried one by one. Zeros behind the end of a
            // short group cost nothing.
            let furthest = group.iter().fold(
                0.0f32,
                |most, &v| if v.abs() > most.abs() { v } else { most },
            );
            let error = |scale: f32| -> f64 {
                let off = |v: &f32| v - (v / scale).round().clamp(-8.0, 7.0) * scale;
                group.iter().map(|v| (off(v) as f64).powi(2)).sum()
            };
            let tried = (50..=108).map(|share| error(furthest / -8.0 * share as f32 / 100.0));
            let least = tried.fold(f64::MAX, f64::min);
            let own = group
                .iter()
                .zip(back)
                .map(|(v, b)| ((v - b) as f64).powi(2));
            let (own, plain) = (own.sum::<f64>(), error(furthest / -8.0));
            // One or few values may fit a scale by chance, of which the finer
            // steps find more. The scale itself is rounded too.
            let size: f64 = group.iter().map(|v| (*v as f64).powi(2)).sum();
            assert!(
                own <= 1.35 * least + 2e-4 * size,
                "len {len}: {own}, not {least}"
            );
            sums = (sums.0 + own, sums.1 + plain);
        }
    }
    assert!(sums.0 < 0.93 * sums.1, "{sums:?}");
    // Zeros have no scale.
    let (mut values, mut scales) = (vec![0u8; Q4_BYTES], [7u16]);
    scalar().to_q4(&[0.0; Q8_GROUP], &mut scales, &mut values);
    assert_eq!((scales, &values[..]), ([0], &[0x88; Q4_BYTES][..]));
}

#[test]
fn rotated_rows_keep_their_products() {
    let mut rng = Rng(31);
    for len in [1usize, 24, 32, 64, 80, 96, 128, 300, 512] {
        let (n, n_queries, groups) = (9, 3, len.div_ceil(Q8_GROUP));
        let mut rows = rng.floats(n * len, -1.0, 1.0);
        // One element that stands out, as keys of real models have.
        rows.chunks_mut(len).for_each(|row| row[len / 2] *= 40.0);
        let queries = rng.floats(n_queries * len, -1.0, 1.0);
        let (mut values, mut scales) = (vec![0i8; n * len], vec![0.0; n * groups]);
        for (j, row) in rows.chunks(len).enumerate() {
            let values = &mut values[j * len..][..len];
            scalar().to_q8(row, &mut scales[j * groups..][..groups], values, true);
        }
        let stored = Rows::Q8 {
            values: &values,
            scales: &scales,
            rotated: true,
        };
        let size = |row: &[f32]| row.iter().map(|value| value * value).sum::<f32>().sqrt();
        for kernels in available() {
            let mut scores = vec![0.0f32; n_queries * n];
            kernels.dot_rows_any(&queries, stored, len, &mut scores, n);
            for (index, score) in scores.iter().enumerate() {
                let query = &queries[index / n * len..][..len];
                let row = &rows[index % n * len..][..len];
                let exact: f32 = query.iter().zip(row).map(|(a, b)| a * b).sum();
                let bound = 0.012 * size(query) * size(row);
                assert!(
                    (score - exact).abs() <= bound,
                    "{} len {len}: {score} for {exact}",
                    kernels.name
                );
            }
            // Every backend rounds to the same.
            let (mut own, mut own_scales) = (vec![0i8; len], vec![0.0; groups]);
            kernels.to_q8(&rows[..len], &mut own_scales, &mut own, true);
            assert_eq!(
                (&own[..], &own_scales[..]),
                (&values[..len], &scales[..groups])
            );
            // As floats, with the queries turned as the rows are.
            let (mut wide, mut turned) = (vec![0.0f32; n * len], queries.clone());
            kernels.widen_rows(stored, len, &mut wide);
            kernels.rotate(&mut turned, len);
            let mut floats = vec![0.0f32; n_queries * n];
            kernels.dot_rows(&turned, &wide, len, &mut floats, n);
            assert!(stored.rotated());
            // Turning twice gives the row, with 8 bits of it left.
            kernels.rotate(&mut wide[..len], len);
            for (value, back) in rows[..len].iter().zip(&wide) {
                assert!(
                    (value - back).abs() <= 0.012 * size(&rows[..len]),
                    "len {len}"
                );
            }
            for (index, score) in floats.iter().enumerate() {
                let query = &queries[index / n * len..][..len];
                let row = &rows[index % n * len..][..len];
                let exact: f32 = query.iter().zip(row).map(|(a, b)| a * b).sum();
                let bound = 0.012 * size(query) * size(row);
                assert!((score - exact).abs() <= bound, "{} len {len}", kernels.name);
            }
        }
    }
}

#[test]
fn hadamard_transforms_are_the_ones_of_the_definition() {
    let mut rng = Rng(43);
    // Published models have blocks of 512 to 4,096.
    for bits in 0..14 {
        let block = 1usize << bits;
        let values = rng.floats(3 * block, -1.0, 1.0);
        for kernels in available() {
            let mut turned = values.clone();
            kernels.hadamard(&mut turned, block);
            for (own, sums) in values.chunks(block).zip(turned.chunks(block)) {
                // All of a short block, and some of a long one.
                for i in (0..block).step_by((block / 32).max(1) + block / 64) {
                    let entry = |j: usize| match (i & j).count_ones() % 2 {
                        0 => f64::from(own[j]),
                        _ => -f64::from(own[j]),
                    };
                    let exact = (0..block).map(entry).sum::<f64>() / (block as f64).sqrt();
                    let error = (f64::from(sums[i]) - exact).abs();
                    assert!(
                        error < 3e-6,
                        "{} block {block} element {i}: {error}",
                        kernels.name
                    );
                }
            }
            // The transform undoes itself.
            kernels.hadamard(&mut turned, block);
            for (value, back) in values.iter().zip(&turned) {
                assert!(
                    (value - back).abs() < 3e-6,
                    "{} block {block}",
                    kernels.name
                );
            }
        }
    }
}

#[test]
fn rows_widen_to_the_floats_they_stand_for() {
    let mut rng = Rng(37);
    for len in [1usize, 7, 24, 32, 40, 71, 128] {
        let (n, groups) = (9, len.div_ceil(Q8_GROUP));
        let floats = rng.floats(n * len, -3.0, 3.0);
        let halves: Vec<u16> = floats.iter().map(|&value| f32_to_f16(value)).collect();
        let values: Vec<i8> = rng.bytes(n * len).iter().map(|&b| b as i8).collect();
        let scales = rng.floats(n * groups, 0.001, 0.02);
        let bytes = Rows::Q8 {
            values: &values,
            scales: &scales,
            rotated: false,
        };
        let of_bytes = |at: usize| {
            let (row, element) = (at / len, at % len);
            values[at] as f32 * scales[row * groups + element / Q8_GROUP]
        };
        for kernels in available() {
            // Three rows from the middle, and nothing past them.
            let part = 3 * len..6 * len;
            let widen = |rows: Rows<'_>| {
                let mut out = vec![-7.0f32; 3 * len + 1];
                kernels.widen_rows(rows.part(3..6, len), len, &mut out);
                assert_eq!(out.pop(), Some(-7.0), "{} len {len}", kernels.name);
                out
            };
            assert_eq!(widen(Rows::F32(&floats)), floats[part.clone()]);
            let expected: Vec<f32> = halves[part.clone()]
                .iter()
                .map(|&h| f16_to_f32(h))
                .collect();
            assert_eq!(widen(Rows::F16(&halves)), expected, "{}", kernels.name);
            let expected: Vec<f32> = part.map(of_bytes).collect();
            assert_eq!(widen(bytes), expected, "{} len {len}", kernels.name);
        }
    }
}

#[test]
fn half_conversions_are_exact() {
    // Every half widens exactly, through the branch-free conversion too.
    for half in 0..=u16::MAX {
        let (slow, fast) = (f16_to_f32(half), scalar::half_to_f32(half));
        if slow.is_nan() {
            assert!(fast.is_nan(), "{half:#06x}");
        } else {
            assert_eq!(slow.to_bits(), fast.to_bits(), "{half:#06x}");
        }
    }
    // Rounding to halves agrees with the portable conversion on every
    // backend, ties and the edges of the range included.
    let mut values = vec![
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        65504.0,
        65520.0,
        1e9,
        -1e9,
        6.1e-5,
        5.96e-8,
        2.98e-8,
        1e-10,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0 + 1.0 / 2048.0,
        1.0 + 3.0 / 2048.0,
    ];
    let mut rng = Rng(29);
    values.extend(rng.floats(4093, -70000.0, 70000.0));
    values.extend(rng.floats(1000, -1e-4, 1e-4));
    for kernels in available() {
        let mut out = vec![0u16; values.len()];
        kernels.to_half(&values, &mut out);
        for (value, half) in values.iter().zip(&out) {
            assert_eq!(*half, f32_to_f16(*value), "{} {value}", kernels.name);
        }
    }
}
