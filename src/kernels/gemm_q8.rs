//! Rows of floats times a matrix in `Q8_0`, with whole numbers.
//!
//! The encoders of images and sounds multiply with [`Kernels::gemm`], for which the
//! weights become floats. A processor with a dot product of bytes does four times as
//! many products in an instruction. But a row in bytes is too coarse for an encoder: a
//! few of its channels are so large that a handful of steps is left for the others.
//!
//! So a row gets whole numbers of 16 bits here, and each is split into two bytes. The
//! weights meet the high bytes and the low ones, and the two sums make the sum for the
//! whole numbers, to the bit. That takes twice the products in half the instructions. A
//! step of the numbers is a 32,512th of the largest of 256 inputs, so what is lost is
//! about a fiftieth of what the weights lost when they became `Q8_0`.
//!
//! [`Kernels::gemm`]: super::Kernels::gemm

use super::GEMM_COLS;
#[cfg(test)]
use crate::tensor::f16::f16_to_f32;

/// The inputs of a block of `Q8_0`, which share a scale.
pub const BLOCK: usize = 32;

/// The bytes of such a block: a half float for the scale, then the weights.
pub const BLOCK_BYTES: usize = 2 + BLOCK;

/// The most rows that [`GemmQ8::multiply`] takes at once.
pub const SPLIT_ROWS: usize = 3;

/// The outputs whose rows a panel gets at once.
pub const GROUP: usize = 4;

/// The largest number that a row is made of. With a larger one the high byte would
/// be 128, which a signed byte is not.
#[cfg(any(target_arch = "aarch64", test))]
pub const LARGEST: f32 = 32512.0;

/// Rows with nothing larger than this are rows of zeros.
#[cfg(any(target_arch = "aarch64", test))]
const NOTHING: f32 = 1e-30;

/// A block of 32 inputs of [`GEMM_COLS`] rows of a matrix. Some of them make a panel,
/// which holds the rows side by side.
#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
pub struct Q8Block {
    /// The two halves of the inputs. In each, the rows are in groups of four. A group has
    /// four inputs of each of its rows, then the next four.
    weights: [[[[[i8; 4]; GROUP]; 4]; GEMM_COLS / GROUP]; 2],
    /// The scale of each row.
    scales: [f32; GEMM_COLS],
}

impl Q8Block {
    pub const EMPTY: Q8Block = Q8Block {
        weights: [[[[[0; 4]; GROUP]; 4]; GEMM_COLS / GROUP]; 2],
        scales: [0.0; GEMM_COLS],
    };
}

/// See [`GemmQ8::split`]. `n` is a multiple of [`BLOCK`].
pub type SplitFn = unsafe fn(x: *const f32, n: usize, out: *mut i8) -> f32;

/// See [`GemmQ8::pack`].
pub type PackFn =
    unsafe fn(rows: [*const u8; GROUP], blocks: usize, panel: *mut Q8Block, group: usize);

/// See [`GemmQ8::multiply`].
pub type MultiplyFn = unsafe fn(
    x: *const i8,
    x_stride: usize,
    steps: &[f32],
    panel: *const Q8Block,
    blocks: usize,
    c: *mut f32,
    c_stride: usize,
);

/// The kernels for this, which a backend has where they beat the floats.
#[derive(Clone, Copy)]
pub struct GemmQ8 {
    pub split: SplitFn,
    pub pack: PackFn,
    pub multiply: MultiplyFn,
}

impl GemmQ8 {
    /// Makes whole numbers of a row and splits them. Of each 32 inputs `out` has the
    /// high bytes and then the low ones: a number is `256 * high + low`, and both are
    /// signed. Returns the step, by which the numbers are to be multiplied.
    #[inline]
    pub fn split(&self, x: &[f32], out: &mut [i8]) -> f32 {
        assert!(x.len() % BLOCK == 0 && out.len() == 2 * x.len());
        // SAFETY: the assert above bounds every read and write.
        unsafe { (self.split)(x.as_ptr(), x.len(), out.as_mut_ptr()) }
    }

    /// Puts four rows of a matrix in `Q8_0` into a panel, whose rows from `4 * group`
    /// on they become.
    #[inline]
    pub fn pack(&self, rows: [&[u8]; GROUP], panel: &mut [Q8Block], group: usize) {
        let size = panel.len() * BLOCK_BYTES;
        assert!(group < GEMM_COLS / GROUP && rows.iter().all(|row| row.len() == size));
        let rows = rows.map(<[u8]>::as_ptr);
        // SAFETY: the assert above bounds every read, and the panel is as long as said.
        unsafe { (self.pack)(rows, panel.len(), panel.as_mut_ptr(), group) }
    }

    /// Adds the products of a few split rows, one for each of `steps`, and a panel to
    /// `c`:
    ///
    /// ```text
    /// c[r * c_stride + o] += steps[r] * sum over k of x[r][k] * weights[o][k]
    /// ```
    ///
    /// The rows are `x_stride` bytes apart. An output depends on its own row and on
    /// nothing else that is multiplied with it.
    #[inline]
    pub fn multiply(
        &self,
        x: &[i8],
        x_stride: usize,
        steps: &[f32],
        panel: &[Q8Block],
        c: &mut [f32],
        c_stride: usize,
    ) {
        let (rows, len) = (steps.len(), panel.len() * BLOCK * 2);
        assert!((1..=SPLIT_ROWS).contains(&rows) && !panel.is_empty());
        assert!(x_stride >= len && x.len() >= (rows - 1) * x_stride + len);
        assert!(c_stride >= GEMM_COLS && c.len() >= (rows - 1) * c_stride + GEMM_COLS);
        let (x, c, blocks) = (x.as_ptr(), c.as_mut_ptr(), panel.len());
        // SAFETY: the asserts above bound every read of `x` and every write of `c`, and
        // the panel has as many blocks as said.
        unsafe { (self.multiply)(x, x_stride, steps, panel.as_ptr(), blocks, c, c_stride) }
    }
}

/// The kernels for processors of ARM with the dot product extension.
#[cfg(target_arch = "aarch64")]
pub mod arm {
    use std::arch::aarch64::*;
    use std::arch::asm;

    use super::super::arm::halves;
    use super::*;

    pub const KERNELS: GemmQ8 = GemmQ8 {
        split,
        pack,
        multiply,
    };

    unsafe fn split(x: *const f32, n: usize, out: *mut i8) -> f32 {
        // SAFETY: the caller guarantees `n` floats at `x`, a multiple of 32, and twice
        // as many bytes at `out`.
        unsafe {
            let mut most = [vdupq_n_f32(0.0); 4];
            for at in (0..n).step_by(16) {
                for (q, most) in most.iter_mut().enumerate() {
                    *most = vmaxq_f32(*most, vabsq_f32(vld1q_f32(x.add(at + 4 * q))));
                }
            }
            let most = vmaxq_f32(vmaxq_f32(most[0], most[1]), vmaxq_f32(most[2], most[3]));
            // What is no number stays so in `most`, and makes the outputs none.
            let most = vmaxvq_f32(most);
            let to_steps = match most > NOTHING && most.is_finite() {
                true => LARGEST / most,
                false => 0.0,
            };
            // Added to a number this large, the last bit of a float is worth 1, and the
            // lower half of the float is the whole number. It is 128 too large here,
            // which rounds the high byte. The low one is 128 less for it.
            let (large, to_steps) = (vdupq_n_f32(12_582_912.0 + 128.0), vdupq_n_f32(to_steps));
            let less = vdupq_n_s8(-128);
            for at in (0..n).step_by(BLOCK) {
                let four = |at| {
                    let whole = vfmaq_f32(large, vld1q_f32(x.add(at)), to_steps);
                    vreinterpretq_s16_f32(whole)
                };
                let eight = |at| vreinterpretq_s8_s16(vuzp1q_s16(four(at), four(at + 4)));
                for half in 0..2 {
                    let (a, b) = (eight(at + 16 * half), eight(at + 16 * half + 8));
                    let out = out.add(2 * at + 16 * half);
                    vst1q_s8(out, vuzp2q_s8(a, b));
                    vst1q_s8(out.add(BLOCK), veorq_s8(vuzp1q_s8(a, b), less));
                }
            }
            most / LARGEST
        }
    }

    unsafe fn pack(rows: [*const u8; 4], blocks: usize, panel: *mut Q8Block, group: usize) {
        for index in 0..blocks {
            // SAFETY: the caller guarantees as many blocks of 34 bytes in each row and
            // in the panel, and `group` is one of its four.
            unsafe {
                let rows = rows.map(|row| row.add(index * BLOCK_BYTES));
                let block = &mut *panel.add(index);
                let halfs = rows.map(|row| row.cast::<[u8; 2]>().read());
                let scales = halves(halfs.as_ptr().cast());
                vst1q_f32(block.scales.as_mut_ptr().add(4 * group), scales);
                for (half, weights) in block.weights.iter_mut().enumerate() {
                    let row =
                        |row: *const u8| vreinterpretq_s32_u8(vld1q_u8(row.add(2 + 16 * half)));
                    let [a, b, c, d] = rows.map(row);
                    vst4q_s32(weights[group].as_mut_ptr().cast(), int32x4x4_t(a, b, c, d));
                }
            }
        }
    }

    /// Sixteen inputs of three rows, times the weights that four outputs have for them.
    /// The inputs are in `v0` to `v2`. A step loads four weights of each output, and each
    /// row has the inputs for them in a lane. What else is to be done goes between the
    /// steps, see [`multiply`].
    macro_rules! sixteen {
        ($half:literal, $group:literal, $a:literal $b:literal $c:literal,
         $($step:literal $between:expr),*) => {
            concat!($(
                "ldr q6, [{panel}, #", $half, "*256+", $group, "*64+", $step, "*16]\n",
                "sdot v", $a, ".4s, v6.16b, v0.4b[", $step, "]\n",
                "sdot v", $b, ".4s, v6.16b, v1.4b[", $step, "]\n",
                "sdot v", $c, ".4s, v6.16b, v2.4b[", $step, "]\n",
                $between, "\n",
            )*)
        };
        ($half:literal, $group:literal, $a:literal $b:literal $c:literal) => {
            sixteen!($half, $group, $a $b $c, 0 "", 1 "", 2 "", 3 "")
        };
    }

    /// The same, and multiplies the sums of another group by 256.
    macro_rules! sixteen_and_shift {
        ($half:literal, $group:literal, $a:literal $b:literal $c:literal,
         $d:literal $e:literal $f:literal) => {
            sixteen!($half, $group, $a $b $c,
                0 concat!("shl v", $d, ".4s, v", $d, ".4s, #8"),
                1 concat!("shl v", $e, ".4s, v", $e, ".4s, #8"),
                2 concat!("shl v", $f, ".4s, v", $f, ".4s, #8"),
                3 "")
        };
    }

    /// The same, and adds the sums of another group times the scales in `v5` to its
    /// floats.
    macro_rules! sixteen_and_add {
        ($half:literal, $group:literal, $a:literal $b:literal $c:literal,
         $d:literal $e:literal $f:literal, $x:literal $y:literal $z:literal) => {
            sixteen!($half, $group, $a $b $c,
                0 concat!("scvtf v", $d, ".4s, v", $d, ".4s"),
                1 concat!("scvtf v", $e, ".4s, v", $e, ".4s\n",
                          "fmla v", $x, ".4s, v", $d, ".4s, v5.4s"),
                2 concat!("scvtf v", $f, ".4s, v", $f, ".4s\n",
                          "fmla v", $y, ".4s, v", $e, ".4s, v5.4s"),
                3 concat!("fmla v", $z, ".4s, v", $f, ".4s, v5.4s"))
        };
    }

    /// A block of the panel first meets the high bytes of 32 inputs. The sums are
    /// multiplied by 256, and go on with the low bytes. Then they become floats, get
    /// their scales and are added up.
    ///
    /// The dot products keep both vector pipes of a Cortex-A76 busy, so what else runs
    /// there is time lost. The three rows are as many as leave registers for the floats,
    /// as this core also stores through those pipes. The shift and the conversion run on
    /// one of the two only, and would wait for each other if they came together. So the
    /// four groups of outputs are finished one after the other, each during the products
    /// of the next. This order takes 40.2 picoseconds for a product at 2 GHz, where 39.1
    /// is the least. The same in intrinsics takes 50.8, as the compiler has an order of
    /// its own, and floats take 63.4.
    #[target_feature(enable = "dotprod")]
    unsafe fn multiply(
        x: *const i8,
        x_stride: usize,
        steps: &[f32],
        panel: *const Q8Block,
        blocks: usize,
        c: *mut f32,
        c_stride: usize,
    ) {
        // SAFETY: the caller guarantees a row of 64 bytes for each block and room for 16
        // floats for each of `steps`, and as many blocks in the panel. The assembly only
        // reads, and names every register that it changes.
        unsafe {
            // Where rows are missing, the first one is taken again.
            let row = |r| x.add(if r < steps.len() { r * x_stride } else { 0 });
            let mut out = [[vdupq_n_f32(0.0); 4]; SPLIT_ROWS];
            asm!(
                // Nothing is left of a block before the first.
                "movi v5.2d, #0", "movi v29.2d, #0", "movi v30.2d, #0", "movi v31.2d, #0",
                "2:",
                // The high bytes.
                "ldr q0, [{x0}]", "ldr q1, [{x1}]", "ldr q2, [{x2}]",
                "fmov d20, xzr", "fmov d21, xzr", "fmov d22, xzr",
                sixteen_and_add!(0, 0, 20 21 22, 29 30 31, 17 18 19),
                "fmov d23, xzr", "fmov d24, xzr", "fmov d25, xzr",
                sixteen!(0, 1, 23 24 25),
                "fmov d26, xzr", "fmov d27, xzr", "fmov d28, xzr",
                sixteen!(0, 2, 26 27 28),
                "fmov d29, xzr", "fmov d30, xzr", "fmov d31, xzr",
                sixteen!(0, 3, 29 30 31),
                "ldr q0, [{x0}, #16]", "ldr q1, [{x1}, #16]", "ldr q2, [{x2}, #16]",
                sixteen!(1, 0, 20 21 22),
                sixteen_and_shift!(1, 1, 23 24 25, 20 21 22),
                sixteen_and_shift!(1, 2, 26 27 28, 23 24 25),
                sixteen_and_shift!(1, 3, 29 30 31, 26 27 28),
                // The low bytes.
                "ldr q0, [{x0}, #32]", "ldr q1, [{x1}, #32]", "ldr q2, [{x2}, #32]",
                sixteen_and_shift!(0, 0, 20 21 22, 29 30 31),
                sixteen!(0, 1, 23 24 25),
                sixteen!(0, 2, 26 27 28),
                sixteen!(0, 3, 29 30 31),
                "ldr q0, [{x0}, #48]", "ldr q1, [{x1}, #48]", "ldr q2, [{x2}, #48]",
                sixteen!(1, 0, 20 21 22),
                "ldr q5, [{panel}, #512]",
                sixteen_and_add!(1, 1, 23 24 25, 20 21 22, 8 9 10),
                "ldr q5, [{panel}, #528]",
                sixteen_and_add!(1, 2, 26 27 28, 23 24 25, 11 12 13),
                "ldr q5, [{panel}, #544]",
                sixteen_and_add!(1, 3, 29 30 31, 26 27 28, 14 15 16),
                "ldr q5, [{panel}, #560]",
                "add {panel}, {panel}, #576",
                "add {x0}, {x0}, #64", "add {x1}, {x1}, #64", "add {x2}, {x2}, #64",
                "subs {blocks}, {blocks}, #1",
                "b.ne 2b",
                // The last group of the last block.
                "scvtf v29.4s, v29.4s", "scvtf v30.4s, v30.4s", "scvtf v31.4s, v31.4s",
                "fmla v17.4s, v29.4s, v5.4s",
                "fmla v18.4s, v30.4s, v5.4s",
                "fmla v19.4s, v31.4s, v5.4s",
                x0 = inout(reg) row(0) => _,
                x1 = inout(reg) row(1) => _,
                x2 = inout(reg) row(2) => _,
                panel = inout(reg) panel => _,
                blocks = inout(reg) blocks => _,
                inout("v8") out[0][0], inout("v9") out[1][0], inout("v10") out[2][0],
                inout("v11") out[0][1], inout("v12") out[1][1], inout("v13") out[2][1],
                inout("v14") out[0][2], inout("v15") out[1][2], inout("v16") out[2][2],
                inout("v17") out[0][3], inout("v18") out[1][3], inout("v19") out[2][3],
                out("v0") _, out("v1") _, out("v2") _, out("v5") _, out("v6") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v24") _,
                out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
                out("v30") _, out("v31") _,
                options(readonly, nostack),
            );
            for (r, (step, out)) in steps.iter().zip(out).enumerate() {
                for (q, out) in out.into_iter().enumerate() {
                    let c = c.add(r * c_stride + 4 * q);
                    vst1q_f32(c, vfmaq_n_f32(vld1q_f32(c), out, *step));
                }
            }
        }
    }
}

/// The same in plain words, which the tests hold the others against.
#[cfg(test)]
pub mod portable {
    use super::*;

    pub const KERNELS: GemmQ8 = GemmQ8 {
        split,
        pack,
        multiply,
    };

    unsafe fn split(x: *const f32, n: usize, out: *mut i8) -> f32 {
        // SAFETY: the caller guarantees `n` floats and twice as many bytes.
        let (x, out) = unsafe {
            (
                std::slice::from_raw_parts(x, n),
                std::slice::from_raw_parts_mut(out, 2 * n),
            )
        };
        let larger = |most: f32, x: &f32| if x.is_nan() { *x } else { most.max(x.abs()) };
        let most = x.iter().fold(0.0, larger);
        let to_steps = match most > NOTHING && most.is_finite() {
            true => LARGEST / most,
            false => 0.0,
        };
        for (x, out) in x.chunks_exact(BLOCK).zip(out.chunks_exact_mut(2 * BLOCK)) {
            for (at, x) in x.iter().enumerate() {
                let whole = (f64::from(*x) * f64::from(to_steps)).round_ties_even() as i32;
                let low = whole as i8;
                out[at] = ((whole - i32::from(low)) >> 8) as i8;
                out[BLOCK + at] = low;
            }
        }
        most / LARGEST
    }

    unsafe fn pack(rows: [*const u8; GROUP], blocks: usize, panel: *mut Q8Block, group: usize) {
        for (at, row) in rows.into_iter().enumerate() {
            // SAFETY: the caller guarantees as many blocks in the row and in the panel.
            let (row, panel) = unsafe {
                (
                    std::slice::from_raw_parts(row, blocks * BLOCK_BYTES),
                    std::slice::from_raw_parts_mut(panel, blocks),
                )
            };
            for (from, to) in row.chunks_exact(BLOCK_BYTES).zip(panel) {
                to.scales[GROUP * group + at] = f16_to_f32(u16::from_le_bytes([from[0], from[1]]));
                for (k, weight) in from[2..].iter().enumerate() {
                    to.weights[k / 16][group][k % 16 / 4][at][k % 4] = *weight as i8;
                }
            }
        }
    }

    unsafe fn multiply(
        x: *const i8,
        x_stride: usize,
        steps: &[f32],
        panel: *const Q8Block,
        blocks: usize,
        c: *mut f32,
        c_stride: usize,
    ) {
        for (r, step) in steps.iter().enumerate() {
            // SAFETY: the caller guarantees all of these.
            let (x, panel, c) = unsafe {
                (
                    std::slice::from_raw_parts(x.add(r * x_stride), 2 * BLOCK * blocks),
                    std::slice::from_raw_parts(panel, blocks),
                    std::slice::from_raw_parts_mut(c.add(r * c_stride), GEMM_COLS),
                )
            };
            for (output, c) in c.iter_mut().enumerate() {
                let (group, at) = (output / GROUP, output % GROUP);
                let mut sum = 0.0f32;
                for (block, x) in panel.iter().zip(x.chunks_exact(2 * BLOCK)) {
                    let mut whole = 0;
                    for k in 0..BLOCK {
                        let x = 256 * i32::from(x[k]) + i32::from(x[BLOCK + k]);
                        let weight = block.weights[k / 16][group][k % 16 / 4][at][k % 4];
                        whole += x * i32::from(weight);
                    }
                    sum = (whole as f32).mul_add(block.scales[output], sum);
                }
                *c = sum.mul_add(*step, *c);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::available;
    use super::*;
    use crate::tensor::TensorType;
    use crate::tensor::f16::f32_to_f16;
    use crate::testing::Rng;

    /// Rows whose numbers are of very different sizes, as in an encoder.
    fn row(rng: &mut Rng, n: usize) -> Vec<f32> {
        let mut x = rng.floats(n, -1.0, 1.0);
        for (at, x) in x.iter_mut().enumerate() {
            *x *= [1.0, 0.01, 30.0, 1.0][at % 4];
        }
        x
    }

    /// A row of a matrix in `Q8_0` with any weights, also -128, and a scale in each block.
    fn matrix_row(rng: &mut Rng, blocks: usize) -> Vec<u8> {
        let mut row: Vec<u8> = (0..blocks * BLOCK_BYTES)
            .map(|_| rng.next() as u8)
            .collect();
        for block in row.chunks_mut(BLOCK_BYTES) {
            let scale = f32_to_f16(rng.range(0.001, 0.02));
            block[..2].copy_from_slice(&scale.to_le_bytes());
        }
        row
    }

    #[test]
    fn numbers_are_split_into_bytes() {
        let mut rng = Rng(71);
        for kernels in available() {
            let Some(gemm) = kernels.gemm_q8 else {
                continue;
            };
            for n in [32, 64, 256] {
                let mut x = row(&mut rng, n);
                // The largest one, and what lies between two bytes.
                x[5] = -40.0;
                x[6] = 40.0;
                x[7] = 40.0 / LARGEST * 127.5;
                let (mut out, mut other) = (vec![1; 2 * n], vec![2; 2 * n]);
                let step = gemm.split(&x, &mut out);
                assert_eq!(step, 40.0 / LARGEST);
                for (at, x) in x.iter().enumerate() {
                    let place = at / BLOCK * BLOCK + at;
                    let (high, low) = (i32::from(out[place]), i32::from(out[place + BLOCK]));
                    let off = f64::from(256 * high + low) * f64::from(step) - f64::from(*x);
                    assert!(off.abs() <= 0.501 * f64::from(step), "{x}: {high} {low}");
                }
                assert_eq!(portable::KERNELS.split(&x, &mut other), step);
                assert_eq!(out, other, "{}", kernels.name);
            }
        }
    }

    #[test]
    fn products_match_the_definition() {
        let mut rng = Rng(72);
        for kernels in available() {
            let Some(gemm) = kernels.gemm_q8 else {
                continue;
            };
            for blocks in [1, 2, 5, 8] {
                for rows in 1..=SPLIT_ROWS {
                    let n = blocks * BLOCK;
                    let matrix: Vec<Vec<u8>> = (0..GEMM_COLS)
                        .map(|_| matrix_row(&mut rng, blocks))
                        .collect();
                    let mut panel = vec![Q8Block::EMPTY; blocks];
                    for (group, rows) in matrix.chunks_exact(GROUP).enumerate() {
                        let rows = std::array::from_fn(|at| &rows[at][..]);
                        let mut same = panel.clone();
                        gemm.pack(rows, &mut panel, group);
                        portable::KERNELS.pack(rows, &mut same, group);
                        assert!(same == panel, "{} packs in another way", kernels.name);
                    }
                    let floats = |row: &Vec<u8>| {
                        let mut floats = vec![0.0; n];
                        kernels.floats(TensorType::Q8_0, row, &mut floats);
                        floats
                    };
                    let matrix: Vec<Vec<f32>> = matrix.iter().map(floats).collect();
                    let (x_stride, c_stride) = (2 * n + 6, GEMM_COLS + 3);
                    let x: Vec<Vec<f32>> = (0..rows).map(|_| row(&mut rng, n)).collect();
                    let mut split = vec![0; rows * x_stride];
                    let steps: Vec<f32> = x
                        .iter()
                        .zip(split.chunks_mut(x_stride))
                        .map(|(x, split)| gemm.split(x, &mut split[..2 * n]))
                        .collect();
                    let start = rng.floats(rows * c_stride, -1.0, 1.0);
                    let (mut c, mut other) = (start.clone(), start.clone());
                    gemm.multiply(&split, x_stride, &steps, &panel, &mut c, c_stride);
                    for (r, x) in x.iter().enumerate() {
                        let row = r * c_stride;
                        for (o, weights) in matrix.iter().enumerate() {
                            let pairs = || {
                                let pairs = x.iter().zip(weights);
                                pairs.map(|(x, w)| (f64::from(*x), f64::from(*w)))
                            };
                            let exact: f64 = pairs().map(|(x, w)| x * w).sum();
                            // Half a step of each input, and the rounding of floats.
                            let size: f64 = pairs().map(|(x, w)| (x * w).abs()).sum();
                            let lost: f64 = pairs().map(|(_, w)| w.abs()).sum();
                            let most = 0.501 * f64::from(steps[r]) * lost + 1e-6 * (size + 1.0);
                            let added = f64::from(c[row + o]) - f64::from(start[row + o]);
                            let off = (added - exact).abs();
                            assert!(off <= most, "{} {off} {most}", kernels.name);
                        }
                        let past = row + GEMM_COLS..row + c_stride;
                        assert_eq!(c[past.clone()], start[past], "wrote past the outputs");
                    }
                    let portable = portable::KERNELS;
                    portable.multiply(&split, x_stride, &steps, &panel, &mut other, c_stride);
                    assert_eq!(c, other, "{} {blocks} {rows}", kernels.name);
                }
            }
        }
    }

    /// A row with something in it that is no number has no output that is one, and a row
    /// of zeros adds nothing.
    #[test]
    fn what_is_no_number_stays_so() {
        for kernels in available() {
            let Some(gemm) = kernels.gemm_q8 else {
                continue;
            };
            let mut panel = [Q8Block::EMPTY];
            let mut row = [1u8; BLOCK_BYTES];
            row[..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
            (0..4).for_each(|group| gemm.pack([&row; GROUP], &mut panel, group));
            for (value, is_number) in [(f32::NAN, false), (f32::INFINITY, false), (0.0, true)] {
                let mut x = [0.0; 32];
                x[9] = value;
                let mut split = [0; 64];
                let step = gemm.split(&x, &mut split);
                let mut c = [0.5; GEMM_COLS];
                gemm.multiply(&split, 64, &[step], &panel, &mut c, GEMM_COLS);
                assert!(
                    c.iter().all(|c| c.is_finite() == is_number),
                    "{value} {c:?}"
                );
                assert!(!is_number || c == [0.5; GEMM_COLS]);
            }
        }
    }
}
