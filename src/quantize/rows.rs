//! Packs the rows of a tensor on all cores, while those before them are written.

use std::io::Write;
use std::panic::resume_unwind;
use std::sync::Mutex;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};

use super::blocks::{self, Encoder};
use super::grids;
use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::pulse;
use crate::tensor::{TensorType, quant::dequantize_row};
use crate::threads::ThreadPool;

/// About how many weights are packed before they are written. Three times as many
/// are in memory at most.
pub(super) const AT_ONCE: usize = 1 << 21;

/// How many weights a thread packs before it takes others.
const FOR_ONE: usize = 1 << 14;

/// Where the weights of a model come from.
pub(crate) trait ReadRows: Sync {
    /// Reads a row of the tensor with the number `tensor`.
    fn read_row(&self, tensor: usize, row: usize, out: &mut [f32]);

    /// All bytes of a tensor as they are in a GGUF file, if they are at hand.
    fn bytes(&self, _tensor: usize) -> Option<&[u8]> {
        None
    }

    /// Reads a row as it is in a GGUF file, if its weights are packed already. Returns
    /// whether they are.
    fn read_packed(&self, _tensor: usize, _row: usize, _out: &mut [u8]) -> bool {
        false
    }
}

impl ReadRows for Gguf {
    fn read_row(&self, tensor: usize, row: usize, out: &mut [f32]) {
        let tensor = &self.tensors()[tensor];
        let row_bytes = tensor.size / tensor.rows().max(1);
        let from = tensor.offset + row * row_bytes;
        let bytes = &self.mapping().as_slice()[from..][..row_bytes];
        dequantize_row(tensor.ty.expect("the plan has checked it"), bytes, out);
    }

    fn bytes(&self, tensor: usize) -> Option<&[u8]> {
        let tensor = &self.tensors()[tensor];
        let size = super::size_of(tensor).ok()?;
        self.mapping().as_slice()[tensor.offset..].get(..size)
    }
}

/// The rows of a tensor, and what they become.
pub(crate) struct Rows<'a> {
    pub weights: &'a dyn ReadRows,
    /// The number of the tensor there.
    pub tensor: usize,
    /// The type that they get.
    pub ty: TensorType,
    pub cols: usize,
    pub rows: usize,
    /// How many rows each expert has, in a tensor that has several.
    pub of_expert: usize,
    /// How much each column matters, for each expert.
    pub importance: Option<&'a [f32]>,
    /// The type has all that the weights are, so nothing can go wrong.
    pub is_exact: bool,
}

/// The sum of the squares of some weights, and that of what is wrong with them.
type Squares = (f64, f64);

impl Rows<'_> {
    /// Writes them to `out`. Returns how far they are from what they were: the root of
    /// the mean square, against that of the weights.
    pub fn write(&self, pool: &ThreadPool, out: &mut dyn Write) -> Result<f32> {
        if self.cols == 0 {
            return Ok(0.0);
        }
        // Those that are packed go to this thread, which writes them while others
        // are packed. Then their memory goes back.
        let (full, to_write) = mpsc::sync_channel(1);
        let (written, empty) = mpsc::channel();
        for _ in 0..3 {
            let _ = written.send(Vec::new());
        }
        std::thread::scope(|scope| {
            let packs = scope.spawn(move || self.pack_all(pool, &empty, &full));
            // It stops by itself when nobody takes what it has.
            let wrote = write_all(out, to_write, &written);
            drop(written);
            // A panic there is a fault of this program, and goes on here.
            let packed = packs.join().unwrap_or_else(|panic| resume_unwind(panic));
            wrote?;
            packed
        })
    }

    /// Packs a part of the rows after the other into the memory that comes through
    /// `empty`.
    fn pack_all(
        &self,
        pool: &ThreadPool,
        empty: &Receiver<Vec<u8>>,
        full: &SyncSender<Vec<u8>>,
    ) -> Result<f32> {
        let (row_bytes, encode) = self
            .ty
            .row_bytes(self.cols)
            .zip(encoder(self.ty))
            .ok_or_else(|| Error::unsupported(format!("writing {}", self.ty.name())))?;
        let at_once = (AT_ONCE / self.cols.max(1)).max(1);
        let (mut all, mut wrong) = (0.0, 0.0);
        for first in (0..self.rows).step_by(at_once) {
            // They only end when nobody writes any more, which has its own error.
            let Ok(mut packed) = empty.recv() else {
                return Ok(0.0);
            };
            let rows = at_once.min(self.rows - first);
            packed.clear();
            packed.resize(rows * row_bytes, 0);
            let sums = self.pack(first, (row_bytes, encode), &mut packed, pool)?;
            (all, wrong) = (all + sums.0, wrong + sums.1);
            if full.send(packed).is_err() {
                return Ok(0.0);
            }
        }
        Ok(if all > 0.0 {
            (wrong / all).sqrt() as f32
        } else {
            0.0
        })
    }

    /// Packs the rows from `first` on, as many as there is memory for.
    fn pack(
        &self,
        first: usize,
        (row_bytes, encode): (usize, Encoder),
        packed: &mut [u8],
        pool: &ThreadPool,
    ) -> Result<Squares> {
        let together = FOR_ONE.div_ceil(self.cols);
        let parts = packed.len().div_ceil(together * row_bytes);
        let left = Mutex::new(packed.chunks_mut(together * row_bytes).enumerate());
        let sums = Mutex::new(vec![Ok((0.0, 0.0)); parts]);
        pool.run(parts, &|_| {
            let next = left.lock().ok().and_then(|mut left| left.next());
            let Some((part, packed)) = next else {
                return;
            };
            let sum = self.pack_some(first + part * together, (row_bytes, encode), packed);
            if let Ok(mut sums) = sums.lock() {
                sums[part] = sum;
            }
        });
        // In the order of the rows, so that the sum is the same every time.
        let sums = sums.into_inner().unwrap_or_default();
        sums.into_iter().try_fold((0.0, 0.0), |all, sum| {
            let sum = sum.map_err(Error::format)?;
            Ok((all.0 + sum.0, all.1 + sum.1))
        })
    }

    /// Packs a few rows in one thread.
    fn pack_some(
        &self,
        first: usize,
        (row_bytes, encode): (usize, Encoder),
        packed: &mut [u8],
    ) -> std::result::Result<Squares, &'static str> {
        let mut row = vec![0.0; self.cols];
        let mut again = vec![0.0; self.cols];
        let (mut all, mut wrong) = (0.0, 0.0);
        for (at, packed) in packed.chunks_exact_mut(row_bytes).enumerate() {
            let at = first + at;
            if self.is_exact && self.weights.read_packed(self.tensor, at, packed) {
                continue;
            }
            self.weights.read_row(self.tensor, at, &mut row);
            if self.is_exact {
                encode(&row, None, packed);
                continue;
            }
            if row.iter().any(|weight| !weight.is_finite()) {
                return Err("it has weights that are no numbers");
            }
            let expert = at / self.of_expert * self.cols;
            let importance = self.importance.map(|all| &all[expert..][..self.cols]);
            encode(&row, importance, packed);
            dequantize_row(self.ty, packed, &mut again);
            for (&weight, &rounded) in row.iter().zip(&again) {
                let apart = f64::from(weight) - f64::from(rounded);
                all += f64::from(weight) * f64::from(weight);
                wrong += apart * apart;
            }
            // A scale that is too large for 16 bits, for example.
            if !wrong.is_finite() {
                return Err("its weights are too large for the type that they are to get");
            }
        }
        Ok((all, wrong))
    }
}

/// Writes each part that comes, and sends its memory back.
fn write_all(out: &mut dyn Write, parts: Receiver<Vec<u8>>, back: &Sender<Vec<u8>>) -> Result<()> {
    for part in parts {
        out.write_all(&part)?;
        pulse::beat();
        let _ = back.send(part);
    }
    Ok(())
}

/// The function that packs rows of weights into blocks of `ty`. There is none for
/// PQ2_0, which only a fork of llama.cpp has.
pub(super) fn encoder(ty: TensorType) -> Option<Encoder> {
    Some(match ty {
        TensorType::F32 => blocks::f32,
        TensorType::F16 => blocks::f16,
        TensorType::BF16 => blocks::bf16,
        TensorType::F8E4M3 => blocks::f8_e4m3,
        TensorType::Q4_0 => blocks::q4_0,
        TensorType::Q4_1 => blocks::q4_1,
        TensorType::Q5_0 => blocks::q5_0,
        TensorType::Q5_1 => blocks::q5_1,
        TensorType::Q8_0 => blocks::q8_0,
        TensorType::Q2K => blocks::q2_k,
        TensorType::Q3K => blocks::q3_k,
        TensorType::Q4K => blocks::q4_k,
        TensorType::Q5K => blocks::q5_k,
        TensorType::Q6K => blocks::q6_k,
        TensorType::Iq4Nl => blocks::iq4_nl,
        TensorType::Iq4Xs => blocks::iq4_xs,
        TensorType::Iq3S => grids::iq3_s,
        TensorType::Iq3Xxs => grids::iq3_xxs,
        TensorType::Iq2S => grids::iq2_s,
        TensorType::Iq2Xs => grids::iq2_xs,
        TensorType::Iq2Xxs => grids::iq2_xxs,
        TensorType::Iq1M => grids::iq1_m,
        TensorType::Iq1S => grids::iq1_s,
        TensorType::Tq2_0 => blocks::tq2_0,
        TensorType::Tq1_0 => blocks::tq1_0,
        TensorType::Ptq1_0 => blocks::ptq1_0,
        TensorType::Mxfp4 => blocks::mxfp4,
        TensorType::Nvfp4 => blocks::nvfp4,
        TensorType::Q1_0 => blocks::q1_0,
        TensorType::Q2_0 => blocks::q2_0,
        TensorType::Pq2_0 => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoWeights;

    impl ReadRows for NoWeights {
        fn read_row(&self, _: usize, row: usize, _: &mut [f32]) {
            panic!("there is no row {row}");
        }
    }

    fn matrix(rows: usize, cols: usize) -> Rows<'static> {
        Rows {
            weights: &NoWeights,
            tensor: 0,
            ty: TensorType::Q8_0,
            cols,
            rows,
            of_expert: rows,
            importance: None,
            is_exact: false,
        }
    }

    #[test]
    fn a_matrix_without_weights_takes_no_bytes() {
        let pool = ThreadPool::new(2);
        for (rows, cols) in [(3, 0), (0, 32), (0, 0)] {
            let mut out = Vec::new();
            let matrix = matrix(rows, cols);
            assert_eq!(matrix.write(&pool, &mut out).unwrap(), 0.0);
            assert_eq!(out, []);
        }
    }

    /// Nobody else would hear of it.
    #[test]
    #[should_panic(expected = "there is no row")]
    fn a_panic_of_the_thread_that_packs_goes_on() {
        let _ = matrix(1, 32).write(&ThreadPool::new(1), &mut Vec::new());
    }
}
