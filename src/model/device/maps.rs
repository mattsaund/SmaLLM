//! Single maps of an encoder on a GPU: those around its blocks, such as the ones
//! that turn the rows of an image into rows of the language model, and those of
//! blocks that only the CPU knows.
//!
//! The rows go to the GPU and back for every product, as half floats in the
//! tiles that matrix units read and write. The CPU turns them into tiles while
//! it copies them, so a program has the products and nothing else. The way there
//! and back takes as long as the CPU needs for a small product, so only large
//! ones go ([`Projector::multiply_on_card`](crate::media::Projector)).

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::cache::{SharedDevice, lock};
use super::fresh;
use super::load::{DeviceMatrix, Loaded, Loader, Weights};
use super::plan::{BLOCK, budget};
use super::record::{Units, padded, tiles};
use crate::error::{Error, Result};
use crate::gguf::Mapping;
use crate::gpu::program::{Place, Program, Span};
use crate::gpu::{self, DeviceChoice, DeviceInfo, Feature};
use crate::kernels::Kernels;
use crate::model::matmul::SharedOutput;
use crate::model::weights::Linear;
use crate::threads::ThreadPool;

/// Rows of a tile, and its columns (`tiles.glsl`).
pub(super) const TILE: usize = 16;

/// The exponent of a half float. It is all ones in what is no number.
const EXPONENT: u16 = 0x7C00;

thread_local! {
    /// A row as half floats, and a row of tiles. Kept for the next product.
    static HALVES: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
}

/// The devices that the parts of an encoder run on. Each is opened once.
#[derive(Default)]
pub(crate) struct Opened(Vec<(DeviceInfo, SharedDevice)>);

impl Opened {
    /// The device `info`, which is opened if it was not.
    pub(super) fn device(&mut self, info: &DeviceInfo) -> Result<SharedDevice> {
        let same = |other: &DeviceInfo| (other.backend, other.index) == (info.backend, info.index);
        if let Some((_, device)) = self.0.iter().find(|(other, _)| same(other)) {
            return Ok(Arc::clone(device));
        }
        let device: SharedDevice = Arc::new(Mutex::new(gpu::open(info)?));
        self.0.push((info.clone(), Arc::clone(&device)));
        Ok(device)
    }
}

/// The devices of `choice` that can run parts of an encoder, the best one first.
pub(super) fn able(choice: &DeviceChoice) -> Vec<DeviceInfo> {
    let mut devices = match choice {
        _ if !gpu::SUPPORTED => Vec::new(),
        DeviceChoice::Cpu => Vec::new(),
        DeviceChoice::Auto => gpu::cards(),
        DeviceChoice::Devices(chosen) => fresh(chosen),
    };
    devices.retain(|info| gpu::has(info, Feature::Encoders));
    devices
}

/// A map, and what tells it from the others.
struct Kept {
    /// The mapping that it is in, its first byte there, and how many rows it has.
    place: (usize, usize, usize),
    bias: Option<Vec<f32>>,
    /// Its weights. None where there was no room for them.
    there: Option<(Weights, Loaded)>,
}

/// Maps of an encoder on a device, which are loaded when they are needed first.
pub(crate) struct DeviceMaps {
    device: SharedDevice,
    info: DeviceInfo,
    units: Units,
    maps: Vec<Kept>,
    /// Where the CPU writes the rows, where the shaders read them and write
    /// theirs, and where the CPU reads those. The first two are the same memory if
    /// the CPU can write to the device's.
    upload: Span,
    x: Span,
    y: Span,
    back: Span,
    /// Bytes that have to stay free on the device.
    spare: u64,
}

impl DeviceMaps {
    /// Maps on the first device that can take them, which is opened if nothing
    /// runs there yet. `None` where no device has matrix units: without them it is
    /// hardly faster than the CPU.
    pub fn open(
        opened: &mut Opened,
        (choice, spare): &(DeviceChoice, u64),
    ) -> Result<Option<DeviceMaps>> {
        let first = match opened.0.first() {
            Some((info, _)) => Some(info.clone()),
            None => able(choice).into_iter().next(),
        };
        let Some(info) = first else {
            return Ok(None);
        };
        let device = opened.device(&info)?;
        let units = {
            let device = lock(&device);
            if !device.multiplies_matrices() {
                return Ok(None);
            }
            Units {
                subgroup: device.subgroup(),
                at_once: device.at_once(),
                most_across: device.most_across(),
                cores: device.cores(),
                precise: true,
            }
        };
        Ok(Some(DeviceMaps {
            device,
            info,
            units,
            maps: Vec::new(),
            upload: Span::default(),
            x: Span::default(),
            y: Span::default(),
            back: Span::default(),
            spare: *spare,
        }))
    }

    /// Multiplies the rows of `x`, `cols` wide, by each map of `targets`, whose
    /// weights are in `map`.
    ///
    /// Returns `false` where the CPU has to do it, as there is no room for a map or
    /// a number is too large for a half float. What is in the targets is of no use
    /// then.
    pub fn multiply(
        &mut self,
        map: &Mapping,
        (pool, kernels): (&ThreadPool, &Kernels),
        (x, cols): (&[f32], usize),
        targets: &mut [(&Linear, &mut [f32])],
    ) -> Result<bool> {
        let count = x.len() / cols;
        let mut maps = Vec::with_capacity(targets.len());
        for (linear, _) in targets.iter() {
            let number = self.load(map, linear)?;
            if self.maps[number].there.is_none() {
                return Ok(false);
            }
            maps.push(number);
        }
        let inputs = tiles(count, padded(cols));
        let size = |linear: &Linear| tiles(count, padded(linear.rows));
        let outputs = targets.iter().map(|(linear, _)| size(linear)).sum();
        self.reserve(inputs, outputs)?;
        let upload = lock(&self.device).mapped(&self.upload).cast::<u16>();
        if !write_tiles((pool, kernels), (x, cols), SharedHalves(upload)) {
            return Ok(false);
        }

        let mut program = Program::new();
        if self.upload != self.x {
            program.copy(self.upload.floats(0, inputs), self.x);
        }
        let mut start = 0;
        for (&number, (linear, _)) in maps.iter().zip(targets.iter()) {
            let y = self.y.floats(start, size(linear));
            let (x, stride) = (self.x.floats(0, inputs), padded(linear.rows));
            let matrix = self.maps[number].matrix();
            let how = (1, targets.len());
            self.units
                .multiply(&mut program, matrix, (x, y), (count, stride), how);
            start += size(linear);
        }
        program.copy_out(self.y.floats(0, outputs), self.back);
        let back = {
            let mut device = lock(&self.device);
            device.run(&program)?;
            device.mapped(&self.back).cast::<u16>()
        };

        let mut start = 0;
        for (linear, out) in targets.iter_mut() {
            // SAFETY: each target has a part of its own of what was copied there.
            let from = SharedHalves(unsafe { back.add(2 * start) });
            if !read_tiles((pool, kernels), from, (out, linear.rows)) {
                return Ok(false);
            }
            start += size(linear);
        }
        Ok(true)
    }

    /// The number of a map, which is loaded if it was not and has room.
    fn load(&mut self, map: &Mapping, linear: &Linear) -> Result<usize> {
        let first = linear.matrix.offset + linear.first_row * linear.matrix.row_bytes;
        let place = (map.number(), first, linear.rows);
        let same = |kept: &Kept| kept.place == place && kept.bias == linear.bias;
        if let Some(number) = self.maps.iter().position(same) {
            return Ok(number);
        }
        let mut loader = Loader::default();
        let loaded = loader.matrix(linear);
        let there = match self.has_room(loader.total(BLOCK, self.info.backend == "Metal")) {
            true => Some((loader.load(&mut **lock(&self.device), map)?, loaded)),
            false => None,
        };
        self.maps.push(Kept {
            place,
            bias: linear.bias.clone(),
            there,
        });
        Ok(self.maps.len() - 1)
    }

    /// The maps that are there.
    #[cfg(test)]
    pub fn count(&self) -> usize {
        self.maps.iter().filter(|kept| kept.there.is_some()).count()
    }

    /// Whether the device has so many bytes to spare.
    fn has_room(&self, bytes: u64) -> bool {
        let now = fresh(std::slice::from_ref(&self.info));
        let free = now.first().map_or(0, budget);
        bytes + self.spare <= free
    }

    /// Makes room for tiles of so many floats, read and written.
    fn reserve(&mut self, inputs: usize, outputs: usize) -> Result<()> {
        // A little more than is asked for, as images differ a little.
        let bytes = |floats: usize| (4 * floats as u64).next_multiple_of(1 << 20);
        let (inputs, outputs) = (bytes(inputs), bytes(outputs));
        if self.x.bytes >= inputs && self.y.bytes >= outputs {
            return Ok(());
        }
        let inputs = inputs.max(self.x.bytes);
        let outputs = outputs.max(self.y.bytes);
        self.free_buffers();
        if !self.has_room(2 * inputs + outputs) {
            return Err(Error::unsupported("rows of an encoder on a full GPU"));
        }
        let mut device = lock(&self.device);
        self.upload = device.allocate(inputs, Place::Upload)?;
        self.x = match device.upload_is_local() {
            true => self.upload,
            false => device.allocate(inputs, Place::Device)?,
        };
        if device.unified() {
            self.y = device.allocate(outputs, Place::Readback)?;
            self.back = self.y;
            return Ok(());
        }
        self.y = device.allocate(outputs, Place::Device)?;
        self.back = device.allocate(outputs, Place::Readback)?;
        Ok(())
    }

    /// Frees the memory of the rows.
    fn free_buffers(&mut self) {
        let mut device = lock(&self.device);
        let mut spans = vec![self.upload, self.y];
        if self.x != self.upload {
            spans.push(self.x);
        }
        if self.back != self.y {
            spans.push(self.back);
        }
        for span in spans.into_iter().filter(|span| span.bytes > 0) {
            device.free(span);
        }
        [self.upload, self.x, self.y, self.back] = [Span::default(); 4];
    }
}

impl Drop for DeviceMaps {
    fn drop(&mut self) {
        self.free_buffers();
        let mut device = lock(&self.device);
        for (weights, _) in self.maps.iter_mut().filter_map(|kept| kept.there.as_mut()) {
            weights.free(&mut **device);
        }
    }
}

impl Kept {
    /// The matrix of a map that is there.
    fn matrix(&self) -> &DeviceMatrix {
        let (weights, loaded) = self.there.as_ref().expect("a map that was loaded");
        weights.matrix(*loaded)
    }
}

/// Half floats that the threads of a loop share, each with tiles of its own.
#[derive(Clone, Copy)]
pub(super) struct SharedHalves(pub *mut u16);

// SAFETY: every unit of work has tiles of its own.
unsafe impl Sync for SharedHalves {}

impl SharedHalves {
    /// Where row of tiles `band` starts, for rows `stride` wide.
    ///
    /// # Safety
    ///
    /// The tiles have to be there.
    unsafe fn band(&self, band: usize, stride: usize) -> *mut u16 {
        // SAFETY: guaranteed by the caller.
        unsafe { self.0.add(band * TILE * stride) }
    }
}

/// Whether a half float among `halves` is none, as it was too large.
fn overflows(halves: &[u16]) -> bool {
    let most = halves
        .iter()
        .fold(0, |most, half| (half & EXPONENT).max(most));
    most == EXPONENT
}

/// Writes the rows of `x`, `cols` wide, as tiles of half floats to `to`, padded
/// with zeros. `false` where a number is too large for them.
fn write_tiles(
    (pool, kernels): (&ThreadPool, &Kernels),
    (x, cols): (&[f32], usize),
    to: SharedHalves,
) -> bool {
    let (width, fits) = (padded(cols), AtomicBool::new(true));
    let band = TILE * cols;
    pool.run(x.len().div_ceil(band), &|index| {
        let rows = &x[index * band..((index + 1) * band).min(x.len())];
        HALVES.with_borrow_mut(|halves| {
            // Zeros where the last rows of tiles have none.
            halves.clear();
            halves.resize((TILE + 1) * width, 0);
            let (row, tiles) = halves.split_at_mut(width);
            for (line, x) in rows.chunks_exact(cols).enumerate() {
                kernels.to_half(x, row);
                if overflows(&row[..cols]) {
                    fits.store(false, Ordering::Relaxed);
                }
                let places = tiles.chunks_exact_mut(TILE * TILE);
                for (piece, tile) in row.chunks_exact(TILE).zip(places) {
                    tile[TILE * line..][..TILE].copy_from_slice(piece);
                }
            }
            // The device's memory is written in order, which is how the
            // processor is fast at it.
            // SAFETY: the buffer has room for every row of tiles, and this one is
            // written here alone.
            unsafe {
                let to = to.band(index, width);
                std::ptr::copy_nonoverlapping(tiles.as_ptr(), to, tiles.len());
            }
        });
    });
    fits.into_inner()
}

/// Reads rows of `outputs` products from tiles of half floats, which are 16 times
/// smaller. `false` where a number was too large for them.
pub(super) fn read_tiles(
    (pool, kernels): (&ThreadPool, &Kernels),
    from: SharedHalves,
    (out, outputs): (&mut [f32], usize),
) -> bool {
    let (stride, fits) = (padded(outputs), AtomicBool::new(true));
    let band = TILE * outputs;
    let (len, out) = (out.len(), SharedOutput(out.as_mut_ptr()));
    pool.run(len.div_ceil(band), &|index| {
        let start = index * band;
        // SAFETY: each unit writes rows of its own.
        let rows = unsafe { out.slice(start, band.min(len - start)) };
        // SAFETY: the device wrote tiles for every row, and is done.
        let tiles = unsafe {
            let from = from.band(index, stride);
            std::slice::from_raw_parts(from.cast_const(), TILE * stride)
        };
        HALVES.with_borrow_mut(|row| {
            row.resize(row.len().max(stride), 0);
            let row = &mut row[..stride];
            for (line, out) in rows.chunks_exact_mut(outputs).enumerate() {
                let places = tiles.chunks_exact(TILE * TILE);
                for (piece, tile) in row.chunks_exact_mut(TILE).zip(places) {
                    piece.copy_from_slice(&tile[TILE * line..][..TILE]);
                }
                if overflows(&row[..outputs]) {
                    fits.store(false, Ordering::Relaxed);
                }
                kernels.widen_half(row, out);
                out.iter_mut().for_each(|value| *value *= 16.0);
            }
        });
    });
    fits.into_inner()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels;
    use crate::testing::Rng;

    /// Rows go into tiles and come back, whatever their width and number, and
    /// one that is too large for half floats is noticed.
    #[test]
    fn rows_survive_their_tiles() {
        let pool = ThreadPool::new(3);
        let with = (&pool, kernels::best());
        for (count, width) in [(1, 1), (16, 32), (17, 33), (70, 100), (5, 576)] {
            // Numbers that half floats have.
            let mut rng = Rng((count * width) as u64);
            let whole = |x: f32| (x * 64.0).round() / 16.0;
            let mut x: Vec<f32> = rng
                .floats(count * width, -8.0, 8.0)
                .into_iter()
                .map(whole)
                .collect();
            let mut tiles = vec![0xFFFFu16; count.next_multiple_of(TILE) * padded(width)];
            let halves = SharedHalves(tiles.as_mut_ptr());
            assert!(write_tiles(with, (&x, width), halves));
            assert!(!tiles.contains(&0xFFFF), "{count} rows of {width}");
            let mut back = vec![0.0; x.len()];
            assert!(read_tiles(with, halves, (&mut back, width)));
            let larger: Vec<f32> = x.iter().map(|x| 16.0 * x).collect();
            assert!(back == larger, "{count} rows of {width}");

            x[count * width - 1] = 70_000.0;
            assert!(!write_tiles(with, (&x, width), halves));
            assert!(!read_tiles(with, halves, (&mut back, width)));
        }
    }
}
