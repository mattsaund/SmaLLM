//! Weights in device memory.

use std::ops::Range;
use std::thread;

use crate::error::Result;
use crate::gguf::Mapping;
use crate::gpu::Backend;
use crate::gpu::pack::{Format, pack_row};
use crate::gpu::program::{Place, Span};
use crate::model::weights::Linear;
use crate::tensor::quant::DecodedRow;

/// Every tensor starts at a multiple of this, which covers what devices ask
/// of the buffers of shaders.
const ALIGNMENT: u64 = 256;

/// The most bytes of one block of weights. Memory is easier to find in
/// pieces.
const BLOCK: u64 = 1 << 30;

/// Rows that shaders read past the end of a matrix. They compute a few rows
/// at a time, and what the ones past the end give is not used.
const PADDING_ROWS: u64 = 8;

/// A matrix in device memory.
#[derive(Clone, Debug)]
pub struct DeviceMatrix {
    pub span: Span,
    pub format: Format,
    pub rows: usize,
    pub cols: usize,
    row_bytes: usize,
    /// Whether it is in the file's own layout.
    native: bool,
    pub bias: Option<Span>,
}

impl DeviceMatrix {
    /// Some of its rows as a matrix of their own.
    pub fn part(&self, rows: Range<usize>) -> DeviceMatrix {
        let row_bytes = self.row_bytes as u64;
        let start = rows.start as u64 * row_bytes;
        DeviceMatrix {
            span: self.span.slice(start, rows.len() as u64 * row_bytes),
            rows: rows.len(),
            bias: self.bias.map(|bias| bias.floats(rows.start, rows.len())),
            ..self.clone()
        }
    }
}

impl DeviceMatrix {
    /// From one row to the next, as shaders count it: in bytes of the file's
    /// layout, or in quads.
    pub fn stride(&self) -> usize {
        match self.native {
            true => self.row_bytes,
            false => self.row_bytes / 16,
        }
    }
}

/// Something to load: its number is where it ends up in the list.
enum Item {
    Matrix(Linear),
    Floats(Vec<f32>),
}

/// What is to be loaded.
#[derive(Default)]
pub struct Loader {
    items: Vec<Item>,
}

/// A loaded vector or matrix, by its number.
#[derive(Clone, Copy, Debug)]
pub struct Loaded(usize);

/// Where everything that was loaded is.
pub struct Weights {
    blocks: Vec<Span>,
    spans: Vec<Span>,
    matrices: Vec<Option<DeviceMatrix>>,
}

/// Bytes of a row as a device reads it: in the file's own layout, if the
/// device reads that, or packed.
fn row_bytes(linear: &Linear, native: bool) -> usize {
    let format = Format::of(linear.matrix.ty);
    match native && format != Format::Wide {
        true => linear.matrix.row_bytes,
        false => 16 * format.row_quads(linear.matrix.cols),
    }
}

impl Loader {
    /// Adds a linear map: its matrix, and its bias when it has one.
    pub fn matrix(&mut self, linear: &Linear) -> Loaded {
        self.items.push(Item::Matrix(linear.clone()));
        let number = self.items.len() - 1;
        // The bias is the next item, so that it is found from the matrix.
        if let Some(bias) = &linear.bias {
            self.items.push(Item::Floats(bias.clone()));
        }
        Loaded(number)
    }

    /// Adds a vector. Shaders read whole groups of 32.
    pub fn floats(&mut self, values: &[f32]) -> Loaded {
        self.items.push(Item::Floats(values.to_vec()));
        Loaded(self.items.len() - 1)
    }

    /// Bytes of each item, and of what shaders read past its end.
    fn bytes(item: &Item, native: bool) -> (u64, u64) {
        match item {
            Item::Matrix(linear) => {
                let row = row_bytes(linear, native) as u64;
                (row * linear.rows as u64, row * PADDING_ROWS)
            }
            Item::Floats(values) => (4 * values.len().next_multiple_of(32) as u64, 0),
        }
    }

    /// Where the device reads the items that stay in the file.
    fn in_file(&self, device: &mut dyn Backend, map: &Mapping) -> Vec<Option<Span>> {
        let span = |item: &Item| match item {
            Item::Matrix(linear) if Format::of(linear.matrix.ty) != Format::Wide => {
                let matrix = &linear.matrix;
                let start = matrix.offset + linear.first_row * matrix.row_bytes;
                device.file_span(map, start, linear.rows * matrix.row_bytes)
            }
            _ => None,
        };
        self.items.iter().map(span).collect()
    }

    /// Where each item goes: which block, and where in it. Then the bytes of
    /// each block. Those that stay in the file take nothing.
    fn places(
        &self,
        limit: u64,
        native: bool,
        in_file: &[Option<Span>],
    ) -> (Vec<(usize, u64)>, Vec<u64>) {
        let limit = limit.min(BLOCK);
        let mut places = Vec::with_capacity(self.items.len());
        let mut blocks: Vec<u64> = Vec::new();
        // The end of what the items of the last block use, and what is read
        // past it.
        let (mut end, mut padding) = (0u64, 0u64);
        for (number, item) in self.items.iter().enumerate() {
            let (bytes, past) = match in_file.get(number) {
                Some(Some(_)) => (0, 0),
                _ => Loader::bytes(item, native),
            };
            let start = end.next_multiple_of(ALIGNMENT);
            if blocks.is_empty() || (start > 0 && start + bytes + past > limit) {
                blocks.push(0);
                (end, padding) = (0, 0);
            }
            let start = end.next_multiple_of(ALIGNMENT);
            places.push((blocks.len() - 1, start));
            end = start + bytes;
            padding = padding.max(end + past);
            let last = blocks.len() - 1;
            blocks[last] = blocks[last].max(padding).max(end);
        }
        (places, blocks)
    }

    /// Bytes that all of it takes.
    pub fn total(&self, limit: u64) -> u64 {
        self.places(limit, false, &[]).1.iter().sum()
    }

    /// Loads everything.
    pub fn load(self, device: &mut dyn Backend, map: &Mapping) -> Result<Weights> {
        let native = device.reads_files();
        let in_file = self.in_file(device, map);
        let (places, sizes) = self.places(device.max_allocation(), native, &in_file);
        let mut weights = Weights {
            blocks: Vec::with_capacity(sizes.len()),
            spans: Vec::with_capacity(self.items.len()),
            matrices: Vec::with_capacity(self.items.len()),
        };
        for size in sizes {
            match device.allocate(size, Place::Device) {
                Ok(block) => weights.blocks.push(block),
                Err(error) => {
                    weights.free(device);
                    return Err(error);
                }
            }
        }
        for ((item, (block, start)), in_file) in self.items.iter().zip(places).zip(&in_file) {
            let (bytes, _) = Loader::bytes(item, native);
            let span = match in_file {
                Some(span) => *span,
                None => weights.blocks[block].slice(start, bytes),
            };
            weights.spans.push(span);
            weights.matrices.push(match item {
                Item::Matrix(linear) => {
                    let format = Format::of(linear.matrix.ty);
                    let own = native && format != Format::Wide;
                    if in_file.is_none() {
                        match own {
                            true => copy(device, map, linear, &span)?,
                            false => upload(device, map, linear, &span)?,
                        }
                    }
                    Some(DeviceMatrix {
                        span,
                        format,
                        rows: linear.rows,
                        cols: linear.matrix.cols,
                        row_bytes: row_bytes(linear, native),
                        native: own,
                        bias: None,
                    })
                }
                Item::Floats(values) => {
                    let mut data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                    data.resize(bytes as usize, 0);
                    device.write(&span, &data)?;
                    None
                }
            });
        }
        device.end_writes();
        // A bias follows its matrix in the list.
        for (number, item) in self.items.iter().enumerate() {
            if let Item::Matrix(Linear { bias: Some(_), .. }) = item {
                let bias = weights.spans[number + 1];
                if let Some(matrix) = &mut weights.matrices[number] {
                    matrix.bias = Some(bias);
                }
            }
        }
        Ok(weights)
    }
}

impl Weights {
    pub fn span(&self, loaded: Loaded) -> Span {
        self.spans[loaded.0]
    }

    pub fn matrix(&self, loaded: Loaded) -> &DeviceMatrix {
        self.matrices[loaded.0].as_ref().expect("a matrix")
    }

    /// Bytes of device memory.
    pub fn bytes(&self) -> u64 {
        self.blocks.iter().map(|block| block.bytes).sum()
    }

    pub fn free(&mut self, device: &mut dyn Backend) {
        for block in self.blocks.drain(..) {
            device.free(block);
        }
    }
}

/// Writes a matrix to device memory as it is in the file.
fn copy(device: &mut dyn Backend, map: &Mapping, linear: &Linear, span: &Span) -> Result<()> {
    let matrix = &linear.matrix;
    let start = matrix.offset + linear.first_row * matrix.row_bytes;
    let bytes = &map.as_slice()[start..start + linear.rows * matrix.row_bytes];
    device.write(span, bytes)
}

/// Packs the rows of a matrix and writes them to device memory, a few
/// megabytes at a time.
fn upload(device: &mut dyn Backend, map: &Mapping, linear: &Linear, span: &Span) -> Result<()> {
    const AT_ONCE: usize = 8 << 20;
    let matrix = &linear.matrix;
    let words = 4 * Format::of(matrix.ty).row_quads(matrix.cols);
    let rows_at_once = (AT_ONCE / (4 * words)).max(1);
    let threads = thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8);
    let mut packed: Vec<u32> = Vec::new();
    let mut first = 0;
    while first < linear.rows {
        let rows = first..(first + rows_at_once).min(linear.rows);
        packed.resize(rows.len() * words, 0);
        pack(map, linear, rows.clone(), &mut packed, threads);
        let bytes: Vec<u8> = packed.iter().flat_map(|word| word.to_le_bytes()).collect();
        let at = 4 * (first * words) as u64;
        device.write(&span.slice(at, bytes.len() as u64), &bytes)?;
        first = rows.end;
    }
    Ok(())
}

/// Packs `rows` of a linear map into `out`, on a few threads.
fn pack(map: &Mapping, linear: &Linear, rows: Range<usize>, out: &mut [u32], threads: usize) {
    let matrix = &linear.matrix;
    let words = out.len() / rows.len();
    let share = rows.len().div_ceil(threads);
    thread::scope(|scope| {
        for (index, out) in out.chunks_mut(share * words).enumerate() {
            let first = rows.start + index * share;
            scope.spawn(move || {
                let mut decoded = DecodedRow::default();
                for (row, out) in out.chunks_exact_mut(words).enumerate() {
                    let row = linear.first_row + first + row;
                    let start = matrix.offset + row * matrix.row_bytes;
                    let bytes = &map.as_slice()[start..start + matrix.row_bytes];
                    pack_row(matrix.ty, matrix.cols, bytes, &mut decoded, out);
                }
            });
        }
    });
}
