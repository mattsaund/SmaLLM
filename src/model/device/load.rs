//! Weights in device memory.

use std::ops::Range;
use std::thread;

use super::adapters::Addition;
use crate::error::Result;
use crate::gguf::Mapping;
use crate::gpu::Backend;
use crate::gpu::pack::{Format, pack_row};
use crate::gpu::program::{Place, Span};
use crate::model::adapter::{Adapters, NarrowRows};
use crate::model::weights::{Linear, Matrix};
use crate::tensor::TensorType;
use crate::tensor::f16::f32_to_f16;
use crate::tensor::quant::DecodedRow;

/// Every tensor starts at a multiple of this, which covers what devices ask
/// of the buffers of shaders.
const ALIGNMENT: u64 = 256;

/// The most bytes of one block of weights. Memory is easier to find in
/// pieces.
const BLOCK: u64 = 1 << 30;

/// Bytes of a matrix that are packed and written at a time.
const AT_ONCE: usize = 8 << 20;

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
    /// Whether shaders count its rows in bytes, as Metal's do for every
    /// layout, or in quads, as Vulkan's do.
    in_bytes: bool,
    pub bias: Option<Span>,
    /// What LoRA adapters add to its products.
    pub additions: Vec<Addition>,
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
            additions: self
                .additions
                .iter()
                .map(|added| added.part(&rows))
                .collect(),
            ..self.clone()
        }
    }
}

impl DeviceMatrix {
    /// From one row to the next, as shaders count it: in bytes, or in quads.
    pub fn stride(&self) -> usize {
        match self.in_bytes {
            true => self.row_bytes,
            false => self.row_bytes / 16,
        }
    }
}

/// A row of zeros among those of an adapter's matrix.
const NO_ROW: usize = usize::MAX;

/// Something to load: its number is where it ends up in the list.
enum Item<'a> {
    /// A linear map, or the rows of it that are listed, in that order.
    Matrix(Linear, Option<Vec<usize>>),
    Floats(Vec<f32>),
    /// Every row of a matrix as floats, each padded to whole groups of 32.
    /// The rows are read from the file when they are loaded.
    Rows(Matrix),
    /// The matrices of some heads, each turned over, as one matrix of floats
    /// whose rows are whole groups of 32.
    Turned(Turned),
    /// A linear map whose columns are for the numbers of so many rows in turn. They
    /// are loaded as half floats, those of one row after those of another.
    Apart(Linear, usize),
    /// The rows that are listed of a matrix of a LoRA adapter, whose file is not the
    /// model's. [`NO_ROW`] stands for a row of zeros.
    Narrow(NarrowRows<'a>, Vec<usize>),
}

/// Matrices of `heads` heads that are loaded turned over: in the file, each
/// head's `rows` rows start `stride` rows after the last head's, from row
/// `offset` on.
#[derive(Clone, Copy)]
struct Turned {
    matrix: Matrix,
    heads: usize,
    rows: usize,
    stride: usize,
    offset: usize,
}

impl Turned {
    /// Bytes of a row of the matrix that is loaded: as many floats as a head
    /// has rows in the file.
    fn row_bytes(&self) -> usize {
        4 * self.rows
    }

    /// Its rows: a head's as many as its rows in the file are long.
    fn count(&self) -> usize {
        self.heads * self.matrix.cols
    }
}

/// Rows of a matrix that is loaded.
fn row_count(linear: &Linear, picked: &Option<Vec<usize>>) -> usize {
    picked.as_ref().map_or(linear.rows, Vec::len)
}

/// The row of the file that row `index` of a loaded matrix is.
fn file_row(linear: &Linear, picked: &Option<Vec<usize>>, index: usize) -> usize {
    linear.first_row + picked.as_ref().map_or(index, |picked| picked[index])
}

/// What is to be loaded.
#[derive(Default)]
pub struct Loader<'a> {
    items: Vec<Item<'a>>,
    /// The model's LoRA adapters, whose matrices are loaded beside those that they
    /// change.
    adapters: Option<&'a Adapters>,
    changes: Vec<Change>,
    /// Whether an adapter changes something that is loaded in a way which leaves
    /// adapters out.
    misses: bool,
}

/// What an adapter adds to a matrix: the number of that matrix and those of its own
/// two, the number of the adapter, and its factor at scale 1.
struct Change {
    of: usize,
    a: usize,
    b: usize,
    adapter: usize,
    gain: f32,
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

/// Whether a device that reads files (Metal) reads a matrix as the file has
/// it. It does for every format with a [`Format`] of its own, and widens the
/// others, 8-bit floats to 16 bits. Shaders read rows a slice of 32 weights at a time, so rows of
/// floats that end inside of a slice are packed, padded with zeros, as
/// Mamba 1's narrow time step projections are: the next row, or what comes
/// after the matrix in the file, could be infinities or not numbers.
fn as_in_file(linear: &Linear) -> bool {
    let format = Format::of(linear.matrix.ty);
    let floats = matches!(format, Format::F32 | Format::F16 | Format::Bf16);
    let own = format != Format::Wide && linear.matrix.ty != TensorType::F8E4M3;
    own && !(floats && linear.matrix.cols % 32 != 0)
}

/// Bytes of a row as a device reads it: in the file's own layout, if the
/// device reads that, or packed.
fn row_bytes(linear: &Linear, native: bool) -> usize {
    match native && as_in_file(linear) {
        true => linear.matrix.row_bytes,
        false => 16 * Format::of(linear.matrix.ty).row_quads(linear.matrix.cols),
    }
}

impl<'a> Loader<'a> {
    /// One that loads what `adapters` add to matrices as well.
    pub fn with(adapters: &'a Adapters) -> Loader<'a> {
        Loader {
            adapters: Some(adapters).filter(|adapters| !adapters.is_empty()),
            ..Loader::default()
        }
    }

    /// Whether adapters change a matrix whose products on a device leave them out.
    pub fn misses_adapters(&self) -> bool {
        self.misses
    }

    /// Adds what adapters have for a linear map that is item `number`, or for the rows
    /// of it that are listed.
    fn changes_of(&mut self, number: usize, linear: &Linear, picked: Option<&[usize]>) {
        let Some(adapters) = self.adapters else {
            return;
        };
        for delta in adapters.of(&linear.matrix) {
            let (a, b, stacked) = delta.matrices();
            let of_stack = linear.first_row / stacked;
            // A map that several experts or heads share would need a pair for each.
            if linear.first_row + linear.rows > (of_stack + 1) * stacked {
                self.misses = true;
                continue;
            }
            // What `a` makes is read in whole groups of 32. Zeros times what an earlier
            // product left in the rest of a group might be no number.
            let (rank, first) = (delta.rank(), of_stack * delta.rank());
            let mut inner: Vec<usize> = (first..first + rank).collect();
            inner.resize(rank.next_multiple_of(32), NO_ROW);
            let outer = match picked {
                Some(picked) => picked.iter().map(|row| linear.first_row + row).collect(),
                None => (linear.first_row..linear.first_row + linear.rows).collect(),
            };
            let (adapter, gain) = delta.strength();
            let (a, b) = (self.narrow(a, inner), self.narrow(b, outer));
            self.changes.push(Change {
                of: number,
                a,
                b,
                adapter,
                gain,
            });
        }
    }

    /// Adds rows of a matrix of an adapter, which several maps may share.
    fn narrow(&mut self, matrix: NarrowRows<'a>, rows: Vec<usize>) -> usize {
        let same = |item: &Item| match item {
            Item::Narrow(other, of_other) => {
                std::ptr::eq(other.bytes, matrix.bytes) && *of_other == rows
            }
            _ => false,
        };
        self.items.iter().position(same).unwrap_or_else(|| {
            self.items.push(Item::Narrow(matrix, rows));
            self.items.len() - 1
        })
    }

    /// Notes that a matrix is loaded in a way that leaves adapters out.
    fn leaves_out(&mut self, matrix: &Matrix) {
        let changed = self.adapters.is_some_and(|all| !all.of(matrix).is_empty());
        self.misses |= changed;
    }

    /// Adds a matrix that holds a map of each expert or of each head, one after the
    /// other. Its products are not made by [`multiply`] and leave adapters out.
    ///
    /// [`multiply`]: super::record::Recorder::multiply
    pub fn stack(&mut self, matrix: &Matrix) -> Loaded {
        self.leaves_out(matrix);
        let linear = Linear {
            matrix: *matrix,
            first_row: 0,
            rows: matrix.rows,
            bias: None,
        };
        self.add(&linear)
    }

    /// Adds a linear map: its matrix, and its bias when it has one. A map
    /// without a bias that is already there is not loaded twice, as when
    /// the gates and up projections of experts are one tensor.
    pub fn matrix(&mut self, linear: &Linear) -> Loaded {
        let items = self.items.len();
        let loaded = self.add(linear);
        // One that is not new has what adapters add to it.
        if self.items.len() > items {
            self.changes_of(loaded.0, linear, None);
        }
        loaded
    }

    /// The same without what adapters add to it.
    fn add(&mut self, linear: &Linear) -> Loaded {
        if linear.bias.is_none() {
            let same = |item: &Item| match item {
                Item::Matrix(other, None) => {
                    other.bias.is_none()
                        && other.matrix.offset == linear.matrix.offset
                        && other.first_row == linear.first_row
                        && other.rows == linear.rows
                }
                _ => false,
            };
            if let Some(number) = self.items.iter().position(same) {
                return Loaded(number);
            }
        }
        self.items.push(Item::Matrix(linear.clone(), None));
        let number = self.items.len() - 1;
        // The bias is the next item, so that it is found from the matrix.
        if let Some(bias) = &linear.bias {
            self.items.push(Item::Floats(bias.clone()));
        }
        Loaded(number)
    }

    /// Adds rows `picked` of a linear map, in that order, as a map of its
    /// own, with their part of its bias.
    pub fn gathered(&mut self, linear: &Linear, picked: Vec<usize>) -> Loaded {
        let bias = linear.bias.as_ref().map(|bias| {
            let values = picked.iter().map(|&row| bias[row]);
            values.collect::<Vec<f32>>()
        });
        let number = self.items.len();
        self.items
            .push(Item::Matrix(linear.clone(), Some(picked.clone())));
        if let Some(bias) = bias {
            self.items.push(Item::Floats(bias));
        }
        self.changes_of(number, linear, Some(&picked));
        Loaded(number)
    }

    /// Adds a vector. Shaders read whole groups of 32.
    pub fn floats(&mut self, values: &[f32]) -> Loaded {
        self.items.push(Item::Floats(values.to_vec()));
        Loaded(self.items.len() - 1)
    }

    /// Adds the matrices of `heads` heads, as one matrix of floats in which
    /// each head's is turned over: latent attention's key half of the
    /// up-projection in older files, whose rows are the columns of the map
    /// that moves queries into the latent space. Each head's map starts
    /// `stride` rows after the last one's, from row `offset` on, and has
    /// `rows` of them. They have to be whole groups of 32.
    pub fn turned(
        &mut self,
        matrix: &Matrix,
        heads: usize,
        (rows, stride, offset): (usize, usize, usize),
    ) -> Loaded {
        debug_assert_eq!(rows % 32, 0, "rows that make whole groups of 32");
        self.leaves_out(matrix);
        self.items.push(Item::Turned(Turned {
            matrix: *matrix,
            heads,
            rows,
            stride,
            offset,
        }));
        Loaded(self.items.len() - 1)
    }

    /// Adds a linear map that reads `joined` rows with their numbers interleaved:
    /// the first of each, then the second of each. It is loaded as one that reads
    /// the rows one after the other, in half floats, which matrix units compute with
    /// in any case. Its columns have to be whole groups of 32.
    pub fn apart(&mut self, linear: &Linear, joined: usize) -> Loaded {
        debug_assert_eq!(linear.matrix.cols % 32, 0, "rows that are whole groups");
        self.leaves_out(&linear.matrix);
        self.items.push(Item::Apart(linear.clone(), joined));
        let number = self.items.len() - 1;
        if let Some(bias) = &linear.bias {
            self.items.push(Item::Floats(bias.clone()));
        }
        Loaded(number)
    }

    /// Adds every row of a matrix as floats, each padded to whole groups of
    /// 32: the biases of experts, one row for each.
    pub fn rows(&mut self, matrix: &Matrix) -> Loaded {
        self.leaves_out(matrix);
        self.items.push(Item::Rows(*matrix));
        Loaded(self.items.len() - 1)
    }

    /// Bytes of each item, and of what shaders read past its end.
    fn bytes(item: &Item, native: bool) -> (u64, u64) {
        match item {
            Item::Matrix(linear, picked) => {
                let row = row_bytes(linear, native) as u64;
                (row * row_count(linear, picked) as u64, row * PADDING_ROWS)
            }
            Item::Floats(values) => (4 * values.len().next_multiple_of(32) as u64, 0),
            Item::Rows(matrix) => (
                4 * (matrix.rows * matrix.cols.next_multiple_of(32)) as u64,
                0,
            ),
            Item::Turned(turned) => {
                let row = turned.row_bytes() as u64;
                (row * turned.count() as u64, row * PADDING_ROWS)
            }
            Item::Apart(linear, _) => {
                let row = 2 * linear.matrix.cols as u64;
                (row * linear.rows as u64, row * PADDING_ROWS)
            }
            Item::Narrow(matrix, rows) => {
                let row = narrow_bytes(matrix) as u64;
                (row * rows.len() as u64, row * PADDING_ROWS)
            }
        }
    }

    /// Where the device reads the items that stay in the file.
    fn in_file(&self, device: &mut dyn Backend, map: &Mapping) -> Vec<Option<Span>> {
        let span = |item: &Item| match item {
            Item::Matrix(linear, None) if as_in_file(linear) => {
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

    /// Bytes that all of it takes, on a device that reads files (`native`)
    /// or on one that reads every matrix packed.
    pub fn total(&self, limit: u64, native: bool) -> u64 {
        self.places(limit, native, &[]).1.iter().sum()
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
                Item::Matrix(linear, picked) => {
                    let format = Format::of(linear.matrix.ty);
                    let own = native && as_in_file(linear);
                    if in_file.is_none() {
                        match own {
                            true => copy(device, map, (linear, picked), &span)?,
                            false => upload(device, map, (linear, picked), format, &span)?,
                        }
                    }
                    Some(DeviceMatrix {
                        span,
                        format,
                        rows: row_count(linear, picked),
                        cols: linear.matrix.cols,
                        row_bytes: row_bytes(linear, native),
                        in_bytes: native,
                        bias: None,
                        additions: Vec::new(),
                    })
                }
                Item::Narrow(matrix, rows) => {
                    device.write(&span, &narrow_rows(matrix, rows))?;
                    // Floats are the same in either layout, since the rows are padded
                    // to whole groups of 32.
                    Some(DeviceMatrix {
                        span,
                        format: Format::of(matrix.ty),
                        rows: rows.len(),
                        cols: matrix.cols,
                        row_bytes: narrow_bytes(matrix),
                        in_bytes: native,
                        bias: None,
                        additions: Vec::new(),
                    })
                }
                Item::Floats(values) => {
                    let mut data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                    data.resize(bytes as usize, 0);
                    device.write(&span, &data)?;
                    None
                }
                Item::Rows(matrix) => {
                    let width = matrix.cols.next_multiple_of(32);
                    let mut floats = vec![0.0; matrix.rows * width];
                    for (row, out) in floats.chunks_exact_mut(width).enumerate() {
                        matrix.read(map, row, &mut out[..matrix.cols]);
                    }
                    let data: Vec<u8> = floats.iter().flat_map(|v| v.to_le_bytes()).collect();
                    device.write(&span, &data)?;
                    None
                }
                Item::Turned(turned) => {
                    device.write(&span, &turned_floats(map, turned))?;
                    // Floats are the same in either layout, since the rows
                    // are whole groups of 32.
                    Some(DeviceMatrix {
                        span,
                        format: Format::F32,
                        rows: turned.count(),
                        cols: turned.rows,
                        row_bytes: turned.row_bytes(),
                        in_bytes: native,
                        bias: None,
                        additions: Vec::new(),
                    })
                }
                Item::Apart(linear, joined) => {
                    let row = 2 * linear.matrix.cols;
                    let at_once = (AT_ONCE / row).max(1);
                    for first in (0..linear.rows).step_by(at_once) {
                        let rows = first..(first + at_once).min(linear.rows);
                        let halves = apart_halves(map, linear, rows, *joined);
                        let to = span.slice((first * row) as u64, halves.len() as u64);
                        device.write(&to, &halves)?;
                    }
                    Some(DeviceMatrix {
                        span,
                        format: Format::F16,
                        rows: linear.rows,
                        cols: linear.matrix.cols,
                        row_bytes: row,
                        in_bytes: native,
                        bias: None,
                        additions: Vec::new(),
                    })
                }
            });
        }
        device.end_writes();
        // A bias follows its matrix in the list.
        for (number, item) in self.items.iter().enumerate() {
            let map = match item {
                Item::Matrix(map, _) | Item::Apart(map, _) => map,
                _ => continue,
            };
            if map.bias.is_some() {
                let bias = weights.spans[number + 1];
                if let Some(matrix) = &mut weights.matrices[number] {
                    matrix.bias = Some(bias);
                }
            }
        }
        for change in &self.changes {
            let [a, b] = [change.a, change.b].map(|number| weights.matrix(Loaded(number)).clone());
            let added = Addition {
                a,
                b,
                adapter: change.adapter,
                gain: change.gain,
            };
            if let Some(matrix) = &mut weights.matrices[change.of] {
                matrix.additions.push(added);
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

    /// The most floats that adapters have for a row between their two products with what
    /// one matrix reads, those of all adapters together.
    pub fn between(&self) -> usize {
        let matrices = self.matrices.iter().flatten();
        let of_one = |matrix: &DeviceMatrix| {
            let widths = matrix.additions.iter().map(Addition::width);
            widths.sum::<usize>()
        };
        matrices.map(of_one).max().unwrap_or(0)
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

/// The rows of a matrix that are loaded: a linear map, and the rows of it
/// that are listed, or all.
type Picked<'a> = (&'a Linear, &'a Option<Vec<usize>>);

/// Writes a matrix to device memory as it is in the file.
fn copy(
    device: &mut dyn Backend,
    map: &Mapping,
    (linear, picked): Picked,
    span: &Span,
) -> Result<()> {
    let matrix = &linear.matrix;
    let file = map.as_slice();
    let Some(picked) = picked else {
        let start = matrix.offset + linear.first_row * matrix.row_bytes;
        let place = start..start + linear.rows * matrix.row_bytes;
        map.wait_for(place.clone());
        return device.write(span, &file[place]);
    };
    let mut bytes = Vec::with_capacity(picked.len() * matrix.row_bytes);
    for &row in picked {
        let start = matrix.offset + (linear.first_row + row) * matrix.row_bytes;
        bytes.extend_from_slice(&file[start..start + matrix.row_bytes]);
    }
    device.write(span, &bytes)
}

/// Packs the rows of a matrix in `format` and writes them to device memory, a
/// few megabytes at a time.
fn upload(
    device: &mut dyn Backend,
    map: &Mapping,
    picked: Picked,
    format: Format,
    span: &Span,
) -> Result<()> {
    let matrix = &picked.0.matrix;
    let count = row_count(picked.0, picked.1);
    let words = 4 * format.row_quads(matrix.cols);
    let rows_at_once = (AT_ONCE / (4 * words)).max(1);
    let threads = load_threads();
    let mut packed: Vec<u32> = Vec::new();
    let mut first = 0;
    while first < count {
        let rows = first..(first + rows_at_once).min(count);
        packed.resize(rows.len() * words, 0);
        pack(map, (picked, format), rows.clone(), &mut packed, threads);
        let bytes: Vec<u8> = packed.iter().flat_map(|word| word.to_le_bytes()).collect();
        let at = 4 * (first * words) as u64;
        device.write(&span.slice(at, bytes.len() as u64), &bytes)?;
        first = rows.end;
    }
    Ok(())
}

/// Bytes of a row of an adapter's matrix in device memory.
fn narrow_bytes(matrix: &NarrowRows) -> usize {
    16 * Format::of(matrix.ty).row_quads(matrix.cols)
}

/// The bytes of the rows that are listed of an adapter's matrix, in the format that
/// shaders read.
fn narrow_rows(matrix: &NarrowRows, rows: &[usize]) -> Vec<u8> {
    let words = narrow_bytes(matrix) / 4;
    let mut decoded = DecodedRow::default();
    let mut packed = vec![0u32; words];
    let mut bytes = Vec::with_capacity(4 * words * rows.len());
    for &row in rows {
        if row == NO_ROW {
            bytes.resize(bytes.len() + 4 * words, 0);
            continue;
        }
        let row = &matrix.bytes[row * matrix.row_bytes..][..matrix.row_bytes];
        let format = Format::of(matrix.ty);
        pack_row(
            format,
            matrix.ty,
            matrix.cols,
            (row, 1.0),
            &mut decoded,
            &mut packed,
        );
        bytes.extend(packed.iter().flat_map(|word| word.to_le_bytes()));
    }
    bytes
}

/// The bytes of the matrices of [`Turned`] heads, each turned over: row `j`
/// of a head's is column `j` of its matrix in the file.
fn turned_floats(map: &Mapping, turned: &Turned) -> Vec<u8> {
    let Turned {
        matrix,
        heads,
        rows,
        stride,
        offset,
    } = *turned;
    let cols = matrix.cols;
    let mut floats = vec![0.0f32; heads * cols * rows];
    let mut row = vec![0.0; cols];
    for head in 0..heads {
        let out = &mut floats[head * cols * rows..(head + 1) * cols * rows];
        for element in 0..rows {
            matrix.read(map, head * stride + offset + element, &mut row);
            for (column, value) in row.iter().enumerate() {
                out[column * rows + element] = *value;
            }
        }
    }
    floats
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The bytes of `rows` of a linear map that reads `joined` rows with their numbers
/// interleaved, as [`Loader::apart`] loads it.
fn apart_halves(map: &Mapping, linear: &Linear, rows: Range<usize>, joined: usize) -> Vec<u8> {
    let cols = linear.matrix.cols;
    let width = cols / joined;
    let mut bytes = vec![0u8; 2 * rows.len() * cols];
    let share = rows.len().div_ceil(load_threads());
    let first = linear.first_row + rows.start;
    thread::scope(|scope| {
        for (index, out) in bytes.chunks_mut(share * 2 * cols).enumerate() {
            scope.spawn(move || {
                let mut row = vec![0.0; cols];
                for (number, out) in out.chunks_exact_mut(2 * cols).enumerate() {
                    let number = first + index * share + number;
                    linear.matrix.read(map, number, &mut row);
                    for (place, out) in out.chunks_exact_mut(2).enumerate() {
                        let value = row[place % width * joined + place / width];
                        out.copy_from_slice(&f32_to_f16(value).to_le_bytes());
                    }
                }
            });
        }
    });
    bytes
}

/// Threads that decode and pack matrices.
fn load_threads() -> usize {
    let threads = thread::available_parallelism();
    threads.map_or(4, |n| n.get()).min(8)
}

/// Packs `rows` of a loaded matrix into `out` in a format, on a few threads.
fn pack(
    map: &Mapping,
    (picked, format): (Picked, Format),
    rows: Range<usize>,
    out: &mut [u32],
    threads: usize,
) {
    let (linear, picked) = picked;
    let matrix = &linear.matrix;
    if picked.is_none() {
        let first = matrix.offset + (linear.first_row + rows.start) * matrix.row_bytes;
        map.wait_for(first..first + rows.len() * matrix.row_bytes);
    }
    let words = out.len() / rows.len();
    let share = rows.len().div_ceil(threads);
    thread::scope(|scope| {
        for (index, out) in out.chunks_mut(share * words).enumerate() {
            let first = rows.start + index * share;
            scope.spawn(move || {
                let mut decoded = DecodedRow::default();
                for (row, out) in out.chunks_exact_mut(words).enumerate() {
                    let row = file_row(linear, picked, first + row);
                    let start = matrix.offset + row * matrix.row_bytes;
                    let bytes = &map.as_slice()[start..start + matrix.row_bytes];
                    let scale = matrix.scale(map, row);
                    let ty = matrix.ty;
                    pack_row(format, ty, matrix.cols, (bytes, scale), &mut decoded, out);
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::model::weights;
    use crate::tensor::f16::f16_to_f32;

    /// A map that reads the numbers of three rows in turn gets its columns in the
    /// order of the rows.
    #[test]
    fn columns_of_interleaved_rows_are_put_one_row_after_another() {
        let (joined, width, rows) = (3, 32, 11);
        let cols = joined * width;
        // Each weight says its row and its column.
        let weight = |row: usize, col: usize| (100 * row + col) as f32;
        let values: Vec<f32> = (0..rows * cols)
            .map(|at| weight(at / cols, at % cols))
            .collect();
        let mut builder = Builder::new();
        builder.tensor_f32("map.weight", &[cols as u64, rows as u64], &values);
        let file = Gguf::from_bytes(builder.build()).unwrap();
        // The first row belongs to another map.
        let linear = Linear {
            matrix: weights::matrix(&file, "map.weight", rows, cols).unwrap(),
            first_row: 1,
            rows: rows - 1,
            bias: None,
        };
        // In two pieces, as a large map is loaded.
        let mut bytes = apart_halves(file.mapping(), &linear, 0..4, joined);
        bytes.extend(apart_halves(file.mapping(), &linear, 4..rows - 1, joined));
        assert_eq!(bytes.len(), 2 * (rows - 1) * cols);
        for (at, half) in bytes.chunks_exact(2).enumerate() {
            let (row, place) = (at / cols + 1, at % cols);
            let (source, number) = (place / width, place % width);
            let got = f16_to_f32(u16::from_le_bytes([half[0], half[1]]));
            assert_eq!(got, weight(row, number * joined + source));
        }
    }
}
