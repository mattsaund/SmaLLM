//! Multiplies weight matrices by batches of activation vectors.
//!
//! This is where the engine spends its time. One call handles every matrix
//! that reads the same input, for example the query, key and value
//! projections of a layer. Doing them together has two benefits: the input
//! is quantized once, and the thread pool is woken once.
//!
//! Rows are the unit of parallel work. For each row, the dot product with
//! every vector of the batch is taken before moving on, so a weight row is
//! read from memory once per batch.
//!
//! A quantized row can be reduced in two ways:
//!
//! - **Directly.** The kernel unpacks the row's blocks as it multiplies.
//!   This is the route for one vector, which is every generated token.
//! - **In tiles.** A few rows are unpacked once into small integers and
//!   interleaved, so that one SIMD multiply serves all of them, and each
//!   vector of the batch is reduced against the whole tile. With a batch of
//!   vectors, which is how a prompt is read, unpacking is paid once per row
//!   instead of once per vector, and several rows cost one multiply.
//!
//! Rows of floats are summed a block of [`FLOAT_COLS`] inputs at a time, a
//! few rows together. A batch meets rows that were widened to 32 bits once
//! for all of its vectors.

use std::cell::RefCell;
use std::ops::Range;
use std::slice;
use std::time::{Duration, Instant};

use crate::gguf::{Fold, Mapping};
use crate::kernels::{self, ActRef, DotQuant4, FloatRows, Kernels, MulFloats, RowDot, Vectors};
use crate::tensor::quant::{self, Tile};
use crate::tensor::{Family, TensorType};
use crate::threads::ThreadPool;

use super::adapter::Adapters;
use super::inputs::Inputs;
use super::weights::Linear;

/// Targets one call can plan without allocating. More are allowed.
const STACK_TARGETS: usize = 16;

/// A chunk of rows should cost at least this many multiply-adds, or handing
/// it to a thread costs more than computing it.
const MIN_CHUNK_WORK: usize = 16 * 1024;

/// Bytes of weights in a small piece ([`ThreadPool::pieces`]). Threads that take
/// such pieces in turns read next to each other, so memory switches less between
/// places. Four threads on a Raspberry Pi 5 generate 5 to 9 percent faster with
/// them. Pieces half as large are no faster, and handing out smaller ones costs
/// more than they save.
const PIECE_BYTES: usize = 16 * 1024;

/// A whole call below this many multiply-adds runs on the calling thread.
const INLINE_WORK: usize = 128 * 1024;

/// A batch with fewer elements than this is quantized on the calling
/// thread.
const INLINE_QUANTIZE: usize = 16 * 1024;

/// The same for folding inputs, which takes several times as long for each
/// element.
const INLINE_FOLD: usize = 4 * 1024;

/// A batch of at least this many vectors takes the tile route, where it may
/// ([`Engine::tiles`]). Below it, unpacking a row inside each dot product
/// costs less than decoding it up front.
pub const TILE_BATCH: usize = 8;

/// The same for rows of 16-bit floats, which a batch meets widened.
const FLOAT_BATCH: usize = 4;

/// The inputs that rows of floats are summed over at a time. Four vectors of
/// them and three rows take 28 KB, which the smallest first-level caches
/// hold.
const FLOAT_COLS: usize = 1024;

/// The rows of floats that a batch meets before the next ones are read. A
/// block of each takes 96 KB of the second-level cache. The kernels take 3
/// or 4 rows at a time, which divide it.
const FLOAT_ROWS: usize = 24;

/// The same for two or three vectors: as many rows as the kernels take. Rows
/// that are met so few times come from memory, and this way each is read from
/// its start to its end.
const FEW_FLOAT_ROWS: usize = 4;

/// The rows of floats that a call with `vectors` vectors takes at a time.
fn float_rows(kernels: &Kernels, vectors: usize) -> usize {
    match vectors {
        FLOAT_BATCH.. => FLOAT_ROWS,
        2.. => FEW_FLOAT_ROWS,
        _ => kernels.lone_rows(),
    }
}

/// The most rows any backend puts in a tile. RISC-V's have a row for each byte
/// of a vector.
const MAX_TILE_ROWS: usize = if cfg!(target_arch = "riscv64") { 64 } else { 8 };

/// The most tiles a thread fills before it passes the vectors over them.
const MAX_TILES: usize = 3;

/// Bytes the tiles that share each group of vectors may take together, with
/// room left in a 64 KB first-level cache for the group's activations. On a
/// Cortex-A76, a batch of 64 vectors of 2048 columns met by one tile at a
/// time cost 10 percent more per weight than vectors already in that cache.
/// Two tiles per group took back half of that, three two thirds.
const TILE_SET_BYTES: usize = 32 * 1024;

/// How many tiles of `height` rows and `cols` columns share each group of
/// vectors: as many as [`TILE_SET_BYTES`] holds, counting a byte per weight
/// and a scale and an offset per 16 weights, and at least one.
fn tiles_at_once(height: usize, cols: usize) -> usize {
    let bytes = height * cols + 2 * height * cols / 16 * 4;
    (TILE_SET_BYTES / bytes.max(1)).clamp(1, MAX_TILES)
}

thread_local! {
    /// The weight rows this thread is working on, decoded, a few tiles of
    /// them at a time.
    static TILES: RefCell<[Tile; MAX_TILES]> = RefCell::new(Default::default());

    /// A block of each of the rows of 16-bit floats it is working on, as
    /// 32-bit ones.
    static FLOATS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// What a multiplication needs besides its operands.
pub(crate) struct Engine<'a> {
    pub kernels: &'static Kernels,
    pub pool: &'a ThreadPool,
    pub map: &'a Mapping,
    pub adapters: &'a Adapters,
    /// How much of each adapter is added.
    pub scales: &'a [f32],
    /// Whether many vectors may take the tile route. It is faster and rounds
    /// in another way, so a vector gets other digits there than alone.
    pub tiles: bool,
}

/// One output of a multiplication: a linear map and where its result goes.
pub(crate) struct Target<'a> {
    pub linear: &'a Linear,
    /// One output row per input vector it reads, each `linear.rows` wide.
    pub out: &'a mut [f32],
    /// The input vectors this target reads. `None` for all of them. A
    /// mixture of experts gives each expert the tokens routed to it.
    pub inputs: Option<Range<usize>>,
}

impl<'a> Target<'a> {
    /// A target that reads every input vector.
    pub fn new(linear: &'a Linear, out: &'a mut [f32]) -> Target<'a> {
        Target {
            linear,
            out,
            inputs: None,
        }
    }
}

/// Where a parallel loop writes, shared between its threads.
pub(super) struct SharedOutput(pub *mut f32);

// SAFETY: every unit of work writes a slice of its own.
unsafe impl Sync for SharedOutput {}

impl SharedOutput {
    /// The `len` floats starting at `start`.
    ///
    /// # Safety
    ///
    /// The range must lie inside the output, and no other thread may use it
    /// at the same time.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, start: usize, len: usize) -> &mut [f32] {
        // SAFETY: guaranteed by the caller.
        unsafe { slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

/// Activation vectors quantized for one block family.
#[derive(Default)]
struct QuantSet {
    q: Vec<i8>,
    scale: Vec<f32>,
    sums: Vec<i16>,
    wsum: Vec<f32>,
    /// `sum(q)` for each run of 16 elements, and for each run of 32: what
    /// the offsets of a tile are multiplied by. Only filled for the tile
    /// route.
    sums16: Vec<f32>,
    sums32: Vec<f32>,
}

/// The buffers of a [`QuantSet`] while a batch is quantized. Threads share
/// them, and each writes only the parts that belong to its own vectors.
struct QuantOut {
    q: *mut i8,
    scale: *mut f32,
    sums: *mut i16,
    wsum: *mut f32,
    sums16: *mut f32,
    sums32: *mut f32,
}

// SAFETY: see the type's description.
unsafe impl Sync for QuantOut {}

/// The slices of a [`QuantOut`] that belong to one vector.
struct QuantSlots<'a> {
    q: &'a mut [i8],
    scale: &'a mut [f32],
    sums: &'a mut [i16],
    wsum: &'a mut [f32],
    sums16: &'a mut [f32],
    sums32: &'a mut [f32],
}

impl QuantOut {
    /// The parts of every buffer that belong to vector `index`. The sums
    /// for tiles are empty unless `tiled` is set.
    ///
    /// # Safety
    ///
    /// The buffers must be sized for more than `index` vectors of `cols`
    /// elements in groups of `group`, and no other thread may be working on
    /// the same vector.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slots(&self, index: usize, cols: usize, group: usize, tiled: bool) -> QuantSlots<'_> {
        let (groups, runs) = (cols / group, cols / 16);
        let (short, long) = if tiled { (runs, cols / 32) } else { (0, 0) };
        // SAFETY: guaranteed by the caller.
        unsafe {
            QuantSlots {
                q: slice::from_raw_parts_mut(self.q.add(index * cols), cols),
                scale: slice::from_raw_parts_mut(self.scale.add(index * groups), groups),
                sums: slice::from_raw_parts_mut(self.sums.add(index * runs), runs),
                wsum: slice::from_raw_parts_mut(self.wsum.add(index * groups), groups),
                sums16: slice::from_raw_parts_mut(self.sums16.add(index * short), short),
                sums32: slice::from_raw_parts_mut(self.sums32.add(index * long), long),
            }
        }
    }
}

impl QuantSet {
    /// Quantizes every vector of `x` in groups of `group` elements. A batch
    /// is split between the threads of `pool`.
    fn fill(
        &mut self,
        kernels: &Kernels,
        pool: &ThreadPool,
        x: &[f32],
        cols: usize,
        group: usize,
        tiled: bool,
    ) {
        let count = x.len() / cols;
        self.q.resize(count * cols, 0);
        self.scale.resize(count * cols / group, 0.0);
        self.sums.resize(count * cols / 16, 0);
        self.wsum.resize(count * cols / group, 0.0);
        if tiled {
            self.sums16.resize(count * cols / 16, 0.0);
            self.sums32.resize(count * cols / 32, 0.0);
        }
        let out = QuantOut {
            q: self.q.as_mut_ptr(),
            scale: self.scale.as_mut_ptr(),
            sums: self.sums.as_mut_ptr(),
            wsum: self.wsum.as_mut_ptr(),
            sums16: self.sums16.as_mut_ptr(),
            sums32: self.sums32.as_mut_ptr(),
        };
        let quantize = |index: usize| {
            // SAFETY: every buffer was sized above for `count` vectors, and
            // each index is handed to one thread.
            let slots = unsafe { out.slots(index, cols, group, tiled) };
            let vector = &x[index * cols..(index + 1) * cols];
            kernels.quantize(vector, group, slots.q, slots.scale, slots.sums, slots.wsum);
            for (float, sum) in slots.sums16.iter_mut().zip(slots.sums.iter()) {
                *float = *sum as f32;
            }
            for (float, pair) in slots.sums32.iter_mut().zip(slots.sums.chunks_exact(2)) {
                *float = (pair[0] as i32 + pair[1] as i32) as f32;
            }
        };
        // A vector is cheap to quantize, so a thread takes several at once.
        let grain = (INLINE_QUANTIZE / 2 / cols.max(1)).max(1);
        if count * cols <= INLINE_QUANTIZE {
            (0..count).for_each(quantize);
        } else {
            pool.ranges(count, grain, &|range| range.for_each(&quantize));
        }
    }

    /// The sums of vector `index` for tiles: over 32 elements each for the
    /// ones whose scales come in pairs, over 16 for the others.
    fn tile_sums(&self, index: usize, cols: usize, pairs: bool) -> &[f32] {
        let (sums, run) = match pairs {
            true => (&self.sums32, 32),
            false => (&self.sums16, 16),
        };
        &sums[index * cols / run..(index + 1) * cols / run]
    }

    /// The quantized form of vector `index`.
    fn act(&self, index: usize, cols: usize, group: usize) -> ActRef {
        // SAFETY: `fill` sized every buffer for `index < count`.
        unsafe {
            ActRef {
                q: self.q.as_ptr().add(index * cols),
                scale: self.scale.as_ptr().add(index * cols / group),
                sums: self.sums.as_ptr().add(index * cols / 16),
                wsum: self.wsum.as_ptr().add(index * cols / group),
            }
        }
    }
}

/// Reusable buffers for quantized activations: one set per block family.
#[derive(Default)]
pub(crate) struct ActScratch {
    block32: QuantSet,
    block256: QuantSet,
    /// The input as folded weights read it ([`Fold`]).
    folded: Vec<f32>,
    /// Where all inputs are added up, if somebody wants to know them.
    pub inputs: Option<Box<Inputs>>,
    /// Time spent folding and quantizing, gathered while `timing` is on.
    timing: bool,
    quantize_time: Duration,
}

impl ActScratch {
    /// Starts or stops timing quantization. Starting resets the total.
    pub fn set_timing(&mut self, on: bool) {
        self.timing = on;
        self.quantize_time = Duration::ZERO;
    }

    /// Time spent quantizing and folding inputs since timing was turned on.
    pub fn quantize_time(&self) -> Duration {
        self.quantize_time
    }
}

/// One target, resolved to what the row loop needs.
#[derive(Clone, Copy)]
struct Plan {
    dot: RowDot,
    /// The kernel for four vectors at once, if there is one.
    dot4: Option<DotQuant4>,
    ty: TensorType,
    family: Family,
    /// True when the rows take the tile route.
    tiled: bool,
    /// First row of this target in the combined row numbering.
    first: usize,
    rows: usize,
    /// The input vectors this target reads.
    first_vector: usize,
    vectors: usize,
    /// The first stored row, and the distance between rows.
    data: *const u8,
    row_bytes: usize,
    out: *mut f32,
}

/// Everything the row loop shares between threads.
struct Job<'a> {
    kernels: &'static Kernels,
    plans: &'a [Option<Plan>],
    x: *const f32,
    cols: usize,
    scratch: &'a ActScratch,
    /// True when the kernels read the float input directly.
    exact: bool,
}

// SAFETY: the job is read-only except for `Plan::out`, and threads write
// disjoint elements of it: each handles its own range of rows.
unsafe impl Sync for Job<'_> {}

impl Job<'_> {
    /// The quantized activations a target of `family` reads.
    fn acts(&self, family: Family) -> &QuantSet {
        match family {
            Family::Block256 => &self.scratch.block256,
            _ => &self.scratch.block32,
        }
    }

    /// Computes rows `rows` of one target by the tile route.
    ///
    /// A few tiles are filled at a time (see [`tiles_at_once`]), and each
    /// group of vectors meets all of them before the next group, so that its
    /// activations come from memory once for those tiles.
    fn run_tiled(&self, plan: &Plan, rows: Range<usize>) {
        // The group the activations were quantized in, which is not always
        // the weights' block: a block of Q2_0 spans two groups.
        let group = plan.family.group();
        let pairs = quant::scales_pair_up(plan.ty);
        let height = self.kernels.tile_rows();
        let acts = self.acts(plan.family);
        let dot = self.kernels.tile_dot();
        let dot4 = self.kernels.tile_dot4();
        let set = tiles_at_once(height, self.cols);
        TILES.with_borrow_mut(|tiles| {
            let mut row = rows.start;
            while row < rows.end {
                // Fill the set: tile `t` holds `counts[t]` rows from
                // `firsts[t]`.
                let mut firsts = [0; MAX_TILES];
                let mut counts = [0; MAX_TILES];
                let mut filled = 0;
                while filled < set && row < rows.end {
                    let count = height.min(rows.end - row);
                    // SAFETY: rows `row..row + count` are below `plan.rows`,
                    // so they lie inside the tensor, which `multiply`
                    // checked against the mapping.
                    let bytes = unsafe {
                        slice::from_raw_parts(
                            plan.data.add(row * plan.row_bytes),
                            count * plan.row_bytes,
                        )
                    };
                    let tile = &mut tiles[filled];
                    self.kernels.fill_tile(tile, plan.ty, bytes, plan.row_bytes);
                    debug_assert_eq!((tile.cols, tile.pairs), (self.cols, pairs));
                    (firsts[filled], counts[filled]) = (row, count);
                    filled += 1;
                    row += count;
                }
                // The next set's rows, asked for now so that they arrive
                // while this set meets every vector.
                let next = row..rows.end.min(row + set * height);
                if !next.is_empty() {
                    // SAFETY: as for `bytes`, rows below `rows.end`.
                    kernels::prefetch(unsafe {
                        slice::from_raw_parts(
                            plan.data.add(next.start * plan.row_bytes),
                            next.len() * plan.row_bytes,
                        )
                    });
                }
                let set_tiles = &tiles[..filled];
                // Four vectors at a time when the backend has a kernel for
                // that. It gives what four single calls would.
                let mut first = 0;
                if let Some(dot4) = dot4 {
                    let mut results = [0.0f32; 4 * MAX_TILE_ROWS];
                    while first + 4 <= plan.vectors {
                        let index = |k: usize| plan.first_vector + first + k;
                        let four = [0, 1, 2, 3].map(|k| acts.act(index(k), self.cols, group));
                        let sums = [0, 1, 2, 3]
                            .map(|k| acts.tile_sums(index(k), self.cols, pairs).as_ptr());
                        for (t, tile) in set_tiles.iter().enumerate() {
                            let (start, count) = (firsts[t], counts[t]);
                            // SAFETY: as for the single kernel below, for
                            // each of the four vectors, and `results` has
                            // room for four whole tiles.
                            unsafe {
                                dot4(tile, &four, &sums, group, results.as_mut_ptr());
                                for k in 0..4 {
                                    let outputs = &results[k * height..k * height + count];
                                    for (r, value) in outputs.iter().enumerate() {
                                        *plan.out.add((first + k) * plan.rows + start + r) = *value;
                                    }
                                }
                            }
                        }
                        first += 4;
                    }
                }
                let mut results = [0.0f32; MAX_TILE_ROWS];
                let inputs = plan.first_vector + first..plan.first_vector + plan.vectors;
                for (slot, index) in (first..).zip(inputs) {
                    let act = acts.act(index, self.cols, group);
                    let sums = acts.tile_sums(index, self.cols, pairs).as_ptr();
                    for (t, tile) in set_tiles.iter().enumerate() {
                        let (start, count) = (firsts[t], counts[t]);
                        // SAFETY: the tile and the activations both hold
                        // `cols` columns, `results` has room for a whole
                        // tile, and `index` and `start + r` bound the output
                        // index.
                        unsafe {
                            dot(tile, act, sums, group, results.as_mut_ptr());
                            for (r, value) in results[..count].iter().enumerate() {
                                *plan.out.add(slot * plan.rows + start + r) = *value;
                            }
                        }
                    }
                }
            }
        });
    }

    /// Multiplies rows `rows` of a plan of floats by every vector it reads:
    /// a set of rows at a time, and of those a block of inputs at a time.
    fn run_floats(&self, plan: &Plan, multiply: MulFloats, rows: Range<usize>) {
        let kernels = self.kernels;
        let batch = plan.vectors >= FLOAT_BATCH;
        let set = float_rows(kernels, plan.vectors);
        let size = plan.row_bytes / self.cols;
        // The kernels add to what is there.
        for v in 0..plan.vectors {
            // SAFETY: the outputs of these rows belong to this thread.
            let out = unsafe {
                slice::from_raw_parts_mut(plan.out.add(v * plan.rows + rows.start), rows.len())
            };
            out.fill(0.0);
        }
        FLOATS.with(|floats| {
            let floats = &mut *floats.borrow_mut();
            for first in rows.clone().step_by(set) {
                let count = set.min(rows.end - first);
                for from in (0..self.cols).step_by(FLOAT_COLS) {
                    let n = FLOAT_COLS.min(self.cols - from);
                    // SAFETY: the rows below `rows.end` lie in the tensor,
                    // and each has `n` inputs from `from` on.
                    let data = unsafe { plan.data.add(first * plan.row_bytes + from * size) };
                    let stored = FloatRows {
                        data,
                        stride: plan.row_bytes,
                        count,
                    };
                    let (multiply, a) = match kernels.row_dot(TensorType::F32) {
                        RowDot::Float(multiply) if batch && plan.ty != TensorType::F32 => {
                            floats.resize(FLOAT_ROWS * FLOAT_COLS, 0.0);
                            for (r, out) in floats.chunks_exact_mut(n).take(count).enumerate() {
                                // SAFETY: as above.
                                let bytes = unsafe {
                                    slice::from_raw_parts(data.add(r * plan.row_bytes), n * size)
                                };
                                kernels.widen(plan.ty, bytes, out);
                            }
                            let widened = FloatRows {
                                data: floats.as_ptr().cast(),
                                stride: n * size_of::<f32>(),
                                count,
                            };
                            (multiply, widened)
                        }
                        _ => (multiply, stored),
                    };
                    // SAFETY: the input holds the plan's vectors, and the
                    // output has a place for each of them and of the rows.
                    unsafe {
                        let vectors = Vectors {
                            data: self.x.add(plan.first_vector * self.cols + from),
                            stride: self.cols,
                            count: plan.vectors,
                        };
                        multiply(a, vectors, n, plan.out.add(first), plan.rows);
                    }
                }
            }
        });
    }

    /// Computes the outputs of rows `range` in the combined numbering.
    fn run(&self, range: Range<usize>) {
        for plan in self.plans.iter().flatten() {
            let start = range.start.max(plan.first);
            let end = range.end.min(plan.first + plan.rows);
            if start >= end {
                continue;
            }
            if plan.tiled {
                self.run_tiled(plan, start - plan.first..end - plan.first);
                continue;
            }
            let dot = match plan.dot {
                RowDot::Quant(dot) => dot,
                RowDot::Float(multiply) => {
                    self.run_floats(plan, multiply, start - plan.first..end - plan.first);
                    continue;
                }
            };
            for global in start..end {
                let row = global - plan.first;
                // SAFETY: `row < plan.rows`, so the row pointer stays inside
                // the tensor and each output index inside `out`. The kernels
                // receive buffers of the sizes their contracts require.
                unsafe {
                    let weights = plan.data.add(row * plan.row_bytes);
                    // Four vectors at a time where a kernel unpacks the row
                    // once for them. It gives what four single calls would.
                    let mut first = 0;
                    if let Some(dot4) = plan.dot4 {
                        let acts = self.acts(plan.family);
                        let group = plan.family.group();
                        while first + 4 <= plan.vectors {
                            let index = plan.first_vector + first;
                            let act = |k: usize| acts.act(index + k, self.cols, group);
                            let four = [act(0), act(1), act(2), act(3)];
                            let values = dot4(weights, self.cols, &four);
                            for (k, value) in values.into_iter().enumerate() {
                                *plan.out.add((first + k) * plan.rows + row) = value;
                            }
                            first += 4;
                        }
                    }
                    let inputs = plan.first_vector + first..plan.first_vector + plan.vectors;
                    for (slot, index) in (first..).zip(inputs) {
                        let act = if self.exact {
                            // The exact kernels read the float input through
                            // the one pointer they use.
                            let input = self.x.add(index * self.cols);
                            ActRef {
                                q: [].as_ptr(),
                                scale: input,
                                sums: [].as_ptr(),
                                wsum: input,
                            }
                        } else {
                            let group = plan.family.group();
                            self.acts(plan.family).act(index, self.cols, group)
                        };
                        *plan.out.add(slot * plan.rows + row) = dot(weights, self.cols, act);
                    }
                }
            }
        }
    }
}

impl Engine<'_> {
    /// Applies every target's linear map to every vector of `x`.
    ///
    /// `x` holds vectors of `cols` elements back to back. Each target's
    /// `out` receives one row per vector. The targets may be left in another
    /// order.
    pub fn multiply(
        &self,
        scratch: &mut ActScratch,
        x: &[f32],
        cols: usize,
        targets: &mut [Target<'_>],
    ) {
        if x.is_empty() || targets.is_empty() {
            return;
        }
        let fold = |target: &Target<'_>| target.linear.matrix.fold;
        if targets.iter().all(|target| fold(target).is_none()) {
            self.products(scratch, x, cols, targets);
        } else {
            // Weights that are folded the same way read the same input.
            targets.sort_by_key(fold);
            let mut folded = std::mem::take(&mut scratch.folded);
            for group in targets.chunk_by_mut(|a, b| fold(a) == fold(b)) {
                let input = match fold(&group[0]) {
                    Some(fold) => self.folded(scratch, fold, x, cols, &mut folded),
                    None => x,
                };
                self.products(scratch, input, cols, group);
            }
            scratch.folded = folded;
        }
        // Adapters are not folded.
        if self.scales.iter().any(|&scale| scale != 0.0) {
            self.adapt(x, cols, targets);
        }
    }

    /// Folds every vector of `x` in the way of `fold`, into `out`.
    fn folded<'o>(
        &self,
        scratch: &mut ActScratch,
        fold: Fold,
        x: &[f32],
        cols: usize,
        out: &'o mut Vec<f32>,
    ) -> &'o [f32] {
        let start = scratch.timing.then(Instant::now);
        out.resize(x.len(), 0.0);
        let shared = SharedOutput(out.as_mut_ptr());
        let one = |index: usize| {
            // SAFETY: the output has a row for every vector, and each vector is
            // handed to one thread.
            let row = unsafe { shared.slice(index * cols, cols) };
            fold.input(self.kernels, self.map, &x[index * cols..][..cols], row);
        };
        let count = x.len() / cols;
        if x.len() <= INLINE_FOLD {
            (0..count).for_each(one);
        } else {
            let grain = (INLINE_FOLD / 2 / cols).max(1);
            self.pool
                .ranges(count, grain, &|range| range.for_each(&one));
        }
        if let Some(start) = start {
            scratch.quantize_time += start.elapsed();
        }
        out
    }

    /// [`multiply`](Self::multiply) with the weights as they are stored, and
    /// without adapters.
    fn products(
        &self,
        scratch: &mut ActScratch,
        x: &[f32],
        cols: usize,
        targets: &mut [Target<'_>],
    ) {
        let count = x.len() / cols;
        assert_eq!(x.len(), count * cols);
        if let Some(inputs) = &mut scratch.inputs {
            inputs.add(x, cols, targets);
        }
        let inputs = |target: &Target<'_>| target.inputs.clone().unwrap_or(0..count);

        // Quantize the input once for each block family in use.
        let exact = self.kernels.is_exact();
        let uses = |family| {
            !exact
                && targets
                    .iter()
                    .any(|target| target.linear.matrix.ty.family() == family)
        };
        let height = self.kernels.tile_rows();
        assert!(height <= MAX_TILE_ROWS);
        // A target takes the tile route when it reads a batch of vectors.
        let tiles = |target: &Target<'_>| {
            !exact
                && height > 0
                && self.tiles
                && inputs(target).len() >= TILE_BATCH
                && target.linear.matrix.ty.family() != Family::Float
        };
        let tiled = targets.iter().any(tiles);
        let start = scratch.timing.then(Instant::now);
        if uses(Family::Block32) {
            scratch
                .block32
                .fill(self.kernels, self.pool, x, cols, 32, tiled);
        }
        if uses(Family::Block256) {
            scratch
                .block256
                .fill(self.kernels, self.pool, x, cols, 256, tiled);
        }
        if let Some(start) = start {
            scratch.quantize_time += start.elapsed();
        }

        let mut stack = [None; STACK_TARGETS];
        let mut heap = Vec::new();
        let plans: &mut [Option<Plan>] = if targets.len() <= STACK_TARGETS {
            &mut stack[..targets.len()]
        } else {
            heap.resize(targets.len(), None);
            &mut heap
        };
        let mut total_rows = 0;
        let mut total_work = 0;
        for (plan, target) in plans.iter_mut().zip(targets.iter_mut()) {
            let matrix = &target.linear.matrix;
            let vectors = inputs(target);
            assert_eq!(matrix.cols, cols, "matrix width must match the input");
            assert!(vectors.end <= count, "inputs must lie inside the batch");
            assert_eq!(
                target.out.len(),
                vectors.len() * target.linear.rows,
                "output size must match"
            );
            assert!(target.linear.first_row + target.linear.rows <= matrix.rows);
            let offset = matrix.offset + target.linear.first_row * matrix.row_bytes;
            let end = offset + target.linear.rows * matrix.row_bytes;
            assert!(end <= self.map.len());
            // All of it is needed now, and it may still be on its way from the
            // drive.
            self.map.wait_for(offset..end);
            *plan = Some(Plan {
                dot: self.kernels.row_dot(matrix.ty),
                dot4: self.kernels.row_dot4(matrix.ty).filter(|_| !exact),
                ty: matrix.ty,
                family: matrix.ty.family(),
                tiled: tiles(target),
                first: total_rows,
                rows: target.linear.rows,
                first_vector: vectors.start,
                vectors: vectors.len(),
                data: self.map.as_slice()[offset..].as_ptr(),
                row_bytes: matrix.row_bytes,
                out: target.out.as_mut_ptr(),
            });
            total_rows += target.linear.rows;
            total_work += target.linear.rows * vectors.len() * cols;
        }
        let job = Job {
            kernels: self.kernels,
            plans,
            x: x.as_ptr(),
            cols,
            scratch,
            exact,
        };
        let work_per_row = total_work / total_rows.max(1);
        let mut grain = rows_per_chunk(total_rows, work_per_row, self.pool.threads());
        if self.pool.pieces() && !tiled && grain < total_rows {
            let bytes = targets.iter().map(|target| target.linear.matrix.row_bytes);
            let piece = PIECE_BYTES / bytes.max().unwrap_or(1).max(1);
            let least = MIN_CHUNK_WORK.div_ceil(work_per_row.max(1));
            grain = grain.min(piece.max(least).max(1));
        }
        let floats = |target: &Target<'_>| target.linear.matrix.ty.family() == Family::Float;
        if tiled {
            // Whole tiles per chunk, so no thread pads a tile with empty rows.
            grain = grain.next_multiple_of(height);
        } else if targets.iter().any(floats) {
            // Whole sets of rows, for the same reason.
            grain = grain.next_multiple_of(float_rows(self.kernels, count));
        }
        self.pool.ranges(total_rows, grain, &|range| job.run(range));

        for target in targets.iter_mut() {
            let (matrix, first) = (&target.linear.matrix, target.linear.first_row);
            if matrix.scales.is_some() {
                let rows = first..first + target.linear.rows;
                let scales: Vec<f32> = rows.map(|row| matrix.scale(self.map, row)).collect();
                for row in target.out.chunks_exact_mut(scales.len()) {
                    let pairs = row.iter_mut().zip(&scales);
                    pairs.for_each(|(value, scale)| *value *= scale);
                }
            }
            if let Some(bias) = &target.linear.bias {
                for row in target.out.chunks_exact_mut(target.linear.rows) {
                    for (value, bias) in row.iter_mut().zip(bias) {
                        *value += bias;
                    }
                }
            }
        }
    }

    /// Adds what adapters make of the input to each target's output. A
    /// vector is computed alone, so a batch changes nothing.
    fn adapt(&self, x: &[f32], cols: usize, targets: &mut [Target<'_>]) {
        for target in targets {
            let (rows, first_row) = (target.linear.rows, target.linear.first_row);
            let first = target.inputs.as_ref().map_or(0, |inputs| inputs.start);
            let count = target.out.len() / rows.max(1);
            for delta in self.adapters.of(&target.linear.matrix) {
                let gain = delta.gain(self.scales);
                if gain == 0.0 {
                    continue;
                }
                let out = SharedOutput(target.out.as_mut_ptr());
                let one = |index: usize| {
                    let input = &x[(first + index) * cols..][..cols];
                    // SAFETY: the output has a row for every vector, and
                    // each vector is handed to one thread.
                    let out = unsafe { out.slice(index * rows, rows) };
                    delta.add(self.kernels, gain, input, first_row, out);
                };
                let work = delta.rank() * (cols + rows);
                let grain = rows_per_chunk(count, work, self.pool.threads());
                self.pool
                    .ranges(count, grain, &|range| range.for_each(&one));
            }
        }
    }
}

/// How many rows each parallel chunk gets. Returns all of them, which keeps
/// the work on the calling thread, when the job is too small to share.
fn rows_per_chunk(rows: usize, work_per_row: usize, threads: usize) -> usize {
    let work_per_row = work_per_row.max(1);
    if threads <= 1 || rows * work_per_row <= INLINE_WORK {
        return rows.max(1);
    }
    // Several chunks per thread, so a slow core does not hold up the rest.
    let balanced = rows.div_ceil(threads * 8);
    balanced.max(MIN_CHUNK_WORK.div_ceil(work_per_row)).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Matrix;
    use crate::tensor::f16::f32_to_f16;
    use crate::testing::{Rng, f32_to_e4m3};

    /// A matrix of floats gives each vector of a batch the bits it gives
    /// the vector alone, and those are the products, whatever the backend.
    #[test]
    fn floats_give_a_vector_in_a_batch_what_they_give_it_alone() {
        let mut rng = Rng(83);
        let pool = ThreadPool::new(3);
        let adapters = Adapters::default();
        // More rows than a set, and more inputs than a block.
        for (rows, cols) in [(5, 24), (70, 1024), (37, 2500)] {
            let weights = rng.floats(rows * cols, -1.0, 1.0);
            let x = rng.floats(11 * cols, -1.0, 1.0);
            for ty in [
                TensorType::F32,
                TensorType::F16,
                TensorType::BF16,
                TensorType::F8E4M3,
            ] {
                let bytes: Vec<u8> = match ty {
                    TensorType::F32 => weights.iter().flat_map(|w| w.to_le_bytes()).collect(),
                    TensorType::F16 => weights
                        .iter()
                        .flat_map(|&w| f32_to_f16(w).to_le_bytes())
                        .collect(),
                    TensorType::BF16 => weights
                        .iter()
                        .flat_map(|w| ((w.to_bits() >> 16) as u16).to_le_bytes())
                        .collect(),
                    _ => weights.iter().map(|&w| f32_to_e4m3(w)).collect(),
                };
                let mut stored = vec![0.0; rows * cols];
                quant::dequantize_row(ty, &bytes, &mut stored);
                let linear = Linear {
                    matrix: Matrix {
                        ty,
                        rows,
                        cols,
                        offset: 0,
                        row_bytes: ty.row_bytes(cols).unwrap(),
                        scales: None,
                        fold: None,
                    },
                    first_row: 0,
                    rows,
                    bias: None,
                };
                let map = Mapping::from_vec(bytes);
                for kernels in kernels::available() {
                    let engine = Engine {
                        kernels,
                        pool: &pool,
                        map: &map,
                        adapters: &adapters,
                        scales: &[],
                        tiles: true,
                    };
                    let mut acts = ActScratch::default();
                    let mut together = vec![0.0; 11 * rows];
                    let targets = &mut [Target::new(&linear, &mut together)];
                    engine.multiply(&mut acts, &x, cols, targets);
                    for (x, together) in x.chunks(cols).zip(together.chunks(rows)) {
                        let mut alone = vec![0.0; rows];
                        let targets = &mut [Target::new(&linear, &mut alone)];
                        engine.multiply(&mut acts, x, cols, targets);
                        let what = format!("{} {ty:?} {rows} x {cols}", kernels.name);
                        assert_eq!(alone, together, "{what}");
                        for (&got, row) in alone.iter().zip(stored.chunks(cols)) {
                            let products = row.iter().zip(x);
                            let sum: f64 = products.map(|(&w, &x)| w as f64 * x as f64).sum();
                            assert!((got as f64 - sum).abs() < 1e-3, "{what}: {got} for {sum}");
                        }
                    }
                }
            }
        }
    }

    /// Small pieces change which thread computes a row, and no bit of it.
    #[test]
    fn small_pieces_change_no_result() {
        let mut rng = Rng(89);
        let pool = ThreadPool::new(4);
        let adapters = Adapters::default();
        let (rows, cols) = (1500, 512);
        for ty in [
            TensorType::Q4K,
            TensorType::Q6K,
            TensorType::Q8_0,
            TensorType::F16,
            TensorType::F32,
        ] {
            let row_bytes = ty.row_bytes(cols).unwrap();
            // Bytes of 0x30 to 0x3f make small numbers in every type.
            let bytes = rng.bytes(rows * row_bytes);
            let map = Mapping::from_vec(bytes.iter().map(|b| 0x30 | b & 15).collect());
            let linear = Linear {
                matrix: Matrix {
                    ty,
                    rows,
                    cols,
                    offset: 0,
                    row_bytes,
                    scales: None,
                    fold: None,
                },
                first_row: 0,
                rows,
                bias: None,
            };
            let x = rng.floats(2 * cols, -1.0, 1.0);
            for kernels in kernels::available() {
                let engine = Engine {
                    kernels,
                    pool: &pool,
                    map: &map,
                    adapters: &adapters,
                    scales: &[],
                    tiles: true,
                };
                let product = |vectors: usize, pieces: bool| {
                    pool.share(usize::MAX, pieces);
                    let mut out = vec![0.0; vectors * rows];
                    let targets = &mut [Target::new(&linear, &mut out)];
                    let acts = &mut ActScratch::default();
                    engine.multiply(acts, &x[..vectors * cols], cols, targets);
                    out
                };
                for vectors in [1, 2] {
                    let what = format!("{} {ty:?} {vectors}", kernels.name);
                    let large = product(vectors, false);
                    assert!(large.iter().all(|v| v.is_finite()), "{what}");
                    assert!(large.iter().any(|&v| v != 0.0), "{what}");
                    assert_eq!(large, product(vectors, true), "{what}");
                }
            }
        }
    }

    #[test]
    fn small_jobs_stay_on_one_thread() {
        assert_eq!(rows_per_chunk(64, 64, 8), 64);
        assert_eq!(rows_per_chunk(4096, 4096, 1), 4096);
        assert_eq!(rows_per_chunk(0, 10, 8), 1);
    }

    #[test]
    fn large_jobs_split_into_several_chunks_per_thread() {
        let grain = rows_per_chunk(4096, 4096, 8);
        assert_eq!(grain, 64);
        // Chunks never fall below the minimum amount of work.
        let grain = rows_per_chunk(2048, 512, 16);
        assert!(grain * 512 >= MIN_CHUNK_WORK);
    }
}
