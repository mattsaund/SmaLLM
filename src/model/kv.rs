//! The key/value cache: what every earlier token contributes to attention.
//!
//! Each layer stores one key vector and one value vector per position. The
//! cache grows in fixed-size chunks as positions are filled, so:
//!
//! - Memory tracks the tokens actually in context, not the configured limit.
//! - The context window has no built-in maximum. It ends where memory does.
//! - Nothing is reserved up front, which matters on systems that refuse to
//!   overcommit memory and on 32-bit address spaces.
//! - Caches that begin with the same tokens can share the chunks of them. A
//!   chunk is copied when one of them writes to it.
//!
//! Layers can differ in their number of heads and head width, and a layer
//! without a cache of its own, such as a convolution block, takes no space.
//! Values may be narrower than keys, or absent: latent attention reads its
//! values out of its keys. A layer may also keep one row for every few
//! positions, which is stored once the last of them was read (DeepSeek V4).
//! What is said of positions here then holds for its rows.
//!
//! Keys and values are stored as 16-bit floats by default, which halves the
//! memory and the reading of a long context. That is the precision
//! llama.cpp keeps too. 32-bit floats keep them exactly as computed, which
//! the tests that compare against exact math use. 8-bit integers halve the
//! memory once more, and cost a little accuracy. 4-bit integers halve that,
//! for all but the latest positions, see [`Packed`].

use std::ops::Range;
use std::sync::Arc;

use super::device::DeviceCache;
use super::state::{Reader, Writer, damaged};
use crate::error::Result;
use crate::kernels::{Kernels, PackedRows, Q4_BYTES, Q8_GROUP, Rows, from_q8};
use crate::tensor::f16::f16_to_f32;
use crate::threads::ThreadPool;

/// Positions held by one chunk.
pub const CHUNK_POSITIONS: usize = 256;

/// Positions at the start of the context that a layer with a window always
/// keeps, so that a short prompt prefix, such as a system prompt, is still
/// in the cache when a later prompt starts with it. A whole number of
/// chunks.
pub const HEAD_POSITIONS: usize = CHUNK_POSITIONS;

/// Positions that follow a full chunk before a cache of 4-bit integers packs
/// it. A step takes back fewer guesses than this, so a chunk that is packed
/// is not written to again right after.
pub const PACK_AFTER: usize = 32;

/// Rows at the start of the context that stay in 8-bit integers when the rest
/// of their chunk is packed.
pub const KEPT_ROWS: usize = 4;

/// What the cache stores keys and values as.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CacheType {
    /// IEEE 16-bit floats, rounded to nearest.
    #[default]
    F16,
    /// 32-bit floats, as computed.
    F32,
    /// 8-bit integers, with a scale for every 32 of a key or a value.
    Q8,
    /// 4-bit integers in chunks that are full, and 8-bit integers in the one
    /// that is being filled.
    Q4,
}

impl CacheType {
    /// The name used on the command line and in the settings file.
    pub fn name(self) -> &'static str {
        match self {
            CacheType::F16 => "f16",
            CacheType::F32 => "f32",
            CacheType::Q8 => "q8",
            CacheType::Q4 => "q4",
        }
    }

    /// The type a name stands for.
    pub fn from_name(name: &str) -> Option<CacheType> {
        match name {
            "f16" => Some(CacheType::F16),
            "f32" => Some(CacheType::F32),
            // llama.cpp's names for its own.
            "q8" | "q8_0" => Some(CacheType::Q8),
            "q4" | "q4_0" => Some(CacheType::Q4),
            _ => None,
        }
    }
}

/// One chunk of keys or values, in the cache's type.
#[derive(Clone)]
enum Chunk {
    F32(Box<[f32]>),
    F16(Box<[u16]>),
    /// Rows of `dim` elements, and the scales of each row's groups. Keys are
    /// rotated before they are rounded, see [`Kernels::to_q8`].
    Q8 {
        values: Box<[i8]>,
        scales: Box<[f32]>,
        dim: usize,
        rotated: bool,
        /// What the chunk was packed as before it was opened, and how many of
        /// its first rows are still as they were then.
        was: Option<(Arc<Packed>, usize)>,
    },
    Q4(Arc<Packed>),
}

/// A chunk in 4-bit integers.
///
/// Rounding keys to 4 bits one by one as they come ruins some models. In the
/// first layers of Qwen3 0.6B a single element makes up most of a key and is
/// nearly the same for every token, and the error follows the size of the
/// whole key. So a chunk has 8 bits while it is written, and is packed when
/// it is full and others follow it. Three things keep the error small then:
///
/// - The mean of its keys is taken out, 40 to 98 percent of what they are.
///   It adds the same to the scores of all of them.
/// - The first rows of the context stay in 8 bits. Models rest most of their
///   attention on the first token, so an error there reaches every answer.
/// - Keys and values are rotated, as keys of 8 bits are ([`Kernels::to_q8`]).
///
/// Values keep their mean. That of a first token is almost zero, which would
/// be lost, and it has the largest weight. Rows that are key and value in one,
/// as latent attention has them, are packed like keys.
///
/// A conversation that is cut back within a packed chunk opens it to 8 bits
/// again, and packs it once more when it is full. Rows that stayed get the
/// bits they had, see [`Chunk::Q8`]. Rounded anew each time, the prompt that
/// all requests of a server share would wear down.
#[derive(Clone)]
struct Packed {
    values: Box<[u8]>,
    scales: Box<[u16]>,
    /// The mean of the keys. Empty for values.
    center: Box<[f32]>,
    /// The first rows, in the first chunk of a context, and their scales.
    kept: (Box<[i8]>, Box<[f32]>),
    dim: usize,
    rotated: bool,
}

impl Packed {
    /// Room for a chunk of `rows` rows of `dim` elements.
    fn new(rows: usize, dim: usize, rotated: bool, role: Role, chunk: usize) -> Packed {
        let groups = dim.div_ceil(Q8_GROUP);
        let kept = if chunk == 0 { KEPT_ROWS.min(rows) } else { 0 };
        let centered = if role == Role::Keys { dim } else { 0 };
        Packed {
            values: vec![0; rows * groups * Q4_BYTES].into_boxed_slice(),
            scales: vec![0; rows * groups].into_boxed_slice(),
            center: vec![0.0; centered].into_boxed_slice(),
            kept: (
                vec![0; kept * dim].into_boxed_slice(),
                vec![0.0; kept * groups].into_boxed_slice(),
            ),
            dim,
            rotated,
        }
    }

    /// All rows, for the kernels.
    fn rows(&self) -> Rows<'_> {
        Rows::Q4(PackedRows {
            values: &self.values,
            scales: &self.scales,
            center: &self.center,
            kept: (&self.kept.0, &self.kept.1),
            rotated: self.rotated,
        })
    }

    /// Bytes the chunk holds.
    fn bytes(&self) -> usize {
        let kept = size_of_val(&*self.kept.0) + size_of_val(&*self.kept.1);
        let center = size_of_val(&*self.center);
        size_of_val(&*self.values) + size_of_val(&*self.scales) + center + kept
    }

    fn save(&self, out: &mut Writer<'_>) -> Result<()> {
        out.u8s(&self.values)?;
        out.u16s(&self.scales)?;
        out.f32s(&self.center)?;
        out.i8s(&self.kept.0)?;
        out.f32s(&self.kept.1)
    }

    fn restore(&mut self, input: &mut Reader<'_>) -> Result<()> {
        input.u8s(&mut self.values)?;
        input.u16s(&mut self.scales)?;
        input.f32s(&mut self.center)?;
        input.i8s(&mut self.kept.0)?;
        input.f32s(&mut self.kept.1)
    }
}

/// What a chunk holds.
#[derive(Clone, Copy, PartialEq)]
enum Role {
    Keys,
    Values,
}

impl Chunk {
    /// A chunk of `rows` rows of `dim` zeros. An empty chunk allocates
    /// nothing. `rotated` is for rows that only take part in products.
    fn new(ty: CacheType, rows: usize, dim: usize, rotated: bool) -> Chunk {
        let len = rows * dim;
        match ty {
            CacheType::F32 => Chunk::F32(vec![0.0; len].into_boxed_slice()),
            CacheType::F16 => Chunk::F16(vec![0; len].into_boxed_slice()),
            // Those of 4-bit integers start with 8 as well.
            CacheType::Q8 | CacheType::Q4 => Chunk::Q8 {
                values: vec![0; len].into_boxed_slice(),
                scales: vec![0.0; rows * dim.div_ceil(Q8_GROUP)].into_boxed_slice(),
                dim,
                rotated,
                was: None,
            },
        }
    }

    /// Whether any of its rows are, or were, in 4 bits.
    fn was_packed(&self) -> bool {
        matches!(self, Chunk::Q4(_) | Chunk::Q8 { was: Some(_), .. })
    }

    /// Bytes the chunk holds.
    fn bytes(&self) -> usize {
        match self {
            Chunk::F32(values) => size_of_val(&**values),
            Chunk::F16(values) => size_of_val(&**values),
            Chunk::Q8 {
                values,
                scales,
                was,
                ..
            } => {
                let was = was.as_ref().map_or(0, |(packed, _)| packed.bytes());
                size_of_val(&**values) + size_of_val(&**scales) + was
            }
            Chunk::Q4(packed) => packed.bytes(),
        }
    }

    /// The rows in 4-bit integers, if the chunk holds some in 8 bits. `chunk`
    /// is its place in the context.
    fn pack(&self, role: Role, chunk: usize, kernels: &Kernels) -> Option<Chunk> {
        /// Rows that are widened at a time.
        const SOME: usize = 16;
        let Chunk::Q8 {
            values,
            scales,
            dim,
            rotated,
            was,
        } = self
        else {
            return None;
        };
        if values.is_empty() {
            return None;
        }
        let (dim, rotated) = (*dim, *rotated);
        let (rows, groups) = (values.len() / dim, dim.div_ceil(Q8_GROUP));
        let all = self.rows(0..values.len());
        let mut packed = Packed::new(rows, dim, rotated, role, chunk);
        let kept = packed.kept.0.len();
        packed.kept.0.copy_from_slice(&values[..kept]);
        let kept = packed.kept.1.len();
        packed.kept.1.copy_from_slice(&scales[..kept]);
        let mut floats = vec![0.0f32; SOME * dim];
        // Rotated rows stay so, and their mean is rotated with them.
        let some = |first: usize| all.part(first..(first + SOME).min(rows), dim);
        let mut first = packed.kept.0.len() / dim;
        if let Some((was, same)) = was {
            // Those that stayed need the mean that was taken out of them.
            packed.center.copy_from_slice(&was.center);
            let own = 0..same * groups;
            let bytes = 0..own.end * Q4_BYTES;
            packed.values[bytes.clone()].copy_from_slice(&was.values[bytes]);
            packed.scales[own.clone()].copy_from_slice(&was.scales[own]);
            first = *same;
        } else if !packed.center.is_empty() {
            for first in (first..rows).step_by(SOME) {
                let some = some(first);
                kernels.widen_rows(some, dim, &mut floats);
                for row in floats.chunks_exact(dim).take(some.count(dim)) {
                    kernels.axpy(1.0, row, &mut packed.center);
                }
            }
            let share = 1.0 / (rows - first).max(1) as f32;
            packed.center.iter_mut().for_each(|sum| *sum *= share);
        }
        for first in (first..rows).step_by(SOME) {
            let some = some(first);
            kernels.widen_rows(some, dim, &mut floats);
            for (index, row) in floats
                .chunks_exact_mut(dim)
                .take(some.count(dim))
                .enumerate()
            {
                if !packed.center.is_empty() {
                    kernels.axpy(-1.0, &packed.center, row);
                }
                let own = (first + index) * groups..(first + index + 1) * groups;
                let bytes = own.start * Q4_BYTES..own.end * Q4_BYTES;
                kernels.to_q4(row, &mut packed.scales[own], &mut packed.values[bytes]);
            }
        }
        Some(Chunk::Q4(Arc::new(packed)))
    }

    /// A packed chunk in 8-bit integers again, to be written to.
    fn open(packed: &Arc<Packed>, kernels: &Kernels) -> Chunk {
        let (dim, groups) = (packed.dim, packed.dim.div_ceil(Q8_GROUP));
        let all = packed.rows();
        let rows = all.count(dim);
        let mut open = Chunk::new(CacheType::Q8, rows, dim, packed.rotated);
        if let Chunk::Q8 {
            values,
            scales,
            was,
            ..
        } = &mut open
        {
            *was = Some((Arc::clone(packed), rows));
            let mut row = vec![0.0f32; dim];
            let parts = values
                .chunks_exact_mut(dim)
                .zip(scales.chunks_exact_mut(groups));
            for (index, (values, scales)) in parts.enumerate() {
                kernels.widen_rows(all.part(index..index + 1, dim), dim, &mut row);
                // If they are rotated, they are already.
                kernels.to_q8(&row, scales, values, false);
            }
        }
        open
    }

    /// The chunk to write to, apart from those that share it.
    fn writable<'a>(chunk: &'a mut Arc<Chunk>, kernels: &Kernels) -> &'a mut Chunk {
        if let Chunk::Q4(packed) = &**chunk {
            *chunk = Arc::new(Chunk::open(packed, kernels));
        }
        Arc::make_mut(chunk)
    }

    /// Gives back the chunk's memory. What it held is gone, and it holds
    /// nothing until [`Chunk::ensure`] makes room again.
    fn free(chunk: &mut Arc<Chunk>) {
        let empty = match **chunk {
            Chunk::Q8 { dim, rotated, .. } => Chunk::new(CacheType::Q8, 0, dim, rotated),
            Chunk::Q4(ref packed) => Chunk::new(CacheType::Q8, 0, packed.dim, packed.rotated),
            _ => Chunk::new(chunk.ty(), 0, 0, false),
        };
        *chunk = Arc::new(empty);
    }

    /// Makes room for `rows` rows of `dim` elements if the chunk was freed.
    /// What they hold is not defined: the caller writes them.
    fn ensure(&mut self, rows: usize, dim: usize) {
        let allocate = match self {
            Chunk::F32(values) => values.is_empty(),
            Chunk::F16(values) => values.is_empty(),
            Chunk::Q8 { values, .. } => values.is_empty(),
            Chunk::Q4(_) => false,
        };
        if allocate && rows * dim > 0 {
            let rotated = matches!(self, Chunk::Q8 { rotated: true, .. });
            *self = Chunk::new(self.ty(), rows, dim, rotated);
        }
    }

    /// The type the chunk stores.
    fn ty(&self) -> CacheType {
        match self {
            Chunk::F32(_) => CacheType::F32,
            Chunk::F16(_) => CacheType::F16,
            Chunk::Q8 { .. } => CacheType::Q8,
            Chunk::Q4(_) => CacheType::Q4,
        }
    }

    /// The elements in `range`, whole rows, for the attention kernels.
    fn rows(&self, range: Range<usize>) -> Rows<'_> {
        match self {
            Chunk::F32(values) => Rows::F32(&values[range]),
            Chunk::F16(values) => Rows::F16(&values[range]),
            Chunk::Q8 {
                values,
                scales,
                dim,
                rotated,
                ..
            } => Rows::Q8 {
                scales: &scales[groups(&range, *dim)],
                values: &values[range],
                rotated: *rotated,
            },
            Chunk::Q4(packed) => {
                let dim = packed.dim;
                packed.rows().part(range.start / dim..range.end / dim, dim)
            }
        }
    }

    /// Stores `values`, one row, from element `at` on.
    fn put(&mut self, at: usize, values: &[f32], kernels: &Kernels) {
        let range = at..at + values.len();
        match self {
            Chunk::F32(stored) => stored[range].copy_from_slice(values),
            Chunk::F16(stored) => kernels.to_half(values, &mut stored[range]),
            Chunk::Q8 {
                values: stored,
                scales,
                dim,
                rotated,
                was,
            } => {
                if let Some((packed, same)) = was {
                    *same = (*same).min(at / *dim);
                    // Rows of 8 bits need nothing of it.
                    if *same * *dim <= packed.kept.0.len() {
                        *was = None;
                    }
                }
                let scales = &mut scales[groups(&range, *dim)];
                kernels.to_q8(values, scales, &mut stored[range], *rotated);
            }
            Chunk::Q4(_) => unreachable!("a packed chunk is opened to be written to"),
        }
    }

    /// Writes the elements in `range`, whole rows, as they are stored.
    fn save(&self, range: Range<usize>, out: &mut Writer<'_>) -> Result<()> {
        match self {
            Chunk::F32(stored) => out.f32s(&stored[range]),
            Chunk::F16(stored) => out.u16s(&stored[range]),
            Chunk::Q8 {
                values,
                scales,
                dim,
                ..
            } => {
                out.f32s(&scales[groups(&range, *dim)])?;
                out.i8s(&values[range])
            }
            // All of it, whatever is asked for.
            Chunk::Q4(packed) => packed.save(out),
        }
    }

    /// Reads the elements in `range` back.
    fn restore(&mut self, range: Range<usize>, input: &mut Reader<'_>) -> Result<()> {
        match self {
            Chunk::F32(stored) => input.f32s(&mut stored[range]),
            Chunk::F16(stored) => input.u16s(&mut stored[range]),
            Chunk::Q8 {
                values,
                scales,
                dim,
                ..
            } => {
                input.f32s(&mut scales[groups(&range, *dim)])?;
                input.i8s(&mut values[range])
            }
            Chunk::Q4(packed) => Arc::make_mut(packed).restore(input),
        }
    }

    /// Reads `out.len()` elements, one row, from element `at` on, widened.
    fn get(&self, at: usize, out: &mut [f32], kernels: &Kernels) {
        match self {
            Chunk::F32(stored) => out.copy_from_slice(&stored[at..at + out.len()]),
            Chunk::F16(stored) => {
                for (out, &half) in out.iter_mut().zip(&stored[at..]) {
                    *out = f16_to_f32(half);
                }
            }
            Chunk::Q8 {
                values,
                scales,
                dim,
                rotated,
                ..
            } => {
                let range = at..at + out.len();
                let scales = &scales[groups(&range, *dim)];
                from_q8(&values[range], scales, out, *rotated);
            }
            Chunk::Q4(packed) => {
                let dim = packed.dim;
                kernels.widen_rows(self.rows(at..at + dim), dim, out);
                if packed.rotated {
                    kernels.rotate(out, dim);
                }
            }
        }
    }
}

/// Where the scales of the elements in `range` are, whole rows of `dim`.
fn groups(range: &Range<usize>, dim: usize) -> Range<usize> {
    let each = dim.div_ceil(Q8_GROUP);
    match dim {
        0 => 0..0,
        _ => range.start / dim * each..range.end / dim * each,
    }
}

/// The keys and values of one head of one layer, as a list of chunks.
///
/// Storing each head on its own keeps its positions back to back in memory.
/// Attention reads one head at a time, so it walks a plain sequential run.
#[derive(Default)]
struct HeadCache {
    keys: Vec<Arc<Chunk>>,
    values: Vec<Arc<Chunk>>,
}

impl HeadCache {
    /// Stores the key and value of `position`. This is head `index` of a
    /// layer of the given shape, and `key` and `value` hold those of all of
    /// the layer's heads side by side.
    fn write(
        &mut self,
        shape: LayerShape,
        index: usize,
        position: usize,
        key: &[f32],
        value: &[f32],
        kernels: &Kernels,
    ) {
        let (dim, value_dim) = (shape.head_dim, shape.value_dim);
        let key = &key[index * dim..][..dim];
        let value = &value[index * value_dim..][..value_dim];
        self.put(shape, position, key, value, kernels);
    }

    /// Stores the head's own key and value of `position`, and packs the chunk
    /// before when it is time to.
    fn put(
        &mut self,
        shape: LayerShape,
        position: usize,
        key: &[f32],
        value: &[f32],
        kernels: &Kernels,
    ) {
        let (chunk, row) = (position / CHUNK_POSITIONS, position % CHUNK_POSITIONS);
        let keys = Chunk::writable(&mut self.keys[chunk], kernels);
        keys.ensure(CHUNK_POSITIONS, key.len());
        keys.put(row * key.len(), key, kernels);
        let values = Chunk::writable(&mut self.values[chunk], kernels);
        values.ensure(CHUNK_POSITIONS, value.len());
        values.put(row * value.len(), value, kernels);
        if shape.packs_at(position) {
            let before = chunk - 1;
            for (chunk, role) in [
                (&mut self.keys[before], Role::Keys),
                (&mut self.values[before], Role::Values),
            ] {
                if let Some(packed) = chunk.pack(role, before, kernels) {
                    *chunk = Arc::new(packed);
                }
            }
        }
    }
}

/// Where the heads of a layer start, for threads that each write to some.
struct HeadsAt(*mut HeadCache);

// SAFETY: `KvCache::write_rows` gives each head to one thread.
unsafe impl Sync for HeadsAt {}

impl HeadsAt {
    /// Where head `index` is.
    fn at(&self, index: usize) -> *mut HeadCache {
        // A method, so that closures borrow the whole and not the pointer,
        // which cannot be shared.
        self.0.wrapping_add(index)
    }
}

/// Where one layer's heads are in the cache.
#[derive(Clone, Copy, PartialEq)]
struct LayerShape {
    /// Index of the layer's first head in `heads`.
    first: usize,
    /// Key/value heads of the layer. Zero for a layer without a cache.
    n_heads: usize,
    /// Width of one head's key vector.
    head_dim: usize,
    /// Width of one head's value vector. Zero when the layer keeps keys
    /// only.
    value_dim: usize,
    /// Positions that a row stands for, one in most layers.
    ratio: usize,
    /// Keys are rotated before they are rounded to integers. In 8 bits, those
    /// that values are read out of are not.
    rotated: bool,
    /// Full chunks are packed into 4-bit integers. Values are then rotated
    /// too, in all chunks, so that a sum of them takes one turn back.
    packed: bool,
}

impl LayerShape {
    /// Where the layer's heads are in the list of all.
    fn heads(&self) -> Range<usize> {
        self.first..self.first + self.n_heads
    }

    /// The chunks that hold the rows of `positions` positions.
    fn chunks(&self, positions: usize) -> usize {
        (positions / self.ratio).div_ceil(CHUNK_POSITIONS)
    }

    /// Whether the chunk before that of `position` is packed once `position`
    /// is written.
    fn packs_at(&self, position: usize) -> bool {
        self.packed && position > CHUNK_POSITIONS && position % CHUNK_POSITIONS == PACK_AFTER - 1
    }

    /// The same for a position of the context. A row that stands for several is
    /// written with the last of them.
    fn packs_with(&self, position: usize) -> bool {
        (position + 1) % self.ratio == 0 && self.packs_at(position / self.ratio)
    }
}

/// Keys and values for every layer, head and position.
pub struct KvCache {
    layers: Vec<LayerShape>,
    /// One cache per layer and head, layer by layer.
    heads: Vec<HeadCache>,
    /// Positions that hold valid data.
    len: usize,
    /// How far back each layer's attention reaches, the current position
    /// included, per layer. Zero: to the start of the context.
    windows: Vec<usize>,
    /// For each layer with a window, the positions it still holds, as ranges
    /// in order that never touch. Layers without a window hold `0..len`,
    /// and have no entry.
    valid: Vec<Vec<Range<usize>>>,
    ty: CacheType,
    /// Rounds keys and values to 16-bit floats.
    kernels: &'static Kernels,
    /// What layers that run on a GPU keep. They have no heads here.
    pub devices: Vec<DeviceCache>,
}

impl KvCache {
    /// An empty cache. `shapes` gives each layer's number of key/value
    /// heads, the width of their keys and the width of their values. Zero
    /// heads means the layer has no cache, and a value width of zero that
    /// it keeps keys only. `ty` says what keys and values are stored as, and
    /// `kernels` does the rounding to 16-bit floats.
    pub fn new(
        shapes: &[(usize, usize, usize)],
        ty: CacheType,
        kernels: &'static Kernels,
    ) -> KvCache {
        let mut layers = Vec::with_capacity(shapes.len());
        let mut first = 0;
        for &(n_heads, head_dim, value_dim) in shapes {
            layers.push(LayerShape {
                first,
                n_heads,
                head_dim,
                value_dim,
                ratio: 1,
                rotated: value_dim > 0 || ty == CacheType::Q4,
                packed: ty == CacheType::Q4,
            });
            first += n_heads;
        }
        KvCache {
            layers,
            heads: (0..first).map(|_| HeadCache::default()).collect(),
            len: 0,
            windows: vec![0; shapes.len()],
            valid: vec![Vec::new(); shapes.len()],
            ty,
            kernels,
            devices: Vec::new(),
        }
    }

    /// A cache for a model that reads its whole input as one batch. A layer
    /// has done with its keys and values before the next one starts, so that
    /// layers of one shape take turns with the same memory.
    pub fn for_one_batch(
        shapes: &[(usize, usize, usize)],
        ty: CacheType,
        kernels: &'static Kernels,
    ) -> KvCache {
        let mut distinct = Vec::new();
        let mut places = Vec::with_capacity(shapes.len());
        for shape in shapes {
            let place = distinct.iter().position(|other| other == shape);
            places.push(place.unwrap_or(distinct.len()));
            if place.is_none() {
                distinct.push(*shape);
            }
        }
        let mut cache = KvCache::new(&distinct, ty, kernels);
        cache.layers = places.iter().map(|&place| cache.layers[place]).collect();
        cache.valid = vec![Vec::new(); shapes.len()];
        cache.with_windows(vec![0; shapes.len()])
    }

    /// Gives every layer memory of its own, as [`new`](Self::new) does, in a
    /// cache [for one batch](Self::for_one_batch) that holds nothing yet: what
    /// it holds then stays for the batches after.
    pub fn stay(&mut self) {
        assert_eq!(self.len, 0, "layers that share memory hold nothing to keep");
        let mut first = 0;
        for layer in &mut self.layers {
            layer.first = first;
            first += layer.n_heads;
        }
        self.heads = (0..first).map(|_| HeadCache::default()).collect();
    }

    /// Limits how far back each layer's attention reaches: `windows[i]`
    /// positions, the current one included, or all of them when zero. The
    /// keys and values a layer with a window no longer needs can then be
    /// freed with [`release`](Self::release).
    pub fn with_windows(mut self, windows: Vec<usize>) -> KvCache {
        assert_eq!(windows.len(), self.layers.len());
        self.windows = windows;
        self
    }

    /// Makes each row of layer `i` stand for `ratios[i]` positions.
    pub fn with_ratios(mut self, ratios: impl IntoIterator<Item = usize>) -> KvCache {
        for (shape, ratio) in self.layers.iter_mut().zip(ratios) {
            shape.ratio = ratio.max(1);
        }
        self
    }

    /// Says that these layers keep the keys of indexers. They have no values,
    /// but none are read out of them either.
    pub fn with_indexers(mut self, layers: impl IntoIterator<Item = usize>) -> KvCache {
        for layer in layers {
            self.layers[layer].rotated = true;
        }
        self
    }

    /// Positions that hold valid data.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Bytes of memory currently allocated.
    pub fn allocated_bytes(&self) -> usize {
        let chunks = self
            .heads
            .iter()
            .flat_map(|head| head.keys.iter().chain(&head.values));
        chunks.map(|chunk| chunk.bytes()).sum()
    }

    /// Bytes of device memory held.
    pub fn device_bytes(&self) -> u64 {
        self.devices.iter().map(DeviceCache::bytes).sum()
    }

    /// Bytes of device memory that a conversation of `positions` tokens takes
    /// besides those.
    pub fn device_growth(&self, positions: usize) -> u64 {
        let more = |device: &DeviceCache| {
            let all = device.bytes_for(positions);
            all.saturating_sub(device.bytes())
        };
        self.devices.iter().map(more).sum()
    }

    /// Makes room for positions up to `end` on the GPUs, of which those that
    /// the cache does not hold yet are about to be written.
    pub fn reserve_devices(&mut self, end: usize) -> Result<()> {
        let start = self.len;
        let mut devices = self.devices.iter_mut();
        devices.try_for_each(|device| device.reserve(start, end))
    }

    /// Makes room for positions `0..positions` in every layer.
    pub fn reserve(&mut self, positions: usize) {
        for shape in &self.layers {
            for head in &mut self.heads[shape.heads()] {
                while head.keys.len() < shape.chunks(positions) {
                    let keys = Chunk::new(self.ty, CHUNK_POSITIONS, shape.head_dim, shape.rotated);
                    head.keys.push(Arc::new(keys));
                    let values = (CHUNK_POSITIONS, shape.value_dim);
                    let values = Chunk::new(self.ty, values.0, values.1, shape.packed);
                    head.values.push(Arc::new(values));
                }
            }
        }
    }

    /// Marks positions `0..len` as valid. They must have been written.
    pub fn set_len(&mut self, len: usize) {
        debug_assert!(self.layers.iter().all(|shape| {
            let mut heads = self.heads[shape.heads()].iter();
            heads.all(|head| head.keys.len() >= shape.chunks(len))
        }));
        // The new positions follow the last range that is held, or start a
        // range of their own behind a gap.
        for (valid, &window) in self.valid.iter_mut().zip(&self.windows) {
            if window > 0 && len > self.len {
                match valid.last_mut() {
                    Some(last) if last.end == self.len => last.end = len,
                    _ => valid.push(self.len..len),
                }
            }
        }
        self.len = len;
    }

    /// Forgets every position from `len` on, and frees the chunks that no
    /// longer hold anything.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        self.len = len;
        for shape in &self.layers {
            for head in &mut self.heads[shape.heads()] {
                head.keys.truncate(shape.chunks(len));
                head.values.truncate(shape.chunks(len));
            }
        }
        for device in &mut self.devices {
            device.truncate(len);
        }
        for (valid, &window) in self.valid.iter_mut().zip(&self.windows) {
            if window > 0 {
                keep_only(valid, 0..len);
            }
        }
    }

    /// How many of the next `rows` positions one step may write, if what it
    /// computes is to be what steps of a single one do. A position that packs a
    /// chunk is the first of its step. Those before it attend to the chunk as
    /// it was, and a guess may have to be taken back.
    pub fn rows_alike(&self, rows: usize) -> usize {
        let packs = |row: &usize| {
            let position = self.len + row;
            self.layers.iter().any(|shape| shape.packs_with(position))
        };
        (1..rows).find(packs).unwrap_or(rows)
    }

    /// Whether the first `len` positions are what they were when nothing had
    /// followed them, as far as the batch that goes on up to `end` can tell.
    /// What followed may have packed the last full chunk, which that batch packs
    /// only if it is long enough. And a packed chunk that is written to again
    /// has lost what 4 bits do not hold.
    pub fn is_as_left(&self, len: usize, end: usize) -> bool {
        let is_as_left = |shape: &LayerShape| {
            let (rows, end) = (len / shape.ratio, end / shape.ratio);
            let full = rows / CHUNK_POSITIONS;
            let packs = end >= full * CHUNK_POSITIONS + PACK_AFTER;
            let last = full.checked_sub(1).filter(|_| !packs);
            let begun = (rows % CHUNK_POSITIONS > 0).then_some(full);
            let mut looked_at = last.into_iter().chain(begun);
            // The heads of a layer are packed at the same time.
            let head = self.heads[shape.heads()].first();
            looked_at.all(|chunk| {
                let here = head.and_then(|head| head.keys.get(chunk));
                let mut devices = self.devices.iter();
                !here.is_some_and(|keys| keys.was_packed())
                    && !devices.any(|device| device.was_packed(chunk))
            })
        };
        self.layers.iter().all(is_as_left)
    }

    /// The first `len` positions as a cache of their own, whose memory the
    /// two share until one of them writes to it. `None` when a layer has a
    /// window, since what the window leaves behind could then not be freed.
    pub fn start(&self, len: usize) -> Option<KvCache> {
        if len > self.len || self.windows.iter().any(|&window| window > 0) {
            return None;
        }
        let mut start = self.some(&(0..self.layers.len()).collect::<Vec<_>>());
        start.truncate(len);
        Some(start)
    }

    /// Whether the keys of a layer are kept rotated, in integers. Only who
    /// adds up keys has to know.
    pub fn rotates(&self, layer: usize) -> bool {
        self.layers[layer].rotated && matches!(self.ty, CacheType::Q8 | CacheType::Q4)
    }

    /// Whether all of it is in this machine's own memory, none on a GPU.
    pub fn is_here(&self) -> bool {
        self.devices.is_empty()
    }

    /// Whether it could take the place of `other`: the layers of both keep
    /// rows of the same shape, in the same type.
    pub fn fits(&self, other: &KvCache) -> bool {
        self.ty == other.ty
            && self.layers.len() == other.layers.len()
            && self.layers.iter().zip(&other.layers).all(|(a, b)| a == b)
            && self.windows == other.windows
    }

    /// Some of the layers as a cache of their own, whose memory the two share
    /// until one of them writes to it.
    pub fn some(&self, layers: &[usize]) -> KvCache {
        let mut heads = Vec::new();
        let shape = |&layer: &usize| {
            let shape = self.layers[layer];
            let first = heads.len();
            heads.extend(self.heads[shape.heads()].iter().map(|head| HeadCache {
                keys: head.keys.clone(),
                values: head.values.clone(),
            }));
            LayerShape { first, ..shape }
        };
        KvCache {
            layers: layers.iter().map(shape).collect(),
            heads,
            len: self.len,
            windows: layers.iter().map(|&layer| self.windows[layer]).collect(),
            valid: layers
                .iter()
                .map(|&layer| self.valid[layer].clone())
                .collect(),
            ty: self.ty,
            kernels: self.kernels,
            devices: self
                .devices
                .iter()
                .map(|device| device.start(self.len))
                .collect(),
        }
    }

    /// Forgets everything, and frees every chunk.
    pub fn clear(&mut self) {
        self.len = 0;
        self.heads.fill_with(HeadCache::default);
        self.valid.fill_with(Vec::new);
        for device in &mut self.devices {
            device.truncate(0);
        }
    }

    /// Frees what layers with a window will not read again, for a context
    /// that may still be cut back to any position from `anchor` on. Chunks
    /// go as a whole, and the first [`HEAD_POSITIONS`] stay. The data a cut
    /// back to an earlier position needs is gone, and [`rewind`](Self::rewind)
    /// says so.
    pub fn release(&mut self, anchor: usize) {
        let anchor = anchor.min(self.len);
        let first = HEAD_POSITIONS / CHUNK_POSITIONS;
        for layer in 0..self.layers.len() {
            let window = self.windows[layer];
            if window == 0 {
                continue;
            }
            // Attention at `anchor` reads no position below this one.
            let needed = (anchor + 1).saturating_sub(window);
            let limit = needed / CHUNK_POSITIONS;
            let shape = self.layers[layer];
            for head in &mut self.heads[shape.heads()] {
                for chunk in first..limit.min(head.keys.len()) {
                    Chunk::free(&mut head.keys[chunk]);
                    Chunk::free(&mut head.values[chunk]);
                }
            }
            if limit > first {
                cut_out(
                    &mut self.valid[layer],
                    HEAD_POSITIONS..limit * CHUNK_POSITIONS,
                );
            }
        }
        for device in &mut self.devices {
            device.release(anchor);
        }
    }

    /// Whether every layer still holds what attention needs at position
    /// `len`. Returns `len` if so, and zero otherwise: the context has to be
    /// read again from its start.
    pub fn rewind(&self, len: usize) -> usize {
        for (valid, &window) in self.valid.iter().zip(&self.windows) {
            if window > 0 && !covers(valid, (len + 1).saturating_sub(window)..len) {
                return 0;
            }
        }
        len
    }

    /// What the cache stores keys and values as.
    pub fn ty(&self) -> CacheType {
        self.ty
    }

    /// The positions a layer holds, in order.
    fn held(&self, layer: usize) -> Vec<Range<usize>> {
        match self.windows[layer] {
            0 => std::iter::once(0..self.len / self.layers[layer].ratio).collect(),
            _ => self.valid[layer].clone(),
        }
    }

    /// Writes what every layer holds of the positions from `since` on, all of
    /// it from zero on.
    pub fn save_to(&self, since: usize, out: &mut Writer<'_>) -> Result<()> {
        out.u64(self.len as u64)?;
        for (layer, shape) in self.layers.iter().enumerate() {
            let device = self.devices.iter().find(|device| device.keeps(layer));
            if shape.n_heads == 0 && device.is_none() {
                continue;
            }
            let mut held = self.held(layer);
            if since > 0 {
                let first = match device {
                    Some(device) => device.changed(layer, since),
                    None => self.changed(shape, since),
                };
                held.iter_mut()
                    .for_each(|range| range.start = range.start.max(first));
                if self.windows[layer] > 0 {
                    held.retain(|range| range.start < range.end);
                }
            }
            out.u64(held.len() as u64)?;
            for range in &held {
                out.u64(range.start as u64)?;
                out.u64(range.end as u64)?;
            }
            if let Some(device) = device {
                // As the heads below would be saved.
                let pieces: Vec<_> = held.iter().cloned().flat_map(chunk_rows).collect();
                device.save(layer, &pieces, out)?;
            }
            for head in &self.heads[shape.heads()] {
                for range in &held {
                    for (chunk, rows) in chunk_rows(range.clone()) {
                        let scaled = |dim: usize| rows.start * dim..rows.end * dim;
                        if shape.packed {
                            let packed = matches!(&*head.keys[chunk], Chunk::Q4(_));
                            out.u32(u32::from(packed))?;
                        }
                        head.keys[chunk].save(scaled(shape.head_dim), out)?;
                        head.values[chunk].save(scaled(shape.value_dim), out)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The first row of a layer that is new or another one since there were
    /// `since` positions. A chunk that was packed meanwhile has other rows than
    /// it had, all of them.
    fn changed(&self, shape: &LayerShape, since: usize) -> usize {
        let rows = since / shape.ratio;
        // The one that was the next to be packed then.
        let next = rows.saturating_sub(PACK_AFTER) / CHUNK_POSITIONS;
        let head = self.heads[shape.heads()].first();
        let keys = head.and_then(|head| head.keys.get(next));
        match keys.is_some_and(|keys| keys.was_packed()) {
            true => next * CHUNK_POSITIONS,
            false => rows,
        }
    }

    /// Reads what [`save_to`](Self::save_to) wrote after the positions that are
    /// there already. It must come out at `len` positions.
    pub fn restore_from(&mut self, len: usize, input: &mut Reader<'_>) -> Result<()> {
        let since = self.len;
        if input.count(len)? != len || since > len {
            return Err(damaged());
        }
        for layer in 0..self.layers.len() {
            let shape = self.layers[layer];
            let mut devices = self.devices.iter_mut();
            let device = devices.find(|device| device.keeps(layer));
            if shape.n_heads == 0 && device.is_none() {
                continue;
            }
            // The ranges a layer holds are in order and do not touch.
            let mut held: Vec<Range<usize>> = Vec::new();
            for _ in 0..input.count(len + 1)? {
                let range = input.count(len)?..input.count(len)?;
                let after = held.last().map_or(0, |last| last.end + 1);
                if range.start < after.min(len) || range.end < range.start {
                    return Err(damaged());
                }
                held.push(range);
            }
            // They go on where the rows end that are there, or before that.
            let first = held.first().map_or(0, |range| range.start);
            let is_next = first <= since / shape.ratio;
            if self.windows[layer] == 0
                && !(is_next && held == std::slice::from_ref(&(first..len / shape.ratio)))
            {
                return Err(damaged());
            }
            if let Some(device) = device {
                device.reserve(since, len)?;
                let pieces: Vec<_> = held.iter().cloned().flat_map(chunk_rows).collect();
                device.restore(layer, &pieces, input)?;
            }
            for head in &mut self.heads[shape.heads()] {
                let chunks = shape.chunks(len);
                let (dim, value_dim) = (shape.head_dim, shape.value_dim);
                let ty = self.ty;
                let empty = |dim, rotated| Arc::new(Chunk::new(ty, 0, dim, rotated));
                head.keys.resize_with(chunks, || empty(dim, shape.rotated));
                head.values
                    .resize_with(chunks, || empty(value_dim, shape.packed));
                for range in &held {
                    for (chunk, rows) in chunk_rows(range.clone()) {
                        let scaled = |dim: usize| rows.start * dim..rows.end * dim;
                        if shape.packed && input.mark()? {
                            // Keys and values are packed together, but for
                            // values that a layer has none of.
                            let room = |dim, rotated, role| {
                                Packed::new(CHUNK_POSITIONS, dim, rotated, role, chunk)
                            };
                            let keys = room(dim, shape.rotated, Role::Keys);
                            head.keys[chunk] = Arc::new(Chunk::Q4(Arc::new(keys)));
                            if value_dim > 0 {
                                let values = room(value_dim, true, Role::Values);
                                head.values[chunk] = Arc::new(Chunk::Q4(Arc::new(values)));
                            }
                        } else if matches!(&*head.keys[chunk], Chunk::Q4(_)) {
                            // One that is there in 4 bits is not one of 8 bits.
                            return Err(damaged());
                        }
                        let keys = Arc::make_mut(&mut head.keys[chunk]);
                        keys.ensure(CHUNK_POSITIONS, shape.head_dim);
                        keys.restore(scaled(shape.head_dim), input)?;
                        let values = Arc::make_mut(&mut head.values[chunk]);
                        values.ensure(CHUNK_POSITIONS, shape.value_dim);
                        values.restore(scaled(shape.value_dim), input)?;
                    }
                }
            }
            if self.windows[layer] > 0 {
                let valid = &mut self.valid[layer];
                if let Some(first) = held.first() {
                    keep_only(valid, 0..first.start);
                }
                valid.extend(held);
                *valid = joined(std::mem::take(valid));
            }
        }
        self.len = len;
        // The last chunk of every head has room for what comes next.
        for shape in &self.layers {
            for head in &mut self.heads[shape.heads()] {
                if let (Some(keys), Some(values)) = (head.keys.last_mut(), head.values.last_mut()) {
                    Arc::make_mut(keys).ensure(CHUNK_POSITIONS, shape.head_dim);
                    Arc::make_mut(values).ensure(CHUNK_POSITIONS, shape.value_dim);
                }
            }
        }
        Ok(())
    }

    /// Removes positions `keep..keep + discard` and moves the later ones
    /// down to close the gap. `fix_key` is called with each moved key, one
    /// head at a time, so the caller can rotate it to its new position.
    ///
    /// Returns false, with nothing changed, when a layer with a window does
    /// not hold all it would need at the new length, or when a layer's rows
    /// stand for several positions, which would not line up any more. Then
    /// the tokens have to be read again.
    pub fn shift(
        &mut self,
        keep: usize,
        discard: usize,
        mut fix_key: impl FnMut(usize, &mut [f32]),
    ) -> bool {
        let len = self.len;
        let discard = discard.min(len.saturating_sub(keep));
        if discard == 0 {
            return true;
        }
        if !self.devices.is_empty() || self.layers.iter().any(|shape| shape.ratio > 1) {
            return false;
        }
        let new_len = len - discard;
        let mut moved = Vec::with_capacity(self.layers.len());
        for (valid, &window) in self.valid.iter().zip(&self.windows) {
            let ranges = shifted(valid, keep, discard);
            if window > 0 && !covers(&ranges, (new_len + 1).saturating_sub(window)..new_len) {
                return false;
            }
            moved.push(ranges);
        }
        let kernels = self.kernels;
        let whole = 0..len;
        for (layer, shape) in self.layers.iter().enumerate() {
            let (dim, value_dim) = (shape.head_dim, shape.value_dim);
            let (mut row, mut value_row) = (vec![0.0; dim], vec![0.0; value_dim]);
            let (window, valid) = (self.windows[layer], &self.valid[layer]);
            for head in &mut self.heads[shape.heads()] {
                // Moving down in increasing order never overwrites a row
                // that is still to be moved. A 16-bit key is widened to be
                // rotated and rounded again. A value comes back exactly.
                let held: &[Range<usize>] = match window {
                    0 => std::slice::from_ref(&whole),
                    _ => valid,
                };
                for range in held {
                    for from in range.start.max(keep + discard)..range.end {
                        let (source, start) = (from / CHUNK_POSITIONS, from % CHUNK_POSITIONS);
                        head.keys[source].get(start * dim, &mut row, kernels);
                        fix_key(layer, &mut row);
                        head.values[source].get(start * value_dim, &mut value_row, kernels);
                        // A layer with a window may have freed the chunk the
                        // row moves to. It then gets room again.
                        head.put(*shape, from - discard, &row, &value_row, kernels);
                    }
                }
            }
        }
        self.valid = moved;
        self.truncate(len - discard);
        true
    }

    /// Stores the key and value of `position` in `layer`. Both hold every
    /// head side by side. The position must have been reserved. A layer
    /// that keeps keys only takes an empty value. Where rows stand for
    /// several positions, `position` is the number of the row.
    pub fn write(&mut self, layer: usize, position: usize, key: &[f32], value: &[f32]) {
        let shape = self.layers[layer];
        let kernels = self.kernels;
        let heads = &mut self.heads[shape.heads()];
        for (index, head) in heads.iter_mut().enumerate() {
            head.write(shape, index, position, key, value, kernels);
        }
    }

    /// [`write`](Self::write) for the positions from `first` on, with a row
    /// of `keys` and one of `values` for each. The threads of `pool` share out
    /// the heads where there is enough to write.
    pub fn write_rows(
        &mut self,
        pool: &ThreadPool,
        layer: usize,
        first: usize,
        keys: &[f32],
        values: &[f32],
    ) {
        /// Elements that one thread writes alone.
        const ALONE: usize = 16 * 1024;
        let shape = self.layers[layer];
        let (width, value_width) = (
            shape.n_heads * shape.head_dim,
            shape.n_heads * shape.value_dim,
        );
        let kernels = self.kernels;
        let heads = HeadsAt(self.heads[shape.heads()].as_mut_ptr());
        let write = |index: usize| {
            // SAFETY: the layer has `n_heads` heads, borrowed for the whole
            // call, and each index goes to one thread.
            let head = unsafe { &mut *heads.at(index) };
            for (row, key) in keys.chunks_exact(width).enumerate() {
                let value = &values[row * value_width..][..value_width];
                head.write(shape, index, first + row, key, value, kernels);
            }
        };
        // Packing a chunk is as much work as many rows.
        let rows = keys.len() / width.max(1);
        let packs = (first..first + rows).any(|position| shape.packs_at(position));
        if keys.len() + values.len() <= ALONE && !packs {
            (0..shape.n_heads).for_each(write);
        } else {
            pool.run(shape.n_heads, &write);
        }
    }

    /// Calls `visit` with each stretch of contiguous positions in
    /// `first..end` of one head: the first position of the stretch, then
    /// its keys and values, `head_dim` and `value_dim` elements per
    /// position, in the cache's type.
    pub fn for_each_run(
        &self,
        layer: usize,
        head: usize,
        first: usize,
        end: usize,
        mut visit: impl FnMut(usize, Rows<'_>, Rows<'_>),
    ) {
        debug_assert!(
            self.windows[layer] == 0 || covers(&self.valid[layer], first..end.min(self.len)),
            "layer {layer}: positions {first}..{end} were freed"
        );
        let shape = self.layers[layer];
        let cache = &self.heads[shape.first + head];
        let (dim, value_dim) = (shape.head_dim, shape.value_dim);
        let mut position = first;
        while position < end {
            let chunk = position / CHUNK_POSITIONS;
            let run_end = end.min((chunk + 1) * CHUNK_POSITIONS);
            let offset = position % CHUNK_POSITIONS;
            let run = run_end - position;
            visit(
                position,
                cache.keys[chunk].rows(offset * dim..(offset + run) * dim),
                cache.values[chunk].rows(offset * value_dim..(offset + run) * value_dim),
            );
            position = run_end;
        }
    }

    /// [`for_each_run`](Self::for_each_run) for several ranges of positions.
    /// `visit` gets the place of a stretch among the positions of all of
    /// them.
    pub fn for_each_seen(
        &self,
        layer: usize,
        head: usize,
        ranges: &[Range<u32>],
        mut visit: impl FnMut(usize, Rows<'_>, Rows<'_>),
    ) {
        let mut before = 0;
        for range in ranges {
            let (first, end) = (range.start as usize, range.end as usize);
            self.for_each_run(layer, head, first, end, |position, keys, values| {
                visit(before + position - first, keys, values);
            });
            before += end - first;
        }
    }
}

/// The chunks that hold the positions in `range`, each with the rows of it
/// that do.
fn chunk_rows(range: Range<usize>) -> impl Iterator<Item = (usize, Range<usize>)> {
    let chunks = range.start / CHUNK_POSITIONS..range.end.div_ceil(CHUNK_POSITIONS);
    chunks.map(move |chunk| {
        let first = chunk * CHUNK_POSITIONS;
        let start = range.start.max(first) - first;
        let end = range.end.min(first + CHUNK_POSITIONS) - first;
        (chunk, start..end.max(start))
    })
}

/// Keeps only the part of `ranges` inside `within`.
fn keep_only(ranges: &mut Vec<Range<usize>>, within: Range<usize>) {
    for range in ranges.iter_mut() {
        range.start = range.start.max(within.start);
        range.end = range.end.min(within.end);
    }
    ranges.retain(|range| range.start < range.end);
}

/// Removes `cut` from `ranges`, which are sorted.
fn cut_out(ranges: &mut Vec<Range<usize>>, cut: Range<usize>) {
    let mut kept = Vec::with_capacity(ranges.len() + 1);
    for range in ranges.drain(..) {
        if range.start < cut.start {
            kept.push(range.start..range.end.min(cut.start));
        }
        if range.end > cut.end {
            kept.push(range.start.max(cut.end)..range.end);
        }
    }
    *ranges = kept;
}

/// Where `ranges` end up when positions `keep..keep + discard` go and the
/// later ones move down.
fn shifted(ranges: &[Range<usize>], keep: usize, discard: usize) -> Vec<Range<usize>> {
    let mut moved = Vec::with_capacity(ranges.len() + 1);
    for range in ranges {
        if range.start < keep {
            moved.push(range.start..range.end.min(keep));
        }
        if range.end > keep + discard {
            moved.push(range.start.max(keep + discard) - discard..range.end - discard);
        }
    }
    // What was kept before `keep` and what moved to it join up.
    joined(moved)
}

/// `ranges`, which are sorted, with those that touch each other made one.
fn joined(ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    let mut joined: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        match joined.last_mut() {
            Some(last) if last.end >= range.start => last.end = last.end.max(range.end),
            _ => joined.push(range),
        }
    }
    joined
}

/// Whether `ranges`, which are sorted, hold every position of `need`.
fn covers(ranges: &[Range<usize>], need: Range<usize>) -> bool {
    let mut at = need.start;
    for range in ranges {
        if at >= need.end {
            break;
        }
        if range.start > at {
            return false;
        }
        at = at.max(range.end);
    }
    at >= need.end
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels;

    /// A cache that stores floats exactly, so tests can read back what
    /// they wrote.
    fn exact(shapes: &[(usize, usize, usize)]) -> KvCache {
        KvCache::new(shapes, CacheType::F32, kernels::best())
    }

    /// Rows of either type as floats.
    fn floats(rows: Rows<'_>) -> Vec<f32> {
        match rows {
            Rows::F32(values) => values.to_vec(),
            Rows::F16(values) => values.iter().map(|&half| f16_to_f32(half)).collect(),
            Rows::Q8 { .. } | Rows::Q4(_) => unreachable!("no test reads these back"),
        }
    }

    #[test]
    fn caches_share_their_start_until_one_writes() {
        let (layers, heads, dim, positions) = (2, 2, 4, CHUNK_POSITIONS + 40);
        let mut first = exact(&[(heads, dim, dim); 2]);
        fill(&mut first, layers, heads, positions, dim);
        let held = |cache: &KvCache, position: usize| {
            let mut row = Vec::new();
            cache.for_each_run(1, 1, position, position + 1, |_, keys, _| {
                row = floats(keys)
            });
            row
        };
        // The start ends within the second chunk.
        let mut second = first.start(CHUNK_POSITIONS + 10).unwrap();
        assert_eq!(second.len(), CHUNK_POSITIONS + 10);
        let shared = |a: &KvCache, b: &KvCache, chunk: usize| {
            Arc::ptr_eq(&a.heads[0].keys[chunk], &b.heads[0].keys[chunk])
        };
        assert!(shared(&first, &second, 0) && shared(&first, &second, 1));
        let other = row(1, heads, 7, dim, 0.25);
        let position = CHUNK_POSITIONS + 10;
        second.reserve(position + 1);
        for layer in 0..layers {
            second.write(layer, position, &other, &other);
        }
        second.set_len(position + 1);
        // What was written to is not shared any more, and the other cache
        // still has what it had.
        assert!(shared(&first, &second, 0) && !shared(&first, &second, 1));
        assert_eq!(held(&first, position), pattern(1, 1, position, dim, 0.0));
        assert_eq!(held(&second, position), pattern(1, 1, 7, dim, 0.25));
        for same in [0, CHUNK_POSITIONS - 1, CHUNK_POSITIONS + 9] {
            assert_eq!(held(&second, same), pattern(1, 1, same, dim, 0.0));
        }
        // Clearing one leaves the other.
        first.clear();
        assert_eq!(held(&second, 3), pattern(1, 1, 3, dim, 0.0));
        assert!(second.start(position + 2).is_none());
        assert!(exact(&[(1, 2, 2)]).with_windows(vec![8]).start(0).is_none());
    }

    #[test]
    fn threads_write_what_one_writes() {
        let kernels = crate::kernels::best();
        let pool = ThreadPool::new(4);
        let mut rng = crate::testing::Rng(4);
        // The second layer keeps keys only. The rows cross into another
        // chunk, and there are enough of them for more than one thread.
        let shapes = [(5, 40, 24), (3, 128, 0)];
        let (first, rows) = (CHUNK_POSITIONS - 30, 70);
        for ty in [CacheType::F32, CacheType::F16, CacheType::Q8, CacheType::Q4] {
            let [mut one, mut many] = [0, 1].map(|_| {
                let mut kv = KvCache::new(&shapes, ty, kernels);
                kv.reserve(first + rows);
                kv
            });
            for (layer, &(heads, dim, value_dim)) in shapes.iter().enumerate() {
                let keys = rng.floats(rows * heads * dim, -1.0, 1.0);
                let values = rng.floats(rows * heads * value_dim, -1.0, 1.0);
                for row in 0..rows {
                    let key = &keys[row * heads * dim..][..heads * dim];
                    let value = &values[row * heads * value_dim..][..heads * value_dim];
                    one.write(layer, first + row, key, value);
                }
                many.write_rows(&pool, layer, first, &keys, &values);
            }
            let floats = |kv: &KvCache| {
                let mut out = Vec::new();
                for (layer, &(heads, dim, value_dim)) in shapes.iter().enumerate() {
                    for head in 0..heads {
                        kv.for_each_run(layer, head, first, first + rows, |_, keys, values| {
                            for (rows, len) in [(keys, dim), (values, value_dim.max(1))] {
                                let from = out.len();
                                out.resize(from + rows.count(len) * len, 0.0);
                                kernels.widen_rows(rows, len, &mut out[from..]);
                            }
                        });
                    }
                }
                out
            };
            let (one, many) = (floats(&one), floats(&many));
            assert!(one.iter().any(|&value| value != 0.0));
            assert!(one == many, "{ty:?}");
        }
    }

    /// Two layers of keys and values as models have them, and what was
    /// written. An element of each key is large and nearly the same for all,
    /// and the first position is unlike the others.
    struct Real {
        cache: KvCache,
        keys: Vec<Vec<f32>>,
        values: Vec<Vec<f32>>,
        rng: crate::testing::Rng,
    }

    /// Width of a key and of a value of [`Real`], whose layers have two heads.
    const WIDTHS: (usize, usize) = (64, 48);

    impl Real {
        fn new(ty: CacheType, positions: usize) -> Real {
            let shape = (2, WIDTHS.0, WIDTHS.1);
            let mut real = Real {
                cache: KvCache::new(&[shape, shape], ty, kernels::best()),
                keys: Vec::new(),
                values: Vec::new(),
                rng: crate::testing::Rng(6),
            };
            real.go_on(positions);
            real
        }

        /// Writes the positions from the present end up to `end`.
        fn go_on(&mut self, end: usize) {
            self.cache.reserve(end);
            self.keys.truncate(self.cache.len());
            self.values.truncate(self.cache.len());
            for position in self.cache.len()..end {
                let mut key = self.rng.floats(2 * WIDTHS.0, -1.0, 1.0);
                let mut value = self.rng.floats(2 * WIDTHS.1, -1.0, 1.0);
                for head in key.chunks_mut(WIDTHS.0) {
                    head[5] += 60.0;
                    head[9] += if position == 0 { 30.0 } else { 0.0 };
                }
                if position == 0 {
                    value.iter_mut().for_each(|value| *value *= 0.01);
                }
                for layer in 0..2 {
                    self.cache.write(layer, position, &key, &value);
                }
                self.keys.push(key);
                self.values.push(value);
            }
            self.cache.set_len(end);
        }

        /// How many of the chunks of each head are packed.
        fn packed(&self) -> usize {
            let of = |chunks: &[Arc<Chunk>]| {
                let packed = chunks
                    .iter()
                    .filter(|chunk| matches!(***chunk, Chunk::Q4(_)));
                packed.count()
            };
            let head = &self.cache.heads[0];
            for other in &self.cache.heads {
                assert_eq!(of(&other.keys), of(&head.keys));
                assert_eq!(of(&other.values), of(&head.keys));
            }
            of(&head.keys)
        }

        /// How far the keys and the values of `position` are from what was
        /// written, at most, relative to the size of what a key has besides
        /// its large element, and of a value.
        fn error(&self, position: usize) -> (f32, f32) {
            let kernels = kernels::best();
            let distance = |cached: &[f32], written: &[f32], size: f32| {
                let error = cached.iter().zip(written).map(|(a, b)| (a - b).powi(2));
                error.sum::<f32>().sqrt() / size
            };
            let (chunk, row) = (position / CHUNK_POSITIONS, position % CHUNK_POSITIONS);
            let mut worst = (0.0f32, 0.0f32);
            for (index, head) in self.cache.heads.iter().enumerate() {
                let of = |all: &[f32], len: usize| all[index % 2 * len..][..len].to_vec();
                let key = of(&self.keys[position], WIDTHS.0);
                let value = of(&self.values[position], WIDTHS.1);
                let (mut own_key, mut own_value) = (key.clone(), value.clone());
                head.keys[chunk].get(row * WIDTHS.0, &mut own_key, kernels);
                head.values[chunk].get(row * WIDTHS.1, &mut own_value, kernels);
                let size = value.iter().map(|v| v * v).sum::<f32>().sqrt();
                worst.0 = worst.0.max(distance(&own_key, &key, 4.6));
                worst.1 = worst.1.max(distance(&own_value, &value, size));
            }
            worst
        }

        /// The largest of these errors among `positions`.
        fn worst(&self, positions: Range<usize>) -> (f32, f32) {
            let errors = positions.map(|position| self.error(position));
            errors.fold((0.0, 0.0), |a, b| (a.0.max(b.0), a.1.max(b.1)))
        }

        /// The mean of these errors among `positions`.
        fn mean(&self, positions: Range<usize>) -> (f32, f32) {
            let n = positions.len() as f32;
            let errors = positions.map(|position| self.error(position));
            errors.fold((0.0, 0.0), |a, b| (a.0 + b.0 / n, a.1 + b.1 / n))
        }
    }

    #[test]
    fn full_chunks_are_packed_once_others_follow() {
        let mut real = Real::new(CacheType::Q4, CHUNK_POSITIONS + PACK_AFTER - 1);
        assert_eq!(real.packed(), 0);
        let open = real.cache.allocated_bytes();
        real.go_on(CHUNK_POSITIONS + PACK_AFTER);
        assert_eq!(real.packed(), 1);
        // Half a byte an element and two for 32 of them, where there were 1
        // and 4. The mean of the keys and the first rows are little.
        let whole = 4 * CHUNK_POSITIONS * (WIDTHS.0 * 36 / 32 + WIDTHS.1 + 2 * 4);
        assert_eq!(open, 2 * whole);
        let packed = 4 * CHUNK_POSITIONS * (WIDTHS.0 * 18 / 32 + 2 * 18);
        let extra = 4 * (4 * WIDTHS.0 + KEPT_ROWS * (WIDTHS.0 * 36 / 32 + WIDTHS.1 + 2 * 4));
        assert_eq!(real.cache.allocated_bytes(), whole + packed + extra);

        real.go_on(3 * CHUNK_POSITIONS + 10);
        assert_eq!(real.packed(), 2);
        // The first rows and the last chunks have 8 bits. A key is 60 long,
        // which 8 bits see and 4 bits do not, for the mean is gone.
        let (key, value) = real.worst(0..KEPT_ROWS);
        assert!(key < 0.06 && value < 0.01, "{key} {value}");
        let (key, value) = real.worst(2 * CHUNK_POSITIONS..3 * CHUNK_POSITIONS + 10);
        assert!(key < 0.06 && value < 0.01, "{key} {value}");
        let (key, value) = real.worst(KEPT_ROWS..2 * CHUNK_POSITIONS);
        assert!(key > 0.06 && key < 0.13, "{key}");
        assert!(value > 0.05 && value < 0.13, "{value}");
    }

    #[test]
    fn a_packed_chunk_opens_to_be_written_to() {
        let mut real = Real::new(CacheType::Q4, 600);
        assert_eq!(real.packed(), 2);
        let start = real.cache.start(600).unwrap();
        // Into the middle of the second chunk.
        real.cache.truncate(400);
        assert_eq!(real.packed(), 2);
        real.go_on(401);
        assert_eq!(real.packed(), 1);
        let (key, value) = real.error(400);
        assert!(key < 0.06 && value < 0.01, "{key} {value}");
        // What was packed is as near as before.
        let (key, value) = real.worst(CHUNK_POSITIONS..400);
        assert!(key < 0.14 && value < 0.14, "{key} {value}");
        // It is packed again when others follow, and rounded a second time.
        real.go_on(600);
        assert_eq!(real.packed(), 2);
        let (key, value) = real.worst(CHUNK_POSITIONS..512);
        assert!(key < 0.18 && value < 0.18, "{key} {value}");
        // The other cache keeps what it had.
        let other = Real {
            cache: start,
            ..Real::new(CacheType::Q4, 600)
        };
        let (key, value) = other.worst(KEPT_ROWS..512);
        assert!(key < 0.13 && value < 0.13, "{key} {value}");
    }

    /// The requests of a server often share a start that ends within a chunk.
    /// Each opens the chunk to write its answer, and packs it again.
    #[test]
    fn a_start_that_many_answers_share_does_not_wear_down() {
        let mut real = Real::new(CacheType::Q4, 600);
        let shared = CHUNK_POSITIONS + 100;
        let once = real.worst(KEPT_ROWS..shared);
        let answer = shared..2 * CHUNK_POSITIONS;
        let before = real.mean(answer.clone());
        for _ in 0..40 {
            real.cache.truncate(shared);
            real.go_on(600);
            assert_eq!(real.packed(), 2);
        }
        assert_eq!(real.worst(KEPT_ROWS..shared), once);
        // The answers are as near as ever.
        let after = real.mean(answer);
        assert!(after.0 < 1.05 * before.0 && after.1 < 1.05 * before.1);
        // One that shares nothing starts anew.
        real.cache.truncate(CHUNK_POSITIONS);
        real.go_on(600);
        let anew = real.mean(CHUNK_POSITIONS..2 * CHUNK_POSITIONS);
        assert!(anew.0 < 1.05 * before.0 && anew.1 < 1.05 * before.1);
    }

    #[test]
    fn packed_chunks_shift_and_come_back_from_a_file() {
        let mut real = Real::new(CacheType::Q4, 900);
        assert_eq!(real.packed(), 3);
        let mut file = Vec::new();
        real.cache.save_to(0, &mut Writer::over(&mut file)).unwrap();
        let mut again = Real::new(CacheType::Q4, 0);
        let mut input = &file[..];
        again
            .cache
            .restore_from(900, &mut Reader::over(&mut input))
            .unwrap();
        assert!(input.is_empty());
        (again.keys, again.values) = (real.keys.clone(), real.values.clone());
        assert_eq!(again.packed(), 3);
        assert_eq!(again.worst(0..900), real.worst(0..900));
        // A file that says anything else than packed or not is refused.
        let mark = 8 + 8 + 16;
        assert_eq!(file[mark..mark + 4], [1, 0, 0, 0]);
        file[mark] = 2;
        let mut broken = Real::new(CacheType::Q4, 0);
        let mut input = &file[..];
        assert!(
            broken
                .cache
                .restore_from(900, &mut Reader::over(&mut input))
                .is_err()
        );

        // Without 300 positions behind the first 100.
        assert!(real.cache.shift(100, 300, |_, _| {}));
        real.keys.drain(100..400);
        real.values.drain(100..400);
        assert_eq!((real.cache.len(), real.packed()), (600, 2));
        let (key, value) = real.worst(0..KEPT_ROWS);
        assert!(key < 0.06 && value < 0.01, "{key} {value}");
        let (key, value) = real.worst(KEPT_ROWS..600);
        assert!(key < 0.18 && value < 0.18, "{key} {value}");
    }

    #[test]
    fn values_round_to_the_nearest_of_their_group() {
        let kernels = crate::kernels::best();
        let mut rng = crate::testing::Rng(3);
        for len in [1, 5, 32, 64, 80, 96, 300, 512] {
            let values = rng.floats(len, -3.0, 3.0);
            let mut bytes = vec![0i8; len];
            let mut scales = vec![0.0f32; len.div_ceil(Q8_GROUP)];
            let mut back = vec![0.0f32; len];
            kernels.to_q8(&values, &mut scales, &mut bytes, false);
            for (group, values) in values.chunks(Q8_GROUP).enumerate() {
                let largest = values.iter().fold(0.0f32, |max, v| max.max(v.abs()));
                assert!((scales[group] * 127.0 - largest).abs() < 1e-5);
            }
            from_q8(&bytes, &scales, &mut back, false);
            for (index, (value, back)) in values.iter().zip(&back).enumerate() {
                let error = (value - back).abs();
                assert!(
                    error <= scales[index / Q8_GROUP] * 0.5001,
                    "{value} became {back}"
                );
            }
            // Rotated they come back as near, over all.
            kernels.to_q8(&values, &mut scales, &mut bytes, true);
            from_q8(&bytes, &scales, &mut back, true);
            let error: f32 = values.iter().zip(&back).map(|(a, b)| (a - b).powi(2)).sum();
            let size: f32 = values.iter().map(|value| value * value).sum();
            assert!(error < 1e-4 * size, "{len}: {error} of {size}");
        }
        // One that stands out wipes out its neighbors, but not when the row
        // is rotated first.
        let mut values = vec![0.01f32; 64];
        values[5] = 1.0;
        for rotated in [false, true] {
            let (mut bytes, mut scales) = (vec![0i8; 64], vec![0.0f32; 2]);
            let mut back = vec![0.0f32; 64];
            kernels.to_q8(&values, &mut scales, &mut bytes, rotated);
            from_q8(&bytes, &scales, &mut back, rotated);
            let error: f32 = values.iter().zip(&back).map(|(a, b)| (a - b).powi(2)).sum();
            assert_eq!(error.sqrt() < 0.005, rotated, "{error}");
        }
        // Zeros have no scale to divide by.
        let (mut bytes, mut scales) = ([9i8; 4], [7.0f32]);
        kernels.to_q8(&[0.0; 4], &mut scales, &mut bytes, true);
        assert_eq!((bytes, scales), ([0; 4], [0.0]));
    }

    /// A recognizable vector for a layer, head and position.
    fn pattern(layer: usize, head: usize, position: usize, dim: usize, offset: f32) -> Vec<f32> {
        (0..dim)
            .map(|i| (layer * 1_000_000 + head * 100_000 + position * 10 + i) as f32 + offset)
            .collect()
    }

    /// The key or value of every head of a position, side by side.
    fn row(layer: usize, heads: usize, position: usize, dim: usize, offset: f32) -> Vec<f32> {
        (0..heads)
            .flat_map(|head| pattern(layer, head, position, dim, offset))
            .collect()
    }

    fn fill(cache: &mut KvCache, layers: usize, heads: usize, positions: usize, dim: usize) {
        cache.reserve(positions);
        for layer in 0..layers {
            for position in 0..positions {
                let key = row(layer, heads, position, dim, 0.0);
                let value = row(layer, heads, position, dim, 0.5);
                cache.write(layer, position, &key, &value);
            }
        }
        cache.set_len(positions);
    }

    #[test]
    fn written_positions_read_back_across_chunks() {
        let (layers, heads, dim, positions) = (2, 3, 4, CHUNK_POSITIONS * 2 + 17);
        let mut cache = exact(&[(heads, dim, dim); 2]);
        assert_eq!(cache.len(), 0);
        fill(&mut cache, layers, heads, positions, dim);
        assert_eq!(cache.len(), positions);

        for layer in 0..layers {
            for head in 0..heads {
                let mut seen = 0;
                cache.for_each_run(layer, head, 0, positions, |first, keys, values| {
                    let (keys, values) = (floats(keys), floats(values));
                    assert_eq!(first, seen);
                    for (i, (key, value)) in keys
                        .chunks_exact(dim)
                        .zip(values.chunks_exact(dim))
                        .enumerate()
                    {
                        assert_eq!(key, pattern(layer, head, first + i, dim, 0.0));
                        assert_eq!(value, pattern(layer, head, first + i, dim, 0.5));
                    }
                    seen += keys.len() / dim;
                });
                assert_eq!(seen, positions);
            }
        }
    }

    #[test]
    fn runs_respect_the_requested_window() {
        let dim = 2;
        let mut cache = exact(&[(2, dim, dim)]);
        fill(&mut cache, 1, 2, CHUNK_POSITIONS + 10, dim);
        let mut runs = Vec::new();
        cache.for_each_run(
            0,
            1,
            CHUNK_POSITIONS - 3,
            CHUNK_POSITIONS + 4,
            |first, keys, _| {
                let keys = floats(keys);
                runs.push((first, keys.len() / dim));
                assert_eq!(&keys[..dim], pattern(0, 1, first, dim, 0.0));
            },
        );
        assert_eq!(runs, [(CHUNK_POSITIONS - 3, 3), (CHUNK_POSITIONS, 4)]);
        cache.for_each_run(0, 0, 5, 5, |_, _, _| panic!("an empty window has no runs"));
    }

    #[test]
    fn memory_follows_the_filled_length() {
        let (layers, heads, dim) = (3, 2, 4);
        let mut cache = exact(&[(heads, dim, dim); 3]);
        assert_eq!(cache.allocated_bytes(), 0);
        fill(&mut cache, layers, heads, 1, dim);
        let one_chunk = layers * heads * 2 * CHUNK_POSITIONS * dim * 4;
        assert_eq!(cache.allocated_bytes(), one_chunk);
        fill(&mut cache, layers, heads, CHUNK_POSITIONS + 1, dim);
        assert_eq!(cache.allocated_bytes(), 2 * one_chunk);

        cache.truncate(CHUNK_POSITIONS);
        assert_eq!(cache.len(), CHUNK_POSITIONS);
        assert_eq!(cache.allocated_bytes(), one_chunk);
        // Truncating never grows the cache.
        cache.truncate(CHUNK_POSITIONS * 5);
        assert_eq!(cache.len(), CHUNK_POSITIONS);
        cache.truncate(0);
        assert_eq!(cache.allocated_bytes(), 0);
    }

    #[test]
    fn layers_take_turns_when_there_is_one_batch() {
        // Two shapes among five layers.
        let shapes = [(2, 4, 4), (2, 6, 6), (2, 4, 4), (2, 4, 4), (2, 6, 6)];
        let mut cache = KvCache::for_one_batch(&shapes, CacheType::F32, kernels::best());
        cache.reserve(20);
        let held = 2 * 2 * CHUNK_POSITIONS * (4 + 6) * 4;
        assert_eq!(cache.allocated_bytes(), held);
        for (layer, &(heads, dim, _)) in shapes.iter().enumerate() {
            for position in 0..20 {
                let key = row(layer, heads, position, dim, 0.0);
                let value = row(layer, heads, position, dim, 0.5);
                cache.write(layer, position, &key, &value);
            }
            cache.for_each_run(layer, 1, 3, 20, |first, keys, values| {
                let (keys, values) = (floats(keys), floats(values));
                assert_eq!(&keys[..dim], pattern(layer, 1, first, dim, 0.0));
                assert_eq!(&values[..dim], pattern(layer, 1, first, dim, 0.5));
            });
        }
        cache.set_len(20);
        cache.clear();
        assert_eq!(cache.allocated_bytes(), 0);
    }

    #[test]
    fn shifting_closes_the_gap() {
        let mut cache = exact(&[(1, 2, 2), (0, 0, 0)]);
        let positions = CHUNK_POSITIONS + 10;
        cache.reserve(positions);
        for position in 0..positions {
            let value = position as f32;
            cache.write(0, position, &[value, -value], &[value, value]);
        }
        cache.set_len(positions);
        // Drop positions 3 to 102. Every moved key is marked.
        cache.shift(3, 100, |layer, key| {
            assert_eq!(layer, 0);
            key[1] = 1.0;
        });
        assert_eq!(cache.len(), positions - 100);
        let mut seen = Vec::new();
        cache.for_each_run(0, 0, 0, cache.len(), |_, keys, values| {
            let (keys, values) = (floats(keys), floats(values));
            for (key, value) in keys.chunks_exact(2).zip(values.chunks_exact(2)) {
                seen.push((key[0], key[1], value[0]));
            }
        });
        assert_eq!(seen[2], (2.0, -2.0, 2.0));
        assert_eq!(seen[3], (103.0, 1.0, 103.0));
        assert_eq!(
            seen.last(),
            Some(&((positions - 1) as f32, 1.0, (positions - 1) as f32))
        );
    }

    /// A cache of one head whose layer looks back `window` positions, filled
    /// with `positions` recognizable rows.
    fn windowed(window: usize, positions: usize, dim: usize) -> KvCache {
        let mut cache = exact(&[(1, dim, dim)]).with_windows(vec![window]);
        cache.reserve(positions);
        for position in 0..positions {
            cache.write(
                0,
                position,
                &pattern(0, 0, position, dim, 0.0),
                &pattern(0, 0, position, dim, 0.5),
            );
        }
        cache.set_len(positions);
        cache
    }

    #[test]
    fn a_window_frees_what_falls_behind_it() {
        let (dim, window, len) = (2, 300, 2000);
        let mut cache = windowed(window, len, dim);
        let full = cache.allocated_bytes();
        cache.release(len);
        // The window reaches back to 1701. Whole chunks before it go, and
        // the first stays: 1 to 5 of 8.
        assert_eq!(
            cache.allocated_bytes(),
            full - 5 * 2 * CHUNK_POSITIONS * dim * 4
        );
        // What is left reads back as it was written.
        let mut seen = 0;
        cache.for_each_run(0, 0, 1701, len, |first, keys, _| {
            let keys = floats(keys);
            assert_eq!(&keys[..dim], pattern(0, 0, first, dim, 0.0));
            seen += keys.len() / dim;
        });
        assert_eq!(seen, len - 1701);

        // Cutting back only works where the window's data is still held: in
        // the head, or close enough to the end.
        assert_eq!(cache.rewind(len), len);
        assert_eq!(cache.rewind(1999), 1999);
        // At 1835 the window starts at 1536, where the tail starts.
        assert_eq!(cache.rewind(1835), 1835);
        assert_eq!(cache.rewind(1834), 0, "needs a freed position");
        assert_eq!(cache.rewind(0), 0);
        assert_eq!(cache.rewind(200), 200, "the head is kept");
        assert_eq!(cache.rewind(257), 0, "past the head");

        // Releasing again, or for a smaller context, frees nothing more.
        let left = cache.allocated_bytes();
        cache.release(len);
        assert_eq!(cache.allocated_bytes(), left);
        cache.release(100);
        assert_eq!(cache.allocated_bytes(), left);
    }

    #[test]
    fn writing_past_a_gap_starts_a_new_range() {
        let (dim, window) = (2, 4);
        let mut cache = windowed(window, 1000, dim);
        cache.release(1000);
        // Cut back to the head, then grow again past the freed part.
        assert_eq!(cache.rewind(200), 200);
        cache.truncate(200);
        for position in 200..700 {
            cache.reserve(position + 1);
            cache.write(
                0,
                position,
                &pattern(1, 0, position, dim, 0.0),
                &pattern(1, 0, position, dim, 0.5),
            );
            cache.set_len(position + 1);
        }
        assert_eq!(cache.rewind(700), 700);
        cache.release(700);
        assert_eq!(cache.rewind(700), 700);
        cache.for_each_run(0, 0, 650, 700, |first, keys, _| {
            assert_eq!(&floats(keys)[..dim], pattern(1, 0, first, dim, 0.0));
        });
    }

    #[test]
    fn a_shift_works_where_the_window_data_is_held() {
        let (dim, window, len) = (2, 4, 1000);
        let mut cache = windowed(window, len, dim);
        cache.release(len);
        // Freed is 256 to 767. Dropping 300 positions after the first 2
        // moves the tail down, and the new end keeps its window.
        assert!(cache.shift(2, 300, |_, key| key[0] += 0.25));
        assert_eq!(cache.len(), 700);
        assert_eq!(cache.rewind(700), 700);
        let mut seen = Vec::new();
        cache.for_each_run(0, 0, 697, 700, |first, keys, values| {
            let (keys, values) = (floats(keys), floats(values));
            for (index, (key, value)) in keys
                .chunks_exact(dim)
                .zip(values.chunks_exact(dim))
                .enumerate()
            {
                let old = first + index + 300;
                assert_eq!(key[0], pattern(0, 0, old, dim, 0.0)[0] + 0.25);
                assert_eq!(key[1], pattern(0, 0, old, dim, 0.0)[1]);
                assert_eq!(value, pattern(0, 0, old, dim, 0.5));
                seen.push(old);
            }
        });
        assert_eq!(seen, [997, 998, 999]);

        // A shift that would leave the window short of data changes nothing.
        let mut cache = windowed(300, 2000, dim);
        cache.release(2000);
        let before = cache.allocated_bytes();
        assert!(!cache.shift(1000, 800, |_, _| panic!("nothing moves")));
        assert_eq!((cache.len(), cache.allocated_bytes()), (2000, before));
        assert_eq!(cache.rewind(1999), 1999);
        // A shift whose window stays inside the tail works.
        assert!(cache.shift(0, 1000, |_, _| {}));
        assert_eq!(cache.len(), 1000);
    }

    #[test]
    fn layers_can_differ_or_have_no_cache() {
        // A wide layer, a layer without a cache, and a narrow one.
        let mut cache = exact(&[(1, 8, 8), (0, 0, 0), (2, 4, 4)]);
        cache.reserve(1);
        cache.write(0, 0, &[1.0; 8], &[2.0; 8]);
        cache.write(2, 0, &[3.0; 8], &[4.0; 8]);
        cache.set_len(1);
        cache.for_each_run(0, 0, 0, 1, |_, keys, values| {
            let (keys, values) = (floats(keys), floats(values));
            assert_eq!((keys, values), (vec![1.0; 8], vec![2.0; 8]));
        });
        cache.for_each_run(2, 1, 0, 1, |_, keys, values| {
            let (keys, values) = (floats(keys), floats(values));
            assert_eq!((keys, values), (vec![3.0; 4], vec![4.0; 4]));
        });
        // Three heads of eight or four floats, keys and values.
        assert_eq!(
            cache.allocated_bytes(),
            2 * CHUNK_POSITIONS * (8 + 4 + 4) * 4
        );
    }

    #[test]
    fn rows_can_stand_for_several_positions() {
        // Rows for every position, and for every four of them.
        let mut cache = exact(&[(1, 2, 0), (1, 3, 0)]).with_ratios([1, 4]);
        let positions = 4 * CHUNK_POSITIONS + 6;
        cache.reserve(positions);
        for position in 0..positions {
            cache.write(0, position, &[position as f32; 2], &[]);
            if (position + 1) % 4 == 0 {
                cache.write(1, position / 4, &[(position / 4) as f32; 3], &[]);
            }
        }
        cache.set_len(positions);
        // Five chunks of the first, and two for the 257 rows of the second.
        let bytes = |floats: usize| CHUNK_POSITIONS * floats * 4;
        assert_eq!(cache.allocated_bytes(), bytes(5 * 2 + 2 * 3));
        let whole = 0..CHUNK_POSITIONS + 1;
        assert_eq!(cache.held(1), std::slice::from_ref(&whole));
        assert!(!cache.shift(4, 8, |_, _| panic!("nothing moves")));
        // A row goes once any of its positions does.
        cache.truncate(4 * CHUNK_POSITIONS + 3);
        assert_eq!(cache.allocated_bytes(), bytes(5 * 2 + 3));
        let mut seen = Vec::new();
        cache.for_each_run(1, 0, 254, 256, |first, rows, _| {
            seen.push((first, floats(rows)));
        });
        assert_eq!(
            seen,
            [(254, vec![254.0, 254.0, 254.0, 255.0, 255.0, 255.0])]
        );
        let start = cache.start(CHUNK_POSITIONS).unwrap();
        assert_eq!(start.allocated_bytes(), bytes(2 + 3));
    }

    #[test]
    fn values_can_be_narrower_than_keys_or_absent() {
        // A layer that keeps keys only, as latent attention does, and one
        // whose two heads have values half as wide as their keys.
        let mut cache = exact(&[(1, 6, 0), (2, 4, 2)]);
        let positions = CHUNK_POSITIONS + 5;
        cache.reserve(positions);
        for position in 0..positions {
            let p = position as f32;
            cache.write(0, position, &[p; 6], &[]);
            let values = [p + 0.5, p + 0.5, -p - 0.5, -p - 0.5];
            cache.write(1, position, &[p, p, p, p, -p, -p, -p, -p], &values);
        }
        cache.set_len(positions);
        // Keys only: six floats, then nothing, per position.
        assert_eq!(
            cache.allocated_bytes(),
            2 * CHUNK_POSITIONS * (6 + 2 * (4 + 2)) * 4
        );
        // Drop positions 2 to 101. Every moved key is marked.
        cache.shift(2, 100, |_, key| key[0] += 1000.0);
        let mut seen = Vec::new();
        cache.for_each_run(0, 0, 0, cache.len(), |first, keys, values| {
            let (keys, values) = (floats(keys), floats(values));
            assert!(values.is_empty());
            for (index, key) in keys.chunks_exact(6).enumerate() {
                seen.push((first + index, key[0], key[5]));
            }
        });
        assert_eq!(seen.len(), positions - 100);
        assert_eq!(seen[1], (1, 1.0, 1.0));
        assert_eq!(seen[2], (2, 1102.0, 102.0));
        cache.for_each_run(1, 1, 0, cache.len(), |first, keys, values| {
            let (keys, values) = (floats(keys), floats(values));
            for (index, (key, value)) in
                keys.chunks_exact(4).zip(values.chunks_exact(2)).enumerate()
            {
                let p = (if first + index < 2 {
                    first + index
                } else {
                    first + index + 100
                }) as f32;
                let moved = if first + index < 2 { 0.0 } else { 1000.0 };
                assert_eq!(key, [-p + moved, -p, -p, -p]);
                assert_eq!(value, [-p - 0.5, -p - 0.5]);
            }
        });
    }

    #[test]
    fn half_caches_round_to_nearest_and_halve_the_memory() {
        let shapes = [(2, 4, 4), (0, 0, 0)];
        let mut half = KvCache::new(&shapes, CacheType::F16, kernels::best());
        let mut full = exact(&shapes);
        let key = [1.0, -0.5, 1.0 + 1.0 / 4096.0, 65504.0, 3.0, 1e-3, -2.0, 0.1];
        let value = [0.25, 7.0, -7.0, 0.0, 1.0, 2.0, 3.0, 4.0];
        for cache in [&mut half, &mut full] {
            cache.reserve(3);
            for position in 0..3 {
                cache.write(0, position, &key, &value);
            }
            cache.set_len(3);
        }
        assert_eq!(half.allocated_bytes() * 2, full.allocated_bytes());
        half.for_each_run(0, 1, 0, 3, |_, keys, values| {
            let (keys, values) = (floats(keys), floats(values));
            for (got, want) in keys.iter().zip(key[4..].iter().cycle()) {
                assert_eq!(*got, f16_to_f32(crate::tensor::f16::f32_to_f16(*want)));
            }
            assert_eq!(values, [1.0, 2.0, 3.0, 4.0].repeat(3));
        });
        // Shifting keeps values exactly and rounds rotated keys again.
        half.shift(0, 1, |_, key| key.iter_mut().for_each(|k| *k *= 2.0));
        assert_eq!(half.len(), 2);
        half.for_each_run(0, 0, 0, 2, |_, keys, values| {
            let (keys, values) = (floats(keys), floats(values));
            assert_eq!(keys[0], 2.0);
            assert_eq!(values, [0.25, 7.0, -7.0, 0.0].repeat(2));
        });
    }
}
