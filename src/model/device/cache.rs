//! The key/value cache of the layers that a device runs.
//!
//! It grows as the CPU's does (`kv.rs`), by 256 positions at a time, which
//! are a page here: the keys and values of all layers whose attention looks
//! back equally far. Shaders find the pages through a table of addresses, so
//! a page stays where it is when the cache grows, and conversations that
//! begin with the same tokens can share pages.
//!
//! Keys and values are half floats, or 8-bit integers as the CPU has them. Those
//! have a scale for every 32, and the scales of a layer follow its integers.
//!
//! In a cache of 4-bit integers a page has 8 bits while it is written. Once it is full
//! and some rows follow, the device packs it into a smaller one, as the CPU does with a
//! chunk, and the larger one takes the rows after it. So a prompt needs a few large
//! pages at a time. They and the small ones are set apart before the prompt is read,
//! since nothing may fail in the middle of that.
//!
//! A page that fills up within a step is packed when the next one begins. The CPU packs
//! it at once, so that the rows of a long step see less of it there than here. In steps
//! that [`rows_alike`](crate::model::kv::KvCache::rows_alike) allows, both do the same.
//!
//! The states of the convolutions and recurrent blocks are kept beside it
//! (`states.rs`).

use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard};

use super::states::{StateLayout, States};
use crate::error::Result;
use crate::gpu::Backend;
use crate::gpu::program::{CONSTANTS, Dispatch, Groups, Kernel, Place, Program, Push, Span};
use crate::kernels::{Q4_BYTES, Q8_GROUP};
use crate::model::kv::{CHUNK_POSITIONS, CacheType, HEAD_POSITIONS, KEPT_ROWS, PACK_AFTER};
use crate::model::state::{Reader, Writer, damaged};

/// A device that the sessions of a model share.
pub type SharedDevice = Arc<Mutex<Box<dyn Backend>>>;

/// Locks a device. A thread that panicked with it left it in a state that
/// the next program can start from.
pub fn lock(device: &SharedDevice) -> MutexGuard<'_, Box<dyn Backend>> {
    device
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// What a page has its rows as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// Half floats or 8-bit integers. Such a page can be written to.
    Open,
    /// 4-bit integers.
    Packed,
    /// The same with its first rows in 8 bits, at the start of a context.
    First,
}

impl Form {
    /// What page `index` of a context becomes when it is packed.
    fn packed(index: usize) -> Form {
        match index {
            0 => Form::First,
            _ => Form::Packed,
        }
    }
}

/// How many pages from the first on are packed before a step writes positions
/// `start..end`: those that are full by then, and have [`PACK_AFTER`] rows after them at
/// the end of it.
fn packed_before(start: usize, end: usize) -> usize {
    let followed = end.saturating_sub(PACK_AFTER) / CHUNK_POSITIONS;
    followed.min(start / CHUNK_POSITIONS)
}

/// The most pages that are written to, or wait to be packed, at once while positions
/// `start..end` are written in steps of at most `rows`. Ones that were full before do not
/// count.
fn open_at_once(start: usize, end: usize, rows: usize) -> usize {
    let pages = end.div_ceil(CHUNK_POSITIONS) - start / CHUNK_POSITIONS;
    // A step may begin with the last row of a page. And a full page waits for others to
    // follow it.
    let most = (CHUNK_POSITIONS - 1 + rows).div_ceil(CHUNK_POSITIONS);
    pages.min(most.max(2))
}

/// The shape of what a layer keeps.
#[derive(Clone, Copy, Debug)]
pub struct LayerShape {
    pub layer: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// How far back its readers look. Zero for all the way.
    pub window: usize,
    /// Whether it keeps values. Latent attention reads them out of its keys.
    pub values: bool,
    /// What it keeps them as: half floats, or integers of 8 or 4 bits.
    pub ty: CacheType,
}

impl LayerShape {
    /// Bytes of the layer's keys and values for `positions` tokens that are read in steps
    /// of at most `rows`.
    pub fn bytes_for(&self, positions: usize, rows: usize) -> u64 {
        let (open, packed) = match self.ty {
            CacheType::Q4 => (
                open_at_once(0, positions, rows),
                packed_before(positions, positions),
            ),
            _ => (positions.div_ceil(CHUNK_POSITIONS), 0),
        };
        let first = packed.min(1);
        open as u64 * self.bytes(Form::Open)
            + first as u64 * self.bytes(Form::First)
            + (packed - first) as u64 * self.bytes(Form::Packed)
    }

    /// Bytes of the layer's keys and values at 256 positions.
    fn bytes(&self, form: Form) -> u64 {
        let rows = self.parts().len() * CHUNK_POSITIONS;
        let bytes = match form {
            Form::Open => rows * (self.row_bytes() + 4 * self.groups()),
            Form::Packed => self.centers() + self.heads * 4 * self.width(),
            Form::First => {
                let rows = self.parts().len() * KEPT_ROWS;
                let packed = self.bytes(Form::Packed) as usize;
                packed + rows * (self.width() + 4 * self.groups())
            }
        };
        bytes as u64
    }

    /// The constants of the shader that packs the layer's rows, or opens them again.
    fn packing(&self, opens: bool) -> [u32; CONSTANTS] {
        let mut constants = [0; CONSTANTS];
        constants[1] = self.head_dim as u32;
        constants[3] = u32::from(opens);
        constants
    }

    /// Elements of a key or a value with its padding.
    fn width(&self) -> usize {
        self.head_dim.next_multiple_of(16)
    }

    /// Bytes before what was taken out of the keys, in the layer's part of a packed page:
    /// its 4-bit integers and their scales.
    fn centers(&self) -> usize {
        let groups = self.parts().len() * CHUNK_POSITIONS * self.groups();
        groups * (Q4_BYTES + 2)
    }

    /// Bytes of a key or a value without its scales. Heads are padded to whole tiles of 16
    /// elements.
    fn row_bytes(&self) -> usize {
        self.width() * self.element()
    }

    /// Bytes of an element, in an open page.
    fn element(&self) -> usize {
        match self.ty {
            CacheType::Q8 | CacheType::Q4 => 1,
            _ => 2,
        }
    }

    /// Scales of a key or a value.
    fn groups(&self) -> usize {
        match self.ty {
            CacheType::Q8 | CacheType::Q4 => self.head_dim.div_ceil(Q8_GROUP),
            _ => 0,
        }
    }

    /// The parts of a page that the layer has, by the heads they are for:
    /// the keys of every head, and then, as if they were more heads, the
    /// values, where it keeps them.
    fn parts(&self) -> Range<usize> {
        match self.values {
            true => 0..2 * self.heads,
            false => 0..self.heads,
        }
    }

    /// The parts of a page that are for head `head`.
    fn parts_of(&self, head: usize) -> impl Iterator<Item = usize> {
        let parts = self.parts();
        let of_head = [head, self.heads + head].into_iter();
        of_head.filter(move |part| parts.contains(part))
    }
}

impl LayerShape {
    /// Where some rows of a part are in the layer's part of a page, piece by piece, in
    /// the order in which the CPU's cache writes them: the scales of all of them, and then
    /// the elements. The keys of head `part` come first, and then, as if they were
    /// more heads, the values.
    fn pieces(&self, part: usize, form: Form, rows: &Range<usize>) -> Vec<Range<usize>> {
        if form != Form::Open {
            return self.packed_pieces(part, form);
        }
        let scales = 4 * self.groups();
        let first = self.parts().len() * CHUNK_POSITIONS * self.row_bytes();
        let first = first + part * CHUNK_POSITIONS * scales;
        let scales = first + rows.start * scales..first + rows.end * scales;
        let mut pieces = Vec::with_capacity(1 + rows.len() * self.head_dim.div_ceil(16));
        pieces.push(scales);
        let element = self.element();
        for slot in rows.clone() {
            let tiles = (part * CHUNK_POSITIONS + slot / 16 * 16) * self.row_bytes();
            for column in (0..self.head_dim).step_by(16) {
                let start = tiles + (column * 16 + slot % 16 * 16) * element;
                let count = (self.head_dim - column).min(16);
                pieces.push(start..start + count * element);
            }
        }
        pieces
    }

    /// The same for all rows of a part of a packed page: its integers, their scales, what
    /// was taken out of the keys, and the first rows of a context with their scales.
    /// `chunks.glsl` has the same places.
    fn packed_pieces(&self, part: usize, form: Form) -> Vec<Range<usize>> {
        let (width, groups, parts) = (self.width(), self.groups(), self.parts().len());
        let each = CHUNK_POSITIONS * groups;
        let after = |start: usize, bytes: usize| start..start + bytes;
        let scales = parts * each * Q4_BYTES;
        let mut pieces = vec![
            after(part * each * Q4_BYTES, each * Q4_BYTES),
            after(scales + part * each * 2, each * 2),
        ];
        if part < self.heads {
            let start = self.centers() + part * 4 * width;
            pieces.push(after(start, 4 * self.head_dim));
        }
        if form == Form::First {
            let kept = self.bytes(Form::Packed) as usize;
            for row in 0..KEPT_ROWS {
                let start = kept + (part * KEPT_ROWS + row) * width;
                pieces.push(after(start, self.head_dim));
            }
            let each = KEPT_ROWS * 4 * groups;
            let start = kept + parts * KEPT_ROWS * width + part * each;
            pieces.push(after(start, each));
        }
        pieces
    }
}

/// Memory for 256 positions of some layers.
struct Page {
    device: SharedDevice,
    span: Span,
    form: Form,
}

impl Drop for Page {
    fn drop(&mut self) {
        lock(&self.device).free(self.span);
    }
}

/// A page of a conversation. Others may have the same one.
#[derive(Clone)]
struct Held {
    page: Arc<Page>,
    /// What an open page was packed as before, and how many of its first rows are still as
    /// they were then. They get the same bits when it is packed again.
    was: Option<(Arc<Page>, usize)>,
    /// How many positions there were when it was packed.
    packed_at: usize,
}

impl Held {
    fn new(page: Arc<Page>) -> Held {
        Held {
            page,
            was: None,
            packed_at: 0,
        }
    }

    fn is_open(&self) -> bool {
        self.page.form == Form::Open
    }

    /// Whether any of its rows are, or were, in 4 bits.
    fn was_packed(&self) -> bool {
        !self.is_open() || self.was.is_some()
    }

    /// Whether it can be written to: it is open, and no other conversation reads it.
    fn is_own(&self) -> bool {
        self.is_open() && Arc::strong_count(&self.page) == 1
    }
}

/// What happens to a page.
#[derive(Clone, Copy)]
enum Way<'a> {
    /// It is packed. It may have been before: as what, and how many of its first rows are
    /// as they were then.
    Pack(Option<(&'a Page, usize)>),
    /// It is opened again.
    Open,
}

/// How many of its first rows a page keeps in 8 bits.
fn kept_rows(form: Form) -> usize {
    match form {
        Form::First => KEPT_ROWS,
        _ => 0,
    }
}

/// The layers that look back equally far.
struct Group {
    window: usize,
    /// Each layer, and where its part of a page starts, by the form of the page.
    layers: Vec<(LayerShape, [u64; 3])>,
    /// Bytes of a page of each form.
    page_bytes: [u64; 3],
    /// `None` for those that were freed.
    pages: Vec<Option<Held>>,
    /// Pages set apart for what is to be written, by form.
    spare: [Vec<Arc<Page>>; 3],
}

impl Group {
    fn new(window: usize) -> Group {
        Group {
            window,
            layers: Vec::new(),
            page_bytes: [0; 3],
            pages: Vec::new(),
            spare: Default::default(),
        }
    }

    fn held(&self, index: usize) -> Option<&Held> {
        self.pages.get(index).and_then(Option::as_ref)
    }

    /// Bytes of device memory held. A page that others have too counts here as well.
    fn bytes(&self) -> u64 {
        let held = self.pages.iter().flatten();
        let pages = held.flat_map(|held| {
            let was = held.was.as_ref().map(|(was, _)| was);
            std::iter::once(&held.page).chain(was)
        });
        let pages = pages.chain(self.spare.iter().flatten());
        pages.map(|page| page.span.bytes).sum()
    }

    /// Whether all pages that are packed come before those that are open. `attend.comp`
    /// counts on that.
    fn is_in_order(&self) -> bool {
        self.pages.iter().flatten().map(Held::is_open).is_sorted()
    }

    /// A page that was set apart, or a new one.
    fn take(&mut self, device: &SharedDevice, form: Form) -> Result<Arc<Page>> {
        match self.spare[form as usize].pop() {
            Some(page) => Ok(page),
            None => allocate(device, self.page_bytes[form as usize], form),
        }
    }

    /// Sets a page apart that is not needed any more, if it can take rows to come.
    fn give_back(&mut self, held: Held) {
        if held.is_own() {
            self.spare[Form::Open as usize].push(held.page);
        }
    }

    /// Makes page `index` one that the positions from `start` on can be written to. Returns
    /// whether it is another one then.
    fn open(&mut self, device: &SharedDevice, index: usize, start: usize) -> Result<bool> {
        while self.pages.len() <= index {
            self.pages.push(None);
        }
        let changed = !self.pages[index].as_ref().is_some_and(Held::is_own);
        if changed {
            let mut held = Held::new(self.take(device, Form::Open)?);
            if let Some(from) = &self.pages[index] {
                let mut program = Program::new();
                if from.is_open() {
                    // Another conversation reads that one.
                    program.copy(from.page.span, held.page.span);
                    held.was = from.was.clone();
                } else {
                    self.convert(&mut program, (&held.page, &from.page), Way::Open);
                    held.was = Some((Arc::clone(&from.page), CHUNK_POSITIONS));
                }
                lock(device).run(&program)?;
            }
            self.pages[index] = Some(held);
        }
        if let Some(held) = &mut self.pages[index] {
            let rows = start.saturating_sub(index * CHUNK_POSITIONS);
            let was = held.was.take().map(|(was, same)| (was, same.min(rows)));
            // The first rows of a context are in 8 bits anyway.
            held.was = was.filter(|(was, same)| *same > kept_rows(was.form));
        }
        Ok(changed)
    }

    /// Makes page `index` one of `form`, for rows from its row `first` on that come from a
    /// file. Returns whether it is another one then.
    fn make(
        &mut self,
        device: &SharedDevice,
        index: usize,
        form: Form,
        first: usize,
    ) -> Result<bool> {
        let there = self.held(index);
        if form == Form::Open {
            // One that is there in 4 bits is not one of 8 bits.
            return match there.is_none_or(Held::is_open) {
                true => self.open(device, index, index * CHUNK_POSITIONS + first),
                false => Err(damaged()),
            };
        }
        // All of it comes from the file. If such a page is there, other layers have brought
        // theirs already.
        let is_made = |held: &Held| held.page.form == form && Arc::strong_count(&held.page) == 1;
        if there.is_some_and(is_made) {
            return Ok(false);
        }
        let page = self.take(device, form)?;
        while self.pages.len() <= index {
            self.pages.push(None);
        }
        self.pages[index] = Some(Held::new(page));
        Ok(true)
    }

    /// Adds the steps that pack an open page, or those that open a packed one again.
    fn convert(&self, program: &mut Program, (open, packed): (&Page, &Page), way: Way<'_>) {
        for (shape, starts) in &self.layers {
            let of_layer = |page: &Page| {
                let start = starts[page.form as usize];
                page.span.slice(start, shape.bytes(page.form))
            };
            let kept = kept_rows(packed.form);
            let (open, packed) = (of_layer(open), of_layer(packed));
            let (was, same) = match way {
                Way::Pack(Some((was, same))) => (of_layer(was), same),
                // Nothing reads it then.
                _ => (open, 0),
            };
            let (reads, writes) = match way {
                Way::Pack(_) => (vec![open, was], vec![packed]),
                Way::Open => (vec![packed], vec![open]),
            };
            let parts = shape.parts().len();
            program.dispatch(Dispatch {
                kernel: Kernel::Pack,
                constants: shape.packing(matches!(way, Way::Open)),
                push: Push::new()
                    .span(&open)
                    .span(&packed)
                    .span(&was)
                    .u32(same)
                    .u32(parts)
                    .u32(shape.heads)
                    .u32(kept),
                groups: Groups([parts as u32, 1, 1]),
                reads,
                writes,
            });
        }
    }

    /// Sets apart what positions `start..end` take in a cache of 4-bit integers while they
    /// are written in steps of at most `rows`. Gives back what is not needed of what was
    /// set apart before.
    fn set_apart(
        &mut self,
        device: &SharedDevice,
        positions: Range<usize>,
        rows: usize,
    ) -> Result<()> {
        let there: Vec<There> = self.pages.iter().map(There::of).collect();
        let needed = to_set_apart(&there, positions, rows);
        for (form, needed) in [Form::Open, Form::Packed, Form::First]
            .into_iter()
            .zip(needed)
        {
            let bytes = self.page_bytes[form as usize];
            let spare = &mut self.spare[form as usize];
            spare.truncate(needed);
            while spare.len() < needed {
                spare.push(allocate(device, bytes, form)?);
            }
        }
        Ok(())
    }
}

/// What a conversation has in the place of a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum There {
    /// Nothing any more, since a window has left it behind.
    Freed,
    /// An open page of its own.
    Own,
    /// An open page that another conversation has too.
    Shared,
    Packed,
}

impl There {
    fn of(held: &Option<Held>) -> There {
        match held {
            None => There::Freed,
            Some(held) if held.is_own() => There::Own,
            Some(held) if held.is_open() => There::Shared,
            Some(_) => There::Packed,
        }
    }
}

/// How many pages of each form positions `start..end` take besides those that are there,
/// whatever steps of at most `rows` they are written in.
fn to_set_apart(there: &[There], Range { start, end }: Range<usize>, rows: usize) -> [usize; 3] {
    // Those that are packed when the last step begins, as far as they are open now or
    // written to on the way, which opens them again.
    let begun = start / CHUNK_POSITIONS;
    let is_open = |index: &usize| {
        let there = there.get(*index);
        *index >= begun || matches!(there, Some(There::Own | There::Shared))
    };
    let packed = packed_before(end, end);
    let first = (0..packed.min(1)).filter(is_open).count();
    let others = (1..packed).filter(is_open).count();
    // The page before the first that is written to may wait until enough rows follow it. If
    // another conversation has it too, it takes none of this one's memory.
    let before = begun.checked_sub(1).and_then(|index| there.get(index));
    let waiting = usize::from(before == Some(&There::Own));
    let open = open_at_once(start, end, rows).max(1 + waiting);
    // A page that is packed on the way takes other rows after that.
    let own = there.iter().filter(|&&there| there == There::Own).count();
    [open.saturating_sub(own), others, first]
}

/// The cache of one conversation.
pub struct DeviceCache {
    device: SharedDevice,
    groups: Vec<Group>,
    /// Layers of the model, which the table has entries for.
    n_layer: usize,
    /// Addresses of each layer's part of each page, layer by layer.
    table: Option<Span>,
    /// Pages the table has room for.
    stride: usize,
    /// Whether full pages are packed into 4-bit integers.
    packs: bool,
    /// Whether the shaders that do so are made.
    ready: bool,
    /// The most positions that a step writes.
    rows: usize,
    /// What the convolutions and recurrent blocks keep.
    states: States,
}

impl DeviceCache {
    /// An empty cache for steps of at most `rows` rows.
    pub fn new(
        device: &SharedDevice,
        n_layer: usize,
        shapes: &[LayerShape],
        layout: &Arc<StateLayout>,
        rows: usize,
    ) -> DeviceCache {
        let mut groups: Vec<Group> = Vec::new();
        for shape in shapes {
            let index = match groups.iter().position(|group| group.window == shape.window) {
                Some(index) => index,
                None => {
                    groups.push(Group::new(shape.window));
                    groups.len() - 1
                }
            };
            let group = &mut groups[index];
            group.layers.push((*shape, group.page_bytes));
            for form in [Form::Open, Form::Packed, Form::First] {
                group.page_bytes[form as usize] += shape.bytes(form);
            }
        }
        DeviceCache {
            device: Arc::clone(device),
            groups,
            n_layer,
            table: None,
            stride: 0,
            packs: shapes.iter().any(|shape| shape.ty == CacheType::Q4),
            ready: false,
            rows,
            states: States::new(device, layout),
        }
    }

    /// Bytes of device memory held.
    pub fn bytes(&self) -> u64 {
        self.groups.iter().map(Group::bytes).sum::<u64>() + self.states.bytes()
    }

    /// Bytes that pages for a conversation of `positions` tokens take. A layer
    /// that sees a window of them gives back the pages before it.
    pub fn bytes_for(&self, positions: usize) -> u64 {
        /// Positions of a batch that go beyond a window.
        const BATCH: usize = 2048;
        let bytes = |group: &Group| {
            let held = match group.window {
                0 => positions,
                window => positions.min(window + BATCH),
            };
            let layers = group.layers.iter();
            layers
                .map(|(shape, _)| shape.bytes_for(held, self.rows))
                .sum::<u64>()
        };
        self.groups.iter().map(bytes).sum()
    }

    /// Where the states of the convolutions and recurrent blocks start.
    pub fn states(&self) -> u64 {
        self.states.address()
    }

    /// Saves a copy of the recurrent states, as the CPU has just done.
    pub fn save_states(&mut self) -> Result<()> {
        self.states.save()
    }

    /// Keeps the first `kept` saved copies of the recurrent states, and
    /// restores the last of them, or empties the states without any.
    pub fn rewind_states(&mut self, kept: usize) -> Result<()> {
        self.states.rewind(kept)
    }

    /// Writes the recurrent states, or saved copy `copy`, as the CPU's are
    /// written.
    pub fn save_recurrent(&self, copy: Option<usize>, out: &mut Writer<'_>) -> Result<()> {
        self.states.write_recurrent(copy, out)
    }

    /// Reads what [`save_recurrent`](Self::save_recurrent) wrote.
    pub fn restore_recurrent(&mut self, copy: Option<usize>, input: &mut Reader<'_>) -> Result<()> {
        self.states.read_recurrent(copy, input)
    }

    /// Writes the rings of the short convolutions.
    pub fn save_rings(&self, out: &mut Writer<'_>) -> Result<()> {
        self.states.write_rings(out)
    }

    /// Reads what [`save_rings`](Self::save_rings) wrote.
    pub fn restore_rings(&mut self, input: &mut Reader<'_>) -> Result<()> {
        self.states.read_rings(input)
    }

    /// Where the table is, and the pages it has room for.
    pub fn table(&self) -> (u64, usize) {
        (self.table.map_or(0, |table| table.address), self.stride)
    }

    /// Makes room for positions `0..end`, of which those from `start` on are
    /// about to be written. After that, [`begin_step`](Self::begin_step) has
    /// the memory for every step on the way.
    pub fn reserve(&mut self, start: usize, end: usize) -> Result<()> {
        if !self.packs {
            return self.begin_step(start, end);
        }
        self.states.reserve()?;
        if self.grow_table(end.div_ceil(CHUNK_POSITIONS))? {
            self.write_table();
        }
        for group in &mut self.groups {
            group.set_apart(&self.device, start..end, self.rows)?;
        }
        Ok(())
    }

    /// Gets the pages ready for a step that writes positions `start..end`.
    /// In a cache of 4-bit integers, the full ones with enough rows after them
    /// are packed first.
    pub fn begin_step(&mut self, start: usize, end: usize) -> Result<()> {
        self.states.reserve()?;
        let pages = end.div_ceil(CHUNK_POSITIONS);
        let mut changed = self.grow_table(pages)?;
        if self.packs {
            changed |= self.pack(start, end)?;
            self.get_ready(start);
        }
        for group in &mut self.groups {
            for index in start / CHUNK_POSITIONS..pages {
                changed |= group.open(&self.device, index, start)?;
            }
        }
        if changed {
            self.write_table();
        }
        Ok(())
    }

    /// Has the shaders made that pack pages, while others run: an answer should not
    /// wait for them in the middle.
    fn get_ready(&mut self, start: usize) {
        // The first step waits for its own shaders.
        if self.ready || start == 0 {
            return;
        }
        let mut program = Program::new();
        for (shape, _) in self.groups.iter().flat_map(|group| &group.layers) {
            for opens in [false, true] {
                program.dispatch(Dispatch {
                    kernel: Kernel::Pack,
                    constants: shape.packing(opens),
                    push: Push::new(),
                    groups: Groups([0; 3]),
                    reads: vec![],
                    writes: vec![],
                });
            }
        }
        // Where they cannot be made, the step that needs them says so.
        self.ready = lock(&self.device).prepare(&program).unwrap_or(false);
    }

    /// Packs the pages that are to be packed before positions `start..end` are
    /// written. Returns whether there are any.
    fn pack(&mut self, start: usize, end: usize) -> Result<bool> {
        let mut program = Program::new();
        let mut packed = Vec::new();
        for (at, group) in self.groups.iter_mut().enumerate() {
            for index in 0..packed_before(start, end) {
                if !group.held(index).is_some_and(Held::is_open) {
                    continue;
                }
                let page = group.take(&self.device, Form::packed(index))?;
                if let Some(held) = group.held(index) {
                    let was = held.was.as_ref().map(|(was, same)| (&**was, *same));
                    group.convert(&mut program, (&held.page, &page), Way::Pack(was));
                }
                packed.push((at, index, page));
            }
        }
        if packed.is_empty() {
            return Ok(false);
        }
        lock(&self.device).run(&program)?;
        for (at, index, page) in packed {
            let group = &mut self.groups[at];
            let held = Held {
                packed_at: start,
                ..Held::new(page)
            };
            if let Some(old) = group.pages[index].replace(held) {
                group.give_back(old);
            }
        }
        Ok(true)
    }

    /// Makes room in the table. Returns whether it was made again.
    fn grow_table(&mut self, pages: usize) -> Result<bool> {
        if pages <= self.stride {
            return Ok(false);
        }
        let stride = pages.next_power_of_two().max(16);
        let mut device = lock(&self.device);
        let bytes = 8 * (stride * self.n_layer) as u64;
        let table = device.allocate(bytes, Place::Upload)?;
        if let Some(old) = self.table.replace(table) {
            device.free(old);
        }
        self.stride = stride;
        Ok(true)
    }

    /// Writes the addresses of all pages to the table. Nothing may run.
    fn write_table(&self) {
        let Some(table) = &self.table else { return };
        debug_assert!(self.groups.iter().all(Group::is_in_order));
        let device = lock(&self.device);
        let entries: *mut u64 = device.mapped(table).cast();
        for group in &self.groups {
            for (index, held) in group.pages.iter().enumerate() {
                for (shape, starts) in &group.layers {
                    // Pages and their parts start at multiples of 16 bytes, so the lowest
                    // bit can say whether the page is packed.
                    let address = held.as_ref().map_or(0, |held| {
                        let form = held.page.form;
                        let start = held.page.span.address + starts[form as usize];
                        start | u64::from(form != Form::Open)
                    });
                    let index = shape.layer * self.stride + index;
                    // SAFETY: the table has an entry for each layer and page,
                    // and the device reads it only while programs run.
                    unsafe { entries.add(index).write_volatile(address) };
                }
            }
        }
    }

    /// Forgets every position from `len` on, and frees the pages that no
    /// longer hold anything.
    pub fn truncate(&mut self, len: usize) {
        let pages = len.div_ceil(CHUNK_POSITIONS);
        for group in &mut self.groups {
            group.pages.truncate(pages);
        }
    }

    /// Frees the pages that layers with a window no longer need, for a
    /// context that may be cut back to `anchor`. See `KvCache::release`.
    pub fn release(&mut self, anchor: usize) {
        let first = HEAD_POSITIONS / CHUNK_POSITIONS;
        let mut freed = false;
        for group in self.groups.iter_mut().filter(|group| group.window > 0) {
            let needed = (anchor + 1).saturating_sub(group.window);
            let limit = (needed / CHUNK_POSITIONS).min(group.pages.len());
            for index in first..limit {
                if let Some(held) = group.pages[index].take() {
                    freed = true;
                    // The rest of a prompt may count on it.
                    if self.packs {
                        group.give_back(held);
                    }
                }
            }
        }
        if freed {
            self.write_table();
        }
    }

    /// Whether this is where a layer's keys and values are.
    pub fn keeps(&self, layer: usize) -> bool {
        self.part(layer).is_some()
    }

    /// Whether any rows of page `index` are, or were, in 4 bits.
    pub fn was_packed(&self, index: usize) -> bool {
        let mut held = self.groups.iter().filter_map(|group| group.held(index));
        held.any(Held::was_packed)
    }

    /// The first row of a layer that is new or another one since there were
    /// `since` positions: a page that was packed meanwhile has other rows than
    /// it had.
    pub fn changed(&self, layer: usize, since: usize) -> usize {
        let Some((at, ..)) = self.part(layer) else {
            return since;
        };
        let changed = |index: &usize| {
            self.groups[at].held(*index).is_some_and(|held| {
                held.was.is_some() || (!held.is_open() && held.packed_at >= since)
            })
        };
        let mut pages = 0..since.div_ceil(CHUNK_POSITIONS);
        let first = pages.find(changed);
        first.map_or(since, |index| index * CHUNK_POSITIONS)
    }

    /// The group that a layer is in, its shape, and where its part of a page
    /// starts.
    fn part(&self, layer: usize) -> Option<(usize, LayerShape, [u64; 3])> {
        self.groups.iter().enumerate().find_map(|(at, group)| {
            let of_layer = group.layers.iter().find(|(shape, _)| shape.layer == layer);
            of_layer.map(|(shape, starts)| (at, *shape, *starts))
        })
    }

    /// Writes the keys and values of some rows of a layer's chunks, head by
    /// head, as the CPU's cache of the same type does. A chunk that is packed
    /// is written whole.
    pub fn save(
        &self,
        layer: usize,
        pieces: &[(usize, Range<usize>)],
        out: &mut Writer<'_>,
    ) -> Result<()> {
        let Some((at, shape, starts)) = self.part(layer) else {
            return Ok(());
        };
        let mut chunks = Vec::with_capacity(pieces.len());
        for (chunk, _) in pieces {
            chunks.push(self.read_back(&self.groups[at], (shape, starts), *chunk)?);
        }
        for head in 0..shape.heads {
            for ((_, rows), (form, bytes)) in pieces.iter().zip(&chunks) {
                if self.packs {
                    out.u32(u32::from(*form != Form::Open))?;
                }
                for part in shape.parts_of(head) {
                    let pieces = shape.pieces(part, *form, rows).into_iter();
                    let row: Vec<&[u8]> = pieces.map(|piece| &bytes[piece]).collect();
                    out.u8s(&row.concat())?;
                }
            }
        }
        Ok(())
    }

    /// What a layer keeps in one chunk, zeros if that is not there.
    fn read_back(
        &self,
        group: &Group,
        (shape, starts): (LayerShape, [u64; 3]),
        chunk: usize,
    ) -> Result<(Form, Vec<u8>)> {
        let page = group.held(chunk).map(|held| &held.page);
        let form = page.map_or(Form::Open, |page| page.form);
        let mut bytes = vec![0u8; shape.bytes(form) as usize];
        if let Some(page) = page {
            let mut open = lock(&self.device);
            let seen = open.allocate(shape.bytes(form), Place::Readback)?;
            let mut program = Program::new();
            let of_layer = page.span.slice(starts[form as usize], shape.bytes(form));
            program.copy(of_layer, seen.slice(0, shape.bytes(form)));
            open.run(&program)?;
            // SAFETY: the memory is mapped and as long as this, and the
            // device is done with it.
            unsafe {
                let from: *const u8 = open.mapped(&seen).cast();
                std::ptr::copy_nonoverlapping(from, bytes.as_mut_ptr(), bytes.len());
            }
            open.free(seen);
        }
        Ok((form, bytes))
    }

    /// Reads what [`save`](Self::save) wrote. There is room for it. What else
    /// is in the same chunks stays.
    pub fn restore(
        &mut self,
        layer: usize,
        pieces: &[(usize, Range<usize>)],
        input: &mut Reader<'_>,
    ) -> Result<()> {
        let Some((at, shape, starts)) = self.part(layer) else {
            return Ok(());
        };
        // Pieces of one chunk go there together, from this row on.
        let mut chunks: Vec<(usize, Form, usize, Vec<u8>)> = Vec::new();
        for head in 0..shape.heads {
            let mut place = 0;
            for (chunk, rows) in pieces {
                let form = match self.packs && input.mark()? {
                    true => Form::packed(*chunk),
                    false => Form::Open,
                };
                while chunks.get(place).is_some_and(|(there, ..)| there != chunk) {
                    place += 1;
                }
                if place == chunks.len() {
                    let (there, bytes) = match rows.start {
                        0 => (Form::Open, vec![]),
                        _ => self.read_back(&self.groups[at], (shape, starts), *chunk)?,
                    };
                    let bytes = match there == form && !bytes.is_empty() {
                        true => bytes,
                        false => vec![0; shape.bytes(form) as usize],
                    };
                    chunks.push((*chunk, form, rows.start, bytes));
                }
                // All heads of a chunk are packed, or none.
                let (_, there, _, bytes) = &mut chunks[place];
                if *there != form {
                    return Err(damaged());
                }
                for part in shape.parts_of(head) {
                    let pieces = shape.pieces(part, form, rows);
                    let mut row = vec![0u8; pieces.iter().map(Range::len).sum()];
                    input.u8s(&mut row)?;
                    let mut row = &row[..];
                    for piece in pieces {
                        let (own, rest) = row.split_at(piece.len());
                        bytes[piece].copy_from_slice(own);
                        row = rest;
                    }
                }
            }
        }
        let mut changed = false;
        for (chunk, form, first, bytes) in chunks {
            let group = &mut self.groups[at];
            changed |= group.make(&self.device, chunk, form, first)?;
            if let Some(held) = group.held(chunk) {
                let of_layer = held
                    .page
                    .span
                    .slice(starts[form as usize], shape.bytes(form));
                lock(&self.device).write(&of_layer, &bytes)?;
            }
        }
        lock(&self.device).end_writes();
        if changed {
            self.write_table();
        }
        Ok(())
    }

    /// The first `len` positions as a cache of their own, which shares the
    /// pages.
    pub fn start(&self, len: usize) -> DeviceCache {
        let pages = len.div_ceil(CHUNK_POSITIONS);
        let groups = self.groups.iter().map(|group| Group {
            window: group.window,
            layers: group.layers.clone(),
            page_bytes: group.page_bytes,
            pages: group.pages[..pages.min(group.pages.len())].to_vec(),
            spare: Default::default(),
        });
        // Models with states do not share the start of a context.
        let layout = Arc::new(StateLayout::default());
        DeviceCache {
            device: Arc::clone(&self.device),
            groups: groups.collect(),
            n_layer: self.n_layer,
            table: None,
            stride: 0,
            packs: self.packs,
            ready: self.ready,
            rows: self.rows,
            states: States::new(&self.device, &layout),
        }
    }
}

impl Drop for DeviceCache {
    fn drop(&mut self) {
        if let Some(table) = self.table.take() {
            lock(&self.device).free(table);
        }
    }
}

/// Makes a page. When the device's memory is full, it is in the system's,
/// which the device reads through the bus.
///
/// Attention gives positions without a key no weight, but multiplies by what
/// is there. So that must not be an infinity, and the page starts as zeros.
/// One that is packed is written whole before anything reads it.
fn allocate(device: &SharedDevice, bytes: u64, form: Form) -> Result<Arc<Page>> {
    let mut open = lock(device);
    let span = match open.allocate(bytes, Place::Device) {
        Ok(span) => span,
        Err(_) => open.allocate(bytes, Place::System)?,
    };
    drop(open);
    let page = Arc::new(Page {
        device: Arc::clone(device),
        span,
        form,
    });
    if form == Form::Open {
        let mut program = Program::new();
        program.clear(span);
        lock(device).run(&program)?;
    }
    Ok(page)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Rng;

    /// A number below `limit`.
    fn below(rng: &mut Rng, limit: usize) -> usize {
        (rng.next() % limit as u64) as usize
    }

    /// Plays what steps do with the pages of a conversation.
    #[derive(Clone)]
    struct Played {
        pages: Vec<There>,
        spare: [usize; 3],
        len: usize,
        window: usize,
    }

    impl Played {
        /// Takes a page that was set apart. There has to be one.
        fn take(&mut self, form: Form) {
            let spare = &mut self.spare[form as usize];
            assert!(*spare > 0, "{form:?}: nothing is left at {}", self.len);
            *spare -= 1;
        }

        /// As `DeviceCache::begin_step` and `release`.
        fn step(&mut self, rows: usize) {
            let (start, end) = (self.len, self.len + rows);
            let packed = packed_before(start, end).min(self.pages.len());
            let is_open = |there: There| matches!(there, There::Own | There::Shared);
            let packs: Vec<usize> = (0..packed).filter(|&i| is_open(self.pages[i])).collect();
            for &index in &packs {
                self.take(Form::packed(index));
            }
            for index in packs {
                if self.pages[index] == There::Own {
                    self.spare[0] += 1;
                }
                self.pages[index] = There::Packed;
            }
            for index in start / CHUNK_POSITIONS..end.div_ceil(CHUNK_POSITIONS) {
                if self.pages.len() <= index {
                    self.pages.push(There::Freed);
                }
                if self.pages[index] != There::Own {
                    self.take(Form::Open);
                    self.pages[index] = There::Own;
                }
            }
            self.len = end;
            let needed = (end + 1).saturating_sub(self.window) / CHUNK_POSITIONS;
            if self.window > 0 {
                for index in 1..needed {
                    if self.pages[index] == There::Own {
                        self.spare[0] += 1;
                    }
                    self.pages[index] = There::Freed;
                }
            }
        }

        fn read(&mut self, count: usize, most: usize, rng: &mut Rng) {
            self.spare = to_set_apart(&self.pages, self.len..self.len + count, most);
            let end = self.len + count;
            while self.len < end {
                let left = most.min(end - self.len);
                let rows = match below(rng, 3) {
                    0 => 1 + below(rng, left),
                    1 => 1 + below(rng, left.min(40)),
                    _ => left,
                };
                self.step(rows);
            }
        }
    }

    #[test]
    fn what_is_set_apart_is_enough_for_any_steps() {
        let mut rng = Rng(3);
        for round in 0..3000 {
            let most = [1, 7, 31, 32, 64, 255, 256, 300, 512, 2048][round % 10];
            let mut played = Played {
                pages: Vec::new(),
                spare: [0; 3],
                len: 0,
                window: [0, 0, 100, 600][below(&mut rng, 4)],
            };
            for _ in 0..6 {
                let most_tokens = [20, 300, 3000][below(&mut rng, 3)];
                let count = 1 + below(&mut rng, most_tokens);
                played.read(count, most, &mut rng);
                match below(&mut rng, 4) {
                    // Another conversation begins with the same tokens.
                    0 => {
                        for there in &mut played.pages {
                            if *there == There::Own {
                                *there = There::Shared;
                            }
                        }
                    }
                    // It is cut back.
                    1 if played.window == 0 => {
                        played.len = below(&mut rng, played.len + 1);
                        played.pages.truncate(played.len.div_ceil(CHUNK_POSITIONS));
                    }
                    _ => {}
                }
            }
        }
    }

    /// Nothing is set apart for a token that fits into an open page, and what a whole prompt
    /// takes is what the plan reckons with.
    #[test]
    fn no_more_is_set_apart_than_needed() {
        use There::{Own, Packed};
        assert_eq!(to_set_apart(&[Packed, Own], 300..301, 512), [0, 0, 0]);
        assert_eq!(to_set_apart(&[], 0..1, 512), [1, 0, 0]);
        // The first page is packed, and its memory is enough for the rows that follow.
        assert_eq!(to_set_apart(&[Own, Own], 287..288, 512), [0, 0, 1]);
        assert_eq!(to_set_apart(&[Own, Own], 286..287, 512), [0, 0, 0]);
        // A context that was cut back into a packed page opens it, and packs it later.
        assert_eq!(to_set_apart(&[Packed, Packed], 300..310, 512), [1, 0, 0]);
        assert_eq!(to_set_apart(&[Packed, Packed], 300..600, 512), [2, 1, 0]);
        // Batches of 512 rows from the start have two pages open at a time, and others may
        // begin in the middle of a page.
        assert_eq!(to_set_apart(&[], 0..2000, 512), [3, 6, 1]);
        assert_eq!(packed_before(2000, 2000), 7);
        assert_eq!(packed_before(512, 543), 1);
        assert_eq!(packed_before(512, 544), 2);
        assert_eq!(packed_before(543, 544), 2);
    }

    #[test]
    fn a_packed_page_takes_half_the_memory() {
        let shape = |ty, values| LayerShape {
            layer: 0,
            heads: 4,
            head_dim: 64,
            window: 0,
            values,
            ty,
        };
        for values in [true, false] {
            let parts = if values { 8 } else { 4 };
            let small = shape(CacheType::Q4, values);
            // 64 bytes and two scales of 4 bytes for a row, or half of both.
            assert_eq!(small.bytes(Form::Open), parts * 256 * 72);
            let packed = parts * 256 * 36 + 4 * 4 * 64;
            assert_eq!(small.bytes(Form::Packed), packed);
            assert_eq!(small.bytes(Form::First), packed + parts * 4 * 72);
            // Whatever a part has is its own, and all of it is somebody's.
            for form in [Form::Open, Form::Packed, Form::First] {
                let mut taken = vec![false; small.bytes(form) as usize];
                for part in small.parts() {
                    for piece in small.pieces(part, form, &(0..CHUNK_POSITIONS)) {
                        for byte in &mut taken[piece] {
                            assert!(!std::mem::replace(byte, true), "{form:?}, part {part}");
                        }
                    }
                }
                assert!(taken.iter().all(|&taken| taken), "{form:?}");
            }
            let long = small.bytes_for(16_000, 2048);
            let eight = shape(CacheType::Q8, values).bytes_for(16_000, 2048);
            assert!(long < eight * 2 / 3, "{long} and {eight} bytes");
        }
    }
}
