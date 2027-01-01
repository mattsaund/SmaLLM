//! The key/value cache of the layers that a device runs.
//!
//! It grows as the CPU's does (`kv.rs`), by 256 positions at a time, which
//! are a page here: the keys and values of all layers whose attention looks
//! back equally far. Shaders find the pages through a table of addresses, so
//! a page stays where it is when the cache grows, and conversations that
//! begin with the same tokens can share pages.
//!
//! The states of the convolutions and recurrent blocks are kept beside it
//! (`states.rs`).

use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard};

use super::states::{StateLayout, States};
use crate::error::Result;
use crate::gpu::Backend;
use crate::gpu::program::{Place, Program, Span};
use crate::model::kv::{CHUNK_POSITIONS, HEAD_POSITIONS};
use crate::model::state::{Reader, Writer};

/// A device that the sessions of a model share.
pub type SharedDevice = Arc<Mutex<Box<dyn Backend>>>;

/// Locks a device. A thread that panicked with it left it in a state that
/// the next program can start from.
pub fn lock(device: &SharedDevice) -> MutexGuard<'_, Box<dyn Backend>> {
    device
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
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
}

impl LayerShape {
    /// Bytes of the layer's keys and values at 256 positions, which are half
    /// floats. Heads are padded to whole tiles of 16 elements.
    pub fn bytes(&self) -> u64 {
        let width = self.head_dim.next_multiple_of(16);
        (self.parts().len() * CHUNK_POSITIONS * width * 2) as u64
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
}

impl LayerShape {
    /// Where the elements of a row are in the layer's part of a page, in half
    /// floats. The keys of head `part` come first, and then, as if they were
    /// more heads, the values.
    fn places(&self, part: usize, slot: usize) -> impl Iterator<Item = usize> + use<> {
        let width = self.head_dim.next_multiple_of(16);
        let start = (part * CHUNK_POSITIONS + slot / 16 * 16) * width + slot % 16 * 16;
        (0..self.head_dim).map(move |j| start + j / 16 * 256 + j % 16)
    }
}

/// Memory for 256 positions of some layers.
struct Page {
    device: SharedDevice,
    span: Span,
}

impl Drop for Page {
    fn drop(&mut self) {
        lock(&self.device).free(self.span);
    }
}

/// The layers that look back equally far.
struct Group {
    window: usize,
    /// Each layer, and where its part of a page starts.
    layers: Vec<(LayerShape, u64)>,
    page_bytes: u64,
    /// `None` for those that were freed.
    pages: Vec<Option<Arc<Page>>>,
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
    /// What the convolutions and recurrent blocks keep.
    states: States,
}

impl DeviceCache {
    pub fn new(
        device: &SharedDevice,
        n_layer: usize,
        shapes: &[LayerShape],
        layout: &Arc<StateLayout>,
    ) -> DeviceCache {
        let mut groups: Vec<Group> = Vec::new();
        for shape in shapes {
            let index = match groups.iter().position(|group| group.window == shape.window) {
                Some(index) => index,
                None => {
                    groups.push(Group {
                        window: shape.window,
                        layers: Vec::new(),
                        page_bytes: 0,
                        pages: Vec::new(),
                    });
                    groups.len() - 1
                }
            };
            let group = &mut groups[index];
            group.layers.push((*shape, group.page_bytes));
            group.page_bytes += shape.bytes();
        }
        DeviceCache {
            device: Arc::clone(device),
            groups,
            n_layer,
            table: None,
            stride: 0,
            states: States::new(device, layout),
        }
    }

    /// Bytes of device memory held.
    pub fn bytes(&self) -> u64 {
        let pages = |group: &Group| group.page_bytes * group.pages.iter().flatten().count() as u64;
        self.groups.iter().map(pages).sum::<u64>() + self.states.bytes()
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
            group.page_bytes * held.div_ceil(CHUNK_POSITIONS) as u64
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
    /// about to be written.
    pub fn reserve(&mut self, start: usize, end: usize) -> Result<()> {
        self.states.reserve()?;
        let pages = end.div_ceil(CHUNK_POSITIONS);
        let mut changed = self.grow_table(pages)?;
        let first = start / CHUNK_POSITIONS;
        for group in &mut self.groups {
            while group.pages.len() < pages {
                group.pages.push(None);
            }
            for page in &mut group.pages[first..pages] {
                match page {
                    // A page that another conversation reads is copied.
                    Some(shared) if Arc::strong_count(shared) > 1 => {
                        *page = Some(copy(&self.device, shared, group.page_bytes)?);
                        changed = true;
                    }
                    Some(_) => {}
                    None => {
                        *page = Some(allocate(&self.device, group.page_bytes)?);
                        changed = true;
                    }
                }
            }
        }
        if changed {
            self.write_table();
        }
        Ok(())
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
        let device = lock(&self.device);
        let entries: *mut u64 = device.mapped(table).cast();
        for group in &self.groups {
            for (page, span) in group.pages.iter().enumerate() {
                for (shape, offset) in &group.layers {
                    let address = span.as_ref().map_or(0, |page| page.span.address + offset);
                    let index = shape.layer * self.stride + page;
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
            for page in group.pages.iter_mut().take(limit).skip(first) {
                freed |= page.take().is_some();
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

    /// The group that a layer is in, its shape, and where its part of a page
    /// starts.
    fn part(&self, layer: usize) -> Option<(&Group, LayerShape, u64)> {
        self.groups.iter().find_map(|group| {
            let of_layer = group.layers.iter().find(|(shape, _)| shape.layer == layer);
            of_layer.map(|(shape, start)| (group, *shape, *start))
        })
    }

    /// Writes the keys and values of some rows of a layer's chunks, head by
    /// head, as the CPU's cache of half floats does.
    pub fn save(
        &self,
        layer: usize,
        pieces: &[(usize, Range<usize>)],
        out: &mut Writer<'_>,
    ) -> Result<()> {
        let Some((group, shape, start)) = self.part(layer) else {
            return Ok(());
        };
        let mut chunks = Vec::with_capacity(pieces.len());
        for (chunk, _) in pieces {
            chunks.push(self.read_back(group, shape, start, *chunk)?);
        }
        for head in 0..shape.heads {
            for ((_, rows), values) in pieces.iter().zip(&chunks) {
                for part in [head, shape.heads + head]
                    .into_iter()
                    .filter(|part| shape.parts().contains(part))
                {
                    let halves = rows.clone().flat_map(|slot| shape.places(part, slot));
                    let row: Vec<u16> = halves.map(|place| values[place]).collect();
                    out.u16s(&row)?;
                }
            }
        }
        Ok(())
    }

    /// What a layer keeps in one chunk, zeros if that is not there.
    fn read_back(
        &self,
        group: &Group,
        shape: LayerShape,
        start: u64,
        chunk: usize,
    ) -> Result<Vec<u16>> {
        let halves = shape.bytes() as usize / 2;
        let mut values = vec![0u16; halves];
        if let Some(Some(page)) = group.pages.get(chunk) {
            let mut open = lock(&self.device);
            let seen = open.allocate(shape.bytes(), Place::Readback)?;
            let mut program = Program::new();
            program.copy(page.span.slice(start, shape.bytes()), seen);
            open.run(&program)?;
            // SAFETY: the memory is mapped and as long as this, and the
            // device is done with it.
            unsafe {
                let from: *const u16 = open.mapped(&seen).cast();
                std::ptr::copy_nonoverlapping(from, values.as_mut_ptr(), halves);
            }
            open.free(seen);
        }
        Ok(values)
    }

    /// Reads what [`save`](Self::save) wrote. There is room for it. What else
    /// is in the same chunks stays.
    pub fn restore(
        &mut self,
        layer: usize,
        pieces: &[(usize, Range<usize>)],
        input: &mut Reader<'_>,
    ) -> Result<()> {
        let Some((group, shape, start)) = self.part(layer) else {
            return Ok(());
        };
        // Pieces of one chunk go there together.
        let mut chunks: Vec<(usize, Vec<u16>)> = Vec::new();
        let mut places = Vec::with_capacity(pieces.len());
        for (chunk, rows) in pieces {
            if chunks.last().is_none_or(|(last, _)| last != chunk) {
                let values = match rows.start {
                    0 => vec![0; shape.bytes() as usize / 2],
                    _ => self.read_back(group, shape, start, *chunk)?,
                };
                chunks.push((*chunk, values));
            }
            places.push(chunks.len() - 1);
        }
        for head in 0..shape.heads {
            for ((_, rows), &place) in pieces.iter().zip(&places) {
                let values = &mut chunks[place].1;
                for part in [head, shape.heads + head]
                    .into_iter()
                    .filter(|part| shape.parts().contains(part))
                {
                    let mut row = vec![0u16; rows.len() * shape.head_dim];
                    input.u16s(&mut row)?;
                    let places = rows.clone().flat_map(|slot| shape.places(part, slot));
                    for (place, value) in places.zip(row) {
                        values[place] = value;
                    }
                }
            }
        }
        let mut open = lock(&self.device);
        for (chunk, values) in chunks {
            if let Some(Some(page)) = group.pages.get(chunk) {
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                open.write(&page.span.slice(start, shape.bytes()), &bytes)?;
            }
        }
        open.end_writes();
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
        });
        // Models with states do not share the start of a context.
        let layout = Arc::new(StateLayout::default());
        DeviceCache {
            device: Arc::clone(&self.device),
            groups: groups.collect(),
            n_layer: self.n_layer,
            table: None,
            stride: 0,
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
fn allocate(device: &SharedDevice, bytes: u64) -> Result<Arc<Page>> {
    let mut open = lock(device);
    let span = match open.allocate(bytes, Place::Device) {
        Ok(span) => span,
        Err(_) => open.allocate(bytes, Place::System)?,
    };
    drop(open);
    let page = Arc::new(Page {
        device: Arc::clone(device),
        span,
    });
    let mut program = Program::new();
    program.clear(span);
    lock(device).run(&program)?;
    Ok(page)
}

fn copy(device: &SharedDevice, page: &Page, bytes: u64) -> Result<Arc<Page>> {
    let copy = allocate(device, bytes)?;
    let mut program = Program::new();
    program.copy(page.span.slice(0, bytes), copy.span);
    lock(device).run(&program)?;
    Ok(copy)
}
