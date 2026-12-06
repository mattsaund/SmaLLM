//! What the short convolutions and recurrent blocks of a conversation keep
//! on a device.
//!
//! The states of the recurrent blocks (Mamba, delta nets, lightning) are laid
//! out as the CPU keeps them (`recurrent.rs`), layer after layer, so that a
//! saved context is the same file wherever it was computed. The rings of the
//! short convolutions follow, as `conv.rs` has them. One block of device
//! memory holds all of it, and every row of a batch finds its conversation's
//! block through what the runner writes for it.
//!
//! The CPU decides when to save and restore: the context follows the
//! positions of these blocks as well, and tells the device what it did with
//! its own (see `Context::rewind_recurrent`).

use std::ops::Range;
use std::sync::Arc;

use super::cache::{SharedDevice, lock};
use crate::error::Result;
use crate::gpu::program::{Place, Program, Span};
use crate::model::config::{Config, Mixer};
use crate::model::conv::RECENT;
use crate::model::recurrent::{CHECKPOINTS, state_sizes};
use crate::model::state::{Reader, Writer};

/// The most bytes read back from a device at once, when a context is saved.
const READ_AT_ONCE: u64 = 8 << 20;

/// Where the states of some layers are, the same for every conversation.
#[derive(Clone, Debug, Default)]
pub struct StateLayout {
    /// Each layer that keeps one: its number, where its state starts in
    /// floats, and how many floats it has.
    layers: Vec<(usize, usize, usize)>,
    /// Floats of the recurrent states, which come first.
    recurrent: usize,
    /// Floats in all.
    floats: usize,
}

impl StateLayout {
    /// The layout of what layers `layers` of a model keep.
    pub fn new(config: &Config, layers: Range<usize>) -> StateLayout {
        let sizes = state_sizes(config);
        let mut placed = Vec::new();
        let mut floats = 0;
        for index in layers.clone() {
            if sizes[index] > 0 {
                placed.push((index, floats, sizes[index]));
                floats += sizes[index];
            }
        }
        let recurrent = floats;
        let ring = (config.conv_kernel.saturating_sub(1) + RECENT) * config.n_embd;
        for index in layers {
            if config.layers[index].mixer == Mixer::ShortConv {
                placed.push((index, floats, ring));
                floats += ring;
            }
        }
        StateLayout {
            layers: placed,
            recurrent,
            floats,
        }
    }

    /// Where layer `layer`'s state starts, in floats.
    pub fn start(&self, layer: usize) -> Option<usize> {
        let found = self.layers.iter().find(|(index, _, _)| *index == layer);
        found.map(|(_, start, _)| *start)
    }

    /// Whether any layer keeps something.
    pub fn is_empty(&self) -> bool {
        self.floats == 0
    }

    /// Bytes of device memory that a conversation's states of a layer take,
    /// with the copies that are saved of recurrent ones.
    pub fn layer_bytes(&self, layer: usize) -> u64 {
        let found = self.layers.iter().find(|(index, _, _)| *index == layer);
        let Some(&(_, start, floats)) = found else {
            return 0;
        };
        let copies = match start < self.recurrent {
            true => 1 + CHECKPOINTS,
            false => 1,
        };
        (4 * floats * copies) as u64
    }
}

/// The states of one conversation on a device.
pub struct States {
    device: SharedDevice,
    layout: Arc<StateLayout>,
    /// The states after the positions so far, once there is room for them.
    live: Option<Span>,
    /// Copies of the recurrent part, oldest first, one for each that the CPU
    /// keeps of its own.
    saved: Vec<Span>,
    /// Memory for copies that holds none.
    spare: Vec<Span>,
}

impl States {
    pub fn new(device: &SharedDevice, layout: &Arc<StateLayout>) -> States {
        States {
            device: Arc::clone(device),
            layout: Arc::clone(layout),
            live: None,
            saved: Vec::new(),
            spare: Vec::new(),
        }
    }

    /// Bytes of device memory held.
    pub fn bytes(&self) -> u64 {
        let copies = self.saved.iter().chain(&self.spare);
        self.live.iter().chain(copies).map(|span| span.bytes).sum()
    }

    /// Where the states start, as shaders find them. Zero before there is
    /// room for them.
    pub fn address(&self) -> u64 {
        self.live.map_or(0, |live| live.address)
    }

    /// The recurrent part of what a span holds.
    fn recurrent(&self, span: Span) -> Span {
        span.floats(0, self.layout.recurrent)
    }

    /// The rings of the short convolutions.
    fn rings(&self, span: Span) -> Span {
        let layout = &self.layout;
        span.floats(layout.recurrent, layout.floats - layout.recurrent)
    }

    /// Makes room for the states, all zeros, and for the copies that are
    /// saved of them.
    pub fn reserve(&mut self) -> Result<()> {
        if self.live.is_some() || self.layout.is_empty() {
            return Ok(());
        }
        let live = allocate(&self.device, 4 * self.layout.floats as u64)?;
        self.live = Some(live);
        let mut program = Program::new();
        program.clear(live);
        lock(&self.device).run(&program)?;
        if self.layout.recurrent > 0 {
            for _ in 0..CHECKPOINTS {
                let copy = allocate(&self.device, 4 * self.layout.recurrent as u64)?;
                self.spare.push(copy);
            }
        }
        Ok(())
    }

    /// Saves a copy of the recurrent states, as the CPU has just done with
    /// its own. The oldest copy makes room when there are as many as it
    /// keeps.
    pub fn save(&mut self) -> Result<()> {
        let Some(live) = self.live else {
            return Ok(());
        };
        let copy = match self.spare.pop() {
            Some(copy) => copy,
            None if self.saved.is_empty() => return Ok(()),
            None => self.saved.remove(0),
        };
        let mut program = Program::new();
        program.copy(self.recurrent(live), copy);
        self.saved.push(copy);
        lock(&self.device).run(&program)
    }

    /// Keeps the first `kept` saved copies, as the CPU has just done when it
    /// cut its states back, and restores the last of them. Without any, the
    /// states start again from zeros.
    pub fn rewind(&mut self, kept: usize) -> Result<()> {
        let Some(live) = self.live else {
            return Ok(());
        };
        while self.saved.len() > kept {
            self.spare.extend(self.saved.pop());
        }
        let mut program = Program::new();
        match self.saved.last() {
            Some(copy) => program.copy(*copy, self.recurrent(live)),
            None => program.clear(self.recurrent(live)),
        }
        lock(&self.device).run(&program)
    }

    /// Writes the recurrent states, or saved copy `copy`, as the CPU writes
    /// its own.
    pub fn write_recurrent(&self, copy: Option<usize>, out: &mut Writer<'_>) -> Result<()> {
        let span = match copy {
            None => self.live.map(|live| self.recurrent(live)),
            Some(index) => self.saved.get(index).copied(),
        };
        self.write_span(span, self.layout.recurrent, out)
    }

    /// Writes the rings of the short convolutions.
    pub fn write_rings(&self, out: &mut Writer<'_>) -> Result<()> {
        let span = self.live.map(|live| self.rings(live));
        self.write_span(span, self.layout.floats - self.layout.recurrent, out)
    }

    /// Reads what [`write_recurrent`](Self::write_recurrent) wrote. Copies
    /// are read in order, after the states.
    pub fn read_recurrent(&mut self, copy: Option<usize>, input: &mut Reader<'_>) -> Result<()> {
        self.reserve()?;
        let mut floats = vec![0.0; self.layout.recurrent];
        input.f32s(&mut floats)?;
        let Some(live) = self.live else {
            return Ok(());
        };
        let span = match copy {
            None => {
                // What was saved before belongs to another context.
                self.spare.append(&mut self.saved);
                self.recurrent(live)
            }
            Some(_) => match self.spare.pop() {
                Some(copy) => {
                    self.saved.push(copy);
                    copy
                }
                None => return Ok(()),
            },
        };
        write_floats(&self.device, span, &floats)
    }

    /// Reads what [`write_rings`](Self::write_rings) wrote.
    pub fn read_rings(&mut self, input: &mut Reader<'_>) -> Result<()> {
        self.reserve()?;
        let mut floats = vec![0.0; self.layout.floats - self.layout.recurrent];
        input.f32s(&mut floats)?;
        match self.live {
            Some(live) => write_floats(&self.device, self.rings(live), &floats),
            None => Ok(()),
        }
    }

    /// Writes `floats` floats from device memory, or zeros where there is
    /// none, a piece at a time.
    fn write_span(&self, span: Option<Span>, floats: usize, out: &mut Writer<'_>) -> Result<()> {
        let Some(span) = span else {
            return out.f32s(&vec![0.0; floats]);
        };
        let mut open = lock(&self.device);
        let seen = open.allocate(span.bytes.min(READ_AT_ONCE), Place::Readback)?;
        let mut values = Vec::new();
        let mut at = 0;
        let written = loop {
            if at >= span.bytes {
                break Ok(());
            }
            let bytes = (span.bytes - at).min(READ_AT_ONCE);
            let mut program = Program::new();
            program.copy(span.slice(at, bytes), seen.slice(0, bytes));
            if let Err(error) = open.run(&program) {
                break Err(error);
            }
            values.resize(bytes as usize / 4, 0.0);
            // SAFETY: the memory is mapped and as long as this, and the
            // device is done with it.
            unsafe {
                let from: *const f32 = open.mapped(&seen).cast();
                std::ptr::copy_nonoverlapping(from, values.as_mut_ptr(), values.len());
            }
            if let Err(error) = out.f32s(&values) {
                break Err(error);
            }
            at += bytes;
        };
        open.free(seen);
        written
    }
}

impl Drop for States {
    fn drop(&mut self) {
        let mut open = lock(&self.device);
        let copies = self.saved.drain(..).chain(self.spare.drain(..));
        for span in self.live.take().into_iter().chain(copies) {
            open.free(span);
        }
    }
}

/// Memory for states. When the device's is full, it is in the system's,
/// which the device reads through the bus.
fn allocate(device: &SharedDevice, bytes: u64) -> Result<Span> {
    let mut open = lock(device);
    match open.allocate(bytes, Place::Device) {
        Ok(span) => Ok(span),
        Err(_) => open.allocate(bytes, Place::System),
    }
}

/// Writes floats to device memory.
fn write_floats(device: &SharedDevice, span: Span, floats: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = floats
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let mut open = lock(device);
    let written = open.write(&span.slice(0, bytes.len() as u64), &bytes);
    open.end_writes();
    written
}
