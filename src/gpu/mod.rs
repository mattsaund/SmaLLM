//! GPUs: what there are, and how they are asked to compute.
//!
//! | File          | Role                                                   |
//! |---------------|--------------------------------------------------------|
//! | `program.rs`  | What a device is asked to do, whatever its API.        |
//! | `pack.rs`     | Weights in the layouts that shaders read.              |
//! | `vulkan/`     | NVIDIA, AMD, Intel and ARM GPUs, through Vulkan.       |
//! | `metal/`      | Apple's GPUs, through Metal.                           |
//!
//! What a model asks of a device is in `model/device.rs`.

#[cfg(target_os = "macos")]
mod metal;
#[cfg_attr(any(target_env = "musl", not(any(unix, windows))), allow(dead_code))]
pub(crate) mod pack;
#[cfg_attr(any(target_env = "musl", not(any(unix, windows))), allow(dead_code))]
pub(crate) mod program;
// Static programs cannot open a driver.
#[cfg(not(any(target_os = "macos", target_env = "musl", not(any(unix, windows)))))]
mod vulkan;

use crate::error::{Error, Result};
use crate::gguf::Mapping;
use program::{Compiled, Place, Program, Span};

/// What kind of device a [`DeviceInfo`] is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    /// A graphics card with memory of its own.
    Card,
    /// A GPU that shares the system's memory.
    Integrated,
    /// The same, as fast as the memory is (Apple's).
    Unified,
    /// The CPU, behind a driver for GPUs.
    Cpu,
}

/// A device that models can run on.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    /// The API it is used through.
    pub backend: &'static str,
    /// Its number there.
    pub index: usize,
    pub name: String,
    pub kind: DeviceKind,
    /// Bytes of memory it has, and how many are free.
    pub memory: u64,
    pub available: u64,
}

/// Whether this build can use GPUs at all.
pub(crate) const SUPPORTED: bool = !cfg!(any(target_env = "musl", not(any(unix, windows))));

/// Where a model runs.
#[derive(Clone, Debug, Default)]
pub enum DeviceChoice {
    /// On the CPU.
    #[default]
    Cpu,
    /// On the graphics cards there are, as many of its layers as they know and
    /// have room for. The CPU runs the others.
    Auto,
    /// On these of the [`devices`]. One that the model fits on runs it alone.
    Devices(Vec<DeviceInfo>),
}

/// The GPUs that models can run on.
pub fn devices() -> Vec<DeviceInfo> {
    #[cfg(target_os = "macos")]
    return metal::devices();
    #[cfg(not(any(target_os = "macos", target_env = "musl", not(any(unix, windows)))))]
    return vulkan::devices();
    #[allow(unreachable_code)]
    Vec::new()
}

/// Those that are faster than the CPU, with the most free memory first.
pub(crate) fn cards() -> Vec<DeviceInfo> {
    let mut cards = devices();
    cards.retain(|device| matches!(device.kind, DeviceKind::Card | DeviceKind::Unified));
    cards.sort_by_key(|device| std::cmp::Reverse(device.available));
    cards
}

/// Opens a device that [`devices`] lists.
pub(crate) fn open(device: &DeviceInfo) -> Result<Box<dyn Backend>> {
    #[cfg(target_os = "macos")]
    return Ok(Box::new(metal::Metal::open(device.index)?));
    #[cfg(not(any(target_os = "macos", target_env = "musl", not(any(unix, windows)))))]
    return Ok(Box::new(vulkan::Vulkan::open(device.index)?));
    #[allow(unreachable_code)]
    Err(Error::unsupported(format!(
        "{}, in this build",
        device.name
    )))
}

/// An open device.
#[cfg_attr(any(target_env = "musl", not(any(unix, windows))), allow(dead_code))]
pub(crate) trait Backend: Send {
    /// Invocations that work in step, the size of the workgroups that are
    /// one subgroup.
    fn subgroup(&self) -> u32;

    /// Whether the device has matrix units, which [`MatMul`](program::Kernel::MatMul) uses.
    fn multiplies_matrices(&self) -> bool;

    /// Vectors that a workgroup of [`MatMul`](program::Kernel::MatMul) takes at
    /// most: 64, 128 or 256.
    fn most_across(&self) -> usize;

    /// Vectors that a tile of one expert's rows takes at most, for the
    /// products of experts with matrix units: 16, 32 or 64.
    fn most_expert_tile(&self) -> usize {
        64
    }

    /// Weights of a down projection up to which its activation is computed on
    /// the way, for every few rows again. That saves a step.
    fn fused_activation(&self) -> usize;

    /// Rows that a workgroup of [`MatVec`](program::Kernel::MatVec) computes,
    /// for up to four vectors. For more it is half of that.
    fn rows_at_once(&self) -> u32;

    /// The same for one vector, whose product waits for memory more than it
    /// computes, so that more workgroups are better.
    fn rows_alone(&self) -> u32 {
        self.rows_at_once()
    }

    /// The most subgroups that a workgroup of
    /// [`MatVec`](program::Kernel::MatVec) may have, which take parts of the
    /// columns of its rows.
    fn matvec_subgroups(&self) -> u32 {
        1
    }

    /// Whether the kernels of convolutions and recurrent blocks save the
    /// steps of a few rows: [`Conv`](program::Kernel::Conv),
    /// [`Scan`](program::Kernel::Scan), [`Delta`](program::Kernel::Delta)
    /// and [`Gated`](program::Kernel::Gated) apply what a norm taken apart
    /// scales each row by, a delta net's scan convolves a single row's inputs
    /// itself, and `Gated` makes small groups of a norm one subgroup each.
    /// Metal's kernels do not have these modes yet, so its blocks are
    /// recorded as they were before.
    fn fuses_recurrent(&self) -> bool {
        false
    }

    /// Whether [`MatVec`](program::Kernel::MatVec) adds up what the experts
    /// of each row put out, each times its weight, as its last projection
    /// of a few rows computes them, so that
    /// [`Mix`](program::Kernel::Mix) is no step of its own. Metal's does not
    /// yet.
    fn mixes_experts(&self) -> bool {
        false
    }

    /// Whether [`Gate`](program::Kernel::Gate) adds the biases of experts'
    /// gate and up projections to tiles of sorted pairs, and
    /// [`Mix`](program::Kernel::Mix) those of their last projections to what
    /// they put out (gpt-oss), so that [`Bias`](program::Kernel::Bias) is no
    /// step after each product. Metal's kernels do not yet.
    fn adds_expert_biases(&self) -> bool {
        false
    }

    /// Whether one dispatch of [`MatVec`](program::Kernel::MatVec) takes
    /// several chunks of up to eight vectors, one for each workgroup row of
    /// the grid, so that a product with many vectors is one step. Metal's
    /// kernel takes one chunk.
    fn batches_vectors(&self) -> bool {
        false
    }

    /// How many workgroups keep the device busy.
    fn at_once(&self) -> usize;

    /// Bytes of shared memory that a workgroup may have.
    fn shared_memory(&self) -> usize;

    /// The device's cores, each of which runs a few workgroups at a time.
    fn cores(&self) -> usize;

    /// Bytes that one allocation may have.
    fn max_allocation(&self) -> u64;

    /// Whether upload memory is the device's own, so that programs can
    /// compute in it.
    fn upload_is_local(&self) -> bool;

    /// Whether the CPU reads results where the shaders wrote them.
    fn unified(&self) -> bool {
        false
    }

    /// Whether shaders read weights in the layouts of the file.
    fn reads_files(&self) -> bool {
        false
    }

    /// A part of the model's file as memory of the device, if it can be.
    fn file_span(&mut self, _map: &Mapping, _start: usize, _bytes: usize) -> Option<Span> {
        None
    }

    fn allocate(&mut self, bytes: u64, place: Place) -> Result<Span>;

    /// Frees what [`allocate`](Self::allocate) gave, once the device is done.
    fn free(&mut self, span: Span);

    /// Where the CPU sees a span of upload or readback memory.
    fn mapped(&self, span: &Span) -> *mut u8;

    /// Writes to device memory, through memory that the CPU sees.
    fn write(&mut self, to: &Span, bytes: &[u8]) -> Result<()>;

    /// Frees the memory that writes went through.
    fn end_writes(&mut self);

    /// Translates a program.
    fn compile(&mut self, program: &Program) -> Result<Compiled>;

    /// Frees a program once the device is done with it.
    fn discard(&mut self, compiled: Compiled);

    /// Starts a program, once the one before has ended.
    fn submit(&mut self, compiled: Compiled) -> Result<()>;

    /// Waits until the last program has ended.
    fn wait(&mut self) -> Result<()>;

    /// Runs a program once.
    fn run(&mut self, program: &Program) -> Result<()> {
        let compiled = self.compile(program)?;
        let ran = self.submit(compiled).and_then(|()| self.wait());
        self.discard(compiled);
        ran
    }
}
