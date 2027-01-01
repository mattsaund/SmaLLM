//! Apple's GPUs through Metal.
//!
//! The memory is the system's, which the GPU reads as it is. So the weights
//! stay in the file's mapping, in the layouts of the file, and results are
//! read where the shaders wrote them. Shaders are compiled from their source
//! when a model needs them, which the system remembers between runs.
//!
//! Metal does not keep recorded commands, so a program is encoded again for
//! every run. That is done while the run before is still at work.

mod objc;

use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::sync::OnceLock;
use std::time::Instant;

use super::program::{CONSTANTS, Compiled, Groups, Kernel, Place, Program, Push, Span, Step};
use super::{Backend, DeviceInfo, DeviceKind, Feature};
use crate::error::{Error, Result};
use crate::gguf::Mapping;
use crate::pulse;
use objc::{Id, NIL, Runtime, Size, msg};

/// The device there is, if its GPU does what the shaders need.
pub fn devices() -> Vec<DeviceInfo> {
    static FOUND: OnceLock<Option<(String, u64)>> = OnceLock::new();
    let Some(runtime) = Runtime::get() else {
        return Vec::new();
    };
    let found = FOUND.get_or_init(|| {
        let device = runtime.device();
        if device.is_null() {
            return None;
        }
        // SAFETY: the messages are ones that devices know.
        runtime.pooled(|| unsafe {
            // The family of the M1, which has what the shaders use, and buffers
            // that are passed by address.
            let modern = msg!(runtime, device, c"supportsFamily:" (1007 => isize) -> bool);
            let tier = msg!(runtime, device, c"argumentBuffersSupport" -> usize);
            let name = objc::text(runtime, msg!(runtime, device, c"name" -> Id));
            let memory = msg!(runtime, device, c"recommendedMaxWorkingSetSize" -> u64);
            msg!(runtime, device, c"release");
            (modern && tier >= 1).then_some((name, memory))
        })
    });
    let Some((name, memory)) = found else {
        return Vec::new();
    };
    vec![DeviceInfo {
        backend: "Metal",
        index: 0,
        name: name.clone(),
        kind: DeviceKind::Unified,
        memory: *memory,
        available: *memory,
    }]
}

/// One buffer.
struct Block {
    buffer: Id,
    bytes: u64,
    address: u64,
    contents: *mut u8,
}

/// The library of a shader's source, with the sizes of what its threads share.
struct Shader {
    library: Id,
}

/// A step, ready to be encoded.
enum Encoded {
    Dispatch {
        pipeline: Id,
        push: Push,
        groups: Size,
        threads: Size,
    },
    Barrier,
    Copy {
        from: Span,
        to: Span,
    },
    Fill(Span, u8),
}

/// A program.
struct Commands {
    steps: Vec<Encoded>,
    /// Seconds that the GPU took for it the last time.
    took: f64,
}

/// Commands that were encoded ahead.
struct Ahead {
    program: usize,
    buffer: Id,
}

/// An open device.
pub struct Metal {
    runtime: &'static Runtime,
    device: Id,
    queue: Id,
    blocks: Vec<Option<Block>>,
    /// Blocks over the pages of the file, with where in it each starts.
    views: Vec<(u64, usize)>,
    shaders: HashMap<Kernel, Shader>,
    pipelines: HashMap<(Kernel, [u32; CONSTANTS]), (Id, Size)>,
    programs: Vec<Option<Commands>>,
    ahead: Option<Ahead>,
    /// The command buffer that may still run, its program, and when it began.
    running: Option<(Id, usize, Instant)>,
    used: u64,
}

// SAFETY: Metal's objects may be used by any thread, and a `Metal` is used by
// one at a time.
unsafe impl Send for Metal {}

/// The source of a kernel, with what it includes.
fn source(kernel: Kernel) -> [&'static str; 5] {
    const COMMON: &str = include_str!("shaders/common.metal");
    const TILES: &str = include_str!("shaders/tiles.metal");
    const FORMATS: &str = include_str!("shaders/formats.metal");
    const ACTIVATION: &str = include_str!("shaders/activation.metal");
    const HEADS: &str = include_str!("shaders/heads.metal");
    const STATES: &str = include_str!("shaders/states.metal");
    match kernel {
        Kernel::MatVec => [
            COMMON,
            FORMATS,
            ACTIVATION,
            "",
            include_str!("shaders/matvec.metal"),
        ],
        Kernel::MatMul => [
            COMMON,
            TILES,
            FORMATS,
            "",
            include_str!("shaders/matmul.metal"),
        ],
        Kernel::Reduce => [COMMON, TILES, "", "", include_str!("shaders/reduce.metal")],
        Kernel::Norm => [COMMON, TILES, "", "", include_str!("shaders/norm.metal")],
        Kernel::Gate => [
            COMMON,
            TILES,
            ACTIVATION,
            "",
            include_str!("shaders/gate.metal"),
        ],
        Kernel::Bias => [COMMON, TILES, "", "", include_str!("shaders/bias.metal")],
        Kernel::Embed => [COMMON, FORMATS, "", "", include_str!("shaders/embed.metal")],
        Kernel::Cache => [
            COMMON,
            TILES,
            HEADS,
            "",
            include_str!("shaders/cache.metal"),
        ],
        Kernel::Query => [
            COMMON,
            TILES,
            HEADS,
            "",
            include_str!("shaders/query.metal"),
        ],
        Kernel::Attend => [
            COMMON,
            TILES,
            HEADS,
            "",
            include_str!("shaders/attend.metal"),
        ],
        Kernel::AttendMany => [
            COMMON,
            TILES,
            HEADS,
            "",
            include_str!("shaders/attend_many.metal"),
        ],
        Kernel::Choose => [COMMON, "", "", "", include_str!("shaders/choose.metal")],
        Kernel::Sort => [COMMON, "", "", "", include_str!("shaders/sort.metal")],
        Kernel::Gather => [COMMON, TILES, "", "", include_str!("shaders/gather.metal")],
        Kernel::Mix => [COMMON, TILES, "", "", include_str!("shaders/mix.metal")],
        Kernel::Conv => [
            COMMON,
            TILES,
            STATES,
            "",
            include_str!("shaders/conv.metal"),
        ],
        Kernel::LowRank => [
            COMMON,
            TILES,
            STATES,
            "",
            include_str!("shaders/low_rank.metal"),
        ],
        Kernel::Scan => [
            COMMON,
            TILES,
            STATES,
            "",
            include_str!("shaders/scan.metal"),
        ],
        Kernel::ScanMany => [
            COMMON,
            TILES,
            STATES,
            "",
            include_str!("shaders/scan_many.metal"),
        ],
        Kernel::Delta => [
            COMMON,
            TILES,
            STATES,
            "",
            include_str!("shaders/delta.metal"),
        ],
        Kernel::DeltaMany => [
            COMMON,
            TILES,
            STATES,
            "",
            include_str!("shaders/delta_many.metal"),
        ],
        Kernel::Gated => [
            COMMON,
            TILES,
            STATES,
            "",
            include_str!("shaders/gated.metal"),
        ],
        // The kernels of what came to Vulkan after 0.7.3 have no shaders here
        // yet. Metal says so in `Backend::has` and the planner keeps those
        // blocks on the CPU (`model/device/support.rs`), so these are never
        // compiled. Top is for a slow bus, and the memory of Apple's GPUs is
        // the system's.
        Kernel::Inputs
        | Kernel::Streams
        | Kernel::Sparse
        | Kernel::Latent
        | Kernel::Top
        | Kernel::Pack
        | Kernel::Turn
        | Kernel::Relative
        | Kernel::Convolve
        | Kernel::Places => [COMMON, "", "", "", ""],
    }
}

/// Threads of a threadgroup.
fn threads(kernel: Kernel, constants: &[u32; CONSTANTS]) -> usize {
    match kernel {
        // One SIMD group, or as many as share the rows that they unpack.
        Kernel::MatVec => 32,
        Kernel::MatMul => 4 * constants[3] as usize,
        // One SIMD group for each row, whose sums and maxima need no barrier.
        Kernel::Choose => 32,
        // One threadgroup sorts every pair, as Vulkan's does.
        Kernel::Sort => 256,
        _ => 128,
    }
}

impl Metal {
    /// Opens the only device there is.
    pub fn open(_index: usize) -> Result<Metal> {
        let runtime = Runtime::get().ok_or_else(|| Error::unsupported("no Metal here"))?;
        let device = runtime.device();
        if device.is_null() {
            return Err(Error::unsupported("there is no GPU"));
        }
        // SAFETY: a device makes a queue, which this owns.
        let queue = unsafe { msg!(runtime, device, c"newCommandQueue" -> Id) };
        Ok(Metal {
            runtime,
            device,
            queue,
            blocks: Vec::new(),
            views: Vec::new(),
            shaders: HashMap::new(),
            pipelines: HashMap::new(),
            programs: Vec::new(),
            ahead: None,
            running: None,
            used: 0,
        })
    }

    /// Keeps a buffer, which this now owns.
    fn keep(&mut self, buffer: Id, bytes: u64) -> Span {
        let runtime = self.runtime;
        // SAFETY: the buffer is one, and lives as long as the block.
        let (address, contents) = unsafe {
            (
                msg!(runtime, buffer, c"gpuAddress" -> u64),
                msg!(runtime, buffer, c"contents" -> *mut u8),
            )
        };
        let block = Block {
            buffer,
            bytes,
            address,
            contents,
        };
        let index = match self.blocks.iter().position(Option::is_none) {
            Some(gap) => gap,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[index] = Some(block);
        Span {
            block: index as u32,
            offset: 0,
            bytes,
            address,
        }
    }

    fn block(&self, span: &Span) -> &Block {
        let block = self.blocks[span.block as usize].as_ref();
        block.expect("a span of memory that was freed")
    }

    /// What an error object says.
    fn problem(&self, what: &str, error: Id) -> Error {
        let runtime = self.runtime;
        // SAFETY: the error is one, or nil.
        let text = match error.is_null() {
            true => String::new(),
            false => unsafe {
                objc::text(runtime, msg!(runtime, error, c"localizedDescription" -> Id))
            },
        };
        Error::invalid(format!("Metal: {what}: {text}"))
    }

    /// The library of a kernel's source.
    fn library(&mut self, kernel: Kernel) -> Result<Id> {
        if let Some(shader) = self.shaders.get(&kernel) {
            return Ok(shader.library);
        }
        let runtime = self.runtime;
        let text = source(kernel).concat();
        let text = CString::new(text).expect("a source without zero bytes");
        let mut error = NIL;
        // SAFETY: the messages are ones that the objects know, and what they
        // return is checked. The pool releases the string.
        let library = runtime.pooled(|| unsafe {
            let source = objc::string(runtime, &text);
            let made = msg!(
                runtime,
                self.device,
                c"newLibraryWithSource:options:error:"
                    (source => Id, NIL => Id, &raw mut error => *mut Id) -> Id
            );
            match made.is_null() {
                true => Err(self.problem(&format!("{kernel:?}"), error)),
                false => Ok(made),
            }
        })?;
        self.shaders.insert(kernel, Shader { library });
        Ok(library)
    }

    /// The pipeline of `kernel` with these constants, and its threads.
    fn pipeline(&mut self, kernel: Kernel, constants: &[u32; CONSTANTS]) -> Result<(Id, Size)> {
        let key = (kernel, *constants);
        if let Some(pipeline) = self.pipelines.get(&key) {
            return Ok(*pipeline);
        }
        let library = self.library(kernel)?;
        let runtime = self.runtime;
        let mut error = NIL;
        // SAFETY: as above. The constants are copied by the message.
        let pipeline = runtime.pooled(|| unsafe {
            let class = runtime.class(c"MTLFunctionConstantValues");
            let values = msg!(runtime, class, c"new" -> Id);
            for (index, value) in constants.iter().enumerate() {
                msg!(
                    runtime,
                    values,
                    c"setConstantValue:type:atIndex:"
                        ((value as *const u32).cast() => *const c_void,
                         objc::TYPE_UINT => usize, index => usize)
                );
            }
            let name = objc::string(runtime, c"run");
            let function = msg!(
                runtime,
                library,
                c"newFunctionWithName:constantValues:error:"
                    (name => Id, values => Id, &raw mut error => *mut Id) -> Id
            );
            msg!(runtime, values, c"release");
            if function.is_null() {
                return Err(self.problem(&format!("{kernel:?}"), error));
            }
            let pipeline = msg!(
                runtime,
                self.device,
                c"newComputePipelineStateWithFunction:error:"
                    (function => Id, &raw mut error => *mut Id) -> Id
            );
            msg!(runtime, function, c"release");
            match pipeline.is_null() {
                true => Err(self.problem(&format!("{kernel:?}"), error)),
                false => Ok(pipeline),
            }
        })?;
        let size = Size {
            width: threads(kernel, constants),
            height: 1,
            depth: 1,
        };
        self.pipelines.insert(key, (pipeline, size));
        Ok((pipeline, size))
    }

    /// Encodes a program into a command buffer, which the caller owns.
    fn encode(&self, number: usize) -> Id {
        let runtime = self.runtime;
        let commands = self.programs[number].as_ref().expect("a program");
        let buffers: Vec<Id> = self.blocks.iter().flatten().map(|b| b.buffer).collect();
        // SAFETY: the messages are ones that the objects know. The command
        // buffer does not keep what it uses, but nothing is released while a
        // program may run. The pool releases the encoders.
        runtime.pooled(|| unsafe {
            let buffer = msg!(
                runtime,
                self.queue,
                c"commandBufferWithUnretainedReferences" -> Id
            );
            msg!(runtime, buffer, c"retain" -> Id);
            let compute = || {
                let encoder = msg!(
                    runtime,
                    buffer,
                    c"computeCommandEncoderWithDispatchType:" (objc::CONCURRENT => usize) -> Id
                );
                msg!(
                    runtime,
                    encoder,
                    c"useResources:count:usage:"
                        (buffers.as_ptr() => *const Id, buffers.len() => usize,
                         objc::USAGE_READ_WRITE => usize)
                );
                encoder
            };
            let mut encoder = NIL;
            let mut bound = NIL;
            let set_pipeline = runtime.selector(c"setComputePipelineState:");
            let set_bytes = runtime.selector(c"setBytes:length:atIndex:");
            let dispatch = runtime.selector(c"dispatchThreadgroups:threadsPerThreadgroup:");
            type SetPipeline = unsafe extern "C" fn(Id, Id, Id);
            type SetBytes = unsafe extern "C" fn(Id, Id, *const c_void, usize, usize);
            type DispatchGroups = unsafe extern "C" fn(Id, Id, Size, Size);
            let send_pipeline: SetPipeline = std::mem::transmute(runtime.send);
            let send_bytes: SetBytes = std::mem::transmute(runtime.send);
            let send_dispatch: DispatchGroups = std::mem::transmute(runtime.send);
            for step in &commands.steps {
                match step {
                    Encoded::Dispatch {
                        pipeline,
                        push,
                        groups,
                        threads,
                    } => {
                        if encoder.is_null() {
                            encoder = compute();
                            bound = NIL;
                        }
                        if bound != *pipeline {
                            send_pipeline(encoder, set_pipeline, *pipeline);
                            bound = *pipeline;
                        }
                        let bytes = push.bytes();
                        send_bytes(encoder, set_bytes, bytes.as_ptr().cast(), bytes.len(), 0);
                        send_dispatch(encoder, dispatch, *groups, *threads);
                    }
                    Encoded::Barrier if encoder.is_null() => {}
                    Encoded::Barrier => msg!(
                        runtime,
                        encoder,
                        c"memoryBarrierWithScope:" (objc::SCOPE_BUFFERS => usize)
                    ),
                    Encoded::Copy { .. } | Encoded::Fill(..) => {
                        if !encoder.is_null() {
                            msg!(runtime, encoder, c"endEncoding");
                            encoder = NIL;
                        }
                        self.blit(buffer, step);
                    }
                }
            }
            if !encoder.is_null() {
                msg!(runtime, encoder, c"endEncoding");
            }
            buffer
        })
    }

    /// Encodes a copy, or a fill of memory.
    ///
    /// # Safety
    ///
    /// `buffer` is a command buffer without an open encoder, and there is a
    /// pool.
    unsafe fn blit(&self, buffer: Id, step: &Encoded) {
        let runtime = self.runtime;
        unsafe {
            let encoder = msg!(runtime, buffer, c"blitCommandEncoder" -> Id);
            match step {
                Encoded::Copy { from, to } => msg!(
                    runtime,
                    encoder,
                    c"copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"
                        (self.block(from).buffer => Id, from.offset as usize => usize,
                         self.block(to).buffer => Id, to.offset as usize => usize,
                         from.bytes as usize => usize)
                ),
                Encoded::Fill(span, byte) => {
                    let range = objc::Range {
                        start: span.offset as usize,
                        len: span.bytes as usize,
                    };
                    msg!(
                        runtime,
                        encoder,
                        c"fillBuffer:range:value:"
                            (self.block(span).buffer => Id, range => objc::Range, *byte => u8)
                    );
                }
                _ => {}
            }
            msg!(runtime, encoder, c"endEncoding");
        }
    }

    /// Lets go of commands that were encoded ahead.
    fn drop_ahead(&mut self) {
        if let Some(ahead) = self.ahead.take() {
            // SAFETY: this owns the buffer, and it was not committed.
            unsafe { msg!(self.runtime, ahead.buffer, c"release") };
        }
    }
}

impl Backend for Metal {
    fn has(feature: Feature) -> bool {
        // Not yet. The kernels of Gemma's blocks and of latent attention are
        // named in `source` without a body, the attention shaders here read
        // the end of a row only where every row attends both ways, and
        // `choose.metal` knows no groups and chooses by the weights, and
        // `heads.metal` has no slopes of ALiBi. Control vectors would take
        // the norm's kernel as it is, but were not tried here. Apple's GPUs
        // read the logits where they are, so they need no `Top`. The shaders
        // have what encoders need, which was not tried here either. Products
        // that are added to others (kind 3 of `MatMul`) are missing, and so are
        // the cache of bytes in `heads.metal` and the parts of a context in
        // `attend.metal`.
        match feature {
            Feature::Gemma
            | Feature::Embeddings
            | Feature::Routing
            | Feature::Latent
            | Feature::Steering
            | Feature::Alibi
            | Feature::Top
            | Feature::Encoders
            | Feature::Adapters
            | Feature::SmallCache
            | Feature::SharedContext => false,
        }
    }

    fn subgroup(&self) -> u32 {
        32
    }

    fn multiplies_matrices(&self) -> bool {
        true
    }

    fn most_across(&self) -> usize {
        64
    }

    fn most_expert_tile(&self) -> usize {
        // Granite 3.1 1B A400M read prompts of 512 tokens at 3,021 tokens per
        // second on an M4 with tiles of 32, at 2,754 with 64 and 2,778 with 16:
        // its experts' rows fill smaller tiles better.
        32
    }

    fn fused_activation(&self) -> usize {
        0
    }

    fn rows_at_once(&self) -> u32 {
        2
    }

    fn at_once(&self) -> usize {
        // Splitting columns gains nothing here.
        1
    }

    fn shared_memory(&self) -> usize {
        // What every Apple GPU has for a threadgroup.
        32 << 10
    }

    fn cores(&self) -> usize {
        // The fewest an Apple GPU has. Only the delta nets' scan of many rows
        // reads it, whose chunks threadgroup memory limits first.
        7
    }

    fn unified(&self) -> bool {
        true
    }

    fn reads_files(&self) -> bool {
        true
    }

    fn max_allocation(&self) -> u64 {
        // SAFETY: devices know this message.
        unsafe { msg!(self.runtime, self.device, c"maxBufferLength" -> usize) as u64 }
    }

    fn upload_is_local(&self) -> bool {
        true
    }

    fn file_span(&mut self, map: &Mapping, start: usize, bytes: usize) -> Option<Span> {
        let file = map.as_slice();
        let found = self.views.iter().find_map(|&(first, block)| {
            let view = self.blocks[block].as_ref()?;
            let end = (start + bytes) as u64;
            let inside = first <= start as u64 && end <= first + view.bytes;
            inside.then(|| Span {
                block: block as u32,
                offset: start as u64 - first,
                bytes: bytes as u64,
                address: view.address + start as u64 - first,
            })
        });
        if found.is_some() || !map.is_mapped() {
            return found;
        }
        // A view over whole pages, as long as a buffer may be. A tensor that
        // reaches past its end gets the next one.
        const PAGE: usize = 16 << 10;
        let first = start / PAGE * PAGE;
        let most = (self.max_allocation() as usize) / PAGE * PAGE;
        let len = (file.len() - first).next_multiple_of(PAGE).min(most);
        if start + bytes > first + len || file.as_ptr() as usize % PAGE != 0 {
            return None;
        }
        let runtime = self.runtime;
        // SAFETY: the range is of whole pages of the mapping, which the caller
        // keeps for as long as the device. Nobody writes to it.
        let buffer = unsafe {
            msg!(
                runtime,
                self.device,
                c"newBufferWithBytesNoCopy:length:options:deallocator:"
                    (file.as_ptr().add(first).cast_mut().cast() => *mut c_void, len => usize,
                     objc::SHARED_UNTRACKED => usize, NIL => Id) -> Id
            )
        };
        if buffer.is_null() {
            return None;
        }
        let view = self.keep(buffer, len as u64);
        self.views.push((first as u64, view.block as usize));
        Some(view.slice((start - first) as u64, bytes as u64))
    }

    fn allocate(&mut self, bytes: u64, _place: Place) -> Result<Span> {
        let bytes = bytes.max(16).next_multiple_of(16);
        // SAFETY: the device returns a buffer, or nil.
        let buffer = unsafe {
            msg!(
                self.runtime,
                self.device,
                c"newBufferWithLength:options:"
                    (bytes as usize => usize, objc::SHARED_UNTRACKED => usize) -> Id
            )
        };
        if buffer.is_null() {
            return Err(Error::invalid("out of GPU memory"));
        }
        self.used += bytes;
        Ok(self.keep(buffer, bytes))
    }

    fn free(&mut self, span: Span) {
        let _ = self.wait();
        self.drop_ahead();
        if let Some(block) = self.blocks[span.block as usize].take() {
            self.used = self.used.saturating_sub(block.bytes);
            // SAFETY: this owns the buffer, and nothing uses it any more.
            unsafe { msg!(self.runtime, block.buffer, c"release") };
        }
    }

    fn mapped(&self, span: &Span) -> *mut u8 {
        // SAFETY: a span lies inside its block.
        unsafe { self.block(span).contents.add(span.offset as usize) }
    }

    fn write(&mut self, to: &Span, bytes: &[u8]) -> Result<()> {
        assert!(bytes.len() as u64 <= to.bytes, "a write past the end");
        // SAFETY: the span is as long as the bytes, and nothing reads it yet.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.mapped(to), bytes.len()) };
        Ok(())
    }

    fn end_writes(&mut self) {}

    fn compile(&mut self, program: &Program) -> Result<Compiled> {
        let mut steps = Vec::with_capacity(program.steps.len());
        for step in &program.steps {
            steps.push(match step {
                Step::Dispatch(dispatch) => {
                    let (pipeline, threads) =
                        self.pipeline(dispatch.kernel, &dispatch.constants)?;
                    let Groups([x, y, z]) = dispatch.groups;
                    let groups = Size {
                        width: x as usize,
                        height: y as usize,
                        depth: z as usize,
                    };
                    Encoded::Dispatch {
                        pipeline,
                        push: dispatch.push.clone(),
                        groups,
                        threads,
                    }
                }
                Step::Barrier => Encoded::Barrier,
                Step::Copy { from, to } | Step::CopyOut { from, to } => Encoded::Copy {
                    from: *from,
                    to: *to,
                },
                Step::Fill(span, byte) => Encoded::Fill(*span, *byte),
            });
        }
        let commands = Commands { steps, took: 0.0 };
        let number = match self.programs.iter().position(Option::is_none) {
            Some(gap) => gap,
            None => {
                self.programs.push(None);
                self.programs.len() - 1
            }
        };
        self.programs[number] = Some(commands);
        Ok(Compiled(number))
    }

    fn discard(&mut self, compiled: Compiled) {
        let _ = self.wait();
        if self
            .ahead
            .as_ref()
            .is_some_and(|ahead| ahead.program == compiled.0)
        {
            self.drop_ahead();
        }
        self.programs[compiled.0] = None;
    }

    fn submit(&mut self, compiled: Compiled) -> Result<()> {
        self.wait()?;
        let buffer = match self.ahead.take() {
            Some(ahead) if ahead.program == compiled.0 => ahead.buffer,
            other => {
                self.ahead = other;
                self.drop_ahead();
                self.encode(compiled.0)
            }
        };
        // SAFETY: the buffer is encoded, and is committed once.
        unsafe { msg!(self.runtime, buffer, c"commit") };
        self.running = Some((buffer, compiled.0, Instant::now()));
        // Most programs are run again and again.
        let buffer = self.encode(compiled.0);
        self.ahead = Some(Ahead {
            program: compiled.0,
            buffer,
        });
        Ok(())
    }

    fn wait(&mut self) -> Result<()> {
        let Some((buffer, number, start)) = self.running.take() else {
            return Ok(());
        };
        let runtime = self.runtime;
        // Waking up takes a good part of a millisecond, and sleeping for a
        // given time takes longer than that time. So this looks for the end of
        // a short program all along, as of the tokens of a small model, and
        // sleeps through a long one.
        let took = self.programs[number]
            .as_ref()
            .map_or(0.0, |program| program.took);
        let look = if took < 0.025 { 0.03 } else { 0.0 };
        let mut seconds = 0.0;
        // SAFETY: the buffer was committed, and this owns it.
        let problem = runtime.pooled(|| unsafe {
            loop {
                let status = msg!(runtime, buffer, c"status" -> usize);
                if status >= objc::STATUS_COMPLETED {
                    break;
                }
                match start.elapsed().as_secs_f64() < look {
                    true => std::hint::spin_loop(),
                    false => msg!(runtime, buffer, c"waitUntilCompleted"),
                }
            }
            seconds = msg!(runtime, buffer, c"GPUEndTime" -> f64)
                - msg!(runtime, buffer, c"GPUStartTime" -> f64);
            let failed = msg!(runtime, buffer, c"status" -> usize) == objc::STATUS_ERROR;
            let error = msg!(runtime, buffer, c"error" -> Id);
            let problem = failed.then(|| self.problem("the GPU stopped working", error));
            msg!(runtime, buffer, c"release");
            problem
        });
        if let Some(program) = &mut self.programs[number] {
            program.took = seconds;
        }
        pulse::beat();
        problem.map_or(Ok(()), Err)
    }
}

impl Drop for Metal {
    fn drop(&mut self) {
        let _ = self.wait();
        self.drop_ahead();
        let runtime = self.runtime;
        let pipelines = self.pipelines.values().map(|(pipeline, _)| *pipeline);
        let libraries = self.shaders.values().map(|shader| shader.library);
        let buffers = self.blocks.iter().flatten().map(|block| block.buffer);
        let objects = pipelines.chain(libraries).chain(buffers);
        for object in objects.chain([self.queue, self.device]) {
            // SAFETY: this owns the objects, and the GPU is done with them.
            unsafe { msg!(runtime, object, c"release") };
        }
    }
}

#[cfg(test)]
mod tests;
