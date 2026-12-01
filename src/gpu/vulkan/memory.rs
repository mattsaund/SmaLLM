//! Device memory.

use std::ffi::c_void;
use std::ptr;

use super::check;
use super::ffi::{self, bits, kind};
use crate::error::{Error, Result};
use crate::gpu::program::{Place, Span};

/// One allocation, with a buffer over all of it.
pub struct Block {
    memory: ffi::DeviceMemory,
    pub buffer: ffi::Buffer,
    bytes: u64,
    /// Where the CPU sees it, if it does.
    mapped: *mut u8,
}

/// The memory of one device that a backend has allocated.
pub struct Memory {
    device: ffi::Device,
    types: ffi::MemoryProperties,
    /// Freed blocks leave a gap, so that the others keep their numbers.
    blocks: Vec<Option<Block>>,
    /// Bytes allocated.
    pub used: u64,
}

impl Memory {
    pub fn new(device: ffi::Device, types: ffi::MemoryProperties) -> Memory {
        Memory {
            device,
            types,
            blocks: Vec::new(),
            used: 0,
        }
    }

    /// The memory type for `place` among those a buffer may use: the first
    /// that has every flag of the best set that any type has.
    fn type_for(&self, place: Place, allowed: u32) -> Option<u32> {
        let visible = bits::MEMORY_HOST_VISIBLE | bits::MEMORY_HOST_COHERENT;
        let wishes: &[u32] = match place {
            Place::Device => &[bits::MEMORY_DEVICE_LOCAL, 0],
            Place::Upload => &[visible | bits::MEMORY_DEVICE_LOCAL, visible],
            Place::Readback => &[visible | bits::MEMORY_HOST_CACHED, visible],
            Place::System => &[visible],
        };
        let types = &self.types.types[..self.types.type_count as usize];
        // Memory that is not the device's own, if there is any.
        let without = match place {
            Place::System => bits::MEMORY_DEVICE_LOCAL,
            _ => 0,
        };
        wishes.iter().find_map(|wish| {
            let fits = |(index, ty): &(usize, &ffi::MemoryType)| {
                allowed & (1 << index) != 0 && ty.flags & (wish | without) == *wish
            };
            let (index, _) = types.iter().enumerate().find(fits)?;
            Some(index as u32)
        })
    }

    /// Whether upload memory is the device's own.
    pub fn upload_is_local(&self) -> bool {
        self.type_for(Place::Upload, u32::MAX).is_some_and(|index| {
            self.types.types[index as usize].flags & bits::MEMORY_DEVICE_LOCAL != 0
        })
    }

    /// Allocates a block of `bytes`.
    pub fn allocate(&mut self, f: &ffi::DeviceFunctions, bytes: u64, place: Place) -> Result<Span> {
        // Word by word is how everything is read and copied.
        let bytes = bytes.max(16).next_multiple_of(16);
        let info = ffi::BufferCreateInfo {
            kind: kind::BUFFER_CREATE_INFO,
            next: ptr::null(),
            flags: 0,
            size: bytes,
            usage: bits::USAGE_STORAGE
                | bits::USAGE_TRANSFER_SRC
                | bits::USAGE_TRANSFER_DST
                | bits::USAGE_INDIRECT
                | bits::USAGE_DEVICE_ADDRESS,
            sharing: 0,
            family_count: 0,
            families: ptr::null(),
        };
        let mut buffer = 0;
        // SAFETY: the device is alive and the structure is complete. So it is
        // in every call below, and what they return is checked before use.
        check("a buffer", unsafe {
            (f.create_buffer)(self.device, &info, ptr::null(), &mut buffer)
        })?;
        let mut needs = ffi::MemoryRequirements::default();
        // SAFETY: see above.
        unsafe { (f.buffer_requirements)(self.device, buffer, &mut needs) };
        let allocated = match self.type_for(place, needs.type_bits) {
            Some(ty) => self.back(f, buffer, needs.size, ty),
            None => Err(Error::invalid("the GPU has no memory of the kind needed")),
        };
        let (memory, address, mapped) = match allocated {
            Ok(backed) => backed,
            Err(error) => {
                // SAFETY: nothing uses the buffer.
                unsafe { (f.destroy_buffer)(self.device, buffer, ptr::null()) };
                return Err(error);
            }
        };
        let block = Block {
            memory,
            buffer,
            bytes,
            mapped,
        };
        self.used += bytes;
        let index = match self.blocks.iter().position(Option::is_none) {
            Some(gap) => gap,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[index] = Some(block);
        Ok(Span {
            block: index as u32,
            offset: 0,
            bytes,
            address,
        })
    }

    /// Gives `buffer` memory. Returns it, its address for shaders, and where
    /// the CPU sees it.
    fn back(
        &self,
        f: &ffi::DeviceFunctions,
        buffer: ffi::Buffer,
        size: u64,
        type_index: u32,
    ) -> Result<(ffi::DeviceMemory, u64, *mut u8)> {
        let flags = ffi::MemoryAllocateFlagsInfo {
            kind: kind::MEMORY_ALLOCATE_FLAGS_INFO,
            next: ptr::null(),
            flags: bits::ALLOCATE_DEVICE_ADDRESS,
            device_mask: 0,
        };
        let info = ffi::MemoryAllocateInfo {
            kind: kind::MEMORY_ALLOCATE_INFO,
            next: (&raw const flags).cast(),
            size,
            type_index,
        };
        let mut memory = 0;
        // SAFETY: the structures are complete and outlive the call.
        check("memory of the GPU", unsafe {
            (f.allocate_memory)(self.device, &info, ptr::null(), &mut memory)
        })?;
        let visible = self.types.types[type_index as usize].flags & bits::MEMORY_HOST_VISIBLE != 0;
        let mut mapped: *mut c_void = ptr::null_mut();
        // SAFETY: the memory was allocated for this buffer, is as large as it
        // asked for, and is mapped once.
        let bound = check("memory of the GPU", unsafe {
            (f.bind_buffer_memory)(self.device, buffer, memory, 0)
        })
        .and_then(|()| match visible {
            true => check("memory of the GPU", unsafe {
                (f.map_memory)(self.device, memory, 0, u64::MAX, 0, &mut mapped)
            }),
            false => Ok(()),
        });
        if let Err(error) = bound {
            // SAFETY: nothing uses the memory.
            unsafe { (f.free_memory)(self.device, memory, ptr::null()) };
            return Err(error);
        }
        let info = ffi::BufferDeviceAddressInfo {
            kind: kind::BUFFER_DEVICE_ADDRESS_INFO,
            next: ptr::null(),
            buffer,
        };
        // SAFETY: the buffer was made for this, and has memory.
        let address = unsafe { (f.buffer_address)(self.device, &info) };
        Ok((memory, address, mapped.cast()))
    }

    /// Frees the block that starts at `span`. The device must be done with
    /// it.
    pub fn free(&mut self, f: &ffi::DeviceFunctions, span: Span) {
        let Some(block) = self.blocks[span.block as usize].take() else {
            return;
        };
        self.used -= block.bytes;
        // SAFETY: the block is out of the list, and the caller says that the
        // device is done with it. Freed memory is unmapped with it.
        unsafe {
            (f.destroy_buffer)(self.device, block.buffer, ptr::null());
            (f.free_memory)(self.device, block.memory, ptr::null());
        }
    }

    /// Frees everything.
    pub fn free_all(&mut self, f: &ffi::DeviceFunctions) {
        for index in 0..self.blocks.len() {
            let span = Span {
                block: index as u32,
                ..Span::default()
            };
            self.free(f, span);
        }
    }

    /// The buffer that `span` is in.
    pub fn buffer(&self, span: &Span) -> ffi::Buffer {
        self.block(span).buffer
    }

    /// Where the CPU sees `span`. `None` when it does not.
    pub fn mapped(&self, span: &Span) -> Option<*mut u8> {
        let block = self.block(span);
        // SAFETY: a span lies inside its block.
        (!block.mapped.is_null()).then(|| unsafe { block.mapped.add(span.offset as usize) })
    }

    fn block(&self, span: &Span) -> &Block {
        let block = self.blocks[span.block as usize].as_ref();
        let block = block.expect("a span of memory that was freed");
        assert!(span.offset + span.bytes <= block.bytes, "a span's end");
        block
    }
}
