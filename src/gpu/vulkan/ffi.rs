//! The part of the Vulkan API that the backend uses, declared by hand.
//!
//! Names and layouts follow `vulkan_core.h`, without the `Vk` prefixes. The
//! library is found when a program asks for a GPU, so a machine without
//! Vulkan runs the same program, and so does a static program, which cannot
//! load libraries: it finds no devices.

use std::ffi::{CStr, c_char, c_void};

/// A function whose type is not known yet.
pub type Function = unsafe extern "system" fn();

pub type Instance = *mut c_void;
pub type PhysicalDevice = *mut c_void;
pub type Device = *mut c_void;
pub type Queue = *mut c_void;
pub type CommandBuffer = *mut c_void;
pub type Buffer = u64;
pub type DeviceMemory = u64;
pub type ShaderModule = u64;
pub type PipelineLayout = u64;
pub type Pipeline = u64;
pub type PipelineCache = u64;
pub type CommandPool = u64;
pub type Fence = u64;
/// What a call returns. Zero for success, negative for errors.
pub type Status = i32;
pub type Bool = u32;
/// Memory callbacks, which are always absent.
pub type Allocator = *const c_void;

pub const SUCCESS: Status = 0;
pub const NOT_READY: Status = 1;

/// Vulkan 1.2, which has what the shaders need, and 1.3.
pub const API_1_2: u32 = (1 << 22) | (2 << 12);
pub const API_1_3: u32 = (1 << 22) | (3 << 12);

/// The `sType` of each structure.
pub mod kind {
    pub const APPLICATION_INFO: u32 = 0;
    pub const INSTANCE_CREATE_INFO: u32 = 1;
    pub const DEVICE_QUEUE_CREATE_INFO: u32 = 2;
    pub const DEVICE_CREATE_INFO: u32 = 3;
    pub const SUBMIT_INFO: u32 = 4;
    pub const MEMORY_ALLOCATE_INFO: u32 = 5;
    pub const FENCE_CREATE_INFO: u32 = 8;
    pub const BUFFER_CREATE_INFO: u32 = 12;
    pub const SHADER_MODULE_CREATE_INFO: u32 = 16;
    pub const PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
    pub const COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
    pub const PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
    pub const COMMAND_POOL_CREATE_INFO: u32 = 39;
    pub const COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
    pub const COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
    pub const MEMORY_BARRIER: u32 = 46;
    pub const VULKAN_1_1_FEATURES: u32 = 49;
    pub const VULKAN_1_1_PROPERTIES: u32 = 50;
    pub const VULKAN_1_2_FEATURES: u32 = 51;
    pub const VULKAN_1_3_FEATURES: u32 = 53;
    pub const FEATURES_2: u32 = 1_000_059_000;
    pub const PROPERTIES_2: u32 = 1_000_059_001;
    pub const MEMORY_PROPERTIES_2: u32 = 1_000_059_006;
    pub const MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1_000_060_000;
    pub const DRIVER_PROPERTIES: u32 = 1_000_196_000;
    pub const SUBGROUP_SIZE_CONTROL_PROPERTIES: u32 = 1_000_225_000;
    pub const REQUIRED_SUBGROUP_SIZE: u32 = 1_000_225_001;
    pub const MEMORY_BUDGET_PROPERTIES: u32 = 1_000_237_000;
    pub const BUFFER_DEVICE_ADDRESS_INFO: u32 = 1_000_244_001;
    pub const COOPERATIVE_MATRIX_FEATURES: u32 = 1_000_506_000;
    pub const COOPERATIVE_MATRIX_PROPERTIES: u32 = 1_000_506_001;
    pub const SHADER_SM_PROPERTIES: u32 = 1_000_154_001;
    pub const SHADER_CORE_PROPERTIES: u32 = 1_000_185_000;
}

pub mod bits {
    pub const QUEUE_COMPUTE: u32 = 2;
    pub const USAGE_TRANSFER_SRC: u32 = 1;
    pub const USAGE_TRANSFER_DST: u32 = 2;
    pub const USAGE_STORAGE: u32 = 0x20;
    pub const USAGE_INDIRECT: u32 = 0x100;
    pub const USAGE_DEVICE_ADDRESS: u32 = 0x2_0000;
    pub const MEMORY_DEVICE_LOCAL: u32 = 1;
    pub const MEMORY_HOST_VISIBLE: u32 = 2;
    pub const MEMORY_HOST_COHERENT: u32 = 4;
    pub const MEMORY_HOST_CACHED: u32 = 8;
    pub const HEAP_DEVICE_LOCAL: u32 = 1;
    pub const ALLOCATE_DEVICE_ADDRESS: u32 = 2;
    pub const STAGE_DRAW_INDIRECT: u32 = 2;
    pub const STAGE_COMPUTE_SHADER: u32 = 0x800;
    pub const STAGE_TRANSFER: u32 = 0x1000;
    pub const STAGE_HOST: u32 = 0x4000;
    pub const SHADER_STAGE_COMPUTE: u32 = 0x20;
    pub const ACCESS_INDIRECT_READ: u32 = 1;
    pub const ACCESS_SHADER_READ: u32 = 0x20;
    pub const ACCESS_SHADER_WRITE: u32 = 0x40;
    pub const ACCESS_TRANSFER_READ: u32 = 0x800;
    pub const ACCESS_TRANSFER_WRITE: u32 = 0x1000;
    pub const ACCESS_HOST_READ: u32 = 0x2000;
    pub const POOL_RESET_COMMAND_BUFFER: u32 = 2;
    pub const COMPUTE_BIND_POINT: u32 = 1;
    pub const REQUIRE_FULL_SUBGROUPS: u32 = 2;
    pub const SUBGROUP_ARITHMETIC: u32 = 4;
    pub const SUBGROUP_CLUSTERED: u32 = 64;
}

/// Where the features used are in [`Features11`] to [`Features13`].
pub mod feature {
    pub const STORAGE_16: usize = 0;
    pub const FLOAT_16: usize = 7;
    pub const INT_8: usize = 8;
    pub const SCALAR_LAYOUT: usize = 31;
    pub const DEVICE_ADDRESS: usize = 38;
    pub const MEMORY_MODEL: usize = 41;
    pub const SUBGROUP_SIZE_CONTROL: usize = 7;
    pub const FULL_SUBGROUPS: usize = 8;
}

#[repr(C)]
pub struct ApplicationInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub name: *const c_char,
    pub version: u32,
    pub engine_name: *const c_char,
    pub engine_version: u32,
    pub api_version: u32,
}

#[repr(C)]
pub struct InstanceCreateInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub application: *const ApplicationInfo,
    pub layer_count: u32,
    pub layers: *const *const c_char,
    pub extension_count: u32,
    pub extensions: *const *const c_char,
}

#[repr(C)]
pub struct DeviceQueueCreateInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub family: u32,
    pub count: u32,
    pub priorities: *const f32,
}

#[repr(C)]
pub struct DeviceCreateInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub queue_count: u32,
    pub queues: *const DeviceQueueCreateInfo,
    pub layer_count: u32,
    pub layers: *const *const c_char,
    pub extension_count: u32,
    pub extensions: *const *const c_char,
    pub features: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExtensionProperties {
    pub name: [c_char; 256],
    pub version: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QueueFamilyProperties {
    pub flags: u32,
    pub count: u32,
    pub timestamp_bits: u32,
    pub granularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryType {
    pub flags: u32,
    pub heap: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryHeap {
    pub size: u64,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryProperties {
    pub type_count: u32,
    pub types: [MemoryType; 32],
    pub heap_count: u32,
    pub heaps: [MemoryHeap; 16],
}

#[repr(C)]
pub struct MemoryProperties2 {
    pub kind: u32,
    pub next: *mut c_void,
    pub memory: MemoryProperties,
}

#[repr(C)]
pub struct MemoryBudget {
    pub kind: u32,
    pub next: *mut c_void,
    pub budget: [u64; 16],
    pub usage: [u64; 16],
}

/// The limits of a device. Most are for graphics and stay unnamed.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Limits {
    pub images: [u32; 5],
    pub texel_buffer: u32,
    pub uniform_range: u32,
    pub storage_range: u32,
    pub push_constants: u32,
    pub allocation_count: u32,
    pub sampler_count: u32,
    pub granularity: u64,
    pub sparse_space: u64,
    /// Descriptors and the other shader stages.
    pub stages: [u32; 38],
    pub compute_shared_memory: u32,
    pub compute_group_count: [u32; 3],
    pub compute_invocations: u32,
    pub compute_group_size: [u32; 3],
    pub precision: [u32; 13],
    pub map_alignment: usize,
    pub texel_alignment: u64,
    pub uniform_alignment: u64,
    pub storage_alignment: u64,
    pub framebuffers: [u32; 22],
    /// Nanoseconds per tick of a timestamp.
    pub timestamp_period: f32,
    pub rasters: [u32; 12],
    pub copy_offset_alignment: u64,
    pub copy_pitch_alignment: u64,
    pub atom_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Properties {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor: u32,
    pub device: u32,
    /// 1 for a GPU that shares the system's memory, 2 for a card, 3 for a
    /// virtual one and 4 for the CPU.
    pub device_type: u32,
    pub name: [c_char; 256],
    pub cache_uuid: [u8; 16],
    pub limits: Limits,
    pub sparse: [Bool; 5],
}

#[repr(C)]
pub struct Properties2 {
    pub kind: u32,
    pub next: *mut c_void,
    pub properties: Properties,
}

#[repr(C)]
pub struct Properties11 {
    pub kind: u32,
    pub next: *mut c_void,
    pub device_uuid: [u8; 16],
    pub driver_uuid: [u8; 16],
    pub device_luid: [u8; 8],
    pub node_mask: u32,
    pub luid_valid: Bool,
    pub subgroup_size: u32,
    pub subgroup_stages: u32,
    pub subgroup_operations: u32,
    pub rest: [u32; 6],
    pub max_allocation: u64,
}

/// Which driver runs a device.
#[repr(C)]
pub struct DriverProperties {
    pub kind: u32,
    pub next: *mut c_void,
    pub id: u32,
    pub name: [c_char; 256],
    pub info: [c_char; 256],
    pub conformance: [u8; 4],
}

#[repr(C)]
pub struct SubgroupSizes {
    pub kind: u32,
    pub next: *mut c_void,
    pub min: u32,
    pub max: u32,
    pub workgroup_subgroups: u32,
    pub required_stages: u32,
}

/// The shader cores of an NVIDIA GPU.
#[repr(C)]
pub struct ShaderSmProperties {
    pub kind: u32,
    pub next: *mut c_void,
    pub count: u32,
    pub warps: u32,
}

/// The compute units of an AMD GPU.
#[repr(C)]
pub struct ShaderCoreProperties {
    pub kind: u32,
    pub next: *mut c_void,
    pub engines: u32,
    pub arrays: u32,
    pub units: u32,
    /// Numbers that nothing here asks for.
    pub rest: [u32; 11],
}

#[repr(C)]
pub struct Features2 {
    pub kind: u32,
    pub next: *mut c_void,
    pub core: [Bool; 55],
}

#[repr(C)]
pub struct Features11 {
    pub kind: u32,
    pub next: *mut c_void,
    pub flags: [Bool; 12],
}

#[repr(C)]
pub struct Features12 {
    pub kind: u32,
    pub next: *mut c_void,
    pub flags: [Bool; 47],
}

#[repr(C)]
pub struct Features13 {
    pub kind: u32,
    pub next: *mut c_void,
    pub flags: [Bool; 15],
}

#[repr(C)]
pub struct CooperativeMatrixFeatures {
    pub kind: u32,
    pub next: *mut c_void,
    pub matrix: Bool,
    pub robust_access: Bool,
}

/// One shape of cooperative matrix that a device multiplies.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CooperativeMatrixProperties {
    pub kind: u32,
    pub next: *mut c_void,
    pub rows: u32,
    pub cols: u32,
    pub inner: u32,
    /// Element types: 0 for 16-bit and 1 for 32-bit floats.
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub result: u32,
    pub saturating: Bool,
    /// Who shares a matrix: 3 for a subgroup.
    pub scope: u32,
}

#[repr(C)]
pub struct BufferCreateInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharing: u32,
    pub family_count: u32,
    pub families: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub type_bits: u32,
}

#[repr(C)]
pub struct MemoryAllocateFlagsInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub device_mask: u32,
}

#[repr(C)]
pub struct MemoryAllocateInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub size: u64,
    pub type_index: u32,
}

#[repr(C)]
pub struct BufferDeviceAddressInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub buffer: Buffer,
}

#[repr(C)]
pub struct ShaderModuleCreateInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub size: usize,
    pub code: *const u32,
}

#[repr(C)]
pub struct PushConstantRange {
    pub stages: u32,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
pub struct PipelineLayoutCreateInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub set_count: u32,
    pub sets: *const u64,
    pub range_count: u32,
    pub ranges: *const PushConstantRange,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpecializationMapEntry {
    pub id: u32,
    pub offset: u32,
    pub size: usize,
}

#[repr(C)]
pub struct SpecializationInfo {
    pub entry_count: u32,
    pub entries: *const SpecializationMapEntry,
    pub size: usize,
    pub data: *const c_void,
}

#[repr(C)]
pub struct RequiredSubgroupSize {
    pub kind: u32,
    pub next: *const c_void,
    pub size: u32,
}

#[repr(C)]
pub struct PipelineShaderStageCreateInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub stage: u32,
    pub module: ShaderModule,
    pub name: *const c_char,
    pub specialization: *const SpecializationInfo,
}

#[repr(C)]
pub struct ComputePipelineCreateInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub stage: PipelineShaderStageCreateInfo,
    pub layout: PipelineLayout,
    pub base: Pipeline,
    pub base_index: i32,
}

#[repr(C)]
pub struct CommandPoolCreateInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub family: u32,
}

#[repr(C)]
pub struct CommandBufferAllocateInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub pool: CommandPool,
    pub level: u32,
    pub count: u32,
}

#[repr(C)]
pub struct CommandBufferBeginInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub inheritance: *const c_void,
}

#[repr(C)]
pub struct MemoryBarrier {
    pub kind: u32,
    pub next: *const c_void,
    pub from: u32,
    pub to: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BufferCopy {
    pub from: u64,
    pub to: u64,
    pub size: u64,
}

#[repr(C)]
pub struct SubmitInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub wait_count: u32,
    pub waits: *const u64,
    pub wait_stages: *const u32,
    pub command_count: u32,
    pub commands: *const CommandBuffer,
    pub signal_count: u32,
    pub signals: *const u64,
}

#[repr(C)]
pub struct FenceCreateInfo {
    pub kind: u32,
    pub next: *const c_void,
    pub flags: u32,
}

// What a wrong field in the declarations above would break first.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<Limits>() == 504);
    assert!(size_of::<Properties>() == 824);
    assert!(size_of::<MemoryProperties>() == 520);
    assert!(size_of::<Features2>() == 240);
    assert!(size_of::<Properties11>() == 112);
    assert!(size_of::<ComputePipelineCreateInfo>() == 96);
};

/// The function that makes pipelines, which threads take along.
pub type CreatePipelines = unsafe extern "system" fn(
    Device,
    PipelineCache,
    u32,
    *const ComputePipelineCreateInfo,
    Allocator,
    *mut Pipeline,
) -> Status;

/// Declares a table of functions, and how it is filled.
macro_rules! functions {
    ($(#[$doc:meta])* $table:ident {
        $($field:ident = $symbol:literal($($argument:ty),* $(,)?) $(-> $result:ty)?;)*
    }) => {
        $(#[$doc])*
        pub struct $table {
            $(pub $field: unsafe extern "system" fn($($argument),*) $(-> $result)?,)*
        }

        impl $table {
            /// Fills the table. `None` when a function is missing.
            pub fn load(find: impl Fn(&CStr) -> Option<Function>) -> Option<$table> {
                Some($table {
                    $($field: {
                        let function = find($symbol)?;
                        // SAFETY: the type is the one that the API gives the
                        // function of this name.
                        unsafe {
                            std::mem::transmute::<
                                Function,
                                unsafe extern "system" fn($($argument),*) $(-> $result)?,
                            >(function)
                        }
                    },)*
                })
            }
        }
    };
}

functions! {
    /// What is there before an instance is.
    GlobalFunctions {
        create_instance = c"vkCreateInstance"(
            *const InstanceCreateInfo, Allocator, *mut Instance,
        ) -> Status;
    }
}

functions! {
    /// What works with an instance and its devices.
    InstanceFunctions {
        enumerate_physical_devices = c"vkEnumeratePhysicalDevices"(
            Instance, *mut u32, *mut PhysicalDevice,
        ) -> Status;
        properties = c"vkGetPhysicalDeviceProperties"(PhysicalDevice, *mut Properties);
        properties2 = c"vkGetPhysicalDeviceProperties2"(PhysicalDevice, *mut Properties2);
        features2 = c"vkGetPhysicalDeviceFeatures2"(PhysicalDevice, *mut Features2);
        memory_properties2 = c"vkGetPhysicalDeviceMemoryProperties2"(
            PhysicalDevice, *mut MemoryProperties2,
        );
        queue_families = c"vkGetPhysicalDeviceQueueFamilyProperties"(
            PhysicalDevice, *mut u32, *mut QueueFamilyProperties,
        );
        enumerate_extensions = c"vkEnumerateDeviceExtensionProperties"(
            PhysicalDevice, *const c_char, *mut u32, *mut ExtensionProperties,
        ) -> Status;
        create_device = c"vkCreateDevice"(
            PhysicalDevice, *const DeviceCreateInfo, Allocator, *mut Device,
        ) -> Status;
        device_function = c"vkGetDeviceProcAddr"(Device, *const c_char) -> Option<Function>;
    }
}

functions! {
    /// What works with one device.
    DeviceFunctions {
        destroy_device = c"vkDestroyDevice"(Device, Allocator);
        wait_idle = c"vkDeviceWaitIdle"(Device) -> Status;
        queue = c"vkGetDeviceQueue"(Device, u32, u32, *mut Queue);
        create_buffer = c"vkCreateBuffer"(
            Device, *const BufferCreateInfo, Allocator, *mut Buffer,
        ) -> Status;
        destroy_buffer = c"vkDestroyBuffer"(Device, Buffer, Allocator);
        buffer_requirements = c"vkGetBufferMemoryRequirements"(
            Device, Buffer, *mut MemoryRequirements,
        );
        allocate_memory = c"vkAllocateMemory"(
            Device, *const MemoryAllocateInfo, Allocator, *mut DeviceMemory,
        ) -> Status;
        free_memory = c"vkFreeMemory"(Device, DeviceMemory, Allocator);
        bind_buffer_memory = c"vkBindBufferMemory"(Device, Buffer, DeviceMemory, u64) -> Status;
        map_memory = c"vkMapMemory"(
            Device, DeviceMemory, u64, u64, u32, *mut *mut c_void,
        ) -> Status;
        buffer_address = c"vkGetBufferDeviceAddress"(
            Device, *const BufferDeviceAddressInfo,
        ) -> u64;
        create_shader_module = c"vkCreateShaderModule"(
            Device, *const ShaderModuleCreateInfo, Allocator, *mut ShaderModule,
        ) -> Status;
        destroy_shader_module = c"vkDestroyShaderModule"(Device, ShaderModule, Allocator);
        create_pipeline_layout = c"vkCreatePipelineLayout"(
            Device, *const PipelineLayoutCreateInfo, Allocator, *mut PipelineLayout,
        ) -> Status;
        destroy_pipeline_layout = c"vkDestroyPipelineLayout"(Device, PipelineLayout, Allocator);
        create_compute_pipelines = c"vkCreateComputePipelines"(
            Device, PipelineCache, u32, *const ComputePipelineCreateInfo, Allocator, *mut Pipeline,
        ) -> Status;
        destroy_pipeline = c"vkDestroyPipeline"(Device, Pipeline, Allocator);
        create_command_pool = c"vkCreateCommandPool"(
            Device, *const CommandPoolCreateInfo, Allocator, *mut CommandPool,
        ) -> Status;
        destroy_command_pool = c"vkDestroyCommandPool"(Device, CommandPool, Allocator);
        allocate_command_buffers = c"vkAllocateCommandBuffers"(
            Device, *const CommandBufferAllocateInfo, *mut CommandBuffer,
        ) -> Status;
        free_command_buffers = c"vkFreeCommandBuffers"(
            Device, CommandPool, u32, *const CommandBuffer,
        );
        begin = c"vkBeginCommandBuffer"(CommandBuffer, *const CommandBufferBeginInfo) -> Status;
        end = c"vkEndCommandBuffer"(CommandBuffer) -> Status;
        bind_pipeline = c"vkCmdBindPipeline"(CommandBuffer, u32, Pipeline);
        push_constants = c"vkCmdPushConstants"(
            CommandBuffer, PipelineLayout, u32, u32, u32, *const c_void,
        );
        dispatch = c"vkCmdDispatch"(CommandBuffer, u32, u32, u32);
        pipeline_barrier = c"vkCmdPipelineBarrier"(
            CommandBuffer, u32, u32, u32, u32, *const MemoryBarrier,
            u32, *const c_void, u32, *const c_void,
        );
        copy_buffer = c"vkCmdCopyBuffer"(CommandBuffer, Buffer, Buffer, u32, *const BufferCopy);
        fill_buffer = c"vkCmdFillBuffer"(CommandBuffer, Buffer, u64, u64, u32);
        submit = c"vkQueueSubmit"(Queue, u32, *const SubmitInfo, Fence) -> Status;
        create_fence = c"vkCreateFence"(
            Device, *const FenceCreateInfo, Allocator, *mut Fence,
        ) -> Status;
        destroy_fence = c"vkDestroyFence"(Device, Fence, Allocator);
        reset_fences = c"vkResetFences"(Device, u32, *const Fence) -> Status;
        fence_status = c"vkGetFenceStatus"(Device, Fence) -> Status;
        wait_fences = c"vkWaitForFences"(Device, u32, *const Fence, Bool, u64) -> Status;
    }
}

/// The function that finds all others.
pub type FindFunction = unsafe extern "system" fn(Instance, *const c_char) -> Option<Function>;

/// Type of the one extension function used.
pub type CooperativeMatrixPropertiesFunction =
    unsafe extern "system" fn(PhysicalDevice, *mut u32, *mut CooperativeMatrixProperties) -> Status;

/// Opens the system's Vulkan loader. `None` where there is none. It stays
/// open for as long as the program runs.
pub fn open_loader() -> Option<FindFunction> {
    let symbol = library::find(c"vkGetInstanceProcAddr")?;
    // SAFETY: the symbol has this type in every Vulkan loader.
    Some(unsafe { std::mem::transmute::<*mut c_void, FindFunction>(symbol) })
}

#[cfg(unix)]
mod library {
    use std::ffi::{CStr, c_char, c_int, c_void};

    unsafe extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    /// Finds a symbol of the first Vulkan loader there is.
    pub fn find(symbol: &CStr) -> Option<*mut c_void> {
        // Haiku numbers it its own way.
        const RTLD_NOW: c_int = if cfg!(target_os = "haiku") { 1 } else { 2 };
        const NAMES: [&CStr; 2] = [c"libvulkan.so.1", c"libvulkan.so"];
        NAMES.iter().find_map(|name| {
            // SAFETY: both calls get strings that end in a zero byte, and
            // the second only a library that was opened.
            let found = unsafe {
                let library = dlopen(name.as_ptr(), RTLD_NOW);
                match library.is_null() {
                    true => return None,
                    false => dlsym(library, symbol.as_ptr()),
                }
            };
            (!found.is_null()).then_some(found)
        })
    }
}

#[cfg(windows)]
mod library {
    use std::ffi::{CStr, c_char, c_void};

    unsafe extern "system" {
        fn LoadLibraryExA(name: *const c_char, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(library: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    /// Finds a symbol of the system's Vulkan loader.
    pub fn find(symbol: &CStr) -> Option<*mut c_void> {
        // Only the system's folder is searched, so that a file next to the
        // program is not run in the loader's place.
        const SYSTEM32: u32 = 0x800;
        // SAFETY: both calls get strings that end in a zero byte, and the
        // second only a library that was opened.
        let found = unsafe {
            let library = LoadLibraryExA(c"vulkan-1.dll".as_ptr(), std::ptr::null_mut(), SYSTEM32);
            match library.is_null() {
                true => return None,
                false => GetProcAddress(library, symbol.as_ptr()),
            }
        };
        (!found.is_null()).then_some(found)
    }
}

#[cfg(not(any(unix, windows)))]
mod library {
    use std::ffi::{CStr, c_void};

    pub fn find(_symbol: &CStr) -> Option<*mut c_void> {
        None
    }
}
