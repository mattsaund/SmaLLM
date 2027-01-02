//! GPUs through Vulkan.
//!
//! One backend for NVIDIA, AMD, Intel and ARM GPUs. Everything goes through
//! compute shaders, which are compiled ahead of time (`tools/shaders.py`)
//! and specialized when a model needs them. Memory is passed to them by
//! address, so there are no descriptors to keep.

mod exact;
mod ffi;
mod memory;

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, TryRecvError};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::program::{CONSTANTS, Compiled, Groups, Kernel, PUSH_BYTES, Place, Program, Span, Step};
use super::{Backend, DeviceInfo, DeviceKind, Feature};
use crate::error::{Error, Result};
use crate::{pulse, threads};
use ffi::{bits, feature, kind};
use memory::Memory;

/// The vendor of the Raspberry Pi's GPUs. Their driver, Mesa's V3DV, adds every
/// block of memory that shaders reach by address to each job of a program when
/// the program runs, and never takes one out. When a program runs again after
/// one of those blocks was freed, the kernel refuses the unknown block and the
/// device is lost.
const BROADCOM: u32 = 0x14E4;

/// The number of NVIDIA's own driver, which compiles shaders again while they
/// run (see [`exact`]).
const NVIDIA_DRIVER: u32 = 4;

/// Turns what a call returned into a result.
fn check(what: &str, status: ffi::Status) -> Result<()> {
    let problem = match status {
        0.. => return Ok(()),
        -1 => "out of memory",
        -2 => "out of GPU memory",
        -4 => {
            // The device stays lost.
            pulse::breaks();
            "the GPU stopped working"
        }
        -9 => "no driver that fits",
        code => return Err(Error::invalid(format!("Vulkan: {what}: error {code}"))),
    };
    Err(Error::invalid(format!("Vulkan: {what}: {problem}")))
}

/// The instance, which all devices share.
struct Instance {
    handle: ffi::Instance,
    f: ffi::InstanceFunctions,
    find: ffi::FindFunction,
}

// SAFETY: the handle is only passed to calls that take it from any thread.
unsafe impl Send for Instance {}
unsafe impl Sync for Instance {}

impl Instance {
    /// The program's instance. `None` without Vulkan 1.2.
    fn get() -> Option<&'static Instance> {
        static INSTANCE: OnceLock<Option<Instance>> = OnceLock::new();
        INSTANCE.get_or_init(Instance::create).as_ref()
    }

    fn create() -> Option<Instance> {
        let find = ffi::open_loader()?;
        // SAFETY: these functions are found without an instance.
        let global =
            ffi::GlobalFunctions::load(|name| unsafe { find(ptr::null_mut(), name.as_ptr()) })?;
        let application = ffi::ApplicationInfo {
            kind: kind::APPLICATION_INFO,
            next: ptr::null(),
            name: c"SmaLLM".as_ptr(),
            version: 0,
            engine_name: c"SmaLLM".as_ptr(),
            engine_version: 0,
            // The newest whose features are used where they are.
            api_version: ffi::API_1_3,
        };
        let info = ffi::InstanceCreateInfo {
            kind: kind::INSTANCE_CREATE_INFO,
            next: ptr::null(),
            flags: 0,
            application: &application,
            layer_count: 0,
            layers: ptr::null(),
            extension_count: 0,
            extensions: ptr::null(),
        };
        let mut handle = ptr::null_mut();
        // SAFETY: the structures are complete and outlive the call.
        let status = unsafe { (global.create_instance)(&info, ptr::null(), &mut handle) };
        if status != ffi::SUCCESS {
            return None;
        }
        // SAFETY: the instance is alive.
        let f = ffi::InstanceFunctions::load(|name| unsafe { find(handle, name.as_ptr()) })?;
        Some(Instance { handle, f, find })
    }

    fn physical_devices(&self) -> Vec<ffi::PhysicalDevice> {
        let mut count = 0;
        // SAFETY: the first call asks for the number, and the second gets
        // room for as many.
        unsafe {
            (self.f.enumerate_physical_devices)(self.handle, &mut count, ptr::null_mut());
        }
        let mut devices = vec![ptr::null_mut(); count as usize];
        let status = unsafe {
            (self.f.enumerate_physical_devices)(self.handle, &mut count, devices.as_mut_ptr())
        };
        if status < 0 {
            return Vec::new();
        }
        devices.truncate(count as usize);
        devices
    }

    /// Whether `device` has extension `name`.
    fn has_extension(&self, device: ffi::PhysicalDevice, name: &CStr) -> bool {
        let mut count = 0;
        // SAFETY: the first call asks for the number, and the second gets
        // room for as many.
        unsafe {
            (self.f.enumerate_extensions)(device, ptr::null(), &mut count, ptr::null_mut());
        }
        let empty = ffi::ExtensionProperties {
            name: [0; 256],
            version: 0,
        };
        let mut found = vec![empty; count as usize];
        let status = unsafe {
            (self.f.enumerate_extensions)(device, ptr::null(), &mut count, found.as_mut_ptr())
        };
        status >= 0
            && found.iter().take(count as usize).any(|extension| {
                // SAFETY: names end in a zero byte.
                let found = unsafe { CStr::from_ptr(extension.name.as_ptr()) };
                found == name
            })
    }

    /// What there is to know about a device before it is opened.
    fn describe(&self, device: ffi::PhysicalDevice) -> Description {
        // SAFETY: these structures are plain numbers, for which zeros are
        // valid, and each one says what it is. The calls below fill them.
        let (mut properties, mut sizes, mut properties11, mut driver) = unsafe {
            (
                std::mem::zeroed::<ffi::Properties2>(),
                std::mem::zeroed::<ffi::SubgroupSizes>(),
                std::mem::zeroed::<ffi::Properties11>(),
                std::mem::zeroed::<ffi::DriverProperties>(),
            )
        };
        properties.kind = kind::PROPERTIES_2;
        sizes.kind = kind::SUBGROUP_SIZE_CONTROL_PROPERTIES;
        properties11.kind = kind::VULKAN_1_1_PROPERTIES;
        driver.kind = kind::DRIVER_PROPERTIES;
        driver.next = (&raw mut sizes).cast();
        properties11.next = (&raw mut driver).cast();
        properties.next = (&raw mut properties11).cast();
        let mut end: *mut *mut c_void = &raw mut sizes.next;
        // SAFETY: plain numbers, for which zeros are valid.
        let (mut sm, mut units) = unsafe {
            (
                std::mem::zeroed::<ffi::ShaderSmProperties>(),
                std::mem::zeroed::<ffi::ShaderCoreProperties>(),
            )
        };
        sm.kind = kind::SHADER_SM_PROPERTIES;
        units.kind = kind::SHADER_CORE_PROPERTIES;
        // SAFETY: the structures of the chain are of this function, and each
        // is added once.
        unsafe {
            if self.has_extension(device, c"VK_NV_shader_sm_builtins") {
                *end = (&raw mut sm).cast();
                end = &raw mut sm.next;
            }
            if self.has_extension(device, c"VK_AMD_shader_core_properties") {
                *end = (&raw mut units).cast();
            }
        }
        let (mut features, mut features11, mut features12, mut features13) = unsafe {
            (
                std::mem::zeroed::<ffi::Features2>(),
                std::mem::zeroed::<ffi::Features11>(),
                std::mem::zeroed::<ffi::Features12>(),
                std::mem::zeroed::<ffi::Features13>(),
            )
        };
        let mut matrices: ffi::CooperativeMatrixFeatures = unsafe { std::mem::zeroed() };
        features.kind = kind::FEATURES_2;
        features11.kind = kind::VULKAN_1_1_FEATURES;
        features12.kind = kind::VULKAN_1_2_FEATURES;
        features13.kind = kind::VULKAN_1_3_FEATURES;
        matrices.kind = kind::COOPERATIVE_MATRIX_FEATURES;
        features.next = (&raw mut features11).cast();
        features11.next = (&raw mut features12).cast();
        // SAFETY: the chains hold structures of this function, and only those
        // that the device's version and extensions know.
        unsafe {
            (self.f.properties)(device, &mut properties.properties);
            let api = properties.properties.api_version;
            if api >= ffi::API_1_2 {
                (self.f.properties2)(device, &mut properties);
                let mut end: *mut *mut c_void = &raw mut features12.next;
                if api >= ffi::API_1_3 {
                    *end = (&raw mut features13).cast();
                    end = &raw mut features13.next;
                }
                if self.has_extension(device, c"VK_KHR_cooperative_matrix") {
                    *end = (&raw mut matrices).cast();
                }
                (self.f.features2)(device, &mut features);
            }
        }
        let cores = match sm.count.max(units.engines * units.arrays * units.units) {
            0 => 16,
            cores => cores,
        };
        Description {
            properties: properties.properties,
            cores,
            subgroup: properties11.subgroup_size,
            subgroup_operations: properties11.subgroup_operations,
            subgroup_stages: properties11.subgroup_stages,
            required_subgroups: sizes.required_stages & bits::SHADER_STAGE_COMPUTE != 0
                && features13.flags[feature::SUBGROUP_SIZE_CONTROL] != 0,
            full_subgroups: features13.flags[feature::FULL_SUBGROUPS] != 0,
            max_allocation: properties11.max_allocation,
            device_address: features12.flags[feature::DEVICE_ADDRESS] != 0,
            scalar_layout: features12.flags[feature::SCALAR_LAYOUT] != 0,
            memory_model: features12.flags[feature::MEMORY_MODEL] != 0,
            cooperative: matrices.matrix != 0
                && features11.flags[feature::STORAGE_16] != 0
                && features12.flags[feature::FLOAT_16] != 0
                && features12.flags[feature::INT_8] != 0
                && properties11.subgroup_operations & bits::SUBGROUP_CLUSTERED != 0
                && self.multiplies_matrices(device),
            keeps_freed: properties.properties.vendor == BROADCOM,
            compiles_again: driver.id == NVIDIA_DRIVER,
        }
    }

    /// Whether a device multiplies 16-bit matrices of 16 by 16 into 32-bit
    /// sums, a subgroup at a time.
    fn multiplies_matrices(&self, device: ffi::PhysicalDevice) -> bool {
        let name = c"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR";
        // SAFETY: the instance is alive.
        let Some(function) = (unsafe { (self.find)(self.handle, name.as_ptr()) }) else {
            return false;
        };
        // SAFETY: the function of this name has this type.
        let list = unsafe {
            std::mem::transmute::<ffi::Function, ffi::CooperativeMatrixPropertiesFunction>(function)
        };
        let mut count = 0;
        // SAFETY: the first call asks for the number, and the second gets
        // room for as many, each with its kind set.
        unsafe { list(device, &mut count, ptr::null_mut()) };
        let mut shape: ffi::CooperativeMatrixProperties = unsafe { std::mem::zeroed() };
        shape.kind = kind::COOPERATIVE_MATRIX_PROPERTIES;
        let mut shapes = vec![shape; count as usize];
        let status = unsafe { list(device, &mut count, shapes.as_mut_ptr()) };
        status >= 0
            && shapes.iter().take(count as usize).any(|shape| {
                let sides = [shape.rows, shape.cols, shape.inner];
                let types = [shape.a, shape.b, shape.c, shape.result];
                sides == [16; 3] && types == [0, 0, 1, 1] && shape.scope == 3
            })
    }

    /// The memory of a device, and how much of each heap is free to take.
    fn memory(&self, device: ffi::PhysicalDevice) -> (ffi::MemoryProperties, Option<[u64; 16]>) {
        // SAFETY: plain numbers, filled by the call.
        let (mut memory, mut budget) = unsafe {
            (
                std::mem::zeroed::<ffi::MemoryProperties2>(),
                std::mem::zeroed::<ffi::MemoryBudget>(),
            )
        };
        memory.kind = kind::MEMORY_PROPERTIES_2;
        budget.kind = kind::MEMORY_BUDGET_PROPERTIES;
        let told = self.has_extension(device, c"VK_EXT_memory_budget");
        if told {
            memory.next = (&raw mut budget).cast();
        }
        // SAFETY: the chain holds structures of this function.
        unsafe { (self.f.memory_properties2)(device, &mut memory) };
        let mut free = [0; 16];
        for (free, (budget, usage)) in free.iter_mut().zip(budget.budget.iter().zip(budget.usage)) {
            *free = budget.saturating_sub(usage);
        }
        (memory.memory, told.then_some(free))
    }
}

/// What a device is and can do.
#[derive(Clone)]
struct Description {
    properties: ffi::Properties,
    /// Invocations that work in step.
    subgroup: u32,
    subgroup_operations: u32,
    subgroup_stages: u32,
    /// Pipelines may ask for a subgroup size, and for subgroups without gaps.
    required_subgroups: bool,
    full_subgroups: bool,
    max_allocation: u64,
    device_address: bool,
    scalar_layout: bool,
    /// Vulkan's own memory model. The shaders of attention need it, since workgroups
    /// leave sums for each other, and those of the matrix units.
    memory_model: bool,
    /// It has matrix units, and what else the shaders for them need.
    cooperative: bool,
    /// Shader cores.
    cores: u32,
    /// A recorded program goes on naming memory that was freed after it ran,
    /// so it is recorded again before it runs after a free (see `BROADCOM`).
    keeps_freed: bool,
    /// The driver may compile a shader again while it runs, so calculations
    /// are marked (see [`exact`]).
    compiles_again: bool,
}

impl Description {
    fn name(&self) -> String {
        // SAFETY: names end in a zero byte.
        let name = unsafe { CStr::from_ptr(self.properties.name.as_ptr()) };
        name.to_string_lossy().into_owned()
    }

    /// Why the shaders do not run on the device, if they do not.
    fn lacks(&self) -> Option<&'static str> {
        let compute = self.subgroup_stages & bits::SHADER_STAGE_COMPUTE != 0;
        let arithmetic = self.subgroup_operations & bits::SUBGROUP_ARITHMETIC != 0;
        let needs = [
            (self.properties.api_version >= ffi::API_1_2, "Vulkan 1.2"),
            (self.device_address, "buffer device addresses"),
            (self.scalar_layout, "scalar block layouts"),
            (self.memory_model, "Vulkan's memory model"),
            (compute && arithmetic, "subgroup arithmetic"),
        ];
        needs.iter().find(|(has, _)| !has).map(|(_, what)| *what)
    }
}

/// The devices that Vulkan finds and the shaders run on.
pub fn devices() -> Vec<DeviceInfo> {
    let Some(instance) = Instance::get() else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for (index, device) in instance.physical_devices().into_iter().enumerate() {
        let description = instance.describe(device);
        if description.lacks().is_some() {
            continue;
        }
        let (memory, free) = instance.memory(device);
        let heaps = &memory.heaps[..memory.heap_count as usize];
        let local =
            |(_, heap): &(usize, &ffi::MemoryHeap)| heap.flags & bits::HEAP_DEVICE_LOCAL != 0;
        // The largest heap of the device's own memory is what it has.
        let largest = heaps
            .iter()
            .enumerate()
            .filter(local)
            .max_by_key(|(_, heap)| heap.size);
        let (total, available) = match largest {
            Some((heap, info)) => (info.size, free.map_or(info.size, |free| free[heap])),
            None => (0, 0),
        };
        found.push(DeviceInfo {
            backend: "Vulkan",
            index,
            name: description.name(),
            kind: match description.properties.device_type {
                2 => DeviceKind::Card,
                4 => DeviceKind::Cpu,
                _ => DeviceKind::Integrated,
            },
            memory: total,
            available,
        });
    }
    found
}

/// A program as the device runs it.
struct Commands {
    commands: ffi::CommandBuffer,
    /// How long it took the last time.
    took: Duration,
    /// The program, on devices that need it recorded again after a free.
    program: Option<Program>,
    /// How many blocks had been freed when it was last recorded.
    frees: u64,
}

/// What a pipeline is made of: a kernel, and the constants that it is compiled
/// with.
type Key = (Kernel, [u32; CONSTANTS]);

/// The most threads that make the pipelines a program waits for, and the most that
/// make some while others run.
const MAKERS: usize = 8;
const MAKERS_BESIDE: usize = 4;

/// Held while a device's first pipeline is made, with no other thread beside.
///
/// NVIDIA's driver sets its compiler up with the first pipeline of a process.
/// Version 620.85 now and then crashed in that, where several threads came at once.
static FIRST: Mutex<()> = Mutex::new(());

/// Makes pipelines, on any thread.
///
/// The driver compiles a kernel for each set of constants. An RTX 4070's takes 40
/// to 150 ms for one that it has not kept from an earlier start, and a program has
/// up to two dozen of them. So several are made at once.
#[derive(Clone, Copy)]
struct Maker {
    device: ffi::Device,
    create: ffi::CreatePipelines,
    layout: ffi::PipelineLayout,
    /// The size of subgroups to ask for, and the flags that go with it.
    subgroup: Option<(u32, u32)>,
}

// SAFETY: a device makes pipelines for several threads at once, and the other
// handles are only read.
unsafe impl Send for Maker {}
unsafe impl Sync for Maker {}

impl Maker {
    /// Makes the pipeline of the kernel in `module` with these constants.
    fn make(
        &self,
        module: ffi::ShaderModule,
        constants: &[u32; CONSTANTS],
    ) -> Result<ffi::Pipeline> {
        let entries: [ffi::SpecializationMapEntry; CONSTANTS] =
            std::array::from_fn(|id| ffi::SpecializationMapEntry {
                id: id as u32,
                offset: 4 * id as u32,
                size: 4,
            });
        let specialization = ffi::SpecializationInfo {
            entry_count: CONSTANTS as u32,
            entries: entries.as_ptr(),
            size: 4 * CONSTANTS,
            data: constants.as_ptr().cast(),
        };
        let (size, flags) = self.subgroup.unwrap_or_default();
        let subgroup = ffi::RequiredSubgroupSize {
            kind: kind::REQUIRED_SUBGROUP_SIZE,
            next: ptr::null(),
            size,
        };
        let next = match self.subgroup {
            Some(_) => (&raw const subgroup).cast::<c_void>(),
            None => ptr::null(),
        };
        let info = ffi::ComputePipelineCreateInfo {
            kind: kind::COMPUTE_PIPELINE_CREATE_INFO,
            next: ptr::null(),
            flags: 0,
            stage: ffi::PipelineShaderStageCreateInfo {
                kind: kind::PIPELINE_SHADER_STAGE_CREATE_INFO,
                next,
                flags,
                stage: bits::SHADER_STAGE_COMPUTE,
                module,
                name: c"main".as_ptr(),
                specialization: &specialization,
            },
            layout: self.layout,
            base: 0,
            base_index: -1,
        };
        let mut pipeline = 0;
        // SAFETY: the module and the layout are alive, and the structures are
        // complete and outlive the call.
        check("a pipeline", unsafe {
            (self.create)(self.device, 0, 1, &info, ptr::null(), &mut pipeline)
        })?;
        Ok(pipeline)
    }
}

/// Pipelines that threads are making.
struct Making {
    made: mpsc::Receiver<(Key, Result<ffi::Pipeline>)>,
    threads: Vec<JoinHandle<()>>,
}

impl Making {
    /// Has `count` threads make pipelines, each from the module of its kernel. This
    /// one makes them all where no other can be had.
    fn start(maker: Maker, wanted: Vec<(Key, ffi::ShaderModule)>, count: usize) -> Making {
        /// A compiler takes more of a stack than Rust gives a thread. What is not
        /// used of it takes no memory.
        const STACK: usize = 8 << 20;
        let (send, made) = mpsc::channel();
        let count = count.min(wanted.len());
        let wanted = Arc::new((wanted, AtomicUsize::new(0)));
        let make = move || {
            let (wanted, next) = &*wanted;
            while let Some((key, module)) = wanted.get(next.fetch_add(1, Ordering::Relaxed)) {
                // Whoever takes them waits for the threads as well.
                let _ = send.send((*key, maker.make(*module, &key.1)));
            }
        };
        let start = |_| {
            let thread = thread::Builder::new().name("smallm-shaders".into());
            thread.stack_size(STACK).spawn(make.clone()).ok()
        };
        let threads: Vec<_> = (0..count).filter_map(start).collect();
        if threads.is_empty() {
            make();
        }
        Making { made, threads }
    }
}

/// An open device.
pub struct Vulkan {
    device: ffi::Device,
    f: ffi::DeviceFunctions,
    queue: ffi::Queue,
    description: Description,
    memory: Memory,
    layout: ffi::PipelineLayout,
    pipelines: HashMap<Key, ffi::Pipeline>,
    /// Those that threads are making, and those that could not be made.
    making: Option<Making>,
    unmade: Vec<Key>,
    /// Pipelines that programs had to wait for.
    #[cfg(test)]
    waited_for: usize,
    modules: HashMap<Kernel, ffi::ShaderModule>,
    pool: ffi::CommandPool,
    fence: ffi::Fence,
    /// The program that may still run, and when it started.
    running: Option<(Compiled, Instant)>,
    /// Memory that uploads go through.
    staging: Option<Span>,
    /// The programs, by their numbers.
    programs: Vec<Option<Commands>>,
    /// Blocks of memory freed so far.
    frees: u64,
}

// SAFETY: the handles are not tied to a thread, and a `Vulkan` is used by one
// at a time.
unsafe impl Send for Vulkan {}

/// Bytes that uploads take at a time.
const STAGING: u64 = 8 << 20;

impl Vulkan {
    /// Opens the device that [`devices`] numbers `index`.
    pub fn open(index: usize) -> Result<Vulkan> {
        let instance =
            Instance::get().ok_or_else(|| Error::unsupported("no Vulkan on this machine"))?;
        let physical = *instance
            .physical_devices()
            .get(index)
            .ok_or_else(|| Error::invalid(format!("there is no Vulkan device {index}")))?;
        let description = instance.describe(physical);
        if let Some(what) = description.lacks() {
            return Err(Error::unsupported(format!(
                "{} has no {what}",
                description.name()
            )));
        }
        let family = Vulkan::compute_family(instance, physical)?;
        let device = Vulkan::create(instance, physical, &description, family)?;
        // SAFETY: the device is alive.
        let find = |name: &CStr| unsafe { (instance.f.device_function)(device, name.as_ptr()) };
        let f = ffi::DeviceFunctions::load(find)
            .ok_or_else(|| Error::unsupported("the Vulkan driver lacks a function"))?;
        let mut queue = ptr::null_mut();
        // SAFETY: the device was made with one queue of this family.
        unsafe { (f.queue)(device, family, 0, &mut queue) };
        let (types, _) = instance.memory(physical);
        let mut vulkan = Vulkan {
            device,
            queue,
            description,
            memory: Memory::new(device, types),
            layout: 0,
            pipelines: HashMap::new(),
            making: None,
            unmade: Vec::new(),
            #[cfg(test)]
            waited_for: 0,
            modules: HashMap::new(),
            pool: 0,
            fence: 0,
            running: None,
            staging: None,
            programs: Vec::new(),
            frees: 0,
            f,
        };
        vulkan.create_objects(family)?;
        Ok(vulkan)
    }

    /// The queue family to compute in: one for computing only, which is not
    /// shared with what draws the screen, or any other that can.
    fn compute_family(instance: &Instance, device: ffi::PhysicalDevice) -> Result<u32> {
        let mut count = 0;
        // SAFETY: the first call asks for the number, and the second gets
        // room for as many.
        unsafe { (instance.f.queue_families)(device, &mut count, ptr::null_mut()) };
        let empty = ffi::QueueFamilyProperties {
            flags: 0,
            count: 0,
            timestamp_bits: 0,
            granularity: [0; 3],
        };
        let mut families = vec![empty; count as usize];
        unsafe { (instance.f.queue_families)(device, &mut count, families.as_mut_ptr()) };
        let computes = |family: &&(usize, &ffi::QueueFamilyProperties)| {
            family.1.flags & bits::QUEUE_COMPUTE != 0
        };
        let families: Vec<_> = families.iter().enumerate().collect();
        let only = families
            .iter()
            .filter(computes)
            .min_by_key(|(_, family)| family.flags & 1);
        let (index, _) = only.ok_or_else(|| Error::unsupported("the GPU does not compute"))?;
        Ok(*index as u32)
    }

    fn create(
        instance: &Instance,
        physical: ffi::PhysicalDevice,
        description: &Description,
        family: u32,
    ) -> Result<ffi::Device> {
        // SAFETY: plain numbers, for which zeros are valid.
        let (mut features11, mut features12, mut features13) = unsafe {
            (
                std::mem::zeroed::<ffi::Features11>(),
                std::mem::zeroed::<ffi::Features12>(),
                std::mem::zeroed::<ffi::Features13>(),
            )
        };
        let mut matrices = ffi::CooperativeMatrixFeatures {
            kind: kind::COOPERATIVE_MATRIX_FEATURES,
            next: ptr::null_mut(),
            matrix: 1,
            robust_access: 0,
        };
        features11.kind = kind::VULKAN_1_1_FEATURES;
        features12.kind = kind::VULKAN_1_2_FEATURES;
        features13.kind = kind::VULKAN_1_3_FEATURES;
        features11.flags[feature::STORAGE_16] = description.cooperative.into();
        features12.flags[feature::DEVICE_ADDRESS] = 1;
        features12.flags[feature::SCALAR_LAYOUT] = 1;
        features12.flags[feature::FLOAT_16] = description.cooperative.into();
        features12.flags[feature::INT_8] = description.cooperative.into();
        // Without its part for the whole device. No shader needs that (`tests.rs`).
        features12.flags[feature::MEMORY_MODEL] = 1;
        features11.next = (&raw mut features12).cast();
        let mut end: *mut *mut c_void = &raw mut features12.next;
        let mut extensions: Vec<*const c_char> = Vec::new();
        // SAFETY: the chain holds structures of this function, and only those
        // that the device knows.
        unsafe {
            if description.properties.api_version >= ffi::API_1_3 {
                features13.flags[feature::SUBGROUP_SIZE_CONTROL] =
                    description.required_subgroups.into();
                features13.flags[feature::FULL_SUBGROUPS] = description.full_subgroups.into();
                *end = (&raw mut features13).cast();
                end = &raw mut features13.next;
            }
            if description.cooperative {
                *end = (&raw mut matrices).cast();
                extensions.push(c"VK_KHR_cooperative_matrix".as_ptr());
            }
        }
        let priority = 1.0f32;
        let queue = ffi::DeviceQueueCreateInfo {
            kind: kind::DEVICE_QUEUE_CREATE_INFO,
            next: ptr::null(),
            flags: 0,
            family,
            count: 1,
            priorities: &priority,
        };
        let info = ffi::DeviceCreateInfo {
            kind: kind::DEVICE_CREATE_INFO,
            next: (&raw const features11).cast(),
            flags: 0,
            queue_count: 1,
            queues: &queue,
            layer_count: 0,
            layers: ptr::null(),
            extension_count: extensions.len() as u32,
            extensions: extensions.as_ptr(),
            features: ptr::null(),
        };
        let mut device = ptr::null_mut();
        // SAFETY: the structures are complete and outlive the call, and the
        // device said that it has what they ask for.
        check("opening the GPU", unsafe {
            (instance.f.create_device)(physical, &info, ptr::null(), &mut device)
        })?;
        Ok(device)
    }

    /// Makes what every program needs.
    fn create_objects(&mut self, family: u32) -> Result<()> {
        let range = ffi::PushConstantRange {
            stages: bits::SHADER_STAGE_COMPUTE,
            offset: 0,
            size: PUSH_BYTES as u32,
        };
        let layout = ffi::PipelineLayoutCreateInfo {
            kind: kind::PIPELINE_LAYOUT_CREATE_INFO,
            next: ptr::null(),
            flags: 0,
            set_count: 0,
            sets: ptr::null(),
            range_count: 1,
            ranges: &range,
        };
        let pool = ffi::CommandPoolCreateInfo {
            kind: kind::COMMAND_POOL_CREATE_INFO,
            next: ptr::null(),
            flags: bits::POOL_RESET_COMMAND_BUFFER,
            family,
        };
        let fence = ffi::FenceCreateInfo {
            kind: kind::FENCE_CREATE_INFO,
            next: ptr::null(),
            flags: 0,
        };
        // SAFETY: the device is alive, and the structures are complete and
        // outlive the calls.
        unsafe {
            check(
                "a pipeline layout",
                (self.f.create_pipeline_layout)(
                    self.device,
                    &layout,
                    ptr::null(),
                    &mut self.layout,
                ),
            )?;
            check(
                "a command pool",
                (self.f.create_command_pool)(self.device, &pool, ptr::null(), &mut self.pool),
            )?;
            check(
                "a fence",
                (self.f.create_fence)(self.device, &fence, ptr::null(), &mut self.fence),
            )
        }
    }

    /// The pipeline of `kernel` with these constants.
    fn pipeline(&mut self, kernel: Kernel, constants: &[u32; CONSTANTS]) -> Result<ffi::Pipeline> {
        let key = (kernel, *constants);
        if let Some(pipeline) = self.pipelines.get(&key) {
            return Ok(*pipeline);
        }
        let module = self.module(kernel)?;
        let _alone = self.pipelines.is_empty().then(|| FIRST.lock());
        let pipeline = self.maker().make(module, constants)?;
        self.pipelines.insert(key, pipeline);
        Ok(pipeline)
    }

    /// What makes pipelines of this device.
    fn maker(&self) -> Maker {
        let flags = match self.description.full_subgroups {
            true => bits::REQUIRE_FULL_SUBGROUPS,
            false => 0,
        };
        let required = self.description.required_subgroups;
        Maker {
            device: self.device,
            create: self.f.create_compute_pipelines,
            layout: self.layout,
            subgroup: required.then_some((self.description.subgroup, flags)),
        }
    }

    /// The pipelines of `program` that are not there yet.
    fn missing(&self, program: &Program) -> Vec<Key> {
        let mut missing = Vec::new();
        for step in &program.steps {
            if let Step::Dispatch(dispatch) = step {
                let key = (dispatch.kernel, dispatch.constants);
                if !self.pipelines.contains_key(&key) && !missing.contains(&key) {
                    missing.push(key);
                }
            }
        }
        missing
    }

    /// Has up to `threads` threads make `missing` pipelines. This one makes the first
    /// of a device before they start.
    fn start_making(&mut self, mut missing: Vec<Key>, threads: usize) -> Result<()> {
        if self.pipelines.is_empty() && !missing.is_empty() {
            let (kernel, constants) = missing.remove(0);
            self.pipeline(kernel, &constants)?;
        }
        let mut wanted = Vec::with_capacity(missing.len());
        for key in missing {
            wanted.push((key, self.module(key.0)?));
        }
        self.making = Some(Making::start(self.maker(), wanted, threads));
        Ok(())
    }

    /// Takes the pipelines that threads have made so far, or waits for `all` of
    /// them. Returns whether there are none left to make.
    fn take_made(&mut self, all: bool) -> bool {
        let Some(making) = self.making.take() else {
            return true;
        };
        loop {
            let next = match all {
                true => making.made.recv().map_err(|_| TryRecvError::Disconnected),
                false => making.made.try_recv(),
            };
            match next {
                Ok((key, Ok(pipeline))) => {
                    // Whoever watches sees that a first start goes on.
                    pulse::beat();
                    self.pipelines.insert(key, pipeline);
                }
                Ok((key, Err(_))) => self.unmade.push(key),
                Err(TryRecvError::Empty) => {
                    self.making = Some(making);
                    return false;
                }
                Err(TryRecvError::Disconnected) => break,
            }
        }
        for thread in making.threads {
            let _ = thread.join();
        }
        true
    }

    /// Makes the pipelines of `program` that are not there yet, several at once.
    /// One that fails is left for `record`, which tries it again and says why.
    fn make_missing(&mut self, program: &Program) -> Result<()> {
        let mut missing = self.missing(program);
        #[cfg(test)]
        {
            self.waited_for += missing.len();
        }
        if !missing.is_empty() && self.making.is_some() {
            // Some of them may be among those that are being made.
            self.take_made(true);
            missing = self.missing(program);
        }
        if missing.len() > 1 {
            self.start_making(missing, threads::helpers(MAKERS))?;
            self.take_made(true);
        }
        Ok(())
    }

    fn module(&mut self, kernel: Kernel) -> Result<ffi::ShaderModule> {
        if let Some(module) = self.modules.get(&kernel) {
            return Ok(*module);
        }
        let bytes: &[u8] = match kernel {
            Kernel::MatVec => include_bytes!("spirv/matvec.bin"),
            Kernel::MatMul => include_bytes!("spirv/matmul.bin"),
            Kernel::Reduce => include_bytes!("spirv/reduce.bin"),
            Kernel::Norm => include_bytes!("spirv/norm.bin"),
            Kernel::Gate => include_bytes!("spirv/gate.bin"),
            Kernel::Cache => include_bytes!("spirv/cache.bin"),
            Kernel::Pack => include_bytes!("spirv/pack.bin"),
            Kernel::Attend => include_bytes!("spirv/attend.bin"),
            Kernel::Query => include_bytes!("spirv/query.bin"),
            Kernel::AttendMany => include_bytes!("spirv/attend_many.bin"),
            Kernel::Turn => include_bytes!("spirv/turn.bin"),
            Kernel::Relative => include_bytes!("spirv/relative.bin"),
            Kernel::Convolve => include_bytes!("spirv/convolve.bin"),
            Kernel::Places => include_bytes!("spirv/places.bin"),
            Kernel::Bias => include_bytes!("spirv/bias.bin"),
            Kernel::Embed => include_bytes!("spirv/embed.bin"),
            Kernel::Choose => include_bytes!("spirv/choose.bin"),
            Kernel::Sort => include_bytes!("spirv/sort.bin"),
            Kernel::Top => include_bytes!("spirv/top.bin"),
            Kernel::Gather => include_bytes!("spirv/gather.bin"),
            Kernel::Mix => include_bytes!("spirv/mix.bin"),
            Kernel::Conv => include_bytes!("spirv/conv.bin"),
            Kernel::LowRank => include_bytes!("spirv/low_rank.bin"),
            Kernel::Scan => include_bytes!("spirv/scan.bin"),
            Kernel::ScanMany => include_bytes!("spirv/scan_many.bin"),
            Kernel::Delta => include_bytes!("spirv/delta.bin"),
            Kernel::DeltaMany => include_bytes!("spirv/delta_many.bin"),
            Kernel::Gated => include_bytes!("spirv/gated.bin"),
            Kernel::Inputs => include_bytes!("spirv/inputs.bin"),
            Kernel::Streams => include_bytes!("spirv/streams.bin"),
            Kernel::Sparse => include_bytes!("spirv/sparse.bin"),
            Kernel::Latent => include_bytes!("spirv/latent.bin"),
        };
        let mut words = words(bytes);
        if self.description.compiles_again {
            words = exact::mark(&words);
        }
        let info = ffi::ShaderModuleCreateInfo {
            kind: kind::SHADER_MODULE_CREATE_INFO,
            next: ptr::null(),
            flags: 0,
            size: 4 * words.len(),
            code: words.as_ptr(),
        };
        let mut module = 0;
        // SAFETY: the code outlives the call.
        check("a shader", unsafe {
            (self.f.create_shader_module)(self.device, &info, ptr::null(), &mut module)
        })?;
        self.modules.insert(kernel, module);
        Ok(module)
    }

    /// Records a program. A buffer that was recorded before starts again.
    fn record(&mut self, commands: ffi::CommandBuffer, program: &Program) -> Result<()> {
        let begin = ffi::CommandBufferBeginInfo {
            kind: kind::COMMAND_BUFFER_BEGIN_INFO,
            next: ptr::null(),
            flags: 0,
            inheritance: ptr::null(),
        };
        // SAFETY: the buffer is new, or the device is done with it, so nothing
        // runs it. Its pool lets a begin start it again. Everything recorded
        // below refers to memory and pipelines of this device.
        check("commands", unsafe { (self.f.begin)(commands, &begin) })?;
        // What ran before, and what the CPU wrote, comes first.
        self.barrier(commands, true);
        // Barriers between dispatches can be narrow.
        let plain = |step: &Step| matches!(step, Step::Dispatch(_) | Step::CopyOut { .. });
        let mut copied = false;
        let mut bound = 0;
        for (at, step) in program.steps.iter().enumerate() {
            match step {
                Step::Barrier => {
                    let rest = &program.steps[at + 1..];
                    let next = rest.split(|step| matches!(step, Step::Barrier)).next();
                    let all = next.is_none_or(|steps| steps.iter().all(plain));
                    self.barrier(commands, copied || !all);
                    copied = false;
                }
                Step::Copy { from, to } => {
                    copied = true;
                    self.copy(commands, from, to);
                }
                Step::Fill(span, byte) => {
                    copied = true;
                    let (buffer, word) = (self.memory.buffer(span), u32::from_ne_bytes([*byte; 4]));
                    // SAFETY: see above.
                    unsafe {
                        (self.f.fill_buffer)(commands, buffer, span.offset, span.bytes, word);
                    }
                }
                Step::CopyOut { from, to } => {
                    let written = ffi::MemoryBarrier {
                        kind: kind::MEMORY_BARRIER,
                        next: ptr::null(),
                        from: bits::ACCESS_SHADER_WRITE,
                        to: bits::ACCESS_TRANSFER_READ,
                    };
                    let (from_stage, to_stage) = (bits::STAGE_COMPUTE_SHADER, bits::STAGE_TRANSFER);
                    // SAFETY: see above.
                    unsafe {
                        (self.f.pipeline_barrier)(
                            commands,
                            from_stage,
                            to_stage,
                            0,
                            1,
                            &written,
                            0,
                            ptr::null(),
                            0,
                            ptr::null(),
                        );
                    }
                    self.copy(commands, from, to);
                }
                Step::Dispatch(dispatch) => {
                    let pipeline = self.pipeline(dispatch.kernel, &dispatch.constants)?;
                    let push = dispatch.push.bytes();
                    // SAFETY: see above.
                    unsafe {
                        if pipeline != bound {
                            (self.f.bind_pipeline)(commands, bits::COMPUTE_BIND_POINT, pipeline);
                            bound = pipeline;
                        }
                        (self.f.push_constants)(
                            commands,
                            self.layout,
                            bits::SHADER_STAGE_COMPUTE,
                            0,
                            push.len() as u32,
                            push.as_ptr().cast(),
                        );
                        let Groups([x, y, z]) = dispatch.groups;
                        (self.f.dispatch)(commands, x, y, z);
                    }
                }
            }
        }
        // What the CPU reads must have arrived.
        let seen = ffi::MemoryBarrier {
            kind: kind::MEMORY_BARRIER,
            next: ptr::null(),
            from: bits::ACCESS_SHADER_WRITE | bits::ACCESS_TRANSFER_WRITE,
            to: bits::ACCESS_HOST_READ,
        };
        // SAFETY: see above.
        unsafe {
            (self.f.pipeline_barrier)(
                commands,
                bits::STAGE_COMPUTE_SHADER | bits::STAGE_TRANSFER,
                bits::STAGE_HOST,
                0,
                1,
                &seen,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
            check("commands", (self.f.end)(commands))
        }
    }

    /// Records a copy.
    fn copy(&self, commands: ffi::CommandBuffer, from: &Span, to: &Span) {
        let region = ffi::BufferCopy {
            from: from.offset,
            to: to.offset,
            size: from.bytes,
        };
        let (from, to) = (self.memory.buffer(from), self.memory.buffer(to));
        // SAFETY: the buffer is being recorded, and the spans are inside of
        // buffers of this device.
        unsafe { (self.f.copy_buffer)(commands, from, to, 1, &region) };
    }

    /// What comes before ends, and its writes are seen, before what comes
    /// after begins. A `wide` barrier is for copies and indirect dispatches
    /// as well, and costs three times as much.
    fn barrier(&self, commands: ffi::CommandBuffer, wide: bool) {
        let mut access = bits::ACCESS_SHADER_READ | bits::ACCESS_SHADER_WRITE;
        let mut written = bits::ACCESS_SHADER_WRITE;
        let (mut stages, mut waiting) = (bits::STAGE_COMPUTE_SHADER, bits::STAGE_COMPUTE_SHADER);
        if wide {
            written |= bits::ACCESS_TRANSFER_WRITE;
            access |= bits::ACCESS_TRANSFER_READ
                | bits::ACCESS_TRANSFER_WRITE
                | bits::ACCESS_INDIRECT_READ;
            stages |= bits::STAGE_TRANSFER;
            waiting |= bits::STAGE_TRANSFER | bits::STAGE_DRAW_INDIRECT;
        }
        let barrier = ffi::MemoryBarrier {
            kind: kind::MEMORY_BARRIER,
            next: ptr::null(),
            from: written,
            to: access,
        };
        // SAFETY: the buffer is being recorded.
        unsafe {
            (self.f.pipeline_barrier)(
                commands,
                stages,
                waiting,
                0,
                1,
                &barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    /// Frees a program that nothing runs.
    fn free_commands(&mut self, commands: Commands) {
        // SAFETY: nothing runs the commands any more.
        unsafe {
            (self.f.free_command_buffers)(self.device, self.pool, 1, &commands.commands);
        }
    }

    fn commands(&self, compiled: Compiled) -> &Commands {
        self.programs[compiled.0]
            .as_ref()
            .expect("a program that was not discarded")
    }

    /// Records a program again before it runs, if memory was freed since it
    /// last ran and the device's driver would still name that memory. Other
    /// devices run what was recorded once.
    fn refresh(&mut self, compiled: Compiled) -> Result<()> {
        if !self.description.keeps_freed {
            return Ok(());
        }
        let frees = self.frees;
        let commands = self.commands_mut(compiled);
        if commands.frees == frees {
            return Ok(());
        }
        let program = commands.program.take().expect("a program kept to record");
        let buffer = commands.commands;
        let recorded = self.record(buffer, &program);
        let commands = self.commands_mut(compiled);
        commands.program = Some(program);
        // One that failed to record is recorded again before the next run.
        if recorded.is_ok() {
            commands.frees = frees;
        }
        recorded
    }

    /// A program that `refresh` records again.
    fn commands_mut(&mut self, compiled: Compiled) -> &mut Commands {
        self.programs[compiled.0]
            .as_mut()
            .expect("a program that was not discarded")
    }
}

/// The words of a shader, which `tools/shaders.py` has made shorter.
fn words(packed: &[u8]) -> Vec<u32> {
    let mut words = Vec::new();
    let (mut word, mut shift) = (0, 0);
    for byte in packed {
        word |= u32::from(byte & 127) << shift;
        shift += 7;
        if byte & 128 == 0 {
            words.push(word);
            (word, shift) = (0, 0);
        }
    }
    words
}

impl Backend for Vulkan {
    fn has(_: Feature) -> bool {
        // Features come to Vulkan's shaders first.
        true
    }

    fn subgroup(&self) -> u32 {
        self.description.subgroup
    }

    fn multiplies_matrices(&self) -> bool {
        self.description.cooperative
    }

    fn most_across(&self) -> usize {
        256
    }

    fn fused_activation(&self) -> usize {
        6_000_000
    }

    fn rows_at_once(&self) -> u32 {
        4
    }

    fn rows_alone(&self) -> u32 {
        2
    }

    fn matvec_subgroups(&self) -> u32 {
        4
    }

    fn fuses_recurrent(&self) -> bool {
        true
    }

    fn mixes_experts(&self) -> bool {
        true
    }

    fn adds_expert_biases(&self) -> bool {
        true
    }

    fn shares_queries(&self) -> bool {
        true
    }

    fn batches_vectors(&self) -> bool {
        true
    }

    fn at_once(&self) -> usize {
        // Two or three workgroups of two subgroups on each core.
        (9 * self.description.cores as usize) / 4
    }

    fn shared_memory(&self) -> usize {
        self.description.properties.limits.compute_shared_memory as usize
    }

    fn cores(&self) -> usize {
        self.description.cores as usize
    }

    fn max_allocation(&self) -> u64 {
        self.description.max_allocation.max(1 << 28)
    }

    fn upload_is_local(&self) -> bool {
        self.memory.upload_is_local()
    }

    fn allocate(&mut self, bytes: u64, place: Place) -> Result<Span> {
        let span = self.memory.allocate(&self.f, bytes, place)?;
        // New memory may hold anything, although many drivers clear it. In tests it has no
        // numbers.
        #[cfg(test)]
        match self.memory.mapped(&span) {
            // SAFETY: the memory is mapped, and nobody else knows it yet.
            Some(at) => unsafe { ptr::write_bytes(at, 0xFF, bytes as usize) },
            None => {
                let mut program = Program::new();
                program.spoil(span);
                self.run(&program)?;
            }
        }
        Ok(span)
    }

    fn free(&mut self, span: Span) {
        let _ = self.wait();
        self.memory.free(&self.f, span);
        self.frees += 1;
    }

    fn mapped(&self, span: &Span) -> *mut u8 {
        self.memory.mapped(span).expect("memory that the CPU sees")
    }

    fn prepare(&mut self, program: &Program) -> Result<bool> {
        if self.is_preparing() {
            return Ok(false);
        }
        let missing = self.missing(program);
        if missing.is_empty() {
            return Ok(true);
        }
        if missing.iter().any(|key| self.unmade.contains(key)) {
            return Err(Error::invalid("Vulkan: a pipeline that cannot be made"));
        }
        // Half of the CPUs, since what runs meanwhile needs some too.
        let threads = threads::helpers(2 * MAKERS_BESIDE).div_ceil(2);
        self.start_making(missing, threads)?;
        Ok(false)
    }

    fn is_preparing(&mut self) -> bool {
        !self.take_made(false)
    }

    #[cfg(test)]
    fn waited_for(&self) -> usize {
        self.waited_for
    }

    fn compile(&mut self, program: &Program) -> Result<Compiled> {
        self.make_missing(program)?;
        let info = ffi::CommandBufferAllocateInfo {
            kind: kind::COMMAND_BUFFER_ALLOCATE_INFO,
            next: ptr::null(),
            pool: self.pool,
            level: 0,
            count: 1,
        };
        let mut commands = ptr::null_mut();
        // SAFETY: the pool is alive.
        check("commands", unsafe {
            (self.f.allocate_command_buffers)(self.device, &info, &mut commands)
        })?;
        let commands = Commands {
            took: Duration::ZERO,
            commands,
            program: self.description.keeps_freed.then(|| program.clone()),
            frees: self.frees,
        };
        if let Err(error) = self.record(commands.commands, program) {
            self.free_commands(commands);
            return Err(error);
        }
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
        if let Some(commands) = self.programs[compiled.0].take() {
            self.free_commands(commands);
        }
    }

    fn submit(&mut self, compiled: Compiled) -> Result<()> {
        self.wait()?;
        self.refresh(compiled)?;
        let commands = self.commands(compiled).commands;
        let info = ffi::SubmitInfo {
            kind: kind::SUBMIT_INFO,
            next: ptr::null(),
            wait_count: 0,
            waits: ptr::null(),
            wait_stages: ptr::null(),
            command_count: 1,
            commands: &commands,
            signal_count: 0,
            signals: ptr::null(),
        };
        // SAFETY: the commands are recorded, and nothing runs them, because
        // the last program has ended.
        check("starting the GPU", unsafe {
            (self.f.submit)(self.queue, 1, &info, self.fence)
        })?;
        self.running = Some((compiled, Instant::now()));
        Ok(())
    }

    /// Waking up takes the system a good part of a millisecond, which a small
    /// model needs for half a token. So this sleeps until shortly before the
    /// program ended the last time, and looks for the end from then on.
    fn wait(&mut self) -> Result<()> {
        const EARLY: Duration = Duration::from_micros(400);
        const LOOK: Duration = Duration::from_millis(4);
        // Taken at once. When the device stopped working, this ends in an
        // error, and the program may be discarded before the next wait,
        // which must not look for it.
        let Some((compiled, start)) = self.running.take() else {
            return Ok(());
        };
        let took = self.commands(compiled).took;
        let sleep = took.saturating_sub(EARLY + start.elapsed());
        // SAFETY: the fence is alive, and the last submission signals it.
        unsafe {
            if !sleep.is_zero() {
                let time = sleep.as_nanos() as u64;
                let status = (self.f.wait_fences)(self.device, 1, &self.fence, 1, time);
                check("waiting for the GPU", status)?;
            }
            let awake = Instant::now();
            loop {
                match (self.f.fence_status)(self.device, self.fence) {
                    ffi::NOT_READY if awake.elapsed() < LOOK => std::hint::spin_loop(),
                    ffi::NOT_READY => {
                        check(
                            "waiting for the GPU",
                            (self.f.wait_fences)(self.device, 1, &self.fence, 1, u64::MAX),
                        )?;
                    }
                    status => {
                        check("waiting for the GPU", status)?;
                        break;
                    }
                }
            }
        }
        if let Some(commands) = &mut self.programs[compiled.0] {
            commands.took = start.elapsed();
        }
        pulse::beat();
        // SAFETY: the fence is signaled, and nothing waits for it.
        check("a fence", unsafe {
            (self.f.reset_fences)(self.device, 1, &self.fence)
        })
    }

    fn write(&mut self, to: &Span, bytes: &[u8]) -> Result<()> {
        let staging = match self.staging {
            Some(staging) => staging,
            None => {
                let staging = self.allocate(STAGING, Place::Upload)?;
                self.staging = Some(staging);
                staging
            }
        };
        for (index, part) in bytes.chunks(STAGING as usize).enumerate() {
            self.wait()?;
            // SAFETY: the staging memory is as long as a part, and the device
            // is done with it.
            unsafe {
                ptr::copy_nonoverlapping(part.as_ptr(), self.mapped(&staging), part.len());
            }
            let len = part.len() as u64;
            let mut program = Program::new();
            program.copy(staging.slice(0, len), to.slice(index as u64 * STAGING, len));
            self.run(&program)?;
        }
        Ok(())
    }

    fn end_writes(&mut self) {
        if let Some(staging) = self.staging.take() {
            self.free(staging);
        }
    }
}

impl Drop for Vulkan {
    fn drop(&mut self) {
        self.take_made(true);
        let _ = self.wait();
        // SAFETY: the device is idle, and everything made with it goes before
        // it does.
        unsafe {
            (self.f.wait_idle)(self.device);
        }
        for index in 0..self.programs.len() {
            if let Some(commands) = self.programs[index].take() {
                self.free_commands(commands);
            }
        }
        // SAFETY: as above.
        unsafe {
            for pipeline in self.pipelines.values() {
                (self.f.destroy_pipeline)(self.device, *pipeline, ptr::null());
            }
            for module in self.modules.values() {
                (self.f.destroy_shader_module)(self.device, *module, ptr::null());
            }
            (self.f.destroy_pipeline_layout)(self.device, self.layout, ptr::null());
            (self.f.destroy_fence)(self.device, self.fence, ptr::null());
            (self.f.destroy_command_pool)(self.device, self.pool, ptr::null());
        }
        self.memory.free_all(&self.f);
        // SAFETY: nothing of the device is left.
        unsafe { (self.f.destroy_device)(self.device, ptr::null()) };
    }
}

#[cfg(test)]
mod tests;
