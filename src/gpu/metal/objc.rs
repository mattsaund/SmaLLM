//! The Objective-C runtime and Metal, as far as they are needed.
//!
//! The libraries are opened when the first device is asked for, so that
//! programs that stay on the CPU do not load them.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::OnceLock;

/// An object, a class or a selector.
pub type Id = *mut c_void;

/// `MTLSize`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Size {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

/// `NSRange`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Range {
    pub start: usize,
    pub len: usize,
}

pub const NIL: Id = std::ptr::null_mut();

/// `MTLResourceStorageModeShared`, without tracking of hazards.
pub const SHARED_UNTRACKED: usize = 0x100;
/// `MTLDispatchTypeConcurrent`.
pub const CONCURRENT: usize = 1;
/// `MTLBarrierScopeBuffers`.
pub const SCOPE_BUFFERS: usize = 1;
/// `MTLResourceUsageRead | MTLResourceUsageWrite`.
pub const USAGE_READ_WRITE: usize = 3;
/// `MTLDataTypeUInt`.
pub const TYPE_UINT: usize = 33;
/// `MTLCommandBufferStatusCompleted` and `MTLCommandBufferStatusError`.
pub const STATUS_COMPLETED: usize = 4;
pub const STATUS_ERROR: usize = 5;

/// Sends a message: `msg!(runtime, object, c"name:" (argument: type) -> type)`.
macro_rules! msg {
    ($runtime:expr, $object:expr, $name:literal $(($($argument:expr => $type:ty),*))? $(-> $result:ty)?) => {{
        let runtime = $runtime;
        let send: unsafe extern "C" fn(
            $crate::gpu::metal::objc::Id,
            $crate::gpu::metal::objc::Id
            $($(, $type)*)?
        ) $(-> $result)? = std::mem::transmute(runtime.send);
        send($object, runtime.selector($name) $($(, $argument)*)?)
    }};
}
pub(super) use msg;

unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
}

type Find = unsafe extern "C" fn(*const c_char) -> Id;
type Make = unsafe extern "C" fn() -> Id;
type Take = unsafe extern "C" fn(Id);
/// `objc_msgSend`, whose type depends on the message.
type Send = unsafe extern "C" fn();

/// The functions of the two libraries.
pub struct Runtime {
    get_class: Find,
    register: Find,
    pub send: Send,
    push_pool: Make,
    pop_pool: Take,
    all_devices: Make,
}

impl Runtime {
    /// The runtime. `None` where there is no Metal.
    pub fn get() -> Option<&'static Runtime> {
        static RUNTIME: OnceLock<Option<Runtime>> = OnceLock::new();
        RUNTIME.get_or_init(Runtime::open).as_ref()
    }

    fn open() -> Option<Runtime> {
        // SAFETY: the paths are strings, and the libraries stay open. The
        // functions of these names have these types.
        unsafe {
            let objc = dlopen(c"/usr/lib/libobjc.A.dylib".as_ptr(), 1);
            let path = c"/System/Library/Frameworks/Metal.framework/Metal";
            let metal = dlopen(path.as_ptr(), 1);
            if objc.is_null() || metal.is_null() {
                return None;
            }
            let find = |library: *mut c_void, name: &CStr| {
                let function = dlsym(library, name.as_ptr());
                (!function.is_null()).then_some(function)
            };
            use std::mem::transmute;
            Some(Runtime {
                get_class: transmute::<*mut c_void, Find>(find(objc, c"objc_getClass")?),
                register: transmute::<*mut c_void, Find>(find(objc, c"sel_registerName")?),
                send: transmute::<*mut c_void, Send>(find(objc, c"objc_msgSend")?),
                push_pool: transmute::<*mut c_void, Make>(find(objc, c"objc_autoreleasePoolPush")?),
                pop_pool: transmute::<*mut c_void, Take>(find(objc, c"objc_autoreleasePoolPop")?),
                all_devices: transmute::<*mut c_void, Make>(find(metal, c"MTLCopyAllDevices")?),
            })
        }
    }

    pub fn class(&self, name: &CStr) -> Id {
        // SAFETY: the name is a string.
        unsafe { (self.get_class)(name.as_ptr()) }
    }

    pub fn selector(&self, name: &CStr) -> Id {
        // SAFETY: the name is a string.
        unsafe { (self.register)(name.as_ptr()) }
    }

    /// The system's GPU, which the caller owns, or nil.
    pub fn device(&self) -> Id {
        // SAFETY: the function gives an array that this owns, and arrays know
        // the messages. The device lives on when the array does not.
        self.pooled(|| unsafe {
            let devices = (self.all_devices)();
            if devices.is_null() {
                return NIL;
            }
            let device = msg!(self, devices, c"firstObject" -> Id);
            if !device.is_null() {
                msg!(self, device, c"retain" -> Id);
            }
            msg!(self, devices, c"release");
            device
        })
    }

    /// Runs `work`, and then releases what it was given for a while.
    pub fn pooled<R>(&self, work: impl FnOnce() -> R) -> R {
        // SAFETY: the pool is popped by the thread that pushed it, and after
        // every one that `work` pushes.
        let pool = unsafe { (self.push_pool)() };
        let result = work();
        unsafe { (self.pop_pool)(pool) };
        result
    }
}

/// A string for the runtime, released with the pool.
///
/// # Safety
///
/// There is a pool.
pub unsafe fn string(runtime: &Runtime, text: &CStr) -> Id {
    let class = runtime.class(c"NSString");
    unsafe { msg!(runtime, class, c"stringWithUTF8String:" (text.as_ptr() => *const c_char) -> Id) }
}

/// The text of a string of the runtime.
///
/// # Safety
///
/// `string` is an `NSString` or nil, and there is a pool.
pub unsafe fn text(runtime: &Runtime, string: Id) -> String {
    if string.is_null() {
        return String::new();
    }
    unsafe {
        let text = msg!(runtime, string, c"UTF8String" -> *const c_char);
        CStr::from_ptr(text).to_string_lossy().into_owned()
    }
}
