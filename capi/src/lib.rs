//! The C API of SmaLLM.
//!
//! This crate builds the engine as a shared and a static library that any
//! language with a C foreign function interface can call. The functions are
//! declared in `include/smallm.h`, which documents how to use them.
//!
//! Conventions:
//!
//! - Objects are opaque pointers made by a `_new` or `_load` function and
//!   released by the matching `_free` function.
//! - A function that can fail returns null or a negative [`Status`].
//!   `smallm_last_error` then describes the failure for the calling thread.
//! - Strings are UTF-8. Input strings end with a NUL byte unless a length is
//!   passed alongside.
//! - Passing a null pointer where an object is required is an error, not a
//!   crash.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::{Arc, OnceLock};

use smallm::audio::wav::Sound;
use smallm::chat::{Format, Message, Role};
use smallm::generate::{self, Finish, Options, Overflow, Piece, Stats};
use smallm::gguf::Gguf;
use smallm::gpu::DeviceChoice;
use smallm::image::Image;
use smallm::media::{Attachment, File, Kind, Projector};
use smallm::model::{CacheType, Embedder, Pooling, Prompt, normalize};
use smallm::request::{Job, calls_json};
use smallm::{Error, Model, Sampler, SamplerConfig, Session, SessionConfig};

/// Result codes. Zero is success, negative values are failures.
#[repr(i32)]
#[derive(Clone, Copy)]
enum Status {
    Ok = 0,
    /// An argument was null, malformed or out of range.
    Invalid = -1,
    /// The context window has no room for the request.
    ContextFull = -2,
    /// The model uses something the engine does not implement.
    Unsupported = -3,
    /// The model file could not be read or is not valid.
    BadFile = -4,
    /// The model has no chat format the engine recognizes.
    NoChatFormat = -5,
}

thread_local! {
    /// The message of the most recent failure on this thread.
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

/// Records a failure message and returns its status.
fn fail(status: Status, message: impl Into<String>) -> Status {
    let message = message.into().replace('\0', " ");
    LAST_ERROR.with_borrow_mut(|slot| *slot = CString::new(message).unwrap_or_default());
    status
}

/// Records an engine error and returns the status that fits it.
fn fail_with(error: &Error) -> Status {
    let status = match error {
        Error::Io(_) | Error::Format(_) => Status::BadFile,
        Error::Unsupported(_) => Status::Unsupported,
        Error::Invalid(_) => Status::Invalid,
        Error::ContextFull { .. } => Status::ContextFull,
    };
    fail(status, error.to_string())
}

/// Reads a NUL-terminated string argument. Invalid UTF-8 is replaced.
///
/// # Safety
///
/// `text` must be null or point at a NUL-terminated string.
unsafe fn text_arg(text: *const c_char) -> Option<String> {
    if text.is_null() {
        return None;
    }
    // SAFETY: guaranteed by the caller.
    Some(
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned(),
    )
}

/// Reads `count` string arguments. `None` when one of them is null.
///
/// # Safety
///
/// `texts` must be null or point at `count` pointers, each as [`text_arg`] wants it.
unsafe fn texts_arg(texts: *const *const c_char, count: usize) -> Option<Vec<String>> {
    if count == 0 {
        return Some(Vec::new());
    }
    if texts.is_null() {
        return None;
    }
    // SAFETY: guaranteed by the caller.
    let each = (0..count).map(|index| unsafe { text_arg(*texts.add(index)) });
    each.collect()
}

/// Copies `bytes` into a caller's buffer of `len` bytes and returns the
/// number of bytes the full value needs. A NUL byte is added when there is
/// room for it.
///
/// # Safety
///
/// `buf` must be null or point at `len` writable bytes.
unsafe fn copy_out(bytes: &[u8], buf: *mut c_char, len: usize) -> usize {
    if !buf.is_null() && len > 0 {
        let n = bytes.len().min(len);
        // SAFETY: `n <= len`, and the caller guarantees `len` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), n);
            if n < len {
                *buf.add(n) = 0;
            }
        }
    }
    bytes.len()
}

/// What a model sees and hears through, once it was opened. The model and its
/// sessions share the place, so that sessions which were made before have it too.
type Encoders = Arc<OnceLock<Projector>>;

/// A loaded model. Sessions share it, so it may be freed while they live.
pub struct SmallmModel(Arc<Model>, Encoders);

/// One conversation with a model, and the model's chat format once it was
/// needed. Reading its template takes a moment.
pub struct SmallmSession(Session, Option<Option<Format>>, Encoders);

impl SmallmSession {
    /// The model's chat format.
    fn format(&mut self) -> Option<Format> {
        let model = self.0.model();
        self.1.get_or_insert_with(|| model.chat_format()).clone()
    }
}

/// What a model reads of an image or a sound. Nothing changes it, so several
/// threads may use it at once.
pub struct SmallmMedia(Attachment);

/// Makes embeddings, or scores documents.
pub struct SmallmEmbedder(Embedder);

/// A token sampler.
pub struct SmallmSampler(Sampler);

/// Options for a new session. Zero means "choose for me" in every field.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SmallmSessionParams {
    /// Context window in tokens.
    pub n_ctx: u32,
    /// Threads to compute with.
    pub n_threads: u32,
    /// Prompt tokens evaluated together. Zero picks as many as suit the model and what
    /// runs it.
    pub n_batch: u32,
    /// Where to compute. Zero is the CPU, and other numbers are those of the
    /// GPUs, from one on. [`SMALLM_DEVICE_AUTO`] takes the graphics cards, as
    /// far as they run the model.
    pub device: u32,
    /// Threads to read prompts with.
    pub n_threads_batch: u32,
    /// What the key/value cache keeps: 0 for 16-bit floats, 1 for 32-bit
    /// floats, 2 for 8-bit integers or 3 for 4-bit integers.
    pub cache_type: u32,
    /// Layers that run on a GPU, counted from the model's end. Zero is for as
    /// many as fit.
    pub n_gpu_layers: u32,
}

/// A [`SmallmSessionParams::device`] that leaves the choice to the library.
pub const SMALLM_DEVICE_AUTO: u32 = u32::MAX;

const NO_SUCH_GPU: &str = "there is no GPU of this number";

/// The device of a [`SmallmSessionParams::device`], if there is one.
fn device_of(number: u32) -> Option<DeviceChoice> {
    match number {
        0 => Some(DeviceChoice::Cpu),
        SMALLM_DEVICE_AUTO => Some(DeviceChoice::Auto),
        number => {
            let device = smallm::gpu::devices().into_iter().nth(number as usize - 1);
            device.map(|device| DeviceChoice::Devices(vec![device]))
        }
    }
}

/// Options for sampling. See `smallm_sampler_default_params`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SmallmSamplerParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
    pub seed: u64,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
}

impl SmallmSamplerParams {
    fn to_config(self) -> SamplerConfig {
        SamplerConfig {
            temperature: self.temperature,
            top_k: self.top_k.max(0) as usize,
            top_p: self.top_p,
            min_p: self.min_p,
            repeat_penalty: self.repeat_penalty,
            repeat_last_n: self.repeat_last_n.max(0) as usize,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            seed: self.seed,
            ..SamplerConfig::default()
        }
    }
}

/// Options for `smallm_generate` and `smallm_chat`.
#[repr(C)]
pub struct SmallmGenerateParams {
    /// Stop after this many tokens. Zero for no limit.
    pub max_tokens: i32,
    pub sampler: SmallmSamplerParams,
    /// Strings that end the output when they appear, or null.
    pub stop: *const *const c_char,
    /// Number of entries in `stop`.
    pub n_stop: usize,
}

/// What a generation did.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SmallmStats {
    pub prompt_tokens: i32,
    /// Prompt tokens that were already in the context.
    pub reused_tokens: i32,
    pub generated_tokens: i32,
    pub prompt_seconds: f64,
    pub generate_seconds: f64,
    /// Why it ended: 0 the model finished, 1 token limit, 2 stop string,
    /// 3 context full, 4 the callback asked to stop.
    pub finish: i32,
}

/// Receives each piece of generated text. Return false to stop.
pub type SmallmTextCallback =
    Option<unsafe extern "C" fn(text: *const c_char, len: usize, user: *mut c_void) -> bool>;

/// Receives each piece of an answer, and what it is: 0 for text, 1 for
/// reasoning, 2 for tool calls as JSON. Return false to stop.
pub type SmallmPieceCallback = Option<
    unsafe extern "C" fn(kind: i32, text: *const c_char, len: usize, user: *mut c_void) -> bool,
>;

/// The version of the library, such as "0.1.0".
#[unsafe(no_mangle)]
pub extern "C" fn smallm_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// Has everything in this process compute on at most `threads` threads from now
/// on, or on as many as each session was made with if it is zero. Any thread may
/// call it at any time.
#[unsafe(no_mangle)]
pub extern "C" fn smallm_limit_threads(threads: usize) {
    smallm::threads::limit(threads);
}

/// How many GPUs there are that models can run on.
#[unsafe(no_mangle)]
pub extern "C" fn smallm_gpu_count() -> usize {
    smallm::gpu::devices().len()
}

/// Writes the name of GPU `number`, counted from one, to `buffer`, as much of
/// it as fits with a zero byte after it. Returns the length of the whole name,
/// or zero when there is no such GPU.
///
/// # Safety
///
/// `buffer` must be null or have room for `size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_gpu_name(number: u32, buffer: *mut c_char, size: usize) -> usize {
    let index = (number as usize).wrapping_sub(1);
    let Some(device) = smallm::gpu::devices().into_iter().nth(index) else {
        return 0;
    };
    let name = device.name.as_bytes();
    if !buffer.is_null() && size > 0 {
        let len = name.len().min(size - 1);
        // SAFETY: guaranteed by the caller, and the length was cut to fit.
        unsafe {
            std::ptr::copy_nonoverlapping(name.as_ptr().cast(), buffer, len);
            buffer.add(len).write(0);
        }
    }
    name.len()
}

/// The message of the last failure on this thread. Valid until the next
/// call into the library from the same thread.
#[unsafe(no_mangle)]
pub extern "C" fn smallm_last_error() -> *const c_char {
    LAST_ERROR.with_borrow(|message| message.as_ptr())
}

/// Opens a model file. Returns null on failure.
///
/// # Safety
///
/// `path` must be null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_model_load(path: *const c_char) -> *mut SmallmModel {
    // SAFETY: guaranteed by the caller.
    let Some(path) = (unsafe { text_arg(path) }) else {
        fail(Status::Invalid, "the model path is null");
        return std::ptr::null_mut();
    };
    match Model::load(&path) {
        Ok(model) => Box::into_raw(Box::new(SmallmModel(Arc::new(model), Encoders::default()))),
        Err(error) => {
            fail(fail_with(&error), format!("{path}: {error}"));
            std::ptr::null_mut()
        }
    }
}

/// Adds something to a model that no session uses yet.
///
/// # Safety
///
/// `model` must be null or a live model that no other thread is using, and
/// `path` null or a NUL-terminated string.
unsafe fn add_to_model(
    model: *mut SmallmModel,
    path: *const c_char,
    add: impl Fn(&mut Model, &str) -> smallm::Result<()>,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let (Some(model), Some(path)) = (unsafe { (model.as_mut(), text_arg(path)) }) else {
        return fail(Status::Invalid, "the model or the path is null") as i32;
    };
    let Some(model) = Arc::get_mut(&mut model.0) else {
        return fail(Status::Invalid, "the model is already in use by a session") as i32;
    };
    match add(model, &path) {
        Ok(()) => Status::Ok as i32,
        Err(error) => fail(fail_with(&error), format!("{path}: {error}")) as i32,
    }
}

/// Adds a LoRA adapter for this model, a GGUF file or a folder with the two
/// files that Hugging Face's PEFT library makes of one, to what the model
/// does. `scale` is how much of it, 1 being as it was trained. Several
/// adapters add up. Call it before making sessions: afterwards it fails.
/// Returns 0, or a negative status.
///
/// # Safety
///
/// `model` must be null or a live model that no other thread is using, and
/// `path` null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_model_load_adapter(
    model: *mut SmallmModel,
    path: *const c_char,
    scale: f32,
) -> i32 {
    // SAFETY: forwarded contract.
    unsafe { add_to_model(model, path, |model, path| model.load_adapter(path, scale)) }
}

/// Adds a control vector, a GGUF file with a direction for each block, as
/// [`smallm_model_load_adapter`] adds an adapter.
///
/// # Safety
///
/// `model` must be null or a live model that no other thread is using, and
/// `path` null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_model_load_control_vector(
    model: *mut SmallmModel,
    path: *const c_char,
    scale: f32,
) -> i32 {
    // SAFETY: forwarded contract.
    unsafe {
        add_to_model(model, path, |model, path| {
            model.load_control_vector(path, scale)
        })
    }
}

/// Opens what the model sees or hears through, llama.cpp's `mmproj` file for it,
/// to run on `n_threads` threads, or on one per physical core for zero. Then
/// requests may hold images and sounds. Any thread may call it at any time, once
/// for a model. Returns 0, or a negative status.
///
/// # Safety
///
/// `model` must be null or a live model, and `path` null or a NUL-terminated
/// string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_model_load_encoders(
    model: *const SmallmModel,
    path: *const c_char,
    n_threads: u32,
) -> i32 {
    // SAFETY: forwarded contract.
    unsafe { smallm_model_load_encoders_on(model, path, n_threads, 0) }
}

/// The same, with most of the work on `device`, which is numbered as in
/// [`SmallmSessionParams::device`]. What the GPU cannot do, or has no room for,
/// runs on the threads.
///
/// # Safety
///
/// As for [`smallm_model_load_encoders`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_model_load_encoders_on(
    model: *const SmallmModel,
    path: *const c_char,
    n_threads: u32,
    device: u32,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let (Some(model), Some(path)) = (unsafe { (model.as_ref(), text_arg(path)) }) else {
        return fail(Status::Invalid, "the model or the path is null") as i32;
    };
    let Some(device) = device_of(device) else {
        return fail(Status::Invalid, NO_SUCH_GPU) as i32;
    };
    let opened = Gguf::open(&path)
        .and_then(|file| Projector::from_gguf(file, n_threads as usize))
        .and_then(|encoders| encoders.suits(&model.0).map(|()| encoders));
    let encoders = match opened {
        Ok(encoders) => encoders.run_on(device, 0),
        Err(error) => return fail(fail_with(&error), format!("{path}: {error}")) as i32,
    };
    match model.1.set(encoders) {
        Ok(()) => Status::Ok as i32,
        Err(_) => fail(Status::Invalid, "the model has its encoders already") as i32,
    }
}

/// Whether the model sees images, once its encoders are open.
///
/// # Safety
///
/// `model` must be null or a live model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_model_sees(model: *const SmallmModel) -> bool {
    // SAFETY: guaranteed by the caller.
    let encoders = unsafe { model.as_ref() }.and_then(|model| model.1.get());
    encoders.is_some_and(|encoders| encoders.reads(Kind::Image))
}

/// Whether the model hears sounds, once its encoders are open.
///
/// # Safety
///
/// `model` must be null or a live model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_model_hears(model: *const SmallmModel) -> bool {
    // SAFETY: guaranteed by the caller.
    let encoders = unsafe { model.as_ref() }.and_then(|model| model.1.get());
    encoders.is_some_and(|encoders| encoders.reads(Kind::Sound))
}

/// Releases a model. Sessions made from it stay valid.
///
/// # Safety
///
/// `model` must be null or a pointer from `smallm_model_load` that has not
/// been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_model_free(model: *mut SmallmModel) {
    if !model.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(model) });
    }
}

/// Number of tokens in the model's vocabulary, or a negative status.
///
/// # Safety
///
/// `model` must be null or a live model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_model_n_vocab(model: *const SmallmModel) -> i32 {
    // SAFETY: guaranteed by the caller.
    match unsafe { model.as_ref() } {
        Some(model) => model.0.config().n_vocab as i32,
        None => fail(Status::Invalid, "the model is null") as i32,
    }
}

/// The context length the model was trained with, or a negative status.
///
/// # Safety
///
/// `model` must be null or a live model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_model_n_ctx_train(model: *const SmallmModel) -> i32 {
    // SAFETY: guaranteed by the caller.
    match unsafe { model.as_ref() } {
        Some(model) => model.0.config().n_ctx_train.min(i32::MAX as usize) as i32,
        None => fail(Status::Invalid, "the model is null") as i32,
    }
}

/// Total number of weights in the model. Zero for a null model.
///
/// # Safety
///
/// `model` must be null or a live model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_model_n_params(model: *const SmallmModel) -> u64 {
    // SAFETY: guaranteed by the caller.
    unsafe { model.as_ref() }.map_or(0, |model| model.0.n_params())
}

/// Copies a metadata value of the model file into `buf` as text, for
/// example the value of "general.name". Returns the length of the value,
/// which may exceed `len`, or zero when the key is missing.
///
/// # Safety
///
/// `model` must be null or a live model, `key` null or NUL-terminated, and
/// `buf` null or `len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_model_meta(
    model: *const SmallmModel,
    key: *const c_char,
    buf: *mut c_char,
    len: usize,
) -> usize {
    // SAFETY: guaranteed by the caller.
    let (Some(model), Some(key)) = (unsafe { model.as_ref() }, unsafe { text_arg(key) }) else {
        return 0;
    };
    let Some(value) = model.0.gguf().get(&key) else {
        return 0;
    };
    let text = match value.as_str() {
        Some(text) => text.to_string(),
        None => match (value.as_bool(), value.as_f64()) {
            (Some(flag), _) => flag.to_string(),
            (_, Some(number)) => number.to_string(),
            _ => return 0,
        },
    };
    // SAFETY: guaranteed by the caller.
    unsafe { copy_out(text.as_bytes(), buf, len) }
}

/// True when the model has a chat format `smallm_chat` can use.
///
/// # Safety
///
/// `model` must be null or a live model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_model_has_chat_format(model: *const SmallmModel) -> bool {
    // SAFETY: guaranteed by the caller.
    unsafe { model.as_ref() }.is_some_and(|model| model.0.chat_format().is_some())
}

/// Converts text to tokens.
///
/// Writes up to `max_tokens` ids to `tokens` and returns how many the text
/// has. When that is more than `max_tokens`, nothing useful was written:
/// call again with a larger buffer. Returns a negative status on failure.
///
/// # Safety
///
/// `model` must be null or a live model, `text` null or `text_len` readable
/// bytes, and `tokens` null or `max_tokens` writable ids.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_tokenize(
    model: *const SmallmModel,
    text: *const c_char,
    text_len: usize,
    tokens: *mut i32,
    max_tokens: usize,
    add_special: bool,
    parse_special: bool,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let Some(model) = (unsafe { model.as_ref() }) else {
        return fail(Status::Invalid, "the model is null") as i32;
    };
    if text.is_null() && text_len > 0 {
        return fail(Status::Invalid, "the text is null") as i32;
    }
    // SAFETY: guaranteed by the caller.
    let bytes = if text_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(text.cast::<u8>(), text_len) }
    };
    let ids =
        model
            .0
            .tokenizer()
            .encode(&String::from_utf8_lossy(bytes), add_special, parse_special);
    if !tokens.is_null() && ids.len() <= max_tokens {
        for (index, id) in ids.iter().enumerate() {
            // SAFETY: `index < ids.len() <= max_tokens`.
            unsafe { *tokens.add(index) = *id as i32 };
        }
    }
    ids.len().min(i32::MAX as usize) as i32
}

/// Copies the bytes a token stands for into `buf` and returns their count,
/// which may exceed `len`. Control tokens are empty unless `special` is
/// set. The bytes of one token are not always whole UTF-8 characters.
///
/// # Safety
///
/// `model` must be null or a live model, and `buf` null or `len` writable
/// bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_token_to_piece(
    model: *const SmallmModel,
    token: i32,
    buf: *mut c_char,
    len: usize,
    special: bool,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let Some(model) = (unsafe { model.as_ref() }) else {
        return fail(Status::Invalid, "the model is null") as i32;
    };
    let Ok(token) = u32::try_from(token) else {
        return 0;
    };
    let mut piece = Vec::new();
    model.0.tokenizer().append_piece(token, special, &mut piece);
    // SAFETY: guaranteed by the caller.
    (unsafe { copy_out(&piece, buf, len) }) as i32
}

/// True when `token` ends a generation.
///
/// # Safety
///
/// `model` must be null or a live model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_token_is_end(model: *const SmallmModel, token: i32) -> bool {
    // SAFETY: guaranteed by the caller.
    let Some(model) = (unsafe { model.as_ref() }) else {
        return false;
    };
    u32::try_from(token).is_ok_and(|token| model.0.tokenizer().is_end(token))
}

/// Session options with every field set to "choose for me".
#[unsafe(no_mangle)]
pub extern "C" fn smallm_session_default_params() -> SmallmSessionParams {
    SmallmSessionParams {
        n_ctx: 0,
        n_threads: 0,
        n_batch: 0,
        device: 0,
        n_threads_batch: 0,
        cache_type: 0,
        n_gpu_layers: 0,
    }
}

/// Starts an empty conversation with a model. `params` may be null for the
/// defaults. Returns null on failure.
///
/// # Safety
///
/// `model` must be null or a live model, and `params` null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_session_new(
    model: *const SmallmModel,
    params: *const SmallmSessionParams,
) -> *mut SmallmSession {
    // SAFETY: guaranteed by the caller.
    let Some(model) = (unsafe { model.as_ref() }) else {
        fail(Status::Invalid, "the model is null");
        return std::ptr::null_mut();
    };
    // SAFETY: guaranteed by the caller.
    let params = unsafe { params.as_ref() }
        .copied()
        .unwrap_or(smallm_session_default_params());
    let Some(device) = device_of(params.device) else {
        fail(Status::Invalid, NO_SUCH_GPU);
        return std::ptr::null_mut();
    };
    let cache = match params.cache_type {
        0 => CacheType::F16,
        1 => CacheType::F32,
        2 => CacheType::Q8,
        3 => CacheType::Q4,
        _ => {
            fail(
                Status::Invalid,
                "cache_type is 0 (16-bit), 1 (32-bit), 2 (8-bit) or 3 (4-bit)",
            );
            return std::ptr::null_mut();
        }
    };
    let config = SessionConfig {
        n_ctx: params.n_ctx as usize,
        threads: params.n_threads as usize,
        batch_threads: params.n_threads_batch as usize,
        batch: params.n_batch as usize,
        steady: false,
        kernels: None,
        cache,
        device,
        gpu_layers: match params.n_gpu_layers {
            0 => None,
            layers => Some(layers as usize),
        },
    };
    match Session::new(Arc::clone(&model.0), config) {
        Ok(session) => {
            let encoders = Arc::clone(&model.1);
            Box::into_raw(Box::new(SmallmSession(session, None, encoders)))
        }
        Err(error) => {
            fail_with(&error);
            std::ptr::null_mut()
        }
    }
}

/// Starts another conversation that shares the threads and buffers of
/// `session`, with the same settings. Sessions that share may be used from
/// different threads, and what they generate at the same time is computed
/// together. Returns null on failure.
///
/// # Safety
///
/// `session` must be null or a live session that no other thread is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_session_sibling(
    session: *const SmallmSession,
) -> *mut SmallmSession {
    // SAFETY: guaranteed by the caller.
    match unsafe { session.as_ref() } {
        Some(session) => Box::into_raw(Box::new(SmallmSession(
            session.0.sibling(),
            session.1.clone(),
            Arc::clone(&session.2),
        ))),
        None => {
            fail(Status::Invalid, "the session is null");
            std::ptr::null_mut()
        }
    }
}

/// Sets how much of each LoRA adapter of the model is added to what the
/// session reads from here on. `scales` has `count` numbers, one for each
/// adapter in the order they were loaded, and 0 leaves one out. A
/// conversation that goes on is read again with them. Without this call
/// adapters have the scales they were loaded with. Returns zero or a
/// negative status.
///
/// # Safety
///
/// `session` must be null or a live session that no other thread is using,
/// and `scales` null or `count` readable numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_session_set_adapters(
    session: *mut SmallmSession,
    scales: *const f32,
    count: usize,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let Some(session) = (unsafe { session.as_mut() }) else {
        return fail(Status::Invalid, "the session is null") as i32;
    };
    let scales = match (scales.is_null(), count) {
        (_, 0) => &[][..],
        (true, _) => return fail(Status::Invalid, "the scales are null") as i32,
        // SAFETY: guaranteed by the caller.
        (false, count) => unsafe { std::slice::from_raw_parts(scales, count) },
    };
    match session.0.set_adapters(scales) {
        Ok(()) => Status::Ok as i32,
        Err(error) => fail_with(&error) as i32,
    }
}

/// Lets the block for multi-token prediction that some models have in their
/// file guess the next tokens of a session. Guesses are checked, so answers
/// come faster and stay the same. Returns 1 when the model has such a block, 0
/// when it has none that can guess here, or a negative status.
///
/// # Safety
///
/// `session` must be null or a live session that no other thread is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_session_use_predictor(session: *mut SmallmSession) -> i32 {
    // SAFETY: guaranteed by the caller.
    let Some(session) = (unsafe { session.as_mut() }) else {
        return fail(Status::Invalid, "the session is null") as i32;
    };
    match session.0.use_predictor() {
        Ok(found) => i32::from(found),
        Err(error) => fail_with(&error) as i32,
    }
}

/// Writes the context of a session to a file, to be read back by
/// [`smallm_session_load`]. Returns zero or a negative status.
///
/// A file that is there already stays as it is until the new one is whole and
/// on the drive.
///
/// # Safety
///
/// `session` must be null or a live session, and `path` null or a
/// NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_session_save(
    session: *const SmallmSession,
    path: *const c_char,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let (Some(session), Some(path)) = (unsafe { (session.as_ref(), text_arg(path)) }) else {
        return fail(Status::Invalid, "the session or the path is null") as i32;
    };
    let saved = smallm::files::replace(std::path::Path::new(&path), &mut |mut out| {
        session.0.save(&mut out, b"")
    });
    match saved {
        Ok(_) => Status::Ok as i32,
        Err(error) => fail(fail_with(&error), format!("{path}: {error}")) as i32,
    }
}

/// Replaces the context of a session with one that was saved from the same
/// model and settings. Returns zero or a negative status.
///
/// # Safety
///
/// `session` must be null or a live session, and `path` null or a
/// NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_session_load(
    session: *mut SmallmSession,
    path: *const c_char,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let (Some(session), Some(path)) = (unsafe { (session.as_mut(), text_arg(path)) }) else {
        return fail(Status::Invalid, "the session or the path is null") as i32;
    };
    let loaded = std::fs::File::open(&path)
        .map_err(Error::from)
        .and_then(|file| session.0.restore(&mut std::io::BufReader::new(file)));
    match loaded {
        Ok(_) => Status::Ok as i32,
        Err(error) => fail(fail_with(&error), format!("{path}: {error}")) as i32,
    }
}

/// Releases a session.
///
/// # Safety
///
/// `session` must be null or a pointer from `smallm_session_new` that has
/// not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_session_free(session: *mut SmallmSession) {
    if !session.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(session) });
    }
}

/// The context window of a session in tokens, or a negative status.
///
/// # Safety
///
/// `session` must be null or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_session_n_ctx(session: *const SmallmSession) -> i32 {
    // SAFETY: guaranteed by the caller.
    match unsafe { session.as_ref() } {
        Some(session) => session.0.n_ctx().min(i32::MAX as usize) as i32,
        None => fail(Status::Invalid, "the session is null") as i32,
    }
}

/// Number of tokens in the context, or a negative status.
///
/// # Safety
///
/// `session` must be null or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_session_n_tokens(session: *const SmallmSession) -> i32 {
    // SAFETY: guaranteed by the caller.
    match unsafe { session.as_ref() } {
        Some(session) => session.0.tokens().len().min(i32::MAX as usize) as i32,
        None => fail(Status::Invalid, "the session is null") as i32,
    }
}

/// Removes every token from position `n_tokens` on.
///
/// # Safety
///
/// `session` must be null or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_session_truncate(session: *mut SmallmSession, n_tokens: usize) {
    // SAFETY: guaranteed by the caller.
    if let Some(session) = unsafe { session.as_mut() } {
        session.0.truncate(n_tokens);
    }
}

/// Appends tokens to the context and computes the logits for the token
/// after them. Returns zero or a negative status.
///
/// # Safety
///
/// `session` must be null or a live session, and `tokens` null or `n`
/// readable ids.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_eval(
    session: *mut SmallmSession,
    tokens: *const i32,
    n: usize,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let Some(session) = (unsafe { session.as_mut() }) else {
        return fail(Status::Invalid, "the session is null") as i32;
    };
    if tokens.is_null() && n > 0 {
        return fail(Status::Invalid, "the tokens are null") as i32;
    }
    // SAFETY: guaranteed by the caller.
    let raw = if n == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(tokens, n) }
    };
    let Ok(ids) = raw
        .iter()
        .map(|&id| u32::try_from(id))
        .collect::<Result<Vec<u32>, _>>()
    else {
        return fail(Status::Invalid, "token ids cannot be negative") as i32;
    };
    match session.0.eval(&ids) {
        Ok(()) => Status::Ok as i32,
        Err(error) => fail_with(&error) as i32,
    }
}

/// The scores for the next token, one float per vocabulary entry. Valid
/// until the session is next changed. Null for a null session.
///
/// # Safety
///
/// `session` must be null or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_logits(session: *const SmallmSession) -> *const f32 {
    // SAFETY: guaranteed by the caller.
    unsafe { session.as_ref() }.map_or(std::ptr::null(), |session| session.0.logits().as_ptr())
}

/// The sampling options most chats use.
#[unsafe(no_mangle)]
pub extern "C" fn smallm_sampler_default_params() -> SmallmSamplerParams {
    let defaults = SamplerConfig::default();
    SmallmSamplerParams {
        temperature: defaults.temperature,
        top_k: defaults.top_k as i32,
        top_p: defaults.top_p,
        min_p: defaults.min_p,
        repeat_penalty: defaults.repeat_penalty,
        repeat_last_n: defaults.repeat_last_n as i32,
        seed: defaults.seed,
        frequency_penalty: defaults.frequency_penalty,
        presence_penalty: defaults.presence_penalty,
    }
}

/// Creates a sampler. `params` may be null for the defaults.
///
/// # Safety
///
/// `params` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_sampler_new(
    params: *const SmallmSamplerParams,
) -> *mut SmallmSampler {
    // SAFETY: guaranteed by the caller.
    let params = unsafe { params.as_ref() }
        .copied()
        .unwrap_or(smallm_sampler_default_params());
    Box::into_raw(Box::new(SmallmSampler(Sampler::new(params.to_config()))))
}

/// Releases a sampler.
///
/// # Safety
///
/// `sampler` must be null or a pointer from `smallm_sampler_new` that has
/// not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_sampler_free(sampler: *mut SmallmSampler) {
    if !sampler.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(sampler) });
    }
}

/// Picks the next token from a session's logits. Returns the token id, or
/// a negative status.
///
/// # Safety
///
/// `sampler` and `session` must each be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_sample(
    sampler: *mut SmallmSampler,
    session: *const SmallmSession,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let (Some(sampler), Some(session)) = (unsafe { sampler.as_mut() }, unsafe { session.as_ref() })
    else {
        return fail(Status::Invalid, "the sampler or the session is null") as i32;
    };
    sampler.0.sample(session.0.logits(), session.0.tokens()) as i32
}

/// Generation options with no token limit and the default sampler.
#[unsafe(no_mangle)]
pub extern "C" fn smallm_generate_default_params() -> SmallmGenerateParams {
    SmallmGenerateParams {
        max_tokens: 0,
        sampler: smallm_sampler_default_params(),
        stop: std::ptr::null(),
        n_stop: 0,
    }
}

/// Turns C generation options into the engine's.
///
/// # Safety
///
/// `params` must be null or valid, with `stop` holding `n_stop` strings.
unsafe fn options(params: *const SmallmGenerateParams) -> Options {
    // SAFETY: guaranteed by the caller.
    let Some(params) = (unsafe { params.as_ref() }) else {
        return Options::default();
    };
    let mut stop = Vec::new();
    if !params.stop.is_null() {
        for index in 0..params.n_stop {
            // SAFETY: the caller guarantees `n_stop` entries.
            stop.extend(unsafe { text_arg(*params.stop.add(index)) });
        }
    }
    Options {
        max_tokens: params.max_tokens.max(0) as usize,
        sampler: params.sampler.to_config(),
        stop,
        show_special: false,
        ..Options::default()
    }
}

/// Runs a generation and reports its outcome through `stats`.
///
/// # Safety
///
/// `callback` must be null or callable with `user`, and `stats` null or
/// writable.
unsafe fn run(
    session: &mut Session,
    tokens: &[u32],
    options: &Options,
    callback: SmallmTextCallback,
    user: *mut c_void,
    stats: *mut SmallmStats,
) -> i32 {
    let result = generate::run_tokens(session, tokens, options, |piece| match callback {
        // SAFETY: the caller guarantees the callback accepts `user`. The
        // text is not NUL-terminated, which is why its length is passed.
        Some(callback) => unsafe { callback(piece.as_ptr().cast(), piece.len(), user) },
        None => true,
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(result, stats) }
}

/// Hands the outcome of a generation to the caller.
///
/// # Safety
///
/// `stats` must be null or writable.
unsafe fn report(result: smallm::Result<Stats>, stats: *mut SmallmStats) -> i32 {
    match result {
        Ok(done) => {
            // SAFETY: guaranteed by the caller.
            if let Some(stats) = unsafe { stats.as_mut() } {
                *stats = SmallmStats {
                    prompt_tokens: done.prompt_tokens as i32,
                    reused_tokens: done.reused_tokens as i32,
                    generated_tokens: done.generated_tokens as i32,
                    prompt_seconds: done.prompt_time.as_secs_f64(),
                    generate_seconds: done.generate_time.as_secs_f64(),
                    finish: match done.finish {
                        Finish::End | Finish::Calls => 0,
                        Finish::Length => 1,
                        Finish::Stop => 2,
                        Finish::Context => 3,
                        Finish::Canceled => 4,
                    },
                };
            }
            Status::Ok as i32
        }
        Err(error) => fail_with(&error) as i32,
    }
}

/// Completes `prompt` as plain text, with no chat format.
///
/// `callback` receives each piece of output as it is produced. `params`,
/// `callback` and `stats` may be null. Returns zero or a negative status.
///
/// # Safety
///
/// `session` must be null or a live session, `prompt` null or
/// NUL-terminated, and the other pointers null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_generate(
    session: *mut SmallmSession,
    prompt: *const c_char,
    params: *const SmallmGenerateParams,
    callback: SmallmTextCallback,
    user: *mut c_void,
    stats: *mut SmallmStats,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let (Some(session), Some(prompt)) = (unsafe { session.as_mut() }, unsafe { text_arg(prompt) })
    else {
        return fail(Status::Invalid, "the session or the prompt is null") as i32;
    };
    let tokens = session.0.model().tokenizer().encode(&prompt, true, true);
    // SAFETY: guaranteed by the caller.
    unsafe {
        run(
            &mut session.0,
            &tokens,
            &options(params),
            callback,
            user,
            stats,
        )
    }
}

/// Answers a conversation in the model's own chat format.
///
/// `roles` and `contents` each hold `n_messages` strings. A role is
/// "system", "user" or "assistant". The session keeps its context between
/// calls, so a conversation that grew by one message only pays for that
/// message. When the conversation outgrows the context window, the oldest
/// turns are left out.
///
/// # Safety
///
/// `session` must be null or a live session, `roles` and `contents` null
/// or `n_messages` NUL-terminated strings each, and the other pointers
/// null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_chat(
    session: *mut SmallmSession,
    roles: *const *const c_char,
    contents: *const *const c_char,
    n_messages: usize,
    params: *const SmallmGenerateParams,
    callback: SmallmTextCallback,
    user: *mut c_void,
    stats: *mut SmallmStats,
) -> i32 {
    /// Tokens kept free for the answer when a long chat is trimmed.
    const ANSWER_RESERVE: usize = 256;

    // SAFETY: guaranteed by the caller.
    let Some(session) = (unsafe { session.as_mut() }) else {
        return fail(Status::Invalid, "the session is null") as i32;
    };
    if roles.is_null() || contents.is_null() || n_messages == 0 {
        return fail(Status::Invalid, "the conversation is empty") as i32;
    }
    let model = Arc::clone(session.0.model());
    let Some(format) = session.format() else {
        return fail(
            Status::NoChatFormat,
            "the model has no chat format. Use smallm_generate.",
        ) as i32;
    };
    let mut messages = Vec::with_capacity(n_messages);
    for index in 0..n_messages {
        // SAFETY: the caller guarantees `n_messages` entries in both arrays.
        let (role, content) =
            unsafe { (text_arg(*roles.add(index)), text_arg(*contents.add(index))) };
        let (Some(role), Some(content)) = (role, content) else {
            return fail(Status::Invalid, format!("message {index} is null")) as i32;
        };
        let Some(role) = Role::from_name(&role) else {
            return fail(
                Status::Invalid,
                format!("message {index} has the unknown role '{role}'"),
            ) as i32;
        };
        messages.push(Message::new(role, content));
    }
    let fitting = generate::chat_tokens_fitting(
        model.tokenizer(),
        &format,
        &messages,
        session.0.n_ctx(),
        ANSWER_RESERVE,
        Overflow::default(),
    );
    let tokens = match fitting {
        Ok((tokens, _)) => tokens,
        Err(error) => return fail_with(&error) as i32,
    };
    // SAFETY: guaranteed by the caller.
    unsafe {
        run(
            &mut session.0,
            &tokens,
            &options(params),
            callback,
            user,
            stats,
        )
    }
}

/// Has the encoders of a model `make` something of `source`. Null on failure.
///
/// # Safety
///
/// `model` must be null or a live model.
unsafe fn encode<S>(
    model: *const SmallmModel,
    source: Option<S>,
    make: impl FnOnce(&Projector, S, &Model) -> smallm::Result<Attachment>,
) -> *mut SmallmMedia {
    // SAFETY: guaranteed by the caller.
    let (Some(model), Some(source)) = (unsafe { model.as_ref() }, source) else {
        fail(Status::Invalid, "the model or the data is null");
        return std::ptr::null_mut();
    };
    let Some(encoders) = model.1.get() else {
        fail(Status::Invalid, NO_ENCODERS);
        return std::ptr::null_mut();
    };
    match make(encoders, source, &model.0) {
        Ok(attachment) => Box::into_raw(Box::new(SmallmMedia(attachment))),
        Err(error) => {
            fail_with(&error);
            std::ptr::null_mut()
        }
    }
}

const NO_ENCODERS: &str = "the model has no encoders of images and sounds yet: open its mmproj \
                           file with smallm_model_load_encoders";

/// What the model sees of `width` by `height` pixels, which are three bytes each,
/// red, green and blue, row after row from the top. This is the work of the
/// encoder, and requests may use the result as often as they like. Null on
/// failure.
///
/// # Safety
///
/// `model` must be null or a live model, and `pixels` null or valid for
/// `3 * width * height` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_media_new_image(
    model: *const SmallmModel,
    pixels: *const u8,
    width: u32,
    height: u32,
) -> *mut SmallmMedia {
    let (width, height) = (width as usize, height as usize);
    let size = width
        .checked_mul(height)
        .and_then(|size| size.checked_mul(3));
    let size = size.filter(|&size| isize::try_from(size).is_ok() && !pixels.is_null());
    // SAFETY: guaranteed by the caller.
    let pixels = size.map(|size| unsafe { std::slice::from_raw_parts(pixels, size) });
    // SAFETY: guaranteed by the caller.
    unsafe {
        encode(model, pixels, |encoders, pixels, _| {
            encoders.attach_image(&Image::new(width, height, pixels.to_vec())?)
        })
    }
}

/// What the model hears of `count` samples between -1 and 1, one channel at
/// `rate` a second. See [`smallm_media_new_image`]. Null on failure.
///
/// # Safety
///
/// `model` must be null or a live model, and `samples` null or valid for `count`
/// floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_media_new_sound(
    model: *const SmallmModel,
    samples: *const f32,
    count: usize,
    rate: u32,
) -> *mut SmallmMedia {
    let samples = (!samples.is_null()).then(|| {
        // SAFETY: guaranteed by the caller.
        unsafe { std::slice::from_raw_parts(samples, count) }.to_vec()
    });
    // SAFETY: guaranteed by the caller.
    unsafe {
        encode(model, samples, |encoders, samples, model| {
            encoders.attach_file(&File::Sound(Sound { samples, rate }), model)
        })
    }
}

/// What the model sees or hears of a file of `len` bytes: a PNG or JPEG image, or
/// a WAV sound. See [`smallm_media_new_image`]. Null on failure.
///
/// # Safety
///
/// `model` must be null or a live model, and `file` null or valid for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_media_load(
    model: *const SmallmModel,
    file: *const c_void,
    len: usize,
) -> *mut SmallmMedia {
    let bytes = (!file.is_null()).then(|| {
        // SAFETY: guaranteed by the caller.
        unsafe { std::slice::from_raw_parts(file.cast::<u8>(), len) }.to_vec()
    });
    // SAFETY: guaranteed by the caller.
    unsafe {
        encode(model, bytes, |encoders, bytes, model| {
            encoders.attach_file(&File::read(bytes)?, model)
        })
    }
}

/// How many places of a context the image or sound takes, without what the model
/// expects before and after it. Zero for null.
///
/// # Safety
///
/// `media` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_media_rows(media: *const SmallmMedia) -> usize {
    // SAFETY: guaranteed by the caller.
    let media = unsafe { media.as_ref() };
    media.map_or(0, |media| media.0.media().map(|media| media.len()).sum())
}

/// Releases an image or a sound. Sessions that read it do not need it any more.
///
/// # Safety
///
/// `media` must be null or a pointer from a `smallm_media` function that has not
/// been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_media_free(media: *mut SmallmMedia) {
    if !media.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(media) });
    }
}

/// Answers a request in the form of OpenAI's API, as JSON text. One with
/// `messages` is a chat, and one with `prompt` a text to complete. It takes
/// what the server takes: sampling settings, `response_format`, `grammar`,
/// `tools`, `reasoning_effort`, `chat_template_kwargs`, `lora` and the rest,
/// and messages with `image_url` and `input_audio` parts once the model has its
/// encoders.
///
/// `callback` receives each piece of the answer as it is produced. Reasoning
/// comes apart from it, and tool calls at its end. It may be null, and so
/// may `stats`. Returns zero or a negative status.
///
/// # Safety
///
/// `session` must be null or a live session, `request` null or
/// NUL-terminated, and the other pointers null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_request(
    session: *mut SmallmSession,
    request: *const c_char,
    callback: SmallmPieceCallback,
    user: *mut c_void,
    stats: *mut SmallmStats,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    unsafe { smallm_request_media(session, request, std::ptr::null(), 0, callback, user, stats) }
}

/// Like [`smallm_request`], about images and sounds that were made before.
///
/// Each `<__media__>` in the texts of the request says where the next of the
/// `count` in `media` goes. Those without a place go before what the user said
/// last. A request that holds images or sounds itself takes no others.
///
/// # Safety
///
/// As for [`smallm_request`]. `media` must be null or an array of `count`
/// pointers, each null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_request_media(
    session: *mut SmallmSession,
    request: *const c_char,
    media: *const *const SmallmMedia,
    count: usize,
    callback: SmallmPieceCallback,
    user: *mut c_void,
    stats: *mut SmallmStats,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let (Some(session), Some(request)) = (unsafe { (session.as_mut(), text_arg(request)) }) else {
        return fail(Status::Invalid, "the session or the request is null") as i32;
    };
    let beside: &[*const SmallmMedia] = match (media.is_null(), count) {
        (_, 0) => &[],
        (true, _) => return fail(Status::Invalid, "the media is null") as i32,
        // SAFETY: guaranteed by the caller.
        (false, _) => unsafe { std::slice::from_raw_parts(media, count) },
    };
    // SAFETY: guaranteed by the caller.
    let beside = beside.iter().map(|&media| unsafe { media.as_ref() });
    let beside: Option<Vec<Attachment>> = beside.map(|media| Some(media?.0.clone())).collect();
    let Some(mut attachments) = beside else {
        return fail(Status::Invalid, "one of the media is null") as i32;
    };
    let model = Arc::clone(session.0.model());
    let defaults = SamplerConfig::from_model_file(model.gguf());
    let mut job = match Job::parse(&request, &defaults) {
        Ok(job) => job,
        Err(message) => return fail(Status::Invalid, message) as i32,
    };
    let format = match job.is_chat() {
        true => session.format(),
        false => None,
    };
    if job.is_chat() && format.is_none() {
        return fail(Status::NoChatFormat, "the model has no chat format") as i32;
    }
    let n_ctx = session.0.n_ctx();
    match (session.2.get(), &job.files[..]) {
        (_, []) => job.make_places(attachments.len()),
        _ if !attachments.is_empty() => {
            return fail(
                Status::Invalid,
                "the request has images or sounds of its own, and more beside it",
            ) as i32;
        }
        (None, _) => return fail(Status::Invalid, NO_ENCODERS) as i32,
        (Some(encoders), files) => match encoders.attach(files, &model, n_ctx) {
            Ok(own) => attachments = own,
            Err(error) => return fail_with(&error) as i32,
        },
    }
    let (format, overflow) = (format.as_ref(), Overflow::default());
    let prompt = match attachments.is_empty() {
        true => job
            .prompt(&model, format, n_ctx, overflow, None)
            .map(Prompt::from_tokens),
        false => job.prompt_with(&model, format, n_ctx, overflow, None, &attachments),
    };
    let prompt = match prompt {
        Ok(prompt) if prompt.is_empty() => {
            return fail(Status::Invalid, "the prompt is empty") as i32;
        }
        Ok(prompt) => prompt,
        Err(error) => return fail_with(&error) as i32,
    };
    let send = |kind: i32, text: &str| match callback {
        // SAFETY: the caller guarantees the callback accepts `user`.
        Some(callback) => unsafe { callback(kind, text.as_ptr().cast(), text.len(), user) },
        None => true,
    };
    // Scales in the request are for this answer, and the session's own for
    // the next.
    let own = Arc::clone(session.0.adapters());
    let set = match job.scales(&model) {
        Ok(Some(scales)) => session.0.set_adapters(&scales),
        Ok(None) => Ok(()),
        Err(message) => return fail(Status::Invalid, message) as i32,
    };
    if let Err(error) = set {
        return fail_with(&error) as i32;
    }
    let result =
        generate::run_prompt_with(&mut session.0, &prompt, &job.options, |piece: Piece| {
            if !piece.calls.is_empty() {
                let calls = calls_json(job.allowed_calls(piece.calls));
                return send(2, &calls.to_text());
            }
            send(i32::from(piece.reasoning), piece.text)
        });
    // They fitted before.
    let _ = session.0.set_adapters(&own);
    // SAFETY: guaranteed by the caller.
    unsafe { report(result, stats) }
}

/// Prepares to make embeddings with a model, or to score documents with a
/// reranking one. `pooling` is how the output becomes one vector: "mean",
/// "cls" or "last". It is "none" for a vector of every token, and null for
/// what the model's file says. Zero threads picks one per physical core.
/// Returns null on failure.
///
/// # Safety
///
/// `model` must be null or a live model, and `pooling` null or a
/// NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_embedder_new(
    model: *const SmallmModel,
    pooling: *const c_char,
    n_threads: u32,
) -> *mut SmallmEmbedder {
    // SAFETY: forwarded contract.
    unsafe { smallm_embedder_new_on(model, pooling, n_threads, 0) }
}

/// The same, with the work on `device`, which is numbered as in
/// [`SmallmSessionParams::device`]. What does not fit on a GPU runs on the threads.
///
/// # Safety
///
/// As for [`smallm_embedder_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_embedder_new_on(
    model: *const SmallmModel,
    pooling: *const c_char,
    n_threads: u32,
    device: u32,
) -> *mut SmallmEmbedder {
    // SAFETY: guaranteed by the caller.
    let (model, pooling) = unsafe { (model.as_ref(), text_arg(pooling)) };
    let Some(model) = model else {
        fail(Status::Invalid, "the model is null");
        return std::ptr::null_mut();
    };
    let Some(device) = device_of(device) else {
        fail(Status::Invalid, NO_SUCH_GPU);
        return std::ptr::null_mut();
    };
    let model = Arc::clone(&model.0);
    let (pooling, wrong) = match pooling.as_deref() {
        Some(name) => (
            Pooling::from_name(name),
            "pooling is mean, cls, last or none",
        ),
        None => (
            model.pooling(),
            "this is not an embedding or reranking model, and no pooling was chosen",
        ),
    };
    let Some(pooling) = pooling else {
        fail(Status::Invalid, wrong);
        return std::ptr::null_mut();
    };
    let config = SessionConfig {
        threads: n_threads as usize,
        batch_threads: n_threads as usize,
        device,
        ..Default::default()
    };
    match Embedder::with_config(model, &config, pooling) {
        Ok(embedder) => Box::into_raw(Box::new(SmallmEmbedder(embedder))),
        Err(error) => {
            fail_with(&error);
            std::ptr::null_mut()
        }
    }
}

/// Releases an embedder.
///
/// # Safety
///
/// `embedder` must be null or a pointer from `smallm_embedder_new` that has
/// not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_embedder_free(embedder: *mut SmallmEmbedder) {
    if !embedder.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(embedder) });
    }
}

/// Writes the embedding of `text`, of length one, to `out` and returns its
/// number of floats, or a negative status. When that is more than `len`,
/// nothing is written. The vectors of every token are written one after the
/// other, as they are.
///
/// # Safety
///
/// `embedder` must be null or a live embedder, `text` null or
/// NUL-terminated, and `out` null or `len` writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_embed(
    embedder: *mut SmallmEmbedder,
    text: *const c_char,
    out: *mut f32,
    len: usize,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let (Some(embedder), Some(text)) = (unsafe { (embedder.as_mut(), text_arg(text)) }) else {
        return fail(Status::Invalid, "the embedder or the text is null") as i32;
    };
    if embedder.0.pooling() == Pooling::Rank {
        return fail(Status::Invalid, "this is a reranking model") as i32;
    }
    let tokens = embedder.0.tokens(&text);
    match embedder.0.embed(&tokens) {
        Ok(mut vector) => {
            if embedder.0.pooling() != Pooling::Each {
                normalize(&mut vector);
            }
            if !out.is_null() && vector.len() <= len {
                // SAFETY: the caller guarantees room for `len` floats.
                unsafe { std::ptr::copy_nonoverlapping(vector.as_ptr(), out, vector.len()) };
            }
            vector.len() as i32
        }
        Err(error) => fail_with(&error) as i32,
    }
}

/// Writes the embeddings of `count` texts to `out`, each of length one and one after
/// the other. Returns how many floats each has, or a negative status. When `out`, which
/// has room for `len` floats, is too small for all of them, nothing is written. Many
/// short texts are read together, which takes less time than one after the other.
/// The pooling "none" gives each text another number of vectors and is not for this.
///
/// # Safety
///
/// `embedder` must be null or a live embedder, `texts` null or `count` strings that are
/// NUL-terminated, and `out` null or `len` writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_embed_many(
    embedder: *mut SmallmEmbedder,
    texts: *const *const c_char,
    count: usize,
    out: *mut f32,
    len: usize,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let (embedder, texts) = unsafe { (embedder.as_mut(), texts_arg(texts, count)) };
    let (Some(embedder), Some(texts)) = (embedder, texts) else {
        return fail(Status::Invalid, "the embedder or a text is null") as i32;
    };
    match embedder.0.pooling() {
        Pooling::Rank => return fail(Status::Invalid, "this is a reranking model") as i32,
        Pooling::Each => {
            let message = "one vector of every token is for one text at a time";
            return fail(Status::Invalid, message) as i32;
        }
        _ => (),
    }
    let tokens: Vec<_> = texts.iter().map(|text| embedder.0.tokens(text)).collect();
    match embedder.0.embed_all(&tokens) {
        Ok(mut vectors) => {
            vectors.iter_mut().for_each(|vector| normalize(vector));
            let width = vectors.first().map_or(0, Vec::len);
            let all = vectors.concat();
            if !out.is_null() && all.len() <= len {
                // SAFETY: the caller guarantees room for `len` floats.
                unsafe { std::ptr::copy_nonoverlapping(all.as_ptr(), out, all.len()) };
            }
            width as i32
        }
        Err(error) => fail_with(&error) as i32,
    }
}

/// Writes how well `document` answers `query` to `score`, by a reranking
/// model. Returns zero or a negative status.
///
/// # Safety
///
/// `embedder` must be null or a live embedder, the texts null or
/// NUL-terminated, and `score` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_rerank(
    embedder: *mut SmallmEmbedder,
    query: *const c_char,
    document: *const c_char,
    score: *mut f32,
) -> i32 {
    // SAFETY: forwarded contract. One document is an array of one.
    unsafe { smallm_rerank_many(embedder, query, &document, 1, score) }
}

/// Writes how well each of `count` documents answers `query` to `scores`, by a
/// reranking model. Short documents are read together, as in [`smallm_embed_many`].
/// Returns zero or a negative status.
///
/// # Safety
///
/// `embedder` must be null or a live embedder, `query` null or NUL-terminated,
/// `documents` null or `count` such strings, and `scores` null or `count` writable
/// floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn smallm_rerank_many(
    embedder: *mut SmallmEmbedder,
    query: *const c_char,
    documents: *const *const c_char,
    count: usize,
    scores: *mut f32,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let parts = unsafe {
        let documents = texts_arg(documents, count);
        (embedder.as_mut(), text_arg(query), documents)
    };
    let ((Some(embedder), Some(query), Some(documents)), false) = (parts, scores.is_null()) else {
        return fail(Status::Invalid, "an argument is null") as i32;
    };
    if embedder.0.pooling() != Pooling::Rank {
        return fail(Status::Invalid, "this is not a reranking model") as i32;
    }
    let pairs = documents.iter().map(|text| embedder.0.pair(&query, text));
    let pairs: Vec<_> = pairs.collect();
    match embedder.0.embed_all(&pairs) {
        Ok(made) => {
            for (index, own) in made.iter().enumerate() {
                let score = own.first().copied().unwrap_or(0.0);
                // SAFETY: the caller guarantees room for `count` floats.
                unsafe { scores.add(index).write(score) };
            }
            Status::Ok as i32
        }
        Err(error) => fail_with(&error) as i32,
    }
}

#[cfg(test)]
mod tests {
    //! The C functions, called the way a C program would call them.

    use super::*;
    use std::ffi::CString;
    use std::path::PathBuf;
    use std::ptr::{null, null_mut};

    /// The text of the last error on this thread.
    fn last_error() -> String {
        // SAFETY: the pointer is a NUL-terminated string owned by this thread.
        unsafe { CStr::from_ptr(smallm_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    /// A model file from the folder in `SMALLM_TEST_MODELS`. `None` means
    /// the test may be skipped. A missing file is a failure when its name is
    /// listed in `SMALLM_TEST_REQUIRE`.
    fn test_model(name: &str) -> Option<CString> {
        let required = std::env::var("SMALLM_TEST_REQUIRE").unwrap_or_default();
        let is_required = required.split(',').any(|required| required.trim() == name);
        let path = std::env::var_os("SMALLM_TEST_MODELS")
            .map(|dir| PathBuf::from(dir).join(format!("{name}.gguf")));
        match path {
            Some(path) if path.is_file() => {
                Some(CString::new(path.to_string_lossy().into_owned()).unwrap())
            }
            _ if is_required => panic!("{name}.gguf is required but was not found"),
            _ => {
                eprintln!("skipping: {name}.gguf is not in SMALLM_TEST_MODELS");
                None
            }
        }
    }

    /// Appends each piece of an answer to the `String` behind `user`, with
    /// what it is in front.
    unsafe extern "C" fn collect_pieces(
        kind: i32,
        text: *const c_char,
        len: usize,
        user: *mut c_void,
    ) -> bool {
        // SAFETY: the test passes a `String` as `user`, and the engine
        // passes `len` readable bytes of UTF-8.
        unsafe {
            let bytes = std::slice::from_raw_parts(text.cast::<u8>(), len);
            let all = &mut *user.cast::<String>();
            if kind != 0 {
                all.push_str(&format!("[{kind}]"));
            }
            all.push_str(std::str::from_utf8(bytes).unwrap());
        }
        true
    }

    /// Appends each piece of generated text to the `String` behind `user`.
    unsafe extern "C" fn collect(text: *const c_char, len: usize, user: *mut c_void) -> bool {
        // SAFETY: the test passes a `String` as `user`, and the engine
        // passes `len` valid bytes.
        unsafe {
            let bytes = std::slice::from_raw_parts(text.cast::<u8>(), len);
            (*user.cast::<String>()).push_str(&String::from_utf8_lossy(bytes));
        }
        true
    }

    /// Stops the generation at the first piece.
    unsafe extern "C" fn refuse(_text: *const c_char, _len: usize, _user: *mut c_void) -> bool {
        false
    }

    #[test]
    fn the_version_is_the_crate_version() {
        // SAFETY: the pointer is a static NUL-terminated string.
        let version = unsafe { CStr::from_ptr(smallm_version()) };
        assert_eq!(version.to_str().unwrap(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn null_arguments_are_errors_not_crashes() {
        // SAFETY: every pointer passed here is null, which the functions
        // must accept.
        unsafe {
            assert!(smallm_model_load(null()).is_null());
            assert!(!last_error().is_empty());
            smallm_model_free(null_mut());
            for add in [smallm_model_load_adapter, smallm_model_load_control_vector] {
                assert_eq!(add(null_mut(), null(), 1.0), Status::Invalid as i32);
            }
            assert_eq!(smallm_model_n_vocab(null()), Status::Invalid as i32);
            assert_eq!(smallm_model_n_ctx_train(null()), Status::Invalid as i32);
            assert_eq!(smallm_model_n_params(null()), 0);
            assert_eq!(smallm_model_meta(null(), null(), null_mut(), 0), 0);
            assert!(smallm_session_sibling(null()).is_null());
            assert_eq!(
                smallm_session_set_adapters(null_mut(), null(), 0),
                Status::Invalid as i32
            );
            assert_eq!(
                smallm_session_use_predictor(null_mut()),
                Status::Invalid as i32
            );
            assert_eq!(smallm_session_save(null(), null()), Status::Invalid as i32);
            assert_eq!(
                smallm_session_load(null_mut(), null()),
                Status::Invalid as i32
            );
            assert_eq!(
                smallm_request(null_mut(), null(), None, null_mut(), null_mut()),
                Status::Invalid as i32
            );
            assert_eq!(
                smallm_model_load_encoders(null(), null(), 0),
                Status::Invalid as i32
            );
            assert_eq!(
                smallm_model_load_encoders_on(null(), null(), 0, 1),
                Status::Invalid as i32
            );
            assert!(!smallm_model_sees(null()) && !smallm_model_hears(null()));
            assert!(smallm_media_new_image(null(), null(), 1, 1).is_null());
            assert!(smallm_media_new_sound(null(), null(), 1, 16_000).is_null());
            assert!(smallm_media_load(null(), null(), 1).is_null());
            assert_eq!(smallm_media_rows(null()), 0);
            smallm_media_free(null_mut());
            let (request, media) = (null(), null());
            assert_eq!(
                smallm_request_media(null_mut(), request, media, 1, None, null_mut(), null_mut()),
                Status::Invalid as i32
            );
            assert!(smallm_embedder_new(null(), null(), 0).is_null());
            assert!(smallm_embedder_new_on(null(), null(), 0, 1).is_null());
            let (texts, scores) = (null(), null_mut());
            assert_eq!(
                smallm_embed_many(null_mut(), texts, 1, null_mut(), 0),
                Status::Invalid as i32
            );
            assert_eq!(
                smallm_rerank_many(null_mut(), null(), texts, 1, scores),
                Status::Invalid as i32
            );
            smallm_embedder_free(null_mut());
            assert_eq!(
                smallm_embed(null_mut(), null(), null_mut(), 0),
                Status::Invalid as i32
            );
            assert_eq!(
                smallm_rerank(null_mut(), null(), null(), null_mut()),
                Status::Invalid as i32
            );
            assert!(!smallm_model_has_chat_format(null()));
            assert_eq!(
                smallm_tokenize(null(), null(), 0, null_mut(), 0, true, false),
                Status::Invalid as i32
            );
            assert_eq!(
                smallm_token_to_piece(null(), 0, null_mut(), 0, false),
                Status::Invalid as i32
            );
            assert!(!smallm_token_is_end(null(), 0));
            assert!(smallm_session_new(null(), null()).is_null());
            smallm_session_free(null_mut());
            assert_eq!(smallm_session_n_ctx(null()), Status::Invalid as i32);
            assert_eq!(smallm_session_n_tokens(null()), Status::Invalid as i32);
            smallm_session_truncate(null_mut(), 0);
            assert_eq!(smallm_eval(null_mut(), null(), 0), Status::Invalid as i32);
            assert!(smallm_logits(null()).is_null());
            smallm_sampler_free(null_mut());
            assert_eq!(smallm_sample(null_mut(), null()), Status::Invalid as i32);
            assert_eq!(
                smallm_generate(null_mut(), null(), null(), None, null_mut(), null_mut()),
                Status::Invalid as i32
            );
            let status = smallm_chat(
                null_mut(),
                null(),
                null(),
                0,
                null(),
                None,
                null_mut(),
                null_mut(),
            );
            assert_eq!(status, Status::Invalid as i32);
        }
    }

    /// `bytes` in base64.
    fn base64(bytes: &[u8]) -> String {
        const DIGITS: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let digits = |group: &[u8]| {
            let bits = group
                .iter()
                .fold(0u32, |bits, &byte| (bits << 8) | byte as u32);
            let bits = bits << (8 * (3 - group.len()));
            let digit = move |at: usize| DIGITS[(bits >> (18 - 6 * at)) as usize & 63] as char;
            (0..=group.len()).map(digit).collect::<String>()
        };
        bytes.chunks(3).map(digits).collect()
    }

    #[test]
    fn a_model_sees_an_image_however_it_comes() {
        let (Some(model), Some(encoders)) = (
            test_model("LFM2-VL-450M-Q4_0"),
            test_model("mmproj-LFM2-VL-450M-Q8_0"),
        ) else {
            return;
        };
        let file: &[u8] = include_bytes!("../../tests/golden/images/j444.jpg");
        let image = smallm::image::decode(file).unwrap();
        let invalid = Status::Invalid as i32;
        // SAFETY: every pointer is live, and each thing is freed once.
        unsafe {
            let model = smallm_model_load(model.as_ptr());
            let params = SmallmSessionParams {
                n_ctx: 1024,
                ..smallm_session_default_params()
            };
            let session = smallm_session_new(model, &params);
            let ask = |content: &str, media: &[*const SmallmMedia]| {
                let request = format!(
                    r#"{{"messages": [{{"role": "user", "content": {content}}}],
                        "max_tokens": 12, "temperature": 0}}"#
                );
                let request = CString::new(request).unwrap();
                let (mut text, mut stats) = (String::new(), SmallmStats::default());
                let status = smallm_request_media(
                    session,
                    request.as_ptr(),
                    media.as_ptr(),
                    media.len(),
                    Some(collect_pieces),
                    (&raw mut text).cast(),
                    &mut stats,
                );
                (status, text, stats)
            };
            let url = format!("data:image/jpeg;base64,{}", base64(file));
            let within = format!(
                r#"[{{"type": "image_url", "image_url": {{"url": "{url}"}}}},
                    {{"type": "text", "text": "Describe it."}}]"#
            );

            // Nothing is seen without the encoders, which are opened once.
            assert!(!smallm_model_sees(model));
            assert_eq!(ask(&within, &[]).0, invalid);
            assert!(last_error().contains("smallm_model_load_encoders"));
            let nothing = smallm_media_load(model, file.as_ptr().cast(), file.len());
            assert!(nothing.is_null());
            assert_eq!(smallm_model_load_encoders(model, encoders.as_ptr(), 0), 0);
            assert_eq!(
                smallm_model_load_encoders(model, encoders.as_ptr(), 0),
                invalid
            );
            assert!(smallm_model_sees(model) && !smallm_model_hears(model));

            // The same image in the request, as a file and as pixels, to the
            // session that was made before.
            let (status, seen, stats) = ask(&within, &[]);
            assert_eq!(status, 0, "{}", last_error());
            assert!(!seen.is_empty());
            let by_file = smallm_media_load(model, file.as_ptr().cast(), file.len());
            let pixels = smallm_media_new_image(
                model,
                image.pixels().as_ptr(),
                image.width() as u32,
                image.height() as u32,
            );
            for media in [by_file, pixels] {
                let rows = smallm_media_rows(media);
                assert!(rows > 0 && rows < stats.prompt_tokens as usize);
                for content in [r#""Describe it.""#, r#""<__media__>Describe it.""#] {
                    // An answer from what the context holds may differ in the last
                    // digits.
                    smallm_session_truncate(session, 0);
                    let (status, text, own) = ask(content, &[media]);
                    assert_eq!((status, &text), (0, &seen), "{}", last_error());
                    assert_eq!(own.prompt_tokens, stats.prompt_tokens);
                }
            }
            // The context has the image already, and asks no encoder.
            let (_, _, again) = ask(r#""Which colors?""#, &[pixels]);
            assert!(again.reused_tokens as usize > smallm_media_rows(pixels));

            // Two images, none, and what cannot be.
            let (status, _, two) = ask(r#""<__media__> or <__media__>?""#, &[by_file, pixels]);
            assert_eq!(status, 0, "{}", last_error());
            assert!(two.prompt_tokens > 2 * smallm_media_rows(pixels) as i32);
            assert_eq!(ask(&within, &[pixels]).0, invalid);
            assert_eq!(ask(r#""What?""#, &[null()]).0, invalid);
            // Without media the mark is a text like any other.
            assert_eq!(ask(r#""<__media__>?""#, &[]).0, 0);
            assert!(smallm_media_load(model, file.as_ptr().cast(), 9).is_null());
            assert!(smallm_media_new_image(model, null(), 4, 4).is_null());
            assert!(smallm_media_new_image(model, file.as_ptr(), 0, 4).is_null());
            assert!(smallm_media_new_sound(model, [0.5f32; 4].as_ptr(), 4, 16_000).is_null());

            // They outlive the model, and sessions outlive them.
            smallm_model_free(model);
            smallm_media_free(by_file);
            smallm_session_truncate(session, 0);
            assert_eq!(ask(r#""Describe it.""#, &[pixels]).1, seen);
            smallm_media_free(pixels);
            smallm_session_free(session);
        }
    }

    #[test]
    fn sessions_and_requests_scale_adapters() {
        let (Some(model), Some(adapter)) = (
            test_model("Llama-3.2-1B-Instruct-Q4_K_M"),
            test_model("lora/Llama-3.2-1B-Creative-Lora-f16"),
        ) else {
            return;
        };
        // SAFETY: every pointer is live, and each thing is freed once.
        unsafe {
            let model = smallm_model_load(model.as_ptr());
            for scale in [1.0, 0.0] {
                assert_eq!(smallm_model_load_adapter(model, adapter.as_ptr(), scale), 0);
            }
            let params = SmallmSessionParams {
                n_ctx: 256,
                ..smallm_session_default_params()
            };
            let session = smallm_session_new(model, &params);
            // The tokens that a request did not have to read again.
            let ask = |lora: &str| {
                let request = format!(
                    r#"{{"prompt": "Once upon a time, in a village", "max_tokens": 1{lora}}}"#
                );
                let request = CString::new(request).unwrap();
                let mut stats = SmallmStats::default();
                let status =
                    smallm_request(session, request.as_ptr(), None, null_mut(), &mut stats);
                (status, stats.reused_tokens)
            };
            assert_eq!(ask(""), (0, 0));
            let (status, held) = ask("");
            assert!(status == 0 && held > 0, "{}", last_error());
            // Other scales, for one request and for all that follow.
            assert_eq!(ask(r#", "lora": [{"id": 1, "scale": 1}]"#), (0, 0));
            assert_eq!(ask(""), (0, 0));
            let scales = [0.5f32, 0.5];
            assert_eq!(smallm_session_set_adapters(session, scales.as_ptr(), 2), 0);
            assert_eq!(ask(""), (0, 0));
            assert_eq!(
                ask(r#", "lora": [{"id": 0, "scale": 0.5}, {"id": 1, "scale": 0.5}]"#),
                (0, held)
            );
            assert_eq!(ask(""), (0, held));
            // One for each adapter, and none that is not there.
            let invalid = Status::Invalid as i32;
            assert_eq!(
                smallm_session_set_adapters(session, scales.as_ptr(), 1),
                invalid
            );
            assert_eq!(smallm_session_set_adapters(session, null(), 2), invalid);
            assert_eq!(ask(r#", "lora": [{"id": 2, "scale": 1}]"#).0, invalid);
            assert!(last_error().contains("adapter 2"), "{}", last_error());
            smallm_session_free(session);
            smallm_model_free(model);
        }
    }

    #[test]
    fn a_missing_file_says_why() {
        let path = CString::new("/no/such/folder/model.gguf").unwrap();
        // SAFETY: the path is a NUL-terminated string.
        let model = unsafe { smallm_model_load(path.as_ptr()) };
        assert!(model.is_null());
        assert!(last_error().contains("model.gguf"), "{}", last_error());
    }

    #[test]
    fn defaults_are_usable() {
        let session = smallm_session_default_params();
        assert_eq!(
            (
                session.n_ctx,
                session.n_threads,
                session.n_batch,
                session.device
            ),
            (0, 0, 0, 0)
        );
        let sampler = smallm_sampler_default_params();
        assert!(sampler.temperature > 0.0 && sampler.top_k > 0);
        let generate = smallm_generate_default_params();
        assert_eq!(generate.max_tokens, 0);
        assert!(generate.stop.is_null());
        // SAFETY: null parameters select the defaults, and the sampler is
        // freed once.
        unsafe {
            let sampler = smallm_sampler_new(null());
            assert!(!sampler.is_null());
            smallm_sampler_free(sampler);
        }
    }

    #[test]
    fn a_model_runs_through_the_api() {
        let Some(path) = test_model("stories260K") else {
            return;
        };
        // SAFETY: every pointer below is either null where null is allowed,
        // or points at live data of the stated length.
        unsafe {
            let model = smallm_model_load(path.as_ptr());
            assert!(!model.is_null(), "{}", last_error());
            let n_vocab = smallm_model_n_vocab(model);
            assert!(n_vocab > 0);
            assert!(smallm_model_n_ctx_train(model) > 0);
            assert!(smallm_model_n_params(model) > 100_000);

            // Metadata: a size query, then the value.
            let key = CString::new("general.architecture").unwrap();
            let needed = smallm_model_meta(model, key.as_ptr(), null_mut(), 0);
            let mut value = vec![0u8; needed + 1];
            smallm_model_meta(model, key.as_ptr(), value.as_mut_ptr().cast(), value.len());
            assert_eq!(
                CStr::from_bytes_until_nul(&value)
                    .unwrap()
                    .to_str()
                    .unwrap(),
                "llama"
            );
            let missing = CString::new("no.such.key").unwrap();
            assert_eq!(smallm_model_meta(model, missing.as_ptr(), null_mut(), 0), 0);

            // Tokens: a buffer that is too small reports the size it needs.
            let text = "Once upon a time";
            let count = smallm_tokenize(
                model,
                text.as_ptr().cast(),
                text.len(),
                null_mut(),
                0,
                true,
                false,
            );
            assert!(count > 1);
            let mut tokens = vec![0i32; count as usize];
            let written = smallm_tokenize(
                model,
                text.as_ptr().cast(),
                text.len(),
                tokens.as_mut_ptr(),
                tokens.len(),
                true,
                false,
            );
            assert_eq!(written, count);
            let mut round_trip = Vec::new();
            for &token in &tokens {
                let mut piece = [0u8; 64];
                let len = smallm_token_to_piece(
                    model,
                    token,
                    piece.as_mut_ptr().cast(),
                    piece.len(),
                    false,
                );
                round_trip.extend_from_slice(&piece[..len as usize]);
            }
            assert_eq!(String::from_utf8(round_trip).unwrap().trim_start(), text);

            // A session outlives the model handle it was made from.
            let params = SmallmSessionParams {
                n_ctx: 256,
                n_threads: 2,
                n_batch: 0,
                device: 0,
                n_threads_batch: 3,
                cache_type: 1,
                n_gpu_layers: 0,
            };
            let session = smallm_session_new(model, &params);
            assert!(!session.is_null(), "{}", last_error());
            let gpu = SmallmSessionParams {
                device: 1000,
                ..params
            };
            assert!(smallm_session_new(model, &gpu).is_null());
            assert!(last_error().contains("GPU"), "{}", last_error());
            let mut name = [1; 4];
            assert_eq!(smallm_gpu_name(0, name.as_mut_ptr(), name.len()), 0);
            assert_eq!(smallm_gpu_name(1000, name.as_mut_ptr(), name.len()), 0);
            if smallm_gpu_count() > 0 {
                assert!(smallm_gpu_name(1, name.as_mut_ptr(), name.len()) > 0);
                assert_eq!(name[3], 0);
            }
            smallm_model_free(model);
            assert_eq!(smallm_session_n_ctx(session), 256);

            // Low level: evaluate, read the logits, sample.
            assert_eq!(smallm_eval(session, tokens.as_ptr(), tokens.len()), 0);
            assert_eq!(smallm_session_n_tokens(session), count);
            let logits = std::slice::from_raw_parts(smallm_logits(session), n_vocab as usize);
            assert!(logits.iter().all(|logit| logit.is_finite()));
            let greedy = SmallmSamplerParams {
                temperature: 0.0,
                ..smallm_sampler_default_params()
            };
            let sampler = smallm_sampler_new(&greedy);
            let token = smallm_sample(sampler, session);
            assert!((0..n_vocab).contains(&token));
            smallm_sampler_free(sampler);
            assert_eq!(
                smallm_eval(session, [-1].as_ptr(), 1),
                Status::Invalid as i32
            );
            let too_many = vec![1i32; 300];
            assert_eq!(
                smallm_eval(session, too_many.as_ptr(), too_many.len()),
                Status::ContextFull as i32
            );
            smallm_session_truncate(session, 0);
            assert_eq!(smallm_session_n_tokens(session), 0);

            // High level: generate text into a callback.
            let prompt = CString::new(text).unwrap();
            let mut options = smallm_generate_default_params();
            options.max_tokens = 24;
            options.sampler.temperature = 0.0;
            let mut story = String::new();
            let mut stats = SmallmStats::default();
            let user = (&raw mut story).cast::<c_void>();
            let status = smallm_generate(
                session,
                prompt.as_ptr(),
                &options,
                Some(collect),
                user,
                &mut stats,
            );
            assert_eq!(status, 0, "{}", last_error());
            assert!(story.len() > 20, "{story:?}");
            assert_eq!(stats.generated_tokens, 24);
            assert_eq!(stats.prompt_tokens, count);
            assert_eq!(stats.finish, 1);

            // The same prompt again reuses the context and repeats the text.
            let mut again = String::new();
            let user = (&raw mut again).cast::<c_void>();
            assert_eq!(
                smallm_generate(
                    session,
                    prompt.as_ptr(),
                    &options,
                    Some(collect),
                    user,
                    &mut stats
                ),
                0
            );
            assert_eq!(again, story);
            // All but the last token, which is evaluated again for its logits.
            assert_eq!(stats.reused_tokens, count - 1);

            // A stop string ends the output before it, and a callback that
            // returns false ends it at once.
            let first_word = story.split_whitespace().nth(1).unwrap();
            let stop_text = CString::new(first_word).unwrap();
            let stops = [stop_text.as_ptr()];
            options.stop = stops.as_ptr();
            options.n_stop = 1;
            let mut stopped = String::new();
            let user = (&raw mut stopped).cast::<c_void>();
            assert_eq!(
                smallm_generate(
                    session,
                    prompt.as_ptr(),
                    &options,
                    Some(collect),
                    user,
                    &mut stats
                ),
                0
            );
            assert_eq!(stats.finish, 2);
            assert!(!stopped.contains(first_word), "{stopped:?}");
            options.stop = null();
            options.n_stop = 0;
            assert_eq!(
                smallm_generate(
                    session,
                    prompt.as_ptr(),
                    &options,
                    Some(refuse),
                    null_mut(),
                    &mut stats
                ),
                0
            );
            assert_eq!(stats.finish, 4);

            // This model has no chat format, and says so.
            let roles = [c"user".as_ptr()];
            let contents = [c"Hello".as_ptr()];
            let status = smallm_chat(
                session,
                roles.as_ptr(),
                contents.as_ptr(),
                1,
                null(),
                None,
                null_mut(),
                null_mut(),
            );
            assert_eq!(status, Status::NoChatFormat as i32);
            smallm_session_free(session);
        }
    }

    #[test]
    fn embeddings_are_made_through_the_api() {
        let Some(path) = test_model("stories260K") else {
            return;
        };
        // SAFETY: every pointer below is either null where null is allowed,
        // or points at live data of the stated length.
        unsafe {
            let model = smallm_model_load(path.as_ptr());
            assert!(!model.is_null(), "{}", last_error());
            // The file of a storyteller names no pooling, and there is no such name.
            assert!(smallm_embedder_new(model, null(), 1).is_null());
            assert!(last_error().contains("no pooling"), "{}", last_error());
            assert!(smallm_embedder_new(model, c"most".as_ptr(), 1).is_null());
            assert!(last_error().contains("pooling is"), "{}", last_error());
            assert!(smallm_embedder_new_on(model, c"mean".as_ptr(), 1, 1000).is_null());

            let embedder = smallm_embedder_new(model, c"mean".as_ptr(), 2);
            assert!(!embedder.is_null(), "{}", last_error());
            let texts = [
                c"Once upon a time there was a little girl.",
                c"The dog ran to the big red ball.",
                c"One day the sun was hot, and Tim went to the park with his mom.",
            ]
            .map(CStr::as_ptr);
            let width = smallm_embed(embedder, texts[0], null_mut(), 0);
            assert!(width > 0, "{}", last_error());
            let width = width as usize;
            let mut alone = vec![0.0f32; 3 * width];
            for (&text, out) in texts.iter().zip(alone.chunks_exact_mut(width)) {
                let made = smallm_embed(embedder, text, out.as_mut_ptr(), width);
                assert_eq!(made as usize, width);
                let length: f32 = out.iter().map(|value| value * value).sum();
                assert!((length - 1.0).abs() < 1e-3);
            }
            assert_ne!(alone[..width], alone[width..2 * width]);

            // All of them in one call. Nothing is written without room for all.
            let mut all = vec![7.0f32; 3 * width];
            let out = all.as_mut_ptr();
            let made = smallm_embed_many(embedder, texts.as_ptr(), 3, out, 3 * width - 1);
            assert_eq!(made as usize, width);
            assert!(all.iter().all(|&value| value == 7.0));
            let made = smallm_embed_many(embedder, texts.as_ptr(), 3, all.as_mut_ptr(), 3 * width);
            assert_eq!(made as usize, width);
            let apart = all.iter().zip(&alone).map(|(a, b)| (a - b).abs());
            assert!(apart.fold(0.0, f32::max) < 1e-4);
            assert_eq!(smallm_embed_many(embedder, null(), 0, null_mut(), 0), 0);
            let holes = [texts[0], null()];
            let status = smallm_embed_many(embedder, holes.as_ptr(), 2, null_mut(), 0);
            assert_eq!(status, Status::Invalid as i32);

            // It does not rank, and vectors of every token are for one text at a time.
            let mut scores = [0.0f32; 3];
            let out = scores.as_mut_ptr();
            let status = smallm_rerank_many(embedder, texts[0], texts.as_ptr(), 3, out);
            assert_eq!(status, Status::Invalid as i32);
            assert!(last_error().contains("reranking"), "{}", last_error());
            smallm_embedder_free(embedder);
            let embedder = smallm_embedder_new(model, c"none".as_ptr(), 2);
            let made = smallm_embed(embedder, texts[0], null_mut(), 0) as usize;
            assert!(made > width);
            assert_eq!(made % width, 0);
            let status = smallm_embed_many(embedder, texts.as_ptr(), 3, null_mut(), 0);
            assert_eq!(status, Status::Invalid as i32);
            smallm_embedder_free(embedder);
            smallm_model_free(model);
        }
    }

    #[test]
    fn a_chat_runs_through_the_api() {
        let Some(path) = test_model("SmolLM2-135M-Instruct-Q4_K_M") else {
            return;
        };
        // SAFETY: as in the test above.
        unsafe {
            let model = smallm_model_load(path.as_ptr());
            assert!(!model.is_null(), "{}", last_error());
            assert!(smallm_model_has_chat_format(model));
            let session = smallm_session_new(model, null());
            assert!(!session.is_null(), "{}", last_error());
            let mut options = smallm_generate_default_params();
            options.max_tokens = 16;
            options.sampler.temperature = 0.0;

            let roles = [c"system".as_ptr(), c"user".as_ptr()];
            let contents = [
                c"You are a helpful assistant.".as_ptr(),
                c"Name one color.".as_ptr(),
            ];
            let mut answer = String::new();
            let mut stats = SmallmStats::default();
            let user = (&raw mut answer).cast::<c_void>();
            let status = smallm_chat(
                session,
                roles.as_ptr(),
                contents.as_ptr(),
                2,
                &options,
                Some(collect),
                user,
                &mut stats,
            );
            assert_eq!(status, 0, "{}", last_error());
            assert!(!answer.trim().is_empty());
            assert!(stats.generated_tokens > 0 && stats.prompt_tokens > 10);

            // As a request, with a schema for the answer.
            let request =
                c"{\"messages\": [{\"role\": \"user\", \"content\": \"Name one color.\"}], \
                \"json_schema\": {\"enum\": [\"red\", \"blue\"]}, \"temperature\": 0}";
            let mut answer = String::new();
            let user = (&raw mut answer).cast::<c_void>();
            let status = smallm_request(
                session,
                request.as_ptr(),
                Some(collect_pieces),
                user,
                &mut stats,
            );
            assert_eq!(status, 0, "{}", last_error());
            assert!(
                ["\"red\"", "\"blue\""].contains(&answer.as_str()),
                "{answer}"
            );
            // A tool that has to be called, whose call comes as JSON.
            let request = c"{\"messages\": [{\"role\": \"user\", \"content\": \"Weather in Oslo?\"}], \
                \"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"weather\", \
                \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"enum\": [\"Oslo\"]}}, \
                \"required\": [\"city\"]}}}], \"tool_choice\": \"required\", \"max_tokens\": 80}";
            let mut answer = String::new();
            let user = (&raw mut answer).cast::<c_void>();
            let collect = Some(collect_pieces as _);
            let status = smallm_request(session, request.as_ptr(), collect, user, &mut stats);
            assert_eq!(status, 0, "{}", last_error());
            assert!(answer.contains("[2][{"), "{answer}");
            assert!(answer.contains("Oslo"), "{answer}");
            for bad in [c"{", c"{\"messages\": []}", c"{\"prompt\": 3}"] {
                let status = smallm_request(session, bad.as_ptr(), None, null_mut(), null_mut());
                assert_eq!(status, Status::Invalid as i32);
            }

            // An unknown role is refused with its position.
            let bad_roles = [c"narrator".as_ptr()];
            let status = smallm_chat(
                session,
                bad_roles.as_ptr(),
                contents.as_ptr(),
                1,
                &options,
                None,
                null_mut(),
                null_mut(),
            );
            assert_eq!(status, Status::Invalid as i32);
            assert!(last_error().contains("narrator"), "{}", last_error());
            smallm_session_free(session);
            smallm_model_free(model);
        }
    }
}
