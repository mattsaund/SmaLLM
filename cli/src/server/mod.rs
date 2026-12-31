//! The HTTP server behind `smallm serve`.
//!
//! | File          | Role                                              |
//! |---------------|---------------------------------------------------|
//! | `http.rs`     | Reads requests and writes responses.              |
//! | `hub.rs`      | The models, loaded when a request wants them.     |
//! | `idle.rs`     | How long one stays loaded that nobody uses.       |
//! | `room.rs`     | Unloads some when the memory has no room for another. |
//! | `about.rs`    | What lists tell of a model.                       |
//! | `api.rs`      | The OpenAI-compatible endpoints of a model.       |
//! | `responses.rs` | OpenAI's Responses API.                          |
//! | `native.rs`   | llama.cpp's own API: completions, infill.         |
//! | `anthropic.rs` | Anthropic's Messages API.                        |
//! | `ollama.rs`   | Ollama's API.                                     |
//! | `library.rs`  | The part of it that downloads and deletes models. |
//! | `create.rs`   | The part of it that makes models of others or of files. |
//! | `router.rs`   | llama.cpp's way to load, unload, download and delete them. |
//! | `speech.rs`   | Says texts: `/v1/audio/speech` and `/tts`.        |
//! | `audio.rs`    | Writes down sounds, and hears those of chats.     |
//! | `form.rs`     | Reads forms, which files come in.                 |
//! | `response.rs` | Builds the responses to one.                      |
//! | `pool.rs`     | The contexts, and which request gets which.       |
//! | `slots.rs`    | Shows, saves and loads the contexts.              |
//! | `adapters.rs` | Shows and sets how strong LoRA adapters are.      |
//! | `realtime/`   | Conversations over a WebSocket: `/v1/realtime`.   |
//! | `websocket.rs` | WebSockets, which those come over.               |

mod about;
mod adapters;
mod anthropic;
pub mod api;
pub mod audio;
pub mod create;
mod form;
pub mod http;
pub mod hub;
pub mod idle;
mod library;
mod native;
mod ollama;
pub mod pool;
pub mod realtime;
mod response;
mod responses;
pub mod room;
mod router;
mod slots;
pub mod speech;
#[cfg(test)]
pub(crate) mod testing;
mod websocket;
