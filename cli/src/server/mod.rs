//! The HTTP server behind `smallm serve`.
//!
//! | File          | Role                                              |
//! |---------------|---------------------------------------------------|
//! | `http.rs`     | Reads requests and writes responses.              |
//! | `hub.rs`      | The models, loaded when a request wants them.     |
//! | `api.rs`      | The OpenAI-compatible endpoints of a model.       |
//! | `responses.rs` | OpenAI's Responses API.                          |
//! | `native.rs`   | llama.cpp's own API: completions, infill.         |
//! | `anthropic.rs` | Anthropic's Messages API.                        |
//! | `ollama.rs`   | Ollama's API.                                     |
//! | `speech.rs`   | Says texts: `/v1/audio/speech` and `/tts`.        |
//! | `audio.rs`    | Writes down sounds, and hears those of chats.     |
//! | `form.rs`     | Reads forms, which files come in.                 |
//! | `response.rs` | Builds the responses to one.                      |
//! | `pool.rs`     | The contexts, and which request gets which.       |
//! | `slots.rs`    | Shows, saves and loads the contexts.              |
//! | `adapters.rs` | Shows and sets how strong LoRA adapters are.      |
//! | `realtime/`   | Conversations over a WebSocket: `/v1/realtime`.   |
//! | `websocket.rs` | WebSockets, which those come over.               |

mod adapters;
mod anthropic;
pub mod api;
pub mod audio;
mod form;
pub mod http;
pub mod hub;
mod native;
mod ollama;
pub mod pool;
pub mod realtime;
mod response;
mod responses;
mod slots;
pub mod speech;
#[cfg(test)]
mod testing;
mod websocket;
