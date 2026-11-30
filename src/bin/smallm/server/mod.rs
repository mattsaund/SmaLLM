//! The HTTP server behind `smallm serve`.
//!
//! | File          | Role                                              |
//! |---------------|---------------------------------------------------|
//! | `http.rs`     | Reads requests and writes responses.              |
//! | `hub.rs`      | The models, loaded when a request wants them.     |
//! | `api.rs`      | The OpenAI-compatible endpoints of a model.       |
//! | `response.rs` | Builds the responses to one.                      |
//! | `pool.rs`     | The contexts, and which request gets which.       |
//! | `slots.rs`    | Shows, saves and loads the contexts.              |

pub mod api;
pub mod http;
pub mod hub;
pub mod pool;
mod response;
mod slots;
