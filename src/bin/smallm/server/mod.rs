//! The HTTP server behind `smallm serve`.
//!
//! | File          | Role                                              |
//! |---------------|---------------------------------------------------|
//! | `http.rs`     | Reads requests and writes responses.              |
//! | `api.rs`      | The OpenAI-compatible endpoints.                  |
//! | `request.rs`  | Reads what a completion request asks for.         |
//! | `response.rs` | Builds the responses to one.                      |
//! | `pool.rs`     | The contexts, and which request gets which.       |
//! | `slots.rs`    | Shows, saves and loads the contexts.              |

pub mod api;
pub mod http;
pub mod pool;
mod request;
mod response;
mod slots;
