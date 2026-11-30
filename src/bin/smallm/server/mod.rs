//! The HTTP server behind `smallm serve`.
//!
//! | File          | Role                                              |
//! |---------------|---------------------------------------------------|
//! | `http.rs`     | Reads requests and writes responses.              |
//! | `api.rs`      | The OpenAI-compatible endpoints.                  |
//! | `request.rs`  | Reads what a completion request asks for.         |
//! | `response.rs` | Builds the responses to one.                      |

pub mod api;
pub mod http;
mod request;
mod response;
