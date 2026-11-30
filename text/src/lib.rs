//! The parts of SmaLLM that work on text. The engine, the crate `smallm`,
//! has them as modules of its own.
//!
//! Nothing here runs often enough for its speed to matter, next to a model
//! that takes milliseconds for a token. So this crate is compiled for size,
//! which makes it about half as large.
//!
//! | Module      | Role                                                     |
//! |-------------|----------------------------------------------------------|
//! | [`error`]   | The error type.                                          |
//! | [`json`]    | Reads and writes JSON.                                   |
//! | [`grammar`] | Output that follows a grammar or a JSON schema.          |
//! | [`jinja`]   | Runs the chat templates that model files carry.          |
//! | [`chat`]    | Formats a conversation the way a model was trained on.   |

pub mod chat;
pub mod error;
pub mod grammar;
pub mod jinja;
pub mod json;
