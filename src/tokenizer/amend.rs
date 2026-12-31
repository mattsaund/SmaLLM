//! What GGUF files leave out of a vocabulary.
//!
//! The tokenizers of some models do more than such a file can say, or than llama.cpp's
//! converter writes down. A model reads best what it was trained on, so the rest is filled
//! in here. Each vocabulary is known by a token that no other has.
//!
//! The numbers are the logarithms of how probable a few chats are to the model, without
//! what is filled in and with it.

use super::{Tokenizer, attr};
use crate::error::Result;

/// Marks that take the white space next to them away.
struct Takers {
    /// The token that only these vocabularies have.
    known_by: &'static str,
    /// The marks, or none where it is all of them.
    marks: &'static [&'static str],
    /// The sides on which they do.
    sides: u8,
}

const TAKERS: [Takers; 3] = [
    // Phi-3 and Phi-3.5: -1960 and -792. The chat format has a line end after each mark, and
    // the model has never seen one there.
    Takers {
        known_by: "<|placeholder6|>",
        marks: &[
            "</s>",
            "<|user|>",
            "<|assistant|>",
            "<|system|>",
            "<|end|>",
            "<|placeholder1|>",
            "<|placeholder2|>",
            "<|placeholder3|>",
            "<|placeholder4|>",
            "<|placeholder5|>",
            "<|placeholder6|>",
        ],
        sides: attr::TAKES_AFTER,
    },
    // Phi-4 mini. The chat format has no white space there, but a message may begin with it.
    Takers {
        known_by: "<|tag|>",
        marks: &[
            "<|user|>",
            "<|assistant|>",
            "<|system|>",
            "<|end|>",
            "<|tool|>",
            "<|/tool|>",
            "<|tool_call|>",
            "<|/tool_call|>",
            "<|tool_response|>",
            "<|tag|>",
        ],
        sides: attr::TAKES_AFTER,
    },
    // Phi-4, likewise on both sides.
    Takers {
        known_by: "<|dummy_85|>",
        marks: &[],
        sides: attr::TAKES_BEFORE | attr::TAKES_AFTER,
    },
];

/// Fills in what the file of `tokenizer` leaves out.
pub(super) fn amend(tokenizer: &mut Tokenizer) -> Result<()> {
    for takers in &TAKERS {
        if tokenizer.find(takers.known_by.as_bytes()).is_none() {
            continue;
        }
        let ids: Vec<u32> = match takers.marks {
            [] => (0..tokenizer.n_tokens() as u32).collect(),
            marks => marks
                .iter()
                .filter_map(|mark| tokenizer.find(mark.as_bytes()))
                .collect(),
        };
        for id in ids {
            let flags = &mut tokenizer.attrs[id as usize];
            if *flags & attr::SPECIAL != 0 {
                *flags |= takers.sides;
            }
        }
    }
    // Granite 3's chat models: -361 and -312 for lists with numbers. The base models part
    // each digit from what is before it first, and so do these with llama.cpp. Their own
    // tokenizer does not.
    if tokenizer.pre_name == "refact" && tokenizer.find(b"<|start_of_role|>").is_some() {
        tokenizer.split_like("gpt-2")?;
    }
    Ok(())
}
