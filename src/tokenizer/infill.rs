//! Filling a gap in code.
//!
//! Models of code are trained on files that a stretch was cut out of. They
//! read what is before the gap, what is after it, and then write what was in
//! it, and each of the three comes behind a token of its own. A model that
//! was trained on whole repositories reads other files before that, each
//! behind a token and its name.
//!
//! [`Tokenizer::infill`] says which tokens those are, and [`Gap::prompt`]
//! writes the prompt the way llama.cpp's server does.

use super::{Tokenizer, attr};
use crate::error::{Error, Result};
use crate::gguf::Gguf;

/// The tokens that mark a gap and what is around it. A model that does not
/// have the first three fills no gaps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InfillTokens {
    /// Before the text ahead of the gap.
    pub prefix: Option<u32>,
    /// Before the text behind it.
    pub suffix: Option<u32>,
    /// Before what fills it.
    pub middle: Option<u32>,
    /// What filled up batches in training. It ends an answer, as the two
    /// after it do.
    pub pad: Option<u32>,
    /// Before the name of a repository.
    pub repository: Option<u32>,
    /// Before the name of a file.
    pub file: Option<u32>,
}

/// The keys that a file has for one of the tokens, the newer one first, and
/// how vocabularies spell it when there is no key.
struct Spelling {
    keys: &'static [&'static str],
    texts: &'static [&'static str],
}

/// In the order of [`InfillTokens`], as llama.cpp knows them.
const SPELLINGS: [Spelling; 6] = [
    Spelling {
        keys: &["fim_pre_token_id", "prefix_token_id"],
        texts: &[
            "<|fim_prefix|>",
            "<fim-prefix>",
            "<fim_prefix>",
            "<\u{ff5c}fim\u{2581}begin\u{ff5c}>",
            "<PRE>",
            "\u{2581}<PRE>",
            "<|code_prefix|>",
            "<|prefix|>",
            "<|plamo:fim_prefix|>",
        ],
    },
    Spelling {
        keys: &["fim_suf_token_id", "suffix_token_id"],
        texts: &[
            "<|fim_suffix|>",
            "<fim-suffix>",
            "<fim_suffix>",
            "<\u{ff5c}fim\u{2581}hole\u{ff5c}>",
            "<SUF>",
            "\u{2581}<SUF>",
            "<|code_suffix|>",
            "<|suffix|>",
            "<|plamo:fim_suffix|>",
        ],
    },
    Spelling {
        keys: &["fim_mid_token_id", "middle_token_id"],
        texts: &[
            "<|fim_middle|>",
            "<fim-middle>",
            "<fim_middle>",
            "<\u{ff5c}fim\u{2581}end\u{ff5c}>",
            "<MID>",
            "\u{2581}<MID>",
            "<|code_middle|>",
            "<|middle|>",
            "<|plamo:fim_middle|>",
        ],
    },
    Spelling {
        keys: &["fim_pad_token_id"],
        texts: &["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"],
    },
    Spelling {
        keys: &["fim_rep_token_id"],
        texts: &[
            "<|fim_repo|>",
            "<|repo_name|>",
            "<fim-repo>",
            "<REPO>",
            "<reponame>",
        ],
    },
    Spelling {
        keys: &["fim_sep_token_id"],
        texts: &["<|file_sep|>", "<|plamo:file_separator|>"],
    },
];

impl InfillTokens {
    /// Finds the tokens of a model whose vocabulary is read. Those that are
    /// known by their text alone are control tokens from here on, whatever
    /// the file says of them.
    pub(super) fn find(file: &Gguf, tokenizer: &mut Tokenizer) -> InfillTokens {
        let count = tokenizer.n_tokens();
        let [prefix, suffix, middle, pad, repository, other] = SPELLINGS.map(|spelling| {
            let named = spelling.keys.iter().find_map(|key| {
                let id = file.get_u64(&format!("tokenizer.ggml.{key}"))?;
                u32::try_from(id).ok().filter(|&id| (id as usize) < count)
            });
            named.or_else(|| {
                let mut texts = spelling.texts.iter();
                let id = texts.find_map(|text| tokenizer.find(text.as_bytes()))?;
                tokenizer.attrs[id as usize] |= attr::CONTROL;
                Some(id)
            })
        });
        InfillTokens {
            prefix,
            suffix,
            middle,
            pad,
            repository,
            file: other,
        }
    }

    /// Whether the model can fill gaps with them.
    pub fn fill_gaps(&self) -> bool {
        self.prefix.is_some() && self.suffix.is_some() && self.middle.is_some()
    }

    /// Those that end an answer: a model that is done with a gap goes on to
    /// the next thing it saw in training.
    pub(super) fn ends(&self) -> impl Iterator<Item = u32> {
        [self.pad, self.repository, self.file].into_iter().flatten()
    }
}

/// The tokens around a gap that a prompt has at most, three quarters of them
/// ahead of it. It is the size of a batch of llama.cpp's.
const AROUND: usize = 2048;

/// A gap in a text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Gap {
    pub before: String,
    pub after: String,
    /// The start of what fills it, when that is known.
    pub begun: String,
    /// Other texts that may help, each after the name of its file.
    pub others: Vec<(String, String)>,
    /// Whether the model reads what is after the gap first.
    pub suffix_first: bool,
}

impl Gap {
    /// The prompt that has a model fill the gap, for a context of `n_ctx`
    /// tokens. What is far from the gap is left out when it does not fit,
    /// and so are the first of the other texts. A quarter of the context
    /// stays free for the answer.
    pub fn prompt(&self, tokenizer: &Tokenizer, n_ctx: usize) -> Result<Vec<u32>> {
        let marks = tokenizer.infill();
        let (Some(prefix), Some(suffix), Some(middle)) = (marks.prefix, marks.suffix, marks.middle)
        else {
            return Err(Error::unsupported(
                "filling gaps with this model: it has no tokens for what is before a gap, after \
                 it and in it",
            ));
        };
        let encode = |text: &str| tokenizer.encode(text, false, false);
        let begun = tokenizer.encode(&self.begun, false, true);
        let around = AROUND.min(n_ctx / 2);
        let before = encode(&self.before);
        let before = &before[before.len().saturating_sub(around / 4 * 3)..];
        let after = encode(&self.after);
        let after = &after[..after
            .len()
            .min((around / 4).saturating_sub(2 + begun.len()))];

        // The files, as Qwen2.5-Coder's report has them. The gap is in the
        // last one.
        let mut others = Vec::new();
        if let Some(repository) = marks.repository {
            others.push(repository);
            others.extend(encode("myproject\n"));
        }
        for (name, text) in &self.others {
            match marks.file {
                Some(file) => {
                    others.push(file);
                    others.extend(encode(&format!("{name}\n")));
                }
                None => others.extend(encode("\n\n--- snippet ---\n\n")),
            }
            others.extend(encode(text));
        }
        if let Some(file) = marks.file {
            others.push(file);
            others.extend(encode("filename\n"));
        }
        let room = n_ctx.saturating_sub(around + n_ctx / 4);
        let mut prompt = others.split_off(others.len().saturating_sub(room));

        prompt.extend(tokenizer.bos().filter(|_| tokenizer.adds_bos()));
        let mut halves = [
            [&[prefix], before, &begun].concat(),
            [&[suffix], after].concat(),
        ];
        if self.suffix_first {
            halves.reverse();
        }
        prompt.extend(halves.concat());
        prompt.push(middle);
        Ok(prompt)
    }
}
