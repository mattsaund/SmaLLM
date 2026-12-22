//! The prompt of a text to speak, as the model's "tts" template writes it.
//!
//! Some speech models carry a template beside their chat template,
//! `tokenizer.chat_template.tts`, which llama.cpp renders before the model
//! speaks (`common_chat_get_tts_prompt` in `common/chat.cpp`). It spells out
//! numbers and symbols, turns English into phonemes and writes the prompt
//! the model reads. Kokoro's and tiny-voca's find the sounds of words in
//! dictionaries that the file holds, and tiny-voca's asks a letter-to-sound
//! model in the mmproj file about the words that are not there.
//!
//! A dictionary is two arrays of strings under `tokenizer.tts_dict.<name>`,
//! keys sorted by their bytes and a JSON document for each, and
//! `tokenizer.tts_dicts` names them. They stay in the file's mapping. The
//! first look into one finds where each of its strings starts, four bytes
//! a string, and a key is then found by halving.

use std::sync::{Arc, OnceLock};

use crate::error::{Error, Result};
use crate::gguf::{Gguf, Mapping, ValueType};
use crate::jinja::{Lexicon, Template, Text, Value};

/// The style and the words of a `song`, by the headings that its text has on
/// lines of their own: `[Tags]`, which it starts with, and `[Lyrics]`. YuE2
/// and MiniMax Music 3 share this form. Either part may be empty.
pub(super) fn song_parts(song: &str) -> Result<(&str, &str)> {
    let parts = song.strip_prefix("[Tags]\n").and_then(|rest| {
        // Without a style, the second heading is on the next line.
        let words = rest.strip_prefix("[Lyrics]\n").map(|words| ("", words));
        words
            .or_else(|| rest.split_once("\n[Lyrics]\n"))
            .or_else(|| Some((rest.strip_suffix("\n[Lyrics]")?, "")))
    });
    parts.ok_or_else(|| {
        Error::invalid(
            "a song has a line [Tags], its style on the next, a line [Lyrics], and the words \
             after it",
        )
    })
}

/// A letter-to-sound model: the phonemes of a word, with spaces between,
/// or none.
pub type Sounds<'a> = &'a dyn Fn(&str) -> Option<String>;

/// A model's "tts" template and its dictionaries.
pub struct TtsTemplate {
    template: Template,
    dictionaries: Vec<Dictionary>,
    /// The file the dictionaries are in.
    file: Option<Arc<Mapping>>,
    /// The texts of the model's first and last tokens, which the template
    /// sees as `bos_token` and `eos_token`.
    bos: String,
    eos: String,
}

/// One dictionary of the file.
struct Dictionary {
    name: String,
    /// Where the payloads of the arrays of keys and values start in the
    /// file, and how many strings each holds.
    keys: usize,
    values: usize,
    count: usize,
    /// Where each string starts, from the start of its payload: the keys,
    /// then the values. Found at the first look.
    starts: OnceLock<Vec<u32>>,
}

impl TtsTemplate {
    /// The template of the model in `file`, or `None` when it has none. A
    /// template that does not parse is an error. Dictionaries without a
    /// value for each key are left out, as llama.cpp leaves them out.
    pub fn of(file: &Gguf, bos: &str, eos: &str) -> Result<Option<TtsTemplate>> {
        let Some(source) = file.get_str("tokenizer.chat_template.tts") else {
            return Ok(None);
        };
        let mut template = TtsTemplate::parse(source, bos, eos)?;
        let dictionaries = &mut template.dictionaries;
        let names = file.get_array("tokenizer.tts_dicts");
        for name in names.iter().flat_map(|names| names.strings()) {
            let name = String::from_utf8_lossy(name).into_owned();
            let array = |part: &str| {
                let array = file.get_array(&format!("tokenizer.tts_dict.{name}.{part}"))?;
                (array.elem_type() == ValueType::String).then_some(array)
            };
            let (Some(keys), Some(values)) = (array("keys"), array("values")) else {
                continue;
            };
            if keys.len() != values.len() || keys.raw().len() > u32::MAX as usize {
                continue;
            }
            if values.raw().len() > u32::MAX as usize {
                continue;
            }
            dictionaries.push(Dictionary {
                name,
                keys: keys.file_offset(),
                values: values.file_offset(),
                count: keys.len(),
                starts: OnceLock::new(),
            });
        }
        template.file = Some(Arc::clone(file.mapping()));
        Ok(Some(template))
    }

    /// A template of its own, without dictionaries.
    pub fn parse(source: &str, bos: &str, eos: &str) -> Result<TtsTemplate> {
        Ok(TtsTemplate {
            template: Template::parse(source)?,
            dictionaries: Vec::new(),
            file: None,
            bos: bos.to_string(),
            eos: eos.to_string(),
        })
    }

    /// The prompt for `text`, in `language` and `voice` (either may be
    /// empty), as llama.cpp renders it: the text as the content of a
    /// message of the user. `sounds` is the letter-to-sound model that
    /// `tts_g2p` asks, if there is one. The text counts as from outside.
    pub fn render(
        &self,
        text: &str,
        language: &str,
        voice: &str,
        sounds: Option<Sounds<'_>>,
    ) -> Result<Text> {
        let message = Value::dict(vec![
            ("role", Value::own("user")),
            ("content", Value::outside(text)),
        ]);
        let variables = vec![
            ("messages", Value::list(vec![message])),
            ("language", Value::outside(language)),
            ("voice", Value::outside(voice)),
            ("bos_token", Value::own(self.bos.as_str())),
            ("eos_token", Value::own(self.eos.as_str())),
        ];
        let lexicon = FileLexicon {
            file: self.file.as_ref().map_or(&[][..], |file| file.as_slice()),
            dictionaries: &self.dictionaries,
            sounds,
        };
        self.template.render_speech(variables, &lexicon)
    }
}

/// The dictionaries of a file, and a letter-to-sound model.
struct FileLexicon<'a> {
    file: &'a [u8],
    dictionaries: &'a [Dictionary],
    sounds: Option<Sounds<'a>>,
}

impl Lexicon for FileLexicon<'_> {
    fn entry(&self, name: &str, key: &str) -> std::result::Result<Option<&str>, String> {
        let Some(dictionary) = self.dictionaries.iter().find(|known| known.name == name) else {
            return Err(format!("tts_dict: unknown dictionary '{name}'"));
        };
        let value = dictionary.find(self.file, key.as_bytes());
        match value.map(std::str::from_utf8) {
            None => Ok(None),
            Some(Ok(value)) => Ok(Some(value)),
            Some(Err(_)) => Err(format!(
                "tts_dict: the value of '{key}' in '{name}' is no UTF-8"
            )),
        }
    }

    fn sounds(&self, word: &str) -> Option<String> {
        self.sounds.and_then(|sounds| sounds(word))
    }
}

impl Dictionary {
    /// The value of `key`, found as C++'s `std::lower_bound` finds it, so
    /// that keys out of order miss as they miss in llama.cpp.
    fn find<'a>(&self, file: &'a [u8], key: &[u8]) -> Option<&'a [u8]> {
        let starts = self.starts.get_or_init(|| self.index(file));
        let (keys, values) = starts.split_at(self.count);
        let (mut first, mut count) = (0, self.count);
        while count > 0 {
            let step = count / 2;
            if string_at(file, self.keys, keys[first + step]) < key {
                first += step + 1;
                count -= step + 1;
            } else {
                count = step;
            }
        }
        let found = first < self.count && string_at(file, self.keys, keys[first]) == key;
        found.then(|| string_at(file, self.values, values[first]))
    }

    /// Where each key and each value starts in its payload. The file's
    /// arrays were walked when it was opened, so every length is in bounds.
    fn index(&self, file: &[u8]) -> Vec<u32> {
        let mut starts = Vec::with_capacity(2 * self.count);
        for payload in [self.keys, self.values] {
            let mut at = 0usize;
            for _ in 0..self.count {
                starts.push(at as u32);
                let length = string_length(file, payload + at);
                at += 8 + length;
            }
        }
        starts
    }
}

/// The length of the string whose length is at `at`.
fn string_length(file: &[u8], at: usize) -> usize {
    let bytes: [u8; 8] = file[at..at + 8].try_into().unwrap_or([0; 8]);
    u64::from_le_bytes(bytes) as usize
}

/// The string at `start` of the payload at `payload`.
fn string_at(file: &[u8], payload: usize, start: u32) -> &[u8] {
    let at = payload + start as usize;
    let length = string_length(file, at);
    &file[at + 8..at + 8 + length]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::testing::Builder;

    /// A file with a template that looks words up, and a dictionary.
    fn file(template: &str, keys: &[&[u8]], values: &[&[u8]]) -> Gguf {
        let mut builder = Builder::new();
        builder.string("general.architecture", "kokoro");
        builder.string("tokenizer.chat_template.tts", template);
        builder.strings("tokenizer.tts_dicts", &[b"lex", b"broken"]);
        builder.strings("tokenizer.tts_dict.lex.keys", keys);
        builder.strings("tokenizer.tts_dict.lex.values", values);
        builder.strings("tokenizer.tts_dict.broken.keys", &[b"a"]);
        Gguf::from_bytes(builder.build()).unwrap()
    }

    #[test]
    fn songs_have_a_style_and_words() {
        let song = "[Tags]\npop,\n90 BPM\n[Lyrics]\n[verse]\nLa\n[Lyrics]\nla";
        let words = "[verse]\nLa\n[Lyrics]\nla";
        assert_eq!(song_parts(song).unwrap(), ("pop,\n90 BPM", words));
        for (song, parts) in [
            ("[Tags]\npiano\n[Lyrics]", ("piano", "")),
            ("[Tags]\npiano\n[Lyrics]\n", ("piano", "")),
            ("[Tags]\n[Lyrics]\nLa", ("", "La")),
            ("[Tags]\n\n[Lyrics]\nLa", ("", "La")),
        ] {
            assert_eq!(song_parts(song).unwrap(), parts, "{song:?}");
        }
        for wrong in [
            "",
            "Hello there.",
            "[Tags]\npop",
            "[Tags] pop\n[Lyrics]\nLa",
            "[Tags]\npop [Lyrics]\nLa",
            "[Tags]\npop\n[Lyrics] La",
            "[Lyrics]\nLa\n[Tags]\npop",
        ] {
            assert!(song_parts(wrong).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn templates_find_words_in_dictionaries() {
        let template = "{%- for w in messages[0].content.split(' ') -%}\
            {{ tts_dict('lex', w) if tts_dict('lex', w) is not none else '?' }}|\
            {%- endfor -%}{{ voice }}";
        let keys: [&[u8]; 4] = [b"", b"Zed", b"hello", "\u{e9}t\u{e9}".as_bytes()];
        let values: [&[u8]; 4] = [b"\"empty\"", b"\"z3d\"", b"{\"a\":1}", b"\"ete\""];
        let file = file(template, &keys, &values);
        let tts = TtsTemplate::of(&file, "", "").unwrap().unwrap();
        let out = tts.render("hello Zed été nope zed", "", "v", None);
        assert_eq!(out.unwrap().as_str(), "{'a': 1}|z3d|ete|?|?|v");
        // A dictionary without values is left out.
        let file = super::tests::file("{{ tts_dict('broken', 'a') }}", &keys, &values);
        let tts = TtsTemplate::of(&file, "", "").unwrap().unwrap();
        let error = tts.render("a", "", "", None).unwrap_err().to_string();
        assert!(error.contains("unknown dictionary 'broken'"), "{error}");
    }

    #[test]
    fn keys_out_of_order_miss_as_in_llama_cpp() {
        let template = "{{ tts_dict('lex', messages[0].content) }}";
        let keys: [&[u8]; 3] = [b"c", b"a", b"b"];
        let values: [&[u8]; 3] = [b"1", b"2", b"3"];
        let file = file(template, &keys, &values);
        let tts = TtsTemplate::of(&file, "", "").unwrap().unwrap();
        let render = |key: &str| tts.render(key, "", "", None).unwrap();
        // std::lower_bound halves to "a" and goes right: "c" is missed.
        assert_eq!(render("b").as_str(), "3");
        assert_eq!(render("c").as_str(), "None");
    }

    #[test]
    fn the_letter_to_sound_model_answers_for_unknown_words() {
        let template = "{{ tts_g2p(messages[0].content) }}|{{ tts_g2p('') is none }}";
        let file = file(template, &[], &[]);
        let tts = TtsTemplate::of(&file, "", "").unwrap().unwrap();
        let sounds = |word: &str| (!word.is_empty()).then(|| format!("S {word}"));
        let out = tts.render("cat", "", "", Some(&sounds)).unwrap();
        assert_eq!(out.as_str(), "S cat|True");
        let out = tts.render("cat", "", "", None).unwrap();
        assert_eq!(out.as_str(), "None|True");
    }
}
