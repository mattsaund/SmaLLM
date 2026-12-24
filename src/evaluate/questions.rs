//! Questions with several answers, of which a model takes one.
//!
//! The model is not asked anything. Each answer is put after its question, and
//! the one whose tokens it finds the likeliest, on average, is the one it takes.
//! So models that never learned to follow instructions can be measured as well.
//!
//! Three kinds of files are read, all of them as llama.cpp has them:
//!
//! * HellaSwag, as text with six lines for a question: how a story begins, the
//!   number of the ending that is right, and four endings.
//! * WinoGrande, as CSV: a number, a sentence with a gap `_`, two words for it,
//!   and which of them is right, 1 or 2. What is scored is the rest of the
//!   sentence after the gap, which is the same for both.
//! * Multiple choice, in llama.cpp's binary form, which there is of MMLU, ARC
//!   and TruthfulQA. Lines of JSON do as well, for questions of one's own:
//!   `{"question": "...", "choices": ["...", "..."], "answer": 0}`.

use std::ops::Range;

use crate::error::{Error, Result};
use crate::json::Json;
use crate::media::synth::{Mt19937, below};
use crate::model::Session;
use crate::tokenizer::Tokenizer;

use super::Normalizer;

/// The files that questions come in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    HellaSwag,
    WinoGrande,
    MultipleChoice,
}

/// A question and its answers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Question {
    /// What stands before each answer, and after it.
    before: String,
    after: String,
    answers: Vec<String>,
    /// The answers that are right.
    right: Vec<bool>,
}

impl Kind {
    /// Reads the questions in `file`.
    pub fn read(self, file: &[u8]) -> Result<Vec<Question>> {
        let text = || {
            let text = std::str::from_utf8(file);
            text.map_err(|_| Error::format("the file of questions is no text"))
        };
        let questions = match self {
            Kind::HellaSwag => stories(text()?)?,
            Kind::WinoGrande => gaps(text()?)?,
            // Every binary file has a zero in its first bytes.
            Kind::MultipleChoice if file.iter().take(4).any(|&byte| byte == 0) => packed(file)?,
            Kind::MultipleChoice => lines(text()?)?,
        };
        if questions.is_empty() {
            return Err(Error::format("the file holds no questions"));
        }
        Ok(questions)
    }

    /// Takes `count` of `questions` at random, or all of them. They are those
    /// that llama.cpp takes, so that its results can be compared.
    pub fn pick(self, mut questions: Vec<Question>, count: usize) -> Vec<Question> {
        let mut rng = Mt19937::new(1);
        let count = count.min(questions.len());
        if self == Kind::HellaSwag {
            let one = |_| {
                let at = below(&mut rng, questions.len() as u32);
                questions.remove(at as usize)
            };
            return (0..count).map(one).collect();
        }
        if count == questions.len() {
            return questions;
        }
        let one = |_| {
            let part = rng.next_u32() as f32 * (1.0 / 4_294_967_296.0);
            let at = (part * questions.len() as f32) as usize;
            questions.swap_remove(at.min(questions.len() - 1))
        };
        (0..count).map(one).collect()
    }
}

/// HellaSwag's questions, of six lines each.
fn stories(text: &str) -> Result<Vec<Question>> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() % 6 != 0 {
        let message = "HellaSwag has six lines for each question, and the file has";
        return Err(Error::format(format!("{message} {}", lines.len())));
    }
    let question = |(index, lines): (usize, &[&str])| {
        let right = lines[1].trim().parse::<usize>().ok();
        let right = right.filter(|&right| right < 4).ok_or_else(|| {
            let line = index * 6 + 2;
            Error::format(format!("line {line} is no number of an ending, 0 to 3"))
        })?;
        Ok(Question {
            before: format!("{} ", lines[0]),
            after: String::new(),
            answers: lines[2..].iter().map(ToString::to_string).collect(),
            right: (0..4).map(|ending| ending == right).collect(),
        })
    };
    lines.chunks(6).enumerate().map(question).collect()
}

/// WinoGrande's questions, one in each line of a CSV file.
fn gaps(text: &str) -> Result<Vec<Question>> {
    let mut questions = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let fields = fields(line);
        let right = fields.get(4).map(|answer| answer.trim());
        let right = match right {
            Some("1") => 0,
            Some("2") => 1,
            // The names of the columns, and an empty line at the end.
            _ if index == 0 || line.trim().is_empty() => continue,
            _ => {
                let message = "is no number, sentence, two words and which is right";
                return Err(Error::format(format!("line {} {message}", index + 1)));
            }
        };
        let (before, after) = fields[1].split_once('_').ok_or_else(|| {
            let line = index + 1;
            Error::format(format!("the sentence in line {line} has no gap _"))
        })?;
        questions.push(Question {
            before: before.to_string(),
            after: after.to_string(),
            answers: fields[2..4].to_vec(),
            right: vec![right == 0, right == 1],
        });
    }
    Ok(questions)
}

/// The fields of a line of CSV. One in quotes may have commas in it, and quotes
/// that are written twice.
fn fields(line: &str) -> Vec<String> {
    let mut fields = vec![String::new()];
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        let field = fields.last_mut().expect("there is always one");
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                chars.next();
                field.push('"');
            }
            '"' if quoted || field.is_empty() => quoted = !quoted,
            ',' if !quoted => fields.push(String::new()),
            _ => field.push(c),
        }
    }
    fields
}

/// Questions in llama.cpp's binary form: how many there are, where each
/// starts, and the questions. Texts have their length before them.
fn packed(file: &[u8]) -> Result<Vec<Question>> {
    struct Cursor<'f>(&'f [u8]);
    impl<'f> Cursor<'f> {
        fn bytes(&mut self, count: usize) -> Result<&'f [u8]> {
            let ends = || Error::format("the file of questions ends too early");
            let (bytes, rest) = self.0.split_at_checked(count).ok_or_else(ends)?;
            self.0 = rest;
            Ok(bytes)
        }
        fn number(&mut self) -> Result<usize> {
            let bytes = self.bytes(4)?.try_into().unwrap_or_default();
            Ok(u32::from_le_bytes(bytes) as usize)
        }
        fn text(&mut self) -> Result<String> {
            let length = self.number()?;
            Ok(String::from_utf8_lossy(self.bytes(length)?).into_owned())
        }
        /// Answers, and which of them are right.
        fn answers(&mut self) -> Result<(Vec<String>, Vec<bool>)> {
            let count = self.number()?;
            let answers: Result<_> = (0..count).map(|_| self.text()).collect();
            let right: Result<_> = (0..count).map(|_| Ok(self.number()? == 1)).collect();
            Ok((answers?, right?))
        }
    }
    let mut cursor = Cursor(file);
    let count = cursor.number()?;
    cursor.bytes(count.saturating_mul(4))?;
    let one = |_| {
        let question = cursor.text()?;
        let (answers, right) = cursor.answers()?;
        // The same with several right answers, which llama.cpp leaves as well.
        cursor.answers()?;
        Question::with_answers(question, answers, right)
    };
    (0..count).map(one).collect()
}

/// Questions as lines of JSON.
fn lines(text: &str) -> Result<Vec<Question>> {
    let mut questions = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let read = |line: &str| {
            let line = Json::parse(line).ok()?;
            let question = line.get("question").and_then(Json::as_str)?;
            let choices = line.get("choices").and_then(Json::as_array)?;
            let choices = choices
                .iter()
                .map(|choice| choice.as_str().map(str::to_string));
            let choices: Vec<String> = choices.collect::<Option<_>>()?;
            let answer = line.get("answer").and_then(Json::as_usize)?;
            let right = (0..choices.len()).map(|choice| choice == answer).collect();
            Some((question.to_string(), choices, right))
        };
        let (question, choices, right) = read(line).ok_or_else(|| {
            let message = "has no \"question\", \"choices\" and \"answer\", the number of one";
            Error::format(format!("line {} {message}", index + 1))
        })?;
        questions.push(Question::with_answers(question, choices, right)?);
    }
    Ok(questions)
}

impl Question {
    fn with_answers(question: String, answers: Vec<String>, right: Vec<bool>) -> Result<Question> {
        if !right.contains(&true) || answers.iter().any(String::is_empty) {
            let message = "a question has no right answer, or an empty one";
            return Err(Error::format(format!("{message}: {question}")));
        }
        Ok(Question {
            before: format!("{question} "),
            after: String::new(),
            answers,
            right,
        })
    }

    /// How many answers it has.
    pub fn answers(&self) -> usize {
        self.answers.len()
    }

    /// Whether answer `index` is right.
    pub fn is_right(&self, index: usize) -> bool {
        self.right[index]
    }

    /// The tokens of the question with each of its answers.
    pub fn tokens(&self, tokenizer: &Tokenizer) -> Texts {
        let Question { before, after, .. } = self;
        let encode = |text: String| tokenizer.encode(&text, true, false);
        let texts = self.answers.iter();
        let texts = texts.map(|answer| encode(format!("{before}{answer}{after}")));
        let texts: Vec<Vec<u32>> = texts.collect();
        let shortest = texts.iter().map(Vec::len).min().unwrap_or(0);
        // The first token has nothing before it that could tell of it.
        let same = |&at: &usize| texts.iter().all(|text| text[at] == texts[0][at]);
        let common = (0..shortest).take_while(same).count();
        let common = common.min(shortest.saturating_sub(1));
        let whole = |text: &Vec<u32>| common.max(1).min(text.len())..text.len();
        let scored = if after.is_empty() {
            texts.iter().map(whole).collect()
        } else {
            // The two words for a gap are not as likely by themselves, so they
            // are left out, if more than a word is left to be scored. The mark
            // at the end of the sentence says nothing.
            let long = texts.iter().all(|text| text.len() - common > 3);
            let ends = texts.iter().zip(&self.answers).map(|(text, answer)| {
                let start = match long {
                    true => encode(format!("{before}{answer}")).len(),
                    false => common,
                };
                let start = start.max(1).min(text.len());
                start..text.len() - usize::from(text.len() - start > 1)
            });
            ends.collect()
        };
        Texts {
            tokens: texts,
            common,
            scored,
        }
    }
}

/// The texts of a question's answers.
#[derive(Debug, PartialEq, Eq)]
pub struct Texts {
    tokens: Vec<Vec<u32>>,
    /// How many tokens all of them begin with.
    common: usize,
    /// The tokens of each that are scored.
    scored: Vec<Range<usize>>,
}

impl Texts {
    /// How many tokens the longest has.
    pub fn longest(&self) -> usize {
        self.tokens.iter().map(Vec::len).max().unwrap_or(0)
    }

    /// How many tokens have to be read for all of them.
    pub fn count(&self) -> usize {
        let own = self.tokens.iter().map(|text| text.len() - self.common);
        self.common + own.sum::<usize>()
    }

    /// How likely the model finds the scored tokens of each text: the mean of
    /// the logarithms of their probabilities. What the texts begin with is read
    /// once.
    pub fn likelihoods(&self, session: &mut Session) -> Result<Vec<f64>> {
        let mut normalizer = Normalizer::default();
        let mut sums = vec![0.0; self.tokens.len()];
        session.clear();
        for (index, (text, scored)) in self.tokens.iter().zip(&self.scored).enumerate() {
            let start = if index == 0 { 0 } else { self.common };
            session.truncate(start);
            // The place before a token tells how likely it is. The first text
            // has that place for the first token of all others.
            let mut rows: Vec<usize> = (scored.start..scored.end).map(|at| at - 1).collect();
            if index == 0 && self.common > 0 && !rows.contains(&(self.common - 1)) {
                rows.push(self.common - 1);
                rows.sort_unstable();
            }
            let rows: Vec<usize> = rows
                .iter()
                .filter_map(|row| row.checked_sub(start))
                .collect();
            let end = scored.end.max(self.common + 1) - 1;
            if start == end {
                continue;
            }
            session.eval_some(&text[start..end], &rows, |row, logits| {
                let place = start + row + 1;
                let excess = normalizer.excess(logits);
                let mut add = |index: usize| {
                    if self.scored[index].contains(&place) {
                        let token = self.tokens[index][place];
                        sums[index] += f64::from(logits[token as usize] - excess);
                    }
                };
                add(index);
                if index == 0 && place == self.common {
                    (1..self.tokens.len()).for_each(add);
                }
            })?;
        }
        let means = sums.iter().zip(&self.scored).map(|(sum, scored)| {
            // One without a token to score is not likely at all.
            match scored.len() {
                0 => f64::NEG_INFINITY,
                count => sum / count as f64,
            }
        });
        Ok(means.collect())
    }
}

/// How many questions a model answered right.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tally {
    pub asked: usize,
    pub right: usize,
    /// How many answers there were to choose from, over all questions.
    pub answers: usize,
}

impl Tally {
    /// Adds a question, whose answers are as likely as `likelihoods` says.
    pub fn add(&mut self, question: &Question, likelihoods: &[f64]) {
        let mut best = 0;
        for (index, &likelihood) in likelihoods.iter().enumerate() {
            if likelihood > likelihoods[best] {
                best = index;
            }
        }
        self.asked += 1;
        self.right += usize::from(question.is_right(best));
        self.answers += question.answers();
    }

    /// The share that it answered right.
    pub fn share(&self) -> f64 {
        self.right as f64 / self.asked.max(1) as f64
    }

    /// The share that is right by chance.
    pub fn chance(&self) -> f64 {
        self.asked as f64 / self.answers.max(1) as f64
    }

    /// Between which shares the model's own lies with 95 percent certainty,
    /// since these were not all the questions there could be. It is Wilson's
    /// interval, which stays between 0 and 1.
    pub fn interval(&self) -> (f64, f64) {
        let (n, share) = (self.asked.max(1) as f64, self.share());
        let z = 1.959_963_984_54;
        let part = z * z / n;
        let middle = share + part / 2.0;
        let width = z * (share * (1.0 - share) / n + part / n / 4.0).sqrt();
        (
            (middle - width) / (1.0 + part),
            (middle + width) / (1.0 + part),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::model::{Model, SessionConfig};
    use crate::tensor::TensorType;
    use crate::testing::TinyModel;

    /// A tokenizer with a token for each letter, for spaces and for points.
    fn letters() -> Tokenizer {
        let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
        tokens.push("\u{2581}".to_string());
        tokens.extend(('a'..='z').map(String::from));
        tokens.push(".".to_string());
        let texts: Vec<&[u8]> = tokens.iter().map(|text| text.as_bytes()).collect();
        let mut types = vec![1; tokens.len()];
        types[..3].copy_from_slice(&[2, 3, 3]);
        let mut builder = Builder::new();
        builder
            .string("tokenizer.ggml.model", "llama")
            .strings("tokenizer.ggml.tokens", &texts)
            .f32s("tokenizer.ggml.scores", &vec![0.0; tokens.len()])
            .i32s("tokenizer.ggml.token_type", &types);
        Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).unwrap()
    }

    fn question(before: &str, answers: &[&str], after: &str, right: usize) -> Question {
        Question {
            before: before.to_string(),
            after: after.to_string(),
            answers: answers.iter().map(ToString::to_string).collect(),
            right: (0..answers.len()).map(|answer| answer == right).collect(),
        }
    }

    #[test]
    fn stories_have_six_lines() {
        let file = "Tea: She boils water. she\n2\ndrinks it.\nsleeps.\npours it.\nsings.\n";
        let twice = format!("{file}{file}").replace('\n', "\r\n");
        let read = Kind::HellaSwag.read(twice.as_bytes()).unwrap();
        let answers = ["drinks it.", "sleeps.", "pours it.", "sings."];
        let expected = question("Tea: She boils water. she ", &answers, "", 2);
        assert_eq!(read, [expected.clone(), expected]);
        assert!(Kind::HellaSwag.read(b"one\n0\ntwo\n").is_err());
        let wrong = file.replace("\n2\n", "\n4\n");
        assert!(Kind::HellaSwag.read(wrong.as_bytes()).is_err());
        assert!(Kind::HellaSwag.read(b"").is_err() && Kind::HellaSwag.read(b"\xff").is_err());
    }

    #[test]
    fn sentences_have_a_gap() {
        let file = "qID,sentence,option1,option2,answer\n\
                    0,Ann beat Bea so _ won.,Ann,Bea,1\n\
                    1,\"He put the \"\"key\"\", not the coin, in the lock since the _ fit.\",coin,key,2\n\n";
        let read = Kind::WinoGrande.read(file.as_bytes()).unwrap();
        let expected = [
            question("Ann beat Bea so ", &["Ann", "Bea"], " won.", 0),
            question(
                "He put the \"key\", not the coin, in the lock since the ",
                &["coin", "key"],
                " fit.",
                1,
            ),
        ];
        assert_eq!(read, expected);
        for wrong in ["_,_\n0,no gap,a,b,1", "0,a _ b,a,b,1\n1,a _ b,a,b,3"] {
            assert!(Kind::WinoGrande.read(wrong.as_bytes()).is_err(), "{wrong}");
        }
    }

    #[test]
    fn choices_are_binary_or_json() {
        let text = |out: &mut Vec<u8>, text: &str| {
            out.extend((text.len() as u32).to_le_bytes());
            out.extend(text.as_bytes());
        };
        let numbers = |out: &mut Vec<u8>, numbers: &[u32]| {
            out.extend(numbers.iter().flat_map(|number| number.to_le_bytes()));
        };
        let mut file = Vec::new();
        numbers(&mut file, &[2, 12, 99]);
        for _ in 0..2 {
            text(&mut file, "Which is blue?");
            numbers(&mut file, &[3]);
            for answer in ["Snow", "The sky", "Coal"] {
                text(&mut file, answer);
            }
            numbers(&mut file, &[0, 1, 0]);
            // Nothing with several right answers.
            numbers(&mut file, &[0]);
        }
        let expected = question("Which is blue? ", &["Snow", "The sky", "Coal"], "", 1);
        let read = Kind::MultipleChoice.read(&file).unwrap();
        assert_eq!(read, [expected.clone(), expected.clone()]);
        // One that ends early is refused, wherever it does.
        for end in 0..file.len() {
            assert!(Kind::MultipleChoice.read(&file[..end]).is_err(), "{end}");
        }
        let line = r#"{"question": "Which is blue?", "choices": ["Snow", "The sky", "Coal"], "answer": 1}"#;
        let read = Kind::MultipleChoice.read(format!("{line}\n\n{line}").as_bytes());
        assert_eq!(read.unwrap(), [expected.clone(), expected]);
        for (part, other) in [
            ("1}", "3}"),
            ("Snow", ""),
            ("choices", "answers"),
            ("}", ""),
        ] {
            let wrong = line.replace(part, other);
            assert!(
                Kind::MultipleChoice.read(wrong.as_bytes()).is_err(),
                "{wrong}"
            );
        }
    }

    /// The questions that llama.cpp takes of WinoGrande's 1,267 and of
    /// HellaSwag's 10,042, as its results for each of them show.
    #[test]
    fn picks_are_those_of_llama_cpp() {
        let picked = |kind: Kind, count: usize, some: usize| {
            let one = |number: usize| question(&number.to_string(), &["a"], "", 0);
            let picked = kind.pick((0..count).map(one).collect(), some);
            let numbers = picked
                .iter()
                .map(|question| question.before.parse().unwrap());
            numbers.collect::<Vec<usize>>()
        };
        assert_eq!(picked(Kind::WinoGrande, 1267, 5), [528, 1262, 911, 1178, 0]);
        assert_eq!(
            picked(Kind::HellaSwag, 10042, 5),
            [4187, 10013, 7233, 9363, 1]
        );
        // All of them stay in order, but for HellaSwag's.
        assert_eq!(picked(Kind::MultipleChoice, 4, 9), [0, 1, 2, 3]);
        let mut all = picked(Kind::HellaSwag, 50, 50);
        assert_ne!(all, (0..50).collect::<Vec<_>>());
        all.sort_unstable();
        assert_eq!(all, (0..50).collect::<Vec<_>>());
    }

    #[test]
    fn what_differs_is_scored() {
        let tokenizer = letters();
        // A space comes before the text, and a token that begins it.
        let texts = question("ab c ", &["da", "dbb", "d"], "", 0).tokens(&tokenizer);
        assert_eq!(texts.common, 7);
        assert_eq!(texts.scored, [7..9, 7..10, 7..8]);
        assert_eq!((texts.longest(), texts.count()), (10, 7 + 2 + 3 + 1));
        // The rest of the sentence after the gap, without the point.
        let texts = question("a ", &["b", "cd"], " ef.", 0).tokens(&tokenizer);
        assert_eq!(texts.common, 4);
        assert_eq!(texts.scored, [5..8, 6..9]);
        // With as little after it as this, the words count too.
        let texts = question("a ", &["b", "cd"], ".", 0).tokens(&tokenizer);
        assert_eq!(texts.scored, [4..5, 4..6]);
    }

    /// Reading what is the same once gives what reading each text by itself
    /// does.
    #[test]
    fn likelihoods_are_those_of_whole_texts() {
        for arch in ["llama", "mamba"] {
            let tiny = TinyModel::new(arch, TensorType::F32);
            let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
            let config = SessionConfig {
                n_ctx: 64,
                threads: 2,
                ..Default::default()
            };
            let mut session = Session::new(model, config).unwrap();
            let start: Vec<u32> = (3..15).collect();
            let ends: [&[u32]; 3] = [&[4, 9, 7], &[8, 8, 5, 6, 10], &[11]];
            let with = |end: &&[u32]| [&start[..], end].concat();
            for (common, scored) in [
                (12, vec![12..15, 12..17, 12..13]),
                (12, vec![14..15, 13..16, 12..13]),
                (0, vec![1..15, 1..17, 1..13]),
                (3, vec![5..9, 3..4, 10..13]),
            ] {
                let texts = Texts {
                    tokens: ends.iter().map(with).collect(),
                    common,
                    scored: scored.clone(),
                };
                let likelihoods = texts.likelihoods(&mut session).unwrap();
                for ((text, scored), likelihood) in texts.tokens.iter().zip(scored).zip(likelihoods)
                {
                    let mut sum = 0.0;
                    session.clear();
                    let whole = session.eval_each(text, |at, logits| {
                        if scored.contains(&(at + 1)) {
                            let all: f64 = logits.iter().map(|&x| f64::from(x).exp()).sum();
                            sum += f64::from(logits[text[at + 1] as usize]) - all.ln();
                        }
                    });
                    whole.unwrap();
                    let expected = sum / scored.len() as f64;
                    assert!(
                        (likelihood - expected).abs() < 1e-3,
                        "{arch} {common} {scored:?}: {likelihood} for {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn answers_are_counted() {
        let mut tally = Tally::default();
        let asked = question("a", &["b", "c", "d", "e"], "", 2);
        for likelihoods in [[-2.0, -3.0, -1.0, -4.0], [-1.0, -3.0, -2.0, -4.0]] {
            tally.add(&asked, &likelihoods);
        }
        assert_eq!((tally.share(), tally.chance()), (0.5, 0.25));
        // llama.cpp prints 37%, 28.1824% and 46.7795% for these.
        let tally = Tally {
            asked: 100,
            right: 37,
            answers: 400,
        };
        let (low, high) = tally.interval();
        assert!((low - 0.281_824).abs() < 1e-6 && (high - 0.467_795).abs() < 1e-6);
    }
}
