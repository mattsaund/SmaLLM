//! The probabilities that a model gave, in a file, and how far another's are
//! from them.
//!
//! Quantizing moves a model's probabilities a little. The perplexity of a text
//! hides much of that, since what one token gains another loses. The KL
//! divergence does not. It takes the probabilities of all tokens at each place,
//! which the unquantized model leaves in a file, and says how much worse the
//! quantized ones stand for them. Zero means the same.
//!
//! The file is the one that llama.cpp's `--save-all-logits` writes: a head, the
//! tokens of the text, and for each scored token the logarithms of all
//! probabilities in 16 bits. Those are steps of equal size between the largest
//! and the least that matters, 16 below the largest. A row holds the size of the
//! steps and the least value as floats, and then the steps.

use std::io::{self, Read, Write};

use super::{Normalizer, Surprise, mean};
use crate::error::{Error, Result};

const MAGIC: &[u8; 8] = b"_logits_";

/// How far below the largest logarithm the others are told apart.
const RANGE: f32 = 16.0;

/// Bytes of a row: two floats, and 16 bits for each token, of which there is an
/// even number.
fn row_bytes(vocabulary: usize) -> usize {
    8 + 2 * vocabulary.next_multiple_of(2)
}

/// Writes the file.
pub struct Writer<W: Write> {
    out: W,
    vocabulary: usize,
    row: Vec<u8>,
    normalizer: Normalizer,
}

impl<W: Write> Writer<W> {
    /// Starts the file of `tokens`, a whole number of chunks of `chunk` tokens,
    /// for a model with a vocabulary of `vocabulary`.
    pub fn new(mut out: W, tokens: &[u32], chunk: usize, vocabulary: usize) -> io::Result<Self> {
        out.write_all(MAGIC)?;
        for number in [chunk, vocabulary, tokens.len() / chunk] {
            out.write_all(&(number as u32).to_le_bytes())?;
        }
        for token in tokens {
            out.write_all(&token.to_le_bytes())?;
        }
        Ok(Writer {
            out,
            vocabulary,
            row: Vec::new(),
            normalizer: Normalizer::default(),
        })
    }

    /// Adds the logits at the next scored place.
    pub fn add(&mut self, logits: &[f32]) -> io::Result<()> {
        debug_assert_eq!(logits.len(), self.vocabulary);
        let excess = self.normalizer.excess(logits);
        let largest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let least = logits.iter().copied().fold(f32::INFINITY, f32::min);
        let least = least.max(largest - RANGE);
        let step = (largest - least) / 65535.0;
        self.row.clear();
        self.row.extend(step.to_le_bytes());
        self.row.extend((least - excess).to_le_bytes());
        let per_step = if step > 0.0 { 1.0 / step } else { 0.0 };
        let steps = logits.iter().map(|&logit| {
            let steps = (per_step * (logit - least)).round_ties_even();
            // Anything below the least is it.
            (steps as u16).to_le_bytes()
        });
        self.row.extend(steps.flatten());
        self.row.resize(row_bytes(self.vocabulary), 0);
        self.out.write_all(&self.row)
    }

    /// Writes what is still held back.
    pub fn finish(mut self) -> io::Result<()> {
        self.out.flush()
    }
}

/// Reads the file.
pub struct Reader<R: Read> {
    from: R,
    tokens: Vec<u32>,
    chunk: usize,
    vocabulary: usize,
    row: Vec<u8>,
}

impl<R: Read> Reader<R> {
    /// Reads the head of the file and its tokens.
    pub fn new(mut from: R) -> Result<Reader<R>> {
        let mut head = [0; 20];
        from.read_exact(&mut head)?;
        if head[..8] != *MAGIC {
            return Err(Error::format("this file holds no saved probabilities"));
        }
        let number = |at: usize| {
            let bytes: [u8; 4] = head[at..at + 4].try_into().unwrap_or_default();
            u32::from_le_bytes(bytes) as usize
        };
        let (chunk, vocabulary, chunks) = (number(8), number(12), number(16));
        if chunk < 4 || vocabulary == 0 {
            return Err(Error::format("the file's probabilities are of no text"));
        }
        // A broken head may ask for more than there is.
        let bytes = (chunk as u64 * chunks as u64).saturating_mul(4);
        let mut tokens = Vec::new();
        (&mut from).take(bytes).read_to_end(&mut tokens)?;
        if tokens.len() as u64 != bytes {
            return Err(Error::format("the file ends in its tokens"));
        }
        let tokens = tokens.chunks_exact(4);
        let tokens = tokens.map(|token| u32::from_le_bytes(token.try_into().unwrap_or_default()));
        let tokens: Vec<u32> = tokens.collect();
        if tokens.iter().any(|&token| token as usize >= vocabulary) {
            return Err(Error::format("the file has tokens outside its vocabulary"));
        }
        Ok(Reader {
            from,
            tokens,
            chunk,
            vocabulary,
            row: vec![0; row_bytes(vocabulary)],
        })
    }

    /// The tokens of the text, a whole number of chunks.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// How many tokens a chunk has.
    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// How many tokens the model knows.
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    /// Reads the logarithms of the probabilities at the next scored place.
    pub fn next(&mut self, logarithms: &mut Vec<f32>) -> io::Result<()> {
        self.from.read_exact(&mut self.row)?;
        let float = |at: usize| {
            let bytes: [u8; 4] = self.row[at..at + 4].try_into().unwrap_or_default();
            f32::from_le_bytes(bytes)
        };
        let (step, least) = (float(0), float(4));
        let steps = self.row[8..].chunks_exact(2).take(self.vocabulary);
        logarithms.clear();
        logarithms.extend(steps.map(|steps| {
            let steps = u16::from_le_bytes([steps[0], steps[1]]);
            step * f32::from(steps) + least
        }));
        Ok(())
    }
}

/// How far a model's probabilities are from saved ones.
#[derive(Default)]
pub struct Distance {
    /// How well both predict the text.
    own: Surprise,
    saved: Surprise,
    /// The sum of the products of their surprises.
    products: f64,
    /// At each place, the KL divergence, and how much more likely than before
    /// the token is that came.
    divergences: Vec<f32>,
    gains: Vec<f32>,
    /// Places where both find the same token the likeliest.
    agreed: usize,
    row: Vec<f32>,
}

impl Distance {
    /// Adds a place of the text where `token` came, with the logits there and
    /// with the logarithms of the saved probabilities.
    pub fn add(&mut self, logits: &[f32], saved: &[f32], token: u32) {
        let excess = self.own.normalizer.excess(logits);
        let own = logits[token as usize] - excess;
        let before = saved[token as usize];
        self.own.add_logarithm(own);
        self.saved.add_logarithm(before);
        self.products += f64::from(own) * f64::from(before);
        self.gains.push(own.exp() - before.exp());
        self.agreed += usize::from(largest(logits).0 == largest(saved).0);

        // The softmax makes the saved probabilities add up to one, which they
        // hardly miss. `scale` takes that back, as llama.cpp has them.
        self.row.clear();
        self.row.extend_from_slice(saved);
        crate::kernels::best().softmax(&mut self.row);
        let (best, logarithm) = largest(saved);
        let scale = f64::from(logarithm).exp() / f64::from(self.row[best]);
        let mut sum = 0.0;
        for ((&share, &before), &logit) in self.row.iter().zip(saved).zip(logits) {
            if before > -RANGE {
                sum += f64::from(share * (before - (logit - excess)));
            }
        }
        self.divergences.push((sum * scale) as f32);
    }

    /// How well the model predicts the text.
    pub fn own(&self) -> &Surprise {
        &self.own
    }

    /// How well the one with the saved probabilities did.
    pub fn saved(&self) -> &Surprise {
        &self.saved
    }

    /// The logarithm of the first perplexity over the second, and its standard
    /// error. The two go up and down together, so that is less than theirs.
    pub fn ratio(&self) -> (f64, f64) {
        let ((own, own_error), (saved, saved_error)) = (self.own.mean(), self.saved.mean());
        let n = self.own.count as f64;
        let together = match self.own.count > 1 {
            true => (self.products / n - own * saved) / (n - 1.0),
            false => 0.0,
        };
        let variance = own_error * own_error + saved_error * saved_error - 2.0 * together;
        (own - saved, variance.max(0.0).sqrt())
    }

    /// The mean KL divergence and its standard error.
    pub fn divergence(&self) -> (f64, f64) {
        mean_of(self.divergences.iter().map(|&value| f64::from(value)))
    }

    /// The root of the mean square of how far the probabilities moved of the
    /// tokens that came, and its standard error.
    pub fn moved(&self) -> (f64, f64) {
        let squares = self.gains.iter().map(|&gain| f64::from(gain).powi(2));
        let (square, error) = mean_of(squares);
        let root = square.sqrt();
        (root, if root > 0.0 { 0.5 / root * error } else { 0.0 })
    }

    /// The share of places where both find the same token the likeliest, and its
    /// standard error.
    pub fn agreed(&self) -> (f64, f64) {
        let n = self.own.count as f64;
        let share = self.agreed as f64 / n.max(1.0);
        let error = (share * (1.0 - share) / (n - 1.0).max(1.0)).sqrt();
        (share, error)
    }

    /// The KL divergences that these shares of the places do not go over: 0.5
    /// gives the median, and 1 the largest.
    pub fn divergences(&self, shares: &[f64]) -> Vec<f32> {
        percentiles(&self.divergences, shares)
    }

    /// The same for how much more likely the tokens became that came.
    pub fn gains(&self, shares: &[f64]) -> Vec<f32> {
        percentiles(&self.gains, shares)
    }
}

/// The largest of `values`, the first of equal ones, and where it is.
fn largest(values: &[f32]) -> (usize, f32) {
    let mut best = (0, f32::NEG_INFINITY);
    for (at, &value) in values.iter().enumerate() {
        if value > best.1 {
            best = (at, value);
        }
    }
    best
}

fn mean_of(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let (mut sum, mut squares, mut count) = (0.0, 0.0, 0);
    for value in values {
        sum += value;
        squares += value * value;
        count += 1;
    }
    mean(sum, squares, count)
}

/// The values that `shares` of `values` do not go over, each between the two
/// next to it.
fn percentiles(values: &[f32], shares: &[f64]) -> Vec<f32> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    let Some(last) = sorted.len().checked_sub(1) else {
        return vec![0.0; shares.len()];
    };
    let at = |&share: &f64| {
        let place = share.clamp(0.0, 1.0) * last as f64;
        let below = place as usize;
        let part = (place - below as f64) as f32;
        (1.0 - part) * sorted[below] + part * sorted[(below + 1).min(last)]
    };
    shares.iter().map(at).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Rng;

    /// The logarithms of the probabilities, without rounding.
    fn exact(logits: &[f32]) -> Vec<f64> {
        let sum: f64 = logits.iter().map(|&x| f64::from(x).exp()).sum();
        let one = |&logit: &f32| f64::from(logit) - sum.ln();
        logits.iter().map(one).collect()
    }

    #[test]
    fn probabilities_are_kept_in_16_bits() {
        for vocabulary in [5, 200] {
            let mut rng = Rng(vocabulary as u64);
            let rows: Vec<Vec<f32>> = (0..4)
                .map(|row| match row {
                    // All alike, which takes steps of nothing.
                    0 => vec![3.0; vocabulary],
                    _ => rng.floats(vocabulary, -30.0, 12.0),
                })
                .collect();
            let tokens = [1, 2, 3, 4, 0, 2, 0, 1];
            let mut file = Vec::new();
            let mut writer = Writer::new(&mut file, &tokens, 4, vocabulary).unwrap();
            rows.iter().for_each(|row| writer.add(row).unwrap());
            writer.finish().unwrap();
            assert_eq!(file.len(), 20 + 32 + 4 * row_bytes(vocabulary));
            let mut reader = Reader::new(&file[..]).unwrap();
            assert_eq!(reader.tokens(), tokens);
            assert_eq!((reader.chunk(), reader.vocabulary()), (4, vocabulary));
            let mut read = Vec::new();
            for row in &rows {
                reader.next(&mut read).unwrap();
                let exact = exact(row);
                let most = exact.iter().copied().fold(f64::MIN, f64::max);
                assert_eq!(read.len(), vocabulary);
                for (&read, exact) in read.iter().zip(exact) {
                    let exact = exact.max(most - f64::from(RANGE));
                    assert!((f64::from(read) - exact).abs() < 2e-4, "{read} {exact}");
                }
            }
            assert!(reader.next(&mut read).is_err());
        }
    }

    #[test]
    fn broken_files_are_refused() {
        let mut file = Vec::new();
        Writer::new(&mut file, &[1, 2, 3, 4], 4, 9).unwrap();
        assert!(Reader::new(&file[..]).is_ok());
        for end in 0..file.len() {
            assert!(Reader::new(&file[..end]).is_err(), "{end}");
        }
        // A token that the model does not know, and another start.
        for (at, byte) in [(20, 9), (3, b'x')] {
            let mut broken = file.clone();
            broken[at] = byte;
            assert!(Reader::new(&broken[..]).is_err(), "{at}");
        }
        // A head that asks for far more tokens than there are.
        let mut huge = MAGIC.to_vec();
        huge.extend([0xff; 12]);
        huge.extend([0; 64]);
        assert!(Reader::new(&huge[..]).is_err());
    }

    #[test]
    fn the_distance_is_that_of_the_definition() {
        let mut rng = Rng(5);
        let mut distance = Distance::default();
        let (mut divergences, mut squares, mut agreed) = (Vec::new(), 0.0, 0);
        for place in 0..50 {
            let saved = rng.floats(64, -6.0, 4.0);
            // Near the saved ones, but for a few places.
            let width = if place % 10 == 0 { 3.0 } else { 0.05 };
            let moves = rng.floats(64, -width, width);
            let logits: Vec<f32> = saved.iter().zip(moves).map(|(x, by)| x + by).collect();
            let (before, after) = (exact(&saved), exact(&logits));
            let token = place % 64;
            let single: Vec<f32> = before.iter().map(|&x| x as f32).collect();
            distance.add(&logits, &single, token as u32);
            let pairs = before.iter().zip(&after);
            divergences.push(pairs.map(|(p, q)| p.exp() * (p - q)).sum::<f64>());
            squares += (after[token].exp() - before[token].exp()).powi(2);
            agreed += usize::from(largest(&saved).0 == largest(&logits).0);
        }
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-5, "{a} {b}");
        let (own, saved) = (distance.own().perplexity(), distance.saved().perplexity());
        close(distance.ratio().0, (own / saved).ln());
        close(
            distance.divergence().0,
            divergences.iter().sum::<f64>() / 50.0,
        );
        close(distance.moved().0, (squares / 50.0).sqrt());
        close(distance.agreed().0, f64::from(agreed as u32) / 50.0);
        divergences.sort_by(f64::total_cmp);
        let ends = distance.divergences(&[0.0, 0.5, 1.0]);
        close(f64::from(ends[0]), divergences[0]);
        close(
            f64::from(ends[1]),
            (divergences[24] + divergences[25]) / 2.0,
        );
        close(f64::from(ends[2]), divergences[49]);
        // The two go together, so that their ratio is surer than both.
        let (_, error) = distance.ratio();
        assert!(error < distance.own().mean().1);

        // A model is no distance from itself.
        let mut same = Distance::default();
        let logits = rng.floats(64, -6.0, 4.0);
        let single: Vec<f32> = exact(&logits).iter().map(|&x| x as f32).collect();
        same.add(&logits, &single, 3);
        assert!(same.divergence().0.abs() < 1e-6 && same.agreed().0 == 1.0);
    }
}
