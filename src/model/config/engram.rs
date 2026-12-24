//! Engram, the settings of models that look up what they have learned of a
//! few tokens in a row (DeepSeek V4.1, Hy 4 Flash, Qwen 4 Exp).
//! `forward/engram.rs` has the math.

use super::meta::Meta;
use super::{Config, Mixer};
use crate::error::{Error, Result};
use crate::model::media::is_media;

/// A table of rows that each token and those before it are hashed to. Some
/// layers add to the streams what they make of the rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Engram {
    /// The most tokens that are hashed together. There is a hash for each
    /// number of them from two on.
    pub tokens: usize,
    /// Rows looked up for each hash.
    pub heads: usize,
    /// Width of a row.
    pub width: usize,
    pub layers: Vec<EngramLayer>,
    /// For every token, the number that stands for it, the same for tokens
    /// that are spelled almost alike. Empty where a token stands for itself.
    pub token_map: Vec<u32>,
    /// What stands for a token that is not there, at the start of the
    /// context. Where tokens stand for themselves, it is the one that ends
    /// texts, and nothing in front of that is there either.
    pub pad: u32,
    /// The other form (Hy 4 Flash): rows are normalized, the value too, and
    /// it goes to the streams by the gate plus an offset per channel.
    pub normalized: bool,
    /// The third form (Qwen 4 Exp): a convolution over what the streams get,
    /// with this many taps, which lie `tokens` positions apart. Zero for the
    /// other forms.
    pub taps: usize,
    /// The token that a row of media is hashed as in the tokens after it
    /// (the image placeholder of Hy 4 Flash and Qwen 4 Exp, which their
    /// codes hash). Without one, nothing is hashed from a row of media on
    /// back, as DeepSeek V4.1's code hashes. The row itself takes something
    /// from the table in the third form only.
    pub media_token: Option<u32>,
}

/// How one layer hashes.
#[derive(Clone, Debug, PartialEq)]
pub struct EngramLayer {
    /// The layer in front of which it is.
    pub layer: usize,
    /// What the number of the token itself is multiplied by, then of those
    /// before it.
    pub multipliers: Vec<u64>,
    /// The first row of every head's part of the table, and how many rows
    /// that has. Heads of the shorter hashes come first.
    pub offsets: Vec<u64>,
    pub sizes: Vec<u64>,
}

impl Engram {
    /// Rows looked up for a token.
    pub fn columns(&self) -> usize {
        (self.tokens - 1) * self.heads
    }

    /// The rows of the table, which the last head's part ends at.
    pub fn rows(&self) -> usize {
        let ends = self.layers.iter().flat_map(|layer| {
            let parts = layer.offsets.iter().zip(&layer.sizes);
            parts.map(|(offset, size)| offset + size)
        });
        ends.max().unwrap_or(0) as usize
    }

    /// Positions that the convolution reaches back.
    pub fn kept(&self) -> usize {
        self.taps.saturating_sub(1) * self.tokens
    }

    /// Whether a row of media takes rows of the table, those of its
    /// placeholder, as any token does (Qwen 4 Exp).
    pub fn reads_media(&self) -> bool {
        self.taps > 0 && self.media_token.is_some()
    }

    /// The token that `token` is hashed as, which is another for a row of
    /// media.
    fn hashed_as(&self, token: u32) -> u32 {
        match self.media_token {
            Some(placeholder) if is_media(token) => placeholder,
            _ => token,
        }
    }

    /// The number that stands for `token`. `None` where there is none.
    fn number(&self, token: u32) -> Option<u32> {
        // A row of media is not a token of the map.
        if is_media(token) {
            return None;
        }
        match self.token_map.is_empty() {
            true => Some(token),
            false => self.token_map.get(token as usize).copied(),
        }
    }

    /// The rows of the table that a token is hashed to at `layer`, one per
    /// column. `before` holds the tokens in front of it, the last one last.
    /// Returns false when nothing stands for the token.
    pub fn hash(
        &self,
        layer: &EngramLayer,
        token: u32,
        before: &[u32],
        rows: &mut Vec<usize>,
    ) -> bool {
        let own = match self.reads_media() {
            true => self.number(self.hashed_as(token)),
            false => self.number(token),
        };
        let mut blocked = own.is_none();
        let mut rolling = u64::from(own.unwrap_or(self.pad)).wrapping_mul(layer.multipliers[0]);
        rows.clear();
        for back in 1..self.tokens {
            let there = before.len().checked_sub(back).map(|index| before[index]);
            let there = there.map(|token| self.hashed_as(token));
            // Nothing is hashed beyond the end of another text.
            let there = there.filter(|&token| !self.token_map.is_empty() || token != self.pad);
            let number = there.and_then(|token| self.number(token));
            // In all forms but the second, nothing is hashed beyond a token
            // that is not there.
            blocked = number.is_none() || (blocked && !self.normalized);
            let number = if blocked { None } else { number }.unwrap_or(self.pad);
            rolling ^= u64::from(number).wrapping_mul(layer.multipliers[back]);
            for head in 0..self.heads {
                let column = (back - 1) * self.heads + head;
                let row = rolling % layer.sizes[column] + layer.offsets[column];
                rows.push(row as usize);
            }
        }
        own.is_some()
    }
}

impl Config {
    /// Reads the settings of Engram, when the file has layers with it.
    pub(super) fn read_engram(&mut self, meta: &Meta, normalized: bool) -> Result<()> {
        let Some(numbers) = meta.usize_array("ple.layers").filter(|l| !l.is_empty()) else {
            return Ok(());
        };
        let bad = |what: &str| Error::format(format!("Engram: invalid {what}"));
        let tokens = meta.required("ple.ngram_size")?;
        let heads = meta.required("ple.heads_per_ngram")?;
        let width = meta.required("embedding_length_per_layer_input")?;
        if !(2..=64).contains(&tokens) || heads > 64 || width > 1 << 14 {
            return Err(bad("sizes"));
        }
        let columns = (tokens - 1) * heads;
        let list = |suffix: &str, each: usize| -> Result<Vec<u64>> {
            meta.u64s(suffix)
                .filter(|values| values.len() >= numbers.len() * each)
                .ok_or_else(|| bad(suffix))
        };
        let multipliers = list("ple.layer_multipliers", tokens)?;
        let offsets = list("ple.head_offsets", columns)?;
        let sizes = list("ple.head_vocab_sizes", columns)?;
        // The numbers of rows fit 32 bits with room to add them.
        let limit = i32::MAX as u64;
        let mut parts = offsets.iter().zip(&sizes);
        if parts.any(|(&offset, &size)| size < 2 || offset > limit || size > limit - offset) {
            return Err(bad("rows"));
        }
        let mut layers: Vec<EngramLayer> = Vec::with_capacity(numbers.len());
        for (index, &layer) in numbers.iter().enumerate() {
            if layer >= self.n_layer || layers.last().is_some_and(|last| last.layer >= layer) {
                return Err(bad("layers"));
            }
            let own = |list: &[u64], each: usize| list[index * each..(index + 1) * each].to_vec();
            layers.push(EngramLayer {
                layer,
                multipliers: own(&multipliers, tokens),
                offsets: own(&offsets, columns),
                sizes: own(&sizes, columns),
            });
        }
        // The form with a convolution has no map, and the layer keeps what
        // that reaches back to.
        let taps = meta.usize("ple.conv_kernel").unwrap_or(0);
        let (token_map, pad) = if taps > 0 {
            let width = self.n_embd * self.hyper.map_or(1, |hyper| hyper.streams);
            let floats = Some(taps - 1).filter(|&before| before < 1 << 10);
            let floats = floats.and_then(|before| (before * tokens).checked_mul(width));
            let floats = floats.filter(|&floats| floats <= 1 << 28);
            let floats = floats.ok_or_else(|| bad("convolution"))?;
            for layer in &layers {
                let spec = &mut self.layers[layer.layer];
                if !matches!(spec.mixer, Mixer::DeltaNet(_)) {
                    return Err(bad("layers"));
                }
                spec.pool_floats = floats;
            }
            (Vec::new(), meta.usize("ple.eos_token_id"))
        } else {
            let map = meta.u64s("engram.token_map").unwrap_or_default();
            let map = map.into_iter().map(u32::try_from);
            let map: Vec<u32> = map
                .collect::<std::result::Result<_, _>>()
                .map_err(|_| bad("token map"))?;
            let pad = meta.usize("engram.pad_token_id");
            let pad = pad.and_then(|pad| map.get(pad).copied());
            (map, pad.map(|pad| pad as usize))
        };
        let pad = pad.and_then(|pad| u32::try_from(pad).ok());
        let pad = pad.ok_or_else(|| bad("pad token"))?;
        self.engram = Some(Engram {
            tokens,
            heads,
            width,
            layers,
            token_map,
            pad,
            normalized,
            taps,
            media_token: None,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_are_hashed_with_those_before_them() {
        let layer = EngramLayer {
            layer: 0,
            multipliers: vec![3, 1 << 63 | 5, 7],
            offsets: vec![0, 11, 24, 100],
            sizes: vec![11, 13, 17, 19],
        };
        let mut engram = Engram {
            tokens: 3,
            heads: 2,
            width: 8,
            layers: vec![layer.clone()],
            token_map: vec![9, 1, 2, 1, 4],
            pad: 4,
            normalized: false,
            taps: 0,
            media_token: None,
        };
        assert_eq!((engram.columns(), engram.rows()), (4, 119));
        let mut rows = Vec::new();
        // Token 3 is numbered 1, and 2 and 4 come before it.
        assert!(engram.hash(&layer, 3, &[0, 4, 2], &mut rows));
        let two = 3u64 ^ 2u64.wrapping_mul(1 << 63 | 5);
        let three = two ^ (4 * 7);
        let want = [two % 11, two % 13 + 11, three % 17 + 24, three % 19 + 100];
        assert_eq!(rows, want.map(|row| row as usize));
        // Near the start, the pad stands for what is missing.
        assert!(engram.hash(&layer, 3, &[2], &mut rows));
        assert_eq!(
            rows[..2],
            want[..2].iter().map(|&r| r as usize).collect::<Vec<_>>()
        );
        let three = two ^ (4 * 7);
        assert_eq!(rows[2], (three % 17 + 24) as usize);
        // Past a token without a number, the first form hashes nothing.
        assert!(engram.hash(&layer, 3, &[4, 77], &mut rows));
        let pads = 3u64 ^ 4u64.wrapping_mul(1 << 63 | 5);
        assert_eq!(rows[0], (pads % 11) as usize);
        assert_eq!(rows[2], ((pads ^ (4 * 7)) % 17 + 24) as usize);
        engram.token_map[4] = 6;
        assert!(engram.hash(&layer, 3, &[4, 77], &mut rows));
        assert_eq!(rows[2], ((pads ^ (4 * 7)) % 17 + 24) as usize);
        engram.normalized = true;
        assert!(engram.hash(&layer, 3, &[4, 77], &mut rows));
        assert_eq!(rows[2], ((pads ^ (6 * 7)) % 17 + 24) as usize);
        assert!(!engram.hash(&layer, 77, &[4, 2], &mut rows));
        // Tokens that stand for themselves, and the end of a text, which is
        // not the end of what it is in front of.
        engram.normalized = false;
        engram.token_map.clear();
        assert!(engram.hash(&layer, 3, &[8, 7, 6], &mut rows));
        let two = (3 * 3) ^ 6u64.wrapping_mul(1 << 63 | 5);
        assert_eq!(rows[0], (two % 11) as usize);
        assert_eq!(rows[3], ((two ^ (7 * 7)) % 19 + 100) as usize);
        assert!(engram.hash(&layer, 3, &[7, 4], &mut rows));
        let two = (3 * 3) ^ 4u64.wrapping_mul(1 << 63 | 5);
        assert_eq!(rows[1], (two % 13 + 11) as usize);
        assert_eq!(rows[2], ((two ^ (4 * 7)) % 17 + 24) as usize);
        assert!(engram.hash(&layer, 4, &[7, 6], &mut rows));
        let two = (4 * 3) ^ 6u64.wrapping_mul(1 << 63 | 5);
        assert_eq!(rows[2], ((two ^ (7 * 7)) % 17 + 24) as usize);
    }

    #[test]
    fn a_row_of_media_is_hashed_as_its_model_hashes_it() {
        use crate::model::media::MEDIA_BIT;
        let layer = EngramLayer {
            layer: 0,
            multipliers: vec![3, 5, 7],
            offsets: vec![0, 11, 24, 100],
            sizes: vec![11, 13, 17, 19],
        };
        let media = MEDIA_BIT | 1234;
        let mut engram = Engram {
            tokens: 3,
            heads: 2,
            width: 8,
            layers: vec![layer.clone()],
            token_map: vec![9, 1, 2, 1, 4, 3],
            pad: 4,
            normalized: true,
            taps: 0,
            media_token: Some(5),
        };
        let (mut ours, mut placeholder) = (Vec::new(), Vec::new());
        // Hy 4 Flash: the row stands as its placeholder, token 5.
        assert!(engram.hash(&layer, 2, &[1, media], &mut ours));
        assert!(engram.hash(&layer, 2, &[1, 5], &mut placeholder));
        assert_eq!(ours, placeholder);
        // The row itself takes nothing from the table.
        assert!(!engram.hash(&layer, media, &[1, 2], &mut ours));
        // DeepSeek V4.1: nothing is hashed from the row on back, as at the
        // start of a context.
        (engram.normalized, engram.media_token) = (false, None);
        let mut start = Vec::new();
        assert!(engram.hash(&layer, 2, &[1, media], &mut ours));
        assert!(engram.hash(&layer, 2, &[], &mut start));
        assert_eq!(ours, start);
        // Qwen 4 Exp: the row is its placeholder in every way.
        engram.token_map.clear();
        (engram.taps, engram.media_token) = (4, Some(5));
        assert!(engram.hash(&layer, media, &[1, media], &mut ours));
        assert!(engram.hash(&layer, 5, &[1, 5], &mut placeholder));
        assert_eq!(ours, placeholder);
        // Where a file names no placeholder, it is the end of a text, which
        // cuts what is after it from what is before.
        engram.media_token = Some(engram.pad);
        assert!(engram.hash(&layer, 2, &[1, media], &mut ours));
        assert!(engram.hash(&layer, 2, &[], &mut start));
        assert_eq!(ours, start);
    }
}
