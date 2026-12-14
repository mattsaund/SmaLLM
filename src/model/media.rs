//! Media in a prompt: rows of embeddings that an encoder made of an image or
//! a sound, which a model reads in the places of tokens.
//!
//! A [`Media`] is what an encoder puts out: one row of `n_embd` floats for
//! each position it takes, how those rows are placed, and a hash of what it
//! was made of. A [`Prompt`] is tokens with media in the places of some of
//! them.
//!
//! In a prompt and in a context, each row of media stands as a number in
//! the list of tokens. It has [`MEDIA_BIT`] set, which no vocabulary
//! reaches, and the rest is made of the media's hash and the row's place in
//! it. So two prompts that hold the same image have the same numbers there,
//! and two images differ. Everything that compares lists of tokens to reuse a
//! context, the generation loop and the server's pool of contexts, then
//! works for media as it does for text.

use std::sync::Arc;

use crate::error::{Error, Result};

/// The bit that marks a number in a list of tokens as a row of media, or of
/// other embeddings. Vocabularies are far smaller.
pub const MEDIA_BIT: u32 = 1 << 31;

/// Whether a number in a list of tokens stands for a row of media (or of
/// other embeddings) rather than a token of the vocabulary.
pub fn is_media(token: u32) -> bool {
    token & MEDIA_BIT != 0
}

/// How the rows of a piece of media are placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// One after another, as text is. Sound.
    Line,
    /// `height` lines of `width` rows each, the first line first: an image.
    /// Models that rotate positions by the place in an image (M-RoPE) give
    /// each row its line and column. Others count the rows as a line.
    Grid { width: usize, height: usize },
    /// A first and a last row placed as text, and between them `height`
    /// lines of `width` rows each: HunyuanOCR's image, whose lines end in a
    /// newline row. Models that rotate positions by the place in an image
    /// give the rows between their place in the sequence, their column and
    /// their line (HunYuan's XD-RoPE). Every row takes a place of the
    /// sequence.
    Framed { width: usize, height: usize },
}

/// A piece of media as a model reads it: rows of embeddings.
#[derive(Clone, Debug, PartialEq)]
pub struct Media {
    /// One row of `width` floats per position, row after row.
    rows: Vec<f32>,
    width: usize,
    layout: Layout,
    /// Whether the rows attend to each other both ways, as the rows of
    /// Gemma 3's images do. Otherwise each row attends to those before it.
    together: bool,
    /// A hash of what the media was made of.
    id: u64,
}

impl Media {
    /// Media of `rows` of `width` floats each, placed as `layout` says. `id`
    /// tells it from other media: a hash of the image or the sound it was
    /// made of. Media with the same id must have the same rows.
    pub fn new(rows: Vec<f32>, width: usize, layout: Layout, id: u64) -> Result<Media> {
        if width == 0 || rows.is_empty() || rows.len() % width != 0 {
            return Err(Error::invalid(format!(
                "{} floats are not rows of {width}",
                rows.len()
            )));
        }
        let count = rows.len() / width;
        let framed = |width: usize, height: usize| {
            width
                .checked_mul(height)
                .and_then(|inner| inner.checked_add(2))
        };
        match layout {
            Layout::Grid { width, height } if width.checked_mul(height) != Some(count) => {
                return Err(Error::invalid(format!(
                    "{count} rows are not a grid of {width} by {height}"
                )));
            }
            Layout::Framed { width, height } if framed(width, height) != Some(count) => {
                return Err(Error::invalid(format!(
                    "{count} rows are not a grid of {width} by {height} and two more"
                )));
            }
            _ => {}
        }
        Ok(Media {
            rows,
            width,
            layout,
            together: false,
            id,
        })
    }

    /// The same, with rows that attend to each other both ways.
    pub fn together(self, together: bool) -> Media {
        Media { together, ..self }
    }

    /// The number of rows, which is the number of places it takes in a
    /// context.
    pub fn len(&self) -> usize {
        self.rows.len() / self.width
    }

    /// Never, since media has a row at least.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The rows, one after another.
    pub fn rows(&self) -> &[f32] {
        &self.rows
    }

    /// The floats of a row.
    pub fn width(&self) -> usize {
        self.width
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Whether the rows attend to each other both ways.
    pub fn is_together(&self) -> bool {
        self.together
    }

    /// The hash that tells it from other media.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The numbers that stand for its rows in a list of tokens.
    pub fn tokens(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.len()).map(|row| media_token(self.id, row))
    }

    /// How many rotary positions it takes. In a model that places the rows
    /// of an image on a grid (`grid`), an image takes as many as its longer
    /// side, as llama.cpp counts them. Otherwise one per row.
    pub(crate) fn positions(&self, grid: bool) -> usize {
        match self.layout {
            Layout::Grid { width, height } if grid => width.max(height),
            _ => self.len(),
        }
    }

    /// The rotary positions of its rows in a model that rotates each pair of
    /// a head by one of four numbers (M-RoPE), from `first` on: the time,
    /// the line, the column and a fourth number. An image's rows share the
    /// time and count lines and columns from it, with a fourth number of
    /// zero. A sound's rows count up in all four, as llama.cpp places them.
    /// A framed image's first and last rows count up in all four, and the
    /// rows between count up in the first and give their column, their line
    /// and zero, in the order of HunYuan's sections.
    pub(crate) fn axes(&self, first: usize) -> Vec<[u32; 4]> {
        let first = first as u32;
        let len = self.len();
        match self.layout {
            Layout::Grid { width, .. } => (0..len)
                .map(|row| {
                    let (line, column) = ((row / width) as u32, (row % width) as u32);
                    [first, first + line, first + column, 0]
                })
                .collect(),
            Layout::Framed { width, .. } => (0..len)
                .map(|row| {
                    let at = first + row as u32;
                    if row == 0 || row == len - 1 {
                        return [at; 4];
                    }
                    let place = row - 1;
                    [at, (place % width) as u32, (place / width) as u32, 0]
                })
                .collect(),
            Layout::Line => (0..len).map(|row| [first + row as u32; 4]).collect(),
        }
    }
}

/// The number that stands for row `row` of the media with hash `id` in a
/// list of tokens: [`MEDIA_BIT`] and 31 bits of a hash of both. Each row
/// has 31 bits of its own, so a few rows tell two images apart with as much
/// certainty as their 64-bit hashes do.
pub fn media_token(id: u64, row: usize) -> u32 {
    let mixed = mix(id ^ (row as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    MEDIA_BIT | (mixed as u32 & !MEDIA_BIT)
}

/// SplitMix64's finalizer: every bit of the result depends on every bit of
/// `value`.
pub fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// A hash of bytes, for the ids of media (FNV-1a over 64 bits, then mixed).
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    mix(hash)
}

/// A piece of media in a list of tokens: where its rows begin.
#[derive(Clone, Debug)]
pub struct Placed {
    pub start: usize,
    pub media: Arc<Media>,
}

impl Placed {
    /// One past its last row.
    pub fn end(&self) -> usize {
        self.start + self.media.len()
    }
}

/// What a model reads: tokens, with media in the places of some of them.
///
/// The rows of each piece of media stand in [`tokens`](Self::tokens) as the
/// numbers [`Media::tokens`] makes. A prompt of text alone is its tokens.
#[derive(Clone, Debug, Default)]
pub struct Prompt {
    tokens: Vec<u32>,
    /// In order, without overlaps.
    media: Vec<Placed>,
}

impl Prompt {
    /// A prompt of text alone.
    pub fn from_tokens(tokens: Vec<u32>) -> Prompt {
        Prompt {
            tokens,
            media: Vec::new(),
        }
    }

    /// Adds tokens at the end.
    pub fn push_tokens(&mut self, tokens: &[u32]) {
        self.tokens.extend_from_slice(tokens);
    }

    /// Adds another prompt at the end.
    pub fn append(&mut self, other: &Prompt) {
        let offset = self.len();
        self.tokens.extend_from_slice(&other.tokens);
        self.media.extend(other.media.iter().map(|placed| Placed {
            start: placed.start + offset,
            media: Arc::clone(&placed.media),
        }));
    }

    /// Adds a piece of media at the end.
    pub fn push_media(&mut self, media: Arc<Media>) {
        let start = self.tokens.len();
        self.tokens.extend(media.tokens());
        self.media.push(Placed { start, media });
    }

    /// The tokens, with the numbers of media rows in their places.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The media, in order.
    pub fn media(&self) -> &[Placed] {
        &self.media
    }

    /// The places it takes in a context.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The media whose rows include place `index`.
    pub fn media_at(&self, index: usize) -> Option<&Placed> {
        self.media
            .iter()
            .find(|placed| placed.start <= index && index < placed.end())
    }

    /// `index`, or the start of the media whose rows it falls among: where
    /// a cut may go without taking media apart.
    pub fn floor(&self, index: usize) -> usize {
        self.media_at(index).map_or(index, |placed| placed.start)
    }

    /// `index`, or the end of the media whose rows it falls among.
    pub fn ceil(&self, index: usize) -> usize {
        match self.media_at(index) {
            Some(placed) if placed.start < index => placed.end(),
            _ => index,
        }
    }

    /// The places `range` of the prompt, as a prompt of their own. Media that
    /// the range cuts through is left out, with its rows.
    pub fn slice(&self, range: std::ops::Range<usize>) -> Prompt {
        let (start, end) = (self.ceil(range.start), self.floor(range.end));
        if start >= end {
            return Prompt::default();
        }
        let mut out = Prompt::default();
        let mut at = start;
        for placed in &self.media {
            if placed.start < start || placed.end() > end {
                continue;
            }
            out.push_tokens(&self.tokens[at..placed.start]);
            out.push_media(Arc::clone(&placed.media));
            at = placed.end();
        }
        out.push_tokens(&self.tokens[at..end]);
        out
    }

    /// The first `head` places and the last `tail`, without what is between
    /// them. Media that either end cuts through is left out whole.
    pub fn cut(&self, head: usize, tail: usize) -> Prompt {
        let len = self.len();
        if head + tail >= len {
            return self.clone();
        }
        let mut out = self.slice(0..head);
        out.append(&self.slice(len - tail..len));
        out
    }

    /// Whether every number in it that stands for media is a row of a piece
    /// of media it holds, in its place.
    pub fn is_whole(&self) -> bool {
        let mut at = 0;
        for placed in &self.media {
            if placed.start < at || placed.end() > self.len() {
                return false;
            }
            if self.tokens[at..placed.start].iter().any(|&t| is_media(t)) {
                return false;
            }
            let rows = &self.tokens[placed.start..placed.end()];
            if !rows.iter().copied().eq(placed.media.tokens()) {
                return false;
            }
            at = placed.end();
        }
        !self.tokens[at..].iter().any(|&token| is_media(token))
    }
}

/// A piece of media in a context, and the rotary positions it takes there.
#[derive(Clone, Debug)]
pub(super) struct Span {
    pub start: usize,
    pub media: Arc<Media>,
    /// The rotary positions it takes, which may be fewer than its rows.
    pub positions: usize,
}

impl Span {
    pub fn end(&self) -> usize {
        self.start + self.media.len()
    }

    /// How many fewer rotary positions it takes than rows.
    pub fn lag(&self) -> usize {
        self.media.len() - self.positions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn media(rows: usize, id: u64) -> Arc<Media> {
        let layout = Layout::Grid {
            width: rows,
            height: 1,
        };
        Arc::new(Media::new(vec![0.5; rows * 4], 4, layout, id).unwrap())
    }

    #[test]
    fn rows_stand_as_numbers_no_vocabulary_has() {
        let a = media(6, 1);
        let b = media(6, 2);
        assert!(a.tokens().all(is_media));
        assert_ne!(
            a.tokens().collect::<Vec<_>>(),
            b.tokens().collect::<Vec<_>>()
        );
        // The rows of one image differ from each other.
        let rows: std::collections::HashSet<u32> = a.tokens().collect();
        assert_eq!(rows.len(), 6);
        assert!(!is_media(150_000));
    }

    #[test]
    fn media_must_be_whole_rows_of_its_shape() {
        let grid = Layout::Grid {
            width: 2,
            height: 3,
        };
        assert!(Media::new(vec![0.0; 24], 4, grid, 0).is_ok());
        assert!(Media::new(vec![0.0; 23], 4, grid, 0).is_err());
        assert!(Media::new(vec![0.0; 20], 4, grid, 0).is_err());
        assert!(Media::new(Vec::new(), 4, Layout::Line, 0).is_err());
        assert!(Media::new(vec![0.0; 4], 0, Layout::Line, 0).is_err());
    }

    #[test]
    fn an_image_takes_a_position_per_line_or_column() {
        let grid = Layout::Grid {
            width: 3,
            height: 2,
        };
        let image = Media::new(vec![0.0; 6], 1, grid, 0).unwrap();
        assert_eq!(image.positions(true), 3);
        assert_eq!(image.positions(false), 6);
        assert_eq!(image.axes(10)[4], [10, 11, 11, 0]);
        let sound = Media::new(vec![0.0; 3], 1, Layout::Line, 0).unwrap();
        assert_eq!(sound.positions(true), 3);
        assert_eq!(sound.axes(10)[2], [12; 4]);
    }

    #[test]
    fn a_framed_image_is_placed_as_hunyuan_places_it() {
        // Two lines of three rows (two squares and a newline), between a
        // first and a last row: eight rows, each a place of the sequence.
        let framed = Layout::Framed {
            width: 3,
            height: 2,
        };
        assert!(Media::new(vec![0.0; 7], 1, framed, 0).is_err());
        let image = Media::new(vec![0.0; 8], 1, framed, 0).unwrap();
        assert_eq!(image.positions(true), 8);
        let axes = image.axes(10);
        // The first and last rows count up in all four, as text does.
        assert_eq!((axes[0], axes[7]), ([10; 4], [17; 4]));
        // The rows between: their place, their column, their line, zero.
        assert_eq!(axes[1], [11, 0, 0, 0]);
        assert_eq!(axes[3], [13, 2, 0, 0]);
        assert_eq!(axes[5], [15, 1, 1, 0]);
    }

    #[test]
    fn cuts_leave_media_whole() {
        let mut prompt = Prompt::from_tokens(vec![1, 2]);
        prompt.push_media(media(4, 7));
        prompt.push_tokens(&[3, 4, 5]);
        prompt.push_media(media(3, 8));
        prompt.push_tokens(&[6]);
        assert_eq!(prompt.len(), 13);
        assert!(prompt.is_whole());
        assert_eq!((prompt.floor(4), prompt.ceil(4)), (2, 6));
        assert_eq!((prompt.floor(2), prompt.ceil(2)), (2, 2));
        // A head that ends in the first image leaves it out, and a tail that
        // starts in the second does too.
        let cut = prompt.cut(4, 3);
        assert_eq!(cut.tokens(), [1, 2, 6]);
        assert!(cut.is_whole());
        let cut = prompt.cut(6, 5);
        assert_eq!(cut.len(), 6 + 5);
        assert_eq!(cut.media().len(), 2);
        assert_eq!(cut.media()[1].start, 7);
        assert!(cut.is_whole());
        let slice = prompt.slice(3..13);
        assert_eq!(slice.tokens()[..3], [3, 4, 5]);
        assert!(slice.is_whole());
        // Numbers of media without the media are not whole.
        let bare = Prompt::from_tokens(prompt.tokens().to_vec());
        assert!(!bare.is_whole());
    }
}
