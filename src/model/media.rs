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
    /// MiniCPM-V 4.7's image: the whole of it and its slices on one canvas,
    /// with the rows of the markers between them, as its model places them
    /// (see [`Canvas`]).
    Canvas(Canvas),
    /// `height` lines of `width` rows each at one place of the sequence:
    /// SenseNova U1's image. Its model turns the first half of each head by
    /// that place and the second by the line and the column, counted from
    /// zero.
    Plane { width: usize, height: usize },
    /// A first row at a place of its own, and the rows after it all at the
    /// next place: CogVLM's image after its `boi` row, which its model's
    /// visual experts read.
    Joined,
}

/// The shape of a MiniCPM-V 4.7 image. Its rows are the whole image's,
/// `</image>`, and for each slice, line by line, `<slice>`, the slice's rows
/// and `</slice>`, with a line break after each line of slices but the
/// last. Then, where the text after the image starts with a line break, that
/// line break, which the model counts as part of the image.
///
/// The model places them on a canvas as wide as the slices side by side,
/// or as the whole image where there are none. The token before them,
/// `<image>`, is its origin. Every row takes the origin's time. The whole
/// image is spread over the canvas, and each slice fills its own cell. The
/// markers take the corners of what they close or open, and a line break
/// the right edge of its line. The text after them goes on from one past
/// the origin and the canvas's longer side, and a line break right after
/// them takes the origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Canvas {
    /// The rows of the whole image, across and down.
    pub overview: (usize, usize),
    /// The slices across and down, none where the image has none.
    pub slices: (usize, usize),
    /// The rows of a slice, across and down.
    pub slice: (usize, usize),
    /// Whether the last row is the line break after the image.
    pub newline: bool,
}

impl Canvas {
    /// The number of rows, where its sides are whole: an image of a row at
    /// least, and slices of a row at least where it has any.
    pub fn rows(&self) -> Option<usize> {
        let (gw, gh) = self.overview;
        let sliced = self.slices.0 * self.slices.1 > 0;
        if gw == 0 || gh == 0 || (sliced && (self.slice.0 == 0 || self.slice.1 == 0)) {
            return None;
        }
        let whole = gw.checked_mul(gh)?.checked_add(1)?;
        let count = self.slices.0.checked_mul(self.slices.1)?;
        let whole = whole.checked_add(usize::from(self.newline))?;
        if count == 0 {
            return Some(whole);
        }
        let each = self.slice.0.checked_mul(self.slice.1)?.checked_add(2)?;
        whole
            .checked_add(count.checked_mul(each)?)?
            .checked_add(self.slices.1 - 1)
    }

    /// The canvas's lines and columns.
    fn sides(&self) -> (usize, usize) {
        match self.slices.0 * self.slices.1 {
            0 => (self.overview.1, self.overview.0),
            _ => (self.slices.1 * self.slice.1, self.slices.0 * self.slice.0),
        }
    }

    /// The rotary positions it takes: the text after it goes on from one
    /// past the origin and its longer side.
    pub fn positions(&self) -> usize {
        let (lines, columns) = self.sides();
        lines.max(columns)
    }

    /// The positions of its rows, the origin `origin`: the time, the line,
    /// the column and a fourth number of zero.
    fn axes(&self, origin: u32) -> Vec<[u32; 4]> {
        let (lines, columns) = self.sides();
        let at =
            |line: usize, column: usize| [origin, origin + line as u32, origin + column as u32, 0];
        let (gw, gh) = self.overview;
        let (down, across) = (spread(gh, lines), spread(gw, columns));
        let mut out = Vec::with_capacity(self.rows().unwrap_or(0));
        for &line in &down {
            out.extend(across.iter().map(|&column| at(line, column)));
        }
        out.push(at(lines, columns));
        let (cols, rows) = self.slices;
        let (sw, sh) = self.slice;
        for k in 0..cols * rows {
            let (y, x) = (k / cols, k % cols);
            let (top, left) = (y * sh, x * sw);
            out.push(at(top, left));
            for line in 0..sh {
                out.extend((0..sw).map(|column| at(top + line, left + column)));
            }
            out.push(at(top + sh - 1, left + sw - 1));
            if x + 1 == cols && y + 1 < rows {
                out.push(at((y + 1) * sh - 1, cols * sw));
            }
        }
        if self.newline {
            out.push(at(0, 0));
        }
        out
    }
}

/// `count` places spread over `0..side`, as the model computes them:
/// `torch.linspace(0, side - 1, count)` in single precision, from the start
/// for the first half and from the end for the rest, rounded with halves to
/// even.
fn spread(count: usize, side: usize) -> Vec<usize> {
    if count <= 1 {
        return vec![0; count];
    }
    let end = side.saturating_sub(1) as f32;
    let step = end / (count - 1) as f32;
    (0..count)
        .map(|i| {
            let value = match i < count / 2 {
                true => step * i as f32,
                false => end - step * (count - i - 1) as f32,
            };
            value.round_ties_even() as usize
        })
        .collect()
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
    /// Rows a prompt puts before it, as many as its place asks for.
    lead: Option<Box<Lead>>,
}

/// Copies of a row that go before a piece of media, so that its first row
/// is one place short of a multiple of `align`. DeepSeek V4's model reads
/// places in fours, and pads the place before an image's start to that.
/// [`Prompt::push_media`] adds them, where the place is known.
#[derive(Clone, Debug, PartialEq)]
pub struct Lead {
    /// The row each copy repeats, as wide as the media's rows.
    pub row: Vec<f32>,
    /// The multiple of places the media's first row follows.
    pub align: usize,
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
            Layout::Grid { width, height } | Layout::Plane { width, height }
                if width.checked_mul(height) != Some(count) =>
            {
                return Err(Error::invalid(format!(
                    "{count} rows are not a grid of {width} by {height}"
                )));
            }
            Layout::Framed { width, height } if framed(width, height) != Some(count) => {
                return Err(Error::invalid(format!(
                    "{count} rows are not a grid of {width} by {height} and two more"
                )));
            }
            Layout::Canvas(canvas) if canvas.rows() != Some(count) => {
                return Err(Error::invalid(format!(
                    "{count} rows are not an image on a canvas of that shape"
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
            lead: None,
        })
    }

    /// The same, with rows that attend to each other both ways.
    pub fn together(self, together: bool) -> Media {
        Media { together, ..self }
    }

    /// The same, with copies of `row` before it in a prompt, as [`Lead`]
    /// says.
    pub fn with_lead(self, row: Vec<f32>, align: usize) -> Media {
        assert!(row.len() == self.width && align > 0, "a lead row is a row");
        let lead = Some(Box::new(Lead { row, align }));
        Media { lead, ..self }
    }

    /// The rows a prompt puts before it, if any.
    pub fn lead(&self) -> Option<&Lead> {
        self.lead.as_deref()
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
            Layout::Canvas(canvas) if grid => canvas.positions(),
            Layout::Plane { .. } if grid => 1,
            Layout::Joined if grid => self.len().min(2),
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
    /// and zero, in the order of HunYuan's sections. The rows of a plane
    /// share the time and give their line and column from zero.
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
            Layout::Canvas(canvas) => canvas.axes(first.saturating_sub(1)),
            Layout::Plane { width, .. } => (0..len)
                .map(|row| [first, (row / width) as u32, (row % width) as u32, 0])
                .collect(),
            Layout::Joined => (0..len)
                .map(|row| [first + u32::from(row > 0); 4])
                .collect(),
        }
    }

    /// The same MiniCPM-V 4.7 image without the line break after it, where
    /// the text after it does not start with one.
    pub fn without_newline(&self) -> Option<Media> {
        let canvas = self.canvas().filter(|canvas| canvas.newline)?;
        let layout = Layout::Canvas(Canvas {
            newline: false,
            ..canvas
        });
        let rows = self.rows[..self.rows.len() - self.width].to_vec();
        let media = Media::new(rows, self.width, layout, mix(self.id ^ 0x6e6c))
            .expect("one row fewer of a canvas is its shape without the line break");
        Some(media.together(self.together))
    }

    /// The canvas of a MiniCPM-V 4.7 image.
    pub fn canvas(&self) -> Option<Canvas> {
        match self.layout {
            Layout::Canvas(canvas) => Some(canvas),
            _ => None,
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

    /// Adds a piece of media at the end, after the rows of its [`Lead`].
    /// The place is that in the prompt, which is the place in a context
    /// that reads the prompt from its start.
    pub fn push_media(&mut self, media: Arc<Media>) {
        self.push_media_after(media, 0);
    }

    /// Like [`push_media`](Self::push_media), for a prompt that a context
    /// of `before` places will read after them.
    pub fn push_media_after(&mut self, media: Arc<Media>, before: usize) {
        if let Some(lead) = media.lead() {
            let place = before + self.tokens.len();
            let count = lead.align - 1 - place % lead.align;
            if count > 0 {
                let id = mix(media.id() ^ 0x6c65_6164 ^ count as u64);
                let pads = Media::new(lead.row.repeat(count), media.width(), Layout::Line, id)
                    .expect("copies of a row of the media's width");
                self.push_placed(Arc::new(pads));
            }
        }
        self.push_placed(media);
    }

    /// Adds a piece of media at the end, as it is.
    fn push_placed(&mut self, media: Arc<Media>) {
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

    /// The prompt in parts that are read one after another: each piece of
    /// media, and the tokens between them, at most `most` at a time.
    pub(super) fn runs(&self, most: usize) -> Vec<Run<'_>> {
        let tokens = |range: std::ops::Range<usize>| self.tokens[range].chunks(most);
        let (mut runs, mut at) = (Vec::new(), 0);
        for placed in &self.media {
            runs.extend(tokens(at..placed.start).map(Run::Tokens));
            runs.push(Run::Media(&placed.media));
            at = placed.end();
        }
        runs.extend(tokens(at..self.len()).map(Run::Tokens));
        runs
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

    /// The one piece of media in it, and the text around that: for a model
    /// whose decoder attends to media instead of reading it in its place.
    pub(crate) fn apart(&self) -> Result<(&Arc<Media>, Prompt)> {
        let [placed] = &self.media[..] else {
            return Err(Error::invalid(match self.media.len() {
                0 => "this model writes about a sound, and the prompt has none".to_string(),
                count => format!(
                    "this model attends to one piece of sound at a time, and the prompt has \
                     {count}. Its transcripts take sounds of any length"
                ),
            }));
        };
        let mut text = self.slice(0..placed.start);
        text.append(&self.slice(placed.end()..self.len()));
        Ok((&placed.media, text))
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

/// A part of a prompt. See [`Prompt::runs`].
pub(super) enum Run<'p> {
    Tokens(&'p [u32]),
    Media(&'p Arc<Media>),
}

impl Run<'_> {
    /// The places it takes in a context.
    pub fn places(&self) -> usize {
        match self {
            Run::Tokens(tokens) => tokens.len(),
            Run::Media(media) => media.len(),
        }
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

/// The rotary positions of some places of a text with `media`, as M-RoPE's
/// four numbers: a row of media is where its media placed it, and text at its
/// place less the lag of the media before it, in all four.
pub(super) fn axes(media: &[Span], places: std::ops::Range<usize>) -> Vec<[u32; 4]> {
    let mut axes = Vec::with_capacity(places.len());
    let mut lag = 0;
    // The first place that is left.
    let next = |axes: &Vec<[u32; 4]>| places.start + axes.len();
    for span in media {
        let text = next(&axes)..span.start.min(places.end);
        axes.extend(text.map(|place| [(place - lag) as u32; 4]));
        let rows = next(&axes)..span.end().min(places.end);
        if !rows.is_empty() {
            let all = span.media.axes(span.start - lag);
            axes.extend_from_slice(&all[rows.start - span.start..rows.end - span.start]);
        }
        lag += span.lag();
    }
    let text = next(&axes)..places.end;
    axes.extend(text.map(|place| [(place - lag) as u32; 4]));
    axes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_after_an_image_are_as_far_as_its_longer_side() {
        let image = |start: usize, width: usize, height: usize| {
            let rows = vec![0.5; width * height];
            let layout = Layout::Grid { width, height };
            let media = Arc::new(Media::new(rows, 1, layout, 3).unwrap());
            let positions = media.positions(true);
            Span {
                start,
                media,
                positions,
            }
        };
        // Two places, an image of six, three places, and one of four.
        let spans = [image(2, 3, 2), image(11, 2, 2)];
        let all = axes(&spans, 0..17);
        let text = |at: u32| [at; 4];
        let mut expected = vec![text(0), text(1)];
        expected.extend([[2, 2, 2, 0], [2, 2, 3, 0], [2, 2, 4, 0]]);
        expected.extend([[2, 3, 2, 0], [2, 3, 3, 0], [2, 3, 4, 0]]);
        expected.extend([text(5), text(6), text(7)]);
        expected.extend([[8, 8, 8, 0], [8, 8, 9, 0], [8, 9, 8, 0], [8, 9, 9, 0]]);
        expected.extend([text(10), text(11)]);
        assert_eq!(all, expected);
        for start in 0..17 {
            for end in start..=17 {
                assert_eq!(axes(&spans, start..end), all[start..end], "{start} {end}");
            }
        }
        assert_eq!(axes(&[], 3..5), [text(3), text(4)]);
    }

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
    fn a_canvas_places_its_rows_as_minicpm_v_4_7_does() {
        // The whole image 3 by 2 rows, 2 by 2 slices of 2 by 2 rows, and the
        // line break after the image. The places are those of the model's
        // `get_rope_index` for "A <image> ... \n B": `<image>` at 1 is the
        // origin, and "B" goes on at 6.
        let canvas = Canvas {
            overview: (3, 2),
            slices: (2, 2),
            slice: (2, 2),
            newline: true,
        };
        let image = Media::new(vec![0.0; 33], 1, Layout::Canvas(canvas), 0).unwrap();
        #[rustfmt::skip]
        let expected = [
            (1, 1), (1, 3), (1, 4), (4, 1), (4, 3), (4, 4), // the whole image
            (5, 5),                                         // </image>
            (1, 1), (1, 1), (1, 2), (2, 1), (2, 2), (2, 2), // <slice>, rows, </slice>
            (1, 3), (1, 3), (1, 4), (2, 3), (2, 4), (2, 4),
            (2, 5),                                         // a line break
            (3, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 2),
            (3, 3), (3, 3), (3, 4), (4, 3), (4, 4), (4, 4),
            (1, 1),                                         // the line break after
        ];
        let axes = image.axes(2);
        assert_eq!(axes.len(), expected.len());
        for (row, (&axes, &(line, column))) in axes.iter().zip(&expected).enumerate() {
            assert_eq!(axes, [1, line, column, 0], "row {row}");
        }
        assert_eq!(image.positions(true), 4);
        // Without the line break, one row fewer, and the same places.
        let cut = image.without_newline().unwrap();
        assert_eq!(cut.len(), 32);
        assert_eq!(cut.axes(2)[..], axes[..32]);
        assert_ne!(cut.id(), image.id());
        // Rows of another count are not that canvas.
        assert!(Media::new(vec![0.0; 34], 1, Layout::Canvas(canvas), 0).is_err());
    }

    #[test]
    fn a_canvas_spreads_its_whole_image_as_torch_linspace_does() {
        // 0, 1.5 and 3 round to 0, 2 and 3, halves to even.
        assert_eq!(spread(3, 4), vec![0, 2, 3]);
        assert_eq!(spread(1, 9), vec![0]);
        assert_eq!(spread(4, 4), vec![0, 1, 2, 3]);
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
