//! The blocks of an encoder of images, sounds or texts on a GPU.
//!
//! They are the blocks of a language model that reads both ways, so the
//! programs of `record.rs` run them. A few things differ:
//!
//! - Nothing is kept from one block to the next. Every block writes its keys and
//!   values to the cache of the same layer, which holds one image.
//! - The angles of the rope are given for each row, since the rows of an image
//!   turn by their line and by their column.
//! - In some blocks a row sees only a window of the image.
//! - Maps that follow some of the blocks may be steps of the same programs
//!   (`ends.rs`), and so may the convolutions before those of an encoder of sounds
//!   (`front.rs`).
//! - The rows of an image come and go in one batch, as many as it has patches.
//!   The buffers grow with the images. The blocks run a few at a time, so that
//!   no program keeps a slow device for long.
//!
//! The CPU does what comes before the first block and after the last one
//! (`media/vit.rs`, `model/encoder/card.rs`), but for large products (`maps.rs`).

use std::ops::Range;

use super::bind::bind_norm;
use super::cache::{DeviceCache, lock};
use super::conformer::{ConformerWeights, DeviceConformer, Sines, bind_after};
use super::ends::{DeviceEnd, EndWeights};
use super::fresh;
use super::front::{DeviceFront, FrontWeights};
use super::load::{Loaded, Loader};
use super::maps::{Opened, able};
use super::plan::{BLOCK, budget};
use super::record::{
    DeviceAttention, DeviceDense, DeviceFfn, DeviceLayer, DeviceMixer, Limits, NormKind,
};
use super::runner::Runner;
use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::gpu::{DeviceChoice, DeviceInfo};
use crate::kernels::Kernels;
use crate::model::config::{Activation, Config, LayerSpec, Rope};
use crate::model::weights::{Linear, Norm};
use crate::threads::ThreadPool;

/// Products of two numbers that one program does at most, unless a single
/// block has more. An RTX 4070 does so many in 40 milliseconds, and a card that is
/// 50 times slower in the two seconds that Windows gives a program.
const PRODUCTS: u64 = if cfg!(test) { 1 << 24 } else { 1 << 39 };

/// The buffers have room for a multiple of so many rows.
const ROWS: usize = 256;

/// What all blocks of an encoder have in common.
#[derive(Clone, Debug)]
pub(crate) struct BlocksShape {
    pub width: usize,
    pub heads: usize,
    /// Heads of keys and values, of which each may serve several of queries.
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Whether the norms are LayerNorm rather than RMS norms.
    pub layer_norm: bool,
    pub eps: f32,
    /// Whether each head's values are normalized, without gains.
    pub value_norm: bool,
    /// What the scores of attention are multiplied by.
    pub score_scale: f32,
    /// The steepest bias by distance on those scores (ALiBi). Zero for none.
    pub alibi: f32,
    /// Whether what a norm makes takes the place of the rows, so that the output of
    /// the half that reads it joins that.
    pub norms_stay: bool,
    pub activation: Activation,
    /// The sines of distances that a Conformer's maps make rows of.
    pub sines: Option<Sines>,
}

/// What the output of a half of a block goes through before it joins the rows.
#[derive(Clone, Copy)]
pub(crate) enum Scaled<'a> {
    /// An RMS norm with these gains.
    Norm(&'a [f32]),
    /// These gains alone.
    Gains(&'a [f32]),
    /// The same gain for all numbers.
    Times(f32),
    /// An RMS norm with these gains, each times a factor.
    NormTimes(&'a [f32], f32),
}

/// The weights of a block.
pub(crate) struct BlockWeights<'a> {
    /// The norms before attention and before the network, if there are any.
    pub norms: [Option<&'a Norm>; 2],
    pub q: &'a Linear,
    pub k: &'a Linear,
    pub v: &'a Linear,
    pub out: &'a Linear,
    /// The gains of RMS norms of the queries and of the keys, as many as a head
    /// is wide or as all of them are.
    pub qk_gains: [Option<&'a [f32]>; 2],
    pub up: &'a Linear,
    pub gate: Option<&'a Linear>,
    pub down: &'a Linear,
    /// What the output of attention and of the network goes through.
    pub after: [Option<Scaled<'a>>; 2],
    /// What the rows that the maps read and make are kept between.
    pub limits: Option<Limits>,
    /// What it has besides where it is a block of a Conformer. Attention and the network
    /// above are then what comes between the other parts.
    pub conformer: Option<ConformerWeights<'a>>,
}

/// What an encoder has besides its blocks, and those.
#[derive(Clone, Copy)]
pub(crate) struct Stages<'a> {
    /// The convolutions that make rows of a spectrogram.
    pub front: Option<&'a FrontWeights<'a>>,
    pub blocks: &'a [BlockWeights<'a>],
    /// What the rows go through after some of the blocks.
    pub ends: &'a [EndWeights<'a>],
}

impl<'a> Stages<'a> {
    /// Blocks with nothing before or after them.
    pub fn blocks(blocks: &'a [BlockWeights<'a>]) -> Stages<'a> {
        Stages {
            front: None,
            blocks,
            ends: &[],
        }
    }
}

/// What the blocks run over.
#[derive(Clone, Copy)]
pub(crate) enum Given<'a> {
    /// Rows.
    Rows(&'a [f32]),
    /// The lines of a spectrogram, for the convolutions before the blocks.
    Lines(&'a [f32]),
}

/// How the numbers of a head turn by the angles of their row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Turns {
    /// Not at all.
    None,
    /// All of them, each with its neighbor.
    Neighbors,
    /// Those in `span`, which has so many parts. The first half of each part
    /// turns with its second.
    Halves { span: Range<usize>, parts: usize },
}

impl BlockWeights<'_> {
    /// How wide its networks are, the wider one where there are two.
    fn n_ff(&self) -> usize {
        let first = self.conformer.as_ref().map_or(0, |w| w.first.up.rows);
        self.up.rows.max(first)
    }
}

impl Turns {
    /// How many numbers of a head turn.
    pub fn count(&self, head_dim: usize) -> usize {
        match self {
            Turns::None => 0,
            Turns::Neighbors => head_dim,
            Turns::Halves { span, .. } => span.len(),
        }
    }

    /// The numbers of a head as the shaders take them: first those that turn,
    /// where the first half turns with the second, and then the others. `None`
    /// where they are in that order already.
    ///
    /// Queries and keys may both be put in another order, as that changes no
    /// score. So one shader does for every kind of rope.
    fn order(&self, head_dim: usize) -> Option<Vec<usize>> {
        let Turns::Halves { span, parts } = self else {
            return None;
        };
        let part = span.len() / parts;
        let half = part / 2;
        let starts = (0..*parts).map(|number| span.start + number * part);
        let firsts: Vec<usize> = starts.flat_map(|start| start..start + half).collect();
        let seconds = firsts.iter().map(|first| first + half);
        let still = (0..head_dim).filter(|number| !span.contains(number));
        let order: Vec<usize> = firsts.iter().copied().chain(seconds).chain(still).collect();
        let sorted = order.iter().enumerate().all(|(at, number)| at == *number);
        (!sorted).then_some(order)
    }
}

/// What a pass over some of the blocks is given besides the rows.
pub(crate) struct BlocksPass<'a> {
    pub blocks: Range<usize>,
    /// The cosine and the sine of each pair of numbers of a head that turn, for
    /// each row.
    pub angles: &'a [f32],
    /// The rows that a row sees in the blocks that do not see all of them. It
    /// sees itself at least.
    pub sees: &'a dyn Fn(usize) -> Range<usize>,
    /// The blocks whose rows are wanted.
    pub taps: &'a [usize],
}

/// The blocks of an encoder on a device.
pub(crate) struct DeviceBlocks {
    runner: Runner,
    /// The keys and values of the block that runs.
    cache: DeviceCache,
    turns: Turns,
    /// Which blocks see only a part of the rows.
    windowed: Vec<bool>,
    /// What decides how much memory each row takes.
    widths: Widths,
    /// How many ends there are.
    ends: usize,
    /// Bytes that have to stay free on the device.
    spare: u64,
    /// Whether the device failed in the middle of a run.
    failed: bool,
}

/// What decides how much memory each row takes.
#[derive(Clone, Copy)]
struct Widths {
    /// The width of the rows, and that of the widest network of a block.
    rows: usize,
    n_ff: usize,
    /// How many numbers the ends make of each row that they read.
    made: usize,
    /// Numbers of a row that the other parts of a Conformer's block have at once.
    more: usize,
    /// Numbers that the convolutions before the blocks have at once, however many rows
    /// there are.
    fixed: usize,
}

impl Widths {
    /// Bytes that the buffers for `count` rows take, reckoned from the widest of them
    /// and from what the ends make of each row, which is there twice.
    fn bytes(&self, count: usize) -> u64 {
        let row = 10 * self.rows + 3 * self.n_ff + 2 * self.made + self.more;
        4 * (count * row + self.fixed) as u64
    }
}

/// The blocks of an encoder and the ends after some of them as a device takes them,
/// before they are loaded there.
struct Bound {
    config: Config,
    /// How many numbers of a head turn.
    turning: usize,
    loader: Loader<'static>,
    layers: Vec<DeviceLayer>,
    ends: Vec<DeviceEnd>,
    sines: Option<Sines>,
    front: Option<DeviceFront>,
    widths: Widths,
}

impl Bound {
    fn new(
        file: &Gguf,
        shape: &BlocksShape,
        Stages {
            front,
            blocks,
            ends,
        }: Stages<'_>,
        (turns, windowed): (&Turns, &[bool]),
    ) -> Bound {
        let mut spec = LayerSpec::plain(shape.heads, shape.kv_heads, shape.head_dim);
        spec.rope_dims = turns.count(shape.head_dim);
        spec.attention_scale = shape.score_scale;
        let mut config = Config::plain(
            file,
            "clip",
            0,
            0,
            shape.width,
            vec![spec.clone(); blocks.len()],
        );
        config.causal = false;
        config.layer_norm = shape.layer_norm;
        config.norm_eps = shape.eps;
        config.value_norm = shape.value_norm;
        config.alibi = shape.alibi;
        config.norm_residual = shape.norms_stay.then_some(1.0);
        config.activation = shape.activation;
        if *turns == Turns::Neighbors {
            config.rope = Rope::Pairs;
        }
        let mut loader = Loader::default();
        let order = turns.order(shape.head_dim);
        let layers = blocks.iter().zip(windowed).map(|(weights, windowed)| {
            let layer = bind_block(&mut loader, &spec, weights, order.as_deref());
            DeviceLayer {
                windowed: *windowed,
                ..layer
            }
        });
        let layers: Vec<DeviceLayer> = layers.collect();
        let conformers = layers.iter().filter_map(|layer| layer.conformer.as_deref());
        let more = conformers.map(|conformer| conformer.widths(spec.q_dim(), ROWS).iter().sum());
        let front = front.map(|front| DeviceFront::bind(&mut loader, front));
        let (fixed, before) = front.as_ref().map_or((0, 0), DeviceFront::widths);
        let widths = Widths {
            fixed,
            rows: shape.width,
            n_ff: blocks.iter().map(BlockWeights::n_ff).max().unwrap_or(0),
            made: ends.iter().map(EndWeights::made).sum(),
            more: more.max().unwrap_or(0) + shape.sines.map_or(0, |sines| sines.width) + before,
        };
        Bound {
            layers,
            turning: spec.rope_dims,
            ends: ends.iter().map(|end| end.bind(&mut loader)).collect(),
            sines: shape.sines,
            front,
            widths,
            config,
            loader,
        }
    }

    /// Whether a device has room for it, for `rows` rows at once and for `spare` bytes
    /// more.
    fn fits(&self, info: &DeviceInfo, rows: usize, spare: u64) -> bool {
        let weights = self.loader.total(BLOCK, info.backend == "Metal");
        weights + self.widths.bytes(rows) + spare <= budget(info)
    }
}

impl DeviceBlocks {
    /// Whether a device of `choice` has room for such blocks, for `rows` rows at once
    /// and for `spare` bytes more. `None` where there is none that runs encoders.
    /// Whether one has matrix units is not known before it is opened.
    pub fn have_room(
        file: &Gguf,
        (choice, spare): (&DeviceChoice, u64),
        shape: &BlocksShape,
        blocks: &[BlockWeights<'_>],
        (turns, windowed): (&Turns, &[bool]),
        rows: usize,
    ) -> Option<bool> {
        let devices = able(choice);
        if devices.is_empty() {
            return None;
        }
        let bound = Bound::new(file, shape, Stages::blocks(blocks), (turns, windowed));
        Some(devices.iter().any(|info| bound.fits(info, rows, spare)))
    }

    /// Loads the `stages` of an encoder onto a device of `choice` that has matrix units
    /// and room for them, for images of `rows` rows, and for `spare` bytes more. `None`
    /// where there is none. All of them have to be ones that [run](EndWeights::runs)
    /// there.
    pub fn open(
        file: &Gguf,
        opened: &mut Opened,
        (choice, spare): &(DeviceChoice, u64),
        shape: &BlocksShape,
        stages: Stages<'_>,
        (turns, windowed): (Turns, Vec<bool>),
        rows: usize,
    ) -> Result<Option<DeviceBlocks>> {
        let devices = able(choice);
        if devices.is_empty() {
            return Ok(None);
        }
        let bound = Bound::new(file, shape, stages, (&turns, &windowed));
        let rows = rows.next_multiple_of(ROWS);
        let fits = |info: &&DeviceInfo| bound.fits(info, rows, *spare);
        // Whether a device has matrix units is known once it is open. An image is
        // many rows, and the ends only have shaders for those units.
        let mut found = None;
        for info in devices.iter().filter(fits) {
            let device = opened.device(info)?;
            if lock(&device).multiplies_matrices() {
                found = Some((device, info));
                break;
            }
        }
        let Some(device) = found else {
            return Ok(None);
        };
        let map = file.mapping();
        let (turning, widths) = (bound.turning, bound.widths);
        let parts = (bound.config, bound.loader, bound.layers, bound.ends);
        let made = (bound.sines, bound.front);
        let runner = Runner::of_blocks(device, map, parts, made, (rows, turning))?;
        // What was read of the file to copy it is not needed here any more.
        map.forget();
        Ok(Some(DeviceBlocks {
            cache: runner.new_cache(),
            runner,
            turns,
            windowed,
            widths,
            ends: stages.ends.len(),
            spare: *spare,
            failed: false,
        }))
    }

    /// Whether these blocks can run with such a rope, and with so many that see
    /// only a part of the rows.
    pub fn takes(&self, turns: &Turns, windowed: &[bool]) -> bool {
        self.turns == *turns && self.windowed == windowed
    }

    /// Whether they were loaded with so many ends, and can run those.
    pub fn has_ends(&self, count: usize) -> bool {
        self.ends == count
    }

    /// How many blocks there are, and how wide their rows are.
    pub fn count(&self) -> usize {
        self.windowed.len()
    }

    pub fn width(&self) -> usize {
        self.widths.rows
    }

    /// The device that they run on.
    pub fn info(&self) -> &DeviceInfo {
        self.runner.info()
    }

    /// Whether it has failed, so that it is not to be asked again.
    pub fn has_failed(&self) -> bool {
        self.failed
    }

    /// Runs blocks over `x`, the rows of an image, in place. Returns the block
    /// that comes next. That is one before their end where the device failed or
    /// has no room for so many rows, and `x` has what that block reads. `tap` is
    /// called with the rows after each of the blocks `pass.taps`.
    pub fn run(
        &mut self,
        x: &mut [f32],
        pass: &BlocksPass<'_>,
        tap: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<usize> {
        let blocks = pass.blocks.clone();
        let Ok((count, at_once)) = self.start(Given::Rows(x), pass, None) else {
            return Ok(blocks.start);
        };
        // The block that runs next, and the one that `x` is for.
        let (mut first, mut taken) = (blocks.start, blocks.start);
        while first < blocks.end {
            let tapped = (first..blocks.end).find(|block| pass.taps.contains(block));
            let stop = tapped.map_or(blocks.end, |block| block + 1);
            let part = first..(first + at_once).min(stop);
            let ends = (first == blocks.start, part.end == stop);
            first = part.end;
            if self.runner.run_part((count, 0), part, ends).is_err() {
                self.failed = true;
                return Ok(taken);
            }
            if ends.1 {
                self.runner.take_rows(x);
                taken = stop;
                if let Some(block) = tapped {
                    tap(block, x)?;
                }
            }
        }
        Ok(taken)
    }

    /// Runs all blocks over what an encoder is given, and returns what each of the ends
    /// made of the rows. `order` has all rows in the order in which they stand side by
    /// side there. The ends read the first `joined` of them.
    ///
    /// `None` where the device failed, has no room for so many rows, or cannot hold
    /// one of the results. Then the CPU has to begin anew.
    pub fn run_to_ends(
        &mut self,
        given: Given<'_>,
        pass: &BlocksPass<'_>,
        (order, joined): (Option<&[usize]>, usize),
        with: (&ThreadPool, &Kernels),
    ) -> Option<Vec<Vec<f32>>> {
        self.run_all(given, pass, (order, joined))?;
        let ends = 0..self.ends;
        let made = ends.map(|number| self.runner.take_end(number, joined, with));
        let made: Option<Vec<Vec<f32>>> = made.collect();
        if made.is_none() {
            // The CPU does the ends from now on.
            self.ends = 0;
        }
        made
    }

    /// The same for the rows that come out of the last block.
    pub fn run_through(&mut self, given: Given<'_>, pass: &BlocksPass<'_>) -> Option<Vec<f32>> {
        let count = self.run_all(given, pass, (None, 0))?;
        let mut rows = vec![0.0; count * self.width()];
        self.runner.take_rows(&mut rows);
        Some(rows)
    }

    /// Runs all blocks of `pass`, and the ends where they read some of the rows. Returns how
    /// many rows there are, or `None` where it did not go to the end.
    fn run_all(
        &mut self,
        given: Given<'_>,
        pass: &BlocksPass<'_>,
        (order, joined): (Option<&[usize]>, usize),
    ) -> Option<usize> {
        let (count, at_once) = self.start(given, pass, order).ok()?;
        let (mut first, end) = (pass.blocks.start, pass.blocks.end);
        while first < end {
            let part = first..(first + at_once).min(end);
            let ends = (first == pass.blocks.start, part.end == end);
            first = part.end;
            if self.runner.run_part((count, joined), part, ends).is_err() {
                self.failed = true;
                return None;
            }
        }
        Some(count)
    }

    /// Makes room for what is given and writes it to the device, rows in an `order` where
    /// there is one. Returns how many rows it is or becomes, and how many blocks a program
    /// is to run.
    fn start(
        &mut self,
        given: Given<'_>,
        pass: &BlocksPass<'_>,
        order: Option<&[usize]>,
    ) -> Result<(usize, usize)> {
        let (count, _) = self.runner.counts(given);
        if count == 0 {
            return Err(Error::unsupported("this input, on a GPU"));
        }
        let config = self.runner.config();
        let spec = &config.layers[0];
        let (width, turning) = (config.n_embd, spec.rope_dims);
        // What a block takes: its maps for every row, and a score and a sum for
        // every two rows and every number of the queries and values.
        let maps = width * (2 * spec.q_dim() + 2 * spec.kv_dim() + 3 * self.widths.n_ff);
        let products = count as u64 * (maps + 2 * count * spec.q_dim()) as u64;
        let at_once = (PRODUCTS / products.max(1)).clamp(1, 1 << 16) as usize;

        let room = self.runner.batch();
        if count > room {
            let more = count.next_multiple_of(ROWS);
            let bytes = |rows: usize| self.widths.bytes(rows);
            let taken = bytes(more) - bytes(room) + self.spare;
            let now = fresh(std::slice::from_ref(self.runner.info()));
            if now.first().is_none_or(|info| taken > budget(info)) {
                return Err(Error::unsupported("an image of so many rows, on a GPU"));
            }
            self.runner.reserve(more, turning)?;
        }
        self.cache.reserve(0, count)?;
        self.runner
            .write_rows(&self.cache, (given, pass.angles), order, pass.sees)?;
        Ok((count, at_once))
    }
}

/// Adds the weights of a block to what is to be loaded. `order` is the order of
/// the numbers of a head that the rope asks for, if it is not that of the file.
fn bind_block(
    loader: &mut Loader,
    spec: &LayerSpec,
    w: &BlockWeights<'_>,
    order: Option<&[usize]>,
) -> DeviceLayer {
    let width = spec.head_dim;
    // The numbers of all heads of `rows` in that order.
    let ordered = |order: &[usize], rows: usize| -> Vec<usize> {
        let heads = (0..rows).step_by(width);
        heads
            .flat_map(|head| order.iter().map(move |number| head + number))
            .collect()
    };
    let turned = |loader: &mut Loader, map: &Linear| match order {
        Some(order) => loader.gathered(map, ordered(order, map.rows)),
        None => loader.matrix(map),
    };
    let (q, k) = (turned(loader, w.q), turned(loader, w.k));
    let norm = |loader: &mut Loader, gains: Option<&[f32]>| {
        let gains = gains?;
        let kind = match gains.len() == width {
            true => NormKind::Head,
            false => NormKind::Row,
        };
        let loaded = match order {
            Some(order) => {
                let ordered = ordered(order, gains.len());
                let values = ordered.iter().map(|&number| gains[number]);
                loader.floats(&values.collect::<Vec<f32>>())
            }
            None => loader.floats(gains),
        };
        Some((loaded, kind))
    };
    let [q_gains, k_gains] = w.qk_gains;
    let (q_norm, k_norm) = (norm(loader, q_gains), norm(loader, k_gains));
    let v: Loaded = loader.matrix(w.v);
    DeviceLayer {
        // All blocks have the cache of layer 0, and none has another one after
        // it that takes its norm apart.
        index: 0,
        spec: spec.clone(),
        rope_kind: 0,
        attn_norm: w.norms[0].map(|norm| bind_norm(loader, norm)),
        mixer: DeviceMixer::Attention(DeviceAttention {
            q,
            kv: Some((k, Some(v))),
            q_norm,
            k_norm,
            gate: None,
            sinks: None,
            out: loader.matrix(w.out),
        }),
        beside: None,
        attn_after: bind_after(loader, w.after[0], w.out.rows),
        ffn_norm: w.norms[1].map(|norm| bind_norm(loader, norm)),
        ffn: Some(DeviceFfn::Dense(DeviceDense {
            gate: w.gate.map(|gate| loader.matrix(gate)),
            up: loader.matrix(w.up),
            down: loader.matrix(w.down),
        })),
        ffn_after: bind_after(loader, w.after[1], w.down.rows),
        attn_apart: None,
        ffn_apart: None,
        state: 0,
        per_layer: None,
        output_scale: None,
        altup: None,
        direction: None,
        windowed: false,
        limits: w.limits.map(Box::new),
        conformer: w
            .conformer
            .as_ref()
            .map(|w| Box::new(DeviceConformer::bind(loader, w))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rope_of_any_kind_becomes_halves() {
        assert_eq!(Turns::None.order(8), None);
        assert_eq!(Turns::Neighbors.order(8), None);
        let halves = |span: Range<usize>, parts| Turns::Halves { span, parts };
        assert_eq!(halves(0..8, 1).order(8), None);
        // Two parts, each with halves of its own.
        let order = halves(0..8, 2).order(8).unwrap();
        assert_eq!(order, [0, 1, 4, 5, 2, 3, 6, 7]);
        // Numbers that do not turn come last.
        let order = halves(2..6, 1).order(8).unwrap();
        assert_eq!(order, [2, 3, 4, 5, 0, 1, 6, 7]);
        assert_eq!(halves(0..4, 1).order(8), None);
        assert_eq!(halves(2..6, 1).count(8), 4);
    }
}
