//! Some layers of a model on one GPU.
//!
//! A [`Runner`] holds the layers, the buffers they work in, and the programs
//! they are recorded as. A program is recorded once for each number of rows,
//! and used again for every token. What changes from batch to batch is in
//! memory that the CPU writes before it starts one: where the rows stand, the
//! rotary tables, and the tokens or what the first layer reads.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::adapters::{Adding, room_between};
use super::bind::{bind_altup, bind_altup_layer, bind_inputs, bind_layer, bind_norm};
use super::blocks::Given;
use super::cache::{DeviceCache, LayerShape, SharedDevice, lock};
use super::conformer::Sines;
use super::ends::{self, DeviceEnd, Made};
use super::finish_logits;
use super::front::DeviceFront;
use super::load::Loader;
use super::maps::{SharedHalves, read_tiles};
use super::mixers::DeviceMamba;
use super::record::{
    DeviceEmbedding, DeviceFfn, DeviceLayer, DeviceMixer, DeviceModel, DeviceOutput, FEW,
    MOST_EXPERT_TILE, RANGES, Recorder, Scratch, Shape, TOP, Wanted, argument_bytes, context_parts,
    expert_slots, expert_tile, kept_floats, padded, tiled_heads, top_pairs,
};
use super::states::StateLayout;
use crate::error::Result;
use crate::gguf::Mapping;
use crate::gpu::program::{Compiled, Place, Program, Span};
use crate::gpu::{self, Backend, DeviceInfo, DeviceKind, Feature};
use crate::kernels::Kernels;
use crate::model::Model;
use crate::model::config::Config;
use crate::model::forward::Each;
use crate::model::kv::CacheType;
use crate::model::media::is_media;
use crate::model::rope::RopeTables;
use crate::threads::ThreadPool;

/// Programs that are kept for the next time.
const KEPT_PROGRAMS: usize = 24;

/// A copy of the logits that takes longer than this is done in pieces, while
/// the rest is computed.
const SLOW_COPY: Duration = Duration::from_micros(150);
const PIECES: usize = 4;

/// Steps of one row that each shape of the products with one vector is timed
/// on in a turn, and the turns.
const TUNING_STEPS: usize = 8;
const TUNING_TURNS: usize = 3;

/// The shape of products with one vector, chosen by timing the steps of one
/// row that generate tokens.
///
/// More workgroups keep more loads going on one card and run out of room on
/// another: on an RTX 5060 Ti, workgroups of two rows made Granite 4.0 H 1B
/// generate 13 percent faster than workgroups of four, and on an RTX 3060
/// they made Phi-4-mini generate 79 tokens per second where four made 104.
/// Timing the products alone at load chose wrong for some models, since a
/// token is more than its products. So the first steps of one row take turns
/// in each shape, eight at a time, and the shape with the faster step stays.
/// Both shapes sum each row the same way, so the tokens are the same.
struct Tuning {
    shapes: [u32; 2],
    /// The shape that runs now, steps timed in this turn, turns taken.
    now: usize,
    steps: usize,
    turns: usize,
    /// The fastest step of each shape.
    best: [Duration; 2],
}

impl Tuning {
    /// Timing between workgroups of `alone` rows and of `at_once`, where the
    /// backend offers both.
    fn new(alone: u32, at_once: u32) -> Option<Tuning> {
        (alone != at_once).then_some(Tuning {
            shapes: [alone, at_once],
            now: 0,
            steps: 0,
            turns: 0,
            best: [Duration::MAX; 2],
        })
    }

    /// The shape that comes next, when the turn that is about to end is the first.
    /// It has never run then.
    fn next_new(&self) -> Option<u32> {
        let ends = self.turns == 0 && self.steps + 1 == TUNING_STEPS;
        ends.then_some(self.shapes[1])
    }

    /// Takes a step's time. The shape to record programs with from now on,
    /// when it changes, and whether that is the end of the timing.
    fn took(&mut self, took: Duration) -> Option<(u32, bool)> {
        self.best[self.now] = self.best[self.now].min(took);
        self.steps += 1;
        if self.steps < TUNING_STEPS {
            return None;
        }
        self.steps = 0;
        self.turns += 1;
        if self.turns < TUNING_TURNS {
            self.now ^= 1;
            return Some((self.shapes[self.now], false));
        }
        // The second shape stays where it is clearly faster.
        let faster = self.best[1].as_secs_f64() < 0.95 * self.best[0].as_secs_f64();
        Some((self.shapes[usize::from(faster)], true))
    }
}

/// Where a row of a batch stands, as the shaders read it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Row {
    table: u64,
    stride: u32,
    position: u32,
    /// One past the last position that the row sees: the next one, or the
    /// end of its part where rows attend both ways.
    end: u32,
    temperature: f32,
    /// The first position that it sees: where its text begins in a batch of
    /// several, or its part of the image in a block of an encoder that sees no
    /// more. Zero elsewhere.
    first: u32,
}

/// Where a row of a batch stands in its conversation, as the shaders of the
/// convolutions and recurrent blocks read it (`states.glsl`).
#[repr(C)]
#[derive(Clone, Copy)]
struct Part {
    /// Where the conversation's states are.
    states: u64,
    /// The row of the batch where its rows begin, and how many there are.
    first: u32,
    count: u32,
    position: u32,
    spare: u32,
}

/// One conversation's rows in a batch.
pub struct Rows<'a> {
    pub cache: &'a mut DeviceCache,
    pub first_position: usize,
    pub tokens: &'a [u32],
    /// Rows of floats in the places of their embeddings, or none. Those of media
    /// may have more in them, for deepstack blocks.
    pub embeddings: &'a [f32],
    /// Whether they attend to each other both ways, as the rows of Gemma 3's
    /// images do.
    pub together: bool,
    /// Where the texts end that the rows are, if they are several which know
    /// nothing of each other. Empty for rows of one conversation.
    pub texts: &'a [usize],
}

/// What the first layer reads.
#[derive(Clone, Copy)]
pub enum Input<'a> {
    /// The embeddings of the rows' tokens, which the device makes.
    Tokens,
    Rows(&'a [f32]),
}

/// What a batch is evaluated for.
pub enum Goal<'a> {
    State,
    /// Logits of the last `n` rows, up to [`FEW`], row after row.
    Logits(usize, &'a mut [f32]),
    /// The same, where only the [`TOP`] most likely tokens of each row have
    /// theirs and the others negative infinity. Only for a runner that
    /// [`picks_top`](Runner::picks_top).
    Top(usize, &'a mut [f32]),
    /// The normalized final hidden state of every row.
    Hidden(Each<'a>),
    /// Logits of these rows, or of all, one after the other.
    Each(Option<&'a [usize]>, Each<'a>),
    /// What the next layer reads, which [`Runner::take_rows`] then gives.
    Through,
}

/// A program, and the memory of its arguments.
struct Recorded {
    compiled: Compiled,
    arguments: Span,
    /// When it was used last.
    used: u64,
}

/// The memory that batches of up to so many rows work in.
#[derive(Default)]
struct Buffers {
    /// The most rows of a batch, and of one whose hidden state is read after the last
    /// layer.
    batch: usize,
    shown: usize,
    scratch: Scratch,
    /// Memory that the scratch buffers are in.
    blocks: Vec<Span>,
    rope_starts: Vec<usize>,
    /// Where the CPU writes what the first layer reads: the hidden state
    /// itself, or memory that is copied there when the CPU cannot write to
    /// that. Then the same times the first gains, for a few rows.
    written: [Span; 2],
    copied: bool,
    /// Whether the logits cross a slow bus, and whether the most likely tokens
    /// are found on the device where sampling needs no more of them.
    slow: bool,
    picks_top: bool,
}

impl Buffers {
    /// The memory for batches of up to `batch` rows, and `shown` where their hidden
    /// state is read after the last layer. `turning` are the elements that rotate under
    /// each set of rotary settings.
    fn new(
        device: &mut dyn Backend,
        model: &DeviceModel,
        (shown, batch): (usize, usize),
        turning: &[usize],
        place: (&DeviceInfo, bool, &StateLayout),
    ) -> Result<Buffers> {
        let mut buffers = Buffers {
            batch,
            shown,
            ..Buffers::default()
        };
        match buffers.allocate(device, model, turning, place) {
            Ok(()) => Ok(buffers),
            // What was found goes again where there is no room for the rest.
            Err(error) => {
                buffers.free(device);
                Err(error)
            }
        }
    }

    fn free(&mut self, device: &mut dyn Backend) {
        for block in self.blocks.drain(..) {
            device.free(block);
        }
    }

    fn allocate(
        &mut self,
        device: &mut dyn Backend,
        model: &DeviceModel,
        turning: &[usize],
        (info, matrices, layout): (&DeviceInfo, bool, &StateLayout),
    ) -> Result<()> {
        let batch = self.batch;
        let config = &model.config;
        let d = padded(config.n_embd);
        let few = batch.min(FEW);
        let when = |wanted: bool, floats: usize| if wanted { floats } else { 0 };
        let sizes = Sizes::new(model, batch, matrices);
        let block = device.allocate(sizes.bytes(), Place::Device)?;
        self.blocks.push(block);
        let mut scratch = sizes.place(&block);

        // What the CPU writes.
        let mut rope_floats = 0;
        for dims in turning {
            self.rope_starts.push(rope_floats);
            rope_floats += batch * dims;
        }
        let embeds = model.embedding.is_some();
        let row_floats = batch * size_of::<Row>() / 4;
        let part_floats = batch * size_of::<Part>() / 4;
        // Where the device makes the embeddings, rows of floats may still take
        // the place of some, which the CPU writes.
        let upload_sizes = [
            row_floats,
            when(model.layers.iter().any(|layer| layer.windowed), row_floats),
            batch,
            rope_floats,
            batch * d,
            few * d,
            when(!layout.is_empty(), part_floats),
            batch * given_inputs(model),
            batch * d * deepstack_layers(model).count(),
            model
                .front
                .as_ref()
                .map_or(0, |front| front.floats_for(batch)),
        ];
        let upload = device.allocate(total_bytes(&upload_sizes), Place::Upload)?;
        self.blocks.push(upload);
        let [
            rows,
            windows,
            tokens,
            tables,
            written,
            gained,
            parts,
            embedded,
            deepstack,
            lines,
        ] = cut(&upload, upload_sizes);
        (scratch.rows, scratch.windows) = (rows, windows);
        (scratch.tokens, scratch.rope) = (tokens, tables);
        (scratch.parts, scratch.embedded) = (parts, embedded);
        (scratch.deepstack, scratch.lines) = (deepstack, lines);
        scratch.layer_rows = batch;
        let copied = embeds || !device.upload_is_local();
        match copied {
            false => (scratch.x, scratch.gained) = (written, gained),
            true => {
                let x_sizes = [batch * d, few * d];
                let x = device.allocate(total_bytes(&x_sizes), Place::Device)?;
                self.blocks.push(x);
                [scratch.x, scratch.gained] = cut(&x, x_sizes);
            }
        }
        (self.written, self.copied) = ([written, gained], copied && !embeds);
        // Products read whole groups of 32. What fills the rows of the hidden state up is
        // zero from here on, since nobody writes there.
        if config.n_embd % 32 != 0 {
            let mut program = Program::new();
            for rows in [written, gained, scratch.x, scratch.gained] {
                program.clear(rows);
            }
            device.run(&program)?;
        }

        // What the CPU reads: what the output makes, or the hidden state itself
        // where other layers follow elsewhere.
        let last = model.output.is_some();
        let [_, _, ends] = ends::sizes(model, batch);
        let shown = match last {
            true => self.shown,
            false => batch,
        };
        let output = when(last, few * config.n_vocab).max(shown * d).max(ends);
        if last {
            scratch.output = device.allocate(float_bytes(output), Place::Device)?;
            self.blocks.push(scratch.output);
        }
        // What workgroups that share a long context leave for each other. Their counts
        // are zero before and after every step.
        if gpu::has(info, Feature::SharedContext) {
            let cores = device.cores();
            let heads = |layer: &DeviceLayer| (layer.spec.n_head, layer.spec.head_dim);
            let kept = |(heads, dim): (usize, usize)| match context_parts(cores, heads) {
                1 => 0,
                parts => few * heads * parts * kept_floats(dim),
            };
            let kept = model.layers.iter().map(heads).map(kept).max().unwrap_or(0);
            let most = model.layers.iter().map(|layer| layer.spec.n_head).max();
            let sizes = [kept, when(kept > 0, few * most.unwrap_or(0))];
            if kept > 0 {
                let block = device.allocate(total_bytes(&sizes), Place::Device)?;
                self.blocks.push(block);
                [scratch.kept, scratch.counts] = cut(&block, sizes);
                let zeros = vec![0; scratch.counts.bytes as usize];
                device.write(&scratch.counts, &zeros)?;
                device.end_writes();
            }
        }
        // The sines of the distances between as many rows, which stay the same.
        if let Some(sines) = &model.sines {
            let bytes = sines.table(batch);
            scratch.sines = device.allocate(bytes.len() as u64, Place::Device)?;
            self.blocks.push(scratch.sines);
            device.write(&scratch.sines, &bytes)?;
            device.end_writes();
        }
        scratch.seen = scratch.output;
        if !device.unified() {
            scratch.seen = device.allocate(float_bytes(output), Place::Readback)?;
            self.blocks.push(scratch.seen);
        }
        if last && !device.unified() {
            let logits = scratch.output.floats(0, config.n_vocab.min(output));
            self.slow = copy_time(device, logits, scratch.seen)? > SLOW_COPY;
        }
        // The lists of the most likely tokens, where the logits are slow to
        // read, and in tests on any device that has the kernel. Logits that
        // the CPU turns into others keep their order only through the plain
        // ones.
        self.picks_top = (self.slow || cfg!(test))
            && last
            && config.logit_sigmoid.is_none()
            && gpu::has(info, Feature::Top);
        if self.picks_top {
            let (first, second) = top_pairs(config.n_vocab);
            let sizes = [2 * FEW * first, 2 * FEW * second];
            let block = device.allocate(total_bytes(&sizes), Place::Device)?;
            self.blocks.push(block);
            let [a, b] = cut(&block, sizes);
            scratch.top = [a, b];
        }
        self.scratch = scratch;
        Ok(())
    }
}

/// Runs some layers of a model on a device.
pub struct Runner {
    device: SharedDevice,
    info: DeviceInfo,
    model: DeviceModel,
    buffers: Buffers,
    subgroup: u32,
    matrices: bool,
    at_once: usize,
    most_across: usize,
    most_expert_tile: usize,
    rows_at_once: u32,
    rows_alone: u32,
    matvec_subgroups: u32,
    fuses_recurrent: bool,
    mixes_experts: bool,
    batches_vectors: bool,
    adds_expert_biases: bool,
    shares_queries: bool,
    shared_memory: usize,
    cores: usize,
    fused_activation: usize,
    unified: bool,
    /// The gains of the first norm, when it is taken apart.
    first_gain: Vec<f32>,
    /// Where each conversation's states of these layers are.
    layout: Arc<StateLayout>,
    programs: HashMap<Shape, Recorded>,
    clock: u64,
    /// Rows of the last batch, and the scales that adapters had in it.
    rows: usize,
    /// Lines of a spectrogram that were written in place of rows.
    lines: usize,
    scales: Vec<f32>,
    /// The timing of steps of one row in each shape, until it ends.
    tuning: Option<Tuning>,
}

impl Runner {
    /// Loads some layers of a model onto a device. The output comes along
    /// with the last one, and what makes embeddings with the first. Batches have up to
    /// `most` rows where the device has matrix units, which gain by more than `batch`.
    /// Layers from `state_end` on keep nothing, the others their keys and values as
    /// `cache` says.
    pub fn new(
        model: &Model,
        info: &DeviceInfo,
        layers: Range<usize>,
        (batch, most): (usize, usize),
        rope: &RopeTables,
        (state_end, cache): (usize, CacheType),
    ) -> Result<Runner> {
        let (config, weights) = (model.config(), model.weights());
        let mut device = gpu::open(info)?;
        let most = match device.multiplies_matrices() {
            true => most,
            false => batch,
        };
        let mut loader = Loader::with(model.adapters());
        let model_layers = |index: usize| (&*weights.layers[index], &config.layers[index]);
        let layout = StateLayout::new(config, layers.clone());
        let bound: Vec<DeviceLayer> = layers
            .clone()
            .map(|index| {
                let (layer, spec) = model_layers(index);
                let mut bound = bind_layer(&mut loader, index, layer, spec, rope);
                bound.state = layout.start(index).unwrap_or(0);
                bound.altup = bind_altup_layer(&mut loader, weights, index);
                // Gemma 3n's blocks are not steered, as on the CPU, nor is a
                // block that is nothing at all.
                let nothing = matches!(bound.mixer, DeviceMixer::None) && bound.ffn.is_none();
                if bound.altup.is_none() && !nothing {
                    let direction = model.adapters().direction(index);
                    bound.direction = direction.map(|direction| loader.floats(direction));
                }
                bound
            })
            .collect();
        let last = layers.end == config.n_layer;
        let output = last.then(|| DeviceOutput {
            norm: bind_norm(&mut loader, &weights.output_norm),
            matrix: loader.matrix(&weights.output),
        });
        // A model whose output is also its embeddings can make them there.
        let embedding = match &output {
            Some(output) if layers.start == 0 && embeds_tokens(model) => Some(DeviceEmbedding {
                matrix: output.matrix,
                scale: config.embedding_scale,
            }),
            _ => None,
        };
        // The first norm is that of the network in a block without a mixer.
        let first = &weights.layers[layers.start];
        let first_norm = match bound[0].mixer {
            DeviceMixer::None => &first.ffn_norm,
            _ => &first.attn_norm,
        };
        let first_gain = match first_norm {
            Some(norm) => norm.gain.clone(),
            None => Vec::new(),
        };
        let inputs = bind_inputs(&mut loader, config, weights, layers.start);
        let altup = bind_altup(&mut loader, weights);
        let loaded = loader.load(&mut *device, model.gguf().mapping())?;
        let mut model = DeviceModel {
            config: config.clone(),
            layers: bound,
            embedding,
            output,
            weights: loaded,
            state_end,
            cache,
            inputs,
            altup,
            precise: false,
            ends: Vec::new(),
            sines: None,
            front: None,
        };
        model.take_norms_apart(device.fuses_recurrent());
        let first_gain = match model.first_gain() {
            Some(_) => first_gain,
            None => Vec::new(),
        };
        let layout = Arc::new(layout);
        Runner::with(
            Arc::new(Mutex::new(device)),
            info.clone(),
            model,
            (batch, most),
            &rope.dims().collect::<Vec<usize>>(),
            (first_gain, layout),
        )
    }

    /// Loads the blocks of an encoder and its ends onto a device, with the settings
    /// and the weights that `blocks.rs` makes of them. `front` are the convolutions before
    /// them, and `turning` numbers of each head rotate.
    pub fn of_blocks(
        (device, info): (SharedDevice, &DeviceInfo),
        map: &Mapping,
        (config, loader, layers, ends): (Config, Loader, Vec<DeviceLayer>, Vec<DeviceEnd>),
        (sines, front): (Option<Sines>, Option<DeviceFront>),
        (batch, turning): (usize, usize),
    ) -> Result<Runner> {
        let weights = loader.load(&mut **lock(&device), map)?;
        let layout = Arc::new(StateLayout::new(&config, 0..0));
        let model = DeviceModel {
            config,
            layers,
            embedding: None,
            output: None,
            weights,
            // Every block computes all rows to its end.
            state_end: usize::MAX,
            cache: CacheType::F16,
            inputs: None,
            altup: None,
            precise: true,
            ends,
            sines,
            front,
        };
        let nothing = (Vec::new(), layout);
        let rows = (batch, batch);
        Runner::with(device, info.clone(), model, rows, &[turning], nothing)
    }

    /// The most rows of a batch.
    pub fn batch(&self) -> usize {
        self.buffers.batch
    }

    /// Makes room for batches of `rows` rows of an encoder. After an error there
    /// is room for none.
    pub fn reserve(&mut self, rows: usize, turning: usize) -> Result<()> {
        let mut device = lock(&self.device);
        device.wait()?;
        // The programs have the places of the old buffers.
        for (_, recorded) in self.programs.drain() {
            device.discard(recorded.compiled);
            device.free(recorded.arguments);
        }
        // Those go first, since there may not be room for both.
        self.buffers.free(&mut **device);
        self.buffers = Buffers::default();
        let place = (&self.info, self.matrices, &*self.layout);
        let rows = (rows, rows);
        self.buffers = Buffers::new(&mut **device, &self.model, rows, &[turning], place)?;
        Ok(())
    }

    /// How many rows that is, or becomes, and the lines of a spectrogram. No rows where
    /// nothing here makes any of those.
    pub fn counts(&self, given: Given<'_>) -> (usize, usize) {
        match (given, &self.model.front) {
            (Given::Rows(x), _) => (x.len() / self.model.config.n_embd, 0),
            (Given::Lines(x), Some(front)) => front.rows_of(x.len()),
            (Given::Lines(_), None) => (0, 0),
        }
    }

    /// Writes the rows of an image for the blocks of an encoder, or the spectrogram that
    /// its convolutions make rows of. `angles` are those of each row, and `sees` says
    /// which rows a row sees in the blocks that do not see all of them. Where `order` is
    /// given, it has the row for each place.
    pub fn write_rows(
        &mut self,
        cache: &DeviceCache,
        (given, angles): (Given<'_>, &[f32]),
        order: Option<&[usize]>,
        sees: &dyn Fn(usize) -> Range<usize>,
    ) -> Result<()> {
        let (d, buffers) = (self.model.config.n_embd, &self.buffers);
        let (count, lines) = self.counts(given);
        assert!(count <= buffers.batch, "rows that fit");
        self.lines = lines;
        let mut device = lock(&self.device);
        device.wait()?;
        let (table, pages) = cache.table();
        let windowed = buffers.scratch.windows.bytes > 0;
        let rows: *mut Row = device.mapped(&buffers.scratch.rows).cast();
        for position in 0..count {
            let row = |sees: Range<usize>| Row {
                table,
                stride: pages as u32,
                position: position as u32,
                end: sees.end as u32,
                temperature: 1.0,
                first: sees.start as u32,
            };
            // SAFETY: there is room for every row of a batch in either list, and
            // the device is idle. So it is below.
            unsafe {
                rows.add(position).write_volatile(row(0..count));
                if windowed {
                    let windows: *mut Row = device.mapped(&buffers.scratch.windows).cast();
                    windows.add(position).write_volatile(row(sees(position)));
                }
            }
        }
        let room = buffers.scratch.rope.bytes as usize / 4;
        assert!(angles.len() <= room, "the angles of so many rows");
        let rope: *mut f32 = device.mapped(&buffers.scratch.rope).cast();
        let written: *mut f32 = device.mapped(&buffers.written[0]).cast();
        let turning = angles.len() / count;
        for place in 0..count {
            let row = order.map_or(place, |order| order[place]);
            let angles = &angles[row * turning..][..turning];
            // SAFETY: the buffers have room for the angles, and for padded rows.
            unsafe {
                std::ptr::copy_nonoverlapping(angles.as_ptr(), rope.add(place * turning), turning);
                if let Given::Rows(x) = given {
                    let (x, written) = (&x[row * d..][..d], written.add(place * padded(d)));
                    std::ptr::copy_nonoverlapping(x.as_ptr(), written, d);
                }
            }
        }
        if let Given::Lines(x) = given {
            let to = &buffers.scratch.lines;
            assert!(x.len() <= to.bytes as usize / 4, "lines that fit");
            // SAFETY: there is room for them.
            unsafe {
                std::ptr::copy_nonoverlapping(x.as_ptr(), device.mapped(to).cast(), x.len());
            }
        }
        Ok(())
    }

    /// Runs blocks `part` of an encoder on the `rows` rows that were written, or
    /// that the blocks before them left. `ends` says whether they are the first
    /// ones and the last ones, whose rows [`take_rows`](Self::take_rows) gives.
    /// Where `joined` is not zero, those have only what the encoder's ends make of
    /// the first `joined` rows, which [`take_end`](Self::take_end) gives.
    pub fn run_part(
        &mut self,
        (rows, joined): (usize, usize),
        part: Range<usize>,
        ends: (bool, bool),
    ) -> Result<()> {
        let shape = Shape {
            rows,
            single: rows == 1,
            whole: true,
            layers: true,
            part,
            goes_on: !ends.0,
            given: false,
            deepstack: false,
            joined,
            lines: if ends.0 { self.lines } else { 0 },
            scales: Vec::new(),
            wanted: match ends.1 && joined == 0 {
                true => Wanted::Through,
                false => Wanted::State,
            },
        };
        let compiled = self.program(&shape)?;
        let mut device = lock(&self.device);
        device.submit(compiled)?;
        device.wait()?;
        self.rows = rows;
        Ok(())
    }

    /// The settings of the model, or those that an encoder's blocks have.
    pub fn config(&self) -> &Config {
        &self.model.config
    }

    /// Makes the buffers for so many rows, the first number for those whose hidden state
    /// is read after the last layer. `turning` are the elements that rotate under each set
    /// of rotary settings.
    fn with(
        shared: SharedDevice,
        info: DeviceInfo,
        model: DeviceModel,
        rows: (usize, usize),
        turning: &[usize],
        (first_gain, layout): (Vec<f32>, Arc<StateLayout>),
    ) -> Result<Runner> {
        let mut device = lock(&shared);
        let matrices = device.multiplies_matrices() && rows.1 > FEW;
        let place = (&info, matrices, &*layout);
        let buffers = Buffers::new(&mut **device, &model, rows, turning, place)?;
        let unified = device.unified();
        // A driver that runs on the CPU gains nothing from the timing, and
        // compiles each shape's shaders slowly.
        let tuning = match info.kind {
            DeviceKind::Cpu => None,
            _ => Tuning::new(device.rows_alone(), device.rows_at_once()),
        };
        let runner = Runner {
            subgroup: device.subgroup(),
            at_once: device.at_once(),
            most_across: device.most_across(),
            most_expert_tile: device.most_expert_tile(),
            rows_at_once: device.rows_at_once(),
            rows_alone: device.rows_alone(),
            matvec_subgroups: device.matvec_subgroups(),
            fuses_recurrent: device.fuses_recurrent(),
            mixes_experts: device.mixes_experts(),
            batches_vectors: device.batches_vectors(),
            adds_expert_biases: device.adds_expert_biases(),
            shares_queries: device.shares_queries(),
            shared_memory: device.shared_memory(),
            cores: device.cores(),
            fused_activation: device.fused_activation(),
            unified,
            matrices,
            device: Arc::clone(&shared),
            info,
            model,
            buffers,
            first_gain,
            layout,
            programs: HashMap::new(),
            clock: 0,
            rows: 0,
            lines: 0,
            scales: Vec::new(),
            tuning,
        };
        Ok(runner)
    }

    /// Times a step of one row for [`Tuning`]. When the shape changes,
    /// programs are recorded again.
    fn tune(&mut self, shape: &Shape, took: Duration) {
        // The first turn goes on until there are shaders for the second. If there
        // cannot be any, that is the end of it.
        if let Some(next) = self.tuning.as_ref().and_then(Tuning::next_new) {
            let now = std::mem::replace(&mut self.rows_alone, next);
            let there = self.can_run(shape);
            self.rows_alone = now;
            match there {
                Ok(true) => {}
                Ok(false) => return,
                Err(_) => self.tuning = None,
            }
        }
        let Some(tuning) = &mut self.tuning else {
            return;
        };
        let Some((rows_alone, done)) = tuning.took(took) else {
            return;
        };
        if done {
            self.tuning = None;
        }
        if rows_alone != self.rows_alone {
            self.rows_alone = rows_alone;
            let mut device = lock(&self.device);
            for (_, recorded) in self.programs.drain() {
                device.discard(recorded.compiled);
                device.free(recorded.arguments);
            }
        }
    }

    /// The device this runs on.
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// All of the layers here, by their place among them.
    fn all(&self) -> Range<usize> {
        0..self.model.layers.len()
    }

    /// The layers that it runs.
    pub fn layers(&self) -> Range<usize> {
        let layers = &self.model.layers;
        let first = layers.first().map_or(0, |layer| layer.index);
        first..first + layers.len()
    }

    /// Whether this finds the most likely tokens of logits on the device,
    /// for [`Goal::Top`]: where the logits cross a slow bus.
    pub fn picks_top(&self) -> bool {
        self.buffers.picks_top
    }

    /// Whether the device makes embeddings of tokens.
    pub fn embeds(&self) -> bool {
        self.model.embedding.is_some()
    }

    /// Bytes of device memory that the weights and buffers take.
    pub fn bytes(&self) -> u64 {
        let blocks: u64 = self.buffers.blocks.iter().map(|block| block.bytes).sum();
        self.model.weights.bytes() + blocks
    }

    /// An empty cache for a conversation.
    pub fn new_cache(&self) -> DeviceCache {
        let layers = &self.model.layers;
        // The blocks of an encoder all have the same number.
        let is_first = |at: usize| at == 0 || layers[at - 1].index != layers[at].index;
        let shapes: Vec<LayerShape> = layers
            .iter()
            .enumerate()
            .filter(|(at, layer)| layer.spec.owns_kv() && is_first(*at))
            .map(|(_, layer)| layer)
            .map(|layer| LayerShape {
                layer: layer.index,
                heads: layer.spec.n_head_kv,
                head_dim: layer.spec.head_dim,
                window: widest_window(&self.model.config, layer.index),
                values: layer.spec.mla.is_none(),
                ty: self.model.cache,
            })
            .collect();
        let n_layer = self.model.config.n_layer;
        let rows = self.buffers.batch.max(self.buffers.shown);
        DeviceCache::new(&self.device, n_layer, &shapes, &self.layout, rows)
    }

    /// Runs the layers on a batch of rows. `per_layer` has what the CPU gives
    /// for the inputs that layers have of their own, row after row, in a
    /// model that has them (`given_inputs`). The model's adapters have these
    /// `scales`.
    pub fn forward(
        &mut self,
        parts: &mut [Rows<'_>],
        (input, per_layer, scales): (Input<'_>, &[f32], &[f32]),
        rope: &RopeTables,
        goal: Goal<'_>,
    ) -> Result<()> {
        let count: usize = parts.iter().map(|part| part.tokens.len()).sum();
        let most = match goal {
            Goal::Hidden(_) => self.buffers.shown,
            _ => self.buffers.batch,
        };
        assert!(count <= most, "a batch that fits");
        for part in parts.iter_mut() {
            let end = part.first_position + part.tokens.len();
            part.cache.begin_step(part.first_position, end)?;
        }
        let shape = Shape {
            rows: count,
            single: parts.iter().all(|part| part.tokens.len() == 1),
            whole: parts.len() == 1,
            layers: true,
            part: self.all(),
            goes_on: false,
            given: self.embeds() && matches!(input, Input::Rows(_)),
            deepstack: deepstack_layers(&self.model).next().is_some()
                && parts.iter().any(|part| self.deepens(part)),
            joined: 0,
            lines: 0,
            scales: bits_of(scales),
            wanted: match &goal {
                Goal::State => Wanted::State,
                Goal::Logits(rows, _) => Wanted::Logits(count - rows..count),
                Goal::Top(rows, _) => Wanted::Top(count - rows..count),
                Goal::Hidden(_) => Wanted::Hidden,
                Goal::Each(..) => Wanted::Kept,
                Goal::Through => Wanted::Through,
            },
        };
        let compiled = self.program(&shape)?;
        let took = {
            let mut device = lock(&self.device);
            device.wait()?;
            self.write_batch(&**device, parts, input, rope);
            self.write_inputs(&**device, per_layer, count);
            if shape.deepstack {
                self.write_deepstack(&**device, parts);
            }
            let start = Instant::now();
            device.submit(compiled)?;
            device.wait()?;
            start.elapsed()
        };
        if count == 1 {
            self.tune(&shape, took);
        }
        self.rows = count;
        self.scales.clear();
        self.scales.extend_from_slice(scales);
        let n_vocab = self.model.config.n_vocab;
        match goal {
            Goal::State | Goal::Through => {}
            Goal::Logits(rows, out) => {
                let out = &mut out[..rows * n_vocab];
                self.read(0, out);
                finish_logits(&self.model.config, out);
            }
            Goal::Top(rows, out) => {
                let mut pairs = vec![0.0; 2 * rows * TOP];
                self.read(0, &mut pairs);
                let out = &mut out[..rows * n_vocab];
                out.fill(f32::NEG_INFINITY);
                for (row, pairs) in out
                    .chunks_exact_mut(n_vocab)
                    .zip(pairs.chunks_exact(2 * TOP))
                {
                    for pair in pairs.chunks_exact(2) {
                        let token = pair[0].to_bits() as usize;
                        // Lists of fewer tokens than `TOP` end in no token.
                        if let Some(logit) = row.get_mut(token) {
                            *logit = pair[1];
                        }
                    }
                }
            }
            Goal::Hidden(each) => {
                let d = self.model.config.n_embd;
                let mut row = vec![0.0; d];
                for index in 0..count {
                    self.read(index * padded(d), &mut row);
                    each(index, &row);
                }
            }
            Goal::Each(rows, each) => {
                let all: Vec<usize> = (0..count).collect();
                self.each_logits(rows.unwrap_or(&all), each)?;
            }
        }
        Ok(())
    }

    /// Calls `each` with the logits of rows of the last batch, whose hidden
    /// state is still there.
    fn each_logits(&mut self, rows: &[usize], each: Each<'_>) -> Result<()> {
        let n_vocab = self.model.config.n_vocab;
        let mut logits = Vec::new();
        let mut at = 0;
        while at < rows.len() {
            let first = rows[at];
            let next = rows[at..].iter().zip(first..);
            let together = next
                .take_while(|(row, want)| **row == *want)
                .take(FEW.min(self.buffers.batch));
            let count = together.count();
            let shape = Shape {
                rows: self.rows,
                single: false,
                whole: false,
                layers: false,
                part: 0..0,
                goes_on: false,
                given: false,
                deepstack: false,
                joined: 0,
                lines: 0,
                scales: bits_of(&self.scales),
                wanted: Wanted::Logits(first..first + count),
            };
            let compiled = self.program(&shape)?;
            {
                let mut device = lock(&self.device);
                device.submit(compiled)?;
                device.wait()?;
            }
            logits.resize(count * n_vocab, 0.0);
            self.read(0, &mut logits);
            finish_logits(&self.model.config, &mut logits);
            for (row, logits) in (first..).zip(logits.chunks_exact(n_vocab)) {
                each(row, logits);
            }
            at += count;
        }
        Ok(())
    }

    /// Reads what the last program gave, from float `from` on.
    fn read(&self, from: usize, out: &mut [f32]) {
        self.read_from(&self.buffers.scratch.seen, from, out);
    }

    fn read_from(&self, seen: &Span, from: usize, out: &mut [f32]) {
        let device = lock(&self.device);
        let span = seen.floats(from, out.len());
        // SAFETY: the memory is mapped, as long as what the program wrote,
        // and the device is done with it.
        let results = unsafe {
            let from: *const f32 = device.mapped(&span).cast();
            std::slice::from_raw_parts(from, out.len())
        };
        out.copy_from_slice(results);
    }

    /// Writes the hidden state that the last batch went through to `x`.
    pub fn take_rows(&self, x: &mut [f32]) {
        let d = self.model.config.n_embd;
        let from = match self.unified {
            true => self.buffers.scratch.x,
            false => self.buffers.scratch.seen,
        };
        for (index, row) in x.chunks_exact_mut(d).take(self.rows).enumerate() {
            self.read_from(&from, index * padded(d), row);
        }
    }

    /// What end `number` of an encoder made of the first `joined` rows of the last
    /// batch. `None` where a number was too large for the device's half floats.
    pub fn take_end(
        &self,
        number: usize,
        joined: usize,
        with: (&ThreadPool, &Kernels),
    ) -> Option<Vec<f32>> {
        let made: &Made = &ends::made(&self.model, joined)[number];
        let scratch = &self.buffers.scratch;
        let from = match self.unified {
            true => scratch.ends,
            false => scratch.seen,
        };
        let device = lock(&self.device);
        let halves = SharedHalves(device.mapped(&from.floats(made.start, made.floats)).cast());
        let mut out = vec![0.0; made.rows * made.width];
        // The device is done with it.
        read_tiles(with, halves, (&mut out, made.width)).then_some(out)
    }

    /// Writes what the shaders read about a batch.
    fn write_batch(
        &self,
        device: &dyn Backend,
        parts: &[Rows<'_>],
        input: Input<'_>,
        rope: &RopeTables,
    ) {
        let config = &self.model.config;
        let (d, stride) = (config.n_embd, padded(config.n_embd));
        let rows: *mut Row = device.mapped(&self.buffers.scratch.rows).cast();
        let tokens: *mut u32 = device.mapped(&self.buffers.scratch.tokens).cast();
        let states = !self.layout.is_empty();
        let places: *mut Part = match states {
            true => device.mapped(&self.buffers.scratch.parts).cast(),
            false => std::ptr::null_mut(),
        };
        let mut row = 0;
        for part in parts {
            let (table, pages) = part.cache.table();
            let end = part.first_position + part.tokens.len();
            let both_ways = part.together || !config.causal;
            let first = row;
            // The text that the next row is of: where it begins and ends.
            let mut texts = part.texts.iter();
            let mut text = 0..texts.next().map_or(end, |&end| end);
            for (position, &token) in (part.first_position..end).zip(part.tokens) {
                while position >= text.end {
                    text = text.end..texts.next().map_or(end, |&end| end);
                }
                let place = position - text.start;
                let temperature = config.temperature.map_or(1.0, |t| t.at(place));
                let entry = Row {
                    table,
                    stride: pages as u32,
                    position: position as u32,
                    end: if both_ways { text.end } else { position + 1 } as u32,
                    temperature,
                    first: text.start as u32,
                };
                let place = Part {
                    states: part.cache.states(),
                    first: first as u32,
                    count: part.tokens.len() as u32,
                    position: position as u32,
                    spare: 0,
                };
                // SAFETY: there is room for every row of a batch, and the
                // device is idle. So it is below.
                unsafe {
                    rows.add(row).write_volatile(entry);
                    tokens.add(row).write_volatile(token);
                    if states {
                        places.add(row).write_volatile(place);
                    }
                }
                row += 1;
            }
        }
        let angles: *mut f32 = device.mapped(&self.buffers.scratch.rope).cast();
        for (kind, start) in self.buffers.rope_starts.iter().enumerate() {
            let table = rope.table(kind);
            // SAFETY: the buffer has room for a batch of every kind.
            unsafe {
                std::ptr::copy_nonoverlapping(table.as_ptr(), angles.add(*start), table.len());
            }
        }
        let Input::Rows(x) = input else { return };
        let out: *mut f32 = device.mapped(&self.buffers.written[0]).cast();
        let gained: *mut f32 = device.mapped(&self.buffers.written[1]).cast();
        for (index, hidden) in x.chunks_exact(d).take(row).enumerate() {
            // SAFETY: the buffer has room for a batch of padded rows, and the
            // other for a few.
            unsafe {
                std::ptr::copy_nonoverlapping(hidden.as_ptr(), out.add(index * stride), d);
                if row <= FEW {
                    for (at, (value, gain)) in hidden.iter().zip(&self.first_gain).enumerate() {
                        gained.add(index * stride + at).write(value * gain);
                    }
                }
            }
        }
    }

    /// Writes what the CPU gives for the inputs that layers have of their
    /// own, for `count` rows, in rows padded to whole groups.
    fn write_inputs(&self, device: &dyn Backend, per_layer: &[f32], count: usize) {
        let stride = given_inputs(&self.model);
        let Some(inputs) = self.model.inputs.as_ref().filter(|_| stride > 0) else {
            return;
        };
        let width = self.model.config.n_layer * inputs.width;
        assert!(per_layer.len() >= count * width, "inputs of every row");
        let out: *mut f32 = device.mapped(&self.buffers.scratch.embedded).cast();
        for (row, given) in per_layer.chunks_exact(width).take(count).enumerate() {
            // SAFETY: the buffer has room for a batch of padded rows, and the
            // device is idle.
            unsafe {
                std::ptr::copy_nonoverlapping(given.as_ptr(), out.add(row * stride), width);
            }
        }
    }

    /// Whether rows of media in `part` bring something to deepstack blocks. They
    /// are wider than the embedding then.
    fn deepens(&self, part: &Rows<'_>) -> bool {
        let config = &self.model.config;
        let given = part.tokens.iter().filter(|token| is_media(**token)).count();
        config.deepstack > 0 && given > 0 && part.embeddings.len() == given * config.media_width()
    }

    /// Writes what the rows of `parts` bring to the output of deepstack blocks,
    /// in rows padded to whole groups.
    fn write_deepstack(&self, device: &dyn Backend, parts: &[Rows<'_>]) {
        let config = &self.model.config;
        let (d, width, stride) = (config.n_embd, config.media_width(), padded(config.n_embd));
        let out: *mut f32 = device.mapped(&self.buffers.scratch.deepstack).cast();
        for (number, layer) in deepstack_layers(&self.model).enumerate() {
            let at = config.deepstack_at(layer) * d;
            let mut row = number * self.buffers.batch;
            for part in parts {
                let mut wide = part.embeddings.chunks_exact(width);
                let deepens = self.deepens(part);
                for &token in part.tokens {
                    let own = (deepens && is_media(token)).then(|| wide.next()).flatten();
                    let brought = own.map(|row| &row[at..at + d]);
                    // SAFETY: the buffer has room for a batch of padded rows for
                    // every deepstack block, and the device is idle.
                    unsafe {
                        let out = out.add(row * stride);
                        match brought {
                            Some(brought) => {
                                std::ptr::copy_nonoverlapping(brought.as_ptr(), out, d)
                            }
                            None => out.write_bytes(0, d),
                        }
                    }
                    row += 1;
                }
            }
        }
    }

    /// Whether a batch of `rows` tokens of one conversation can run without waiting
    /// for shaders, with the logits of `all` rows or for the next layers. If not,
    /// they are made while other batches run. An error says that they cannot be.
    pub fn is_ready(&self, rows: usize, all: bool) -> Result<bool> {
        self.can_run(&Shape {
            rows,
            single: rows == 1,
            whole: true,
            layers: true,
            part: self.all(),
            goes_on: false,
            given: false,
            deepstack: false,
            joined: 0,
            lines: 0,
            scales: bits_of(&self.scales),
            wanted: match all {
                true => Wanted::Logits(0..rows),
                false => Wanted::Through,
            },
        })
    }

    /// Whether the device has all shaders that batches of `shape` need. If not, it
    /// makes them while other batches run.
    fn can_run(&self, shape: &Shape) -> Result<bool> {
        let mut device = lock(&self.device);
        if device.is_preparing() {
            return Ok(false);
        }
        // This one never runs, so its arguments may be anywhere.
        let arguments = Span {
            bytes: argument_bytes(self.model.layers.len()),
            ..Span::default()
        };
        device.prepare(&self.record(shape, arguments).0)
    }

    /// Shaders that batches had to wait for so far.
    #[cfg(test)]
    pub fn waited_for(&self) -> usize {
        lock(&self.device).waited_for()
    }

    /// The program for batches of `shape`, recorded if there is none.
    fn program(&mut self, shape: &Shape) -> Result<Compiled> {
        self.clock += 1;
        if let Some(recorded) = self.programs.get_mut(shape) {
            recorded.used = self.clock;
            return Ok(recorded.compiled);
        }
        let mut device = lock(&self.device);
        if self.programs.len() >= KEPT_PROGRAMS {
            let oldest = self.programs.iter().min_by_key(|(_, program)| program.used);
            let oldest = oldest.map(|(shape, _)| shape.clone());
            if let Some(old) = oldest.and_then(|shape| self.programs.remove(&shape)) {
                device.discard(old.compiled);
                device.free(old.arguments);
            }
        }
        let arguments = device.allocate(argument_bytes(self.model.layers.len()), Place::Upload)?;
        let (program, bytes) = self.record(shape, arguments);
        // SAFETY: the arguments were counted, and nothing reads them yet.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), device.mapped(&arguments), bytes.len());
        }
        let compiled = device.compile(&program)?;
        let recorded = Recorded {
            compiled,
            arguments,
            used: self.clock,
        };
        self.programs.insert(shape.clone(), recorded);
        Ok(compiled)
    }

    /// Records the program for batches of `shape`, and what belongs in its
    /// `arguments`.
    fn record(&self, shape: &Shape, arguments: Span) -> (Program, Vec<u8>) {
        let scales: Vec<f32> = shape
            .scales
            .iter()
            .map(|bits| f32::from_bits(*bits))
            .collect();
        let mut recorder = Recorder {
            model: &self.model,
            scratch: &self.buffers.scratch,
            subgroup: self.subgroup,
            matrices: self.matrices,
            at_once: self.at_once,
            most_across: self.most_across,
            most_expert_tile: self.most_expert_tile,
            rows_at_once: self.rows_at_once,
            rows_alone: self.rows_alone,
            matvec_subgroups: self.matvec_subgroups,
            fuses_recurrent: self.fuses_recurrent,
            mixes_experts: self.mixes_experts,
            batches_vectors: self.batches_vectors,
            adds_expert_biases: self.adds_expert_biases,
            shares_queries: self.shares_queries,
            shared_memory: self.shared_memory,
            cores: self.cores,
            fused_activation: self.fused_activation,
            pieces: if self.buffers.slow { PIECES } else { 1 },
            unified: self.unified,
            rope_starts: &self.buffers.rope_starts,
            arguments,
            argument_bytes: Vec::new(),
            program: Program::new(),
            pending: None,
            adding: Adding::new(&scales),
            single: false,
            whole: false,
        };
        // In tests, a step that reads what no step before it has written gives no numbers.
        #[cfg(test)]
        recorder.program.spoil(self.buffers.blocks[0]);
        let copied = self.buffers.copied || shape.given;
        if copied && shape.layers && !shape.goes_on && shape.lines == 0 {
            let [x, gained] = self.buffers.written;
            let floats = shape.rows * padded(self.model.config.n_embd);
            recorder
                .program
                .copy(x.floats(0, floats), self.buffers.scratch.x);
            if shape.rows <= FEW {
                let gained = gained.floats(0, floats);
                recorder.program.copy(gained, self.buffers.scratch.gained);
            }
        }
        recorder.pass(shape);
        (recorder.program, recorder.argument_bytes)
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        let mut device = lock(&self.device);
        for (_, recorded) in self.programs.drain() {
            device.discard(recorded.compiled);
            device.free(recorded.arguments);
        }
        self.buffers.free(&mut **device);
        self.model.weights.free(&mut **device);
    }
}

/// Floats of each row that the CPU gives for the inputs that layers have of
/// their own: each row's own embeddings for all layers, or the inputs whole.
/// None for a model without them, and for one whose inputs are only the
/// device's projection.
fn given_inputs(model: &DeviceModel) -> usize {
    match &model.inputs {
        Some(inputs) if inputs.embedded || inputs.projection.is_none() => {
            padded(model.config.n_layer * inputs.width)
        }
        _ => 0,
    }
}

/// The layers here that add a part of each row of media to their output.
fn deepstack_layers(model: &DeviceModel) -> impl Iterator<Item = usize> + '_ {
    let layers = model.layers.iter().map(|layer| layer.index);
    layers.filter(|&layer| model.config.deepstack_at(layer) > 0)
}

/// The scales of adapters as they tell one program from another.
fn bits_of(scales: &[f32]) -> Vec<u32> {
    scales.iter().map(|scale| scale.to_bits()).collect()
}

/// Whether the embeddings of a model are rows of its output matrix, times a
/// factor at most.
fn embeds_tokens(model: &Model) -> bool {
    let (config, weights) = (model.config(), model.weights());
    let (output, embd) = (&weights.output.matrix, &weights.token_embd);
    output.offset == embd.offset
        && output.cols == embd.cols
        && weights.output.first_row == 0
        && weights.embd_norm.is_none()
        && weights.positions.is_none()
        && weights.extras.embd_scale.is_none()
        && !config.unit_embeddings
        && !model.adapters().change_tokens()
}

/// The sizes of the buffers that layers work in, in floats.
pub struct Sizes {
    /// Those that hold something all along.
    common: [usize; 15],
    /// Those of attention, and those of the network after it, with those of
    /// experts. They are in the same place.
    attention: [usize; 6],
    network: [usize; 14],
    /// Whether what activations make has a place of its own, and not that of the gates.
    apart: bool,
    /// Those of the convolutions and recurrent blocks, which may be beside
    /// attention: their projections, what their convolutions and scans
    /// give, and what their output projections read.
    mixers: [usize; 7],
    /// What the convolutions before an encoder's blocks take, in the same place as
    /// attention and the networks, which come after them.
    front: usize,
}

impl Sizes {
    /// The sizes for batches of up to `batch` rows.
    pub fn new(model: &DeviceModel, batch: usize, matrices: bool) -> Sizes {
        let config = &model.config;
        let (mut q_dim, mut kv_dim, mut n_ff, mut n_gates) = (0, 0, 0, 0);
        let mut query = 0;
        let mut after = false;
        let mut latent = false;
        // The widest rows of each buffer of the other mixers.
        let mut mixed = [0; 7];
        let mut widen = |widths: [usize; 7]| {
            for (most, width) in mixed.iter_mut().zip(widths) {
                *most = (*most).max(padded(width));
            }
        };
        // Mamba 1 and PLaMo 2 have B and C, the time steps and the time
        // steps in low-rank form in buffers 1 to 3.
        let mamba = |w: &DeviceMamba| {
            let ssm = w.ssm;
            let input = model.weights.matrix(w.input).rows;
            let channels = ssm.conv_channels();
            match &w.low {
                None => [input, 0, 0, 0, channels, ssm.inner, ssm.inner],
                Some(low) => {
                    let steps = model.weights.matrix(low.dt).rows;
                    let (bc, rank) = (2 * ssm.state, low.steps.len());
                    [input, bc, steps, rank, channels, ssm.inner, ssm.inner]
                }
            }
        };
        for layer in &model.layers {
            q_dim = q_dim.max(padded(layer.spec.q_dim()));
            kv_dim = kv_dim.max(padded(layer.spec.kv_dim()));
            query = query.max(tiled_heads(&layer.spec));
            if let Some(ffn) = &layer.ffn {
                n_ff = n_ff.max(ffn.width(&model.weights));
            }
            if let Some(w) = &layer.conformer {
                n_ff = n_ff.max(padded(model.weights.matrix(w.widest()).rows));
                widen(w.widths(layer.spec.q_dim(), batch));
            }
            match &layer.mixer {
                DeviceMixer::Attention(w) => {
                    if let Some(gate) = w.gate {
                        n_gates = n_gates.max(padded(model.weights.matrix(gate).rows));
                    }
                }
                DeviceMixer::ShortConv(_) => {
                    let d = config.n_embd;
                    widen([3 * d, 0, 0, 0, 0, 0, d]);
                }
                DeviceMixer::Mamba(w) => widen(mamba(w)),
                DeviceMixer::Delta(w) => {
                    let net = w.shape;
                    let (channels, values) = (net.conv_channels(), net.value_dim());
                    let gates = 2 * net.heads;
                    widen([channels, values, gates, gates, channels, values, values]);
                }
                DeviceMixer::Lightning(w) => {
                    let dim = w.shape.heads * w.shape.width;
                    widen([3 * dim, dim, 0, 0, 0, dim, dim]);
                }
                // The rows of the cache, the compressed queries and their
                // norm, the queries, and each head's part that does not
                // rotate and its value, as `latent.rs` places them.
                DeviceMixer::Latent(w) => {
                    let (spec, shape) = (&layer.spec, w.shape);
                    let heads = spec.n_head;
                    let rank = w
                        .compressed
                        .map_or(0, |(map, _)| model.weights.matrix(map).rows);
                    let queries = heads * (shape.nope_dims + shape.shared_dims);
                    let rest = heads * shape.nope_dims;
                    let values = heads * shape.value_dims;
                    widen([spec.head_dim, rank, rank, queries, rest, values, 0]);
                    latent = true;
                }
                DeviceMixer::None => {}
            }
            if let Some(w) = &layer.beside {
                widen(mamba(w));
            }
            after |= layer.attn_after.is_some() || layer.ffn_after.is_some();
        }
        // The inputs that layers have of their own: their gates go where
        // those of networks do, and the projection they are made of where
        // the up projections do.
        let mut per_layer = 0;
        if let Some(inputs) = &model.inputs {
            per_layer = config.n_layer * batch * padded(inputs.width);
            n_ff = n_ff.max(padded(inputs.width));
            if inputs.projection.is_some() {
                n_ff = n_ff.max(padded(config.n_layer * inputs.width));
            }
        }
        // What the ends of an encoder read, have between their maps, and make.
        let [read, between, made] = ends::sizes(model, batch);
        let d = padded(config.n_embd);
        // The matrix units take the rows of whole workgroups, as half floats.
        let rows = match matrices {
            true => batch.next_multiple_of(256),
            false => batch,
        };
        let each = |width: usize| match matrices {
            true => rows * width / 2,
            false => rows * width,
        };
        let when = |wanted: bool, floats: usize| if wanted { floats } else { 0 };
        // Latent attention keeps its queries, keys and results as rows of
        // floats, also for many rows.
        let floats = |width: usize| match latent {
            true => each(width).max(batch * width),
            false => each(width),
        };
        let mut update = match matrices {
            true => RANGES * each(d),
            false => when(after, rows * d),
        };
        // Gemma 3n's streams, their predictions, and LAuReL. The predictions'
        // place has the products that the streams are made of first, as
        // tiles for many rows.
        let (mut streams, mut predicted, mut laurel, mut low) = (0, 0, 0, 0);
        if let Some(altup) = &model.altup {
            streams = (altup.streams - 1) * batch * d;
            predicted = altup.streams * rows * d;
            laurel = each(d);
            for layer in &model.layers {
                if let Some(w) = &layer.altup {
                    low = low.max(each(padded(model.weights.matrix(w.laurel_down).rows)));
                }
            }
            // Updates of the streams are rows of floats for a few rows.
            update = update.max(rows * d);
        }
        // The ends of an encoder have rows in both places at once.
        let apart = !model.ends.is_empty();
        let mut network = experts_sizes(model, batch, matrices, each(n_ff).max(between));
        if !apart {
            network[2] = 0;
        }
        Sizes {
            common: [
                each(d).max(read),
                when(matrices, batch.min(FEW) * d),
                update,
                when(config.parallel, each(d)),
                batch,
                batch,
                batch,
                batch,
                per_layer,
                streams,
                predicted,
                laurel,
                low,
                made,
                room_between(model.weights.between(), batch, rows),
            ],
            attention: [
                floats(q_dim),
                floats(kv_dim),
                floats(kv_dim),
                each(n_gates),
                when(matrices, each(query)),
                floats(q_dim),
            ],
            network,
            apart,
            // Convolutions and scans give rows of floats for every row.
            mixers: [
                each(mixed[0]),
                each(mixed[1]),
                each(mixed[2]),
                each(mixed[3]),
                batch * mixed[4],
                batch * mixed[5],
                each(mixed[6]),
            ],
            front: model
                .front
                .as_ref()
                .map_or(0, |front| front.scratch_floats(batch)),
        }
    }

    pub fn bytes(&self) -> u64 {
        let either = total_bytes(&self.attention).max(total_bytes(&self.network));
        let either = either.max(float_bytes(self.front));
        total_bytes(&self.common) + total_bytes(&self.mixers) + either
    }

    /// The buffers in a block of memory.
    fn place(&self, block: &Span) -> Scratch {
        let shared = total_bytes(&self.common) + total_bytes(&self.mixers);
        let rest = block.slice(shared, block.bytes - shared);
        let a = cut(block, self.common);
        let mixers = block.slice(total_bytes(&self.common), total_bytes(&self.mixers));
        let m = cut(&mixers, self.mixers);
        let b = cut(&rest, self.attention);
        let c = cut(&rest, self.network);
        Scratch {
            projections: [m[0], m[1], m[2], m[3]],
            signal: m[4],
            scanned: m[5],
            gated: m[6],
            h: a[0],
            last: a[1],
            update: a[2],
            beside: a[3],
            scales: [a[4], a[5], a[6], a[7]],
            per_layer: a[8],
            streams: a[9],
            predicted: a[10],
            laurel: a[11],
            low: a[12],
            ends: a[13],
            between: a[14],
            q: b[0],
            k: b[1],
            v: b[2],
            gates: b[3],
            query: b[4],
            attended: b[5],
            gate: c[0],
            up: c[1],
            act: if self.apart { c[2] } else { c[0] },
            sorted: c[3],
            expert_out: c[4],
            shared_out: c[5],
            scores: c[6],
            chosen: c[7],
            chosen_weights: c[8],
            order: c[9],
            slot_of: c[10],
            tile_expert: c[11],
            routed: c[12],
            shared_gates: c[13],
            front: rest.floats(0, self.front),
            ..Scratch::default()
        }
    }
}

/// The buffers of a feed-forward network, of which `network` floats each are
/// those of a plain one, and those that experts need besides: the rows of
/// pairs of a row and an expert, sorted by expert for the matrix units or
/// one after another, and where they are.
fn experts_sizes(model: &DeviceModel, batch: usize, matrices: bool, network: usize) -> [usize; 14] {
    let d = padded(model.config.n_embd);
    let mut sizes = [0; 14];
    sizes[..3].fill(network);
    for layer in &model.layers {
        let Some(DeviceFfn::Experts(w)) = &layer.ffn else {
            continue;
        };
        let width = padded(w.up.rows);
        // A few rows, or all of them where there are no matrix units, take a
        // row of products for each pair.
        let few = match matrices {
            true => batch.min(FEW),
            false => batch,
        } * w.used;
        let pairs = batch * w.used;
        let slots = match matrices {
            // Smaller tiles than the largest take fewer slots, and the table
            // of the experts of tiles has room for tiles of 16.
            true => expert_slots(
                pairs,
                w.count,
                expert_tile(pairs, w.count, MOST_EXPERT_TILE),
            ),
            false => 0,
        };
        let shared = w.shared.is_some();
        let wanted = [
            (few * width).max(slots * width / 2),
            (few * width).max(slots * width / 2),
            (few * width).max(slots * width / 2),
            slots * d / 2,
            (few * d).max(slots * d / 2),
            if shared { (batch * d).max(FEW * d) } else { 0 },
            batch * padded(w.count),
            pairs,
            pairs,
            slots.max(pairs),
            pairs,
            slots / 16 + 1,
            if matrices { batch * d } else { 0 },
            if shared { batch } else { 0 },
        ];
        for (size, wanted) in sizes.iter_mut().zip(wanted) {
            *size = (*size).max(wanted);
        }
    }
    sizes
}

/// Bytes of a buffer of so many floats, which the next one can follow.
fn float_bytes(floats: usize) -> u64 {
    4 * floats.next_multiple_of(64) as u64
}

fn total_bytes(sizes: &[usize]) -> u64 {
    sizes.iter().map(|&floats| float_bytes(floats)).sum()
}

/// Buffers of these sizes in a block, one after another.
pub(super) fn cut<const N: usize>(block: &Span, sizes: [usize; N]) -> [Span; N] {
    let mut at = 0;
    sizes.map(|floats| {
        let span = block.slice(at, float_bytes(floats));
        at += span.bytes;
        span
    })
}

/// How long the device takes to copy `from` to `to`, at its best.
fn copy_time(device: &mut dyn Backend, from: Span, to: Span) -> Result<Duration> {
    let mut program = Program::new();
    program.copy(from, to);
    let compiled = device.compile(&program)?;
    let mut best = Duration::MAX;
    for _ in 0..3 {
        let start = Instant::now();
        device.submit(compiled)?;
        device.wait()?;
        best = best.min(start.elapsed());
    }
    device.discard(compiled);
    Ok(best)
}

/// How far back the layers that read the cache of layer `owner` look. Zero
/// when one of them looks all the way.
pub fn widest_window(config: &Config, owner: usize) -> usize {
    let readers = config.layers.iter().enumerate().filter(|(index, layer)| {
        layer.kv_source == Some(owner) || (*index == owner && layer.owns_kv())
    });
    let widths: Vec<usize> = readers.map(|(_, layer)| layer.window).collect();
    match widths.contains(&0) {
        true => 0,
        false => widths.into_iter().max().unwrap_or(0),
    }
}
