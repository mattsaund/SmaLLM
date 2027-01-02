//! What a device is asked to do, whatever its API.
//!
//! A [`Program`] is a list of steps that the backends translate. Adding a
//! step says what memory it reads and writes, and the program puts barriers
//! where a step depends on an earlier one. Everything between two barriers
//! may run at the same time.

/// A piece of a device's memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    /// Which of the device's blocks of memory it is in.
    pub block: u32,
    pub offset: u64,
    pub bytes: u64,
    /// Where shaders find it.
    pub address: u64,
}

impl Span {
    /// The part that starts at byte `offset`.
    pub fn slice(&self, offset: u64, bytes: u64) -> Span {
        assert!(offset + bytes <= self.bytes, "a slice of device memory");
        Span {
            block: self.block,
            offset: self.offset + offset,
            bytes,
            address: self.address + offset,
        }
    }

    /// The part that starts at 32-bit element `index`.
    pub fn floats(&self, index: usize, count: usize) -> Span {
        self.slice(4 * index as u64, 4 * count as u64)
    }

    /// Whether the two have a byte in common.
    fn overlaps(&self, other: &Span) -> bool {
        self.address < other.address + other.bytes && other.address < self.address + self.bytes
    }
}

/// What memory is used for, which decides where it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Only the device uses it.
    Device,
    /// The CPU writes it, the device reads it.
    Upload,
    /// The device writes it, the CPU reads it.
    Readback,
    /// Only the device uses it, but it is the system's memory.
    System,
}

/// The shaders. Each backend has its own source for each of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kernel {
    /// A matrix times one or a few vectors.
    MatVec,
    /// A matrix times many vectors, with cooperative matrices.
    MatMul,
    /// What an RMS norm scales rows by.
    Reduce,
    /// Adds a block's output to the hidden state, and normalizes that.
    Norm,
    /// The activation of a feed-forward network.
    Gate,
    /// Adds a bias to rows, or keeps them between two limits.
    Bias,
    /// The embeddings of tokens, which are rows of a matrix.
    Embed,
    /// Writes keys and values to the cache.
    Cache,
    /// Packs 8-bit keys and values into 4 bits, or opens them again.
    Pack,
    /// Makes the queries that [`AttendMany`](Self::AttendMany) reads.
    Query,
    /// Attention.
    Attend,
    /// Attention of many rows of one conversation, with cooperative matrices.
    AttendMany,
    /// Rotates back what that adds up where the values of the cache are rotated.
    Turn,
    /// Attention whose scores depend on how far two rows are apart, in encoders of
    /// sounds.
    Relative,
    /// The gates and the convolution between the two maps of a Conformer's convolution
    /// module.
    Convolve,
    /// Chooses the experts of each row from its router's scores.
    Choose,
    /// Sorts the pairs of a row and an expert by expert, for the matrix
    /// units.
    Sort,
    /// Puts the rows of pairs where the matrix units read them.
    Gather,
    /// Adds what the experts of each row put out to its hidden state.
    Mix,
    /// Short convolutions over positions: LFM's, and those of the signals of
    /// Mamba blocks and delta nets.
    Conv,
    /// The norms of what Mamba 1 and PLaMo 2 make of their signal before
    /// their scan: the time step in low-rank form, B and C.
    LowRank,
    /// The scan of Mamba blocks.
    Scan,
    /// The same for many rows, a chunk of them at a time.
    ScanMany,
    /// Delta nets: linear attention through a matrix per head.
    Delta,
    /// The same for many rows, a chunk of them at a time.
    DeltaMany,
    /// The gates and norms between a recurrent block and its output.
    Gated,
    /// The inputs that each layer has of its own (Gemma 4, Gemma 3n).
    Inputs,
    /// Gemma 3n's residual streams: made, predicted, corrected and merged.
    Streams,
    /// Gates of a network of which only the largest pass (Gemma 3n).
    Sparse,
    /// What latent attention does between its products: the rows of the
    /// cache, the norm of compressed queries, and the parts of queries.
    Latent,
    /// The most likely tokens of rows of logits, which are all that crosses
    /// a slow bus.
    Top,
}

/// A program that a backend has translated. It can be run any number of
/// times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Compiled(pub usize);

/// The most specialization constants a kernel has.
pub const CONSTANTS: usize = 7;

/// Bytes of parameters that every device takes with a dispatch.
pub const PUSH_BYTES: usize = 128;

/// A kernel's parameters: first addresses, then numbers.
#[derive(Clone, Debug, Default)]
pub struct Push(Vec<u8>);

impl Push {
    pub fn new() -> Push {
        Push(Vec::with_capacity(PUSH_BYTES))
    }

    /// Adds the address of a span.
    pub fn span(mut self, span: &Span) -> Push {
        self.0.extend_from_slice(&span.address.to_le_bytes());
        self
    }

    pub fn u32(mut self, value: usize) -> Push {
        let value = u32::try_from(value).expect("a parameter of a kernel");
        self.0.extend_from_slice(&value.to_le_bytes());
        self
    }

    pub fn f32(mut self, value: f32) -> Push {
        self.0.extend_from_slice(&value.to_le_bytes());
        self
    }

    pub fn bytes(&self) -> &[u8] {
        assert!(self.0.len() <= PUSH_BYTES, "too many parameters");
        &self.0
    }
}

/// How many workgroups a dispatch has, in three directions.
#[derive(Clone, Copy, Debug)]
pub struct Groups(pub [u32; 3]);

/// One run of a kernel.
#[derive(Clone, Debug)]
pub struct Dispatch {
    pub kernel: Kernel,
    /// Specialization constants, by their number in the shader.
    pub constants: [u32; CONSTANTS],
    pub push: Push,
    pub groups: Groups,
    /// Memory it reads and writes. Weights are left out, since nothing
    /// writes them.
    pub reads: Vec<Span>,
    pub writes: Vec<Span>,
}

#[derive(Clone, Debug)]
pub enum Step {
    Dispatch(Dispatch),
    Copy {
        from: Span,
        to: Span,
    },
    /// Fills memory with a byte.
    Fill(Span, u8),
    /// Copies what earlier dispatches wrote to memory that the CPU reads.
    /// Later ones do not wait for it.
    CopyOut {
        from: Span,
        to: Span,
    },
    /// What comes before ends before what comes after begins.
    Barrier,
}

/// A list of steps.
#[derive(Clone, Debug, Default)]
pub struct Program {
    pub steps: Vec<Step>,
    /// What the steps since the last barrier read and wrote.
    read: Vec<Span>,
    written: Vec<Span>,
}

impl Program {
    pub fn new() -> Program {
        Program::default()
    }

    pub fn dispatch(&mut self, dispatch: Dispatch) {
        self.depend(&dispatch.reads, &dispatch.writes);
        self.steps.push(Step::Dispatch(dispatch));
    }

    pub fn copy(&mut self, from: Span, to: Span) {
        assert!(from.bytes <= to.bytes, "a copy to a shorter span");
        self.depend(&[from], &[to]);
        self.steps.push(Step::Copy { from, to });
    }

    /// Fills memory with zeros. Nothing is done where there is none, such as for the states
    /// of a model that has no recurrent ones: a fill of no bytes is an error for a card.
    pub fn clear(&mut self, span: Span) {
        if span.bytes > 0 {
            self.depend(&[], &[span]);
            self.steps.push(Step::Fill(span, 0));
        }
    }

    /// Fills memory with what is no number, neither as floats nor as half floats. What
    /// reads it before another step has written to it shows in the results then.
    #[cfg(test)]
    pub fn spoil(&mut self, span: Span) {
        self.depend(&[], &[span]);
        self.steps.push(Step::Fill(span, 0xFF));
    }

    /// Copies a result for the CPU. No later step may write `from`.
    pub fn copy_out(&mut self, from: Span, to: Span) {
        assert!(from.bytes <= to.bytes, "a copy to a shorter span");
        // Where the CPU reads what shaders wrote, there is nothing to copy.
        if from.address != to.address {
            self.steps.push(Step::CopyOut { from, to });
        }
    }

    /// Puts a barrier in when a step with these reads and writes has to wait
    /// for an earlier one.
    fn depend(&mut self, reads: &[Span], writes: &[Span]) {
        let meets = |spans: &[Span], others: &[Span]| {
            spans
                .iter()
                .any(|span| others.iter().any(|other| span.overlaps(other)))
        };
        let waits = meets(reads, &self.written)
            || meets(writes, &self.written)
            || meets(writes, &self.read);
        if waits {
            self.steps.push(Step::Barrier);
            self.read.clear();
            self.written.clear();
        }
        self.read.extend_from_slice(reads);
        self.written.extend_from_slice(writes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(address: u64, bytes: u64) -> Span {
        Span {
            block: 0,
            offset: address,
            bytes,
            address,
        }
    }

    fn step(reads: &[Span], writes: &[Span]) -> Dispatch {
        Dispatch {
            kernel: Kernel::MatVec,
            constants: [0; CONSTANTS],
            push: Push::new(),
            groups: Groups([1; 3]),
            reads: reads.to_vec(),
            writes: writes.to_vec(),
        }
    }

    fn barriers(program: &Program) -> usize {
        let barrier = |step: &&Step| matches!(step, Step::Barrier);
        program.steps.iter().filter(barrier).count()
    }

    #[test]
    fn steps_wait_for_what_they_read() {
        let (a, b, c) = (span(0, 16), span(16, 16), span(32, 16));
        let mut program = Program::new();
        program.dispatch(step(&[a], &[b]));
        program.dispatch(step(&[a], &[c]));
        assert_eq!(barriers(&program), 0, "they share an input only");
        program.dispatch(step(&[b.slice(8, 8)], &[a]));
        assert_eq!(barriers(&program), 1, "it reads what the first wrote");
        program.dispatch(step(&[c], &[b.slice(0, 8)]));
        assert_eq!(barriers(&program), 1, "that half is not read any more");
        program.dispatch(step(&[], &[c]));
        assert_eq!(barriers(&program), 2, "it overwrites an input");
        program.dispatch(step(&[], &[c]));
        assert_eq!(barriers(&program), 3, "it overwrites an output");
    }

    #[test]
    fn nothing_is_filled_where_there_is_no_memory() {
        let mut program = Program::new();
        program.clear(span(16, 0));
        assert!(program.steps.is_empty(), "a card takes no fill of no bytes");
        program.clear(span(16, 4));
        assert!(matches!(program.steps[..], [Step::Fill(at, 0)] if at.bytes == 4));
    }
}
