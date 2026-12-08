// Short convolutions over positions, each channel on its own: the gated ones
// of LFM's blocks, and those of the signals of Mamba blocks and delta nets.
// A row's output sums the inputs at its position and at the `TAPS - 1`
// before it, each times the kernel's weight for that distance and channel:
//
//     LFM:     out = c * sum(kernel * b * x)
//     others:  out = silu(sum(kernel * x) + bias)
//
// What came before a batch is in the conversation's state: a ring of the last
// inputs in LFM's blocks (as `conv.rs` keeps it), the inputs at the last
// `TAPS - 1` positions, oldest first, in the others (as `forward/mamba.rs`
// keeps them). The first pass makes the outputs of every row, which only
// read the state. The second stores what later rows read. Where every
// conversation has one row in the batch, one pass does both.
//
// A thread takes four channels, and a threadgroup one row of the batch, or,
// in the second pass, one conversation.

// Positions that an output sums, its own included.
constant uint TAPS [[function_constant(1)]];
// 1: LFM's gated convolution, whose ring holds `RING` inputs. 2: the signal
// of a Mamba block or of a delta net.
constant uint KIND [[function_constant(2)]];
constant uint RING [[function_constant(3)]];
// 1: the outputs. 2: the state. 3: both.
constant uint PASS [[function_constant(4)]];
// 1: the projections are tiles. 2: the outputs are tiles. 4: the outputs
// also go to `copy` as tiles, for a product of many rows (Mamba 1).
constant uint TILED [[function_constant(5)]];
// Channels of a head of PLaMo 2's Mamba blocks, whose projection has a gate
// and a signal for each head in turn. Zero for others.
constant uint TAKES_TURNS [[function_constant(6)]];

constant uint GATED = 1;
constant uint OUTPUTS = 1;
constant uint STATE = 2;
constant bool TILED_IN = (TILED & 1) != 0;
constant bool TILED_OUT = (TILED & 2) != 0;
constant bool COPIED = (TILED & 4) != 0;

struct Push {
    device const float* projections;
    device float* result;
    // The weights of each distance, distance by distance.
    device const float* weights;
    device const float* bias;
    device const Part* parts;
    // Where the outputs are copied as tiles, `out_stride` wide.
    device float* copy;
    uint channels;
    // Elements from one row of the projections to the next, and where the
    // first input is in a row: the signal, or LFM's b, followed by c and x.
    uint stride;
    uint first_column;
    // Elements from one row of the outputs to the next, and the first row of
    // the batch that has one.
    uint out_stride;
    uint out_first;
    // Where the block's state starts among its conversation's, in floats.
    uint state;
};

// Where channel `c`'s part of a projection is in a row.
uint column(constant Push& p, uint c) {
    if (TAKES_TURNS > 0) {
        return p.first_column + (c / TAKES_TURNS) * 2 * TAKES_TURNS + TAKES_TURNS
             + c % TAKES_TURNS;
    }
    return p.first_column + c;
}

// The input of channel `c` at row `row` of the batch.
float input_at(constant Push& p, uint row, uint c) {
    if (KIND == GATED) {
        float b = projected(p.projections, TILED_IN, row, p.first_column + c, p.stride);
        uint x_at = p.first_column + 2 * p.channels + c;
        return b * projected(p.projections, TILED_IN, row, x_at, p.stride);
    }
    return projected(p.projections, TILED_IN, row, column(p, c), p.stride);
}

// The input of channel `c` at a position before the batch: `back` positions
// before the conversation's first row in it, which is at `first_position`.
float kept(constant Push& p, Part part, uint first_position, int back, uint c) {
    if (KIND == GATED) {
        int position = int(first_position) - back;
        if (position < 0) {
            return 0.0f;
        }
        return part.state[p.state + (uint(position) % RING) * p.channels + c];
    }
    return part.state[p.state + (TAPS - 1 - back) * p.channels + c];
}

// The output of channel `c` at row `row`, which is row `t` of its
// conversation's.
float convolved(constant Push& p, Part part, uint row, uint t, uint c) {
    uint first_position = part.position - t;
    float sum = 0.0f;
    for (uint k = 0; k < TAPS; k++) {
        // The input's row among the conversation's.
        int s = int(t) - int(TAPS - 1) + int(k);
        float value = s >= 0 ? input_at(p, part.first + uint(s), c)
                             : kept(p, part, first_position, -s, c);
        sum += p.weights[k * p.channels + c] * value;
    }
    if (KIND == GATED) {
        uint c_at = p.first_column + p.channels + c;
        return projected(p.projections, TILED_IN, row, c_at, p.stride) * sum;
    }
    return silu(sum + p.bias[c]);
}

// Stores the inputs that later rows read, for the conversation whose rows
// begin at `row`.
void keep(constant Push& p, Part part, uint row, uint c) {
    uint count = part.count;
    if (KIND == GATED) {
        uint from = count > RING ? count - RING : 0;
        for (uint t = from; t < count; t++) {
            uint slot = (part.position + t) % RING;
            part.state[p.state + slot * p.channels + c] = input_at(p, row + t, c);
        }
        return;
    }
    // The newest inputs go last. Earlier ones move down, and are read before
    // their place is written.
    for (uint i = 0; i < TAPS - 1; i++) {
        uint from = i + count;
        float value = from < TAPS - 1 ? part.state[p.state + from * p.channels + c]
                                      : input_at(p, row + from - (TAPS - 1), c);
        part.state[p.state + i * p.channels + c] = value;
    }
}

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]]) {
    uint i = group.x * 128 + index;
    uint row = group.y;
    Part part = p.parts[row];
    uint t = row - part.first;
    if ((PASS & OUTPUTS) != 0 && row >= p.out_first) {
        float4 values = 0.0f;
        for (uint e = 0; e < 4; e++) {
            uint c = 4 * i + e;
            if (c < p.channels) {
                values[e] = convolved(p, part, row, t, c);
            }
        }
        if (4 * i < p.out_stride) {
            put4(p.result, TILED_OUT, row - p.out_first, i, p.out_stride, values);
            if (COPIED) {
                put4(p.copy, true, row - p.out_first, i, p.out_stride, values);
            }
        }
    }
    // Where both passes are one, this thread alone reads these channels of
    // the state, and it has done so.
    if ((PASS & STATE) == 0 || t != 0) {
        return;
    }
    for (uint e = 0; e < 4; e++) {
        uint c = 4 * i + e;
        if (c < p.channels) {
            keep(p, part, row, c);
        }
    }
}
