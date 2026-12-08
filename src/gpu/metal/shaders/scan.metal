// The scan of Mamba blocks. The channels of Mamba 2's and PLaMo 2's form
// heads, and the state of a head decays by one rate per token:
//
//     dt = softplus(time step + bias)          one per head
//     s  = s * exp(dt * a) + dt * x * B        a row of `STATE` floats per channel
//     y  = s . C + d * x
//
// In Mamba 1 every channel is a head of its own, and each element of its
// state decays at a rate of its own, `exp(dt * a[element])`. Its state is
// kept element by element, as `forward/mamba.rs` keeps it.
//
// Mamba 2's B and C are in the convolved signal, a pair for each group of
// heads. Those of Mamba 1 and PLaMo 2 come from a projection of their own,
// the same for all heads.
//
// The scan is sequential over a conversation's rows and parallel over its
// channels. A SIMD group takes one channel, whose row of the state stays in
// its registers through the rows, a few floats in each thread. The sums of a
// row are a SIMD group's, so no step waits for another SIMD group.

// Floats of state per channel, and channels of a head.
constant uint STATE [[function_constant(1)]];
constant uint HEAD_DIM [[function_constant(2)]];
// 1: the time steps are tiles. 2: so are B and C. 4: each element of the
// state decays at its own rate (Mamba 1).
constant uint LAYOUT [[function_constant(3)]];
// The time steps still need their bias.
constant uint BIASED [[function_constant(4)]];

constant bool TILED_STEPS = (LAYOUT & 1) != 0;
constant bool TILED_BC = (LAYOUT & 2) != 0;
constant bool PER_ELEMENT = (LAYOUT & 4) != 0;
// Floats of a channel's state in each thread, and the most there are: those
// of the most state that `device/support.rs` lets through.
constant uint PER_LANE = (STATE + 31) / 32;
constant uint MOST_PER_LANE = 8;

struct Push {
    // The convolved signal of every row: `inner` channels of x first.
    device const float* signal;
    // Each head's time steps, and their biases.
    device const float* steps;
    device const float* step_bias;
    // B and C of every row: the first group's B at `b_column`, its C at
    // `c_column`, and the next group's `group_stride` further.
    device const float* bc;
    // The decay rates: one for each head, or in Mamba 1 one for each element
    // of each channel's state, element by element.
    device const float* a;
    device const float* d;
    device float* y;
    device const Part* parts;
    uint signal_stride;
    uint step_stride;
    uint step_column;
    uint bc_stride;
    uint b_column;
    uint c_column;
    uint group_stride;
    uint inner;
    uint heads_per_group;
    // Where the scan's part of the block's state starts among the
    // conversation's, in floats.
    uint state;
};

// Where element `n` of channel `channel`'s state is.
uint element_at(constant Push& p, uint channel, uint n) {
    if (PER_ELEMENT) {
        return p.state + n * p.inner + channel;
    }
    return p.state + channel * STATE + n;
}

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint simd [[simdgroup_index_in_threadgroup]],
                uint simds [[simdgroups_per_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    uint channel = group.x * simds + simd;
    Part part = p.parts[group.y];
    // A conversation's rows are scanned by the threadgroups of its first row.
    if (group.y != part.first || channel >= p.inner) {
        return;
    }
    uint head = channel / HEAD_DIM;
    uint group_of_heads = head / p.heads_per_group;
    uint b_at = p.b_column + group_of_heads * p.group_stride;
    uint c_at = p.c_column + group_of_heads * p.group_stride;
    float s[MOST_PER_LANE];
    // Mamba 1's rates of the elements in this thread.
    float rates[MOST_PER_LANE];
    for (uint j = 0; j < PER_LANE; j++) {
        uint n = lane + j * 32;
        s[j] = n < STATE ? part.state[element_at(p, channel, n)] : 0.0f;
        rates[j] = PER_ELEMENT && n < STATE ? p.a[n * p.inner + channel] : 0.0f;
    }
    float rate = PER_ELEMENT ? 0.0f : p.a[head];
    float skip = p.d[head];
    float bias = BIASED != 0 ? p.step_bias[head] : 0.0f;
    for (uint t = 0; t < part.count; t++) {
        uint row = part.first + t;
        float step = projected(p.steps, TILED_STEPS, row, p.step_column + head, p.step_stride);
        float delta = softplus(step + bias);
        float decay = exp(delta * rate);
        float x = p.signal[row * p.signal_stride + channel];
        float gain = x * delta;
        float sum = 0.0f;
        for (uint j = 0; j < PER_LANE; j++) {
            uint n = lane + j * 32;
            if (n < STATE) {
                float factor = PER_ELEMENT ? exp(delta * rates[j]) : decay;
                float b = projected(p.bc, TILED_BC, row, b_at + n, p.bc_stride);
                float c = projected(p.bc, TILED_BC, row, c_at + n, p.bc_stride);
                s[j] = s[j] * factor + gain * b;
                sum += s[j] * c;
            }
        }
        sum = simd_sum(sum);
        if (lane == 0) {
            p.y[row * p.inner + channel] = sum + skip * x;
        }
    }
    for (uint j = 0; j < PER_LANE; j++) {
        uint n = lane + j * 32;
        if (n < STATE) {
            part.state[element_at(p, channel, n)] = s[j];
        }
    }
}
