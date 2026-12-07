// Chooses the experts of each row from its router's scores, as `choose` in
// `forward.rs` does. A threadgroup takes one row, and it is one SIMD group.
//
// The scores become weights, the best `used` of them are chosen (after the
// choice bias, which does not change the weights), and the weights of those
// are softmaxed, normalized or scaled as the model says. Of equal scores,
// the expert with the lower number wins, as on the CPU.
//
// A token waits for this step, so it is kept short: each thread keeps the
// experts whose number is its own modulo 32, and every sum and maximum is
// the SIMD group's, without a barrier.
//
// The shaders are compiled with fast math, which may take infinities for
// any number, so a key that is out of the running is the lowest float.

// 0: a softmax over every score. 1: a sigmoid of each. 2: a softmax over the
// chosen scores only. 3: the square root of each score's softplus.
constant uint GATING [[function_constant(1)]];
// 1: the weights are divided by their sum. 2: there is a choice bias. 4: the
// router read rows that are still to be scaled by their norm, which multiplies
// the scores.
constant uint FLAGS [[function_constant(2)]];

// The most experts a layer has, and the most that a row goes through.
constant uint MOST = 1024;
constant uint MOST_USED = 16;
constant float LOWEST = -FLT_MAX;

struct Push {
    device const float* scores;
    device const float* bias;
    device uint* ids;
    device float* weights;
    // What each row's norm scales it by.
    device const float* norms;
    uint count;
    uint used;
    // Floats from one row's scores to the next.
    uint stride;
    // Added to the sum of the weights, or zero for a floor under it.
    float sum_eps;
    float scale;
};

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_simdgroup]]) {
    // Each expert's weight, and what it is chosen by. A thread only reads and
    // writes its own experts'.
    threadgroup float weighed[MOST];
    threadgroup float keys[MOST];
    uint row = group.x;
    float norm = (FLAGS & 4) != 0 ? p.norms[row] : 1.0f;
    float top = LOWEST;
    for (uint e = lane; e < p.count; e += 32) {
        float score = p.scores[row * p.stride + e] * norm;
        weighed[e] = score;
        top = max(top, score);
    }
    if (GATING == 0) {
        top = simd_max(top);
        float sum = 0.0f;
        for (uint e = lane; e < p.count; e += 32) {
            float odds = exp(weighed[e] - top);
            weighed[e] = odds;
            sum += odds;
        }
        sum = simd_sum(sum);
        for (uint e = lane; e < p.count; e += 32) {
            weighed[e] /= sum;
        }
    } else if (GATING == 1) {
        for (uint e = lane; e < p.count; e += 32) {
            weighed[e] = 1.0f / (1.0f + exp(-weighed[e]));
        }
    } else if (GATING == 3) {
        for (uint e = lane; e < p.count; e += 32) {
            float score = weighed[e];
            float softplus = score > 20.0f ? score : log(1.0f + exp(score));
            weighed[e] = sqrt(softplus);
        }
    }
    for (uint e = lane; e < p.count; e += 32) {
        keys[e] = weighed[e] + ((FLAGS & 2) != 0 ? p.bias[e] : 0.0f);
    }

    // The best key that is left, then the lowest expert that has it. Each
    // thread looks at its experts in order, so a later equal one does not
    // replace an earlier one. The thread of the chosen expert takes it out
    // of the running.
    float chosen[MOST_USED];
    uint experts[MOST_USED];
    for (uint j = 0; j < p.used; j++) {
        float best = LOWEST;
        uint which = MOST;
        for (uint e = lane; e < p.count; e += 32) {
            if (keys[e] > best) {
                best = keys[e];
                which = e;
            }
        }
        float most = simd_max(best);
        uint expert = simd_min(which < MOST && best == most ? which : MOST);
        bool none = expert >= MOST;
        expert = none ? 0 : expert;
        bool mine = expert % 32 == lane;
        // Fewer experts than are used: the rest weigh nothing.
        float weight = simd_max(mine ? weighed[expert] : LOWEST);
        chosen[j] = none ? 0.0f : weight;
        experts[j] = expert;
        if (mine && !none) {
            keys[expert] = LOWEST;
        }
    }
    if (lane != 0) {
        return;
    }
    if (GATING == 2) {
        float most = LOWEST;
        for (uint j = 0; j < p.used; j++) {
            most = max(most, chosen[j]);
        }
        float sum = 0.0f;
        for (uint j = 0; j < p.used; j++) {
            chosen[j] = exp(chosen[j] - most);
            sum += chosen[j];
        }
        for (uint j = 0; j < p.used; j++) {
            chosen[j] /= sum;
        }
    }
    if ((FLAGS & 1) != 0) {
        float sum = 0.0f;
        for (uint j = 0; j < p.used; j++) {
            sum += chosen[j];
        }
        // The floor is llama.cpp's, so a row of tiny weights stays finite.
        sum = p.sum_eps == 0.0f ? max(sum, 6.1035156e-5f) : sum + p.sum_eps;
        for (uint j = 0; j < p.used; j++) {
            chosen[j] /= sum;
        }
    }
    for (uint j = 0; j < p.used; j++) {
        p.ids[row * p.used + j] = experts[j];
        p.weights[row * p.used + j] = chosen[j] * p.scale;
    }
}
