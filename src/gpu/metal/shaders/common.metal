// What every shader starts with.
//
// Buffers are passed by address. The numbers that the recorder calls
// specialization constants are function constants, and each shader names those
// that it has.

#include <metal_stdlib>
using namespace metal;

// A slot or a tile of sorted pairs of a row and an expert that holds none.
constant uint NONE = 0xFFFFFFFFu;

// Sums and maxima over a threadgroup of several SIMD groups.
float3 workgroup_add(float3 value, threadgroup float3* reduced, uint simd, uint simds,
                     uint lane) {
    value = simd_sum(value);
    if (simds > 1) {
        if (lane == 0) {
            reduced[simd] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        value = 0.0f;
        for (uint i = 0; i < simds; i++) {
            value += reduced[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return value;
}

float workgroup_max(float value, threadgroup float3* reduced, uint simd, uint simds, uint lane) {
    value = simd_max(value);
    if (simds > 1) {
        if (lane == 0) {
            reduced[simd].x = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        value = reduced[0].x;
        for (uint i = 1; i < simds; i++) {
            value = max(value, reduced[i].x);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return value;
}

float inverse_root(float value) {
    return rsqrt(value);
}
