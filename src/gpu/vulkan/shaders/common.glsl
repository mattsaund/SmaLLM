// What every shader starts with.
//
// Buffers are passed by address, so there are no descriptor sets. All storage
// is 32-bit words. Half floats are unpacked from them, so no device needs
// 16-bit storage.

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(buffer_reference, scalar, buffer_reference_align = 16) restrict readonly buffer Quads {
    uvec4 at[];
};
layout(buffer_reference, scalar, buffer_reference_align = 16) restrict readonly buffer Vecs {
    vec4 at[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict readonly buffer Words {
    uint at[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict readonly buffer Floats {
    float at[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict buffer Output {
    float at[];
};

// The sum of four numbers.
//
// A loop that adds up products keeps its sums as vectors, to which `fma` adds the products
// of two others, and brings them together at the end. `dot`, or a product and a sum, would
// leave it to the compiler to fuse the two. Where calculations are marked as having to be
// done as written (`exact.rs`), it may not.
float sum_of(vec4 x) {
    return (x.x + x.y) + (x.z + x.w);
}
