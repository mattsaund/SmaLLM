// Sorts the pairs of a row and an expert by expert, for the SIMD-group
// matrices. One threadgroup sorts them all.
//
// Each expert's pairs get slots one after another, padded to whole tiles of
// vectors, so that a tile is the rows of one expert. The results say which
// pair is in each slot, which slot each pair is in, and which expert each
// tile is for. Slots and tiles that hold nothing say so.
//
// Within an expert, pairs take slots in whatever order they come. That
// changes nothing: each slot's products are computed on their own, and what
// mixes them finds them by pair.

// The most experts a layer has.
constant uint MOST = 1024;

struct Push {
    device const uint* ids;
    device uint* order;
    device uint* slot_of;
    device uint* tile_expert;
    uint pairs;
    uint count;
    // Vectors in a tile, and tiles that the table has room for.
    uint tile;
    uint tiles;
};

kernel void run(constant Push& p [[buffer(0)]],
                uint index [[thread_index_in_threadgroup]],
                uint size [[threads_per_threadgroup]]) {
    threadgroup atomic_uint counts[MOST];
    threadgroup uint starts[MOST];
    threadgroup uint used_tiles;
    for (uint e = index; e < p.count; e += size) {
        atomic_store_explicit(&counts[e], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pair = index; pair < p.pairs; pair += size) {
        atomic_fetch_add_explicit(&counts[p.ids[pair]], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (index == 0) {
        uint running = 0;
        for (uint e = 0; e < p.count; e++) {
            starts[e] = running;
            uint count = atomic_load_explicit(&counts[e], memory_order_relaxed);
            running += (count + p.tile - 1) / p.tile * p.tile;
        }
        used_tiles = running / p.tile;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = index; e < p.count; e += size) {
        uint first = starts[e] / p.tile;
        uint count = atomic_load_explicit(&counts[e], memory_order_relaxed);
        uint tiles_of = (count + p.tile - 1) / p.tile;
        for (uint k = 0; k < tiles_of; k++) {
            p.tile_expert[first + k] = e;
        }
    }
    for (uint k = used_tiles + index; k < p.tiles; k += size) {
        p.tile_expert[k] = NONE;
    }
    for (uint slot = index; slot < p.tiles * p.tile; slot += size) {
        p.order[slot] = NONE;
    }
    // The slots of pairs are written over what was cleared above.
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint e = index; e < p.count; e += size) {
        atomic_store_explicit(&counts[e], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pair = index; pair < p.pairs; pair += size) {
        uint expert = p.ids[pair];
        uint slot = starts[expert] + atomic_fetch_add_explicit(&counts[expert], 1,
                                                               memory_order_relaxed);
        p.order[slot] = pair;
        p.slot_of[pair] = slot;
    }
}
