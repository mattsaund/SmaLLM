// Sums and maxima over a workgroup of several subgroups.

shared vec3 reduced[64];

vec3 workgroup_add(vec3 value) {
    value = subgroupAdd(value);
    if (gl_NumSubgroups > 1) {
        if (subgroupElect()) {
            reduced[gl_SubgroupID] = value;
        }
        barrier();
        value = vec3(0.0);
        for (uint i = 0; i < gl_NumSubgroups; i++) {
            value += reduced[i];
        }
        barrier();
    }
    return value;
}

float workgroup_add(float value) {
    return workgroup_add(vec3(value, 0.0, 0.0)).x;
}

float workgroup_max(float value) {
    value = subgroupMax(value);
    if (gl_NumSubgroups > 1) {
        if (subgroupElect()) {
            reduced[gl_SubgroupID].x = value;
        }
        barrier();
        value = reduced[0].x;
        for (uint i = 1; i < gl_NumSubgroups; i++) {
            value = max(value, reduced[i].x);
        }
        barrier();
    }
    return value;
}
