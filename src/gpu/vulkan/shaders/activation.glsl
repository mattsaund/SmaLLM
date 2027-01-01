// The activations of feed-forward networks, as in `Activation`. Each takes
// the gates and the up projections and gives what the down projection reads.
// `one` and `two` are the parameters of those that have any.

const uint SILU = 0;
const uint GELU = 1;
const uint GELU_EXACT = 2;
const uint SWIGLU_OAI = 3;
const uint SITU = 4;
const uint RELU_SQUARED = 5;
const uint XIELU = 6;
const uint SILU_CLAMPED = 7;
const uint RELU = 8;
const uint GELU_QUICK = 9;

vec4 tanh4(vec4 x) {
    // Some drivers get tanh of large numbers wrong.
    return tanh(clamp(x, -20.0, 20.0));
}

vec4 erf4(vec4 z) {
    vec4 t = 1.0 / fma(vec4(0.3275911), abs(z), vec4(1.0));
    vec4 poly = fma(t, vec4(1.061405429), vec4(-1.453152027));
    poly = fma(t, poly, vec4(1.421413741));
    poly = fma(t, poly, vec4(-0.284496736));
    poly = t * fma(t, poly, vec4(0.254829592));
    return sign(z) * fma(-poly, exp(-z * z), vec4(1.0));
}

vec4 activate(uint kind, vec4 g, vec4 u, vec4 p) {
    if (kind == SILU) {
        return g / (1.0 + exp(-g)) * u;
    }
    if (kind == GELU) {
        vec4 z = 0.7978846 * g * fma(0.044715 * g, g, vec4(1.0));
        return g / (1.0 + exp(-2.0 * z)) * u;
    }
    if (kind == GELU_QUICK) {
        return g / (1.0 + exp(-1.702 * g)) * u;
    }
    if (kind == GELU_EXACT) {
        return 0.5 * g * (1.0 + erf4(g * 0.70710678)) * u;
    }
    if (kind == SWIGLU_OAI) {
        vec4 x = min(g, 7.0);
        return x / (1.0 + exp(-1.702 * x)) * (clamp(u, -7.0, 7.0) + 1.0);
    }
    if (kind == SITU) {
        vec4 up = p.y > 0.0 ? p.y * tanh4(u / p.y) : u;
        return p.x * tanh4(g / p.x) / (1.0 + exp(-g)) * up;
    }
    if (kind == SILU_CLAMPED) {
        vec4 x = min(g, p.x);
        return x / (1.0 + exp(-x)) * clamp(u, -p.y, p.y);
    }
    if (kind == RELU) {
        return max(g, 0.0) * u;
    }
    if (kind == RELU_SQUARED) {
        vec4 positive = max(g, 0.0);
        return positive * positive * u;
    }
    if (kind == XIELU) {
        // p: the factors below and above zero, the slope, and the knee.
        vec4 above = p.y * g * g;
        vec4 below = (exp(min(g, p.w)) - 1.0 - g) * p.x;
        return fma(vec4(p.z), g, mix(below, above, greaterThan(g, vec4(0.0)))) * u;
    }
    return g * u;
}
