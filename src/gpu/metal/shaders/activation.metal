// The activations of feed-forward networks, as in `Activation`. Each takes
// the gates and the up projections and gives what the down projection reads.
// `p` has the parameters of those that have any.

constant uint SILU = 0;
constant uint GELU = 1;
constant uint GELU_EXACT = 2;
constant uint SWIGLU_OAI = 3;
constant uint SITU = 4;
constant uint RELU_SQUARED = 5;
constant uint XIELU = 6;
constant uint SILU_CLAMPED = 7;
constant uint RELU = 8;
constant uint GELU_QUICK = 9;

float4 tanh4(float4 x) {
    return tanh(clamp(x, -20.0f, 20.0f));
}

float4 erf4(float4 z) {
    float4 t = 1.0f / (1.0f + 0.3275911f * abs(z));
    float4 poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
                + t * (-1.453152027f + t * 1.061405429f))));
    return sign(z) * (1.0f - poly * exp(-z * z));
}

float4 activate(uint kind, float4 g, float4 u, float4 p) {
    if (kind == SILU) {
        return g / (1.0f + exp(-g)) * u;
    }
    if (kind == GELU) {
        float4 z = 0.7978846f * g * (1.0f + 0.044715f * g * g);
        return g / (1.0f + exp(-2.0f * z)) * u;
    }
    if (kind == GELU_QUICK) {
        return g / (1.0f + exp(-1.702f * g)) * u;
    }
    if (kind == GELU_EXACT) {
        return 0.5f * g * (1.0f + erf4(g * 0.70710678f)) * u;
    }
    if (kind == SWIGLU_OAI) {
        float4 x = min(g, 7.0f);
        return x / (1.0f + exp(-1.702f * x)) * (clamp(u, -7.0f, 7.0f) + 1.0f);
    }
    if (kind == SITU) {
        float4 up = p.y > 0.0f ? p.y * tanh4(u / p.y) : u;
        return p.x * tanh4(g / p.x) / (1.0f + exp(-g)) * up;
    }
    if (kind == SILU_CLAMPED) {
        float4 x = min(g, p.x);
        return x / (1.0f + exp(-x)) * clamp(u, -p.y, p.y);
    }
    if (kind == RELU) {
        return max(g, 0.0f) * u;
    }
    if (kind == RELU_SQUARED) {
        float4 positive = max(g, 0.0f);
        return positive * positive * u;
    }
    if (kind == XIELU) {
        // p: the factors below and above zero, the slope, and the knee.
        float4 above = p.y * g * g;
        float4 below = (exp(min(g, p.w)) - 1.0f - g) * p.x;
        return (select(below, above, g > 0.0f) + p.z * g) * u;
    }
    return g * u;
}
