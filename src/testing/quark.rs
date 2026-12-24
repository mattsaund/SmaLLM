//! A small Quark for unit tests. Its blocks with a window have a short
//! convolution beside attention, and every block after the first takes parts
//! of the first one's values.

use super::mixture::File;
use super::{Rng, TinyModel};
use crate::gguf::testing::Builder;

/// Positions that a convolution reads.
const TAPS: usize = 4;

impl TinyModel {
    pub(super) fn set_quark(&mut self) {
        self.n_layer = 5;
        self.window = 3;
        self.qk_norm = true;
        self.post_norm = true;
        // With the first seed's weights, an activation lies so close to the
        // edge between two 8-bit values that the last bit of a sum decides,
        // and that is another one in a large batch.
        self.seed = 2;
    }

    /// Whether layer `index` sees every position, and has no convolution.
    fn sees_all(index: usize) -> bool {
        index % 4 == 3
    }

    /// Serializes a Quark as the bytes of a GGUF file.
    pub(super) fn build_quark(&self) -> Vec<u8> {
        let mut builder = Builder::new();
        let mut f = File {
            spec: self,
            builder: &mut builder,
            rng: Rng(self.seed),
        };
        let (d, hd, heads) = (self.n_embd, self.head_dim(), self.n_head);
        // Blocks that see everything share key/value heads.
        let kv_heads = |index: usize| match Self::sees_all(index) {
            true => self.n_head_kv,
            false => heads,
        };
        f.builder
            .string("general.architecture", self.arch)
            .string("general.name", "tiny test model");
        f.number("context_length", 512);
        f.number("embedding_length", d);
        f.number("block_count", self.n_layer);
        f.number("feed_forward_length", self.n_ff);
        f.number("attention.head_count", heads);
        f.each("attention.head_count_kv", kv_heads);
        f.number("attention.key_length", hd);
        f.number("attention.value_length", hd);
        f.number("attention.sliding_window", self.window);
        f.flags(
            "attention.sliding_window_pattern",
            [true, true, true, false],
        );
        f.float("attention.layer_norm_rms_epsilon", 1e-5);
        f.float("rope.freq_base", 40000.0);
        f.float("rope.freq_base_swa", 1000.0);
        f.float("rope.scaling.attn_factor", 1.2);
        f.number("shortconv.l_cache", TAPS);
        f.vocabulary();

        // The embeddings are the output as well.
        f.matrix("token_embd", self.n_vocab, d);
        f.norm("token_embd_norm", d);
        f.norm("output_norm", d);
        f.vector("rope_freqs.weight", hd / 2, 1.0, 4.0);
        for layer in 0..self.n_layer {
            let name = |part: &str| format!("blk.{layer}.{part}");
            let kv = kv_heads(layer);
            for norm in [
                "attn_norm",
                "post_attention_norm",
                "ffn_norm",
                "post_ffw_norm",
            ] {
                f.norm(&name(norm), d);
            }
            f.matrix(&name("attn_q"), heads * hd, d);
            f.matrix(&name("attn_k"), kv * hd, d);
            f.matrix(&name("attn_v"), kv * hd, d);
            f.matrix(&name("attn_output"), d, heads * hd);
            f.norm(&name("attn_q_norm"), hd);
            f.norm(&name("attn_k_norm"), hd);
            if layer > 0 {
                let parts = kv * (1 + heads);
                f.table(&name("attn_value_res_z.weight"), parts, d);
                f.table(&name("attn_value_res_lambda.weight"), kv, heads);
            }
            if !Self::sees_all(layer) {
                f.vector(&name("attn_sinks.weight"), heads, -1.0, 2.0);
                f.vector(&name("local_mix.weight"), d, 0.1, 0.9);
                f.table(&name("shortconv.conv.weight"), d, TAPS);
                f.matrix(&name("shortconv.in_proj"), 3 * d, d);
                f.matrix(&name("shortconv.out_proj"), d, d);
            }
            f.matrix(&name("ffn_gate"), self.n_ff, d);
            f.matrix(&name("ffn_up"), self.n_ff, d);
            f.matrix(&name("ffn_down"), d, self.n_ff);
        }
        builder.build()
    }
}
