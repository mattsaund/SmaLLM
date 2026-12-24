//! What a decoder with an encoder does besides: reading a prompt with the
//! encoder, or taking the rows that another file's made, and attending to
//! those (see `model/cross.rs`).

use super::*;
use crate::model::cross::CrossWeights;
use crate::model::encoder;
use crate::model::session::Input;

/// Why such a context must have room for what the encoder makes.
const ROOM: &str = "the context of a model with an encoder has room for it";

impl Worker {
    /// Keeps in `context` what each block of the decoder attends to: what the
    /// model's encoder makes of `tokens`, which it was checked to take, or
    /// `rows` of media, which `tokens` stand for.
    pub fn encode(&mut self, context: &mut Context, tokens: &[u32], rows: Option<&[f32]>) {
        let model: &Model = &self.model;
        let cross = model
            .weights()
            .extras
            .cross
            .as_ref()
            .expect("a model with one");
        let config = model.config();
        let scales = Arc::clone(context.applied.at(0));
        let engine = Engine {
            kernels: self.kernels,
            pool: self.batch_pool.as_ref().unwrap_or(&self.pool),
            map: model.gguf().mapping(),
            adapters: model.adapters(),
            scales: &scales,
            tiles: true,
        };
        let acts = &mut self.scratch.acts;
        let made;
        let rows = match (rows, &cross.encoder) {
            (Some(rows), _) => rows,
            (None, Some(own)) => {
                made = encoder::read(&engine, acts, config, own, Input::Tokens(tokens));
                &made[..]
            }
            (None, None) => unreachable!("a model without an encoder gets rows"),
        };
        let encoded = context.encoded.as_mut().expect(ROOM);
        encoded.clear();
        encoded.scales = Arc::clone(&scales);
        encoded.kv.reserve(tokens.len());
        // Every block has as many heads, of the same width.
        let kv_dim = cross.blocks.first().map_or(0, |w| w.spec.kv_dim());
        let mut keys = vec![0.0; tokens.len() * kv_dim];
        let mut values = vec![0.0; tokens.len() * kv_dim];
        for (layer, w) in cross.blocks.iter().enumerate() {
            let mut targets = [Target::new(&w.k, &mut keys), Target::new(&w.v, &mut values)];
            engine.multiply(acts, rows, config.n_embd, &mut targets);
            if let Some(norm) = &w.k_norm {
                for key in keys.chunks_exact_mut(kv_dim) {
                    norm.apply(self.kernels, key, config.norm_eps);
                }
            }
            let rows = keys.chunks_exact(kv_dim).zip(values.chunks_exact(kv_dim));
            for (position, (key, value)) in rows.enumerate() {
                encoded.kv.write(layer, position, key, value);
            }
        }
        encoded.kv.set_len(tokens.len());
        encoded.tokens.extend_from_slice(tokens);
    }
}

impl Pass<'_, '_> {
    /// Attends to what the encoder made. Adds the result to the active rows
    /// `x`. `h` is scratch of the same size.
    pub(super) fn cross_attention(
        &mut self,
        run: &LayerRun,
        w: &CrossWeights,
        x: &mut [f32],
        h: &mut [f32],
        s: &mut AttentionScratch,
    ) {
        let (config, spec) = (self.config, &w.spec);
        let (kernels, pool) = (self.engine.kernels, self.engine.pool);
        let (d, q_dim) = (config.n_embd, spec.q_dim());
        let rows = x.len() / d;
        normalize_rows(kernels, pool, config, x, &w.norm, h);
        self.lap(Phase::Norm);
        let q = &mut s.q[..rows * q_dim];
        self.multiply(h, d, &mut [Target::new(&w.q, &mut *q)]);
        self.lap(Phase::Project);
        if let Some(norm) = &w.q_norm {
            for query in q.chunks_exact_mut(q_dim) {
                norm.apply(kernels, query, config.norm_eps);
            }
        }
        let out = &mut s.attended[..rows * q_dim];
        let query = Query {
            encoded: true,
            ..Query::plain(q, run.active.start)
        };
        let parts: &[Part<'_>] = self.parts;
        attend(&self.engine, parts, run.index, spec, &query, &s.slots, out);
        self.lap(Phase::Attention);
        self.multiply(out, q_dim, &mut [Target::new(&w.out, &mut *h)]);
        self.lap(Phase::AttentionOut);
        add_residual((kernels, pool), x, h, None, d, config.norm_eps, 1.0);
    }
}
