//! Scores of attention that half floats are too coarse for, and larger ones than they hold.

use super::*;

/// A model whose scores all have `score` on top of what they would be, which changes nothing
/// about its attention. Half of the elements of queries and keys make that.
fn with_scores_near(score: f32, head_dim: usize) -> TinyModel {
    let mut tiny = TinyModel::new("qwen2", TensorType::F32);
    (tiny.key_length, tiny.rope_dims) = (head_dim, head_dim / 2);
    // Products are divided by the root of the width.
    tiny.qk_offset = (2.0 * score / (head_dim as f32).sqrt()).sqrt();
    tiny
}

/// Many rows at once give logits that are as near to those of an exact cache as the CPU's
/// are with the same kind of cache. Integers are coarse themselves for keys like these.
#[test]
#[ignore = "needs a GPU"]
fn large_scores_are_as_exact_as_on_the_cpu() {
    let Some(info) = device() else { return };
    let mut caches = vec![CacheType::F16];
    if gpu::has(&info, Feature::SmallCache) {
        caches.extend([CacheType::Q8, CacheType::Q4]);
    }
    let mut bad = Vec::new();
    for head_dim in [32, 64, 128, 256] {
        for score in [1.0, 300.0, 3e3, 3e4, 2e5] {
            let tiny = with_scores_near(score, head_dim);
            let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
            let tokens = random_tokens(&model, 600);
            let logits = |batch, device, cache| {
                let mut session = session_with(&model, batch, device, cache);
                let mut rows = Vec::new();
                let each = |_: usize, row: &[f32]| rows.push(row.to_vec());
                session.eval_each(&tokens, each).unwrap();
                rows
            };
            let exact = logits(64, None, CacheType::F32);
            // The average, since how large numbers are rounded is a matter of chance.
            let error = |rows: Vec<Vec<f32>>| {
                let errors = exact.iter().zip(&rows).map(|(a, b)| difference(a, b));
                errors.sum::<f32>() / exact.len() as f32
            };
            for &cache in &caches {
                let cpu = error(logits(64, None, cache));
                // Pages are packed between batches, so those are short where it matters.
                let batch = if cache == CacheType::Q4 { 64 } else { 512 };
                let card = error(logits(batch, Some(info.clone()), cache));
                println!("{head_dim:3} {score:6} {cache:?} {cpu:.4} {card:.4}");
                if card > (1.5 * cpu).max(0.01) {
                    bad.push((head_dim, score, cache, cpu, card));
                }
            }
        }
    }
    assert!(bad.is_empty(), "differ: {bad:?}");
}

/// The rows of a prompt are the same to the last bit in batches of any size, as long as half
/// floats are exact enough for their scores. So no group of rows is computed a second time
/// because it has room left, or because some of its rows see less than the others.
///
/// This cannot hold for a cache of 4-bit integers. It packs pages between batches, and a row
/// sees more of them packed where batches are short.
#[test]
#[ignore = "needs a GPU"]
fn the_size_of_a_batch_changes_no_digit() {
    let Some(info) = device() else { return };
    let mut models = Vec::new();
    for head_dim in [32, 64, 128, 256] {
        let mut tiny = TinyModel::new("qwen3", TensorType::F32);
        tiny.key_length = head_dim;
        models.push((format!("heads of {head_dim}"), tiny));
    }
    let mut tiny = TinyModel::new("gemma2", TensorType::F32);
    tiny.window = 40;
    models.push(("a window".to_string(), tiny));
    let mut caches = vec![CacheType::F16];
    if gpu::has(&info, Feature::SmallCache) {
        caches.push(CacheType::Q8);
    }
    for (name, tiny) in models {
        let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
        let tokens = random_tokens(&model, 600);
        for &cache in &caches {
            let logits = |batch| {
                let mut session = session_with(&model, batch, Some(info.clone()), cache);
                let mut rows = Vec::new();
                let each = |_: usize, row: &[f32]| rows.push(row.to_vec());
                session.eval_each(&tokens, each).unwrap();
                rows
            };
            let whole = logits(600);
            for batch in [45, 64, 300] {
                let rows = logits(batch);
                let other = whole.iter().zip(&rows).position(|(a, b)| a != b);
                assert_eq!(other, None, "{name}, {cache:?}, batches of {batch}");
            }
        }
    }
}
