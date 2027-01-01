//! Long contexts, which several workgroups share out for each head of a row.

use super::super::record::context_parts;
use super::*;

/// Models that use every option of the attention kernel. Their windows are longer than a
/// page of the cache, so that those are shared out too.
fn models() -> Vec<(String, TinyModel)> {
    let mut models: Vec<(String, TinyModel)> = [
        "llama", "qwen3", "gemma2", "gemma4", "gpt-oss", "bloom", "llama4", "lfm3", "afmoe",
        "olmo2", "mistral3",
    ]
    .map(|arch| (arch.to_string(), TinyModel::new(arch, TensorType::F32)))
    .into();
    for (_, tiny) in &mut models {
        // Rounding can make a small router choose other experts, unless it takes all.
        tiny.experts_used = tiny.experts;
        if tiny.window > 0 {
            tiny.window = 700;
        }
    }
    models.push(("deepseek2".to_string(), latent(TensorType::F32)));
    // So many heads that each part of a context has several pages.
    let mut tiny = TinyModel::new("qwen3", TensorType::F32);
    (tiny.n_head, tiny.n_head_kv, tiny.key_length) = (32, 8, 16);
    models.push(("many heads".to_string(), tiny));
    models
}

/// Rows at the end of a long context have the logits that an exact cache on the CPU gives
/// them, and the same bits whether they come alone or a few at a time. The steps go from
/// one page of the cache to the next.
#[test]
#[ignore = "needs a GPU"]
fn workgroups_share_out_long_contexts() {
    let Some(info) = device() else { return };
    let only = std::env::var("ONLY").ok();
    let mut bad = Vec::new();
    for (name, tiny) in models() {
        if only.as_ref().is_some_and(|only| !name.contains(only)) {
            continue;
        }
        let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
        let tokens = random_tokens(&model, 1560);
        let mut exact = session_with(&model, 64, None, CacheType::F32);
        exact.eval(&tokens[..1530]).unwrap();
        let mut caches = vec![CacheType::F16];
        if gpu::has(&info, Feature::SmallCache) {
            caches.extend([CacheType::Q8, CacheType::Q4]);
        }
        let on_card = |cache| {
            let mut card = session_with(&model, 512, Some(info.clone()), cache);
            assert!(!card.places().is_empty(), "{name} is not on the card");
            card.eval(&tokens[..1530]).unwrap();
            card
        };
        let mut cards: Vec<_> = caches
            .iter()
            .map(|&cache| (cache, on_card(cache), on_card(cache), 0f32))
            .collect();
        for guesses in tokens[1530..].chunks(5) {
            for (_, _, several, _) in &mut cards {
                several.eval_rows(guesses).unwrap();
            }
            for (row, &token) in guesses.iter().enumerate() {
                exact.eval(&[token]).unwrap();
                for (cache, one, several, most) in &mut cards {
                    one.eval(&[token]).unwrap();
                    assert!(
                        one.logits() == several.row_logits(row),
                        "{name} {cache:?}: row {row} differs by {}",
                        difference(one.logits(), several.row_logits(row))
                    );
                    *most = most.max(difference(exact.logits(), one.logits()));
                }
            }
        }
        let errors: Vec<_> = cards.iter().map(|card| (card.0, card.3)).collect();
        println!("{name:12} {errors:.4?}");
        let most = |cache: CacheType| match cache {
            CacheType::Q4 => 0.2,
            CacheType::Q8 => 0.03,
            _ => 0.01,
        };
        if errors.iter().any(|&(cache, error)| error > most(cache)) {
            bad.push(name);
        }
    }
    assert!(bad.is_empty(), "differ: {bad:?}");
}

/// More heads and fewer cores make fewer parts, which are powers of two.
#[test]
fn cores_and_heads_decide_the_parts_of_a_context() {
    for (cores, heads, parts) in [
        (46, 16, 8),
        (46, 32, 4),
        (46, 8, 16),
        (46, 4, 16),
        (36, 32, 2),
        (28, 12, 4),
        (8, 32, 1),
        (1, 1, 2),
        (128, 64, 4),
        (46, 0, 16),
    ] {
        assert_eq!(context_parts(cores, heads), parts, "{cores} {heads}");
    }
}
