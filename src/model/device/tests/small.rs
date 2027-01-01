//! A key/value cache of 8-bit integers on a GPU against the same cache on the CPU.

use super::*;

/// Models whose attention differs in what a cache has to know: norms of queries and keys,
/// windows, layers that read the cache of others, keys that are values too, slopes in the
/// place of positions, heads of many widths, and blocks that are no attention in between.
fn models() -> Vec<(String, TinyModel)> {
    let mut models: Vec<(String, TinyModel)> = [
        "llama", "qwen3", "gemma2", "gemma3", "phi2", "gpt-oss", "bloom", "lfm2", "gemma4",
    ]
    .map(|arch| (arch.to_string(), TinyModel::new(arch, TensorType::F32)))
    .into();
    for (name, tiny) in &mut models {
        // Rounding can make a small router choose other experts, unless it takes all.
        tiny.experts_used = tiny.experts;
        if name == "gemma2" {
            tiny.window = 40;
        }
    }
    // The other one has layers that read the cache of others, and keys that are values.
    let mut plain = TinyModel::new("gemma4", TensorType::F32);
    (plain.shared_kv, plain.values_from_keys) = (0, false);
    models.push(("gemma4 without sharing".to_string(), plain));
    models.push(("deepseek2".to_string(), latent(TensorType::F32)));
    for width in [16, 32, 48, 80, 96, 128, 160, 256, 384, 512] {
        let mut tiny = TinyModel::new("qwen3", TensorType::F32);
        tiny.key_length = width;
        models.push((format!("heads of {width}"), tiny));
    }
    models
}

/// Every kind of step leaves logits that are as near to those of an exact cache as the
/// CPU's are, which rounds the queries as well. That is so for the average row: how far a
/// single one is off is a matter of chance.
#[test]
#[ignore = "needs a GPU"]
fn a_cache_of_bytes_does_what_the_cpus_does() {
    let Some(info) = device() else { return };
    if !gpu::has(&info, Feature::SmallCache) {
        return;
    }
    let only = std::env::var("ONLY").ok();
    let mut bad = Vec::new();
    for (name, tiny) in models() {
        if only.as_ref().is_some_and(|only| !name.contains(only)) {
            continue;
        }
        let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
        let tokens = random_tokens(&model, 600);
        let rows = |batch: usize, device: Option<DeviceInfo>, cache: CacheType, count: usize| {
            let on_card = device.is_some();
            let mut session = session_with(&model, batch, device, cache);
            assert!(
                !on_card || !session.places().is_empty(),
                "{name} is not on the card"
            );
            let mut rows = Vec::new();
            if batch == 1 {
                for &token in &tokens[..count] {
                    session.eval(&[token]).unwrap();
                    rows.push(session.logits().to_vec());
                }
            } else {
                let each = |_: usize, row: &[f32]| rows.push(row.to_vec());
                session.eval_each(&tokens[..count], each).unwrap();
            }
            rows
        };
        let exact = rows(64, None, CacheType::F32, 600);
        let cpu = rows(64, None, CacheType::Q8, 600);
        let error = |rows: &[Vec<f32>]| {
            let errors = exact.iter().zip(rows).map(|(a, b)| difference(a, b));
            errors.sum::<f32>() / rows.len() as f32
        };
        let mut errors = Vec::new();
        // One token at a time, a few, and many, in one page of the cache and in more.
        for (batch, count) in [(1, 40), (5, 40), (64, 333), (300, 600)] {
            let card = rows(batch, Some(info.clone()), CacheType::Q8, count);
            errors.push((error(&cpu[..count]), error(&card)));
        }
        println!("{name:26} {errors:.4?}");
        if errors
            .iter()
            .any(|(cpu, card)| *card > (1.5 * cpu).max(0.01))
        {
            bad.push(name);
        }
    }
    assert!(bad.is_empty(), "differ: {bad:?}");
}

/// What is rounded, and how, is the CPU's.
#[test]
#[ignore = "needs a GPU"]
fn a_cache_of_bytes_has_the_bytes_of_the_cpus() {
    let Some(info) = device() else { return };
    if !gpu::has(&info, Feature::SmallCache) {
        return;
    }
    for width in [16, 48, 80, 96, 128, 256, 384, 512] {
        let mut tiny = TinyModel::new("qwen3", TensorType::F32);
        tiny.key_length = width;
        let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
        let tokens = random_tokens(&model, 300);
        for batch in [1, 5, 300] {
            let rows = |device: Option<DeviceInfo>| {
                let mut session = session_with(&model, batch, device, CacheType::Q8);
                session.eval(&tokens).unwrap();
                let mut saved = Vec::new();
                session.save(&mut saved, b"").unwrap();
                rows_of(&saved, tokens.len(), &model)
            };
            let (here, there) = (rows(None), rows(Some(info.clone())));
            assert_eq!(here.len(), there.len());
            let layers = model.config().n_layer;
            let each = here.len() / layers;
            for layer in 0..layers {
                let of_layer = layer * each..(layer + 1) * each;
                let (mut same, mut count, mut most, mut scale) = (0, 0, 0, 0f32);
                for (own, other) in here[of_layer.clone()].iter().zip(&there[of_layer]) {
                    scale = scale.max(difference(&own.0, &other.0));
                    for (a, b) in own.1.iter().zip(&other.1) {
                        same += usize::from(a == b);
                        most = most.max(a.abs_diff(*b));
                    }
                    count += own.1.len();
                }
                let same = same as f32 / count as f32;
                println!(
                    "{width:4} {batch:4} layer {layer}: {same:.4} the same, {most} at most, \
                     scales {scale:.5}"
                );
                // Later layers read what the first made of rounded queries, which the
                // CPU has and a GPU has not.
                let limits = if layer == 0 {
                    (0.95, 1, 2e-3)
                } else {
                    (0.5, 16, 0.05)
                };
                assert!(same > limits.0 && most <= limits.1 && scale < limits.2);
            }
        }
    }
}

/// The scales and the integers of the keys, and of the values, of every head in every page
/// that a model of plain layers saved for `len` tokens.
fn rows_of(saved: &[u8], len: usize, model: &Model) -> Vec<(Vec<f32>, Vec<i8>)> {
    let spec = &model.config().layers[0];
    let (heads, width) = (spec.n_head_kv, spec.head_dim);
    // What the file begins with, its tokens, and the length of the cache.
    let mut at = 32 + 4 * len + 8;
    let mut take = |count: usize| {
        at += count;
        &saved[at - count..at]
    };
    let mut rows = Vec::new();
    for _ in 0..model.config().n_layer {
        let held: Vec<u64> = take(24)
            .chunks(8)
            .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(held, [1, 0, len as u64]);
        for _ in 0..heads {
            for start in (0..len).step_by(256) {
                let count = (len - start).min(256);
                for _ in 0..2 {
                    let scales = take(4 * count * width.div_ceil(32)).chunks(4);
                    let scales = scales.map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()));
                    let scales = scales.collect();
                    let bytes = take(count * width).iter().map(|&byte| byte as i8);
                    rows.push((scales, bytes.collect()));
                }
            }
        }
    }
    // The states of blocks that it does not have, the end, and the checksum.
    assert!(saved.len() - at < 64, "{} bytes are left", saved.len() - at);
    rows
}

/// Contexts are cut back and go on, give their beginning to others, and move from one
/// device to the other.
#[test]
#[ignore = "needs a GPU"]
fn contexts_of_bytes_move_as_others_do() {
    let Some(info) = device() else { return };
    if !gpu::has(&info, Feature::SmallCache) {
        return;
    }
    for (name, tiny) in models() {
        let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
        let tokens = random_tokens(&model, 620);
        let on = |device: Option<DeviceInfo>| session_with(&model, 64, device, CacheType::Q8);
        let mut whole = on(Some(info.clone()));
        whole.eval(&tokens[..600]).unwrap();
        let expected = whole.logits().to_vec();
        let check = |what: &str, session: &Session, most: f32| {
            let off = difference(&expected, session.logits());
            assert!(off <= most, "{name}, {what}: off by {off}");
        };

        let mut cut = on(Some(info.clone()));
        cut.eval(&tokens[..590]).unwrap();
        cut.eval(&tokens[610..620]).unwrap();
        cut.truncate(590);
        cut.eval(&tokens[590..600]).unwrap();
        check("cut back", &cut, 0.01);
        if let Some(start) = whole.start() {
            let mut sibling = whole.sibling();
            assert!(sibling.go_on_from(&start, 300));
            sibling.eval(&tokens[300..600]).unwrap();
            check("a start that is shared", &sibling, 0.01);
        }

        // From the card to the card and the CPU, and from the CPU to the card.
        let mut saved = Vec::new();
        whole.save(&mut saved, b"").unwrap();
        whole.eval(&tokens[600..]).unwrap();
        let expected = whole.logits().to_vec();
        for (device, most) in [(Some(info.clone()), 0.0), (None, 0.05)] {
            let what = format!("{name}, loaded on a card: {}", device.is_some());
            let mut other = on(device);
            other.restore(&mut &saved[..]).unwrap();
            // To the last bit, also when it is written once more.
            let mut again = Vec::new();
            other.save(&mut again, b"").unwrap();
            assert!(saved == again, "{what}: other bytes");
            other.eval(&tokens[600..]).unwrap();
            let off = difference(&expected, other.logits());
            assert!(off <= most, "{what}: off by {off}");
        }
        let mut cpu = on(None);
        cpu.eval(&tokens[..600]).unwrap();
        let mut saved = Vec::new();
        cpu.save(&mut saved, b"").unwrap();
        let mut card = on(Some(info.clone()));
        card.restore(&mut &saved[..]).unwrap();
        card.eval(&tokens[600..]).unwrap();
        let off = difference(&expected, card.logits());
        assert!(off < 0.05, "{name}, from the CPU: off by {off}");
    }
}
