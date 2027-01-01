//! Key/value caches of 8- and 4-bit integers on a GPU against the same caches on the CPU.

use super::*;

const SMALL: [CacheType; 2] = [CacheType::Q8, CacheType::Q4];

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
fn a_small_cache_does_what_the_cpus_does() {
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
        // One token at a time, a few, and many, in one page of the cache and in more. Of 4
        // bits are only pages that are full.
        for (cache, steps) in [
            (CacheType::Q8, [(1, 40), (5, 40), (64, 333), (300, 600)]),
            (CacheType::Q4, [(1, 333), (5, 333), (64, 600), (300, 600)]),
        ] {
            let cpu = rows(64, None, cache, 600);
            let mut errors = Vec::new();
            for (batch, count) in steps {
                let card = rows(batch, Some(info.clone()), cache, count);
                // The rows that see all of their first page packed are what matters.
                let first = if cache == CacheType::Q4 { 290 } else { 0 };
                let error = |rows: &[Vec<f32>]| {
                    let pairs = exact.iter().zip(rows).skip(first);
                    let errors: Vec<f32> = pairs.map(|(a, b)| difference(a, b)).collect();
                    errors.iter().sum::<f32>() / errors.len() as f32
                };
                errors.push((error(&cpu[..count]), error(&card)));
            }
            println!("{name:26} {} {errors:.4?}", cache.name());
            let is_far = |(cpu, card): &(f32, f32)| *card > (1.5 * cpu).max(0.01);
            if errors.iter().any(is_far) {
                bad.push((name.clone(), cache));
            }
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
                let pages = pages_of(&session, CacheType::Q8);
                let bytes = pages.into_iter().map(|page| match page {
                    Saved::Bytes(scales, values) => (scales, values),
                    Saved::Packed { .. } => panic!("a page in 4 bits"),
                });
                bytes.collect::<Vec<_>>()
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

/// The keys or the values of a head in a page, as they are saved.
#[derive(Debug)]
enum Saved {
    /// Scales and 8-bit integers.
    Bytes(Vec<f32>, Vec<i8>),
    /// 4-bit integers with the upper halves of their scales, the mean of the keys, and the
    /// first rows of a context in 8 bits.
    Packed {
        values: Vec<u8>,
        scales: Vec<u16>,
        center: Vec<f32>,
        kept: (Vec<i8>, Vec<f32>),
    },
}

/// The 4-bit integers and the scales of some rows, the mean, and the rows in 8 bits.
type Packed<'a> = (&'a [u8], &'a [u16], &'a [f32], &'a (Vec<i8>, Vec<f32>));

impl Saved {
    /// What a page in 4 bits has for its first `rows` rows.
    fn packed(&self, rows: usize) -> Option<Packed<'_>> {
        match self {
            Saved::Bytes(..) => None,
            Saved::Packed {
                values,
                scales,
                center,
                kept,
            } => Some((
                &values[..values.len() / 256 * rows],
                &scales[..scales.len() / 256 * rows],
                center,
                kept,
            )),
        }
    }
}

/// What a session of a model of plain or latent layers keeps: the keys and the values of every
/// head in every page, layer by layer.
fn pages_of(session: &Session, cache: CacheType) -> Vec<Saved> {
    /// Rows at the start of a context that stay in 8 bits.
    const KEPT: usize = 4;
    let mut saved = Vec::new();
    session.save(&mut saved, b"").unwrap();
    let config = session.model().config();
    let len = session.tokens().len();
    // What the file begins with, its tokens, and the length of the cache.
    let mut at = 32 + 4 * len + 8;
    let mut take = |count: usize| {
        at += count;
        &saved[at - count..at]
    };
    fn words<const N: usize, T>(bytes: &[u8], of: fn([u8; N]) -> T) -> Vec<T> {
        let words = bytes.chunks_exact(N);
        words.map(|bytes| of(bytes.try_into().unwrap())).collect()
    }
    let mut pages = Vec::new();
    for spec in &config.layers {
        assert_eq!(words(take(24), u64::from_le_bytes), [1, 0, len as u64]);
        let (width, groups) = (spec.head_dim, spec.head_dim.div_ceil(32));
        let roles = if spec.mla.is_some() { 1 } else { 2 };
        for _ in 0..spec.n_head_kv {
            for start in (0..len).step_by(256) {
                let packed = cache == CacheType::Q4 && take(4) != [0; 4];
                for role in 0..roles {
                    if !packed {
                        let count = (len - start).min(256);
                        let scales = words(take(4 * count * groups), f32::from_le_bytes);
                        let values = words(take(count * width), i8::from_le_bytes);
                        pages.push(Saved::Bytes(scales, values));
                        continue;
                    }
                    let (centered, kept) = (
                        if role == 0 { width } else { 0 },
                        if start == 0 { KEPT } else { 0 },
                    );
                    pages.push(Saved::Packed {
                        values: take(256 * groups * 16).to_vec(),
                        scales: words(take(2 * 256 * groups), u16::from_le_bytes),
                        center: words(take(4 * centered), f32::from_le_bytes),
                        kept: (
                            words(take(kept * width), i8::from_le_bytes),
                            words(take(4 * kept * groups), f32::from_le_bytes),
                        ),
                    });
                }
            }
        }
    }
    // The states of blocks that it does not have, the end, and the checksum.
    assert!(saved.len() - at < 64, "{} bytes are left", saved.len() - at);
    pages
}

/// How many of the numbers are not the same, as a part of all.
fn others<T: PartialEq>(a: &[T], b: &[T]) -> f32 {
    assert_eq!(a.len(), b.len());
    let others = a.iter().zip(b).filter(|(a, b)| a != b).count();
    others as f32 / a.len().max(1) as f32
}

/// The same bytes are packed into the same bits as on the CPU, but for a few that lie in the
/// middle between two: the sums of rows are added up in another order. Rows that stay when a
/// context is cut back keep their bits.
#[test]
#[ignore = "needs a GPU"]
fn pages_are_packed_as_the_cpu_does() {
    let Some(info) = device() else { return };
    if !gpu::has(&info, Feature::SmallCache) {
        return;
    }
    let mut models = vec![("latent".to_string(), latent(TensorType::F32))];
    for width in [16, 32, 48, 80, 96, 128, 160, 256, 384, 512] {
        let mut tiny = TinyModel::new("qwen3", TensorType::F32);
        tiny.key_length = width;
        models.push((format!("heads of {width}"), tiny));
    }
    for (name, tiny) in models {
        let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
        let tokens = random_tokens(&model, 900);
        let on = |device: Option<DeviceInfo>| session_with(&model, 64, device, CacheType::Q4);
        // Two pages are full, and the second is not packed yet.
        let mut first = on(None);
        first.eval(&tokens[..530]).unwrap();
        let mut saved = Vec::new();
        first.save(&mut saved, b"").unwrap();
        let go_on = |device: Option<DeviceInfo>| {
            let mut session = on(device);
            session.restore(&mut &saved[..]).unwrap();
            session.eval(&tokens[530..560]).unwrap();
            let packed = pages_of(&session, CacheType::Q4);
            // Back into the second page, which is opened, and later packed again.
            session.truncate(400);
            session.eval(&tokens[600..601]).unwrap();
            let opened = pages_of(&session, CacheType::Q4);
            session.eval(&tokens[601..800]).unwrap();
            [packed, opened, pages_of(&session, CacheType::Q4)]
        };
        let (here, there) = (go_on(None), go_on(Some(info.clone())));
        let mut counts = [0; 3];
        for (step, (here, there)) in here.iter().zip(&there).enumerate() {
            assert_eq!(here.len(), there.len());
            // Rows of the second page that are older than what was read last. Later ones are
            // made of rounded queries on the CPU, and not on a GPU.
            let same = if step == 0 { 256 } else { 144 };
            for (at, (a, b)) in here.iter().zip(there).enumerate() {
                let what = format!("{name}, step {step}, page {at}");
                counts[step] += usize::from(matches!(a, Saved::Packed { .. }));
                if let (Saved::Bytes(_, a), Saved::Bytes(_, b)) = (a, b) {
                    if step == 1 {
                        // Half of 127 lies in the middle between two integers, and is what
                        // four of eight steps become. Few groups were packed otherwise.
                        let old = a.len() / 145 * same;
                        let pairs = a[..old].iter().zip(&b[..old]);
                        let far = pairs.filter(|(a, b)| a.abs_diff(**b) > 1).count();
                        let far = far as f32 / old as f32;
                        let off = others(&a[..old], &b[..old]);
                        assert!(
                            off < 0.1 && far < 0.005,
                            "{what}: {off}, {far} by more than 1"
                        );
                    }
                    continue;
                }
                let (Some(own), Some(other)) = (a.packed(same), b.packed(same)) else {
                    panic!("{what}: only one of them is packed");
                };
                let off = [others(own.0, other.0), others(own.1, other.1)];
                let most = own.2.iter().fold(0.0f32, |most, x| most.max(x.abs()));
                let apart = own.2.iter().zip(other.2).map(|(a, b)| (a - b).abs());
                let apart = apart.fold(0.0, f32::max);
                assert!(own.3 == other.3, "{what}: the first rows");
                assert!(
                    off[0] < 0.005 && off[1] < 0.02 && apart <= 1e-5 * most,
                    "{what}: {off:?} of the values and scales, the mean {apart} of {most}"
                );
            }
        }
        // What stayed has the bits that it had.
        for [before, _, after] in [&here, &there] {
            for (before, after) in before.iter().zip(after) {
                if let (Some(before), Some(after)) = (before.packed(144), after.packed(144)) {
                    assert!(before == after, "{name}: other bits than before");
                }
            }
        }
        println!("{name:14} {counts:?} pages in 4 bits");
        assert!(counts[0] == counts[2] && counts[1] == counts[0] / 2 && counts[1] > 0);
    }
}

/// Contexts are cut back and go on, give their beginning to others, and move from one
/// device to the other.
#[test]
#[ignore = "needs a GPU"]
fn contexts_in_small_caches_move_as_others_do() {
    let Some(info) = device() else { return };
    if !gpu::has(&info, Feature::SmallCache) {
        return;
    }
    let all = models().into_iter();
    for ((name, tiny), cache) in all.flat_map(|model| SMALL.map(|cache| (model.clone(), cache))) {
        let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
        let tokens = random_tokens(&model, 620);
        let on = |device: Option<DeviceInfo>| session_with(&model, 64, device, cache);
        let name = format!("{name}, {}", cache.name());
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
            // The rows between the first page and the others are in 4 bits now, and were not
            // when those after them were read.
            let most = if cache == CacheType::Q4 { 0.05 } else { 0.01 };
            check("a start that is shared", &sibling, most);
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
