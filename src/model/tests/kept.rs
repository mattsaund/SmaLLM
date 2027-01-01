//! Contexts that are kept on the drive while they grow.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use super::*;
use crate::gpu::{self, DeviceChoice, DeviceInfo, Feature};
use crate::model::kept::{IsWhole, Keeping, Kept};

/// A file of its own for each test, which goes away with it.
struct Place(PathBuf);

impl Place {
    fn new(name: &str) -> Place {
        let name = format!("smallm-kept-{name}-{}", std::process::id());
        Place(std::env::temp_dir().join(name))
    }

    /// The context that is kept there, which is saved whenever that is asked for.
    fn kept(&self, limit: u64, is_whole: Option<IsWhole>) -> Arc<Kept> {
        let keeping = Keeping {
            every: Duration::ZERO,
            rest: 0,
            limit,
            is_whole,
        };
        Kept::new(self.0.clone(), 7, keeping)
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn tokens(count: u32) -> Vec<u32> {
    (0..count).map(|i| 3 + (i * 7 + i / 11) % 37).collect()
}

/// Has a session read `tokens` as a prompt and an answer are read: batches, then
/// single tokens and guesses, some of which are taken back. `save` is called at
/// places where a context may be kept. If it gives a session that has come back
/// from there, that one has to compute the same in the next step, to the last bit.
fn grow(
    session: &mut Session,
    tokens: &[u32],
    batch: usize,
    mut save: impl FnMut(&Session) -> Option<Session>,
) {
    let mut other: Option<Session> = None;
    let step = |session: &mut Session, other: &mut Option<Session>, tokens: &[u32], rows: bool| {
        let at = session.tokens().len();
        let run = |session: &mut Session| {
            match rows {
                true => session.eval_rows(tokens).unwrap(),
                false => session.eval(tokens).unwrap(),
            }
            let each = 0..if rows { tokens.len() } else { 0 };
            let each: Vec<Vec<f32>> = each.map(|row| session.row_logits(row).to_vec()).collect();
            (session.logits().to_vec(), each)
        };
        let expected = run(session);
        if let Some(mut other) = other.take() {
            assert_eq!(other.tokens().len(), at);
            assert!(run(&mut other) == expected, "after {at} tokens");
        }
    };
    let prompt = tokens.len() * 3 / 4 / batch * batch;
    session.start_prompt();
    for part in tokens[..prompt].chunks(batch) {
        step(session, &mut other, part, false);
        other = save(session);
        other.iter_mut().for_each(Session::start_prompt);
    }
    session.start_answer();
    other.iter_mut().for_each(Session::start_answer);
    let mut at = prompt;
    for turn in 0.. {
        let left = tokens.len() - at;
        // A step that packs a chunk begins with the position that does.
        let rows = [1, 5, 1, 9, 16, 2][turn % 6].min(session.max_rows());
        let rows = session.rows_alike(rows.min(left));
        if left == 0 {
            break;
        }
        if rows == 1 {
            step(session, &mut other, &tokens[at..at + 1], false);
        } else {
            // The last two were wrong guesses.
            let mut guessed = tokens[at..at + rows].to_vec();
            let right = (rows - 2).max(1);
            guessed[right..].fill(1);
            step(session, &mut other, &guessed, true);
            session.truncate(at + right);
            at += right - 1;
        }
        at += 1;
        if turn % 3 == 2 {
            other = save(session);
            if let Some(other) = &mut other {
                other.start_prompt();
                other.start_answer();
            }
        }
    }
    save(session);
}

/// Whether both sessions compute the same from here on, to the last bit.
fn go_on_alike(first: &mut Session, second: &mut Session, what: &str) {
    assert_eq!(first.tokens(), second.tokens(), "{what}");
    for tokens in [&[7][..], &[3, 9, 4], &[8], &[2]] {
        for session in [&mut *first, &mut *second] {
            match tokens.len() <= session.max_rows() {
                true => session.eval_rows(tokens).unwrap(),
                false => session.eval(tokens).unwrap(),
            }
        }
        assert!(first.logits() == second.logits(), "{what}");
    }
}

#[test]
fn a_context_comes_back_from_its_parts() {
    let place = Place::new("parts");
    let mut specs = mamba_models(TensorType::Q8_0);
    specs.extend(ARCHS.map(|arch| TinyModel::new(arch, TensorType::Q8_0)));
    let tokens = tokens(90);
    for spec in specs {
        let model = load(&spec);
        let new = || self::session(&model, 2, 16, None);
        let (mut session, kept) = (new(), place.kept(u64::MAX, None));
        let mut saves = 0;
        grow(&mut session, &tokens, 16, |session| {
            saves += 1;
            kept.save(session, &[saves]);
            assert_eq!(kept.take_trouble(), None, "{}", spec.arch);
            assert!(kept.take_news() && !kept.take_news());
            let mut other = new();
            place.kept(0, None).restore(&mut other).map(|_| other)
        });
        assert!(saves > 5, "{saves}");
        // What another program finds, whatever its session has.
        let mut other = new();
        other.eval(&PROMPT).unwrap();
        let kept = place.kept(u64::MAX, None);
        assert_eq!(kept.restore(&mut other), Some(vec![saves]), "{}", spec.arch);
        go_on_alike(&mut session, &mut other, spec.arch);
        // It adds to what it found, for a third one.
        kept.save(&other, b"more");
        let mut third = new();
        assert_eq!(place.kept(1, None).restore(&mut third).unwrap(), b"more");
        go_on_alike(&mut other, &mut third, spec.arch);
        kept.clear();
        assert!(!place.0.exists());
    }
}

/// Models with every kind of cache: with windows, latent rows, and states beside them.
const CACHES: [&str; 10] = [
    "llama",
    "gemma3",
    "gpt-oss",
    "deepseek2",
    "deepseek32",
    "minimax-m3",
    "qwen35",
    "mimo2",
    "lfm2",
    "granitehybrid",
];

#[test]
fn every_kind_of_cache_comes_back_from_its_parts() {
    let archs: Vec<(usize, &str)> = (0..).zip(CACHES).collect();
    let all = [CacheType::F16, CacheType::F32, CacheType::Q8, CacheType::Q4];
    on_every_core(&archs, |&(number, arch)| {
        comes_back_from_its_parts(number, arch, &all, None);
    });
}

/// The same for what is kept on a graphics card.
#[test]
#[ignore = "needs a GPU"]
fn caches_on_a_card_come_back_from_their_parts() {
    let Some(info) = gpu::test_device(0) else {
        return;
    };
    let mut caches = vec![CacheType::F16];
    if gpu::has(&info, Feature::SmallCache) {
        caches.extend([CacheType::Q8, CacheType::Q4]);
    }
    let mut ran = 0;
    for (number, arch) in CACHES.into_iter().enumerate() {
        let done = comes_back_from_its_parts(number, arch, &caches, Some(&info));
        println!("{arch:14} {done} of {} caches on the card", caches.len());
        ran += usize::from(done == caches.len());
    }
    assert!(ran >= 5, "{ran} models");
}

/// Has a small model of this kind grow a context that is saved in parts, and looks whether
/// it comes back. Returns with how many of the types of cache it did that on the device, or
/// on the CPU if there is none.
fn comes_back_from_its_parts(
    number: usize,
    arch: &'static str,
    caches: &[CacheType],
    device: Option<&DeviceInfo>,
) -> usize {
    // Chunks of the cache are full, packed and freed on the way.
    let tokens = tokens(1000);
    let place = Place::new(arch);
    // Heads and latent rows that fill whole groups of 32, as real ones do.
    let mut spec = TinyModel::new(arch, TensorType::Q8_0);
    spec.n_embd = 32 * spec.n_head;
    if spec.kv_rank > 0 {
        spec.kv_rank = 64 - spec.rope_dims;
    }
    let model = load(&spec);
    let mut done = 0;
    for (index, &cache) in caches.iter().enumerate() {
        let what = format!("{arch} {}", cache.name());
        // Batches that end within chunks, too. Every model and every type
        // of cache has both sizes, if not with each other.
        let batch = [100, 128][(number + index) % 2];
        let config = SessionConfig {
            n_ctx: 2048,
            threads: 1,
            batch,
            cache,
            device: match device {
                Some(info) => DeviceChoice::Devices(vec![info.clone()]),
                None => DeviceChoice::Cpu,
            },
            ..Default::default()
        };
        let new = || Session::new(Arc::clone(&model), config.clone()).unwrap();
        // What cards cannot run is refused there. The CPU has a test of its own.
        if device.is_some() && Session::new(Arc::clone(&model), config.clone()).is_err() {
            continue;
        }
        let (mut session, kept) = (new(), place.kept(u64::MAX, None));
        let mut saves = 0u8;
        grow(&mut session, &tokens, batch, |session| {
            saves += 1;
            if saves % 4 == 2 {
                return None;
            }
            kept.save(session, &[saves]);
            assert_eq!(kept.take_trouble(), None, "{what}");
            let mut other = new();
            let other = place.kept(0, None).restore(&mut other).map(|_| other);
            other.filter(|_| saves < 16)
        });
        // The last of those may have been left out.
        kept.save(&session, &[saves]);
        let mut other = new();
        assert!(place.kept(0, None).restore(&mut other).is_some(), "{what}");
        go_on_alike(&mut session, &mut other, &what);
        // It takes no more memory than the first one. Copies to go back to
        // are the only thing that it lacks.
        for session in [&mut session, &mut other] {
            session.start_answer();
            session.eval(&[5]).unwrap();
        }
        let (had, has) = (session.cache_bytes(), other.cache_bytes());
        match ["qwen35", "lfm2", "granitehybrid"].contains(&arch) {
            true => assert!(has <= had, "{what}: {has} of {had}"),
            false => assert_eq!(has, had, "{what}"),
        }
        kept.clear();
        done += 1;
    }
    done
}

#[test]
fn what_is_whole_of_a_kept_context_counts() {
    let place = Place::new("broken");
    let tokens = tokens(90);
    for arch in ["llama", "lfm2", "mamba2"] {
        let model = load(&TinyModel::new(arch, TensorType::Q8_0));
        let new = || self::session(&model, 1, 16, None);
        // How long the file and the context were after each save.
        let kept = place.kept(u64::MAX, None);
        let mut saves = Vec::new();
        grow(&mut new(), &tokens, 16, |session| {
            kept.save(session, &[]);
            let file = std::fs::metadata(&place.0).unwrap().len() as usize;
            saves.push((file, session.tokens().len()));
            None
        });
        let file = std::fs::read(&place.0).unwrap();
        assert_eq!(saves.last(), Some(&(file.len(), tokens.len())));
        let find = |file: &[u8]| {
            std::fs::write(&place.0, file).unwrap();
            let mut session = new();
            let found = place.kept(u64::MAX, None).restore(&mut session);
            assert_eq!(found.is_some(), !session.tokens().is_empty());
            // What is of no use goes away.
            assert_eq!(found.is_some(), place.0.exists());
            session.tokens().to_vec()
        };
        // Wherever the file ends, the parts before that are there.
        let step = file.len() / 60;
        let ends = saves
            .iter()
            .flat_map(|&(end, _)| [end - 1, end, end + 1, end + 8, end + 9]);
        for end in ends
            .chain((0..file.len()).step_by(step))
            .filter(|&end| end <= file.len())
        {
            let whole = saves.iter().rfind(|(size, _)| *size <= end);
            let len = whole.map_or(0, |&(_, len)| len);
            assert_eq!(find(&file[..end]), tokens[..len], "{arch}: up to {end}");
        }
        // The same where a bit has flipped, or a part has no length yet.
        for byte in (0..file.len())
            .step_by(step)
            .chain(saves.iter().map(|&(end, _)| end - 1))
        {
            let mut broken = file.clone();
            broken[byte] ^= 1 << (byte % 8);
            let whole = saves.iter().rfind(|(size, _)| *size <= byte);
            let len = whole.map_or(0, |&(_, len)| len);
            assert_eq!(find(&broken), tokens[..len], "{arch}: a bit of byte {byte}");
        }
        // The rest of a part that broke off does not harm the next one.
        let (end, len) = saves[2];
        std::fs::write(&place.0, &file[..end + 100]).unwrap();
        let kept = place.kept(u64::MAX, None);
        let mut session = new();
        kept.restore(&mut session).unwrap();
        assert_eq!(session.tokens(), &tokens[..len]);
        session.eval(&tokens[len..len + 1]).unwrap();
        kept.save(&session, &[]);
        let mut other = new();
        place.kept(0, None).restore(&mut other).unwrap();
        go_on_alike(&mut session, &mut other, arch);
    }
}

#[test]
fn a_kept_context_is_for_its_own_answer_and_model() {
    let place = Place::new("own");
    let model = load(&TinyModel::new("llama", TensorType::Q8_0));
    let mut session = session(&model, 1, 16, None);
    session.eval(&PROMPT).unwrap();
    let save = |session: &Session| {
        place.kept(u64::MAX, None).save(session, b"");
        assert!(place.0.exists());
    };
    save(&session);
    let keeping = Keeping {
        every: Duration::ZERO,
        rest: 0,
        limit: 0,
        is_whole: None,
    };
    let other = Kept::new(place.0.clone(), 8, keeping);
    assert_eq!(other.restore(&mut session), None);
    assert!(!place.0.exists());
    save(&session);
    let model = load(&TinyModel::new("qwen3", TensorType::Q8_0));
    let mut other = self::session(&model, 1, 16, None);
    assert_eq!(place.kept(0, None).restore(&mut other), None);
    assert!(other.tokens().is_empty() && !place.0.exists());
    // Nor is a context that had to begin again.
    let kept = place.kept(u64::MAX, None);
    kept.save(&session, b"");
    session.truncate(2);
    session.eval(&[9, 9, 9, 9, 9, 9]).unwrap();
    kept.save(&session, b"");
    let mut other = self::session(&Arc::clone(session.model()), 1, 16, None);
    place.kept(0, None).restore(&mut other).unwrap();
    go_on_alike(&mut session, &mut other, "another answer");
}

#[test]
fn a_kept_context_has_its_limits() {
    let place = Place::new("limits");
    // Its state is in each part, and larger than what else there is.
    let model = load(&TinyModel::new("mamba2", TensorType::Q8_0));
    let new = || self::session(&model, 1, 16, None);
    let size = || std::fs::metadata(&place.0).map_or(0, |of| of.len());
    let mut session = new();
    let kept = place.kept(u64::MAX, None);
    let mut anew = 0;
    for token in tokens(100) {
        let before = size();
        session.eval(&[token]).unwrap();
        kept.save(&session, b"");
        anew += usize::from(size() < before);
        assert!(size() < 4 * session.cache_bytes() as u64, "{}", size());
    }
    assert!(anew > 5, "written anew {anew} times");
    let mut other = new();
    place.kept(0, None).restore(&mut other).unwrap();
    go_on_alike(&mut session, &mut other, "written anew");

    // Where there is no more room, what is there stays.
    kept.clear();
    let mut session = new();
    session.eval(&PROMPT).unwrap();
    kept.save(&session, b"first");
    let limited = place.kept(size() + 100, None);
    limited.restore(&mut session).unwrap();
    session.eval(&[3]).unwrap();
    limited.save(&session, b"second");
    assert!(!limited.is_due() && !limited.take_news());
    assert!(
        limited
            .take_trouble()
            .is_some_and(|said| said.contains("MB"))
    );
    assert_eq!(limited.take_trouble(), None);
    let mut other = new();
    assert_eq!(place.kept(0, None).restore(&mut other).unwrap(), b"first");
    assert_eq!(other.tokens(), &PROMPT);

    // Nor does anything count that a damaged model computed.
    let is_whole = Arc::new(AtomicBool::new(true));
    let asked = Arc::clone(&is_whole);
    let asked: IsWhole = Arc::new(move || asked.load(Ordering::Relaxed));
    let kept = place.kept(u64::MAX, Some(asked));
    kept.restore(&mut session).unwrap();
    for (whole, note) in [(true, b"second"), (false, b"third!")] {
        is_whole.store(whole, Ordering::Relaxed);
        session.eval(&[3]).unwrap();
        kept.save(&session, note);
        assert_eq!(kept.take_news(), whole);
    }
    assert!(
        kept.take_trouble()
            .is_some_and(|said| said.contains("flipped"))
    );
    let mut other = new();
    assert_eq!(place.kept(0, None).restore(&mut other).unwrap(), b"second");
    assert_eq!(other.tokens().len(), PROMPT.len() + 1);

    // A folder that is not there keeps nothing, which is no harm.
    let nowhere = Place(place.0.join("nowhere"));
    let kept = nowhere.kept(u64::MAX, None);
    kept.save(&session, b"");
    assert!(!kept.is_due() && kept.take_trouble().is_some());
}
