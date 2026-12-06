//! Convolutions and recurrent blocks on a GPU against the same on the CPU:
//! what their states do when a context is cut back, saved, shared between
//! conversations or split between the two.

use super::*;

/// The models whose blocks keep states on the GPU.
const HYBRIDS: [&str; 11] = [
    "lfm2",
    "lfm3",
    "granitehybrid",
    "falcon-h1",
    "nemotron_h",
    "mamba2",
    "qwen35",
    "mamba",
    "jamba",
    "plamo2",
    "minimax-01",
];

/// A model of `testing.rs`, or one with parts of its own.
/// The device to test on, unless it is an Apple GPU: Metal has no shaders
/// for recurrent blocks yet, so they run on the CPU there and these tests have
/// nothing to compare.
fn recurrent_device() -> Option<DeviceInfo> {
    device().filter(|info| info.backend != "Metal")
}

fn hybrid(arch: &'static str) -> Arc<Model> {
    match unusual::file(arch, TensorType::F32) {
        Some(bytes) => Arc::new(Model::from_bytes(bytes).unwrap()),
        None => plain(arch),
    }
}

/// Asserts that two sets of logits agree to the rounding of the GPU.
fn agree(arch: &str, what: &str, expected: &[f32], got: &[f32]) {
    let off = difference(expected, got);
    assert!(off < 0.01, "{arch}: {what} is off by {off}");
}

/// Reads `tokens` one at a time.
fn one_by_one(session: &mut Session, tokens: &[u32]) {
    for &token in tokens {
        session.eval(&[token]).unwrap();
    }
}

#[test]
#[ignore = "needs a GPU"]
fn hybrid_contexts_are_cut_back() {
    let Some(info) = recurrent_device() else {
        return;
    };
    for arch in HYBRIDS {
        let model = hybrid(arch);
        let tokens = random_tokens(&model, 400);
        let others = &tokens[200..];
        for device in [None, Some(info.clone())] {
            let mut whole = session(&model, 64, device.clone());
            whole.eval(&tokens[..60]).unwrap();
            let expected = whole.logits().to_vec();

            let mut cut = session(&model, 64, device.clone());
            // A prompt, and an answer of a few tokens that is taken back:
            // within the rings, and back to the state saved before the last
            // token of the prompt.
            cut.eval(&tokens[..50]).unwrap();
            one_by_one(&mut cut, &others[..3]);
            cut.truncate(50);
            cut.eval(&tokens[50..60]).unwrap();
            agree(arch, "a short cut", &expected, cut.logits());

            // Further back than anything kept: everything is read again.
            one_by_one(&mut cut, &others[..20]);
            cut.truncate(20);
            cut.eval(&tokens[20..60]).unwrap();
            agree(arch, "a long cut", &expected, cut.logits());

            // Back to exactly the saved state, as a prompt asked again.
            cut.eval(&others[..30]).unwrap();
            cut.truncate(89);
            cut.eval(&[others[29]]).unwrap();
            let mut again = session(&model, 64, device.clone());
            again.eval(&tokens[..60]).unwrap();
            again.eval(&others[..30]).unwrap();
            agree(arch, "the saved state", again.logits(), cut.logits());
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn hybrid_contexts_are_saved_and_loaded() {
    let Some(info) = recurrent_device() else {
        return;
    };
    for arch in HYBRIDS {
        let model = hybrid(arch);
        let tokens = random_tokens(&model, 300);
        // A prompt whose state is saved before its last token, and some of
        // an answer after it.
        let mut whole = session(&model, 64, Some(info.clone()));
        whole.eval(&tokens[..200]).unwrap();
        one_by_one(&mut whole, &tokens[200..205]);
        let mut saved = Vec::new();
        whole.save(&mut saved, b"").unwrap();
        whole.eval(&tokens[205..240]).unwrap();
        let expected = whole.logits().to_vec();
        whole.truncate(199);
        whole.eval(&tokens[199..240]).unwrap();
        let back = whole.logits().to_vec();
        // It goes on there and on the CPU, from where it was and from where
        // it was saved.
        for device in [Some(info.clone()), None] {
            let mut other = session(&model, 64, device.clone());
            other.restore(&mut &saved[..]).unwrap();
            other.eval(&tokens[205..240]).unwrap();
            agree(arch, "a loaded context", &expected, other.logits());
            other.truncate(199);
            assert_eq!(
                other.tokens().len(),
                199,
                "{arch}: a cut to the saved state"
            );
            other.eval(&tokens[199..240]).unwrap();
            agree(arch, "the loaded saved state", &back, other.logits());
        }
        // What the CPU saves goes on there.
        let mut cpu = session(&model, 64, None);
        cpu.eval(&tokens[..200]).unwrap();
        one_by_one(&mut cpu, &tokens[200..205]);
        let mut from_cpu = Vec::new();
        cpu.save(&mut from_cpu, b"").unwrap();
        let mut other = session(&model, 64, Some(info.clone()));
        other.restore(&mut &from_cpu[..]).unwrap();
        other.eval(&tokens[205..240]).unwrap();
        agree(arch, "a context the CPU saved", &expected, other.logits());
        other.truncate(199);
        other.eval(&tokens[199..240]).unwrap();
        agree(arch, "a state the CPU saved", &back, other.logits());
    }
}

#[test]
#[ignore = "needs a GPU"]
fn hybrid_conversations_do_not_change_each_other() {
    let Some(info) = recurrent_device() else {
        return;
    };
    for arch in HYBRIDS {
        let model = hybrid(arch);
        let tokens = random_tokens(&model, 80);
        // Each alone, on the CPU: a prompt, a few tokens one by one, and a
        // few together where the model allows that.
        let run = |session: &mut Session, index: usize| {
            session.eval(&tokens[index..index + 17]).unwrap();
            one_by_one(session, &tokens[index + 17..index + 25]);
            let rows = session.max_rows().min(4);
            session
                .eval_rows(&tokens[index + 25..index + 25 + rows])
                .unwrap();
            let last = rows - 1;
            session.row_logits(last).to_vec()
        };
        let expected: Vec<Vec<f32>> = (0..4)
            .map(|index| run(&mut session(&model, 64, None), index))
            .collect();
        // All at the same time, on the GPU.
        let first = session(&model, 64, Some(info.clone()));
        let sessions: Vec<Session> = (0..4).map(|_| first.sibling()).collect();
        let got: Vec<Vec<f32>> = std::thread::scope(|scope| {
            let threads: Vec<_> = sessions
                .into_iter()
                .enumerate()
                .map(|(index, mut session)| {
                    let run = &run;
                    scope.spawn(move || run(&mut session, index))
                })
                .collect();
            let threads = threads.into_iter();
            threads.map(|thread| thread.join().unwrap()).collect()
        });
        for (index, (got, expected)) in got.iter().zip(&expected).enumerate() {
            agree(arch, &format!("conversation {index}"), expected, got);
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn hybrids_may_start_anywhere() {
    let Some(info) = recurrent_device() else {
        return;
    };
    for arch in HYBRIDS {
        let model = hybrid(arch);
        let tokens = random_tokens(&model, 70);
        let mut cpu = session(&model, 64, None);
        cpu.eval(&tokens).unwrap();
        for layers in 1..=model.config().n_layer {
            for batch in [5, 64] {
                let config = SessionConfig {
                    n_ctx: 2048,
                    batch,
                    kernels: Some(kernels::exact()),
                    device: DeviceChoice::Devices(vec![info.clone()]),
                    gpu_layers: Some(layers),
                    ..Default::default()
                };
                let mut split = Session::new(Arc::clone(&model), config).unwrap();
                split.eval(&tokens[..60]).unwrap();
                one_by_one(&mut split, &tokens[60..]);
                let what = format!("{layers} layers in batches of {batch}");
                agree(arch, &what, cpu.logits(), split.logits());
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn hybrid_contexts_slide() {
    let Some(info) = recurrent_device() else {
        return;
    };
    for arch in HYBRIDS {
        let model = hybrid(arch);
        let tokens = random_tokens(&model, 400);
        let mut slid = session(&model, 64, Some(info.clone()));
        slid.eval(&tokens[..300]).unwrap();
        slid.shift(50, 100);
        assert_eq!(slid.tokens().len(), 200, "{arch}");
        slid.eval(&tokens[300..340]).unwrap();
        let mut again = session(&model, 64, Some(info.clone()));
        again.eval(&tokens[..50]).unwrap();
        again.eval(&tokens[150..340]).unwrap();
        agree(arch, "a context that slid", again.logits(), slid.logits());
    }
}
