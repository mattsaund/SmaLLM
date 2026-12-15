//! Compares this engine's logits with a file of reference logits, to check
//! a new architecture against llama.cpp by hand.
//!
//! The reference harness in `tools/reference` writes the file:
//!
//! ```sh
//! ref ids model.gguf ids.txt reference.bin
//! SMALLM_COMPARE="model.gguf ids.txt reference.bin" \
//!     cargo test --release --test compare -- --ignored --nocapture
//! ```
//!
//! A LoRA adapter and its scale may follow in both commands. `ids.txt` holds
//! token ids separated by spaces. The test evaluates them in
//! one batch and one token at a time, and prints how far the logits after
//! the last token are from the reference. It fails when the reference's top
//! token is not near the top here, or when the logits are far apart.

use std::sync::Arc;

use smallm::decide::Decider;
use smallm::diffuse::Diffuser;
use smallm::model::{Asked, CacheType, Embedder, Input, Pooling, QuestionKind, Vocoder};
use smallm::{Model, Session, SessionConfig};

/// How the logits compare.
struct Agreement {
    /// Largest difference, relative to the largest reference logit.
    max_error: f64,
    /// Cosine similarity of the two logit vectors.
    cosine: f64,
    /// Whether both pick the same top token.
    same_top: bool,
    /// How many of the reference's ten best tokens are in our ten best.
    top10: usize,
}

fn agreement(got: &[f32], reference: &[f32]) -> Agreement {
    // Tokens that are never an answer (Chameleon's image tokens) have the
    // lowest logit there is, next to which every difference is nothing. Some
    // of llama.cpp's graphs give them minus infinity.
    let masked = |logits: &[f32], token: usize| logits[token] <= f32::MIN;
    let tokens = (0..reference.len()).filter(|&token| {
        assert_eq!(masked(got, token), masked(reference, token), "a mask");
        !masked(reference, token)
    });
    let tokens: Vec<usize> = tokens.collect();
    let of = |logits: &[f32]| -> Vec<f32> { tokens.iter().map(|&token| logits[token]).collect() };
    let (got, reference) = (&of(got)[..], &of(reference)[..]);
    let scale = reference
        .iter()
        .fold(1e-9f64, |max, v| max.max(v.abs() as f64));
    let max_error = got
        .iter()
        .zip(reference)
        .fold(0.0f64, |max, (a, b)| max.max((*a as f64 - *b as f64).abs()))
        / scale;
    let dot: f64 = got
        .iter()
        .zip(reference)
        .map(|(a, b)| *a as f64 * *b as f64)
        .sum();
    let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let best = |v: &[f32]| {
        let mut order: Vec<usize> = (0..v.len()).collect();
        order.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
        order.truncate(10);
        order
    };
    let (ours, theirs) = (best(got), best(reference));
    Agreement {
        max_error,
        cosine: dot / (norm(got) * norm(reference)).max(1e-30),
        same_top: ours[0] == theirs[0],
        top10: theirs.iter().filter(|token| ours.contains(token)).count(),
    }
}

fn logits(model: &Arc<Model>, ids: &[u32], batch: usize, exact: bool) -> Vec<f32> {
    let config = SessionConfig {
        n_ctx: ids.len() + 8,
        batch,
        kernels: exact.then(smallm::kernels::exact),
        // Float math keeps the cache exact too. Otherwise the default
        // 16-bit cache is used, as llama.cpp's is.
        cache: if exact {
            CacheType::F32
        } else {
            CacheType::F16
        },
        ..Default::default()
    };
    // A diffusion model reads them all at once, whatever the batch.
    if model.is_diffusion() {
        let mut diffuser = Diffuser::new(Arc::clone(model), config).expect("diffuser");
        let mut logits = Vec::new();
        diffuser
            .read(ids, &[ids.len() - 1], |_, row| logits = row.to_vec())
            .expect("evaluation");
        return logits;
    }
    let mut session = Session::new(Arc::clone(model), config).expect("session");
    // A model with an encoder reads the ids with that, and writes them again.
    if let Some(start) = model.decoder_start() {
        session.encode(ids).expect("encoding");
        session.eval(&[start]).expect("evaluation");
    }
    session.eval(ids).expect("evaluation");
    session.logits().to_vec()
}

#[test]
#[ignore = "needs a model and a reference file, see the top of this file"]
fn logits_match_the_reference() {
    let Ok(spec) = std::env::var("SMALLM_COMPARE") else {
        eprintln!("set SMALLM_COMPARE to \"model ids reference\"");
        return;
    };
    let parts: Vec<&str> = spec.split_whitespace().collect();
    let (model_path, ids_path, reference_path, adapter) = match parts[..] {
        [model, ids, reference] => (model, ids, reference, None),
        [model, ids, reference, path, scale] => (model, ids, reference, Some((path, scale))),
        _ => panic!("SMALLM_COMPARE needs three paths: model, ids, reference logits"),
    };
    let mut model = Model::load(model_path).expect("model loads");
    if let Some((path, scale)) = adapter {
        let scale = scale.parse().expect("the scale is a number");
        model.load_adapter(path, scale).expect("adapter loads");
    }
    let model = Arc::new(model);
    let ids = numbers(ids_path);
    let reference = floats(reference_path);
    assert_eq!(
        reference.len(),
        model.config().n_vocab,
        "one logit per token"
    );

    let show = |what: &str, found: &Agreement| {
        println!(
            "{} tokens, {what}: max error {:.4}, cosine {:.6}, same top token {}, top 10 shared {}",
            ids.len(),
            found.max_error,
            found.cosine,
            found.same_top,
            found.top10
        );
    };
    for batch in [32, 1] {
        let found = agreement(&logits(&model, &ids, batch, false), &reference);
        show(&format!("batch {batch} against the reference"), &found);
        assert!(found.cosine > 0.99, "the logits point elsewhere");
        assert!(found.top10 >= 7, "the best tokens differ");
    }
    // Both engines round activations before multiplying, each in its own
    // way. Float math without that rounding shows how much of the
    // difference is rounding: the reference should sit about as far from
    // it as this engine does.
    let exact = logits(&model, &ids, 1, true);
    show(
        "reference against float math",
        &agreement(&reference, &exact),
    );
    for batch in [32, 1] {
        show(
            &format!("batch {batch} against float math"),
            &agreement(&logits(&model, &ids, batch, false), &exact),
        );
    }
    // Float math in batches only adds in another order.
    let batched = agreement(&logits(&model, &ids, 32, true), &exact);
    show("float math in batches against one by one", &batched);
    assert!(batched.cosine > 0.99999, "batching changes the result");
}

/// Compares the rows an image encoder makes of an image with those of
/// llama.cpp's, from `tools/reference/media.c`:
///
/// ```sh
/// media rows model.gguf mmproj.gguf image.png reference.bin
/// SMALLM_COMPARE_IMAGE_ROWS="mmproj.gguf image.png reference.bin" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// The rows of every piece of media of the image follow each other in the
/// file. It prints how close the rows are, and how long the encoder took. A
/// fourth path is where to write this encoder's rows, in the same form. A
/// `.wav` file in the place of the image is heard instead.
#[test]
#[ignore = "needs an encoder and a reference file, see above"]
fn image_rows_match_the_reference() {
    use smallm::media::{Piece, Projector};
    let Ok(spec) = std::env::var("SMALLM_COMPARE_IMAGE_ROWS") else {
        eprintln!("set SMALLM_COMPARE_IMAGE_ROWS to \"mmproj image reference [out]\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [projector, image, reference, ref out @ ..] = paths[..] else {
        panic!("SMALLM_COMPARE_IMAGE_ROWS needs three paths: mmproj, image, reference rows");
    };
    let projector = Projector::open(projector).expect("the encoder loads");
    let start = std::time::Instant::now();
    let pieces = match image.ends_with(".wav") {
        true => {
            let bytes = std::fs::read(image).expect("the sound reads");
            let sound = smallm::audio::wav::read(&bytes).expect("the sound decodes");
            projector.hear(&sound).expect("the sound encodes")
        }
        false => {
            let image = smallm::image::open(image).expect("the image decodes");
            projector.image_pieces(&image).expect("the image encodes")
        }
    };
    let took = start.elapsed();
    let (mut rows, mut width) = (Vec::new(), 0);
    for piece in &pieces {
        if let Piece::Media(media) = piece {
            rows.extend_from_slice(media.rows());
            width = media.width();
        }
    }
    if let [out] = out {
        let bytes: Vec<u8> = rows.iter().flat_map(|value| value.to_le_bytes()).collect();
        std::fs::write(out, bytes).expect("the rows are written");
    }
    let reference = floats(reference);
    assert_eq!(rows.len(), reference.len(), "as many rows");
    let mut worst = 0.0f64;
    for (ours, theirs) in rows.chunks(width).zip(reference.chunks(width)) {
        worst = worst.max(1.0 - cosine(ours, theirs));
    }
    let scale = reference
        .iter()
        .fold(0.0f64, |max, v| max.max(f64::from(v.abs())));
    let error = rows
        .iter()
        .zip(&reference)
        .fold(0.0f64, |max, (a, b)| max.max(f64::from((a - b).abs())));
    println!(
        "{} rows in {:.2} s on {} threads: cosine {:.6}, worst row {:.6}, max error {:.4} of {:.2}",
        rows.len() / width,
        took.as_secs_f64(),
        projector.pool().threads(),
        cosine(&rows, &reference),
        1.0 - worst,
        error,
        scale
    );
    assert!(cosine(&rows, &reference) > 0.99, "the rows point elsewhere");
}

/// Compares the logits after a prompt with an image with llama.cpp's, from
/// `tools/reference/media.c`:
///
/// ```sh
/// media logits model.gguf mmproj.gguf image.png prompt.txt reference.bin
/// SMALLM_COMPARE_IMAGE="model.gguf mmproj.gguf image.png prompt.txt reference.bin" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// `prompt.txt` has `<__media__>` where the image goes, as llama.cpp reads
/// it. The tokens of the text around the image are printed, to be held to
/// those `media` prints.
///
/// A sixth path, the rows that `media rows` wrote of the same image, puts
/// llama.cpp's rows in the place of this encoder's as well. How far those
/// logits are from the reference is the language model's share of the
/// difference. A `.wav` file in the place of the image is heard instead.
#[test]
#[ignore = "needs a model, an encoder and a reference file, see above"]
fn image_prompts_match_the_reference() {
    use smallm::media::{Attachment, Piece, Projector};
    use smallm::model::{Media, is_media};
    let Ok(spec) = std::env::var("SMALLM_COMPARE_IMAGE") else {
        eprintln!("set SMALLM_COMPARE_IMAGE to \"model mmproj image prompt reference [rows]\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [model, projector, image, prompt, reference, ref rows @ ..] = paths[..] else {
        panic!("SMALLM_COMPARE_IMAGE needs five paths: model, mmproj, image, prompt, reference");
    };
    let model = Arc::new(Model::load(model).expect("model loads"));
    let projector = Projector::open(projector).expect("the encoder loads");
    // A `.wav` file is heard, anything else seen.
    let attachment = match image.ends_with(".wav") {
        true => {
            let bytes = std::fs::read(image).expect("the sound reads");
            let sound = smallm::audio::wav::read(&bytes).expect("the sound decodes");
            Attachment::new(projector.hear(&sound).expect("the sound encodes"))
        }
        false => {
            let image = smallm::image::open(image).expect("the image decodes");
            projector.attach_image(&image).expect("the image encodes")
        }
    };
    let text = std::fs::read_to_string(prompt).expect("a prompt");
    let reference = floats(reference);
    // The same attachment with other rows: the pieces of media take theirs
    // in turn.
    let with_rows = |rows: &[f32]| {
        let mut rest = rows;
        let pieces = attachment.pieces().iter().map(|piece| match piece {
            Piece::Media(media) => {
                let (own, after) = rest.split_at(media.rows().len());
                rest = after;
                let made = Media::new(own.to_vec(), media.width(), media.layout(), media.id());
                Piece::Media(Arc::new(made.unwrap().together(media.is_together())))
            }
            other => other.clone(),
        });
        Attachment::new(pieces.collect())
    };
    let mut cases = vec![("this encoder's rows", attachment.clone())];
    if let [rows] = rows {
        cases.push(("llama.cpp's rows", with_rows(&floats(rows))));
    }
    for (what, attachment) in cases {
        let text = text.replace("<__media__>", attachment.marker());
        let prompt = smallm::generate::text_prompt(model.tokenizer(), &text, &[attachment]);
        let mut runs: Vec<String> = vec![String::new()];
        for &token in prompt.tokens() {
            match is_media(token) {
                true if !runs.last().unwrap().is_empty() => runs.push(String::new()),
                true => {}
                false => runs.last_mut().unwrap().push_str(&format!(" {token}")),
            }
        }
        for run in runs.iter().filter(|run| !run.is_empty()) {
            println!("text{run}");
        }
        // A 16-bit cache, as llama.cpp's.
        let config = SessionConfig {
            n_ctx: prompt.len() + 8,
            cache: CacheType::F16,
            ..Default::default()
        };
        let mut session = Session::new(Arc::clone(&model), config).expect("a session");
        session
            .eval_prompt(&prompt, 0)
            .expect("the prompt evaluates");
        let found = agreement(session.logits(), &reference);
        println!(
            "{} places, {what}: max error {:.4}, cosine {:.6}, same top token {}, top 10 shared {}",
            prompt.len(),
            found.max_error,
            found.cosine,
            found.same_top,
            found.top10
        );
        assert!(found.cosine > 0.99, "the logits point elsewhere");
        assert!(found.top10 >= 7, "the best tokens differ");
    }
}

/// The cosine similarity of two vectors.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b)).max(1e-30)
}

/// Reads a file of floats.
fn floats(path: &str) -> Vec<f32> {
    std::fs::read(path)
        .expect("a file of floats")
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

/// The seed of `gen`'s random numbers: `REF_SEED`, 42 when it is not set.
fn ref_seed() -> u64 {
    std::env::var("REF_SEED").map_or(42, |seed| seed.parse().expect("a seed"))
}

/// The temperature of the codes that a synthesizer draws, `REF_TEMP`'s, as
/// `gen` takes it: 0, the most likely codes, when it is not set.
fn ref_temp() -> f32 {
    std::env::var("REF_TEMP").map_or(0.0, |temp| temp.parse().expect("a temperature"))
}

/// Reads a file of numbers with spaces between them.
fn numbers(path: &str) -> Vec<u32> {
    let text = std::fs::read_to_string(path).expect("a file of numbers");
    let words = text.split_whitespace();
    words.map(|word| word.parse().expect("a number")).collect()
}

/// Compares the final hidden state of every token with a reference file from
/// `ref states`, and the logits after the last one:
///
/// ```sh
/// ref states model.gguf ids.txt reference.bin
/// SMALLM_COMPARE_STATES="model.gguf ids.txt reference.bin" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// A file whose name ends in `.rows` holds floats in the place of the ids,
/// rows that stand for the embeddings of tokens.
#[test]
#[ignore = "needs a model and a reference file, see above"]
fn states_match_the_reference() {
    let Ok(spec) = std::env::var("SMALLM_COMPARE_STATES") else {
        eprintln!("set SMALLM_COMPARE_STATES to \"model input reference\"");
        return;
    };
    let parts: Vec<&str> = spec.split_whitespace().collect();
    let [model_path, input_path, reference_path] = parts[..] else {
        panic!("SMALLM_COMPARE_STATES needs three paths: model, input, reference");
    };
    let show = |what: &str, got: &[f32], reference: &[f32]| {
        assert_eq!(got.len(), reference.len(), "{what}");
        let found = agreement(got, reference);
        println!(
            "{what}: max error {:.5}, cosine {:.7}",
            found.max_error, found.cosine
        );
        assert!(found.cosine > 0.999, "{what} point elsewhere");
    };
    let reference = floats(reference_path);
    // A vocoder has frames in their place.
    if let Ok(mut vocoder) = Vocoder::load(model_path, 0) {
        let frames = vocoder.frames(&numbers(input_path)).expect("frames");
        return show("frames", &frames, &reference);
    }
    let model = Arc::new(Model::load(model_path).expect("model loads"));
    let d = model.config().n_embd;
    let (mut ids, mut rows) = (Vec::new(), Vec::new());
    let input = match input_path.ends_with(".rows") {
        true => {
            rows.extend(floats(input_path));
            Input::Embeddings(&rows)
        }
        false => {
            ids.extend(numbers(input_path));
            Input::Tokens(&ids)
        }
    };
    let count = match input {
        Input::Tokens(ids) => ids.len(),
        Input::Embeddings(rows) => rows.len() / d,
    };
    let (states, logits) = reference.split_at(count * d);
    // An encoder has no logits, though llama.cpp makes some.
    if model.is_encoder() {
        let pooling = Pooling::Each;
        let mut embedder = Embedder::with_pooling(model, 0, pooling).expect("an encoder");
        let got = embedder.embed_input(input).expect("reading");
        return show("states", &got, states);
    }
    for (batch, exact) in [(32, false), (1, false), (32, true)] {
        let config = SessionConfig {
            n_ctx: count + 8,
            batch,
            kernels: exact.then(smallm::kernels::exact),
            cache: match exact {
                true => CacheType::F32,
                false => CacheType::F16,
            },
            ..Default::default()
        };
        let what = |part: &str| format!("{part}, batch {batch}, exact {exact}");
        let mut session = Session::new(Arc::clone(&model), config).expect("session");
        let mut got = Vec::new();
        session
            .eval_hidden(input, |_, hidden| got.extend_from_slice(hidden))
            .expect("evaluation");
        show(&what("states"), &got, states);
        let scored = session.logits_of(&got[got.len() - d..]).expect("logits");
        show(&what("logits of the last"), &scored, logits);
        session.clear();
        match input {
            Input::Tokens(ids) => session.eval(ids),
            Input::Embeddings(rows) => session.eval_embeddings(rows),
        }
        .expect("evaluation");
        show(&what("logits"), session.logits(), logits);
    }
}

/// Compares the scores of a decision model's options with a reference file
/// from `ref decide`:
///
/// ```sh
/// ref decide model.gguf ids.txt orders.txt reference.bin
/// SMALLM_COMPARE_DECIDE="model.gguf ids.txt orders.txt reference.bin" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
#[test]
#[ignore = "needs a model and a reference file, see above"]
fn decisions_match_the_reference() {
    let Ok(spec) = std::env::var("SMALLM_COMPARE_DECIDE") else {
        eprintln!("set SMALLM_COMPARE_DECIDE to \"model ids orders reference\"");
        return;
    };
    let parts: Vec<&str> = spec.split_whitespace().collect();
    let [model_path, ids_path, orders_path, reference_path] = parts[..] else {
        panic!("SMALLM_COMPARE_DECIDE needs four paths: model, ids, orders, reference");
    };
    let (ids, orders) = (numbers(ids_path), numbers(orders_path));
    assert_eq!(ids.len(), orders.len());
    // Runs of the same number are spans. An option belongs to the question
    // before it, or to the only one.
    let mut questions: Vec<Asked> = Vec::new();
    let mut options: Vec<std::ops::Range<usize>> = Vec::new();
    let mut start = 0;
    while start < orders.len() {
        let order = orders[start];
        let run = orders[start..].iter().take_while(|&&other| other == order);
        let span = start..start + run.count();
        start = span.end;
        let kind = match order {
            1 => QuestionKind::Noul,
            2 => QuestionKind::Choice,
            3 => QuestionKind::Score,
            4 => {
                match questions.last_mut() {
                    Some(question) => question.options.push(span),
                    None => options.push(span),
                }
                continue;
            }
            _ => continue,
        };
        questions.push(Asked {
            kind,
            text: span,
            options: std::mem::take(&mut options),
        });
    }
    let reference = floats(reference_path);
    let model = Arc::new(Model::load(model_path).expect("model loads"));
    for batch in [32, 1] {
        let config = SessionConfig {
            batch,
            ..Default::default()
        };
        let mut decider = Decider::new(Arc::clone(&model), config).expect("a decision model");
        let got = decider.scores(&ids, &questions).expect("scores");
        assert_eq!(got.len(), reference.len(), "one score per option");
        let found = agreement(&got, &reference);
        println!(
            "{} tokens, {} options, batch {batch}: max error {:.5}, cosine {:.7}",
            ids.len(),
            got.len(),
            found.max_error,
            found.cosine
        );
        println!("scores: ours {got:?}, reference {reference:?}");
    }
}

/// Compares the scores of a draft model's guesses with a reference file from
/// `ref draft`:
///
/// ```sh
/// ref draft model.gguf draft.gguf ids.txt reference.bin 6
/// SMALLM_COMPARE_DRAFT="model.gguf draft.gguf ids.txt reference.bin" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
#[test]
#[ignore = "needs models and a reference file, see above"]
fn drafts_match_the_reference() {
    let Ok(spec) = std::env::var("SMALLM_COMPARE_DRAFT") else {
        eprintln!("set SMALLM_COMPARE_DRAFT to \"model draft ids reference\"");
        return;
    };
    let parts: Vec<&str> = spec.split_whitespace().collect();
    let [model_path, draft_path, ids_path, reference_path] = parts[..] else {
        panic!("SMALLM_COMPARE_DRAFT needs four paths: model, draft, ids, reference");
    };
    let ids: Vec<u32> = std::fs::read_to_string(ids_path)
        .expect("ids file")
        .split_whitespace()
        .map(|id| id.parse().expect("token ids are numbers"))
        .collect();
    // Tokens that the draft model does not score have the lowest score.
    let reference: Vec<f32> = std::fs::read(reference_path)
        .expect("reference file")
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()).max(f32::MIN))
        .collect();
    let model = Arc::new(Model::load(model_path).expect("the model loads"));
    let draft = Arc::new(Model::load(draft_path).expect("the draft model loads"));
    let (n_vocab, (&next, text)) = (model.config().n_vocab, ids.split_last().expect("ids"));
    let scores = |batch: usize, exact: bool| -> Vec<f32> {
        let config = SessionConfig {
            n_ctx: ids.len() + 64,
            batch,
            kernels: exact.then(smallm::kernels::exact),
            cache: if exact {
                CacheType::F32
            } else {
                CacheType::F16
            },
            ..Default::default()
        };
        let mut session = Session::new(Arc::clone(&model), config.clone()).expect("session");
        let drafter = Session::for_drafting(Arc::clone(&draft), config).expect("a draft model");
        session.set_drafter(drafter).expect("they fit");
        session.eval(text).expect("evaluation");
        let mut all = Vec::new();
        let count = reference.len() / n_vocab;
        session.draft(next, count, &mut Vec::new(), &mut |scores, tokens| {
            let mut row = vec![f32::MIN; n_vocab];
            for (index, &score) in scores.iter().enumerate() {
                row[tokens.get(index).map_or(index, |&token| token as usize)] = score;
            }
            all.extend(row);
            (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
        });
        all
    };
    let exact = scores(32, true);
    assert_eq!(exact.len(), reference.len(), "scores for every guess");
    for batch in [32, 7, 1] {
        let found = agreement(&scores(batch, false), &reference);
        println!(
            "batch {batch} against the reference: max error {:.4}, cosine {:.6}",
            found.max_error, found.cosine
        );
    }
    let found = agreement(&reference, &exact);
    println!(
        "reference against float math: max error {:.4}",
        found.max_error
    );
}

/// Compares an encoder's pooled output with a reference file from
/// `ref embed`:
///
/// ```sh
/// ref embed model.gguf text.txt reference.bin
/// SMALLM_COMPARE_EMBED="model.gguf text.txt reference.bin" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// A LoRA adapter and its scale may follow in both commands, after the
/// pooling in the first one.
#[test]
#[ignore = "needs a model and a reference file, see above"]
fn embeddings_match_the_reference() {
    let Ok(spec) = std::env::var("SMALLM_COMPARE_EMBED") else {
        eprintln!("set SMALLM_COMPARE_EMBED to \"model text reference\"");
        return;
    };
    let parts: Vec<&str> = spec.split_whitespace().collect();
    let [model_path, text_path, reference_path, ref adapter @ ..] = parts[..] else {
        panic!("SMALLM_COMPARE_EMBED needs three paths: model, text, reference");
    };
    let mut model = Model::load(model_path).expect("model loads");
    if let [path, scale] = adapter {
        let scale = scale.parse().expect("the scale is a number");
        model.load_adapter(path, scale).expect("adapter loads");
    }
    let model = Arc::new(model);
    let text = std::fs::read_to_string(text_path).expect("text file");
    let tokens = model.tokenizer().encode(&text, true, true);
    let reference = floats(reference_path);
    let mut embedder = Embedder::new(Arc::clone(&model), 0).expect("an encoder");
    let got = embedder.embed(&tokens).expect("embedding");
    assert_eq!(got.len(), reference.len(), "one value per reference value");
    let found = agreement(&got, &reference);
    println!(
        "{} tokens, {:?} pooling, {} values: max error {:.5}, cosine {:.7}",
        tokens.len(),
        embedder.pooling(),
        got.len(),
        found.max_error,
        found.cosine
    );
    if got.len() <= 4 {
        println!("scores: ours {got:?}, reference {reference:?}");
    }
    assert!(
        found.cosine > 0.999 || got.len() <= 4,
        "the embedding points elsewhere"
    );
}

/// How far a wave is from a reference: the energy of the reference over
/// that of the difference, in decibels. 60 means a difference a thousand
/// times quieter than the sound.
fn decibels(ours: &[f32], theirs: &[f32]) -> f64 {
    let (mut signal, mut difference) = (0.0f64, 0.0f64);
    for (a, b) in ours.iter().zip(theirs) {
        signal += f64::from(*b).powi(2);
        difference += (f64::from(*a) - f64::from(*b)).powi(2);
    }
    10.0 * (signal / difference.max(1e-30)).log10()
}

/// Compares the wave that the synthesizer of an mmproj file makes of rows
/// with llama.cpp's, from `tools/reference/gen.c`:
///
/// ```sh
/// gen speak model.gguf mmproj.gguf text.txt wave.f32 states.f32
/// gen wav model.gguf mmproj.gguf states.f32 reference.f32
/// SMALLM_COMPARE_SYNTH="mmproj.gguf states.f32 reference.f32" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// The rows are the hidden states that `speak` gave the synthesizer, so the
/// synthesizers alone are compared. A synthesizer that makes waves of codes
/// reads a file of codes instead, numbers with spaces between, frame after
/// frame. It prints how far apart the waves are in decibels of their
/// difference, and how long the wave took. A fourth path is where to write
/// this engine's wave, in the same form.
///
/// LFM3's synthesizer draws the codes of a frame from each state, and its
/// codec makes their wave. Given the states, it draws as `speak` drew,
/// the most likely codes in the orders of the seed (`REF_SEED`, 42 when it
/// is not set), and the reference is the wave that `speak` wrote, so its
/// arithmetic and its draws are both compared. Given codes instead, a file
/// of numbers, twelve a frame, the codec alone is compared with `gen wav`,
/// which reads such a file when its name does not end in `.f32`, and holds
/// back the end of the last frame for a later step, as the codec here
/// does. [`speech_matches_the_reference`] writes the codes it speaks.
///
/// LFM3-Omni's waves agree to 117 dB from the states, given llama.cpp its
/// mmproj file in 32-bit floats: every code of the 40 frames of a sentence
/// is the same.
///
/// Soprano's waves agree to 110 dB with a build of llama.cpp that has
/// `standard.patch`, which drops the first and last bin of each spectrum
/// as Soprano's own code does, given the mmproj file in 32-bit floats. With
/// the file's half floats they agree to 50 dB: llama.cpp then rounds the
/// rows to 16 bits before each depthwise convolution.
///
/// ZONOS3's codec makes a wave of the 171 frames of a voice's codes (a
/// `.codes.npy` file of Zyphra/ZONOS3-Mini) that agrees to 99.6 dB with
/// llama.cpp's, run with `REF_FLASH=0` on a copy of the mmproj file in
/// 32-bit floats. Flash attention, which rounds keys and values to 16 bits,
/// leaves 78 dB. With the file's own 16-bit floats, llama.cpp rounds the
/// rows to 16 bits for each map too, and they agree to 42 dB.
#[test]
#[ignore = "needs an mmproj file and reference files, see above"]
fn synth_waves_match_the_reference() {
    use smallm::media::Projector;
    use smallm::media::synth::Synth;
    let Ok(spec) = std::env::var("SMALLM_COMPARE_SYNTH") else {
        eprintln!("set SMALLM_COMPARE_SYNTH to \"mmproj rows reference [out]\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [projector, rows, reference, ref out @ ..] = paths[..] else {
        panic!("SMALLM_COMPARE_SYNTH needs three paths: mmproj, rows, reference wave");
    };
    let projector = Projector::open(projector).expect("the mmproj file loads");
    let synth = Synth::bind(&projector).expect("the synthesizer binds");
    let start = std::time::Instant::now();
    let wave = match &synth {
        Synth::Soprano(vocos) => vocos.wave(&projector, &floats(rows)).expect("a wave"),
        Synth::Lfm3 { depth, codec } if rows.ends_with(".f32") => {
            use smallm::media::synth::{Frame, Mt19937, Sampling, shuffle, uniform_f64};
            let sampling = Sampling {
                temperature: 0.0,
                ..depth.sampling()
            };
            let mut rng = Mt19937::new(ref_seed() as u32);
            let mut codes = Vec::new();
            for state in floats(rows).chunks(depth.input_width()) {
                let mut order: Vec<usize> = (0..depth.codebooks()).collect();
                shuffle(&mut rng, &mut order);
                let mut uniform = || uniform_f64(&mut rng, 0.0, 1.0);
                let frame = depth.frame(&projector, state, &order, &codes, &sampling, &mut uniform);
                match frame.expect("a frame") {
                    Frame::Codes(frame) => codes.extend(frame),
                    Frame::End => break,
                }
            }
            let mut stream = codec.stream();
            let mut wave = codec
                .decode(&projector, &mut stream, &codes)
                .expect("a wave");
            wave.extend(codec.finish(&mut stream));
            wave
        }
        Synth::Lfm3 { codec, .. } => codec
            .decode(&projector, &mut codec.stream(), &numbers(rows))
            .expect("a wave"),
        Synth::Zonos3(zonos3) => zonos3.wave(&projector, &numbers(rows)).expect("a wave"),
    };
    let took = start.elapsed();
    if let [out] = out {
        let bytes: Vec<u8> = wave.iter().flat_map(|value| value.to_le_bytes()).collect();
        std::fs::write(out, bytes).expect("the wave is written");
    }
    let reference = floats(reference);
    assert_eq!(wave.len(), reference.len(), "as many samples");
    let agreement = decibels(&wave, &reference);
    println!(
        "{} samples of {} at {} Hz in {:.3} s on {} threads: the waves agree to {agreement:.1} dB",
        wave.len(),
        synth.kind(),
        synth.rate(),
        took.as_secs_f64(),
        projector.pool().threads(),
    );
    assert!(agreement > 30.0, "the waves differ");
}

/// Compares one step of a synthesizer that picks codes, `GEN_CODE`, with
/// llama.cpp's, from `tools/reference/gen.c`:
///
/// ```sh
/// gen code model.gguf mmproj.gguf 0 state.f32 reference.f32 codes.txt
/// SMALLM_COMPARE_SYNTH_STEP="mmproj.gguf state.f32 codes.txt reference.f32" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// The state is a hidden state of the language model, such as one of those
/// that `gen speak` writes, and the codes are those known so far, -1 for
/// each of the others. For LFM3's depth decoder, `gen` writes the row the
/// language model reads next and then the logits of every codebook. The row
/// is the frame's when every code is known, and then there are no logits.
/// It prints how far apart the logits are and in how many codebooks the
/// best code is the same, or how far apart the rows are.
///
/// Given LFM3-Omni's mmproj file in 32-bit floats, llama.cpp's logits are
/// within a millionth of the largest of SmaLLM's, and the rows the same.
#[test]
#[ignore = "needs an mmproj file and reference files, see above"]
fn synth_steps_match_the_reference() {
    use smallm::media::Projector;
    use smallm::media::synth::Synth;
    let Ok(spec) = std::env::var("SMALLM_COMPARE_SYNTH_STEP") else {
        eprintln!("set SMALLM_COMPARE_SYNTH_STEP to \"mmproj state codes reference\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [projector, state, codes, reference] = paths[..] else {
        panic!("SMALLM_COMPARE_SYNTH_STEP needs four paths: mmproj, state, codes, reference");
    };
    let projector = Projector::open(projector).expect("the mmproj file loads");
    let synth = Synth::bind(&projector).expect("the synthesizer binds");
    let Synth::Lfm3 { depth, .. } = &synth else {
        panic!("{} takes no steps of codes here", synth.kind());
    };
    let state = floats(state);
    let text = std::fs::read_to_string(codes).expect("a file of codes");
    let known: Vec<Option<u32>> = text
        .split_whitespace()
        .map(|word| u32::try_from(word.parse::<i64>().expect("a code")).ok())
        .collect();
    let reference = floats(reference);
    let width = depth.input_width();
    if let Some(codes) = known.iter().copied().collect::<Option<Vec<u32>>>() {
        let row = depth.feedback(&projector, &codes).expect("a row");
        let agreement = agreement(&row, &reference[..width]);
        println!(
            "the rows after a frame agree to {:.2e} of the largest value, a cosine of {:.9}",
            agreement.max_error, agreement.cosine
        );
        assert!(agreement.max_error < 1e-5, "the rows differ");
        return;
    }
    let slots = depth.slots(&projector, &state).expect("the state fits");
    let books: Vec<usize> = (0..depth.codebooks()).collect();
    let logits = depth
        .logits(&projector, &slots, &known, &books)
        .expect("logits");
    let theirs = &reference[width..];
    assert_eq!(logits.len(), theirs.len(), "the logits of every codebook");
    let vocab = depth.vocab();
    let (mut worst, mut same) = (0.0f64, 0);
    for (ours, theirs) in logits.chunks(vocab).zip(theirs.chunks(vocab)) {
        let agreement = agreement(ours, theirs);
        worst = worst.max(agreement.max_error);
        same += usize::from(agreement.same_top);
    }
    println!(
        "the logits of {} codebooks agree to {worst:.2e} of the largest, the best code the same in {same}",
        books.len()
    );
    assert!(worst < 1e-3, "the logits differ");
}

/// Compares what a model and the synthesizer of its mmproj file say with
/// what llama.cpp's loop says, from `tools/reference/gen.c`, each token the
/// most likely one:
///
/// ```sh
/// gen speak model.gguf mmproj.gguf text.txt reference.f32 > printed.txt
/// SMALLM_COMPARE_SPEECH="model.gguf mmproj.gguf text.txt printed.txt reference.f32" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// It holds the ids of the text to those `gen` printed, then prints where
/// the tokens part, if they do, and how far apart the waves are, and their
/// spectra, whose magnitudes are what is heard. Where the tokens are the
/// same, the waves differ by the arithmetic of the two engines, from the
/// language model's states on. Soprano's decoder turns states that agree
/// to a cosine of 0.9999 into phases that differ, and its waves of states
/// with 8-bit activations and with exact ones are 11 dB apart. A sixth path
/// is where to write this engine's wave, and the codes it spoke go beside
/// it, with `.codes` after its name.
///
/// The seed is `REF_SEED`'s, 42 when it is not set, as `gen` takes it, so
/// that a loop that draws an order, as LFM3's draws the order of its
/// codebooks, draws the same. LFM3's loop writes no tokens: the codes of a
/// frame come from its synthesizer, while `gen` prints the text tokens
/// that llama.cpp's backbone would choose, which its loop does not read.
/// Its prompt is compared by its length, and its frames by their sound.
/// The two engines' language models differ in their arithmetic, by a
/// cosine of 0.9992 in LFM3-Omni's first state, and a code that is nearly
/// a tie can go either way: there the two speeches part, and only their
/// lengths can agree. `synth_waves_match_the_reference` compares the
/// synthesizer alone, from llama.cpp's states.
///
/// ZONOS3 writes no tokens either: its frames are held to the `row` lines
/// `gen` printed, after the rows of silence, drawn its own way.
/// `REF_TEMP` sets the temperature for both (0 by default). Its frames
/// part early too: with ZONOS3-Mini in Q8_0, whose states agree to a
/// cosine of 0.9995 (`zonos3_states_match_the_reference`), the first 5 rows
/// are the same when the most likely codes are taken, and the first 2 at
/// 0.75. So the first row is held, which shows the prompt is the same, and
/// the length of the speech.
#[test]
#[ignore = "needs a model, its mmproj file and reference files, see above"]
fn speech_matches_the_reference() {
    use smallm::media::Projector;
    use smallm::speech::{Options, Voice};
    let Ok(spec) = std::env::var("SMALLM_COMPARE_SPEECH") else {
        eprintln!("set SMALLM_COMPARE_SPEECH to \"model mmproj text printed reference [out]\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [model, projector, text, printed, reference, ref out @ ..] = paths[..] else {
        panic!("SMALLM_COMPARE_SPEECH needs five paths: model, mmproj, text, printed, reference");
    };
    let model = Arc::new(Model::load(model).expect("model loads"));
    let projector = Arc::new(Projector::open(projector).expect("the mmproj file loads"));
    let voice = Voice::new(Arc::clone(&model), projector).expect("the voice binds");
    let text = std::fs::read_to_string(text).expect("a text");
    let text = text.trim_end_matches(['\n', '\r']);
    let printed = std::fs::read_to_string(printed).expect("what gen printed");
    let line = |prefix: &str| -> Vec<u32> {
        let line = printed.lines().find_map(|line| line.strip_prefix(prefix));
        let line = line.unwrap_or_else(|| panic!("gen printed no '{prefix}' line"));
        line.split_whitespace()
            .map(|word| word.parse().unwrap())
            .collect()
    };
    let ids = model.tokenizer().encode_parts(&[(text, false)], false);
    assert_eq!(ids, line("text "), "the ids of the text");

    let mut options = voice.options();
    options.sampler = match voice.kind() == "zonos3_gen" {
        // Its own settings, at llama.cpp's temperature and seed.
        true => smallm::SamplerConfig {
            temperature: ref_temp(),
            seed: ref_seed(),
            ..options.sampler
        },
        false => smallm::SamplerConfig {
            temperature: 0.0,
            seed: ref_seed(),
            ..Default::default()
        },
    };
    let options = Options { ..options };
    let config = SessionConfig {
        n_ctx: 1024,
        cache: CacheType::F16,
        ..Default::default()
    };
    let mut session = Session::new(Arc::clone(&model), config).expect("a session");
    let start = std::time::Instant::now();
    let spoken = voice
        .speak(&mut session, text, &options, |_| true)
        .expect("speech");
    let took = start.elapsed();
    let ours = &spoken.written.codes;
    if let [out] = out {
        let bytes: Vec<u8> = spoken
            .samples
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(out, bytes).expect("the wave is written");
        let codes: Vec<String> = ours.iter().map(|code| code.to_string()).collect();
        std::fs::write(format!("{out}.codes"), codes.join(" ")).expect("the codes are written");
    }
    let reference = floats(reference);
    let spectra = spectral_decibels(&spoken.samples, &reference);
    println!(
        "{:.2} s of speech at {} Hz in {:.2} s: over {} samples the waves agree to {:.1} dB, \
         their spectra to {spectra:.1} dB",
        spoken.seconds(),
        spoken.rate,
        took.as_secs_f64(),
        spoken.samples.len().min(reference.len()),
        decibels(&spoken.samples, &reference),
    );
    if voice.kind() == "zonos3_gen" {
        // The rows the language model read, after those of silence. The
        // last row, which ends the speech, is not read.
        let rows = printed.lines().filter_map(|line| line.strip_prefix("row "));
        let skip = smallm::media::synth::zonos3::PREFILL;
        let codes = rows.skip(skip).flat_map(|line| line.split_whitespace());
        let theirs: Vec<u32> = codes.map(|word| word.parse().unwrap()).collect();
        let same = ours.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
        let codebooks = smallm::media::synth::zonos3::CODEBOOKS;
        println!(
            "{} codes here, {} in llama.cpp's, the same for the first {same}",
            ours.len(),
            theirs.len() + codebooks
        );
        assert!(same >= codebooks, "the first rows differ");
        let ratio = ours.len() as f64 / (theirs.len() + codebooks) as f64;
        assert!(
            (ratio - 1.0).abs() < 0.25,
            "the speech is of another length"
        );
        return;
    }
    if voice.kind() == "lfm3a_gen" {
        // The line "N frames, M samples ..." that ends LFM3's speech.
        let frames = printed.lines().find_map(|line| {
            let (count, rest) = line.split_once(' ')?;
            rest.starts_with("frames")
                .then(|| count.parse::<usize>().ok())?
        });
        let theirs = frames.expect("gen printed no frames");
        assert_eq!(
            spoken.written.prompt_tokens,
            line("prompt ").len(),
            "the prompt"
        );
        let frames = ours.len() / 12;
        // A frame sounds the same where its samples agree, but for the
        // last quarter, which the next frame adds to.
        let per = spoken.samples.len() / frames.max(1);
        let same = (0..frames.min(theirs))
            .take_while(|&frame| {
                let at = frame * per..frame * per + per * 3 / 4;
                decibels(&spoken.samples[at.clone()], &reference[at]) > 60.0
            })
            .count();
        println!("{frames} frames here, {theirs} in llama.cpp's, the first {same} sound the same");
        // A code that is nearly a tie can go either way, as the language
        // models' arithmetic differs, and the speech goes on from there.
        assert!(
            frames * 4 >= theirs * 3 && frames * 3 <= theirs * 4,
            "the speech is of another length"
        );
        if same == theirs && frames == theirs {
            assert!(spectra > 10.0, "the same frames sound different");
        }
        return;
    }
    let theirs = line("tokens ");
    let same = ours.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
    println!(
        "{} tokens here, {} in llama.cpp's, the same for the first {same}",
        ours.len(),
        theirs.len().saturating_sub(1)
    );
    assert!(same * 10 >= theirs.len() * 9, "the tokens part early");
    if same == theirs.len().saturating_sub(1) {
        assert!(spectra > 10.0, "the same tokens sound different");
    }
}

/// Compares the codes ZONOS3's heads read off llama.cpp's own hidden
/// states with the codes llama.cpp's loop read off them, from
/// `tools/reference/gen.c`:
///
/// ```sh
/// gen speak model.gguf mmproj.gguf text.txt wave.f32 states.f32 > printed.txt
/// SMALLM_COMPARE_CODES="mmproj.gguf states.f32 printed.txt" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// The states are those each frame was read off, so the heads and the
/// draws alone are compared: each row of codes with the `row` line `gen`
/// printed for it, and the frames the rows make with the `wav` lines.
/// `REF_TEMP` and `REF_SEED` set the temperature and the seed, as they do
/// for `gen`. Where they draw,
/// the noise is llama.cpp's `std::mt19937`, so the codes are the same where
/// the scores are. With ZONOS3-Mini in Q8_0 or Q2_K, and llama.cpp given
/// the mmproj file in 32-bit floats, every row and every frame are the
/// same, the most likely codes and those drawn at 0.75 with seed 42. Given
/// the file's own 16-bit floats, llama.cpp rounds each state to 16 bits for
/// the heads, and a draw at 0.75 moves at the fifth row.
#[test]
#[ignore = "needs an mmproj file and reference files, see above"]
fn zonos3_codes_match_the_reference() {
    use smallm::media::Projector;
    use smallm::media::synth::zonos3::{CODEBOOKS, Draw, PREFILL, Rows, Zonos3};
    let Ok(spec) = std::env::var("SMALLM_COMPARE_CODES") else {
        eprintln!("set SMALLM_COMPARE_CODES to \"mmproj states printed\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [projector, states, printed] = paths[..] else {
        panic!("SMALLM_COMPARE_CODES needs three paths: mmproj, states, printed");
    };
    let projector = Projector::open(projector).expect("the mmproj file loads");
    let zonos3 = Zonos3::bind(&projector).expect("ZONOS3's synthesizer binds");
    let (temperature, seed) = (ref_temp(), ref_seed() as u32);
    let printed = std::fs::read_to_string(printed).expect("what gen printed");
    let numbers_of = |prefix: &str| -> Vec<Vec<u32>> {
        let lines = printed.lines().filter_map(|line| line.strip_prefix(prefix));
        lines
            .map(|line| {
                line.split_whitespace()
                    .map(|w| w.parse().unwrap())
                    .collect()
            })
            .collect()
    };
    let theirs = numbers_of("row ");
    let frames: Vec<u32> = numbers_of("wav ").concat();
    let states = floats(states);
    let width = zonos3.width();
    let mut rows = Rows::new(Draw::new(temperature, 80, 0.69, 2.4, 96, seed));
    assert_eq!(&theirs[..PREFILL], rows.silence(), "the rows of silence");
    let (mut same, mut done) = (0, false);
    for (step, state) in states.chunks_exact(width).enumerate() {
        let logits = zonos3.logits(&projector, state).expect("logits");
        let (row, ended) = rows.next(&logits);
        done = ended;
        match theirs.get(PREFILL + step) {
            Some(their) if their[..] == row[..] => same += 1,
            Some(their) => {
                println!("row {step} differs: {row:?} here, {their:?} in llama.cpp's");
                break;
            }
            None => {}
        }
    }
    let written = rows.written().len();
    println!(
        "{written} rows here from {} states, {} in llama.cpp's, the same for the first {same}; \
         the speech ended: {done}",
        states.len() / width,
        theirs.len() - PREFILL,
    );
    let ours = rows.frames();
    println!(
        "{} frames here, {} in llama.cpp's, the same: {}",
        ours.len() / CODEBOOKS,
        frames.len() / CODEBOOKS,
        ours == frames
    );
    assert_eq!(same, theirs.len() - PREFILL, "the rows part");
    assert_eq!(ours, frames, "the frames differ");
}

/// Compares the hidden states of ZONOS3's language model with those that
/// llama.cpp's loop read each frame off, from `tools/reference/gen.c`,
/// with the model reading llama.cpp's rows:
///
/// ```sh
/// gen speak model.gguf mmproj.gguf text.txt wave.f32 states.f32 > printed.txt
/// SMALLM_COMPARE_ZONOS3="model.gguf mmproj.gguf text.txt printed.txt states.f32" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// The prompt is built as the loop builds it: the voice `gen` printed, or
/// the row of the speaker of the clip it printed (`REF_SPEAKER`), the
/// condition tokens, the text and the rows of silence. Each state is held
/// to llama.cpp's, which shows how far the arithmetic of the two engines
/// moves the codes the heads read off them.
#[test]
#[ignore = "needs a model, its mmproj file and reference files, see above"]
fn zonos3_states_match_the_reference() {
    use smallm::media::Projector;
    use smallm::media::synth::zonos3::Zonos3;
    let Ok(spec) = std::env::var("SMALLM_COMPARE_ZONOS3") else {
        eprintln!("set SMALLM_COMPARE_ZONOS3 to \"model mmproj text printed states\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [model, projector, text, printed, states] = paths[..] else {
        panic!("SMALLM_COMPARE_ZONOS3 needs five paths: model, mmproj, text, printed, states");
    };
    let model = Arc::new(Model::load(model).expect("model loads"));
    let projector = Projector::open(projector).expect("the mmproj file loads");
    let zonos3 = Zonos3::bind(&projector).expect("ZONOS3's synthesizer binds");
    let text = std::fs::read_to_string(text).expect("a text");
    let printed = std::fs::read_to_string(printed).expect("what gen printed");
    let voice = printed.lines().find_map(|line| line.strip_prefix("voice "));
    let rows: Vec<Vec<u32>> = printed
        .lines()
        .filter_map(|line| line.strip_prefix("row "))
        .map(|line| {
            line.split_whitespace()
                .map(|w| w.parse().unwrap())
                .collect()
        })
        .collect();
    let theirs = floats(states);
    let width = zonos3.width();
    let tokenizer = model.tokenizer();
    let mut tokens: Vec<u32> = ["<|loudness_unk|>", "<|fmax_unk|>", "<|speaking_rate_unk|>"]
        .iter()
        .map(|name| tokenizer.find(name.as_bytes()).expect("a condition token"))
        .collect();
    tokens.extend(tokenizer.encode(text.trim(), true, false));
    let exact = std::env::var("SMALLM_COMPARE_EXACT").is_ok_and(|value| value == "1");
    let config = SessionConfig {
        n_ctx: 2048,
        kernels: exact.then(smallm::kernels::exact),
        cache: if exact {
            CacheType::F32
        } else {
            CacheType::F16
        },
        ..Default::default()
    };
    let mut session = Session::new(Arc::clone(&model), config).expect("a session");
    if let Some(voice) = voice {
        let rows = zonos3
            .voice(&projector, voice)
            .expect("a voice")
            .expect("the voice");
        session
            .eval_hidden(Input::Embeddings(&rows), |_, _| {})
            .expect("the voice");
    }
    if let Some(clip) = printed
        .lines()
        .find_map(|line| line.strip_prefix("speaker "))
    {
        let mect = smallm::media::synth::Mect::bind(&projector).expect("a speaker encoder");
        let bytes = std::fs::read(clip).expect("the clip");
        let sound = smallm::audio::wav::read(&bytes).expect("a WAV file");
        let row = mect
            .speaker(&projector, &sound.samples, sound.rate)
            .expect("a row");
        session
            .eval_hidden(Input::Embeddings(&row), |_, _| {})
            .expect("the speaker");
    }
    session
        .eval_hidden(Input::Tokens(&tokens), |_, _| {})
        .expect("the text");
    let prefill = smallm::media::synth::zonos3::PREFILL;
    let mut state = vec![0.0; width];
    let mut read = |session: &mut Session, rows: &[Vec<u32>]| {
        let embedded: Vec<f32> = rows
            .iter()
            .flat_map(|row| zonos3.row(&projector, row).expect("a row"))
            .collect();
        session
            .eval_hidden(Input::Embeddings(&embedded), |_, row| {
                state.copy_from_slice(row)
            })
            .expect("the rows");
        state.clone()
    };
    let mut ours = read(&mut session, &rows[..prefill]);
    for (step, their) in theirs.chunks_exact(width).enumerate() {
        let found = agreement(&ours, their);
        let logits = |state: &[f32]| zonos3.logits(&projector, state).expect("logits");
        let scores = agreement(&logits(&ours), &logits(their));
        println!(
            "state {step}: cosine {:.6}, max error {:.4}; scores: cosine {:.6}, max error {:.4}",
            found.cosine, found.max_error, scores.cosine, scores.max_error
        );
        let Some(row) = rows.get(prefill + step) else {
            break;
        };
        ours = read(&mut session, std::slice::from_ref(row));
    }
}

/// Compares the row that ZONOS3's speaker encoder makes of a clip with
/// llama.cpp's, from `tools/reference/media.c`:
///
/// ```sh
/// media rows model.gguf mmproj.gguf clip.wav reference.bin
/// SMALLM_COMPARE_SPEAKER="mmproj.gguf clip.wav reference.bin" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// Give both the clip at 16 kHz, which the encoder reads: each engine
/// resamples others its own way.
#[test]
#[ignore = "needs an mmproj file and reference files, see above"]
fn speaker_rows_match_the_reference() {
    use smallm::media::Projector;
    use smallm::media::synth::Mect;
    let Ok(spec) = std::env::var("SMALLM_COMPARE_SPEAKER") else {
        eprintln!("set SMALLM_COMPARE_SPEAKER to \"mmproj clip reference\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [projector, clip, reference] = paths[..] else {
        panic!("SMALLM_COMPARE_SPEAKER needs three paths: mmproj, clip, reference");
    };
    let projector = Projector::open(projector).expect("the mmproj file loads");
    let mect = Mect::bind(&projector).expect("the speaker encoder binds");
    let bytes = std::fs::read(clip).expect("a clip");
    let sound = smallm::audio::wav::read(&bytes).expect("a WAV file");
    let start = std::time::Instant::now();
    let row = mect
        .speaker(&projector, &sound.samples, sound.rate)
        .expect("a row");
    let took = start.elapsed();
    let reference = floats(reference);
    assert_eq!(row.len(), reference.len(), "one row as wide");
    let found = agreement(&row, &reference);
    println!(
        "{:.1} s of a speaker in {:.3} s: max error {:.5}, cosine {:.7}",
        sound.seconds(),
        took.as_secs_f64(),
        found.max_error,
        found.cosine
    );
    assert!(found.cosine > 0.999, "the rows point elsewhere");
}

/// How far the magnitudes of the spectra of two waves are apart, as
/// [`decibels`] measures waves: frames of 1,024 samples, 256 apart, under a
/// Hann window. Phases are left out, which a listener does not hear.
fn spectral_decibels(ours: &[f32], theirs: &[f32]) -> f64 {
    use smallm::audio::fft::{Complex, RealFft};
    const N: usize = 1024;
    let fft = RealFft::new(N);
    let hann: Vec<f32> = (0..N)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N as f64).cos()) as f32)
        .collect();
    let magnitudes = |wave: &[f32], start: usize| {
        let frame: Vec<f32> = (0..N).map(|i| wave[start + i] * hann[i]).collect();
        let mut spectrum = vec![Complex::default(); N / 2 + 1];
        fft.forward(&frame, &mut spectrum);
        spectrum
            .iter()
            .map(|bin| f64::from(bin.norm()).sqrt())
            .collect::<Vec<f64>>()
    };
    let (mut signal, mut difference) = (0.0, 0.0);
    let len = ours.len().min(theirs.len());
    for start in (0..len.saturating_sub(N)).step_by(N / 4) {
        let (a, b) = (magnitudes(ours, start), magnitudes(theirs, start));
        for (a, b) in a.iter().zip(&b) {
            signal += b * b;
            difference += (a - b) * (a - b);
        }
    }
    10.0 * (signal / f64::max(difference, 1e-30)).log10()
}

/// Reads a line of `tools/reference/prompt.cpp`'s files: `\n` is a newline
/// and `\\` a backslash.
fn unescape(line: &str) -> String {
    let mut out = String::new();
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        match (c, chars.clone().next()) {
            ('\\', Some(next)) => {
                chars.next();
                out.push(if next == 'n' { '\n' } else { next });
            }
            _ => out.push(c),
        }
    }
    out
}

/// Compares the prompts that a model's "tts" template writes with
/// llama.cpp's, from `tools/reference/prompt.cpp`:
///
/// ```sh
/// prompt model.gguf - cases.txt reference.txt
/// SMALLM_COMPARE_TTS="model.gguf cases.txt reference.txt" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// Each line of the cases is a language, a tab, a voice, a tab and a text.
/// Each line of the reference is `= ` and llama.cpp's prompt for it, or `! `
/// and the error. It prints every case that differs, and how many agree.
/// Two errors agree, whatever they say. A template file, whose name ends in
/// `.jinja`, may take the place of the model.
#[test]
#[ignore = "needs a model and reference files, see above"]
fn tts_prompts_match_the_reference() {
    use smallm::speech::TtsTemplate;
    let Ok(spec) = std::env::var("SMALLM_COMPARE_TTS") else {
        eprintln!("set SMALLM_COMPARE_TTS to \"model cases reference\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [model, cases, reference] = paths[..] else {
        panic!("SMALLM_COMPARE_TTS needs three paths: model, cases, reference");
    };
    let template = match model.ends_with(".jinja") {
        true => {
            let source = std::fs::read_to_string(model).expect("a template");
            TtsTemplate::parse(&source, "", "").expect("the template parses")
        }
        false => {
            let model = Model::load(model).expect("model loads");
            let tokenizer = model.tokenizer();
            let text_of = |token: Option<u32>| {
                let token = token.map(|token| tokenizer.token_text(token));
                let text = token.map(|text| String::from_utf8_lossy(text).into_owned());
                text.unwrap_or_default()
            };
            let (bos, eos) = (text_of(tokenizer.bos()), text_of(tokenizer.eos()));
            let template = TtsTemplate::of(model.gguf(), &bos, &eos);
            let template = template.expect("the template parses");
            template.expect("the model has a tts template")
        }
    };
    let cases = std::fs::read_to_string(cases).expect("the cases");
    let reference = std::fs::read_to_string(reference).expect("the reference");
    let (mut same, mut total) = (0, 0);
    let start = std::time::Instant::now();
    for (case, expected) in cases.lines().zip(reference.lines()) {
        let mut fields = case.splitn(3, '\t');
        let (language, voice) = (fields.next().unwrap_or(""), fields.next().unwrap_or(""));
        let text = unescape(fields.next().unwrap_or(""));
        let ours = match template.render(&text, language, voice, None) {
            Ok(prompt) => format!("= {}", prompt.as_str()),
            Err(error) => format!("! {error}"),
        };
        let expected = unescape(expected);
        total += 1;
        // Errors are worded by each engine its own way.
        let both_fail = ours.starts_with("! ") && expected.starts_with("! ");
        if ours == expected || both_fail {
            same += 1;
        } else {
            println!(
                "text:  {text:?} ({language}, {voice})\nhere:  {ours:?}\nthere: {expected:?}\n"
            );
        }
    }
    println!(
        "{same} of {total} prompts are the same, in {:.2} s",
        start.elapsed().as_secs_f64()
    );
    assert_eq!(same, total, "some prompts differ");
}
