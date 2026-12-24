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
use smallm::model::{
    Asked, CacheType, DraftKind, Embedder, Input, Layout, Media, Next, Pooling, QuestionKind,
    Vocoder,
};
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
    // One that attends to a sound gets rows that the harness makes up too.
    if let Some(start) = model.decoder_start() {
        if model.attends_to_media() {
            let width = model.config().n_embd;
            let rows = (0..ids.len() * width).map(|place| (place as f64).cos() as f32);
            let media = Media::new(rows.collect(), width, Layout::Line, 1).expect("rows");
            session.encode_media(&media).expect("encoding");
        } else {
            session.encode(ids).expect("encoding");
        }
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
    let against = [32, 1].map(|batch| {
        let found = agreement(&logits(&model, &ids, batch, false), &reference);
        show(&format!("batch {batch} against the reference"), &found);
        found
    });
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
    // Only now, so that what differs is seen in full.
    for found in against {
        assert!(found.cosine > 0.99, "the logits point elsewhere");
        assert!(found.top10 >= 7, "the best tokens differ");
    }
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
///
/// Where the draft model is the model itself, its block for multi-token
/// prediction guesses.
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
    let own_block = draft_path == model_path;
    // Such a block scores the tokens that are likely, and the others count as
    // they are in the reference.
    let head = draft.config().draft.as_ref();
    let predicts = own_block || head.is_some_and(|draft| draft.kind == DraftKind::Predictor);
    let mut sure = Vec::new();
    let mut scores = |batch: usize, exact: bool| -> Vec<f32> {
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
        if own_block {
            let there = session
                .use_predictor()
                .expect("a prediction block that runs");
            assert!(there, "no prediction block that runs");
        } else {
            let drafter = Session::for_drafting(Arc::clone(&draft), config).expect("a draft model");
            session.set_drafter(drafter).expect("they fit");
        }
        session.eval(text).expect("evaluation");
        let mut all = Vec::new();
        let count = reference.len() / n_vocab;
        sure.clear();
        session.draft(next, count, &mut Vec::new(), &mut |place| {
            let (scores, tokens) = (place.scores, place.tokens);
            sure.extend(place.sure.map(|sure| format!(" {sure:.5}")));
            let mut row = match predicts {
                true => reference[all.len()..][..n_vocab].to_vec(),
                false => vec![f32::MIN; n_vocab],
            };
            for (index, &score) in scores.iter().enumerate() {
                row[tokens.get(index).map_or(index, |&token| token as usize)] = score;
            }
            all.extend(row);
            let best = (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]));
            best.map_or(Next::Nothing, Next::Token)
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
    // How likely the draft model finds its guesses right, if it tells.
    if !sure.is_empty() {
        println!("sure{}", sure.concat());
    }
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
/// reads a text file of them instead, numbers with spaces between, a frame's
/// after another's, as `gen wav` reads them too. It prints how far apart the
/// waves are in decibels of their difference, and how long the wave took. A
/// fourth path is where to write this engine's wave, in the same form.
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
/// Pocket TTS reads latents, raw floats, and Moshi codes, a frame's after
/// another's. Their waves agree to 65 dB and 45 dB, from the files of half
/// floats and of bfloats that llama.cpp's converter writes: llama.cpp rounds
/// the rows to those before each convolution and each map.
///
/// ZONOS3's codec makes a wave of the 171 frames of a voice's codes (a
/// `.codes.npy` file of Zyphra/ZONOS3-Mini) that agrees to 99.6 dB with
/// llama.cpp's, run with `REF_FLASH=0` on a copy of the mmproj file in
/// 32-bit floats. Flash attention, which rounds keys and values to 16 bits,
/// leaves 78 dB. With the file's own 16-bit floats, llama.cpp rounds the
/// rows to 16 bits for each map too, and they agree to 42 dB.
///
/// Qwen3-TTS's waves of 50 frames of codes agree to 65 dB given the mmproj
/// file in floats, and to 99 dB with llama.cpp's tanh GELU in place of the
/// model's exact one. With the Q8_0 file they agree to 38 dB: llama.cpp
/// rounds the rows to 8 bits for its maps. Fish S2 Pro's agree to 52 dB with
/// its BF16 file.
///
/// Kokoro reads tokens with its rows: a file of codes comes before the
/// rows, which are the voice's style and then the text model's states, as
/// `gen wav` takes them. `REF_SEED` and `REF_SPEED` are those `gen` had. So
/// does tiny-voca, with the two rows of its voice in the style's place.
///
/// Chatterbox's synthesizer reads speech tokens, a text file of numbers in
/// the place of the rows, in the file's first voice, with the noise of
/// `REF_SEED` (42 by default). llama.cpp cuts the last 8 samples of its
/// wave, so the samples they share are compared. Given the mmproj file in
/// floats, `standard.patch` and `REF_FLASH=0`, they agree to 94 dB: flash
/// attention rounds the keys and values to 16 bits, which leaves 50 dB.
#[test]
#[ignore = "needs an mmproj file and reference files, see above"]
fn synth_waves_match_the_reference() {
    use smallm::media::Projector;
    use smallm::media::synth::{Mt19937, Synth};
    let Ok(spec) = std::env::var("SMALLM_COMPARE_SYNTH") else {
        eprintln!("set SMALLM_COMPARE_SYNTH to \"mmproj rows reference [out]\"");
        return;
    };
    let mut paths: Vec<&str> = spec.split_whitespace().collect();
    let Some(projector) = paths.first() else {
        panic!("SMALLM_COMPARE_SYNTH needs three paths: mmproj, rows, reference wave");
    };
    let projector = Projector::open(projector).expect("the mmproj file loads");
    let synth = Synth::bind(&projector).expect("the synthesizer binds");
    // Kokoro's codes come before its rows, and tiny-voca's.
    let codes = match synth {
        Synth::Kokoro(_) | Synth::TinyVoca(_) if paths.len() > 2 => Some(numbers(paths.remove(1))),
        _ => None,
    };
    let [_, rows, reference, ref out @ ..] = paths[..] else {
        panic!("SMALLM_COMPARE_SYNTH needs three paths: mmproj, rows, reference wave");
    };
    let start = std::time::Instant::now();
    let mut wave = match &synth {
        Synth::Soprano(vocos) => vocos.wave(&projector, &floats(rows)).expect("a wave"),
        Synth::Qwen3Tts(synth) => decode_codes(&projector, synth.codec(), rows),
        Synth::FishS2(synth) => decode_codes(&projector, synth.codec(), rows),
        Synth::Drama3(synth) => decode_codes(&projector, synth.codec(), rows),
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
        Synth::PocketTts(pocket) => {
            let mut state = pocket.start();
            pocket
                .wave(&projector, &mut state, &floats(rows))
                .expect("a wave")
        }
        Synth::Moshi(moshi) => {
            let mut state = moshi.start();
            moshi
                .wave(&projector, &mut state, &numbers(rows))
                .expect("a wave")
        }
        Synth::Zonos3(zonos3) => zonos3.wave(&projector, &numbers(rows)).expect("a wave"),
        Synth::Reverb(reverb) => reverb.wave(&projector, &numbers(rows)).expect("a wave"),
        Synth::VoxCpm2(voxcpm2) => voxcpm2.wave(&projector, &floats(rows)).expect("a wave"),
        // From the latents, which `gen speak` writes. llama.cpp cuts them
        // into parts that overlap, and SmaLLM decodes them as a whole.
        Synth::Yue2(yue2) => yue2.wave(&projector, &floats(rows)).expect("a wave"),
        // From the conditions of the frames of one window. The noise starts
        // with the seed, as nothing was drawn before it.
        Synth::Music3(music3) => {
            use smallm::media::synth::music3::{Music3Song, STEPS};
            let steps = std::env::var("REF_STEPS").map_or(STEPS, |v| v.parse().expect("steps"));
            let mut song = Music3Song::new(ref_seed() as u32);
            let rows = floats(rows);
            let wave = music3.window(&projector, &rows, &mut song, steps, true, &mut |_| true);
            wave.expect("a window").expect("a wave")
        }
        Synth::Kokoro(kokoro) => {
            use smallm::media::synth::{Mt19937, kokoro::STYLE};
            let codes = codes.expect("Kokoro reads codes with its rows");
            let rows = floats(rows);
            let (style, states) = rows.split_at(2 * STYLE);
            let speed = std::env::var("REF_SPEED").map_or(1.0, |v| v.parse().expect("a speed"));
            let mut rng = Mt19937::new(ref_seed() as u32);
            let wave = kokoro.wave(&projector, &codes, style, states, speed, &mut rng);
            wave.expect("a wave")
        }
        Synth::TinyVoca(synth) => {
            let codes = codes.expect("tiny-voca reads codes with its rows");
            // The stress is in the states already.
            let tokens: Vec<(u32, u8)> = codes.iter().map(|&code| (code, 0)).collect();
            let rows = floats(rows);
            let (voice, states) = rows.split_at(2 * synth.inputs());
            let speed = std::env::var("REF_SPEED").map_or(1.0, |v| v.parse().expect("a speed"));
            let mut rng = Mt19937::new(ref_seed() as u32);
            let frames = synth.frames(&projector, &tokens, states, speed);
            let wave = synth.wave(&projector, &tokens, states, &frames, voice, &mut rng);
            wave.expect("a wave")
        }
        Synth::Chatterbox(synth) => {
            let voice = &synth.voices()[0].reference;
            let mut rng = Mt19937::new(ref_seed() as u32);
            let wave = synth.wave(&projector, &numbers(rows), voice, &mut rng);
            wave.expect("a wave")
        }
    };
    let took = start.elapsed();
    if let [out] = out {
        let bytes: Vec<u8> = wave.iter().flat_map(|value| value.to_le_bytes()).collect();
        std::fs::write(out, bytes).expect("the wave is written");
    }
    let reference = floats(reference);
    if matches!(synth, Synth::Chatterbox(_)) && wave.len() == reference.len() + 8 {
        wave.truncate(reference.len());
    }
    assert_eq!(wave.len(), reference.len(), "as many samples");
    let agreement = decibels(&wave, &reference);
    println!(
        "{} samples of {} at {} Hz in {:.3} s on {} threads: the waves agree to {agreement:.1} dB, \
         their spectra to {:.1} dB",
        wave.len(),
        synth.kind(),
        synth.rate(),
        took.as_secs_f64(),
        projector.pool().threads(),
        spectral_decibels(&wave, &reference),
    );
    assert!(agreement > 30.0, "the waves differ");
}

/// The wave of the frames of codes in the text file at `path`, which the
/// decoder `codec` decodes from the first frame on.
fn decode_codes(
    projector: &smallm::media::Projector,
    codec: &smallm::media::synth::Dac,
    path: &str,
) -> Vec<f32> {
    let text = std::fs::read_to_string(path).expect("a file of codes");
    let codes: Vec<u32> = text
        .split_whitespace()
        .map(|code| code.parse().expect("a code"))
        .collect();
    codec
        .decode(projector, &mut codec.state(), &codes)
        .expect("a wave")
}

/// Compares Chatterbox's synthesizer with llama.cpp's, a stage at a time,
/// from what `tools/reference/gen.c` writes of one `GEN_WAV` step in the
/// file's default voice, with the tensors it dumps:
///
/// ```sh
/// REF_DUMP=dump REF_DUMP_NAMES=flow_mu,out_mel \
///     gen wav model.gguf mmproj-f32.gguf codes.txt wave.f32
/// SMALLM_COMPARE_CHATTERBOX="mmproj.gguf codes.txt dump wave.f32" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// `codes.txt` holds speech tokens, as Chatterbox's talker writes them and
/// its loop gives them, three of silence at the end. llama.cpp computes in
/// floats from a copy of the mmproj file in floats (`to_f32.py`), with
/// `standard.patch`, whose convolutions keep their inputs in floats.
/// `REF_SEED` must be the seed `gen` had (42 by default). A fifth path is a
/// recording whose voice to speak in, for what `gen speak` dumps with
/// `REF_SPEAKER`, whose last line has the codes.
///
/// It compares the vocoder alone, from llama.cpp's mel frames and the
/// noise after the flow's, then the encoder's `mu`, the flow's mel frames
/// from it, and the whole wave, and prints how far apart each is.
#[test]
#[ignore = "needs an mmproj file and reference files, see above"]
fn chatterbox_matches_the_reference() {
    use smallm::media::Projector;
    use smallm::media::synth::{ChatterVoice, Mt19937, Normal, Synth};
    let Ok(spec) = std::env::var("SMALLM_COMPARE_CHATTERBOX") else {
        eprintln!("set SMALLM_COMPARE_CHATTERBOX to \"mmproj codes dump wave\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [projector, codes, dump, reference, ref clip @ ..] = paths[..] else {
        panic!("SMALLM_COMPARE_CHATTERBOX needs four paths: mmproj, codes, dump, wave");
    };
    let seed = ref_seed() as u32;
    // On SMALLM_THREADS threads, or one per core.
    let threads = std::env::var("SMALLM_THREADS").map_or(0, |n| n.parse().expect("a number"));
    let file = smallm::gguf::Gguf::open(projector).expect("the mmproj file opens");
    let projector = Projector::from_gguf(file, threads).expect("the mmproj file loads");
    let Synth::Chatterbox(synth) = Synth::bind(&projector).expect("the synthesizer binds") else {
        panic!("not Chatterbox's synthesizer");
    };
    let codes = numbers(codes);
    let spoken_to = match clip {
        [] => synth.voices()[0].reference.clone(),
        [clip, ..] => {
            let sound = smallm::audio::wav::read(&std::fs::read(clip).expect("a clip"));
            let cloner = ChatterVoice::bind(&projector).expect("a speaker encoder");
            let (_, reference) = cloner
                .read(&projector, &sound.expect("a WAV file"))
                .expect("a voice");
            println!(
                "x-vector: cosine {:.7}",
                cosine(&reference.xvector, &floats(&format!("{dump}/out_xvec.f32")))
            );
            reference
        }
    };
    let reference = floats(reference);
    let theirs_mu = floats(&format!("{dump}/flow_mu.f32"));
    let theirs_mel = floats(&format!("{dump}/out_mel.f32"));
    let relative = |ours: &[f32], theirs: &[f32]| {
        let scale = theirs
            .iter()
            .fold(1e-9f64, |m, v| m.max(f64::from(*v).abs()));
        let error = ours.iter().zip(theirs).fold(0.0f64, |m, (a, b)| {
            m.max((f64::from(*a) - f64::from(*b)).abs())
        });
        error / scale
    };
    // The generator as the vocoder finds it: after the flow's noise.
    let after_flow = || {
        let mut rng = Mt19937::new(seed);
        let mut normal = Normal::new(0.0, 1.0);
        (0..theirs_mu.len()).for_each(|_| {
            normal.sample(&mut rng);
        });
        rng
    };
    let start = std::time::Instant::now();
    let wave = synth.vocode(&projector, &theirs_mel, &mut after_flow());
    println!(
        "vocoder: {} samples in {:.3} s, {} in llama.cpp's: the waves agree to {:.1} dB",
        wave.len(),
        start.elapsed().as_secs_f64(),
        reference.len(),
        decibels(&wave, &reference)
    );
    let start = std::time::Instant::now();
    let tokens: Vec<u32> = spoken_to.tokens.iter().chain(&codes).copied().collect();
    let mu = synth.encode(&projector, &tokens);
    println!(
        "encoder: {} rows of mu in {:.3} s, {:.2e} of the largest apart, cosine {:.8}",
        mu.len() / 80,
        start.elapsed().as_secs_f64(),
        relative(&mu, &theirs_mu),
        cosine(&mu, &theirs_mu)
    );
    let start = std::time::Instant::now();
    let mel = synth
        .mel(&projector, &codes, &spoken_to, &mut Mt19937::new(seed))
        .expect("mel frames");
    println!(
        "flow: {} mel frames in {:.3} s, {:.2e} of the largest apart, cosine {:.8}",
        mel.len() / 80,
        start.elapsed().as_secs_f64(),
        relative(&mel, &theirs_mel),
        cosine(&mel, &theirs_mel)
    );
    let start = std::time::Instant::now();
    let whole = synth
        .wave(&projector, &codes, &spoken_to, &mut Mt19937::new(seed))
        .expect("a wave");
    let agreement = decibels(&whole, &reference);
    println!(
        "all: {:.2} s of speech in {:.3} s on {} threads, the waves agree to {agreement:.1} dB, \
         their spectra to {:.1} dB",
        whole.len() as f64 / f64::from(synth.rate()),
        start.elapsed().as_secs_f64(),
        projector.pool().threads(),
        spectral_decibels(&whole, &reference),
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

/// Compares the codes that Drama 3's codebook tower picks with those of
/// llama.cpp's, from `tools/reference/gen.c`, each the most likely one:
///
/// ```sh
/// REF_TOP_K=1 gen speak model.gguf mmproj.gguf text.txt wave.f32 steps.f32 > printed.txt
/// SMALLM_COMPARE_TOWER="mmproj.gguf printed.txt steps.f32" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// The tower runs here on the steps that llama.cpp's ran on, from the same
/// hidden states, those of the prompt's rows too, so the towers alone are
/// compared. A frame whose codes differ is read again with llama.cpp's codes
/// before the next one, which hears of them.
#[test]
#[ignore = "needs an mmproj file and reference files, see above"]
fn tower_codes_match_the_reference() {
    use smallm::media::Projector;
    use smallm::media::synth::{CodeSampling, Synth};
    let Ok(spec) = std::env::var("SMALLM_COMPARE_TOWER") else {
        eprintln!("set SMALLM_COMPARE_TOWER to \"mmproj printed steps\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [projector, printed, steps] = paths[..] else {
        panic!("SMALLM_COMPARE_TOWER needs three paths: mmproj, printed lines, steps");
    };
    let projector = Projector::open(projector).expect("the mmproj file loads");
    let Synth::Drama3(tower) = Synth::bind(&projector).expect("the synthesizer binds") else {
        panic!("this file has no tower that runs on every row");
    };
    let (width, groups) = (tower.width(), tower.codec().groups());
    let floats = floats(steps);
    let mut rows = floats.chunks_exact(width);
    let printed = std::fs::read_to_string(printed).expect("what gen printed");
    let mut state = tower.state();
    let (mut frames, mut codes_of_all, mut same) = (0, 0, 0);
    let (mut least, mut prompt, mut took) = (1.0f64, 0, 0.0);
    for line in printed.lines().filter_map(|l| l.strip_prefix("tower ")) {
        let numbers: Vec<i64> = line
            .split(' ')
            .map(|word| word.parse().expect("a number"))
            .collect();
        // A frame, unless it starts with -1, which stands for a text row.
        let frame = |codes: &[i64]| -> Option<Vec<u32>> {
            let codes = codes.iter().map(|&code| u32::try_from(code).ok());
            codes.collect()
        };
        let read = &numbers[2..2 + numbers[1] as usize];
        let hidden = rows.next().expect("a state for every step");
        let current = read.get(..groups).and_then(frame);
        if numbers[0] < 0 || read.len() > groups {
            let next = read.get(groups..2 * groups).and_then(frame);
            let around = [current.as_deref(), next.as_deref()];
            tower
                .read(&projector, &mut state, hidden, &around)
                .expect("a row of the prompt");
            prompt += 1;
            if numbers[0] >= 0 {
                // What a known frame's row is, which nothing reads here.
                rows.next().expect("a row after a frame");
            }
            continue;
        }
        let before = state.clone();
        let start = std::time::Instant::now();
        let ours = tower
            .frame(
                &projector,
                &mut state,
                hidden,
                current.as_deref(),
                numbers[0] as u32,
                &CodeSampling::GREEDY,
                &mut || 0.0,
            )
            .expect("a frame");
        took += start.elapsed().as_secs_f64();
        let theirs = frame(&numbers[3 + read.len()..]).expect("the codes it picked");
        let matching = ours.codes.iter().zip(&theirs).filter(|(a, b)| a == b);
        same += matching.count();
        codes_of_all += groups;
        frames += 1;
        let row = rows.next().expect("a row after a frame");
        if ours.codes == theirs {
            least = least.min(cosine(&ours.row, row));
        } else {
            println!("frame {frames}: {:?}, the reference {theirs:?}", ours.codes);
            state = before;
            let around = [current.as_deref(), Some(&theirs[..])];
            tower
                .read(&projector, &mut state, hidden, &around)
                .expect("a row that is known now");
        }
    }
    println!(
        "{same} of {codes_of_all} codes of {frames} frames after {prompt} rows are the same, the \
         rows of the same frames agree to a cosine of {least:.7}, {:.2} ms a frame",
        1e3 * took / f64::from(frames.max(1))
    );
    assert!(same * 100 >= codes_of_all * 97, "the codes differ");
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
/// Who speaks is what `gen` was told: `REF_SPEAKER` names a recording of a
/// voice to clone, `REF_SPEAKER_TEXT` has the words of it, `REF_VOICE` names a
/// voice of the file, `REF_SPEED` the pace, and `REF_LANG` the language.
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
/// Pocket TTS writes no tokens either, and is held to the number of frames.
///
/// ZONOS3 writes no tokens either: its frames are held to the `row` lines
/// `gen` printed, after the rows of silence, drawn its own way.
/// `REF_TEMP` sets the temperature for both (0 by default). Its frames
/// part early too: with ZONOS3-Mini in Q8_0, whose states agree to a
/// cosine of 0.9995 (`zonos3_states_match_the_reference`), the first 5 rows
/// are the same when the most likely codes are taken, and the first 2 at
/// 0.75. So the first row is held, which shows the prompt is the same, and
/// the length of the speech.
///
/// Kokoro reads phonemes, which its "tts" template writes. Give `gen` the
/// phonemes that `tools/reference/prompt.cpp` writes of the text, and this
/// test the text itself. It writes no tokens, so only the waves compare.
/// `SMALLM_SYNTH_INPUT` may name two files for what the synthesizer read,
/// the codes and the rows of a text of one piece, for `gen wav` and
/// [`synth_waves_match_the_reference`]. All of this goes for tiny-voca too,
/// whose sentences share the noise of one seed.
///
/// Reverb decides the codes of a speech in passes over all of its frames, with
/// noise of the seed, and `REF_STEPS` sets how many. The codes here are held to
/// those that `gen`'s `wav` lines decode. A code that is nearly a tie goes either
/// way, and the passes after it see it: with both files in floats and `gen` of
/// the patched build, most texts give the same codes.
///
/// `REF_PENALTY` is what `gen` had: Chatterbox's talker repeats itself
/// without its penalty of 1.2. `SMALLM_THREADS` sets the threads, one per
/// core by default.
#[test]
#[ignore = "needs a model, its mmproj file and reference files, see above"]
fn speech_matches_the_reference() {
    use smallm::media::Projector;
    use smallm::speech::Voice;
    let Ok(spec) = std::env::var("SMALLM_COMPARE_SPEECH") else {
        eprintln!("set SMALLM_COMPARE_SPEECH to \"model mmproj text printed reference [out]\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [model, projector, text, printed, reference, ref out @ ..] = paths[..] else {
        panic!("SMALLM_COMPARE_SPEECH needs five paths: model, mmproj, text, printed, reference");
    };
    let threads = std::env::var("SMALLM_THREADS").map_or(0, |n| n.parse().expect("a number"));
    let penalty = std::env::var("REF_PENALTY").map_or(1.0, |p| p.parse().expect("a penalty"));
    let seed = ref_seed();
    let model = Arc::new(Model::load(model).expect("model loads"));
    let file = smallm::gguf::Gguf::open(projector).expect("the mmproj file opens");
    let projector = Arc::new(Projector::from_gguf(file, threads).expect("the mmproj file loads"));
    let mut voice = Voice::new(Arc::clone(&model), projector).expect("the voice binds");
    let given = |name: &str| std::env::var(name).ok();
    if let Some(path) = given("REF_SPEAKER") {
        let bytes = std::fs::read(&path).expect("the recording of the voice");
        let sound = smallm::audio::wav::read_named(&bytes, &path).expect("a sound");
        let said = given("REF_SPEAKER_TEXT").unwrap_or_default();
        voice
            .clone_voice_saying(&sound, &said)
            .expect("the voice is read");
    }
    if let Some(name) = given("REF_VOICE") {
        voice.set_voice(&name).expect("a voice of the file");
    }
    if let Some(speed) = given("REF_SPEED") {
        let speed = speed.parse().expect("a speed");
        voice.set_speed(speed).expect("the speed is set");
    }
    if let Some(language) = given("REF_LANG") {
        voice.set_language(&language).expect("a language");
    }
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
    if voice.needs_session() {
        let ids = model.tokenizer().encode_parts(&[(text, false)], false);
        assert_eq!(ids, line("text "), "the ids of the text");
    }

    let mut options = voice.options();
    options.steps = given("REF_STEPS").map_or(0, |steps| steps.parse().expect("the steps"));
    options.sampler = match voice.kind() {
        // Its own settings, at llama.cpp's temperature and seed.
        "zonos3_gen" => smallm::SamplerConfig {
            temperature: ref_temp(),
            seed,
            ..options.sampler
        },
        "reverb_gen" => smallm::SamplerConfig {
            seed,
            ..options.sampler
        },
        _ => smallm::SamplerConfig {
            temperature: 0.0,
            repeat_penalty: penalty,
            repeat_last_n: usize::MAX,
            seed,
            ..Default::default()
        },
    };
    let config = SessionConfig {
        n_ctx: 2048,
        cache: CacheType::F16,
        threads,
        batch_threads: threads,
        ..Default::default()
    };
    let start = std::time::Instant::now();
    let spoken = match voice.needs_session() {
        true => {
            let mut session = Session::new(Arc::clone(&model), config).expect("a session");
            voice.speak(&mut session, text, &options, |_| true)
        }
        false => voice.say(text, &options, |_| true),
    };
    let spoken = spoken.expect("speech");
    let took = start.elapsed();
    if let Ok(paths) = std::env::var("SMALLM_SYNTH_INPUT") {
        write_synth_input(&model, &voice, &spoken, &paths);
    }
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
    if voice.kind() == "voxcpm2_gen" {
        // VoxCPM2 writes no tokens, and `gen` prints one of no meaning for
        // each of its patches.
        let theirs = line("tokens ").len();
        let made = spoken.written.generated_tokens;
        println!("{made} patches here, {theirs} in llama.cpp's");
        assert_eq!(made, theirs, "as many patches");
        assert!(spectra > 10.0, "the same patches sound different");
        return;
    }
    if voice.kind() == "reverb_gen" {
        // `gen` prints the frames of a part of the text for every pass, the
        // main ones and two more. At the end it prints the tiles of each part
        // that it decodes: 64 frames, with 16 more on each side where the part
        // has them.
        const CODEBOOKS: usize = 8;
        let lines = |start: &'static str| {
            let lines = printed
                .lines()
                .filter_map(move |line| line.strip_prefix(start));
            lines.map(|line| {
                let codes = line.split_whitespace();
                codes
                    .map(|code| code.parse().unwrap())
                    .collect::<Vec<u32>>()
            })
        };
        let passes = 2 + if options.steps == 0 { 8 } else { options.steps };
        let (mut theirs, mut tiles) = (Vec::new(), lines("wav "));
        for part in lines("row ").step_by(passes) {
            for at in (0..part.len() / CODEBOOKS).step_by(64) {
                let tile = tiles.next().expect("as many tiles as the parts have");
                let codes = tile.iter().skip(at.min(16) * CODEBOOKS);
                theirs.extend(codes.take(64 * CODEBOOKS));
            }
        }
        assert_eq!(ours.len(), theirs.len(), "the codes of as many frames");
        let same = |codebooks: std::ops::Range<usize>| {
            let pairs = ours.iter().zip(&theirs).enumerate();
            let of = pairs.filter(|(at, _)| codebooks.contains(&(at % CODEBOOKS)));
            let (same, all) = of.fold((0, 0), |(same, all), (_, (a, b))| {
                (same + usize::from(a == b), all + 1)
            });
            same as f64 / f64::from(all.max(1))
        };
        println!(
            "of {} frames {:.1}% of the codes of the first two codebooks are the same, {:.1}% \
             of the next two and {:.1}% of the last four",
            ours.len() / CODEBOOKS,
            100.0 * same(0..2),
            100.0 * same(2..4),
            100.0 * same(4..8)
        );
        let differs = |&at: &usize| ours[at] != theirs[at];
        let places: Vec<usize> = (0..ours.len()).filter(differs).collect();
        if let Some(first) = places.first() {
            println!(
                "{} codes differ, the first in frame {}, codebook {}",
                places.len(),
                first / CODEBOOKS,
                first % CODEBOOKS
            );
        }
        if *ours == theirs {
            assert!(spectra > 30.0, "the same codes sound different");
        }
        return;
    }
    if !voice.needs_session() {
        // Kokoro and tiny-voca write no tokens. Where every phoneme lasts
        // as long in both, the waves are as long.
        let (ours, theirs) = (spoken.samples.len(), reference.len());
        println!("{ours} samples here, {theirs} in llama.cpp's");
        assert!(
            ours * 10 >= theirs * 9 && ours * 9 <= theirs * 10,
            "the speech is of another length"
        );
        if ours == theirs {
            assert!(spectra > 10.0, "the same phonemes sound different");
        }
        return;
    }
    let theirs = line("tokens ");
    if voice.kind() == "pockettts_gen" {
        // A token printed for each frame, and one for the step that ended
        // the speech: as many frames, give or take a tenth.
        let (frames, theirs) = (
            spoken.written.generated_tokens,
            theirs.len().saturating_sub(1),
        );
        println!("{frames} frames here, {theirs} in llama.cpp's");
        assert!(
            frames.abs_diff(theirs) * 10 <= theirs.max(10),
            "the frames differ"
        );
        return;
    }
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

/// Sings a song with YuE2 or MiniMax Music 3 and compares it with
/// llama.cpp's, which `gen speak` writes:
///
/// ```sh
/// REF_SEED=5 REF_TEMP=1 REF_FRAMES=50 REF_FLASH=0 gen speak yue2.gguf \
///     mmproj.gguf prompt.txt song.f32 latents.f32 > printed.txt
/// SMALLM_COMPARE_SONG="yue2.gguf mmproj.gguf text.txt printed.txt song.f32" \
///     REF_SEED=5 REF_TEMP=1 REF_VOICE=off \
///     cargo test --release --test compare songs -- --ignored --nocapture
/// ```
///
/// `text.txt` has the style and the words, and `prompt.txt` what
/// `prompt.cpp` makes of them in the voice of `REF_VOICE`, which is YuE2's
/// alone. `REF_STEPS` gives both the steps of their flows. The song here
/// gets as many codes as llama.cpp's. Both draw with the numbers of one
/// generator and the noise of one seed. A sixth path is where to write the
/// wave.
#[test]
#[ignore = "needs a model, its mmproj file and reference files, see above"]
fn songs_match_the_reference() {
    use smallm::media::Projector;
    use smallm::speech::Voice;
    let Ok(spec) = std::env::var("SMALLM_COMPARE_SONG") else {
        eprintln!("set SMALLM_COMPARE_SONG to \"model mmproj text printed reference [out]\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [model, projector, text, printed, reference, ref out @ ..] = paths[..] else {
        panic!("SMALLM_COMPARE_SONG needs five paths: model, mmproj, text, printed, reference");
    };
    let threads = std::env::var("SMALLM_THREADS").map_or(0, |n| n.parse().expect("a number"));
    let model = Arc::new(Model::load(model).expect("model loads"));
    let file = smallm::gguf::Gguf::open(projector).expect("the mmproj file opens");
    let projector = Arc::new(Projector::from_gguf(file, threads).expect("the mmproj file loads"));
    let mut voice = Voice::new(Arc::clone(&model), projector).expect("the voice binds");
    if let Ok(name) = std::env::var("REF_VOICE") {
        voice.set_voice(&name).expect("a voice");
    }
    let text = std::fs::read_to_string(text).expect("a text");
    let printed = std::fs::read_to_string(printed).expect("what gen printed");
    let split = |line: &str| -> Vec<u32> {
        let words = line.split_whitespace();
        words.map(|word| word.parse().unwrap()).collect()
    };
    let mut options = voice.options();
    let mut score = Vec::new();
    let theirs: Vec<u32> = if voice.kind() == "minimax_music3_gen" {
        // A line for each frame, the first of which is not sung.
        let lines = printed.lines();
        let frames = lines.filter_map(|line| line.strip_prefix("frame "));
        let frames: Vec<Vec<u32>> = frames.skip(1).map(split).collect();
        options.max_tokens = frames.len();
        frames.concat()
    } else {
        let mut lines = printed.lines();
        let line = lines.find_map(|line| line.strip_prefix("tokens "));
        let tokens = split(line.expect("gen printed no tokens"));
        // The codes come after the score, if the model wrote one.
        let find = |name: &[u8]| model.tokenizer().find(name).expect("a token of YuE2");
        let start = tokens
            .iter()
            .position(|&token| token == find(b"<|music_start|>"));
        score.extend_from_slice(&tokens[..start.map_or(0, |at| at - 1)]);
        let first = find(b"<|codec_0|>");
        let codes = &tokens[start.map_or(0, |at| at + 1)..];
        options.max_tokens = codes.len();
        codes.iter().map(|token| token - first).collect()
    };
    options.steps = std::env::var("REF_STEPS").map_or(0, |n| n.parse().expect("steps"));
    options.sampler.temperature = ref_temp();
    options.sampler.seed = ref_seed();
    let config = SessionConfig {
        n_ctx: voice.context(),
        cache: CacheType::F16,
        threads,
        batch_threads: threads,
        ..Default::default()
    };
    let mut session = Session::new(Arc::clone(&model), config).expect("a session");
    let song = voice.speak(&mut session, text.trim_end(), &options, |_| true);
    let song = song.expect("a song");
    if let [out] = out {
        let bytes = song.samples.iter().flat_map(|value| value.to_le_bytes());
        std::fs::write(out, bytes.collect::<Vec<u8>>()).expect("the wave is written");
    }
    let score = (!score.is_empty()).then(|| model.tokenizer().decode(&score, false));
    if song.score != score {
        println!("the scores differ:\n{:?}\n{score:?}", song.score);
    }
    let ours = &song.written.codes;
    let same = ours.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
    let reference = floats(reference);
    println!(
        "{} codes here, {} in llama.cpp's, the same for the first {same}; {:.2} s of song in \
         {:.2} s and {:.2} s: the waves agree to {:.1} dB, their spectra to {:.1} dB",
        ours.len(),
        theirs.len(),
        song.seconds(),
        song.written.generate_time.as_secs_f64(),
        song.wave_time.as_secs_f64(),
        decibels(&song.samples, &reference),
        spectral_decibels(&song.samples, &reference),
    );
    assert_eq!(song.score, score, "the score");
    assert_eq!(ours, &theirs, "the codes");
    assert_eq!(song.samples.len(), reference.len(), "as many samples");
    assert!(decibels(&song.samples, &reference) > 40.0, "the song");
}

/// Compares the frames of MiniMax Music 3's decoder of codes with those of
/// llama.cpp, from the hidden states of llama.cpp's own loop, which `gen
/// speak` writes with the condition that each frame gives:
///
/// ```sh
/// REF_SEED=5 REF_FRAMES=12 REF_STEPS=1 REF_FLASH=0 gen speak music3.gguf \
///     mmproj.gguf prompt.txt song.f32 states.f32 > printed.txt
/// SMALLM_COMPARE_FRAMES="mmproj.gguf states.f32 printed.txt" REF_SEED=5 \
///     cargo test --release --test compare frames -- --ignored --nocapture
/// ```
///
/// `REF_TEMP` is that of both. The frames of the first window alone are drawn
/// with nothing between them, up to 200 of them.
#[test]
#[ignore = "needs an mmproj file and reference files, see above"]
fn music3_frames_match_the_reference() {
    use smallm::media::Projector;
    use smallm::media::synth::music3::{GUIDANCE, Music3, Music3Song};
    use smallm::media::synth::{CodeSampling, Nucleus};
    let Ok(spec) = std::env::var("SMALLM_COMPARE_FRAMES") else {
        eprintln!("set SMALLM_COMPARE_FRAMES to \"mmproj states printed\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [projector, states, printed] = paths[..] else {
        panic!("SMALLM_COMPARE_FRAMES needs three paths: mmproj, states, printed");
    };
    let projector = Projector::open(projector).expect("the mmproj file loads");
    let music3 = Music3::bind(&projector).expect("the synthesizer binds");
    let printed = std::fs::read_to_string(printed).expect("what gen printed");
    let lines = printed.lines();
    let frames = lines.filter_map(|line| line.strip_prefix("frame "));
    let sampling = CodeSampling {
        temperature: ref_temp(),
        top_k: 50,
        top_p: 1.0,
        nucleus: Nucleus::Tempered,
    };
    let mut song = Music3Song::new(ref_seed() as u32);
    let (states, width) = (floats(states), music3.width());
    let (mut same, mut all, mut worst) = (0, 0, f64::INFINITY);
    for (frame, rows) in frames.zip(states.chunks_exact(3 * width)) {
        let codes: Vec<u32> = frame
            .split_whitespace()
            .map(|n| n.parse().unwrap())
            .collect();
        let (hidden, condition) = rows.split_at(2 * width);
        let how = (&sampling, GUIDANCE);
        let ours = music3.frame(&projector, hidden, codes[0], how, &mut song);
        let ours = ours.expect("a frame");
        all += 1;
        if ours.codes == codes {
            same += 1;
            worst = worst.min(decibels(&ours.condition, condition));
        } else {
            println!("{:?} here, {codes:?} in llama.cpp's", ours.codes);
        }
    }
    println!("{same} of {all} frames are the same, their conditions to {worst:.1} dB");
    assert!(all > 0 && same * 10 >= all * 9, "the frames differ");
}

/// Compares what a model that listens as it speaks (Moshi) answers to a
/// recording with what llama.cpp's loop answers, from `tools/reference/gen.c`,
/// each text token and code the most likely one:
///
/// ```sh
/// gen listen model.gguf mmproj.gguf heard.f32 reference.f32 > printed.txt
/// SMALLM_COMPARE_LISTEN="model.gguf mmproj.gguf heard.f32 printed.txt reference.f32" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// `heard.f32` holds raw 32-bit samples at 24 kHz. It prints where the text
/// tokens part, if they do, and how far apart the waves and their spectra
/// are. A sixth path is where to write this engine's wave.
#[test]
#[ignore = "needs a model, its mmproj file and reference files, see above"]
fn listening_matches_the_reference() {
    use smallm::audio::wav::Sound;
    use smallm::media::Projector;
    use smallm::speech::Listener;
    let Ok(spec) = std::env::var("SMALLM_COMPARE_LISTEN") else {
        eprintln!("set SMALLM_COMPARE_LISTEN to \"model mmproj heard printed reference [out]\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [model, projector, heard, printed, reference, ref out @ ..] = paths[..] else {
        panic!("SMALLM_COMPARE_LISTEN needs five paths: model, mmproj, heard, printed, reference");
    };
    let model = Arc::new(Model::load(model).expect("model loads"));
    let projector = Arc::new(Projector::open(projector).expect("the mmproj file loads"));
    let listener = Listener::new(Arc::clone(&model), projector).expect("the listener binds");
    let sound = Sound {
        samples: floats(heard),
        rate: 24_000,
    };
    let printed = std::fs::read_to_string(printed).expect("what gen printed");
    let theirs: Vec<u32> = printed
        .lines()
        .find_map(|line| line.strip_prefix("tokens "))
        .expect("gen printed the tokens")
        .split_whitespace()
        .map(|word| word.parse().unwrap())
        .collect();
    let mut options = listener.options();
    options.sampler = smallm::SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    };
    let config = SessionConfig {
        n_ctx: 2048,
        cache: CacheType::F16,
        ..Default::default()
    };
    let mut session = Session::new(Arc::clone(&model), config).expect("a session");
    let start = std::time::Instant::now();
    // As a stream, which llama.cpp's loop takes a recording for.
    let mut exchange = listener.listen(&mut session, &options).expect("a stream");
    let (mut text, mut samples) = (Vec::new(), Vec::new());
    let mut heard = sound.samples;
    let frame = (0.08 * f64::from(Listener::RATE)) as usize;
    heard.resize(heard.len().div_ceil(frame) * frame, 0.0);
    listener
        .hear(&mut session, &mut exchange, &heard, |said| {
            text.push(said.token);
            samples.extend_from_slice(said.samples);
            true
        })
        .expect("an answer");
    let took = start.elapsed();
    let same = text.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
    println!(
        "{} text tokens here, {} in llama.cpp's, the same for the first {same}",
        text.len(),
        theirs.len()
    );
    if let [out] = out {
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out, bytes).expect("the wave is written");
    }
    let reference = floats(reference);
    println!(
        "{:.2} s of speech in {:.2} s: over {} samples the waves agree to {:.1} dB, their spectra \
         to {:.1} dB",
        samples.len() as f64 / f64::from(Listener::RATE),
        took.as_secs_f64(),
        samples.len().min(reference.len()),
        decibels(&samples, &reference),
        spectral_decibels(&samples, &reference),
    );
    assert_eq!(text.len(), theirs.len(), "a token a frame");
    assert_eq!(samples.len(), reference.len(), "as many samples");
    assert!(same * 10 >= theirs.len() * 9, "the tokens part early");
}

/// Compares the answer of a model that writes and speaks in turns (LFM3-Omni)
/// with llama.cpp's, from `tools/reference/gen.c`, each text token the most
/// likely one:
///
/// ```sh
/// REF_TEMP=-1 gen reply model.gguf mmproj.gguf prompt.txt mixed reference.f32 > printed.txt
/// SMALLM_COMPARE_REPLY="model.gguf mmproj.gguf prompt.txt mixed printed.txt reference.f32" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// `prompt.txt` holds the whole prompt, control tokens and all, and the fourth
/// word is what `gen` was given: auto, text or mixed. The codes of the
/// speech are drawn at the temperature of the file, which a `REF_TEMP` below
/// zero has `gen` do too, from the seed in `REF_SEED`. A draw goes the other way
/// where two engines round differently, and the rest of the answer with it. A
/// seventh word names the hidden states that `gen` wrote: llama.cpp's own
/// answer is read here then, the state after each part of it compared, and the
/// codes drawn from llama.cpp's states.
#[test]
#[ignore = "needs a model, its mmproj file and reference files, see above"]
fn replies_match_the_reference() {
    use smallm::generate::Options;
    use smallm::media::synth::{DepthDecoder, Frame, Mt19937, shuffle, uniform_f64};
    use smallm::media::{Piece, Projector};
    use smallm::model::{Input, Prompt, hash_bytes};
    use smallm::speech::{Form, Voice};
    let Ok(spec) = std::env::var("SMALLM_COMPARE_REPLY") else {
        eprintln!("set SMALLM_COMPARE_REPLY to \"model mmproj prompt form printed reference\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [
        model,
        projector,
        prompt,
        form,
        printed,
        reference,
        ref states @ ..,
    ] = paths[..]
    else {
        panic!("SMALLM_COMPARE_REPLY needs six words: model, mmproj, prompt, form, printed, wave");
    };
    let model = Arc::new(Model::load(model).expect("model loads"));
    let projector = Arc::new(Projector::open(projector).expect("the mmproj file loads"));
    let depth = DepthDecoder::bind(&projector).expect("LFM3's synthesizer");
    let voice = Voice::new(Arc::clone(&model), Arc::clone(&projector)).expect("the voice binds");
    let prompt = std::fs::read_to_string(prompt).expect("the prompt");
    let prompt = Prompt::from_tokens(model.tokenizer().encode(&prompt, false, true));
    let form = match form {
        "text" => Form::Text,
        "mixed" => Form::Speech,
        "auto" => Form::Any,
        other => panic!("no form is called {other}"),
    };
    // Each slot of the answer: a token, or the number that the row of a frame
    // has, which comes of its codes.
    #[derive(Debug, PartialEq, Clone, Copy)]
    enum Slot {
        Token(u32),
        Frame(u64),
    }
    let number = |codes: &[u32]| {
        let bytes: Vec<u8> = codes.iter().flat_map(|code| code.to_le_bytes()).collect();
        Slot::Frame(hash_bytes(&bytes))
    };
    let end = number(&vec![depth.end_code(); depth.codebooks()]);
    let printed = std::fs::read_to_string(printed).expect("what gen printed");
    let mut theirs: Vec<Slot> = Vec::new();
    // The codes of each frame, none for a token.
    let mut codes_of: Vec<Vec<u32>> = Vec::new();
    for line in printed.lines() {
        if let Some(token) = line.strip_prefix("token ") {
            theirs.push(Slot::Token(token.trim().parse().unwrap()));
            codes_of.push(Vec::new());
        } else if line == "frame" {
            theirs.push(end);
            codes_of.push(vec![depth.end_code(); depth.codebooks()]);
        } else if let Some(codes) = line.strip_prefix("wav ") {
            let codes: Vec<u32> = codes
                .split_whitespace()
                .map(|c| c.parse().unwrap())
                .collect();
            *theirs.last_mut().expect("a frame before its codes") = number(&codes);
            *codes_of.last_mut().expect("a frame before its codes") = codes;
        }
    }
    let options = Options {
        max_tokens: theirs.len(),
        sampler: smallm::SamplerConfig {
            temperature: 0.0,
            seed: ref_seed(),
            ..Default::default()
        },
        ..Options::default()
    };
    let config = SessionConfig {
        cache: CacheType::F16,
        ..Default::default()
    };
    let mut session = Session::new(Arc::clone(&model), config).expect("a session");
    if let [states] = states {
        let width = model.config().n_embd;
        let states = floats(states);
        let mut hidden = vec![0.0f32; width];
        let mut tokens = prompt.tokens().to_vec();
        let opening = model.tokenizer().find(b"<|mixed_start|>");
        tokens.extend(opening.filter(|_| form == Form::Speech));
        session
            .eval_hidden(Input::Tokens(&tokens), |_, row| hidden.copy_from_slice(row))
            .expect("the prompt");
        let mut rng = Mt19937::new(ref_seed() as u32);
        let (mut history, mut worst) = (Vec::new(), f64::INFINITY);
        let (mut drawn, mut all) = ([0, 0], 0);
        for ((slot, codes), state) in theirs.iter().zip(&codes_of).zip(states.chunks_exact(width)) {
            worst = worst.min(decibels(&hidden, state));
            if let Slot::Token(token) = slot {
                let keep = |_: usize, row: &[f32]| hidden.copy_from_slice(row);
                session.eval_hidden(Input::Tokens(&[*token]), keep).unwrap();
                continue;
            }
            let mut order: Vec<usize> = (0..depth.codebooks()).collect();
            shuffle(&mut rng, &mut order);
            let draws: Vec<f64> = (0..depth.codebooks())
                .map(|_| uniform_f64(&mut rng, 0.0, 1.0))
                .collect();
            for (state, drawn) in [state, &hidden].into_iter().zip(&mut drawn) {
                let mut draws = draws.iter();
                let mut uniform = || *draws.next().expect("a draw for each codebook");
                let sampling = depth.sampling();
                let frame = depth
                    .frame(&projector, state, &order, &history, &sampling, &mut uniform)
                    .expect("a frame");
                let frame = match frame {
                    Frame::Codes(codes) => codes,
                    Frame::End => vec![depth.end_code(); depth.codebooks()],
                };
                *drawn += frame.iter().zip(codes).filter(|(a, b)| a == b).count();
            }
            all += codes.len();
            if codes[0] != depth.end_code() {
                history.extend_from_slice(codes);
            }
            let row = depth.feedback(&projector, codes).expect("a row");
            let keep = |_: usize, row: &[f32]| hidden.copy_from_slice(row);
            session.eval_hidden(Input::Embeddings(&row), keep).unwrap();
        }
        println!(
            "along llama.cpp's answer the states agree to {worst:.1} dB at worst. {} of {all} codes \
             drawn from its states are the same, and {} of those drawn from the states here",
            drawn[0], drawn[1]
        );
        assert!(drawn[0] * 100 >= all * 98, "the codes differ");
        session.clear();
    }
    let mut samples = Vec::new();
    let start = std::time::Instant::now();
    let reply = voice
        .reply(&mut session, &prompt, form, &options, |piece| {
            samples.extend_from_slice(piece.samples);
            true
        })
        .expect("an answer");
    let took = start.elapsed();
    let mut ours: Vec<Slot> = reply
        .said
        .pieces()
        .iter()
        .map(|piece| match piece {
            Piece::Token(token) => Slot::Token(*token),
            Piece::Media(media) => Slot::Frame(media.id()),
            _ => unreachable!("an answer has tokens and rows"),
        })
        .collect();
    // The token that llama.cpp adds to the prompt for the form.
    if form == Form::Speech {
        ours.remove(0);
    }
    // The token that ends an answer is not part of it here.
    if reply.stats.finish == smallm::generate::Finish::End && theirs.len() == ours.len() + 1 {
        theirs.pop();
    }
    let frames = |slots: &[Slot]| {
        let speech = slots.iter().filter(|slot| matches!(slot, Slot::Frame(_)));
        speech.count()
    };
    let same = ours.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
    println!(
        "{} slots here with {} frames, {} with {} in llama.cpp's, the same for the first {same}, \
         in {:.2} s, {:?}",
        ours.len(),
        frames(&ours),
        theirs.len(),
        frames(&theirs),
        took.as_secs_f64(),
        reply.stats.finish,
    );
    let reference = floats(reference);
    println!(
        "{} samples here and {} there: the waves agree to {:.1} dB, their spectra to {:.1} dB",
        samples.len(),
        reference.len(),
        decibels(&samples, &reference),
        spectral_decibels(&samples, &reference),
    );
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

/// Compares the row that ZONOS3's or Qwen3-TTS's speaker encoder makes of a
/// clip with llama.cpp's, or the rows that Chatterbox's makes, from
/// `tools/reference/gen.c`:
///
/// ```sh
/// REF_SPEAKER=clip.wav gen ref model.gguf mmproj.gguf reference.f32
/// SMALLM_COMPARE_SPEAKER="mmproj.gguf clip.wav reference.f32" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// Give both the clip at the rate the encoder reads, 16 kHz for ZONOS3 and
/// 24 kHz for the others: each engine resamples others its own way.
#[test]
#[ignore = "needs an mmproj file and reference files, see above"]
fn speaker_rows_match_the_reference() {
    use smallm::media::synth::{ChatterVoice, Ecapa, Mect};
    use smallm::media::{Kind, Projector};
    let Ok(spec) = std::env::var("SMALLM_COMPARE_SPEAKER") else {
        eprintln!("set SMALLM_COMPARE_SPEAKER to \"mmproj clip reference\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [projector, clip, reference] = paths[..] else {
        panic!("SMALLM_COMPARE_SPEAKER needs three paths: mmproj, clip, reference");
    };
    let projector = Projector::open(projector).expect("the mmproj file loads");
    let encoder = projector.settings(Kind::Sound).expect("a speaker encoder");
    let bytes = std::fs::read(clip).expect("a clip");
    let sound = smallm::audio::wav::read(&bytes).expect("a WAV file");
    let start = std::time::Instant::now();
    let row = match encoder.projector.as_str() {
        "qwen3tts_spkenc" => Ecapa::bind(&projector).and_then(|it| it.embed(&projector, &sound)),
        "chatterbox_spkenc" => ChatterVoice::bind(&projector)
            .and_then(|it| it.read(&projector, &sound))
            .map(|(rows, reference)| {
                println!("flow's tokens: {:?}", reference.tokens);
                rows
            }),
        _ => {
            Mect::bind(&projector).and_then(|it| it.speaker(&projector, &sound.samples, sound.rate))
        }
    };
    let row = row.expect("a row");
    let took = start.elapsed();
    let reference = floats(reference);
    // Chatterbox's encoder gives many rows: the speaker's, then a row for each
    // token of its speech, which match or do not.
    if encoder.projector == "chatterbox_spkenc" {
        let width = 1024;
        let same = row.chunks(width).zip(reference.chunks(width)).skip(1);
        let same = same.filter(|(ours, theirs)| agreement(ours, theirs).cosine > 0.9999);
        println!(
            "{} rows, llama.cpp's {}; {} of the tokens' are the same",
            row.len() / width,
            reference.len() / width,
            same.count()
        );
    }
    let cut = row.len().min(reference.len()).min(encoder.output.max(1024));
    let (row, reference) = (&row[..cut], &reference[..cut]);
    let found = agreement(row, reference);
    println!(
        "{:.1} s of a speaker in {:.3} s: max error {:.5}, cosine {:.7}",
        sound.seconds(),
        took.as_secs_f64(),
        found.max_error,
        found.cosine
    );
    assert!(found.cosine > 0.999, "the rows point elsewhere");
}

/// Compares the codes that the encoder of Fish Audio's codec, or of Reverb's,
/// makes of a recording with llama.cpp's, from `tools/reference/gen.c`:
///
/// ```sh
/// REF_SPEAKER=clip.f32 gen ref model.gguf mmproj.gguf rows.f32 > reference.txt
/// SMALLM_COMPARE_DAC="mmproj.gguf clip.f32 reference.txt rows.f32" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// The clip is raw samples at 44.1 kHz, or at 24 kHz for Reverb, so that both
/// read the same ones. llama.cpp prints the codes, and the rows are those its
/// backbone reads of them. A code that is a near tie may differ, and then those
/// after it in its frame do.
#[test]
#[ignore = "needs an mmproj file and reference files, see above"]
fn codec_codes_match_the_reference() {
    use smallm::media::synth::{DAC_RATE, DacEncoder, HIGGS_RATE, HiggsEncoder, Synth};
    use smallm::media::{Kind, Projector};
    let Ok(spec) = std::env::var("SMALLM_COMPARE_DAC") else {
        eprintln!("set SMALLM_COMPARE_DAC to \"mmproj clip reference rows\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [projector, clip, reference, rows] = paths[..] else {
        panic!("SMALLM_COMPARE_DAC needs four paths: mmproj, clip, reference, rows");
    };
    let projector = Projector::open(projector).expect("the mmproj file loads");
    let kind = projector.settings(Kind::Sound).expect("an encoder");
    let samples = floats(clip);
    let start = std::time::Instant::now();
    let (codes, groups, rate) = match kind.projector.as_str() {
        "reverb_spkenc" => {
            let encoder = HiggsEncoder::bind(&projector).expect("an encoder");
            let codes = encoder.encode(&projector, &samples).expect("codes");
            (codes, encoder.groups(), HIGGS_RATE)
        }
        _ => {
            let encoder = DacEncoder::bind(&projector).expect("an encoder");
            let codes = encoder.encode(&projector, &samples);
            (codes, encoder.groups(), DAC_RATE)
        }
    };
    let took = start.elapsed().as_secs_f64();
    let printed = std::fs::read_to_string(reference).expect("the printed codes");
    let line = printed.lines().find_map(|line| line.strip_prefix("codes "));
    let theirs: Vec<u32> = line
        .expect("a line of codes")
        .split_whitespace()
        .map(|code| code.parse().expect("a code"))
        .collect();
    assert_eq!(codes.len(), theirs.len(), "as many frames");
    let same = codes.iter().zip(&theirs).filter(|(a, b)| a == b).count();
    let frames = codes.chunks(groups).zip(theirs.chunks(groups));
    let whole = frames.clone().filter(|(a, b)| a == b).count();
    println!(
        "{:.1} s in {took:.2} s: {same} of {} codes are the same, {whole} of {} frames",
        samples.len() as f64 / f64::from(rate),
        codes.len(),
        codes.len() / groups
    );
    for (frame, (a, b)) in frames.enumerate().filter(|(_, (a, b))| a != b).take(8) {
        println!("frame {frame}: {a:?}, not {b:?}");
    }
    let row = match Synth::bind(&projector) {
        Ok(Synth::FishS2(synth)) => Some(synth.row(&projector, &theirs[..groups])),
        Ok(Synth::Reverb(synth)) => Some(synth.rows(&projector, &theirs[..groups])),
        _ => None,
    };
    if let Some(row) = row {
        let reference = floats(rows);
        let found = agreement(&row, &reference[..row.len()]);
        println!(
            "the backbone's row of the first frame: cosine {:.7}",
            found.cosine
        );
    }
    assert!(same * 100 >= codes.len() * 95, "the codes differ");
}

/// Writes the codes and the rows that Kokoro's synthesizer read for a text
/// of one piece to the two files of `paths`: the padding token around the
/// phonemes, and the style of the voice (`REF_VOICE`, or the first) and the
/// text model's states. For tiny-voca, the tokens of a sentence and those
/// around it, without their stress, and the rows of the voice in the place
/// of the style.
fn write_synth_input(
    model: &Arc<Model>,
    voice: &smallm::speech::Voice,
    spoken: &smallm::speech::Spoken,
    paths: &str,
) {
    use smallm::media::synth::Synth;
    use smallm::model::{Embedder, Input, Pooling};
    let [codes_path, rows_path] = paths.split_whitespace().collect::<Vec<_>>()[..] else {
        panic!("SMALLM_SYNTH_INPUT names two files: codes and rows");
    };
    let tokenizer = model.tokenizer();
    let mut codes = vec![tokenizer.bos().unwrap_or(0)];
    codes.extend_from_slice(&spoken.written.codes);
    let projector = voice.projector();
    let mut reader = Embedder::with_pooling(Arc::clone(model), 0, Pooling::Each).unwrap();
    let name = |voices: &[String]| std::env::var("REF_VOICE").unwrap_or_else(|_| voices[0].clone());
    let rows = match Synth::bind(projector).expect("a synthesizer") {
        Synth::Kokoro(synth) => {
            codes.push(codes[0]);
            let name = name(synth.voices());
            let mut rows = synth
                .style(projector, &name, codes.len() - 2)
                .expect("a style");
            rows.extend(reader.embed(&codes).expect("the text model's states"));
            rows
        }
        Synth::TinyVoca(synth) => {
            codes.push(tokenizer.eos().unwrap_or(0));
            let mut rows = synth.voice(projector, &name(synth.voices())).unwrap();
            let tokens: Vec<(u32, u8)> = codes.iter().map(|&code| (code, 0)).collect();
            let read = synth.rows(projector, &tokens, &rows);
            let states = reader.embed_input(Input::Embeddings(&read));
            rows.extend(states.expect("the text model's states"));
            rows
        }
        _ => panic!("only Kokoro's and tiny-voca's synthesizers read codes and rows"),
    };
    let text: Vec<String> = codes.iter().map(u32::to_string).collect();
    std::fs::write(codes_path, text.join(" ")).expect("the codes are written");
    let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(rows_path, bytes).expect("the rows are written");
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

/// Compares the patch of latents that VoxCPM2's synthesizer makes of a
/// hidden state, and the row its language model reads next, with
/// llama.cpp's `GEN_CODE` step, from `tools/reference/gen.c`:
///
/// ```sh
/// gen code model.gguf mmproj.gguf 0 state.f32 reference.f32
/// SMALLM_COMPARE_VOXCPM2="mmproj.gguf state.f32 reference.f32" \
///     cargo test --release --test compare -- --ignored --nocapture
/// ```
///
/// The state is that of the last row of a prompt, which makes the first
/// patch. The residual LM reads it alone, the patch before is zeros, and the
/// flow starts from noise of the seed `REF_SEED` (42), as llama.cpp draws it.
/// With `REF_FLASH=0` and the mmproj file in 32-bit floats, llama.cpp
/// computes in floats as this engine does.
#[test]
#[ignore = "needs an mmproj file and reference files, see above"]
fn voxcpm2_steps_match_the_reference() {
    use smallm::media::Projector;
    use smallm::media::synth::Synth;
    use smallm::media::synth::voxcpm2::Flow;
    let Ok(spec) = std::env::var("SMALLM_COMPARE_VOXCPM2") else {
        eprintln!("set SMALLM_COMPARE_VOXCPM2 to \"mmproj state reference\"");
        return;
    };
    let paths: Vec<&str> = spec.split_whitespace().collect();
    let [projector, state, reference] = paths[..] else {
        panic!("SMALLM_COMPARE_VOXCPM2 needs three paths: mmproj, state, reference");
    };
    let seed = std::env::var("REF_SEED").map_or(42, |seed| seed.parse().expect("a seed"));
    let projector = Projector::open(projector).expect("the mmproj file loads");
    let Synth::VoxCpm2(synth) = Synth::bind(&projector).expect("the synthesizer binds") else {
        panic!("not VoxCPM2's synthesizer");
    };
    let state = floats(state);
    let start = std::time::Instant::now();
    let mut generation = synth.start(seed);
    let frame = synth
        .frame(&projector, &mut generation, &state, None, &Flow::default())
        .expect("a patch");
    let took = start.elapsed();
    let reference = floats(reference);
    let (next, patch) = reference.split_at(synth.text_width());
    for (what, ours, theirs) in [
        ("patch", &frame.patch, patch),
        ("next row", &frame.next, next),
    ] {
        let found = agreement(ours, theirs);
        println!(
            "{what}: max error {:.6}, cosine {:.8}",
            found.max_error, found.cosine
        );
        assert!(found.cosine > 0.999, "the {what} points elsewhere");
    }
    println!(
        "a patch in {:.3} s, the stop head says {}",
        took.as_secs_f64(),
        frame.stop
    );
}
