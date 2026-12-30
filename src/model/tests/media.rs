//! Media in the places of tokens: placed rows, rows that see each other,
//! and what a context does with them, against the oracle.
//!
//! The media of these tests is rows of the token embeddings, so the oracle
//! can read the tokens instead and only needs to know where the rows stand.

use super::oracle::Places;
use super::*;

/// The tokens of the tests: a few before the media, six that it stands for
/// (a grid of three by two), and a few after.
const HEAD: [u32; 3] = [1, 5, 9];
const MIDDLE: [u32; 6] = [12, 7, 30, 8, 8, 21];
const TAIL: [u32; 4] = [3, 17, 4, 26];
const GRID: Layout = Layout::Grid {
    width: 3,
    height: 2,
};

/// The rows that `model` embeds `tokens` as, which media can stand in for.
/// A model that scales token embeddings alone gets them scaled.
fn embeddings(model: &Model, tokens: &[u32]) -> Vec<f32> {
    let (config, weights) = (model.config(), model.weights());
    let d = config.n_embd;
    let mut rows = vec![0.0; tokens.len() * d];
    for (row, &token) in rows.chunks_exact_mut(d).zip(tokens) {
        let map = model.gguf().mapping();
        forward::read_row(map, &weights.token_embd, token as usize, row);
        if config.scales_tokens {
            row.iter_mut().for_each(|x| *x *= config.embedding_scale);
        }
    }
    rows
}

/// The media that stands for `MIDDLE`. In a model whose rows of media add
/// more after the first blocks (Qwen3-VL's deepstack), that is nothing.
fn media(model: &Model, together: bool, id: u64) -> Arc<Media> {
    let config = model.config();
    let (d, width) = (config.n_embd, config.media_width());
    let mut rows = vec![0.0; MIDDLE.len() * width];
    let embedded = embeddings(model, &MIDDLE);
    for (row, embedding) in rows.chunks_exact_mut(width).zip(embedded.chunks_exact(d)) {
        row[..d].copy_from_slice(embedding);
    }
    let media = Media::new(rows, width, GRID, id).unwrap();
    Arc::new(media.together(together))
}

/// The prompt of the tests, with the media in the middle.
fn prompt(media: &Arc<Media>) -> Prompt {
    let mut prompt = Prompt::from_tokens(HEAD.to_vec());
    prompt.push_media(Arc::clone(media));
    prompt.push_tokens(&TAIL);
    prompt
}

/// Where the oracle's rows stand when `MIDDLE` is the media: in a model
/// that rotates by the place in an image, its rows share a time and count
/// lines and columns from it, and it takes three positions for six rows.
fn places(model: &Model, together: bool, extra: usize) -> Places {
    places_after(HEAD.len(), model, together, extra)
}

/// The same when the media comes after `first` tokens.
fn places_after(first: usize, model: &Model, together: bool, extra: usize) -> Places {
    let len = first + MIDDLE.len() + TAIL.len() + extra;
    let mut places = Places::default();
    if model.config().places_media() {
        let lag = MIDDLE.len() - 3;
        places.axes = (0..len)
            .map(|row| match row.checked_sub(first) {
                Some(at) if at < MIDDLE.len() => [first, first + at / 3, first + at % 3, 0],
                Some(_) => [row - lag, row - lag, row - lag, 0],
                None => [row, row, row, 0],
            })
            .collect();
    }
    if together {
        places.together.push(first..first + MIDDLE.len());
    }
    places
}

/// All the tokens, with those of the middle where the media is.
fn all_tokens() -> Vec<u32> {
    [&HEAD[..], &MIDDLE, &TAIL].concat()
}

/// Architectures whose blocks are attention alone, which media that sees
/// itself both ways needs, and those that are something else.
const ATTENDING: [&str; 5] = ["llama", "qwen3", "gemma3", "qwen2vl", "qwen3vl"];
const OTHERS: [&str; 2] = ["lfm2", "mamba2"];

fn spec(arch: &'static str) -> TinyModel {
    let mut spec = TinyModel::new(arch, TensorType::F32);
    // Qwen3-VL's sections want a wider head.
    if arch == "qwen3vl" {
        spec.n_embd = 64;
    }
    if arch == "mamba2" {
        spec = mamba_models(TensorType::F32).swap_remove(0);
    }
    spec
}

#[test]
fn media_takes_the_place_of_tokens() {
    for arch in ATTENDING.into_iter().chain(OTHERS) {
        let model = load(&spec(arch));
        let ways: &[bool] = match ATTENDING.contains(&arch) {
            true => &[false, true],
            false => &[false],
        };
        for &together in ways {
            let media = media(&model, together, 7);
            let expected =
                oracle::logits_placed(&model, &all_tokens(), places(&model, together, 0));
            // In one call, in batches smaller than the media, and in pieces.
            let mut whole = session(&model, 2, 4, None);
            whole.eval_prompt(&prompt(&media), 0).unwrap();
            let mut pieces = session(&model, 1, 2, None);
            pieces.eval(&HEAD).unwrap();
            pieces.eval_media(&media).unwrap();
            pieces.eval(&TAIL).unwrap();
            for session in [&whole, &pieces] {
                let error = relative_error(session.logits(), &expected);
                assert!(error < 2e-4, "{arch} together {together}: error {error}");
                assert_eq!(session.tokens(), prompt(&media).tokens());
            }
            assert_eq!(
                whole.logits(),
                pieces.logits(),
                "{arch} together {together}"
            );
            // Generating goes on from the media's positions.
            for session in [&mut whole, &mut pieces] {
                session.eval(&[2]).unwrap();
            }
            let mut tokens = all_tokens();
            tokens.push(2);
            let expected = oracle::logits_placed(&model, &tokens, places(&model, together, 1));
            let error = relative_error(whole.logits(), &expected);
            assert!(
                error < 2e-4,
                "{arch} together {together}: error {error} after"
            );
        }
    }
}

#[test]
fn media_may_be_the_first_there_is() {
    // An image takes fewer positions than it has rows, here by more than what
    // comes before it.
    for arch in ["qwen2vl", "qwen3vl"] {
        let model = load(&spec(arch));
        for head in 0..HEAD.len() {
            let tokens = [&HEAD[..head], &MIDDLE, &TAIL].concat();
            let expected =
                oracle::logits_placed(&model, &tokens, places_after(head, &model, false, 0));
            let mut prompt = Prompt::from_tokens(HEAD[..head].to_vec());
            prompt.push_media(media(&model, false, 7));
            prompt.push_tokens(&TAIL);
            for batch in [2, 64] {
                let mut session = session(&model, 1, batch, None);
                session.eval_prompt(&prompt, 0).unwrap();
                let error = relative_error(session.logits(), &expected);
                assert!(error < 2e-4, "{arch} after {head} tokens: error {error}");
            }
        }
    }
}

#[test]
fn deepstack_rows_join_after_their_blocks() {
    // Qwen3-VL's rows of media hold a row for the first block to add to
    // what it puts out. It changes what comes after, and nothing before.
    let model = load(&spec("qwen3vl"));
    let config = model.config();
    assert_eq!(
        (config.deepstack, config.media_width()),
        (1, 2 * config.n_embd)
    );
    let plain = media(&model, false, 5);
    let mut rows = plain.rows().to_vec();
    for (index, value) in rows.iter_mut().enumerate() {
        if index % config.media_width() >= config.n_embd {
            *value = (index % 7) as f32 * 0.25 - 0.75;
        }
    }
    let deep = Arc::new(Media::new(rows, config.media_width(), GRID, 6).unwrap());
    let mut results = Vec::new();
    for media in [&plain, &deep] {
        let mut session = session(&model, 1, 4, None);
        session.eval(&HEAD).unwrap();
        let before = session.logits().to_vec();
        session.eval_media(media).unwrap();
        session.eval(&TAIL).unwrap();
        results.push((before, session.logits().to_vec()));
    }
    assert_eq!(results[0].0, results[1].0);
    assert_ne!(results[0].1, results[1].1);

    // Rows as wide as the model alone, which Qwen3-Omni has of sounds, are
    // the same as those that add nothing. A saved context keeps them.
    let d = config.n_embd;
    let narrow = Media::new(embeddings(&model, &MIDDLE), d, GRID, 5).unwrap();
    let mut alone = session(&model, 1, 4, None);
    alone.eval(&HEAD).unwrap();
    alone.eval_media(&Arc::new(narrow)).unwrap();
    let mut state = Vec::new();
    alone.save(&mut state, b"").unwrap();
    let mut restored = session(&model, 1, 4, None);
    restored.restore(&mut &state[..]).unwrap();
    for session in [&mut alone, &mut restored] {
        session.eval(&TAIL).unwrap();
        assert_eq!(session.logits(), results[0].1);
    }
    // Rows of any other width are refused.
    let odd = Media::new(vec![0.5; 2 * (d + 1)], d + 1, Layout::Line, 9).unwrap();
    assert!(alone.eval_media(&Arc::new(odd)).is_err());
}

#[test]
fn rows_that_see_each_other_differ_from_rows_that_do_not() {
    // The last row of an image changes what its first row puts out only
    // when they see each other, and so the text after it.
    let model = load(&spec("gemma3"));
    let changed = |together: bool| {
        let mut rows = embeddings(&model, &MIDDLE);
        let d = model.config().n_embd;
        let first = rows[..d].to_vec();
        let n = rows.len();
        rows[n - d..].iter_mut().for_each(|x| *x *= -1.0);
        let one = Media::new(rows, d, GRID, 1).unwrap().together(together);
        let mut session = session(&model, 1, 8, None);
        session.eval_media(&Arc::new(one)).unwrap();
        // The text after reads the first row alone, through the cache.
        session.truncate(0);
        let lone = Media::new(first, d, Layout::Line, 2).unwrap();
        session.eval_media(&Arc::new(lone)).unwrap();
        session.logits().to_vec()
    };
    // Cutting back to nothing and reading one row gives the same either way.
    assert_eq!(changed(true), changed(false));
    let mut both: Vec<Vec<f32>> = Vec::new();
    for together in [false, true] {
        let mut session = session(&model, 1, 8, None);
        session.eval_media(&media(&model, together, 3)).unwrap();
        both.push(session.logits().to_vec());
    }
    assert_ne!(both[0], both[1]);
}

#[test]
fn blocks_beside_a_model_go_on_from_what_it_keeps() {
    // The blocks are the model's own once more, so that the oracle can read
    // both as one model whose last rows see each other.
    for arch in ["llama", "qwen3"] {
        let model = load(&spec(arch));
        let d = model.config().n_embd;
        let alone = |spec: &TinyModel, config: &Config| {
            let file = Gguf::from_bytes(spec.build()).unwrap();
            Arc::new(Model::of_blocks(file, config.clone()).unwrap())
        };
        let blocks = alone(&spec(arch), model.config());
        assert_eq!(blocks.config().n_vocab, 0);
        assert_eq!(blocks.tokenizer().n_tokens(), 0);
        let mut first = session(&model, 2, 4, None);
        first.eval(&HEAD).unwrap();
        let mut beside = first.beside(&blocks).unwrap();
        let rows = embeddings(&model, &MIDDLE);
        let tokens = [&HEAD[..], &MIDDLE].concat();
        let mut places = Places::default();
        places.together.push(HEAD.len()..tokens.len());
        let expected = oracle::logits_placed(&model, &tokens, places);
        // Every pass starts from the same cache, as a flow's do.
        let mut passes = Vec::new();
        for _ in 0..3 {
            let mut states = Vec::new();
            beside
                .eval_together(&rows, |index, row| {
                    assert_eq!(index * d, states.len());
                    states.extend_from_slice(row);
                })
                .unwrap();
            let last = first.logits_of(&states[states.len() - d..]).unwrap();
            let error = relative_error(&last, &expected);
            assert!(error < 2e-4, "{arch}: error {error}");
            assert_eq!(beside.tokens(), &HEAD);
            passes.push(states);
        }
        assert_eq!(passes[0], passes[1]);
        assert_eq!(passes[0], passes[2]);
        // The first session goes on as if there had been no other.
        let mut lone = session(&model, 2, 4, None);
        lone.eval(&HEAD).unwrap();
        for session in [&mut first, &mut lone] {
            session.eval(&TAIL).unwrap();
        }
        assert_eq!(first.logits(), lone.logits());
        // Blocks that keep something else cannot read its cache.
        let mut wider = spec(arch);
        wider.n_embd *= 2;
        let other = alone(&wider, load(&wider).config());
        assert!(first.beside(&other).is_err());
    }
}

#[test]
fn passes_after_a_prompt_that_was_read_at_once() {
    // The oracle reads both as a model whose rows see each other in two
    // ranges, the prompt's and those of a pass. A long prompt goes through
    // the cache in blocks.
    let long: Vec<u32> = (0..150).map(|i| (i * 7 + 3) % 32).collect();
    for prompt in [&HEAD[..], &long[..]] {
        let model = load(&spec("qwen3"));
        let d = model.config().n_embd;
        let mut config = model.config().clone();
        config.causal = false;
        let file = Gguf::from_bytes(spec("qwen3").build()).unwrap();
        let both_ways = Arc::new(Model::of_blocks(file, config).unwrap());
        let settings = SessionConfig {
            threads: 2,
            batch: 4,
            cache: CacheType::F32,
            ..Default::default()
        };
        assert!(Session::new(Arc::clone(&both_ways), settings.clone()).is_err());
        let mut session = Session::that_keeps(Arc::clone(&both_ways), settings).unwrap();
        session
            .read_together(&embeddings(&model, prompt))
            .expect("the prompt is read");
        let target: Vec<u32> = [&MIDDLE[..], &TAIL].concat();
        let rows = embeddings(&model, &target);
        let len = prompt.len();
        let end = len + target.len();
        // Without a lean, with one, and without it again.
        for lean in [None, Some((1..len, 1.0)), Some((0..2, -0.7)), None] {
            let (on, bias) = lean.clone().unwrap_or((0..0, 1.0));
            session.lean_on(on, bias);
            let mut states = Vec::new();
            session
                .eval_together(&rows, |_, row| states.extend_from_slice(row))
                .unwrap();
            assert_eq!(session.tokens().len(), len, "a pass leaves nothing");
            let places = Places {
                together: vec![0..len, len..end],
                lean: lean.map(|(on, bias)| (len..end, on, f64::from(bias))),
                ..Places::default()
            };
            let tokens = [prompt, &target].concat();
            let expected = oracle::logits_placed(&model, &tokens, places);
            let reader = super::session(&model, 1, 4, None);
            let last = reader.logits_of(&states[states.len() - d..]).unwrap();
            let error = relative_error(&last, &expected);
            assert!(error < 2e-4, "after {len} rows: error {error}");
        }
    }
}

#[test]
fn a_pair_of_sessions_reads_what_each_reads_alone() {
    // Batches of four hold two rows of each session, and those of one none.
    for batch in [1, 4, 32] {
        let model = load(&spec("llama"));
        let d = model.config().n_embd;
        let mut one = session(&model, 2, batch, None);
        one.eval(&HEAD).unwrap();
        let mut two = one.sibling();
        two.eval(&TAIL).unwrap();
        let rows = embeddings(&model, &MIDDLE);
        for input in [Input::Tokens(&TAIL), Input::Embeddings(&rows)] {
            let count = input.positions(d).unwrap();
            let mut pair = vec![Vec::new(), Vec::new()];
            one.eval_hidden_pair(&mut two, input, |which, index, state| {
                assert_eq!(pair[which].len(), index * d);
                pair[which].extend_from_slice(state);
            })
            .unwrap();
            for (session, states) in [&mut one, &mut two].into_iter().zip(&pair) {
                let held = session.tokens().len() - count;
                session.truncate(held);
                let mut alone = Vec::new();
                let each = |_: usize, state: &[f32]| alone.extend_from_slice(state);
                session.eval_hidden(input, each).unwrap();
                let alone: Vec<f64> = alone.iter().map(|&value| f64::from(value)).collect();
                let error = relative_error(states, &alone);
                assert!(error < 1e-5, "batches of {batch}: error {error}");
            }
            // The scores of both at once are those of each.
            let last: Vec<f32> = pair
                .iter()
                .flat_map(|states| states[states.len() - d..].to_vec())
                .collect();
            let ranges = [3..9, 12..13];
            let both = one.logits_among(&last, &ranges).unwrap();
            let each = last.chunks(d);
            let each = each.flat_map(|state| one.logits_among(state, &ranges).unwrap());
            assert_eq!(both, each.collect::<Vec<f32>>());
        }
        // A pair is refused as a whole where one of them has no room.
        let long = vec![1; one.n_ctx()];
        let input = Input::Tokens(&long);
        assert!(one.eval_hidden_pair(&mut two, input, |_, _, _| ()).is_err());
    }
}

#[test]
fn a_conversation_reads_its_media_once() {
    use crate::generate::{Options, run_prompt};
    use crate::sampler::SamplerConfig;
    for arch in ["llama", "qwen2vl", "lfm2"] {
        let model = load(&spec(arch));
        let options = Options {
            max_tokens: 4,
            sampler: SamplerConfig {
                temperature: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let media = media(&model, false, 11);
        let mut session = session(&model, 1, 4, None);
        let first = run_prompt(&mut session, &prompt(&media), &options, |_| true).unwrap();
        assert_eq!(first.reused_tokens, 0);
        // The next turn holds the same image and more: it is not read again.
        let mut next = session.prompt();
        next.push_tokens(&[2, 6]);
        let held = session.tokens().len();
        let second = run_prompt(&mut session, &next, &options, |_| true).unwrap();
        assert!(
            second.reused_tokens >= held.min(next.len() - 1) - 1,
            "{arch}"
        );
        assert!(second.reused_tokens >= HEAD.len() + MIDDLE.len(), "{arch}");
        // Another image is.
        let mut other = prompt(&self::media(&model, false, 12));
        other.push_tokens(&[2]);
        let third = run_prompt(&mut session, &other, &options, |_| true).unwrap();
        assert_eq!(third.reused_tokens, HEAD.len(), "{arch}");
    }
}

#[test]
fn media_is_saved_with_a_context() {
    for arch in ["llama", "qwen3vl", "lfm2"] {
        let model = load(&spec(arch));
        let mut session = session(&model, 1, 4, None);
        let media = media(&model, false, 5);
        session.eval_prompt(&prompt(&media), 0).unwrap();
        let mut file = Vec::new();
        session.save(&mut file, b"note").unwrap();
        let mut loaded = super::session(&model, 1, 4, None);
        assert_eq!(loaded.restore(&mut &file[..]).unwrap(), b"note");
        assert_eq!(loaded.tokens(), session.tokens());
        assert_eq!(loaded.prompt().media().len(), 1);
        for session in [&mut session, &mut loaded] {
            session.eval(&[2]).unwrap();
        }
        assert_eq!(session.logits(), loaded.logits(), "{arch}");
        // A file whose media does not stand where its tokens say is refused.
        let mut damaged = file.clone();
        let at = 8 + 8 + 8 + 4 + 8 + 4 * HEAD.len();
        damaged[at] ^= 1;
        let mut other = super::session(&model, 1, 4, None);
        assert!(other.restore(&mut &damaged[..]).is_err(), "{arch}");
        assert!(other.tokens().is_empty());
    }
}

#[test]
fn media_is_cut_and_read_again_whole() {
    for arch in ["llama", "qwen2vl", "lfm2", "mamba2"] {
        let model = load(&spec(arch));
        let media = media(&model, false, 9);
        let mut prompt = prompt(&media);
        let more: Vec<u32> = (0..20).map(|i| 2 + i % 30).collect();
        prompt.push_tokens(&more);
        let mut session = session(&model, 1, 4, None);
        session.eval_prompt(&prompt, 0).unwrap();
        // A cut among the rows of media takes all of them.
        let mut cut = super::session(&model, 1, 4, None);
        cut.eval_prompt(&prompt, 0).unwrap();
        cut.truncate(HEAD.len() + 2);
        assert_eq!(cut.tokens(), HEAD, "{arch}");
        // A cut far after it may rebuild a state from before it, and reads
        // the media again from the rows the context keeps.
        let keep = HEAD.len() + MIDDLE.len() + 2;
        session.truncate(keep);
        assert_eq!(session.tokens(), &prompt.tokens()[..keep], "{arch}");
        session.eval(&[2]).unwrap();
        let mut fresh = super::session(&model, 1, 4, None);
        let mut again = prompt.slice(0..keep);
        again.push_tokens(&[2]);
        fresh.eval_prompt(&again, 0).unwrap();
        let expected: Vec<f64> = fresh.logits().iter().map(|&x| x as f64).collect();
        let error = relative_error(session.logits(), &expected);
        assert!(error < 1e-5, "{arch}: error {error}");
    }
}

#[test]
fn a_shift_moves_media_or_drops_it_whole() {
    // With one layer, the cache after a shift holds what a fresh session
    // that read the kept places would, as for text alone.
    for arch in ["llama", "qwen2vl", "qwen3vl", "gemma3"] {
        let mut spec = spec(arch);
        spec.n_layer = 1;
        let model = load(&spec);
        let media = media(&model, arch == "gemma3", 4);
        let gap: Vec<u32> = (0..5).map(|i| 10 + i).collect();
        let mut prompt = Prompt::from_tokens(HEAD.to_vec());
        prompt.push_tokens(&gap);
        prompt.push_media(Arc::clone(&media));
        prompt.push_tokens(&TAIL);
        let mut session = session(&model, 1, 4, None);
        session.eval_prompt(&prompt, 0).unwrap();
        session.shift(HEAD.len(), gap.len());
        let mut kept = Prompt::from_tokens(HEAD.to_vec());
        kept.push_media(Arc::clone(&media));
        kept.push_tokens(&TAIL);
        assert_eq!(session.tokens(), kept.tokens(), "{arch}");
        session.eval(&[2]).unwrap();
        kept.push_tokens(&[2]);
        let mut fresh = super::session(&model, 1, 4, None);
        fresh.eval_prompt(&kept, 0).unwrap();
        let expected: Vec<f64> = fresh.logits().iter().map(|&x| x as f64).collect();
        let error = relative_error(session.logits(), &expected);
        assert!(error < 1e-4, "{arch}: error {error}");
        // A cut that goes into the media takes it whole.
        session.shift(HEAD.len(), 2);
        assert_eq!(session.tokens()[..HEAD.len()], HEAD);
        assert_eq!(
            session.tokens()[HEAD.len()..],
            [&TAIL[..], &[2]].concat(),
            "{arch}"
        );
    }
}

#[test]
fn what_media_cannot_be_is_refused() {
    let model = load(&spec("llama"));
    let d = model.config().n_embd;
    let mut session = session(&model, 1, 4, None);
    // Rows of another width.
    let narrow = Media::new(vec![0.5; 2 * (d + 1)], d + 1, Layout::Line, 1).unwrap();
    assert!(session.eval_media(&Arc::new(narrow)).is_err());
    // Numbers of media without the media.
    let media = media(&model, false, 3);
    let bare = Prompt::from_tokens(prompt(&media).tokens().to_vec());
    assert!(session.eval_prompt(&bare, 0).is_err());
    // A start among the rows of media.
    assert!(
        session
            .eval_prompt(&prompt(&media), HEAD.len() + 1)
            .is_err()
    );
    assert!(session.tokens().is_empty());
    // Rows that see each other need blocks that are attention.
    let lfm2 = load(&spec("lfm2"));
    let mut session = super::session(&lfm2, 1, 4, None);
    let together = self::media(&lfm2, true, 3);
    assert!(matches!(
        session.eval_media(&together),
        Err(Error::Unsupported(_))
    ));
    // Media takes as many places as it has rows.
    let config = SessionConfig {
        n_ctx: 8,
        threads: 1,
        ..Default::default()
    };
    let mut small = Session::new(Arc::clone(&model), config).unwrap();
    small.eval(&HEAD).unwrap();
    assert!(matches!(
        small.eval_media(&media),
        Err(Error::ContextFull {
            n_ctx: 8,
            needed: 9
        })
    ));
}

#[test]
fn lead_rows_bring_a_piece_to_its_multiple_of_places() {
    // DeepSeek V4's image: pads before its start row so that the row after
    // the pads is one short of a multiple of 4, as its processor's
    // `compress_pad = 3 - start % 4` makes them.
    let d = 4;
    let block = Media::new(vec![1.0; 3 * d], d, Layout::Line, 7)
        .unwrap()
        .together(true)
        .with_lead(vec![2.0; d], 4);
    let block = Arc::new(block);
    for (before, pads) in [(0, 3), (1, 2), (2, 1), (3, 0), (4, 3), (6, 1)] {
        let mut prompt = Prompt::from_tokens(vec![5; before]);
        prompt.push_media(Arc::clone(&block));
        let placed = prompt.media();
        let (lead, image) = match placed {
            [lead, image] => (Some(lead), image),
            [image] => (None, image),
            _ => panic!("one or two pieces"),
        };
        assert_eq!(
            lead.map_or(0, |lead| lead.media.len()),
            pads,
            "after {before}"
        );
        assert_eq!(image.start, before + pads);
        assert_eq!(image.start % 4, 3);
        assert!(image.media.is_together());
        if let Some(lead) = lead {
            assert!(!lead.media.is_together());
            assert!(lead.media.rows().iter().all(|&value| value == 2.0));
        }
        assert_eq!(prompt.len(), before + pads + 3);
        // The same, for a prompt read after `before` places of a context.
        let mut after = Prompt::default();
        after.push_media_after(Arc::clone(&block), before);
        assert_eq!(after.len(), pads + 3);
    }
}
