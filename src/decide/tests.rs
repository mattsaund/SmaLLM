//! Requests, prompts and answers. Where the scores come from is checked in
//! `model/decide/tests.rs`.

use super::request::{Readout, questions, reading, without_files};
use super::spans::prepared;
use super::*;
use crate::audio::wav;
use crate::gguf::testing::Builder;
use crate::media::Piece;
use crate::model::{Layout, Media};
use crate::testing::base64;

/// Every character is a token here, so prompts are long. These are more.
const WORDS: [&str; 3] = ["\u{2581}word", "\u{2581}A", "AB"];

/// What the vocabulary of a family has beside the characters.
fn words(family: Family) -> Vec<String> {
    let mut words = WORDS.map(String::from).to_vec();
    // The tokens at which options are scored, and those that are looked for
    // around them. They are control tokens.
    match family {
        Family::Kev => words.push("<|box_end|>".to_string()),
        Family::Laya | Family::Lfm2D1Omni => {
            words.extend(["<|mask|>", "<|sep|>"].map(String::from));
        }
        _ => {}
    }
    if family.is_lfm3() {
        // Yes and no, and codes for the edges of boxes, up to `DX`.
        words.extend(["\u{2581}", "ye", "yes", "no"].map(String::from));
        let pairs = ('A'..='D').flat_map(|a| ('A'..='Z').map(move |b| format!("{a}{b}")));
        words.extend(pairs.take(102).filter(|pair| pair != "AB"));
    }
    if family == Family::Lfm3D1Omni {
        // A colon that takes the line break after it.
        words.push(":\n".to_string());
    }
    words
}

/// Clef's template, and Decision 2's, with less text around the spans.
const JOINT: &str = "{{ '<s>S' }}{% if images %}{{ sep }}{% for image in images %}{{ image }}\
    {% endfor %}{{ '!' }}{% endif %}{{ sep }}{{ state if state is string else state | \
    tojson(separators=[',', ':']) }}{% for q in questions %}{{ sep }}{{ 'ID' }}{{ q.id }}{{ sep }}\
    {{ mark_question }}{{ q.instructions if q.instructions is string else q.instructions | \
    tojson(separators=[',', ':']) }}{{ sep }}{{ 'O' }}{% for o in q.options %}{{ sep }}\
    {{ mark_option }}{{ {'d': o.description, 'k': o.key} | tojson(separators=[',', ':']) }}\
    {{ sep }}{{ ';' }}{% endfor %}{% endfor %}";
const EACH: &str = "{% for q in questions %}{{ '<s>S' }}{{ state if state is string else state | \
    tojson }}{% for o in q.options %}{{ sep }}{{ '-' }}{{ sep }}{{ mark_option }}{{ o.key }}\
    {% endfor %}{{ sep }}{{ mark_question }}{{ q.instructions }}{% endfor %}";

/// A model without any sense, with one block. Clef and Decision 2 have a small
/// head, and the other families are a Qwen3, some of them with a head too.
pub(super) fn decider(
    family: Family,
    template: Option<&str>,
    more: &[(&str, f32)],
) -> Result<Decider> {
    let (joint, each) = (family == Family::Clef, family == Family::Decision2);
    let arch = match family {
        Family::Clef => "clef",
        Family::Decision2 => "vllm-decision2",
        _ => "qwen3",
    };
    let mut builder = Builder::new();
    if !joint && !each {
        builder
            .string("qwen3.decision.type", family.name())
            .strings("qwen3.decision.labels", &[b"1", b"2", b"b", b"a"])
            .bool("tokenizer.ggml.add_space_prefix", false)
            .bool("qwen3.attention.causal", !family.reads_both_ways());
    }
    if family == Family::Nemotron {
        // The state ends with `<unk>`, and the prompt with `</s>`.
        builder
            .u32("tokenizer.ggml.mask_token_id", 2)
            .u32("qwen3.decision.state_end_token_id", 0);
    }
    let mut texts: Vec<String> = ["<unk>", "<s>", "</s>"].map(String::from).to_vec();
    texts.extend((0..256).map(|byte| format!("<0x{byte:02X}>")));
    texts.extend(words(family));
    if let Some(mask) = texts.iter().position(|text| text == "<|mask|>") {
        builder
            .u32("tokenizer.ggml.mask_token_id", mask as u32)
            .u32("tokenizer.ggml.seperator_token_id", mask as u32 + 1);
    }
    let texts: Vec<&[u8]> = texts.iter().map(|text| text.as_bytes()).collect();
    let mut types = vec![2, 3, 3];
    types.extend([6; 256]);
    let words = texts[types.len()..].iter();
    types.extend(words.map(|text| if text.starts_with(b"<|") { 3 } else { 1 }));
    builder
        .string("general.architecture", arch)
        .string("tokenizer.ggml.model", "llama")
        .strings("tokenizer.ggml.tokens", &texts)
        .f32s("tokenizer.ggml.scores", &vec![0.0; texts.len()])
        .i32s("tokenizer.ggml.token_type", &types);
    if let Some(template) = template {
        builder.string("tokenizer.chat_template.systemone", template);
    }
    let added = u32::from(family.adds_blocks());
    for (key, value) in [
        ("context_length", 4096),
        ("embedding_length", 8),
        ("block_count", 1 + added),
        ("feed_forward_length", 8),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 2),
        ("full_attention_interval", 1),
        ("ssm.conv_kernel", 4),
        ("ssm.inner_size", 8),
        ("ssm.state_size", 4),
        ("ssm.time_step_rank", 2),
        ("ssm.group_count", 2),
        ("decision.head_count", 2),
        ("decision.routing_block_count", 1),
        ("decision.block_count", added),
        ("decision.max_head_tokens", 192),
    ] {
        builder.u32(&format!("{arch}.{key}"), value);
    }
    builder.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
    builder.f32(&format!("{arch}.attention.layer_norm_epsilon"), 1e-5);
    for (key, value) in more {
        builder.f32(&format!("{arch}.decision.{key}"), *value);
    }
    let mut rng = crate::testing::Rng(9);
    let mut add = |name: &str, dims: &[u64]| {
        let len = dims.iter().product::<u64>() as usize;
        builder.tensor_f32(name, dims, &rng.floats(len, -0.7, 0.7));
    };
    let vocab = texts.len() as u64;
    add("token_embd.weight", &[8, vocab]);
    add("output.weight", &[8, vocab]);
    add("output_norm.weight", &[8]);
    let ffn_norm = if joint {
        "post_attention_norm"
    } else {
        "ffn_norm"
    };
    for name in ["attn_norm", ffn_norm] {
        add(&format!("blk.0.{name}.weight"), &[8]);
    }
    for name in ["attn_q_norm", "attn_k_norm"] {
        add(&format!("blk.0.{name}.weight"), &[4]);
    }
    let queries = if joint { 16 } else { 8 };
    for (name, rows) in [("attn_q", queries), ("attn_k", 8), ("attn_v", 8)] {
        add(&format!("blk.0.{name}.weight"), &[8, rows]);
    }
    for name in ["attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
        add(&format!("blk.0.{name}.weight"), &[8, 8]);
    }
    let names: &[&str] = match family {
        Family::Clef => &[
            "hidden_norm",
            "option_summary_norm",
            "field_norm",
            "option_norm",
        ],
        Family::Decision2 => &["option_norm", "query_norm"],
        _ => &[],
    };
    for name in names {
        add(&format!("decision.{name}.weight"), &[8]);
        add(&format!("decision.{name}.bias"), &[8]);
    }
    match family {
        Family::Kev => {
            add("cls.output.weight", &[8, 12]);
            add("cls.output.bias", &[12]);
        }
        Family::MiniCpmOcrJev => add("cls.output.weight", &[8, 2]),
        _ if family.adds_blocks() => {
            add("token_types.weight", &[8, 3]);
            for name in ["blk.1.attn_norm", "blk.1.ffn_norm", "cls.norm"] {
                add(&format!("{name}.weight"), &[8]);
                add(&format!("{name}.bias"), &[8]);
            }
            for (name, cols, rows) in [
                ("blk.1.attn_qkv", 8, 24),
                ("blk.1.attn_output", 8, 8),
                ("blk.1.ffn_up", 8, 16),
                ("blk.1.ffn_down", 16, 8),
                ("cls", 8, 8),
                ("cls.output", 8, 1),
            ] {
                add(&format!("{name}.weight"), &[cols, rows]);
                add(&format!("{name}.bias"), &[rows]);
            }
        }
        _ => {}
    }
    if each {
        for name in ["key", "query", "query_mlp", "option_mlp"] {
            add(&format!("decision.{name}.weight"), &[8, 8]);
        }
        add("decision.option_mlp.bias", &[8]);
        add("decision.scorer_out.weight", &[8, 1]);
    }
    if joint {
        for name in [
            "memory",
            "question",
            "option_question",
            "global",
            "option_context",
            "option_lexical",
        ] {
            add(&format!("decision.proj_{name}.weight"), &[8, 8]);
        }
        add("decision.scales", &[3]);
        add("token_types.weight", &[8, 3]);
        add("decision.scorer.weight", &[32, 8]);
        add("decision.scorer.bias", &[8]);
        add("decision.scorer_out.weight", &[8, 1]);
        add("decision.scorer_out.bias", &[1]);
        for part in ["q", "k", "v", "o"] {
            add(&format!("dec.blk.0.cross_attn_{part}.weight"), &[8, 8]);
            add(&format!("dec.blk.0.cross_attn_{part}.bias"), &[8]);
        }
        for part in ["cross_attn_norm", "cross_attn_norm_kv", "ffn_norm"] {
            add(&format!("dec.blk.0.{part}.weight"), &[8]);
            add(&format!("dec.blk.0.{part}.bias"), &[8]);
        }
        for part in ["ffn_up", "ffn_down"] {
            add(&format!("dec.blk.0.{part}.weight"), &[8, 8]);
            add(&format!("dec.blk.0.{part}.bias"), &[8]);
        }
    }
    let model = Arc::new(Model::from_bytes(builder.build())?);
    let config = SessionConfig {
        threads: 1,
        ..Default::default()
    };
    Decider::new(model, config)
}

pub(super) fn request(text: &str) -> Json {
    Json::parse(text).unwrap()
}

/// The questions of a request, as `decider` reads them.
pub(super) fn asked(decider: &Decider, request: &Json) -> Result<Vec<Question>> {
    questions(decider.family, decider.most_options(), false, request)
}

/// The answer to a question whose options have these scores.
fn answered(decider: &Decider, question: &Question, scores: &[f32]) -> Result<Json> {
    let shares = decider.shares(question, scores, false)?;
    let reading = reading(decider.family, &Json::Null)?;
    answer::format(decider.family, question, &shares, &reading)
}

/// The text of a span of a prompt. Spaces are bytes in this vocabulary.
pub(super) fn text(decider: &Decider, tokens: &[u32]) -> String {
    let text = decider.model().tokenizer().decode(tokens, true);
    text.replace('\u{2581}', " ").trim_start().to_string()
}

const REQUEST: &str = r#"{"state": {"b": 1, "a": [true, "<s>"]}, "questions": {
    "one": {"type": "choice", "instructions": "which <<clef:sep>>?",
            "criteria": {"z": null, "a": "first", "m": {"y": 1, "x": 2}}},
    "two": {"type": "noul", "instructions": {"b": 1, "a": 2}, "criteria": {"true": "yes", "false": "no"}},
    "three": {"type": "score", "instructions": "how much", "criteria": ["none", "some", "all"]}}}"#;

#[test]
fn a_joint_prompt_has_every_span() {
    let mut decider = decider(Family::Clef, Some(JOINT), &[]).unwrap();
    let request = request(REQUEST);
    let questions = asked(&decider, &request).unwrap();
    let state = prepared(request.get("state").unwrap());
    let (prompt, asked) = decider.prompt(&state, &questions, &[]).unwrap();
    let tokens = prompt.tokens();
    // The template may write control tokens, and the state may not.
    assert_eq!(tokens.iter().filter(|&&token| token == 1).count(), 1);
    assert_eq!(asked.len(), 3);
    let spans = |asked: &Asked| -> Vec<String> {
        let options = asked.options.iter();
        let spans = std::iter::once(&asked.text).chain(options);
        let spans = spans.map(|span| text(&decider, &tokens[span.clone()]));
        spans.collect()
    };
    // Options of a choice are in order, and nothing looks like a mark.
    assert_eq!(
        spans(&asked[0]),
        [
            "which <<clef sep>>?",
            r#"{"d":"first","k":"a"}"#,
            r#"{"d":{"x":2,"y":1},"k":"m"}"#,
            r#"{"d":null,"k":"z"}"#,
        ]
    );
    assert_eq!(
        spans(&asked[1]),
        [
            r#"{"a":2,"b":1}"#,
            r#"{"d":"yes","k":"true"}"#,
            r#"{"d":"no","k":"false"}"#,
        ]
    );
    assert_eq!(spans(&asked[2])[0], "how much");
    let kinds: Vec<QuestionKind> = asked.iter().map(|asked| asked.kind).collect();
    let expected = [
        QuestionKind::Choice,
        QuestionKind::Noul,
        QuestionKind::Score,
    ];
    assert_eq!(kinds, expected);

    let decisions = decider.answer(&request).unwrap();
    assert_eq!(decisions.input_tokens, tokens.len());
    let sum = |answer: &Json| match answer.get("probabilities") {
        Some(Json::Object(shares)) => {
            let shares = shares.iter().map(|(_, share)| share.as_f64().unwrap());
            shares.sum::<f64>()
        }
        _ => panic!("no probabilities"),
    };
    for id in ["one", "three"] {
        assert!((sum(decisions.answers.get(id).unwrap()) - 1.0).abs() < 1e-9);
    }
    let noul = decisions.answers.get("two").and_then(|two| two.get("noul"));
    assert!((0.0..=1.0).contains(&noul.and_then(Json::as_f64).unwrap()));
}

#[test]
fn questions_of_their_own_have_a_prompt_each() {
    let mut decider = decider(Family::Decision2, Some(EACH), &[]).unwrap();
    let request = request(REQUEST);
    let questions = asked(&decider, &request).unwrap();
    let state = prepared(request.get("state").unwrap());
    let mut total = 0;
    for question in &questions {
        let asked = std::slice::from_ref(question);
        let (prompt, spans) = decider.prompt(&state, asked, &[]).unwrap();
        let tokens = prompt.tokens();
        total += tokens.len();
        assert_eq!(spans.len(), 1);
        let options = spans[0].options.iter();
        let keys = options.map(|span| text(&decider, &tokens[span.clone()]));
        // The options are in the order they were given.
        let expected = question.options.iter().map(|(key, _)| key.clone());
        assert!(keys.eq(expected));
        assert_eq!(spans[0].text.end, tokens.len());
    }
    let keys = |question: &Question| -> Vec<String> {
        question
            .options
            .iter()
            .map(|(key, _)| key.clone())
            .collect()
    };
    assert_eq!(keys(&questions[0]), ["z", "a", "m"]);
    // As the criteria have it, or no first.
    assert_eq!(keys(&questions[1]), ["true", "false"]);
    let plain = r#"{"state": "s", "questions": {"q": {"type": "noul", "instructions": "i"}}}"#;
    let plain = asked(&decider, &self::request(plain)).unwrap();
    assert_eq!(keys(&plain[0]), ["false", "true"]);
    let decisions = decider.answer(&request).unwrap();
    assert_eq!(decisions.input_tokens, total);
    let Json::Object(answers) = decisions.answers else {
        panic!("no answers");
    };
    let ids = answers.iter().map(|(id, _)| id.as_str());
    assert!(ids.eq(["one", "two", "three"]));
}

/// A template for families that answer with labels, which shows all it is told.
const LABELED: &str = "{{ '<s>' }}{{ type }} {{ id }}: {{ state if state is string else state | \
    tojson }}; {{ instructions if instructions is string else instructions | tojson }}\
    {% for o in options %};{{ o.label }}/{{ o.key }}/{{ o.description }}{% endfor %}\
    {% if questions %};{% for q in questions %}{{ q.id }}{{ q.options | length }}{% endfor %}{% endif %}>";

/// The prompts of the questions of a request, each with the tokens of its
/// labels.
fn prompts(decider: &Decider, request: &Json) -> Vec<(String, Vec<Vec<u32>>)> {
    let questions = asked(decider, request).unwrap();
    let state = request.get("state").unwrap();
    let state = match decider.family {
        Family::H2oLightning => decider.h2o_state(state).unwrap(),
        _ => state.clone(),
    };
    let mut all = Vec::new();
    for question in &questions {
        for turned in decider.turns(question) {
            let own = decider.labeled(&state, &questions, question, *turned, &[]);
            let own = own.unwrap();
            // What a request says is no control token.
            let starts = own.prompt.tokens().iter().filter(|&&token| token == 1);
            assert_eq!(starts.count(), 1);
            all.push((text(decider, own.prompt.tokens()), own.labels));
        }
    }
    all
}

/// The token of a character.
fn letter(c: char) -> u32 {
    3 + c as u32
}

#[test]
fn options_have_labels() {
    let text = |prompts: &[(String, Vec<Vec<u32>>)]| -> Vec<String> {
        prompts.iter().map(|(text, _)| text.clone()).collect()
    };
    // Codes that are a token, with every question in each prompt.
    let nimble = decider(Family::Nimble, Some(LABELED), &[]).unwrap();
    let all = prompts(&nimble, &request(REQUEST));
    assert_eq!(
        text(&all),
        [
            "<s>choice one: {\"b\": 1, \"a\": [true, \"<s>\"]}; which <<clef:sep>>?;A/z/None\
             ;B/a/first;C/m/{'y': 1, 'x': 2};one3two2three3>",
            "<s>noul two: {\"b\": 1, \"a\": [true, \"<s>\"]}; {\"b\": 1, \"a\": 2};A/false/no\
             ;B/true/yes;one3two2three3>",
            "<s>score three: {\"b\": 1, \"a\": [true, \"<s>\"]}; how much;A/0/none;B/1/some\
             ;C/2/all;one3two2three3>",
        ]
    );
    let codes = ['A', 'B', 'C'].map(|code| vec![letter(code)]);
    assert_eq!(all[0].1, codes);
    assert_eq!(all[1].1, codes[..2]);
    // Twenty-six letters and one pair of them.
    assert_eq!(nimble.most_options(), 27);
    assert_eq!(nimble.labels[26].text, "AB");
    let many = |n: usize| {
        let keys: Vec<String> = (0..n).map(|key| format!("\"k{key:02}\": null")).collect();
        request(&format!(
            r#"{{"state": 1.0, "questions": {{"q": {{"type": "choice", "instructions": "i",
                "criteria": {{{}}}}}}}}}"#,
            keys.join(", ")
        ))
    };
    assert!(prompts(&nimble, &many(27))[0].0.contains(";AB/k26/None"));
    assert!(asked(&nimble, &many(28)).is_err());

    // Lev reads every object in the order of its keys, a choice in both
    // orders, and rates a noul on a scale.
    let lev = decider(Family::Lev, Some(LABELED), &[]).unwrap();
    let all = prompts(&lev, &request(REQUEST));
    assert_eq!(
        text(&all),
        [
            "<s>choice one: {\"a\": [true, \"<s>\"], \"b\": 1}; which <<clef:sep>>?;A/z/None\
             ;B/a/first;C/m/{'x': 2, 'y': 1}>",
            "<s>choice one: {\"a\": [true, \"<s>\"], \"b\": 1}; which <<clef:sep>>?;A/m/{'x': 2, \
             'y': 1};B/a/first;C/z/None>",
            "<s>noul two: {\"a\": [true, \"<s>\"], \"b\": 1}; {\"a\": 2, \"b\": 1};A/false/no\
             ;B/true/yes>",
            "<s>score three: {\"a\": [true, \"<s>\"], \"b\": 1}; how much;A/0/none;B/1/some\
             ;C/2/all>",
        ]
    );
    let scale: Vec<Vec<u32>> = ('A'..='I').map(|code| vec![letter(code)]).collect();
    assert_eq!(all[2].1, scale);
}

/// D1 says yes or no in any spelling that is a token, a digit, or a code.
#[test]
fn d1_has_labels_for_each_kind_of_question() {
    let d1 = decider(Family::Lfm2D1, Some(LABELED), &[]).unwrap();
    let ask = |kind: &str, criteria: &str| {
        let request = request(&format!(
            r#"{{"state": null, "questions": {{"q": {{"type": "{kind}", "instructions": "i",
                "criteria": {criteria}}}}}}}"#
        ));
        asked(&d1, &request).unwrap().remove(0)
    };
    let labels = |question: &Question, wide| labels::d1(d1.model().tokenizer(), question, wide);
    let texts = |labels: &[Label]| -> Vec<String> {
        labels.iter().map(|label| label.text.clone()).collect()
    };
    // The spelling with a space counts as well.
    let code = |c: char| match c {
        'A' => vec![letter(c), 260],
        _ => vec![letter(c)],
    };
    let two = labels(&ask("choice", r#"{"one": 1, "two": 2}"#), false).unwrap();
    assert_eq!(texts(&two), ["A", "B"]);
    assert_eq!(two[0].tokens, code('A'));
    assert_eq!(two[1].tokens, code('B'));
    // Keys that are letters are their own codes. One that comes twice gets
    // another.
    let own = labels(&ask("choice", r#"{"b": 1, "A": 2, "b": 3}"#), false).unwrap();
    assert_eq!(texts(&own), ["b", "A", "B"]);
    // More than twenty-six have numbers, which are no tokens here, or pairs.
    let keys = |n: usize| {
        let keys: Vec<String> = (0..n).map(|key| format!("\"k{key}\": {key}")).collect();
        ask("choice", &format!("{{{}}}", keys.join(", ")))
    };
    let many = labels(&keys(53), false).unwrap();
    assert_eq!((&*many[0].text, &*many[25].text), ("A", "Z"));
    assert_eq!((&*many[26].text, &*many[52].text), ("a", "AB"));
    assert!(labels(&keys(54), false).is_err());
    let wide = labels(&keys(28), true).unwrap();
    assert_eq!((&*wide[26].text, &*wide[27].text), ("a", "AB"));
    let levels = labels(&ask("score", r#"["low", "high"]"#), false).unwrap();
    assert_eq!(texts(&levels), ["0", "1"]);
    assert_eq!(levels[1].tokens, [letter('1')]);
    // No token of this vocabulary says yes.
    assert!(labels(&ask("noul", "{}"), false).is_err());
    let prompt = d1.labeled(&Json::Null, &[], &ask("score", "[1, 2]"), false, &[]);
    let prompt = text(&d1, prompt.unwrap().prompt.tokens());
    assert_eq!(prompt, "<s>score q: null; i;0/0/1;1/1/2>");
}

/// H2O Lightning reads JSON as Python writes it, and no names of tokens.
#[test]
fn h2o_reads_texts() {
    let h2o = decider(Family::H2oLightning, Some(LABELED), &[]).unwrap();
    let request = request(
        r#"{"state": {"a": [1.0, "\u00e9<s>"], "b": null}, "questions": {
            "one": {"instructions": {"x": ["\u00e9", 2]}, "criteria": {"<s>k": {"d": [1, 2]}, "l ": null}},
            "two": {"type": "score", "criteria": [null, "a</s>", "b \n"]},
            "three": {"type": "noul", "instructions": null, "criteria": {"yes": "  ", "false": [], "no": 1}}}}"#,
    );
    let all = prompts(&h2o, &request);
    let state = "{\"a\":[1.0,\"\u{e9}\\u003cs\\u003e\"],\"b\":null}";
    let expected = [
        format!(
            "<s>choice : {state}; {{\n \"x\": [\n  \"\\u00e9\",\n  2\n ]\n}}\
             ;1/\\u003cs\\u003ek/{{\"d\": [1, 2]}};2/l /l>"
        ),
        format!("<s>score : {state}; ;1/0/null;2/1/a\\u003c/s\\u003e;b/2/b>"),
        format!("<s>noul : {state}; null;1/true/  ;2/false/[]>"),
    ];
    for ((got, _), expected) in all.iter().zip(&expected) {
        assert_eq!(got, expected);
    }
    // The labels are those of the file.
    assert_eq!(all[0].1, [[letter('1')], [letter('2')]]);
    assert_eq!(all[1].1[2], [letter('b')]);
    assert_eq!(h2o.most_options(), 4);

    // The middle of a long state is left out.
    let long: String = (0..40_000)
        .map(|at| char::from(b'a' + (at % 23) as u8))
        .collect();
    let Json::String(short) = h2o.h2o_state(&Json::string(&long)).unwrap() else {
        panic!("a text")
    };
    assert_eq!(
        short,
        format!("{}\n...\n{}", &long[..16_000], &long[24_000..])
    );
    let whole = Json::string(&long[..32_000]);
    assert_eq!(h2o.h2o_state(&whole).unwrap(), whole);
}

/// Nemotron Decision reads one JSON object, cut in two after the state. The
/// names of special tokens in a request are text to it.
#[test]
fn nemotron_reads_an_object_in_two_parts() {
    let template = "{% if decision_part == 'state' %}<s>{% endif %}{{ decision_part }}|\
        {{ decision_content }}{% if decision_part != 'state' %}</s>{% endif %}";
    let nemotron = decider(Family::Nemotron, Some(template), &[]).unwrap();
    let request = request(
        r#"{"state": {"b": 1.0, "a": "<s> </s> <unk> \u00e9"}, "questions": {
            "one": {"type": "choice", "instructions": null, "criteria": {"z": null, "a": [1, true]}},
            "two": {"type": "noul", "instructions": {"b": 1}, "criteria": {"true": "\udb80\udc00so"}},
            "three": {"type": "score", "instructions": "", "criteria": ["none", 2, null]}}}"#,
    );
    let questions = asked(&nemotron, &request).unwrap();
    let state = r#"<s>state|{"state": {"b": 1.0, "a": "<s> </s> <unk> é"}<unk>question|, "#;
    let expected = [
        r#""question": null, "options": [{"code": "1", "label": "z", "meaning": null}, {"code": "2", "label": "a", "meaning": [1, true]}]}</s>"#,
        r#""question": {"b": 1}, "options": [{"code": "1", "label": "false", "meaning": "No, the condition does not hold."}, {"code": "2", "label": "true", "meaning": "so"}]}</s>"#,
        r#""question": "", "options": [{"code": "1", "label": "0", "meaning": "none"}, {"code": "2", "label": "1", "meaning": 2}, {"code": "b", "label": "2", "meaning": null}]}</s>"#,
    ];
    for (question, expected) in questions.iter().zip(expected) {
        let own = nemotron.labeled(request.get("state").unwrap(), &[], question, false, &[]);
        let own = own.unwrap();
        let tokens = own.prompt.tokens();
        assert_eq!(text(&nemotron, tokens), state.to_string() + expected);
        // Each of these is a token once, where the template or the program
        // has put it.
        for special in 0..3 {
            let places = tokens.iter().filter(|&&token| token == special);
            assert_eq!(places.count(), 1);
        }
        assert_eq!(tokens.last(), Some(&2));
        assert_eq!(own.labels.len(), question.options.len());
        assert_eq!(own.labels[0], [letter('1')]);
    }
    // Longer than what the model was made for, and a template that writes the
    // last token twice, or not at all.
    let long = Json::string("s".repeat(4096));
    let ask = |of: &Decider, state: &Json| of.labeled(state, &[], &questions[0], false, &[]);
    assert!(ask(&nemotron, &long).is_err());
    for template in ["{{ decision_content }}</s>", "{{ decision_content }}"] {
        let other = decider(Family::Nemotron, Some(template), &[]).unwrap();
        assert!(ask(&other, &Json::Null).is_err());
    }
}

/// D1's template, laid out as the real one is, with less text.
const PACKED: &str = "<|startoftext|><|im_start|>user\n{% for image in images %}{{ image }}\
    {% endfor %}{% if state is not none %}{{ state if state is string else state | tojson }}\
    {{ '\n\n\nQUESTION:\n' }}{% endif %}{{ instructions }}{% for o in options %};{{ o.label }}/\
    {{ o.key }}/{{ o.description }}{% endfor %}{{ '<|im_end|>\n<|im_start|>assistant\n' }}A";

const TYPED: &str = r#"{"state": {"b": 1.0, "a": "<s>"}, "questions": {
    "one": {"type": "choice", "instructions": {"x": [true, null, "it's"]},
            "criteria": {"first": null, "k<s>": "", "m": {"y": 1, "x": 2.0}}},
    "two": {"type": "noul", "instructions": "so </s>?", "criteria": {"true": ["</s>"]}},
    "three": {"type": "score", "instructions": "how much", "criteria": ["none", 1.5, null]},
    "all": {"type": "choice", "multiple": true, "instructions": "which",
            "criteria": {"a b": null, "\"q\"": "why <s>"}},
    "few": {"type": "number", "instructions": "n", "range": [0, 9], "step": 1, "unit": "<s>m"},
    "many": {"type": "number", "instructions": "n", "range": [-1, 2.5], "step": 0.25}}}"#;

/// The text of a question, and where it is answered: the line up to there, and
/// how many answers there are.
type Group = (String, Vec<(String, usize)>);

/// The questions of a request to D1 on LFM3 as they stand in one prompt, after
/// the text that all of them read.
fn packed(decider: &Decider, request: &Json) -> (String, Vec<Group>) {
    let questions = asked(decider, request).unwrap();
    let state = request.get("state").unwrap();
    let parts = questions.iter().map(|own| decider.d1_part(state, own, &[]));
    let parts: Vec<d1::Part> = parts.collect::<Result<_>>().unwrap();
    let shared = decider.d1_state(state, &questions[0], &parts[0], &[]);
    let packed = decider.d1_packed(&shared.unwrap(), &parts).unwrap();
    let tokens = packed.prompt.tokens();
    let mut start = packed.shared;
    let groups = packed.ends.iter().map(|&end| {
        let own = packed
            .places
            .iter()
            .filter(|(at, _)| (start..end).contains(at));
        let places = own.map(|(at, labels)| {
            let before = text(decider, &tokens[start..at + 1]);
            let line = before.rsplit('\n').next().unwrap_or_default().to_string();
            (line, labels.len())
        });
        let group = (text(decider, &tokens[start..end]), places.collect());
        start = end;
        group
    });
    let groups = groups.collect();
    (text(decider, &tokens[..packed.shared]), groups)
}

/// The questions of a request to D1 on LFM3 follow one state. They are written
/// as Python wrote them, and names of control tokens are broken in two.
#[test]
fn questions_of_d1_follow_one_state() {
    let d1 = decider(Family::Lfm3D1, Some(PACKED), &[]).unwrap();
    let (state, groups) = packed(&d1, &request(TYPED));
    assert_eq!(
        state,
        "<|startoftext|><|im_start|>user\n{\"b\": 1.0, \"a\": \"<\u{200b}s>\"}\n\n\nQUESTION:\n"
    );
    let end = "<|im_end|>\n<|im_start|>assistant\nA";
    let last = |count: usize| vec![("A".to_string(), count)];
    let expected = [
        (
            "{'x': [True, None, \"it's\"]};A/first/None;B/k<\u{200b}s>/;C/m/{'y': 1, 'x': 2.0}"
                .to_string()
                + end,
            last(3),
        ),
        (
            "QUESTION:\nso <\u{200b}/s>?;true/true/['<\u{200b}/s>'];false/false/None".to_string()
                + end,
            last(2),
        ),
        (
            "QUESTION:\nhow much;0/0/none;1/1/1.5;2/2/None".to_string() + end,
            last(3),
        ),
        (
            "QUESTION:\nwhich\n\nOptions:\n\"a b\": a b\n\"\\\"q\\\"\": why <\u{200b}s>\n\n\
             Reply with yes or no for each option."
                .to_string()
                + end
                + "\"a b\":\n\"\\\"q\\\"\":",
            vec![
                ("A\"a b\":".to_string(), 2),
                ("\"\\\"q\\\"\":".to_string(), 2),
            ],
        ),
        (
            "QUESTION:\nn\n\nEstimate from 0 to 9 <\u{200b}s>m, in steps of 1. Reply with the \
             number only."
                .to_string()
                + end,
            last(10),
        ),
        (
            "QUESTION:\nn\n\nEstimate from -1 to 2.5 on 15 equally spaced values, step 0.25: A \
             is -1, O is 2.5. Reply with the code only."
                .to_string()
                + end,
            last(15),
        ),
    ];
    assert_eq!(groups.len(), expected.len());
    for (got, expected) in groups.iter().zip(&expected) {
        assert_eq!(got, expected);
    }
    // Without a state there is no header.
    let plain = r#"{"state": null, "questions": {
        "one": {"type": "noul", "instructions": "a"}, "two": {"type": "noul", "instructions": "b"}}}"#;
    let (state, groups) = packed(&d1, &request(plain));
    assert_eq!(state, "<|startoftext|><|im_start|>user\n");
    let asks = |what: &str| format!("{what};true/true/None;false/false/None{end}");
    let texts = groups.iter().map(|(text, _)| text.clone());
    assert!(texts.eq([asks("a"), asks("b")]));
}

/// Boxes have a line for each of their outputs. The token of a colon may have
/// the line break after it, and then the last one gets a line break too.
#[test]
fn boxes_are_answered_line_by_line() {
    let ask = r#"{"state": "s", "questions": {
        "one": {"type": "box", "instructions": "where"},
        "two": {"type": "boxes", "instructions": "where", "max": 2},
        "all": {"type": "boxes", "instructions": "where"}}}"#;
    let end = "<|im_end|>\n<|im_start|>assistant\nA";
    let legend = "Each edge is a code on a 128-value scale: A is 0 (top or left), DX is 1 \
        (bottom or right). Values are equally spaced.";
    let lines = |number: &str| {
        let names = ["present", "top", "bottom", "left", "right"];
        let lines = names.map(|name| format!("{name}{number}:"));
        lines.join("\n")
    };
    for (family, more) in [(Family::Lfm3D1, ""), (Family::Lfm3D1Omni, "\n")] {
        let d1 = decider(family, Some(PACKED), &[]).unwrap();
        let (_, groups) = packed(&d1, &request(ask));
        assert_eq!(
            groups[0].0,
            format!(
                "where\n\nPresence is yes or no. {legend} Reply with yes or no at present, then \
                 one code at top, bottom, left and right.{end}{}",
                lines("")
            )
        );
        assert_eq!(
            groups[1].0,
            format!(
                "QUESTION:\nwhere\n\nEvery one of them, 16 at most, in reading order (left edge, \
                 then top). Present k is yes when there are at least k. {legend} Reply with yes \
                 or no at each present, then its top, bottom, left and right.{end}{}\n{}{more}",
                lines(" 1"),
                lines(" 2")
            )
        );
        assert!(groups[2].0.ends_with(&format!("\n{}", lines(" 16"))));
        for ((_, places), count) in groups.iter().zip([1, 2, 16]) {
            let counts = places.iter().map(|(_, labels)| *labels);
            let expected = (0..count).flat_map(|_| [2, 128, 128, 128, 128]);
            assert!(counts.eq(expected));
        }
    }
    // Where numbers up to 999 are tokens, edges are thousandths. Without
    // enough codes either, there are no boxes.
    let d1 = decider(Family::Lfm3D1, Some(PACKED), &[]).unwrap();
    let numbers = |values: &[f64]| labels::numbers(d1.model().tokenizer(), values.iter().copied());
    assert_eq!(
        numbers(&[3.0, 7.0000001]),
        Some(vec![vec![letter('3')], vec![letter('7')]])
    );
    for other in [10.0, -1.0, 0.5, 1e16, f64::NAN] {
        assert_eq!(numbers(&[1.0, other]), None);
    }
}

/// Up to sixteen questions of D1 share a prompt, fewer if they are read at
/// many places or do not fit, and as many as a request says.
#[test]
fn sets_of_questions_have_a_size() {
    let mut d1 = decider(Family::Lfm3D1, Some(PACKED), &[]).unwrap();
    let ask = |count: usize, words: usize, more: &str| {
        let words = "s".repeat(words);
        let own = (0..count)
            .map(|at| format!(r#""q{at:02}": {{"type": "noul", "instructions": "{words}"}}"#));
        let own: Vec<String> = own.collect();
        request(&format!(
            r#"{{"state": "s", {more}"questions": {{{}}}}}"#,
            own.join(", ")
        ))
    };
    let alone = ask(1, 1, "");
    let (state, groups) = packed(&d1, &ask(2, 1, ""));
    let len = |text: &str| d1.model().tokenizer().encode(text, false, false).len();
    let (state, first, later) = (len(&state), len(&groups[0].0), len(&groups[1].0));
    assert_eq!(later, first + "QUESTION:\n".len());
    let total = |sets: &[usize]| -> usize {
        let sets = sets
            .iter()
            .map(|&count| state + first + (count - 1) * later);
        sets.sum()
    };
    for (request, sets) in [
        (alone, &[1][..]),
        (ask(16, 1, ""), &[16]),
        (ask(18, 1, ""), &[16, 2]),
        (ask(5, 1, r#""set_size": 2, "#), &[2, 2, 1]),
        (ask(5, 1, r#""set_size": 40, "#), &[5]),
    ] {
        let decisions = d1.answer(&request).unwrap();
        assert_eq!(decisions.input_tokens, total(sets));
        let Json::Object(answers) = decisions.answers else {
            panic!("no answers");
        };
        for (_, answer) in answers {
            let noul = answer.get("noul").and_then(Json::as_f64).unwrap();
            assert!((0.0..=1.0).contains(&noul));
        }
    }
    // Two that do not fit together, and one that does not fit.
    let decisions = d1.answer(&ask(2, 2100, "")).unwrap();
    assert_eq!(decisions.input_tokens, total(&[1, 1]) + 2 * 2099);
    assert!(d1.answer(&ask(1, 4100, "")).is_err());
    assert!(d1.answer(&ask(2, 2100, r#""set_size": 2, "#)).is_err());
    // Three with a hundred places each.
    let options: Vec<String> = (0..100).map(|key| format!("\"{key}\": null")).collect();
    let several = |more: &str| {
        let own = ["a", "b", "c"].map(|id| {
            format!(
                r#""{id}": {{"type": "choice", "multiple": true, "instructions": "i",
                    "criteria": {{{}}}}}"#,
                options.join(", ")
            )
        });
        request(&format!(
            r#"{{"state": "s", {more}"questions": {{{}}}}}"#,
            own.join(", ")
        ))
    };
    let decisions = d1.answer(&several("")).unwrap();
    let choices = decisions
        .answers
        .get("c")
        .and_then(|c| c.get("probabilities"));
    assert!(matches!(choices, Some(Json::Object(shares)) if shares.len() == 100));
    assert!(d1.answer(&several(r#""set_size": 3, "#)).is_err());
    assert!(d1.answer(&several(r#""set_size": 2, "#)).is_ok());
}

/// D1 on LFM3 reads a score at the middle of its shares and says nothing about
/// what it does not know, as a request wants it.
#[test]
fn a_request_says_how_d1_answers() {
    let read = |text: &str| reading(Family::Lfm3D1, &request(text));
    let own = read("{}").unwrap();
    assert_eq!((own.score, own.abstain_below), (Readout::Median, None));
    let own = read(r#"{"score_readout": "argmax", "abstain_below": 1, "set_size": 3}"#).unwrap();
    assert_eq!(
        (own.score, own.abstain_below),
        (Readout::Likeliest, Some(1.0))
    );
    assert_eq!(own.set_size, Some(3));
    for bad in [
        r#"{"score_readout": "best"}"#,
        r#"{"score_readout": 1}"#,
        r#"{"abstain_below": 0}"#,
        r#"{"abstain_below": 1.5}"#,
        r#"{"abstain_below": "a"}"#,
        r#"{"set_size": 0}"#,
        r#"{"set_size": 1.5}"#,
    ] {
        assert!(read(bad).is_err(), "{bad}");
        // The others have one way only.
        assert!(reading(Family::Clef, &request(bad)).is_err(), "{bad}");
    }
    let none = request(r#"{"score_readout": null}"#);
    assert_eq!(reading(Family::Clef, &none).unwrap().score, Readout::Mean);

    let question = |kind, options: &[(&str, &str)]| Question {
        kind,
        options: options
            .iter()
            .map(|(key, about)| (key.to_string(), request(about)))
            .collect(),
        ..Question::default()
    };
    let score = question(
        QuestionKind::Score,
        &[("0", "1"), ("1", "1"), ("2", "1"), ("3", "1")],
    );
    let shares = [0.4, 0.05, 0.25, 0.3];
    for (text, expected) in [("mean", 1.45), ("median", 2.0), ("argmax", 0.0)] {
        let reading = read(&format!(r#"{{"score_readout": "{text}"}}"#)).unwrap();
        let answer = answer::format(Family::Lfm3D1, &score, &shares, &reading).unwrap();
        let got = answer.get("score").and_then(Json::as_f64).unwrap();
        assert!((got - expected).abs() < 1e-12, "{text}: {got}");
        // How sure it is, is the largest share.
        assert_eq!(answer.get("confidence").and_then(Json::as_f64), Some(0.4));
    }

    // The option that says so, with its key or its description.
    let answered = |options: &[(&str, &str)], shares: &[f64], least: f64| {
        let question = question(QuestionKind::Choice, options);
        let reading = read(&format!(r#"{{"abstain_below": {least}}}"#)).unwrap();
        let answer = answer::format(Family::Lfm3D1, &question, shares, &reading).unwrap();
        let sure = answer.get("confidence").and_then(Json::as_f64).unwrap();
        let choice = answer
            .get("choice")
            .and_then(Json::as_str)
            .unwrap()
            .to_string();
        (choice, sure)
    };
    let own = [
        ("a", "null"),
        ("b", "null"),
        ("c", "\"\\n I don\\u2019t KNOW the answer!. \""),
    ];
    // One of the others has six tenths of what both have.
    let shares = [0.45, 0.3, 0.25];
    assert_eq!(answered(&own, &shares, 0.59), ("a".into(), 0.45));
    assert_eq!(answered(&own, &shares, 0.61), ("c".into(), 0.25));
    let own = [("I do not know", "\"\""), ("b", "null"), ("c", "\"i do\"")];
    assert_eq!(
        answered(&own, &[0.1, 0.4, 0.5], 0.9),
        ("I do not know".into(), 0.1)
    );
    // Without such an option the likeliest is the answer.
    let own = [("a", "null"), ("I don't know", "\"other\""), ("c", "null")];
    assert_eq!(answered(&own, &[0.1, 0.4, 0.5], 0.9), ("c".into(), 0.5));
}

/// Answers that are read from labels, against the logits after each prompt.
#[test]
fn labels_are_answers() {
    let more = [
        ("temperature.choice.small", 2.0),
        ("temperature.noul", 0.5),
        ("temperature.score.3_5", 3.0),
        ("score_bias.3.2", 0.25),
    ];
    for family in [Family::Lev, Family::GraniteSwitch] {
        let mut decider = decider(family, Some(LABELED), &more).unwrap();
        let request = request(REQUEST);
        let scores: Vec<Vec<f64>> = prompts(&decider, &request)
            .iter()
            .map(|(text, labels)| {
                let tokens = decider.model().tokenizer().encode(&text[3..], false, false);
                let tokens = [vec![1], tokens].concat();
                let model = Arc::clone(decider.model());
                let mut session = Session::unchecked(model, SessionConfig::default()).unwrap();
                session.eval(&tokens).unwrap();
                let logits = session.logits();
                let labels = labels.iter();
                labels
                    .map(|label| f64::from(logits[label[0] as usize]))
                    .collect()
            })
            .collect();
        let shares = |scores: &[f64], temperature: f64| -> Vec<f64> {
            let parts = scores.iter().map(|score| (score / temperature).exp());
            let parts: Vec<f64> = parts.collect();
            let sum: f64 = parts.iter().sum();
            parts.iter().map(|part| part / sum).collect()
        };
        let answers = decider.answer(&request).unwrap().answers;
        let shown = |id: &str| -> Vec<f64> {
            let answer = answers.get(id).unwrap();
            match answer.get("probabilities") {
                Some(Json::Object(shares)) => {
                    let shares = shares.iter().map(|(_, share)| share.as_f64());
                    shares.map(Option::unwrap).collect()
                }
                _ => vec![answer.get("noul").and_then(Json::as_f64).unwrap()],
            }
        };
        let near = |id: &str, expected: &[f64]| {
            let got = shown(id);
            assert_eq!(got.len(), expected.len());
            for (got, expected) in got.iter().zip(expected) {
                assert!(
                    (got - expected).abs() < 1e-5,
                    "{family:?} {id}: {got} and {expected}"
                );
            }
        };
        let score = [
            &scores[scores.len() - 1][..2],
            &[scores[scores.len() - 1][2] + 0.25],
        ];
        near(
            "three",
            &shares(
                &score.concat(),
                if family == Family::Lev { 1.0 } else { 3.0 },
            ),
        );
        if family == Family::Lev {
            // Asked twice, the second time from the last option to the first,
            // and rated on a scale.
            let (one, turned) = (shares(&scores[0], 2.0), shares(&scores[1], 2.0));
            let both = one.iter().zip(turned.iter().rev());
            near(
                "one",
                &both.map(|(a, b)| (a + b) / 2.0).collect::<Vec<f64>>(),
            );
            let rated = shares(&scores[2], 0.5);
            let parts = rated.iter().enumerate();
            near(
                "two",
                &[parts.map(|(at, share)| at as f64 / 8.0 * share).sum()],
            );
        } else {
            // Yes is the first option.
            near("one", &shares(&scores[0], 1.0));
            near("two", &shares(&scores[1], 0.5)[..1]);
        }
    }
}

/// The images of a request go where the template has their markers, and all
/// else stays as it is without them.
#[test]
fn images_go_in_front_of_the_state() {
    let mut decider = decider(Family::Clef, Some(JOINT), &[]).unwrap();
    let request = request(REQUEST);
    let questions = asked(&decider, &request).unwrap();
    let state = prepared(request.get("state").unwrap());
    let media = |rows: usize, id| {
        let values = (0..rows * 8).map(|at| (at as f32 * 0.7 + id as f32).sin());
        Arc::new(Media::new(values.collect(), 8, Layout::Line, id).unwrap())
    };
    // One of them has two pieces of media in markup.
    let attachments = [
        Attachment::new(vec![Piece::Media(media(3, 1))]),
        Attachment::new(vec![
            Piece::Markup("<s>".to_string()),
            Piece::Media(media(2, 2)),
            Piece::Markup("</s>".to_string()),
            Piece::Media(media(4, 3)),
        ]),
    ];
    let (plain, asked) = decider.prompt(&state, &questions, &[]).unwrap();
    let (prompt, shifted) = decider.prompt(&state, &questions, &attachments).unwrap();
    let starts = prompt.media().iter().map(|own| own.start);
    let starts: Vec<usize> = starts.collect();
    let first = starts[0];
    assert_eq!(starts, [first, first + 4, first + 7]);
    // `<s>` and `</s>`, and what the template has after the images.
    let (own, end) = (prompt.tokens(), first + 11);
    assert_eq!((own[first + 3], own[first + 6]), (1, 2));
    let more = prompt.len() - plain.len();
    assert_eq!(text(&decider, &own[end..first + more]), "!");
    assert_eq!(own[..first], plain.tokens()[..first]);
    assert_eq!(own[first + more..], plain.tokens()[first..]);
    for (asked, shifted) in asked.iter().zip(&shifted) {
        let spans = |asked: &Asked| [&[asked.text.clone()][..], &asked.options].concat();
        let moved = spans(asked);
        let moved = moved.iter().map(|span| span.start + more..span.end + more);
        assert!(moved.eq(spans(shifted)));
    }
    // The answers depend on them.
    let without = decider.session.decide(&plain, &asked).unwrap();
    let with = decider.session.decide(&prompt, &shifted).unwrap();
    assert_eq!(without.len(), with.len());
    assert!(without.iter().zip(&with).any(|(a, b)| (a - b).abs() > 1e-4));

    // A template that leaves them out does not go unnoticed.
    let silent = JOINT.replace("{{ image }}", "");
    let decider = self::decider(Family::Clef, Some(&silent), &[]).unwrap();
    assert!(decider.prompt(&state, &questions, &attachments).is_err());
}

#[test]
fn files_are_taken_out_of_the_state() {
    let wav = base64(&wav::write(&[0.5, -0.5], 16_000));
    let png = "data:image/png;base64,iVBORw==";
    let request = request(&format!(
        r#"{{"files": ["data:audio/wav;base64,{wav}", "{png}"],
             "images": ["data:image/jpeg;base64,AAEC"], "videos": [], "audio": null,
             "state": {{"messages": [
                {{"role": "user", "content": [
                    {{"type": "text", "text": "a"}},
                    {{"type": "input_audio", "input_audio": {{"data": "{wav}"}}}},
                    {{"type": "image_url", "image_url": {{"url": "{png}"}}}},
                    {{"type": "image_url"}}]}},
                {{"role": "user", "content": "text"}}, 3], "more": 1}}}}"#
    ));
    // As they come, or with the images first.
    let [(state, files), (_, images_first)] =
        [Family::OpenJev, Family::Clef].map(|family| without_files(family, &request).unwrap());
    let sizes = |files: &[File]| -> Vec<(bool, usize)> {
        let sizes = files.iter().map(|file| match file {
            File::Image(bytes) => (true, bytes.len()),
            File::Sound(sound) => (false, sound.samples.len()),
        });
        sizes.collect()
    };
    let (sound, large, small) = ((false, 2), (true, 4), (true, 3));
    assert_eq!(sizes(&files), [sound, large, small, sound, large]);
    let sorted = [large, small, large, sound, sound];
    assert_eq!(sizes(&images_first), sorted);
    // A part that has no file in it is as any other.
    let rest = r#"{"messages": [{"role": "user", "content": [{"type": "text", "text": "a"},
        {"type": "image_url"}]}, {"role": "user", "content": "text"}, 3], "more": 1}"#;
    assert_eq!(state, self::request(rest));

    // The messages may be the state.
    let request = self::request(&format!(
        r#"{{"state": [{{"content": [{{"type": "image_url", "image_url": "{png}"}}]}}]}}"#
    ));
    let (state, files) = without_files(Family::Clef, &request).unwrap();
    assert_eq!(
        (state, files.len()),
        (self::request(r#"[{"content": []}]"#), 1)
    );

    // Without encoders there is nothing to read them with.
    let mut decider = decider(Family::Clef, Some(JOINT), &[]).unwrap();
    let Json::Object(mut members) = request else {
        panic!("an object")
    };
    let questions = self::request(r#"{"q": {"type": "noul", "instructions": "i"}}"#);
    members.push(("questions".to_string(), questions));
    let answer = decider.answer(&Json::Object(members));
    assert!(matches!(answer, Err(Error::Unsupported(_))));

    let many = format!(
        r#"{{"images": [{}]}}"#,
        vec![format!("\"{png}\""); 9].join(", ")
    );
    for bad in [
        r#"{"images": 3}"#,
        r#"{"images": [3]}"#,
        r#"{"images": ["iVBORw=="]}"#,
        r#"{"images": ["https://example.com/a.png"]}"#,
        r#"{"files": ["data:video/mp4;base64,AAEC"]}"#,
        r#"{"files": ["data:audio/wav;base64,AAEC"]}"#,
        r#"{"files": ["data:audio/wav;base64,?"]}"#,
        r#"{"videos": ["data:video/mp4;base64,AAEC"]}"#,
        r#"{"state": [{"content": [{"type": "image_url", "image_url": "*"}]}]}"#,
        r#"{"state": [{"content": [{"type": "input_audio", "input_audio": {}}]}]}"#,
        &many,
    ] {
        let request = self::request(bad);
        assert!(without_files(Family::Clef, &request).is_err(), "{bad}");
    }
}

#[test]
fn answers_follow_their_formulas() {
    let more = [
        ("temperature.choice", 2.0),
        ("temperature.choice.6_10", 0.5),
        ("temperature.noul.2", 4.0),
        ("score_bias.3.1", 0.5),
    ];
    let joint = decider(Family::Clef, Some(JOINT), &more).unwrap();
    let each = decider(Family::Decision2, Some(EACH), &more).unwrap();
    let question = |kind, keys: &[&str]| Question {
        id: "q".to_string(),
        kind,
        instructions: Json::Null,
        options: keys
            .iter()
            .map(|key| (key.to_string(), Json::Array(vec![Json::Null])))
            .collect(),
        ..Question::default()
    };
    let number = |answer: &Json, key: &str| answer.get(key).and_then(Json::as_f64).unwrap();
    let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} and {b}");

    let noul = question(QuestionKind::Noul, &["true", "false"]);
    let answer = answered(&joint, &noul, &[1.0, -1.0]).unwrap();
    near(number(&answer, "noul"), 1.0 / (1.0 + (-0.5f64).exp()));

    let choice = question(QuestionKind::Choice, &["a", "b", "c"]);
    let answer = answered(&joint, &choice, &[0.0, 2.0, 0.0]).unwrap();
    let (e, sum) = (1f64.exp(), 1f64.exp() + 2.0);
    assert_eq!(answer.get("choice").and_then(Json::as_str), Some("b"));
    near(number(answer.get("probabilities").unwrap(), "b"), e / sum);
    let third = 1.0 / 3.0;
    near(
        number(&answer, "confidence"),
        (e / sum - third) / (1.0 - third),
    );
    let answer = answered(&each, &choice, &[0.0, 2.0, 0.0]).unwrap();
    let (p, q) = (e / sum, 1.0 / sum);
    let entropy = -p * p.ln() - 2.0 * q * q.ln();
    near(number(&answer, "confidence"), 1.0 - entropy / 3f64.ln());
    // The first of equals, and no confidence in it.
    let answer = answered(&joint, &choice, &[1.0, 1.0, 1.0]).unwrap();
    assert_eq!(answer.get("choice").and_then(Json::as_str), Some("a"));
    near(number(&answer, "confidence"), 0.0);
    // Seven options have a temperature of their own.
    let seven = question(QuestionKind::Choice, &["a", "b", "c", "d", "e", "f", "g"]);
    let answer = answered(&joint, &seven, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    let share = 2f64.exp() / (2f64.exp() + 6.0);
    near(number(answer.get("probabilities").unwrap(), "a"), share);

    // The middle level is as likely as the others once its bias is added.
    let score = question(QuestionKind::Score, &["0", "1", "2"]);
    let answer = answered(&joint, &score, &[1.0, 0.5, 1.0]).unwrap();
    near(number(&answer, "score"), 1.0);
    let answer = answered(&joint, &score, &[f32::NEG_INFINITY, 0.0, 0.5]).unwrap();
    near(number(&answer, "score"), 1.5);
    near(number(&answer, "confidence"), 1.0 - 0.5 / (2.0 / 3.0));
    let legend = |answer: &Json| answer.get("legend").unwrap().get("1").cloned();
    assert_eq!(legend(&answer), Some(Json::Array(vec![Json::Null])));
    let answer = answered(&each, &score, &[1.0, 0.5, 1.0]).unwrap();
    assert_eq!(legend(&answer), Some(Json::string("[null]")));

    assert!(answered(&joint, &choice, &[f32::NAN, 0.0, 0.0]).is_err());
    assert!(answered(&joint, &choice, &[f32::INFINITY, 0.0, 0.0]).is_err());
}

#[test]
fn requests_with_faults_are_refused() {
    let mut joint = decider(Family::Clef, Some(JOINT), &[]).unwrap();
    let mut each = decider(Family::Decision2, Some(EACH), &[]).unwrap();
    let many: Vec<String> = (0..256).map(|key| format!("\"k{key}\": null")).collect();
    let many = format!(
        r#"{{"type": "choice", "instructions": "i", "criteria": {{{}}}}}"#,
        many.join(", ")
    );
    for question in [
        "3",
        r#"{"type": "noul"}"#,
        r#"{"type": "noul", "instructions": null}"#,
        r#"{"type": "noul", "instructions": {"type": "input_audio"}}"#,
        r#"{"type": "noul", "instructions": "i", "criteria": []}"#,
        r#"{"type": "choice", "instructions": "i"}"#,
        r#"{"type": "choice", "instructions": "i", "criteria": {}}"#,
        r#"{"type": "score", "instructions": "i", "criteria": ["a"]}"#,
        r#"{"type": "score", "instructions": "i", "criteria": {"a": 1}}"#,
        r#"{"type": "other", "instructions": "i"}"#,
        r#"{"instructions": "i"}"#,
        &many,
    ] {
        let request = request(&format!(
            r#"{{"state": "s", "questions": {{"q": {question}}}}}"#
        ));
        assert!(joint.answer(&request).is_err(), "{question}");
        assert!(each.answer(&request).is_err(), "{question}");
    }
    let good = r#""questions": {"q": {"type": "noul", "instructions": "i"}}"#;
    for (request, joint_takes, each_takes) in [
        (format!(r#"{{"state": "s", {good}}}"#), true, true),
        (format!(r#"{{"state": 5, {good}}}"#), true, false),
        (format!(r#"{{"state": null, {good}}}"#), false, false),
        (format!("{{{good}}}"), false, false),
        (r#"{"state": "s"}"#.to_string(), false, false),
        (
            r#"{"state": "s", "questions": {}}"#.to_string(),
            false,
            false,
        ),
        (r#"[1]"#.to_string(), false, false),
        (
            format!(r#"{{"state": "s", "images": ["data:"], {good}}}"#),
            false,
            false,
        ),
        (
            format!(r#"{{"state": "s", "images": [], {good}}}"#),
            true,
            true,
        ),
        (
            format!(r#"{{"state": "s", "files": 3, {good}}}"#),
            false,
            false,
        ),
        (
            format!(
                r#"{{"state": [{{"content": [{{"type": "image_url", "image_url": "x"}}]}}], {good}}}"#
            ),
            false,
            false,
        ),
        // A context of 4096 tokens.
        (
            format!(r#"{{"state": "{}", {good}}}"#, "s".repeat(5000)),
            false,
            false,
        ),
    ] {
        let request = self::request(&request);
        assert_eq!(joint.answer(&request).is_ok(), joint_takes, "{request:?}");
        assert_eq!(each.answer(&request).is_ok(), each_takes, "{request:?}");
    }
}

#[test]
fn files_with_faults_are_refused() {
    assert!(decider(Family::Clef, None, &[]).is_err());
    assert!(decider(Family::Clef, Some("{% if %}"), &[]).is_err());
    for more in [
        ("temperature.choice", 0.0),
        ("temperature.choice", -1.0),
        ("temperature.choice", f32::NAN),
        ("score_bias.1.0", 1.0),
        ("score_bias.3.3", 1.0),
        ("score_bias.300.1", 1.0),
        ("score_bias.x", 1.0),
    ] {
        assert!(
            decider(Family::Clef, Some(JOINT), &[more]).is_err(),
            "{more:?}"
        );
    }
    let llama = crate::testing::TinyModel::new("llama", crate::tensor::TensorType::F32);
    let llama = Arc::new(Model::from_bytes(llama.build()).unwrap());
    assert!(Decider::new(llama, SessionConfig::default()).is_err());
    // A template that writes too few spans, too many, or one that fails.
    let good = r#"{"state": "s", "questions": {"q": {"type": "noul", "instructions": "i"}}}"#;
    for template in [
        "no spans",
        "{{ sep }}{{ mark_question }}q",
        "{{ sep }}{{ mark_option }}o",
        "{{ sep }}{{ mark_question }}q{% for i in range(3) %}{{ sep }}{{ mark_option }}o{% endfor %}",
        "{{ raise_exception('no') }}",
    ] {
        for family in [Family::Clef, Family::Decision2] {
            let mut decider = decider(family, Some(template), &[]).unwrap();
            assert!(decider.answer(&request(good)).is_err(), "{template}");
        }
    }
    let twice = "{{ sep }}{{ mark_question }}q{{ sep }}{{ mark_question }}q";
    let mut decider = decider(Family::Clef, Some(twice), &[]).unwrap();
    assert!(decider.answer(&request(good)).is_err());
}
