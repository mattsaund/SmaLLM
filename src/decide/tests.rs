//! Requests, prompts and answers. Where the scores come from is checked in
//! `model/decide/tests.rs`.

use super::request::{questions, without_files};
use super::spans::prepared;
use super::*;
use crate::audio::wav;
use crate::gguf::testing::Builder;
use crate::media::Piece;
use crate::model::{Layout, Media};
use crate::testing::base64;

/// Every character is a token here, so prompts are long. These are more.
const WORDS: [&str; 3] = ["\u{2581}word", "\u{2581}A", "AB"];
const VOCAB: usize = 3 + 256 + WORDS.len();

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
/// head, and the other families are a Qwen3.
fn decider(family: Family, template: Option<&str>, more: &[(&str, f32)]) -> Result<Decider> {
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
            .bool("tokenizer.ggml.add_space_prefix", false);
    }
    let mut texts: Vec<String> = ["<unk>", "<s>", "</s>"].map(String::from).to_vec();
    texts.extend((0..256).map(|byte| format!("<0x{byte:02X}>")));
    texts.extend(WORDS.map(String::from));
    let texts: Vec<&[u8]> = texts.iter().map(|text| text.as_bytes()).collect();
    let mut types = vec![2, 3, 3];
    types.extend([6; 256]);
    types.extend([1; WORDS.len()]);
    builder
        .string("general.architecture", arch)
        .string("tokenizer.ggml.model", "llama")
        .strings("tokenizer.ggml.tokens", &texts)
        .f32s("tokenizer.ggml.scores", &[0.0; VOCAB])
        .i32s("tokenizer.ggml.token_type", &types);
    if let Some(template) = template {
        builder.string("tokenizer.chat_template.systemone", template);
    }
    for (key, value) in [
        ("context_length", 4096),
        ("embedding_length", 8),
        ("block_count", 1),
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
        ("decision.block_count", 0),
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
    let vocab = VOCAB as u64;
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

fn request(text: &str) -> Json {
    Json::parse(text).unwrap()
}

/// The questions of a request, as `decider` reads them.
fn asked(decider: &Decider, request: &Json) -> Result<Vec<Question>> {
    questions(decider.family, decider.most_options(), request)
}

/// The answer to a question whose options have these scores.
fn answered(decider: &Decider, question: &Question, scores: &[f32]) -> Result<Json> {
    let shares = decider.shares(question, scores, false)?;
    answer::format(decider.family, question, &shares)
}

/// The text of a span of a prompt. Spaces are bytes in this vocabulary.
fn text(decider: &Decider, tokens: &[u32]) -> String {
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
    let state = decider
        .state(request.get("state").unwrap().clone())
        .unwrap();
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
    let Json::String(short) = h2o.state(Json::string(&long)).unwrap() else {
        panic!("a text")
    };
    assert_eq!(
        short,
        format!("{}\n...\n{}", &long[..16_000], &long[24_000..])
    );
    let whole = &long[..32_000];
    assert_eq!(h2o.state(Json::string(whole)).unwrap(), Json::string(whole));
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
