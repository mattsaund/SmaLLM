//! Requests, prompts and answers. Where the scores come from is checked in
//! `model/decide/tests.rs`.

use super::*;
use crate::gguf::testing::Builder;

/// Every character is a token here, so prompts are long.
const VOCAB: usize = 3 + 256 + 1;

/// Clef's template, and Decision 2's, with less text around the spans.
const JOINT: &str = "{{ '<s>S' }}{{ sep }}{{ state if state is string else state | \
    tojson(separators=[',', ':']) }}{% for q in questions %}{{ sep }}{{ 'ID' }}{{ q.id }}{{ sep }}\
    {{ mark_question }}{{ q.instructions if q.instructions is string else q.instructions | \
    tojson(separators=[',', ':']) }}{{ sep }}{{ 'O' }}{% for o in q.options %}{{ sep }}\
    {{ mark_option }}{{ {'d': o.description, 'k': o.key} | tojson(separators=[',', ':']) }}\
    {{ sep }}{{ ';' }}{% endfor %}{% endfor %}";
const EACH: &str = "{% for q in questions %}{{ '<s>S' }}{{ state if state is string else state | \
    tojson }}{% for o in q.options %}{{ sep }}{{ '-' }}{{ sep }}{{ mark_option }}{{ o.key }}\
    {% endfor %}{{ sep }}{{ mark_question }}{{ q.instructions }}{% endfor %}";

/// A model of no blocks' worth of sense, with one block, whose head is small.
fn decider(joint: bool, template: Option<&str>, more: &[(&str, f32)]) -> Result<Decider> {
    let arch = if joint { "clef" } else { "vllm-decision2" };
    let mut builder = Builder::new();
    let mut texts: Vec<String> = ["<unk>", "<s>", "</s>"].map(String::from).to_vec();
    texts.extend((0..256).map(|byte| format!("<0x{byte:02X}>")));
    texts.push("\u{2581}word".to_string());
    let texts: Vec<&[u8]> = texts.iter().map(|text| text.as_bytes()).collect();
    let mut types = vec![2, 3, 3];
    types.extend([6; 256]);
    types.push(1);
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
    let names: &[&str] = match joint {
        true => &[
            "hidden_norm",
            "option_summary_norm",
            "field_norm",
            "option_norm",
        ],
        false => &["option_norm", "query_norm"],
    };
    for name in names {
        add(&format!("decision.{name}.weight"), &[8]);
        add(&format!("decision.{name}.bias"), &[8]);
    }
    if !joint {
        for name in ["key", "query", "query_mlp", "option_mlp"] {
            add(&format!("decision.{name}.weight"), &[8, 8]);
        }
        add("decision.option_mlp.bias", &[8]);
        add("decision.scorer_out.weight", &[8, 1]);
    } else {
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
    let mut decider = decider(true, Some(JOINT), &[]).unwrap();
    let request = request(REQUEST);
    let questions = decider.questions(&request).unwrap();
    let state = prepared(request.get("state").unwrap());
    let (tokens, asked) = decider.prompt(&state, &questions).unwrap();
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
    let mut decider = decider(false, Some(EACH), &[]).unwrap();
    let request = request(REQUEST);
    let questions = decider.questions(&request).unwrap();
    let state = prepared(request.get("state").unwrap());
    let mut total = 0;
    for question in &questions {
        let asked = std::slice::from_ref(question);
        let (tokens, spans) = decider.prompt(&state, asked).unwrap();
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
    let plain = decider.questions(&self::request(plain)).unwrap();
    assert_eq!(keys(&plain[0]), ["false", "true"]);
    let decisions = decider.answer(&request).unwrap();
    assert_eq!(decisions.input_tokens, total);
    let Json::Object(answers) = decisions.answers else {
        panic!("no answers");
    };
    let ids = answers.iter().map(|(id, _)| id.as_str());
    assert!(ids.eq(["one", "two", "three"]));
}

#[test]
fn answers_follow_their_formulas() {
    let more = [
        ("temperature.choice", 2.0),
        ("temperature.choice.6_10", 0.5),
        ("temperature.noul.2", 4.0),
        ("score_bias.3.1", 0.5),
    ];
    let joint = decider(true, Some(JOINT), &more).unwrap();
    let each = decider(false, Some(EACH), &more).unwrap();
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
    let answer = joint.format(&noul, &[1.0, -1.0]).unwrap();
    near(number(&answer, "noul"), 1.0 / (1.0 + (-0.5f64).exp()));

    let choice = question(QuestionKind::Choice, &["a", "b", "c"]);
    let answer = joint.format(&choice, &[0.0, 2.0, 0.0]).unwrap();
    let (e, sum) = (1f64.exp(), 1f64.exp() + 2.0);
    assert_eq!(answer.get("choice").and_then(Json::as_str), Some("b"));
    near(number(answer.get("probabilities").unwrap(), "b"), e / sum);
    let third = 1.0 / 3.0;
    near(
        number(&answer, "confidence"),
        (e / sum - third) / (1.0 - third),
    );
    let answer = each.format(&choice, &[0.0, 2.0, 0.0]).unwrap();
    let (p, q) = (e / sum, 1.0 / sum);
    let entropy = -p * p.ln() - 2.0 * q * q.ln();
    near(number(&answer, "confidence"), 1.0 - entropy / 3f64.ln());
    // The first of equals, and no confidence in it.
    let answer = joint.format(&choice, &[1.0, 1.0, 1.0]).unwrap();
    assert_eq!(answer.get("choice").and_then(Json::as_str), Some("a"));
    near(number(&answer, "confidence"), 0.0);
    // Seven options have a temperature of their own.
    let seven = question(QuestionKind::Choice, &["a", "b", "c", "d", "e", "f", "g"]);
    let answer = joint
        .format(&seven, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .unwrap();
    let share = 2f64.exp() / (2f64.exp() + 6.0);
    near(number(answer.get("probabilities").unwrap(), "a"), share);

    // The middle level is as likely as the others once its bias is added.
    let score = question(QuestionKind::Score, &["0", "1", "2"]);
    let answer = joint.format(&score, &[1.0, 0.5, 1.0]).unwrap();
    near(number(&answer, "score"), 1.0);
    let answer = joint
        .format(&score, &[f32::NEG_INFINITY, 0.0, 0.5])
        .unwrap();
    near(number(&answer, "score"), 1.5);
    near(number(&answer, "confidence"), 1.0 - 0.5 / (2.0 / 3.0));
    let legend = |answer: &Json| answer.get("legend").unwrap().get("1").cloned();
    assert_eq!(legend(&answer), Some(Json::Array(vec![Json::Null])));
    let answer = each.format(&score, &[1.0, 0.5, 1.0]).unwrap();
    assert_eq!(legend(&answer), Some(Json::string("[null]")));

    assert!(joint.format(&choice, &[f32::NAN, 0.0, 0.0]).is_err());
    assert!(joint.format(&choice, &[f32::INFINITY, 0.0, 0.0]).is_err());
}

#[test]
fn requests_with_faults_are_refused() {
    let mut joint = decider(true, Some(JOINT), &[]).unwrap();
    let mut each = decider(false, Some(EACH), &[]).unwrap();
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
    assert!(decider(true, None, &[]).is_err());
    assert!(decider(true, Some("{% if %}"), &[]).is_err());
    for more in [
        ("temperature.choice", 0.0),
        ("temperature.choice", -1.0),
        ("temperature.choice", f32::NAN),
        ("score_bias.1.0", 1.0),
        ("score_bias.3.3", 1.0),
        ("score_bias.300.1", 1.0),
        ("score_bias.x", 1.0),
    ] {
        assert!(decider(true, Some(JOINT), &[more]).is_err(), "{more:?}");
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
        for joint in [true, false] {
            let mut decider = decider(joint, Some(template), &[]).unwrap();
            assert!(decider.answer(&request(good)).is_err(), "{template}");
        }
    }
    let twice = "{{ sep }}{{ mark_question }}q{{ sep }}{{ mark_question }}q";
    let mut decider = decider(true, Some(twice), &[]).unwrap();
    assert!(decider.answer(&request(good)).is_err());
}
