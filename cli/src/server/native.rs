//! llama.cpp's own API, beside the one that it shares with OpenAI.
//!
//! | Method | Path                          | Purpose                     |
//! |--------|-------------------------------|-----------------------------|
//! | POST   | `/completion`, `/completions` | Completes prompts.          |
//! | POST   | `/infill`                     | Fills a gap in code.        |
//! | POST   | `/embedding`, `/embeddings`   | Embeds texts.               |
//! | POST   | `/v1/chat/completions/input_tokens` | Counts a chat's tokens. |
//! | GET    | `/props`                      | What the model is and does. |
//!
//! Plugins of editors, such as llama.vim, fill gaps in code this way.
//! A prompt is a text, or a list of tokens and texts, and a request may have
//! several. The fields are read with the others, in `smallm::request`. The
//! responses have the fields of llama.cpp's server.

use std::sync::Mutex;

use smallm::SamplerConfig;
use smallm::generate::{Finish, Options};
use smallm::json::Json;
use smallm::media::Kind as MediaKind;
use smallm::model::Pooling;
use smallm::pulse;
use smallm::request::{Job, Kind, inputs};

use super::api::{Asked, Server, parse_body, run, send_error, send_json, together};
use super::http::{self, Client, Request};
use super::pool::{Pool, Taken};
use super::response::{Scored, error_json, object, probabilities, timings};
use super::speech::Speaking;

/// A number that counts something.
fn count(number: usize) -> Json {
    Json::Number(number as f64)
}

/// Token ids.
fn list(ids: &[u32]) -> Json {
    Json::Array(ids.iter().map(|&id| Json::Number(f64::from(id))).collect())
}

impl Server {
    /// Handles `/completion` and `/completions`, and with `gap` set
    /// `/infill`, whose prompt is what is around a gap in code.
    pub(super) fn completion(
        &self,
        request: &Request,
        out: &mut impl Client,
        gap: bool,
    ) -> std::io::Result<()> {
        if gap && !self.model.tokenizer().infill().fill_gaps() {
            let message = "this model does not fill gaps in code: it has no tokens for what is \
                           before a gap, after it and in it";
            return send_error(out, 501, message);
        }
        let read = parse_body(request).and_then(|body| {
            let jobs = match gap {
                true => vec![Job::infill(&body, &self.sampler, self.seed)?],
                false => self.jobs(&body, Kind::Text, self.seed)?,
            };
            Ok((self.prepare_each(jobs)?, wanted_fields(&body)))
        });
        let ((pool, mut asked), fields) = match read {
            Ok(read) => read,
            Err(message) => return send_error(out, 400, &message),
        };
        let stream = asked[0].job.stream;
        for Asked { job, .. } in &mut asked {
            // The events of a stream always have their tokens.
            job.options.ids |= stream;
            job.options.every = true;
        }
        if stream {
            http::start_events(out)?;
        }

        let writer = Mutex::new(&mut *out);
        let done = together(&asked, pool.len(), |number, asked| {
            let first = number * asked.job.count;
            self.answer_each(pool, asked.context(pool), asked, |context, index| {
                self.complete(context, asked, first + index, &fields, &writer)
            })
        });
        let mut results = Vec::new();
        for result in done.into_iter().flatten() {
            match result {
                Ok(result) => results.push(result),
                Err(error) if stream => {
                    return http::send_event(out, &error_json(&error.to_string()).to_text());
                }
                Err(error) => return send_error(out, 500, &error.to_string()),
            }
        }
        match (stream, results.len()) {
            (true, _) => Ok(()),
            (false, 1) => send_json(out, 200, &results[0]),
            (false, _) => send_json(out, 200, &Json::Array(results)),
        }
    }

    /// Writes answer `index` to a request, or gives it back. The last event
    /// of a stream has no text, and is otherwise what comes back.
    fn complete(
        &self,
        context: &mut Taken<'_>,
        asked: &Asked,
        index: usize,
        fields: &[String],
        out: &Mutex<&mut impl Client>,
    ) -> smallm::Result<Json> {
        let Asked { job, tokens } = asked;
        let tokenizer = self.model.tokenizer();
        let out = || pulse::lock(out);
        let options = asked.options(index % job.count);
        let slot = context.index;
        let (mut text, mut ids) = (String::new(), Vec::new());
        let mut scored: Vec<Scored> = Vec::new();
        let (mut written, mut line) = (0, false);
        let stats = run(context, tokens, job, &options, |piece| {
            written += piece.ids.len();
            line |= piece.text.contains('\n');
            if !job.stream {
                text.push_str(piece.text);
                ids.extend_from_slice(piece.ids);
                scored.extend(piece.tokens.iter().map(Scored::from));
                return !out().gone();
            }
            let mut event = vec![
                ("index", count(index)),
                ("content", Json::string(piece.text)),
                ("tokens", list(piece.ids)),
                ("stop", Json::Bool(false)),
                ("id_slot", count(slot)),
                ("tokens_predicted", count(written)),
                ("tokens_evaluated", count(tokens.len())),
            ];
            if !piece.tokens.is_empty() {
                let scored: Vec<Scored> = piece.tokens.iter().map(Scored::from).collect();
                let scored = probabilities(tokenizer, &scored, options.drawn);
                event.push(("completion_probabilities", scored));
            }
            http::send_event(&mut **out(), &object(event).to_text()).is_ok()
        })?;
        self.log(&format!("completion-{}", self.unique_id()), &stats);

        let stopped = match stats.finish {
            Finish::End | Finish::Calls => "eos",
            Finish::Stop => "word",
            Finish::Length | Finish::Context => "limit",
            Finish::Canceled => "none",
        };
        let word = stats.stop.and_then(|index| options.stop.get(index));
        let dropped = stats.dropped_tokens > 0 || stats.finish == Finish::Context;
        let mut last = vec![
            ("index", count(index)),
            ("content", Json::String(text)),
            ("tokens", list(&ids)),
            ("id_slot", count(slot)),
            ("stop", Json::Bool(true)),
            ("model", Json::string(&self.model_id)),
            ("tokens_predicted", count(stats.generated_tokens)),
            ("tokens_evaluated", count(stats.prompt_tokens)),
            ("generation_settings", self.settings_of(job, &options)),
            ("prompt", Json::string(tokenizer.decode(tokens, true))),
            ("has_new_line", Json::Bool(line)),
            ("truncated", Json::Bool(dropped)),
            ("stop_type", Json::string(stopped)),
            (
                "stopping_word",
                Json::string(word.map_or("", String::as_str)),
            ),
            ("tokens_cached", count(stats.context_tokens)),
            ("timings", timings(&stats)),
        ];
        if !scored.is_empty() {
            let scored = probabilities(tokenizer, &scored, options.drawn);
            last.push(("completion_probabilities", scored));
        }
        let last = pick(object(last), fields);
        if job.stream {
            http::send_event(&mut **out(), &last.to_text())?;
        }
        Ok(last)
    }

    /// The settings that an answer was made with.
    fn settings_of(&self, job: &Job, options: &Options) -> Json {
        let limits = self.pool.as_ref().map(Pool::longest);
        // What no limit was given for has the server's.
        let most = match Some(options.max_tokens) == limits {
            _ if options.prompt_only => count(0),
            true => Json::Number(-1.0),
            false => count(options.max_tokens),
        };
        let stop = options.stop.iter().map(Json::string).collect();
        let lora = job.lora.iter().map(|&(id, scale)| {
            let scale = Json::Number(f64::from(scale));
            Json::object([("id", count(id)), ("scale", scale)])
        });
        let biases = options.sampler.logit_bias.iter().map(|&(token, bias)| {
            Json::object([
                ("bias", Json::Number(f64::from(bias))),
                ("token", Json::Number(f64::from(token))),
            ])
        });
        let mut members = settings(&options.sampler);
        members.extend([
            ("stop", Json::Array(stop)),
            ("max_tokens", most.clone()),
            ("n_predict", most),
            ("n_keep", options.keep.map_or(count(0), count)),
            ("ignore_eos", Json::Bool(job.ignore_end == Some(true))),
            ("stream", Json::Bool(job.stream)),
            ("logit_bias", Json::Array(biases.collect())),
            ("n_probs", count(options.probabilities.unwrap_or(0))),
            ("post_sampling_probs", Json::Bool(options.drawn)),
            ("lora", Json::Array(lora.collect())),
        ]);
        object(members)
    }

    /// Handles `/embedding` and `/embeddings`. Each text of the `input`, or
    /// `content`, gives a list of vectors, which has one, since the vectors of
    /// a text's tokens are pooled. `embd_normalize` says how they are scaled.
    pub(super) fn own_embeddings(
        &self,
        request: &Request,
        out: &mut impl Client,
    ) -> std::io::Result<()> {
        let read = parse_body(request).and_then(|body| {
            let name = match body.get("input") {
                Some(_) => "input",
                None => "content",
            };
            let norm = body.get("embd_normalize").and_then(Json::as_f64);
            Ok((inputs(&body, name)?, norm.unwrap_or(2.0)))
        });
        let (inputs, norm) = match read {
            Ok(read) => read,
            Err(message) => return send_error(out, 400, &message),
        };
        let Some(mut embedder) = self.embedder(out)? else {
            return Ok(());
        };
        if embedder.pooling() == Pooling::Rank {
            return send_error(out, 400, "this is a reranking model: use /v1/rerank");
        }
        let mut results = Vec::with_capacity(inputs.len());
        for (index, input) in inputs.iter().enumerate() {
            let vector = self
                .embedded_tokens(&embedder, input)
                .and_then(|tokens| embedder.embed(&tokens));
            let mut vector = match vector {
                Ok(vector) => vector,
                Err(error) => return send_error(out, 400, &error.to_string()),
            };
            scale(&mut vector, norm);
            let vector = vector.iter().map(|&x| Json::Number(f64::from(x))).collect();
            results.push(Json::object([
                ("index", count(index)),
                ("embedding", Json::Array(vec![Json::Array(vector)])),
            ]));
        }
        send_json(out, 200, &Json::Array(results))
    }

    /// Handles `/v1/chat/completions/input_tokens`: how many tokens the prompt
    /// of a chat has.
    pub(super) fn chat_tokens(
        &self,
        request: &Request,
        out: &mut impl Client,
    ) -> std::io::Result<()> {
        let counted = parse_body(request)
            .and_then(|body| self.job(&body, Kind::Chat, self.seed))
            .and_then(|mut job| Ok(self.prepare(&mut job)?.1.len()));
        match counted {
            Ok(tokens) => {
                let kind = Json::string("response.input_tokens");
                let body = Json::object([("input_tokens", count(tokens)), ("object", kind)]);
                send_json(out, 200, &body)
            }
            Err(message) => send_error(out, 400, &message),
        }
    }

    /// What `GET /props` says of this model, with the fields of llama.cpp's
    /// server that have a meaning here. One that `is_sleeping` is unloaded.
    pub(super) fn props(&self, is_sleeping: bool) -> Json {
        let tokenizer = self.model.tokenizer();
        let text_of = |token: Option<u32>| {
            let text = token.map(|token| tokenizer.token_text(token));
            Json::string(String::from_utf8_lossy(text.unwrap_or_default()))
        };
        let reads = |kind| Json::Bool(self.reads(kind));
        let mut defaults = vec![("params", object(settings(&self.sampler)))];
        if let Some(pool) = &self.pool {
            defaults.push(("n_ctx", count(pool.n_ctx())));
        }
        let slots = self.pool.as_ref().map_or(0, Pool::len);
        let mut props = vec![
            ("default_generation_settings", object(defaults)),
            ("total_slots", count(slots)),
            ("model_alias", Json::string(&self.model_id)),
            (
                "modalities",
                Json::object([
                    ("vision", reads(MediaKind::Image)),
                    ("audio", reads(MediaKind::Sound)),
                ]),
            ),
            (
                "chat_template",
                Json::string(self.model.chat_template().unwrap_or_default()),
            ),
            ("bos_token", text_of(tokenizer.bos())),
            ("eos_token", text_of(tokenizer.eos())),
            (
                "build_info",
                Json::string(format!("smallm {}", smallm::VERSION)),
            ),
            ("is_sleeping", Json::Bool(is_sleeping)),
        ];
        let voices = self.speaking.as_ref().map(Speaking::voices);
        if let Some(voices) = voices.filter(|voices| !voices.is_empty()) {
            let voices = voices.into_iter().map(Json::string).collect();
            props.push(("voices", Json::Array(voices)));
        }
        object(props)
    }
}

/// The settings of the choice of tokens, by llama.cpp's names.
fn settings(sampler: &SamplerConfig) -> Vec<(&'static str, Json)> {
    let number = |value: f32| Json::Number(f64::from(value));
    let tokens_back = |tokens: usize| match tokens {
        usize::MAX => Json::Number(-1.0),
        tokens => count(tokens),
    };
    let sigma = match sampler.top_n_sigma {
        0.0 => -1.0,
        sigma => sigma,
    };
    let breakers = sampler.dry_breakers.iter().map(Json::string).collect();
    let order = sampler.order.iter().map(|step| Json::string(step.name()));
    vec![
        ("seed", Json::Number(sampler.seed as f64)),
        ("temperature", number(sampler.temperature)),
        ("dynatemp_range", number(sampler.dynatemp_range)),
        ("dynatemp_exponent", number(sampler.dynatemp_exponent)),
        ("top_k", count(sampler.top_k)),
        ("top_p", number(sampler.top_p)),
        ("min_p", number(sampler.min_p)),
        // What is off there is below zero.
        ("top_n_sigma", number(sigma)),
        ("xtc_probability", number(sampler.xtc_probability)),
        ("xtc_threshold", number(sampler.xtc_threshold)),
        ("typical_p", number(sampler.typical_p)),
        ("repeat_last_n", tokens_back(sampler.repeat_last_n)),
        ("repeat_penalty", number(sampler.repeat_penalty)),
        ("presence_penalty", number(sampler.presence_penalty)),
        ("frequency_penalty", number(sampler.frequency_penalty)),
        ("dry_multiplier", number(sampler.dry_multiplier)),
        ("dry_base", number(sampler.dry_base)),
        ("dry_allowed_length", count(sampler.dry_allowed_length)),
        (
            "dry_penalty_last_n",
            tokens_back(sampler.dry_penalty_last_n),
        ),
        ("dry_sequence_breakers", Json::Array(breakers)),
        ("mirostat", Json::Number(f64::from(sampler.mirostat))),
        ("mirostat_tau", number(sampler.mirostat_tau)),
        ("mirostat_eta", number(sampler.mirostat_eta)),
        ("adaptive_target", number(sampler.adaptive_target)),
        ("adaptive_decay", number(sampler.adaptive_decay)),
        ("samplers", Json::Array(order.collect())),
    ]
}

/// The fields that a request wants in its responses, `response_fields`. All
/// of them when it does not say.
fn wanted_fields(body: &Json) -> Vec<String> {
    let names = body.get("response_fields").and_then(Json::as_array);
    let names = names.unwrap_or(&[]).iter().filter_map(Json::as_str);
    names.map(str::to_string).collect()
}

/// `response` with nothing but `fields`, all of it when there are none. A
/// name with slashes reaches into an object, and is the name of what it finds.
fn pick(response: Json, fields: &[String]) -> Json {
    if fields.is_empty() {
        return response;
    }
    let found = fields.iter().filter_map(|path| {
        let mut value = &response;
        for name in path.split('/') {
            value = value.get(name)?;
        }
        Some((path.clone(), value.clone()))
    });
    Json::Object(found.collect())
}

/// Scales a vector as llama.cpp's `--embd-normalize` does: 2 to length one,
/// another number above zero to that norm, 0 so that the largest number is
/// 32,760, and below zero not at all.
fn scale(vector: &mut [f32], norm: f64) {
    if norm < 0.0 {
        return;
    }
    let sizes = vector.iter().map(|&x| f64::from(x).abs());
    let size = match norm == 0.0 {
        true => sizes.fold(0.0, f64::max) / 32_760.0,
        false => sizes.map(|x| x.powf(norm)).sum::<f64>().powf(1.0 / norm),
    };
    let by = if size > 0.0 { 1.0 / size } else { 0.0 };
    for x in vector {
        *x = (f64::from(*x) * by) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{ask, server, test_model};
    use super::*;
    use smallm::{Model, Session, SessionConfig};
    use std::sync::Arc;

    const JSON: &str = "application/json";

    /// Sends a request: the status and the body of the response.
    fn send(server: &Server, path: &str, body: &str) -> (u16, String) {
        let (status, _, answer) = ask(server, path, JSON, body.as_bytes());
        (status, String::from_utf8(answer).unwrap())
    }

    /// The same for one that works and answers with an object or a list.
    fn answer(server: &Server, path: &str, body: &str) -> Json {
        let (status, answer) = send(server, path, body);
        assert_eq!(status, 200, "{answer}");
        Json::parse(&answer).unwrap()
    }

    fn text<'a>(json: &'a Json, name: &str) -> &'a str {
        json.get(name).and_then(Json::as_str).unwrap()
    }

    fn number(json: &Json, name: &str) -> usize {
        json.get(name).and_then(Json::as_usize).unwrap()
    }

    #[test]
    fn responses_hold_the_fields_that_were_asked_for() {
        let json = Json::parse(r#"{"a": 1, "b": {"c": 2, "d": 3}}"#).unwrap();
        let fields =
            |names: &[&str]| -> Vec<String> { names.iter().map(|name| name.to_string()).collect() };
        assert_eq!(pick(json.clone(), &[]), json);
        let picked = pick(json.clone(), &fields(&["b/d", "a", "b/x", "x"]));
        assert_eq!(picked.to_text(), r#"{"b/d":3,"a":1}"#);
        let wanted = Json::parse(r#"{"response_fields": ["a", 7, "b/c"]}"#).unwrap();
        assert_eq!(wanted_fields(&wanted), ["a", "b/c"]);
    }

    #[test]
    fn vectors_are_scaled_to_a_norm() {
        let scaled = |norm: f64| {
            let mut vector = [3.0, -4.0];
            scale(&mut vector, norm);
            vector
        };
        assert_eq!(scaled(2.0), [0.6, -0.8]);
        assert_eq!(scaled(0.0), [24_570.0, -32_760.0]);
        assert_eq!(scaled(-1.0), [3.0, -4.0]);
        assert_eq!(scaled(1.0), [3.0 / 7.0, -4.0 / 7.0]);
        let mut nothing = [0.0; 3];
        scale(&mut nothing, 2.0);
        assert_eq!(nothing, [0.0; 3]);
    }

    // These run real models from the folder in `SMALLM_TEST_MODELS`, as the
    // golden tests do, and are skipped without it.

    /// Its tokens and how likely they were, to the last digit, although it goes on from
    /// what the cache has.
    #[test]
    fn a_repeatable_answer_does_not_depend_on_what_was_asked_before() {
        const BATCH: usize = 32;
        let Some(path) = test_model("SmolLM2-135M-Instruct-Q4_K_M.gguf") else {
            return;
        };
        let model = Arc::new(Model::load(path).unwrap());
        let config = SessionConfig {
            n_ctx: 512,
            batch: BATCH,
            threads: 4,
            ..Default::default()
        };
        let session = Session::new(model.clone(), config).unwrap();
        let mut server = Server::new(model, Pool::new(session, 2, false), None);
        let ask = |server: &Server, end: &str, fields: &str| {
            let start = "The lighthouse stood on a small island in the north. Every evening the \
                         keeper climbed its 199 steps, lit the lamp and wrote the weather into a \
                         thick book. In winter the waves reached the windows of the kitchen, and \
                         the boat with the mail came only once a month.";
            let body =
                format!(r#"{{"prompt": "{start} {end}", "n_predict": 12, "n_probs": 5{fields}}}"#);
            let answer = answer(server, "/completion", &body);
            let odds = answer.get("completion_probabilities").unwrap().to_text();
            let timings = answer.get("timings").unwrap();
            (odds, number(timings, "cache_n"))
        };
        let (end, repeatable) = ("One night", r#", "repeatable": true"#);
        let (first, reused) = ask(&server, end, repeatable);
        assert_eq!(reused, 0);
        // It has a seed that stays, although it draws its tokens.
        for other in ["The boat", "One night the lamp"] {
            ask(&server, other, "");
            let (again, reused) = ask(&server, end, repeatable);
            assert_eq!(again, first);
            assert!(reused >= BATCH && reused % BATCH == 0, "{reused}");
        }
        // The server may want it for all, and a request may not.
        (server.repeatable, server.seed) = (true, Some(0));
        let (again, whole) = ask(&server, end, "");
        assert_eq!((again, whole % BATCH), (first, 0));
        let (_, reused) = ask(&server, end, r#", "repeatable": false"#);
        assert!(reused > whole, "{reused} after {whole}");
    }

    #[test]
    fn prompts_are_completed_in_llama_cpps_shape() {
        let Some(model) = test_model("qwen2.5-0.5b-instruct-q4_k_m.gguf") else {
            return;
        };
        let server = server(&model, 512);
        let ask_for = |tokens: usize, fields: &str| {
            let body = format!(
                r#"{{"prompt": "The capital of France is", "temperature": 0,
                    "n_predict": {tokens}{fields}}}"#
            );
            answer(&server, "/completion", &body)
        };
        let ask = |fields: &str| ask_for(4, fields);
        let whole = ask(r#", "return_tokens": true"#);
        assert!(text(&whole, "content").starts_with(" Paris"));
        assert_eq!(text(&whole, "prompt"), "The capital of France is");
        assert_eq!(text(&whole, "stop_type"), "limit");
        assert_eq!(
            (number(&whole, "tokens_predicted"), number(&whole, "index")),
            (4, 0)
        );
        let ids = whole.get("tokens").and_then(Json::as_array).unwrap();
        assert_eq!(ids.len(), 4);
        assert_eq!(whole.get("stop"), Some(&Json::Bool(true)));

        // A stream has the same text and tokens, in events of its own shape,
        // and no last line as OpenAI's has.
        let (_, events) = send(
            &server,
            "/completions",
            r#"{"prompt": ["The capital of France is"], "temperature": 0, "n_predict": 4,
                "stream": true}"#,
        );
        let events: Vec<Json> = events
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|event| Json::parse(event).unwrap())
            .collect();
        let (last, pieces) = events.split_last().unwrap();
        let joined: String = pieces.iter().map(|piece| text(piece, "content")).collect();
        assert_eq!(joined, text(&whole, "content"));
        let lists = pieces
            .iter()
            .filter_map(|piece| piece.get("tokens")?.as_array());
        assert_eq!(lists.flatten().cloned().collect::<Vec<_>>(), ids);
        assert_eq!(
            (text(last, "content"), text(last, "stop_type")),
            ("", "limit")
        );

        // What ended it, how likely the tokens were, and nothing but what was
        // asked for.
        let stopped = ask(r#", "stop": ["zzz", "aris"]"#);
        assert_eq!(
            (text(&stopped, "content"), text(&stopped, "stop_type")),
            (" P", "word")
        );
        assert_eq!(text(&stopped, "stopping_word"), "aris");
        let scored = ask(r#", "n_probs": 3"#);
        let scored = scored
            .get("completion_probabilities")
            .and_then(Json::as_array)
            .unwrap();
        assert_eq!((scored.len(), text(&scored[0], "token")), (4, " Paris"));
        assert_eq!(
            scored[0]
                .get("top_logprobs")
                .and_then(Json::as_array)
                .unwrap()
                .len(),
            3
        );
        let picked = ask(r#", "response_fields": ["generation_settings/n_predict"]"#);
        assert_eq!(picked.to_text(), r#"{"generation_settings/n_predict":4}"#);

        // A prompt can be read ahead of the question.
        let read = ask_for(0, r#", "cache_prompt": false"#);
        assert_eq!(
            (text(&read, "content"), number(&read, "tokens_predicted")),
            ("", 0)
        );
        let timings = ask("").get("timings").cloned().unwrap();
        assert_eq!(
            (number(&timings, "cache_n"), number(&timings, "prompt_n")),
            (4, 1)
        );
        let timings = ask(r#", "cache_prompt": false"#)
            .get("timings")
            .cloned()
            .unwrap();
        assert_eq!(
            (number(&timings, "cache_n"), number(&timings, "prompt_n")),
            (0, 5)
        );

        // Several prompts give a list, in their order.
        let both = answer(
            &server,
            "/completion",
            r#"{"prompt": ["The capital of France is", [785, 6722, " of Spain is"]],
                "temperature": 0, "n_predict": 4}"#,
        );
        let both = both.as_array().unwrap();
        assert_eq!(
            (number(&both[0], "index"), number(&both[1], "index")),
            (0, 1)
        );
        assert!(text(&both[1], "content").starts_with(" Madrid"));
        for (bad, status) in [
            (r#"{"n_predict": 4}"#, 400),
            (r#"{"prompt": [999999999]}"#, 400),
            (r#"{"prompt": "x", "id_slot": 7}"#, 400),
        ] {
            assert_eq!(send(&server, "/completion", bad).0, status, "{bad}");
        }

        // OpenAI's endpoint takes several too, and counts their answers on.
        let choices = answer(
            &server,
            "/v1/completions",
            r#"{"prompt": ["The capital of France is", "The capital of Spain is"],
                "temperature": 0, "max_tokens": 1, "n": 2}"#,
        );
        let usage = choices.get("usage").unwrap();
        assert_eq!(
            (
                number(usage, "prompt_tokens"),
                number(usage, "completion_tokens")
            ),
            (10, 4)
        );
        let choices = choices.get("choices").and_then(Json::as_array).unwrap();
        let answers: Vec<_> = choices
            .iter()
            .map(|choice| (number(choice, "index"), text(choice, "text")))
            .collect();
        let expected = [(0, " Paris"), (1, " Paris"), (2, " Madrid"), (3, " Madrid")];
        assert_eq!(answers, expected);
        // An answer that may not end goes on to its limit.
        let ended = r#"{"prompt": "<|im_start|>user\nSay yes.<|im_end|>\n<|im_start|>assistant\n",
            "temperature": 0, "n_predict": 24"#;
        let done = answer(&server, "/completion", &format!("{ended}}}"));
        assert_eq!(text(&done, "stop_type"), "eos");
        let done = answer(
            &server,
            "/completion",
            &format!(r#"{ended}, "ignore_eos": true}}"#),
        );
        assert_eq!(
            (text(&done, "stop_type"), number(&done, "tokens_predicted")),
            ("limit", 24)
        );
    }

    #[test]
    fn gaps_in_code_are_filled_for_every_kind_of_client() {
        let (Some(fills), Some(other)) = (
            test_model("granite-4.0-h-350m-Q4_K_M.gguf"),
            test_model("Llama-3.2-1B-Instruct-Q4_K_M.gguf"),
        ) else {
            return;
        };
        let server_of = |model| {
            let mut server = server(model, 512);
            server.model_id = "m".to_string();
            server
        };
        let filling = server_of(&fills);
        // The answer ends with the function, whose lines are indented.
        let before = r#"import os\n\ndef add(a, b):\n    \"\"\"Adds two numbers.\"\"\"\n"#;
        let after = r#"\n\ndef main():\n    print(add(1, 2))\n"#;
        let options = r#""temperature": 0, "n_predict": 24, "n_indent": 4"#;
        let gap =
            format!(r#"{{"input_prefix": "{before}", "input_suffix": "{after}", {options}}}"#);
        let filled = answer(&filling, "/infill", &gap);
        assert_eq!(text(&filled, "content"), "    return a + b\n");
        assert_eq!(text(&filled, "stop_type"), "limit");
        // OpenAI's and Ollama's ways to ask for it.
        let body = format!(r#"{{"prompt": "{before}", "suffix": "{after}", {options}}}"#);
        let choices = answer(&filling, "/v1/completions", &body);
        let choice = &choices.get("choices").and_then(Json::as_array).unwrap()[0];
        assert_eq!(text(choice, "text"), text(&filled, "content"));
        let body = format!(
            r#"{{"model": "m", "prompt": "{before}", "suffix": "{after}", "stream": false,
                "options": {{{options}}}}}"#
        );
        let choice = answer(&filling, "/api/generate", &body);
        assert_eq!(text(&choice, "response"), text(&filled, "content"));
        // A model without the tokens says so.
        let other = server_of(&other);
        assert_eq!(send(&other, "/infill", &gap).0, 501);
        assert_eq!(send(&other, "/api/generate", &body).0, 400);
    }
}
