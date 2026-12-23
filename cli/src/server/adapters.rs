//! The LoRA adapters of a model as things clients can see and set, in the
//! shape llama.cpp's server gave them.
//!
//! The server has scales that hold for every request, at first those the
//! adapters were loaded with. A request may have others, in its `lora` field.
//! Contexts know the scales they were read with (`pool.rs`).

use smallm::json::Json;
use smallm::model::Scales;
use smallm::{Error, request};

use super::api::{Server, parse_body, send_error, send_json};
use super::http::{Client, Request};
use super::pool::Pool;

impl Server {
    /// The contexts that this server reads texts with, if it does.
    fn contexts(&self) -> Option<&Pool> {
        let listening = self.listening.as_ref();
        self.pool.as_ref().or(listening.map(|heard| &heard.pool))
    }

    /// How much of each adapter is added for requests that do not say.
    fn scales(&self) -> Scales {
        match (self.contexts(), self.held_embedder()) {
            (Some(pool), _) => pool.scales(),
            (None, Some(embedder)) => embedder.adapters().clone(),
            (None, None) => self.model.adapters().scales().clone(),
        }
    }

    /// Handles `GET /lora-adapters`: the adapters, and how much of each is
    /// added.
    pub(super) fn lora_adapters(&self, out: &mut impl Client) -> std::io::Result<()> {
        let tokenizer = self.model.tokenizer();
        let scales = self.scales();
        let adapters = self.model.adapters().list().iter().zip(scales.iter());
        let entries = adapters.enumerate().map(|(id, (adapter, scale))| {
            let mut entry = vec![
                ("id".to_string(), Json::Number(id as f64)),
                (
                    "path".to_string(),
                    Json::string(adapter.path.to_string_lossy()),
                ),
                ("scale".to_string(), Json::Number(f64::from(*scale))),
                ("task_name".to_string(), Json::string(&adapter.task)),
                (
                    "prompt_prefix".to_string(),
                    Json::string(&adapter.prompt_prefix),
                ),
            ];
            if !adapter.invocation.is_empty() {
                let text = tokenizer.decode(&adapter.invocation, true);
                let tokens = adapter.invocation.iter();
                let tokens = tokens.map(|&token| Json::Number(f64::from(token)));
                entry.push(("alora_invocation_string".to_string(), Json::string(text)));
                entry.push((
                    "alora_invocation_tokens".to_string(),
                    Json::Array(tokens.collect()),
                ));
            }
            Json::Object(entry)
        });
        send_json(out, 200, &Json::Array(entries.collect()))
    }

    /// Handles `POST /lora-adapters`: a list of objects with the `id` of an
    /// adapter and its `scale`, for all requests from now on that have none
    /// of their own. Adapters that are not in it are left out.
    pub(super) fn set_lora_adapters(
        &self,
        request: &Request,
        out: &mut impl Client,
    ) -> std::io::Result<()> {
        let adapters = self.model.adapters();
        let chosen = parse_body(request).and_then(|body| request::lora(&body));
        let scales = match chosen.and_then(|chosen| request::scales(adapters, &chosen)) {
            Ok(scales) => scales,
            Err(message) => return send_error(out, 400, &message),
        };
        let set = match (self.contexts(), self.held_embedder()) {
            (Some(pool), _) => {
                pool.set_scales(scales);
                Ok(())
            }
            (None, Some(mut embedder)) => embedder.set_adapters(&scales),
            (None, None) if adapters.is_empty() => Ok(()),
            (None, None) => Err(Error::unsupported("other scales for this model's adapters")),
        };
        match set {
            Ok(()) => send_json(out, 200, &Json::object([("success", Json::Bool(true))])),
            Err(error) => send_error(out, 400, &error.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    //! These run a real model and adapters made for it, from the folder in
    //! `SMALLM_TEST_MODELS`, and are skipped without them.

    use super::super::testing::{adapted_server, ask, test_model};
    use super::*;

    const JSON: &str = "application/json";

    /// Posts a request that works: the response.
    fn post(server: &Server, path: &str, body: &str) -> Json {
        let (status, _, answer) = ask(server, path, JSON, body.as_bytes());
        let answer = String::from_utf8(answer).unwrap();
        assert_eq!(status, 200, "{answer}");
        Json::parse(&answer).unwrap()
    }

    /// The scale of every adapter.
    fn scales(server: &Server) -> Vec<f64> {
        let mut out = Vec::new();
        server.lora_adapters(&mut out).unwrap();
        let answer = String::from_utf8(out).unwrap();
        let (_, body) = answer.split_once("\r\n\r\n").unwrap();
        let list = Json::parse(body).unwrap();
        let entries = list.as_array().unwrap().iter().enumerate();
        entries
            .map(|(id, entry)| {
                assert_eq!(entry.get("id").and_then(Json::as_usize), Some(id));
                entry.get("scale").and_then(Json::as_f64).unwrap()
            })
            .collect()
    }

    #[test]
    fn requests_and_clients_set_the_scales_of_adapters() {
        let folder = "lora/";
        let files = [
            "Llama-3.2-1B-Creative-Lora-f16.gguf",
            "sonnet-distill-llama-3.2-1b-lora-f16.gguf",
        ];
        let lora: Vec<_> = files
            .iter()
            .filter_map(|file| test_model(&format!("{folder}{file}")))
            .collect();
        let model = test_model("Llama-3.2-1B-Instruct-Q4_K_M.gguf");
        let Some(model) = model.filter(|_| lora.len() == 2) else {
            return;
        };
        let server = adapted_server(&model, &lora, 2, 256);
        assert_eq!(scales(&server), [1.0, 1.0]);
        // The likeliest tokens after a text, and how many were not read again.
        let next = |lora: &str| {
            let body = format!(
                r#"{{"prompt": "Once upon a time, in a village by the sea, there was a",
                    "n_predict": 1, "temperature": 0, "n_probs": 5{lora}}}"#
            );
            let answer = post(&server, "/completion", &body);
            let used = answer
                .get("generation_settings")
                .unwrap()
                .get("lora")
                .unwrap();
            let used = used.to_text();
            let timings = answer.get("timings").unwrap();
            let cached = timings.get("cache_n").and_then(Json::as_usize).unwrap();
            let likely = answer.get("completion_probabilities").unwrap();
            let likely = likely.as_array().unwrap()[0].get("top_logprobs").unwrap();
            let likely = likely.as_array().unwrap().iter().map(|token| {
                let id = token.get("id").and_then(Json::as_usize).unwrap();
                (id, token.get("logprob").and_then(Json::as_f64).unwrap())
            });
            (likely.collect::<Vec<_>>(), cached, used)
        };
        // A token read alone is rounded in another way than among others,
        // which moves these numbers by up to 0.16. An adapter at three times
        // its scale moves them by 0.9.
        let same = |a: &[(usize, f64)], b: &[(usize, f64)]| {
            let off = a.iter().flat_map(|(id, value)| {
                let other = b.iter().find(|(other, _)| other == id);
                other.map(|(_, other)| (value - other).abs())
            });
            off.fold(0.0, f64::max) < 0.4
        };
        // The scales of the server hold for all that do not say.
        post(&server, "/lora-adapters", r#"[{"id": 1, "scale": 3}]"#);
        assert_eq!(scales(&server), [0.0, 3.0]);
        let (strong, cached, used) = next("");
        assert_eq!((cached, &used[..]), (0, "[]"));
        let (none, cached, used) = next(r#", "lora": [{"id": 1, "scale": 0}]"#);
        assert_eq!((cached, &used[..]), (0, r#"[{"id":1,"scale":0}]"#));
        assert!(!same(&none, &strong));
        // Each has a context by now, and gets it back.
        let (again, cached, _) = next("");
        assert!(same(&again, &strong) && cached > 0, "{cached}");
        let (again, cached, _) = next(r#", "lora": [{"id": 0, "scale": 0}]"#);
        assert!(same(&again, &none) && cached > 0, "{cached}");
        // Also when the server's scales change.
        post(&server, "/lora-adapters", "[]");
        assert_eq!(scales(&server), [0.0, 0.0]);
        let (again, cached, _) = next("");
        assert!(same(&again, &none) && cached > 0, "{cached}");
        let (again, cached, _) = next(r#", "lora": [{"id": 1, "scale": 3}]"#);
        assert!(same(&again, &strong) && cached > 0, "{cached}");
        // What is no list, and an adapter that is not there.
        for (path, body) in [
            ("/lora-adapters", r#"{"id": 0, "scale": 1}"#),
            ("/lora-adapters", r#"[{"id": 2, "scale": 1}]"#),
            (
                "/completion",
                r#"{"prompt": "a", "lora": [{"id": 2, "scale": 1}]}"#,
            ),
            ("/completion", r#"{"prompt": "a", "lora": 1}"#),
        ] {
            let (status, _, _) = ask(&server, path, JSON, body.as_bytes());
            assert_eq!(status, 400, "{path} {body}");
        }
        assert_eq!(scales(&server), [0.0, 0.0]);
    }
}
