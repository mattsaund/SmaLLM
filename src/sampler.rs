//! Picks the next token from the model's logits.
//!
//! The steps run in llama.cpp's default order, each narrowing the
//! candidates, or in another that the settings give. A step whose setting is
//! off is skipped.
//!
//! 1. Logit bias: adds a fixed amount to chosen tokens' logits.
//! 2. Penalties: lower the logits of recently used tokens, by a factor,
//!    by an amount per use, and by an amount per token.
//! 3. DRY: lowers the logits of tokens that would lengthen a repetition
//!    (see `sampler/dry.rs`).
//! 4. Top-n-sigma: keeps tokens within `n` standard deviations of the
//!    best logit.
//! 5. Top-k: keeps the `k` most likely tokens.
//! 6. Typical: keeps the tokens whose surprise is closest to the
//!    distribution's entropy, up to a probability mass.
//! 7. Top-p: keeps the smallest set whose probabilities sum to `p`.
//! 8. Min-p: drops tokens less likely than `min_p` times the best one.
//! 9. XTC: now and then drops the most likely tokens, all but the least
//!    likely of those above a threshold.
//! 10. Temperature: sharpens or flattens what is left. A dynamic range
//!     moves it with the entropy of the candidates.
//! 11. A random draw, or the best token when the temperature is zero.
//!     Adaptive-p draws from the tokens whose probability is near a target.
//!
//! One more step is only taken when the settings name it: `infill`, for what
//! fills a gap in code (see `sampler/infill.rs`).
//!
//! Mirostat replaces steps 4 to 9: after the temperature it truncates the
//! candidates to keep the surprise of the chosen tokens near a target.

mod dry;
mod infill;

use std::sync::Arc;

use crate::generate::Choice;
use crate::grammar::TokenBytes;
use crate::tokenizer::Tokenizer;
use dry::Breakers;

/// Options for a [`Sampler`]. The defaults match common practice for chat.
#[derive(Clone, Debug)]
pub struct SamplerConfig {
    /// Randomness. Zero always picks the most likely token.
    pub temperature: f32,
    /// Keep this many of the most likely tokens. Zero keeps all.
    pub top_k: usize,
    /// Keep the most likely tokens whose probabilities add up to this.
    /// One keeps all.
    pub top_p: f32,
    /// Drop tokens less likely than this fraction of the best one.
    /// Zero keeps all.
    pub min_p: f32,
    /// Divide the logits of recent tokens by this. One changes nothing.
    pub repeat_penalty: f32,
    /// How many recent tokens the penalties look at.
    pub repeat_last_n: usize,
    /// Subtract this from a token's logit for every time it was used
    /// recently. Zero changes nothing.
    pub frequency_penalty: f32,
    /// Subtract this from the logit of every token that was used recently,
    /// however often. Zero changes nothing.
    pub presence_penalty: f32,
    /// Keep the tokens whose surprise is closest to the entropy, up to this
    /// probability mass. One keeps all.
    pub typical_p: f32,
    /// Keep tokens within this many standard deviations of the best logit.
    /// Zero keeps all.
    pub top_n_sigma: f32,
    /// How often XTC drops the most likely tokens. Zero never does.
    pub xtc_probability: f32,
    /// The probability a token needs for XTC to drop it. Above 0.5 turns
    /// XTC off.
    pub xtc_threshold: f32,
    /// Let the temperature move this far either way with the entropy of the
    /// candidates. Zero keeps it fixed.
    pub dynatemp_range: f32,
    /// How the dynamic temperature follows the entropy: 1 is linear.
    pub dynatemp_exponent: f32,
    /// Mirostat: 0 off, 1 for the first version, 2 for the second.
    pub mirostat: u8,
    /// Mirostat's target surprise, in bits.
    pub mirostat_tau: f32,
    /// How fast Mirostat corrects toward its target.
    pub mirostat_eta: f32,
    /// How strongly DRY penalizes tokens that lengthen a repetition. Zero
    /// turns it off.
    pub dry_multiplier: f32,
    /// What DRY's penalty grows by for each token a repetition is longer.
    pub dry_base: f32,
    /// How long a repetition may be before DRY penalizes it.
    pub dry_allowed_length: usize,
    /// How many recent tokens DRY looks at.
    pub dry_penalty_last_n: usize,
    /// Texts that end a repetition for DRY.
    pub dry_breakers: Vec<String>,
    /// Adaptive-p: choose tokens whose probability is near this. Below zero
    /// turns it off.
    pub adaptive_target: f32,
    /// How slowly adaptive-p forgets the probabilities of earlier choices,
    /// from 0 to 0.99.
    pub adaptive_decay: f32,
    /// The steps, in the order they are taken. What is left out is not done.
    /// The bias comes before them, and adaptive-p's draw after.
    pub order: Vec<Step>,
    /// Added to the logits of chosen tokens. Negative infinity bans one.
    pub logit_bias: Vec<(u32, f32)>,
    /// Seed of the random draw. The same seed repeats the same choices.
    pub seed: u64,
}

/// One step in choosing a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Penalties,
    Dry,
    TopNSigma,
    TopK,
    Typical,
    TopP,
    MinP,
    Xtc,
    Temperature,
    Infill,
}

impl Step {
    /// The steps that are taken by default, in llama.cpp's order.
    pub const DEFAULT: [Step; 9] = [
        Step::Penalties,
        Step::Dry,
        Step::TopNSigma,
        Step::TopK,
        Step::Typical,
        Step::TopP,
        Step::MinP,
        Step::Xtc,
        Step::Temperature,
    ];

    /// The step's name in llama.cpp.
    pub fn name(self) -> &'static str {
        match self {
            Step::Penalties => "penalties",
            Step::Dry => "dry",
            Step::TopNSigma => "top_n_sigma",
            Step::TopK => "top_k",
            Step::Typical => "typ_p",
            Step::TopP => "top_p",
            Step::MinP => "min_p",
            Step::Xtc => "xtc",
            Step::Temperature => "temperature",
            Step::Infill => "infill",
        }
    }

    /// The step with one of llama.cpp's names.
    pub fn from_name(name: &str) -> Option<Step> {
        Some(match name.replace('-', "_").as_str() {
            "penalties" => Step::Penalties,
            "dry" => Step::Dry,
            "top_n_sigma" => Step::TopNSigma,
            "top_k" => Step::TopK,
            "typ_p" | "typical_p" | "typical" | "typ" => Step::Typical,
            "top_p" | "nucleus" => Step::TopP,
            "min_p" => Step::MinP,
            "xtc" => Step::Xtc,
            "temperature" | "temp" => Step::Temperature,
            "infill" => Step::Infill,
            _ => return None,
        })
    }

    /// Reads an order: names with semicolons or commas between them.
    pub fn parse_order(text: &str) -> Result<Vec<Step>, String> {
        let names = text.split([';', ',']).map(str::trim);
        names
            .filter(|name| !name.is_empty())
            .map(|name| {
                Step::from_name(name).ok_or_else(|| format!("there is no sampler '{name}'"))
            })
            .collect()
    }
}

impl Default for SamplerConfig {
    fn default() -> SamplerConfig {
        SamplerConfig {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            typical_p: 1.0,
            top_n_sigma: 0.0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            dynatemp_range: 0.0,
            dynatemp_exponent: 1.0,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: 64,
            dry_breakers: ["\n", ":", "\"", "*"].map(String::from).to_vec(),
            adaptive_target: -1.0,
            adaptive_decay: 0.9,
            order: Step::DEFAULT.to_vec(),
            logit_bias: Vec::new(),
            seed: 0,
        }
    }
}

impl SamplerConfig {
    /// Leaves these tokens no chance.
    pub fn ban(&mut self, tokens: &[u32]) {
        let never = tokens.iter().map(|&token| (token, f32::NEG_INFINITY));
        self.logit_bias.extend(never);
    }

    /// The defaults, with the sampling settings a model file recommends
    /// (`general.sampling.*`) put over them, as llama.cpp reads them. A
    /// caller's own settings then go over these.
    pub fn from_model_file(file: &crate::gguf::Gguf) -> SamplerConfig {
        let mut config = SamplerConfig::default();
        let number = |name: &str| file.get_f32(&format!("general.sampling.{name}"));
        let whole = |name: &str| file.get_usize(&format!("general.sampling.{name}"));
        if let Some(value) = number("temp") {
            config.temperature = value;
        }
        if let Some(value) = whole("top_k") {
            config.top_k = value;
        }
        if let Some(value) = number("top_p") {
            config.top_p = value;
        }
        if let Some(value) = number("min_p") {
            config.min_p = value;
        }
        if let Some(value) = number("penalty_repeat") {
            config.repeat_penalty = value;
        }
        if let Some(value) = whole("penalty_last_n") {
            config.repeat_last_n = value;
        }
        if let Some(value) = number("xtc_probability") {
            config.xtc_probability = value;
        }
        if let Some(value) = number("xtc_threshold") {
            config.xtc_threshold = value;
        }
        if let Some(value) = whole("mirostat").filter(|&value| value <= 2) {
            config.mirostat = value as u8;
        }
        if let Some(value) = number("mirostat_tau") {
            config.mirostat_tau = value;
        }
        if let Some(value) = number("mirostat_eta") {
            config.mirostat_eta = value;
        }
        config
    }

    /// Whether the settings turn DRY on.
    fn uses_dry(&self) -> bool {
        self.dry_multiplier != 0.0 && self.dry_base >= 1.0 && self.dry_penalty_last_n > 0
    }
}

/// The bytes of a sampler's [state](Sampler::state): four words and three
/// floats.
pub(crate) const STATE: usize = 4 * 8 + 3 * 4;

/// A small, fast random number generator (xoshiro256**).
#[derive(Clone, Debug)]
pub struct Rng {
    state: [u64; 4],
}

impl Rng {
    /// Seeds the generator. Any seed is valid, including zero.
    pub fn new(seed: u64) -> Rng {
        // SplitMix64 spreads the seed over the whole state.
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Rng {
            state: [next(), next(), next(), next()],
        }
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.state;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// A uniform float in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A candidate token and its logit.
#[derive(Clone, Copy)]
struct Candidate {
    token: u32,
    logit: f32,
}

/// Chooses tokens according to a [`SamplerConfig`].
pub struct Sampler {
    config: SamplerConfig,
    rng: Rng,
    /// Reused between calls to avoid allocating per token.
    candidates: Vec<Candidate>,
    probabilities: Vec<f32>,
    /// The recent tokens, sorted, for counting how often each was used.
    recent: Vec<u32>,
    /// Candidate positions in the order the typical step ranks them.
    order: Vec<usize>,
    /// Mirostat's running estimate of the surprise it allows, in bits.
    mu: f32,
    /// What ends a repetition for DRY, as tokens.
    breakers: Breakers,
    /// Adaptive-p's running sum of the probabilities of the chosen tokens,
    /// and of their weights.
    adaptive: (f32, f32),
    /// The probability of the token drawn last, until it is accepted.
    drawn: Option<f32>,
    /// Whether the last pick was drawn, and not the best token.
    drew: bool,
    /// What the model's tokens write, for the infill step.
    tokens: Option<Arc<TokenBytes>>,
    /// The tokens that the model's file says are never to be written, sorted.
    suppressed: Vec<u32>,
}

impl Sampler {
    /// Creates a sampler. DRY's breakers are texts, so they only work for
    /// one made by [`for_tokenizer`](Self::for_tokenizer).
    pub fn new(config: SamplerConfig) -> Sampler {
        let rng = Rng::new(config.seed);
        // As if every earlier token had been at the target.
        let weight = 1.0 / (1.0 - config.adaptive_decay.clamp(0.0, 0.99));
        Sampler {
            mu: 2.0 * config.mirostat_tau,
            adaptive: (config.adaptive_target * weight, weight),
            drawn: None,
            config,
            rng,
            candidates: Vec::new(),
            probabilities: Vec::new(),
            recent: Vec::new(),
            order: Vec::new(),
            breakers: Breakers::default(),
            drew: false,
            tokens: None,
            suppressed: Vec::new(),
        }
    }

    /// Creates a sampler for a model with this tokenizer.
    pub fn for_tokenizer(config: SamplerConfig, tokenizer: &Tokenizer) -> Sampler {
        let mut sampler = Sampler::new(config);
        if sampler.config.uses_dry() {
            sampler.breakers = Breakers::new(tokenizer, &sampler.config.dry_breakers);
        }
        sampler.suppressed = tokenizer.suppressed().to_vec();
        sampler
    }

    /// Gives the sampler what the model's tokens write. The infill step
    /// needs it, and is left out without.
    pub fn with_tokens(mut self, tokens: Arc<TokenBytes>) -> Sampler {
        self.tokens = Some(tokens);
        self
    }

    /// The options this sampler was created with.
    pub fn config(&self) -> &SamplerConfig {
        &self.config
    }

    /// How many of the most likely tokens the next pick depends on, when it
    /// depends on no others. The logits of the rest may then be negative
    /// infinity, and a GPU behind a slow bus sends no more of them. `None`
    /// when a step looks at the whole vocabulary first, or may raise any
    /// token: a bias, the penalties or DRY.
    ///
    /// The greedy pick needs the best token. Llama.cpp's order keeps the
    /// `top_k` most likely before the steps that weigh the rest, so its
    /// defaults need 40. Tokens that are never to be written may be among
    /// the best, so there have to be as many more.
    pub fn top_needed(&self) -> Option<usize> {
        let config = &self.config;
        let takes = |step: Step| config.order.contains(&step);
        let any_penalty = config.repeat_penalty != 1.0
            || config.frequency_penalty != 0.0
            || config.presence_penalty != 0.0;
        let penalize = any_penalty && config.repeat_last_n > 0 && takes(Step::Penalties);
        let dry = config.uses_dry() && takes(Step::Dry);
        if !config.logit_bias.is_empty() || penalize || dry || config.mirostat != 0 {
            return None;
        }
        let infill = self.tokens.is_some() && takes(Step::Infill);
        let greedy =
            config.temperature <= 0.0 && config.dynatemp_range <= 0.0 && takes(Step::Temperature);
        let ruled_out = self.suppressed.len();
        if greedy && !infill {
            return Some(1 + ruled_out);
        }
        for step in &config.order {
            let weighs_all = match step {
                Step::TopK if config.top_k > 0 => return Some(config.top_k + ruled_out),
                Step::TopNSigma => config.top_n_sigma > 0.0,
                Step::Typical => config.typical_p < 1.0,
                Step::TopP => config.top_p < 1.0,
                Step::MinP => config.min_p > 0.0,
                Step::Xtc => config.xtc_probability > 0.0 && config.xtc_threshold <= 0.5,
                Step::Temperature => config.dynatemp_range > 0.0,
                Step::Infill => infill,
                _ => false,
            };
            if weighs_all {
                return None;
            }
        }
        // A draw from the whole vocabulary.
        None
    }

    /// Picks a token from `logits`. `history` is the context so far, used by
    /// the penalties on recent tokens.
    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        let Sampler {
            config,
            rng,
            candidates,
            probabilities,
            recent,
            order,
            mu,
            breakers,
            adaptive,
            drawn,
            drew,
            tokens,
            suppressed,
        } = self;
        let takes = |step: Step| config.order.contains(&step);
        let any_penalty = config.repeat_penalty != 1.0
            || config.frequency_penalty != 0.0
            || config.presence_penalty != 0.0;
        let penalize = any_penalty
            && config.repeat_last_n > 0
            && !history.is_empty()
            && takes(Step::Penalties);
        let dry = config.uses_dry() && takes(Step::Dry);
        let tokens = tokens.as_deref().filter(|_| takes(Step::Infill));
        let greedy = config.temperature <= 0.0
            && config.dynatemp_range <= 0.0
            && config.mirostat == 0
            && tokens.is_none()
            && takes(Step::Temperature);
        *drew = !greedy;

        // The common greedy case needs no candidate list at all.
        if greedy && !penalize && !dry && config.logit_bias.is_empty() {
            let token = argmax(logits);
            if suppressed.binary_search(&token).is_err() {
                return token;
            }
        }

        candidates.clear();
        candidates.extend(logits.iter().enumerate().map(|(token, &logit)| Candidate {
            token: token as u32,
            logit,
        }));
        if candidates.is_empty() {
            return 0;
        }

        for &(token, bias) in &config.logit_bias {
            if let Some(candidate) = candidates.get_mut(token as usize) {
                candidate.logit += bias;
            }
        }
        rule_out(suppressed, candidates);
        // Mirostat takes the place of the other steps.
        if config.mirostat != 0 || greedy {
            if penalize {
                penalties(config, recent, history, candidates);
            }
            if dry {
                dry::apply(config, breakers, history, candidates);
            }
            return match greedy {
                true => best(candidates).token,
                false => mirostat(config, rng, mu, candidates, probabilities, logits.len()),
            };
        }

        // Whether the candidates are in order of logit, and what their
        // logits are still to be divided by.
        let (mut sorted, mut temperature) = (false, 1.0);
        for step in &config.order {
            // These five need the candidates in order, and their
            // probabilities.
            let ranked = match step {
                Step::Typical => config.typical_p < 1.0 && candidates.len() > 1,
                Step::TopP => config.top_p < 1.0,
                Step::MinP => config.min_p > 0.0,
                Step::Xtc => {
                    config.xtc_probability > 0.0
                        && config.xtc_threshold <= 0.5
                        && candidates.len() >= 2
                        && rng.next_f32() <= config.xtc_probability
                }
                Step::Infill => tokens.is_some(),
                _ => false,
            };
            if ranked {
                if !sorted {
                    candidates.sort_unstable_by(descending);
                    sorted = true;
                }
                softmax(candidates, temperature, probabilities);
            }
            match step {
                Step::Penalties if penalize => {
                    penalties(config, recent, history, candidates);
                    sorted = false;
                }
                Step::Dry if dry => {
                    dry::apply(config, breakers, history, candidates);
                    sorted = false;
                }
                Step::TopNSigma => top_n_sigma(config, candidates),
                // A partial selection finds the best without sorting the
                // whole vocabulary.
                Step::TopK if config.top_k > 0 && config.top_k < candidates.len() => {
                    if !sorted {
                        candidates.select_nth_unstable_by(config.top_k - 1, descending);
                    }
                    candidates.truncate(config.top_k);
                }
                Step::Typical if ranked => typical(config, order, candidates, probabilities),
                Step::Infill => {
                    if let Some(tokens) = tokens {
                        infill::apply(tokens, candidates, probabilities);
                    }
                }
                // The shortest prefix that reaches the target mass.
                Step::TopP if ranked => {
                    let mut cumulative = 0.0;
                    let mut keep = candidates.len();
                    for (index, probability) in probabilities.iter().enumerate() {
                        cumulative += probability;
                        if cumulative >= config.top_p {
                            keep = index + 1;
                            break;
                        }
                    }
                    candidates.truncate(keep.max(1));
                }
                // Relative to the most likely token.
                Step::MinP if ranked => {
                    let threshold = probabilities[0] * config.min_p;
                    let keep = probabilities.iter().take_while(|&&p| p >= threshold);
                    let keep = keep.count().max(1);
                    candidates.truncate(keep);
                }
                // With some probability, drop every token above the
                // threshold but the least likely of them, so that the
                // obvious choice is not always taken.
                Step::Xtc if ranked => {
                    let above = probabilities.iter();
                    let above = above.take_while(|&&p| p >= config.xtc_threshold).count();
                    if above >= 2 {
                        candidates.drain(..above - 1);
                    }
                }
                Step::Temperature => {
                    temperature = match config.dynatemp_range > 0.0 {
                        true => {
                            softmax(candidates, temperature, probabilities);
                            dynamic_temperature(probabilities, config)
                        }
                        false => config.temperature,
                    };
                    if temperature <= 0.0 {
                        let best = best(candidates);
                        candidates.clear();
                        candidates.push(best);
                        temperature = 1.0;
                    }
                }
                _ => {}
            }
        }

        // A draw proportional to probability, from the candidates in order,
        // so that the same seed draws the same.
        if !sorted {
            candidates.sort_unstable_by(descending);
        }
        softmax(candidates, temperature, probabilities);
        if config.adaptive_target >= 0.0 {
            let index = adaptive_draw(config, rng, *adaptive, candidates, probabilities);
            *drawn = Some(probabilities[index]);
            return candidates[index].token;
        }
        candidates[draw(rng, probabilities)].token
    }

    /// The tokens the last one was drawn from, most likely first, and their
    /// probabilities. Nothing that means anything when it was not drawn, but
    /// was the best one.
    pub fn odds(&self) -> impl Iterator<Item = (u32, f32)> + '_ {
        let tokens = self.candidates.iter().map(|candidate| candidate.token);
        tokens.zip(self.probabilities.iter().copied())
    }

    /// How likely the pick of `token` was, after the steps, and the `top`
    /// most likely tokens then. The best token has all of it when nothing was
    /// drawn, and so has one that was not picked here.
    pub fn choice(&self, token: u32, top: usize) -> Choice {
        let of = self.odds().find(|&(other, _)| self.drew && other == token);
        let Some((_, probability)) = of else {
            let top = [(token, 0.0)].into_iter().take(top);
            return Choice {
                token,
                log_probability: 0.0,
                top: top.collect(),
            };
        };
        let top = self.odds().take(top);
        Choice {
            token,
            log_probability: probability.ln(),
            top: top.map(|(token, p)| (token, p.ln())).collect(),
        }
    }

    /// What the tokens that were used so far have changed. Another sampler with
    /// the same settings [goes on](Self::go_on_from) from it.
    pub(crate) fn state(&self) -> [u8; STATE] {
        let mut state = [0; STATE];
        let words = self.rng.state.iter().flat_map(|word| word.to_le_bytes());
        let floats = [self.mu, self.adaptive.0, self.adaptive.1];
        let floats = floats.into_iter().flat_map(f32::to_le_bytes);
        let bytes = state.iter_mut().zip(words.chain(floats));
        bytes.for_each(|(to, from)| *to = from);
        state
    }

    /// Goes on from where a sampler with the same settings was.
    pub(crate) fn go_on_from(&mut self, state: &[u8; STATE]) {
        let (words, floats) = state.split_at(size_of_val(&self.rng.state));
        for (word, bytes) in self.rng.state.iter_mut().zip(words.chunks_exact(8)) {
            *word = u64::from_le_bytes(bytes.try_into().expect("eight bytes"));
        }
        let float = |at: usize| {
            let bytes = floats[4 * at..][..4].try_into();
            f32::from_le_bytes(bytes.expect("four bytes"))
        };
        self.mu = float(0);
        self.adaptive = (float(1), float(2));
    }

    /// Says that the token picked last was used. A token may be picked again
    /// instead, when a grammar rules the first one out.
    pub fn accept(&mut self) {
        if let Some(probability) = self.drawn.take() {
            let decay = self.config.adaptive_decay.clamp(0.0, 0.99);
            let (sum, weight) = self.adaptive;
            self.adaptive = (probability + decay * sum, 1.0 + decay * weight);
        }
    }
}

/// The order of candidates by how likely they are.
fn descending(a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
    b.logit.total_cmp(&a.logit)
}

/// The candidate for `token`, among the whole vocabulary or what earlier
/// steps left of it.
fn find(candidates: &mut [Candidate], token: u32) -> Option<&mut Candidate> {
    let place = match candidates.get(token as usize) {
        Some(candidate) if candidate.token == token => token as usize,
        _ => candidates.iter().position(|c| c.token == token)?,
    };
    Some(&mut candidates[place])
}

/// Takes the penalties off the logits of recent tokens.
fn penalties(
    config: &SamplerConfig,
    recent: &mut Vec<u32>,
    history: &[u32],
    candidates: &mut [Candidate],
) {
    // Sorting the recent tokens puts equal ones next to each other, so each
    // distinct token is handled once, with its count.
    recent.clear();
    recent.extend_from_slice(&history[history.len().saturating_sub(config.repeat_last_n)..]);
    recent.sort_unstable();
    for uses in recent.chunk_by(|a, b| a == b) {
        let token = uses[0];
        let Some(candidate) = find(candidates, token) else {
            continue;
        };
        // Dividing a negative logit would raise it, so those are multiplied
        // instead.
        if candidate.logit > 0.0 {
            candidate.logit /= config.repeat_penalty;
        } else {
            candidate.logit *= config.repeat_penalty;
        }
        candidate.logit -= uses.len() as f32 * config.frequency_penalty + config.presence_penalty;
    }
}

/// Keeps the candidates within some standard deviations of the best.
fn top_n_sigma(config: &SamplerConfig, candidates: &mut Vec<Candidate>) {
    if config.top_n_sigma <= 0.0 || candidates.len() <= 1 {
        return;
    }
    let finite = candidates.iter().filter(|c| c.logit > f32::NEG_INFINITY);
    let (count, sum, max) = finite.fold((0usize, 0f64, f32::NEG_INFINITY), |acc, c| {
        (acc.0 + 1, acc.1 + c.logit as f64, acc.2.max(c.logit))
    });
    if count > 0 {
        let mean = sum / count as f64;
        let variance = candidates
            .iter()
            .filter(|c| c.logit > f32::NEG_INFINITY)
            .map(|c| (c.logit as f64 - mean).powi(2))
            .sum::<f64>()
            / count as f64;
        let floor = max - config.top_n_sigma * variance.sqrt() as f32;
        candidates.retain(|c| c.logit >= floor);
    }
}

/// Ranks the candidates by how far each one's surprise is from the entropy,
/// and keeps the closest ones up to the target mass, in order of logit.
fn typical(
    config: &SamplerConfig,
    order: &mut Vec<usize>,
    candidates: &mut Vec<Candidate>,
    probabilities: &[f32],
) {
    let entropy: f32 = probabilities
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.ln())
        .sum();
    let distance = |p: f32| (-p.ln() - entropy).abs();
    order.clear();
    order.extend(0..candidates.len());
    order.sort_by(|&a, &b| distance(probabilities[a]).total_cmp(&distance(probabilities[b])));
    let mut cumulative = 0.0;
    let mut keep = order.len();
    for (rank, &index) in order.iter().enumerate() {
        cumulative += probabilities[index];
        if cumulative > config.typical_p {
            keep = rank + 1;
            break;
        }
    }
    let mut kept = vec![false; candidates.len()];
    order[..keep].iter().for_each(|&index| kept[index] = true);
    let mut flags = kept.iter();
    candidates.retain(|_| *flags.next().unwrap_or(&false));
}

/// Adaptive-p: an index drawn with a preference for probabilities near the
/// target. The target moves against the average of the earlier choices, so
/// that they come out at the wanted one over time. The logits are replaced
/// by a curve that peaks at the target, quadratic near it and linear further
/// away. `probabilities` is left as it was. Follows llama.cpp.
fn adaptive_draw(
    config: &SamplerConfig,
    rng: &mut Rng,
    (sum, weight): (f32, f32),
    candidates: &mut [Candidate],
    probabilities: &[f32],
) -> usize {
    let target = config.adaptive_target.clamp(0.0, 1.0);
    let adapted = if weight == 0.0 {
        target
    } else {
        (2.0 * target - sum / weight).clamp(0.0, 1.0)
    };
    for (candidate, &probability) in candidates.iter_mut().zip(probabilities) {
        if candidate.logit > f32::NEG_INFINITY {
            let distance = ((probability - adapted) / 0.3).abs();
            candidate.logit = 5.0 - 10.0 * distance * distance / (1.0 + distance);
        }
    }
    let mut preferred = Vec::new();
    softmax(candidates, 1.0, &mut preferred);
    draw(rng, &preferred)
}

/// The temperature for candidates with these probabilities: from
/// `temperature - range` for a certain choice to `temperature + range` for a
/// uniform one, by the normalized entropy raised to the exponent.
fn dynamic_temperature(probabilities: &[f32], config: &SamplerConfig) -> f32 {
    if probabilities.len() <= 1 {
        return config.temperature;
    }
    let low = (config.temperature - config.dynatemp_range).max(0.0);
    let high = config.temperature + config.dynatemp_range;
    let entropy: f32 = probabilities
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.ln())
        .sum();
    let normalized = entropy / (probabilities.len() as f32).ln();
    low + (high - low) * normalized.powf(config.dynatemp_exponent)
}

/// Picks an index with the given probabilities, which sum to one.
fn draw(rng: &mut Rng, probabilities: &[f32]) -> usize {
    let target = rng.next_f32();
    let mut cumulative = 0.0;
    for (index, probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if target < cumulative {
            return index;
        }
    }
    // Rounding can leave the total a hair under one. A banned token, which
    // has no probability at all, is still not drawn.
    probabilities.iter().rposition(|&p| p > 0.0).unwrap_or(0)
}

/// Mirostat, after the temperature: truncates the candidates so that the
/// surprise of the chosen token, `-log2 p`, stays near `tau`, and moves its
/// estimate `mu` after each choice. Version 1 sets top-k from an estimate
/// of how the probabilities fall off (Zipf's exponent over the 100 most
/// likely tokens). Version 2 keeps the tokens whose surprise is under `mu`.
/// Both follow llama.cpp.
fn mirostat(
    config: &SamplerConfig,
    rng: &mut Rng,
    mu: &mut f32,
    candidates: &mut Vec<Candidate>,
    probabilities: &mut Vec<f32>,
    n_vocab: usize,
) -> u32 {
    candidates.sort_unstable_by(|a, b| b.logit.total_cmp(&a.logit));
    if config.temperature <= 0.0 {
        return candidates[0].token;
    }
    softmax(candidates, config.temperature, probabilities);
    if config.mirostat == 1 {
        let m = 100.min(candidates.len());
        let (mut sum_ti_bi, mut sum_ti_sq) = (0.0f32, 0.0f32);
        for i in 0..m.saturating_sub(1) {
            let t_i = ((i + 2) as f32 / (i + 1) as f32).ln();
            let b_i = (probabilities[i] / probabilities[i + 1]).ln();
            sum_ti_bi += t_i * b_i;
            sum_ti_sq += t_i * t_i;
        }
        let s_hat = sum_ti_bi / sum_ti_sq;
        let epsilon_hat = s_hat - 1.0;
        let k = ((epsilon_hat * 2f32.powf(*mu)) / (1.0 - (n_vocab as f32).powf(-epsilon_hat)))
            .powf(1.0 / s_hat);
        // A degenerate estimate keeps one token, as llama.cpp's cast does.
        let k = if k.is_finite() && k >= 1.0 {
            k as usize
        } else {
            1
        };
        candidates.truncate(k.max(1));
    } else {
        let keep = probabilities
            .iter()
            .take_while(|&&p| -p.log2() <= *mu)
            .count();
        candidates.truncate(keep.max(1));
    }
    softmax(candidates, config.temperature, probabilities);
    let index = draw(rng, probabilities);
    let surprise = -probabilities[index].log2();
    *mu -= config.mirostat_eta * (surprise - config.mirostat_tau);
    candidates[index].token
}

/// Index of the largest logit. The first one wins a tie.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (index, &logit) in logits.iter().enumerate() {
        if logit > logits[best] {
            best = index;
        }
    }
    best as u32
}

/// Rules out the tokens that the model's file says are never to be written:
/// they stand for an image, say, or were never trained. This comes after the
/// biases, so none brings them back. Where a grammar has left nothing else,
/// they stay, since the grammar has the last word.
fn rule_out(suppressed: &[u32], candidates: &mut [Candidate]) {
    let others = |candidate: &Candidate| {
        candidate.logit > f32::NEG_INFINITY && suppressed.binary_search(&candidate.token).is_err()
    };
    if suppressed.is_empty() || !candidates.iter().any(others) {
        return;
    }
    for &token in suppressed {
        if let Some(candidate) = candidates.get_mut(token as usize) {
            candidate.logit = f32::NEG_INFINITY;
        }
    }
}

/// The candidate with the largest logit. The lowest token id wins a tie.
fn best(candidates: &[Candidate]) -> Candidate {
    let mut best = candidates[0];
    for candidate in candidates {
        if candidate.logit > best.logit {
            best = *candidate;
        }
    }
    best
}

/// Writes the probabilities of `candidates` at `temperature` to `out`.
fn softmax(candidates: &[Candidate], temperature: f32, out: &mut Vec<f32>) {
    out.clear();
    let max = candidates
        .iter()
        .fold(f32::NEG_INFINITY, |max, c| max.max(c.logit));
    out.extend(
        candidates
            .iter()
            .map(|c| ((c.logit - max) / temperature).exp()),
    );
    let total: f32 = out.iter().sum();
    out.iter_mut().for_each(|p| *p /= total);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sampler for the infill step over a vocabulary of a few pieces of
    /// code, where token 0 ends the text.
    fn filling(steps: &str, temperature: f32) -> Sampler {
        let pieces = ["", "re", "return", "ret", "x", "y", "z", " ", "w"];
        let tokens = TokenBytes::collect(0..pieces.len() as u32, vec![0], |token, out| {
            out.extend_from_slice(pieces[token as usize].as_bytes());
        });
        let config = SamplerConfig {
            order: Step::parse_order(steps).unwrap(),
            temperature,
            ..Default::default()
        };
        Sampler::new(config).with_tokens(Arc::new(tokens))
    }

    /// The tokens left for the last draw, with logits that give these
    /// probabilities.
    fn left(sampler: &mut Sampler, probabilities: &[f32]) -> Vec<u32> {
        let logits: Vec<f32> = probabilities.iter().map(|p| p.ln()).collect();
        sampler.sample(&logits, &[]);
        sampler.odds().map(|(token, _)| token).collect()
    }

    #[test]
    fn a_gap_is_filled_only_as_far_as_the_model_is_sure() {
        let mut sampler = filling("infill", 1.0);
        // An end with a fair share wins, though it is not the most likely.
        let ending = [0.05, 0.0, 0.0, 0.0, 0.75, 0.2, 0.0, 0.0, 0.0];
        assert_eq!(left(&mut sampler, &ending), [0]);
        // Tokens that begin alike count together, for the likeliest of them.
        let same = [0.001, 0.15, 0.16, 0.14, 0.549, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(left(&mut sampler, &same), [4, 2, 0]);
        // Ways that are too unlikely go: those under a fifth, and then those
        // under an even share of what is left.
        let some = [0.001, 0.0, 0.0, 0.0, 0.5, 0.31, 0.189, 0.0, 0.0];
        assert_eq!(left(&mut sampler, &some), [4, 5, 0]);
        let one = [0.001, 0.0, 0.0, 0.0, 0.74, 0.239, 0.02, 0.0, 0.0];
        assert_eq!(left(&mut sampler, &one), [4, 0]);
        // When all are, the text ends.
        let none = [0.001, 0.0, 0.0, 0.17, 0.17, 0.17, 0.17, 0.16, 0.159];
        assert_eq!(left(&mut sampler, &none), [0]);
        assert_eq!((sampler.top_needed(), sampler.drew), (None, true));

        // It comes in its place in the order, also when the best token is
        // wanted.
        let mut sampler = filling("top_k;infill;temperature", 0.0);
        assert_eq!(sampler.top_needed(), Some(40));
        assert_eq!(left(&mut sampler, &ending), [0]);
        assert_eq!(left(&mut sampler, &same), [4]);
        // Without the vocabulary it is left out.
        let mut sampler = Sampler::new(sampler.config().clone());
        assert_eq!(sampler.top_needed(), Some(1));
        assert_eq!(sampler.sample(&ending.map(f32::ln), &[]), 4);
    }

    #[test]
    fn the_odds_of_a_draw_are_known() {
        let config = SamplerConfig {
            top_k: 2,
            order: vec![Step::TopK],
            ..Default::default()
        };
        let mut sampler = Sampler::new(config);
        let logits = [0.1f32, 0.6, 0.3].map(f32::ln);
        let token = sampler.sample(&logits, &[]);
        let choice = sampler.choice(token, 5);
        let near = |a: f32, b: f32| (a.exp() - b).abs() < 1e-6;
        assert_eq!(
            (choice.top.len(), choice.top[0].0, choice.top[1].0),
            (2, 1, 2)
        );
        assert!(near(choice.top[0].1, 2.0 / 3.0) && near(choice.top[1].1, 1.0 / 3.0));
        let of = choice
            .top
            .iter()
            .find(|(other, _)| *other == token)
            .unwrap();
        assert_eq!(choice.log_probability, of.1);
        assert_eq!(sampler.choice(token, 1).top.len(), 1);
        // The best token was not drawn, and had no other beside it.
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        });
        assert_eq!(sampler.sample(&logits, &[]), 1);
        assert_eq!(sampler.choice(1, 5).top, [(1, 0.0)]);
    }

    #[test]
    fn tokens_that_are_never_written_are_never_picked() {
        let greedy = SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        };
        let without = |config: &SamplerConfig, tokens: &[u32]| {
            let mut sampler = Sampler::new(config.clone());
            sampler.suppressed = tokens.to_vec();
            sampler
        };
        let logits = [1.0f32, 5.0, 4.0, 3.0, 2.0];
        assert_eq!(without(&greedy, &[]).sample(&logits, &[]), 1);
        assert_eq!(without(&greedy, &[0, 4]).sample(&logits, &[]), 1);
        assert_eq!(without(&greedy, &[1, 2]).sample(&logits, &[]), 3);
        // No bias brings one back, and a draw never finds one.
        let biased = SamplerConfig {
            logit_bias: vec![(1, 100.0), (4, 1.0)],
            ..greedy.clone()
        };
        assert_eq!(without(&biased, &[1]).sample(&logits, &[]), 2);
        for mirostat in [0, 2] {
            let mut sampler = without(
                &SamplerConfig {
                    temperature: 5.0,
                    top_p: 1.0,
                    min_p: 0.0,
                    mirostat,
                    ..Default::default()
                },
                &[1, 3],
            );
            let mut seen = [false; 5];
            for _ in 0..500 {
                seen[sampler.sample(&logits, &[]) as usize] = true;
            }
            assert_eq!(
                seen,
                [true, false, true, false, true],
                "mirostat {mirostat}"
            );
        }
        // Where a grammar has left nothing else, such a token is written.
        let mut only = [f32::NEG_INFINITY; 5];
        only[3] = -2.0;
        assert_eq!(without(&greedy, &[1, 3]).sample(&only, &[]), 3);

        // A GPU has to send as many more of the best tokens.
        assert_eq!(without(&greedy, &[1, 3]).top_needed(), Some(3));
        let drawn = SamplerConfig::default();
        assert_eq!(without(&drawn, &[1, 3]).top_needed(), Some(42));
    }

    #[test]
    fn picks_say_how_many_of_the_best_tokens_they_need() {
        let base = SamplerConfig::default();
        assert_eq!(Sampler::new(base.clone()).top_needed(), Some(40));
        let greedy = SamplerConfig {
            temperature: 0.0,
            ..base.clone()
        };
        assert_eq!(Sampler::new(greedy).top_needed(), Some(1));
        let all = [
            SamplerConfig {
                top_k: 0,
                ..base.clone()
            },
            SamplerConfig {
                repeat_penalty: 1.1,
                ..base.clone()
            },
            SamplerConfig {
                logit_bias: vec![(3, 1.0)],
                ..base.clone()
            },
            SamplerConfig {
                mirostat: 2,
                ..base.clone()
            },
            SamplerConfig {
                top_n_sigma: 1.0,
                ..base.clone()
            },
            SamplerConfig {
                order: Step::parse_order("top_p;top_k;temperature").unwrap(),
                ..base.clone()
            },
        ];
        for config in all {
            assert_eq!(
                Sampler::new(config.clone()).top_needed(),
                None,
                "{config:?}"
            );
        }
    }

    /// Where a sampler needs only the most likely tokens, logits that have
    /// only theirs pick what all of them pick, seed for seed.
    #[test]
    fn the_best_tokens_pick_what_all_pick() {
        let mut values = Rng::new(17);
        let logits: Vec<f32> = (0..5000).map(|_| 12.0 * values.next_f32() - 4.0).collect();
        let mut kept: Vec<usize> = (0..logits.len()).collect();
        kept.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let mut top = vec![f32::NEG_INFINITY; logits.len()];
        for &token in &kept[..128] {
            top[token] = logits[token];
        }
        let configs = [
            SamplerConfig::default(),
            SamplerConfig {
                temperature: 0.0,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                temperature: 1.5,
                top_k: 100,
                top_p: 0.5,
                min_p: 0.0,
                xtc_probability: 0.5,
                xtc_threshold: 0.1,
                dynatemp_range: 0.5,
                ..SamplerConfig::default()
            },
        ];
        for config in configs {
            assert!(
                Sampler::new(config.clone())
                    .top_needed()
                    .is_some_and(|k| k <= 128)
            );
            for seed in 0..50 {
                let config = SamplerConfig {
                    seed,
                    ..config.clone()
                };
                let (mut a, mut b) = (Sampler::new(config.clone()), Sampler::new(config));
                assert_eq!(a.sample(&logits, &[]), b.sample(&top, &[]), "seed {seed}");
            }
        }
    }

    #[test]
    fn steps_run_in_the_order_given() {
        // Probabilities of about 0.63, 0.23, 0.09 and 0.03.
        let logits = [3.0f32, 2.0, 1.0, 0.0];
        let drawn = |order: &str, temperature: f32| {
            let mut seen = [false; 4];
            for seed in 0..300 {
                let config = SamplerConfig {
                    temperature,
                    top_k: 0,
                    top_p: 0.8,
                    min_p: 0.0,
                    order: Step::parse_order(order).unwrap(),
                    seed,
                    ..SamplerConfig::default()
                };
                seen[Sampler::new(config).sample(&logits, &[]) as usize] = true;
            }
            seen
        };
        // Top-p before the temperature keeps the best two, whatever that is.
        assert_eq!(drawn("top_p;temperature", 8.0), [true, true, false, false]);
        // After a high one the four are almost as likely as each other.
        assert_eq!(drawn("temperature,top_p", 8.0), [true; 4]);
        // And after a low one only the best is left.
        assert_eq!(drawn("temp;nucleus", 0.4), [true, false, false, false]);
        // Without a temperature it is 1, also when that is set to 0.
        assert_eq!(drawn("top-p", 0.0), [true, true, false, false]);
        assert_eq!(drawn("", 0.0), [true; 4]);
        assert_eq!(drawn("temperature", 0.0), [true, false, false, false]);
        assert!(Step::parse_order("top_k;wishes").is_err());
        assert_eq!(
            Step::parse_order("penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature"),
            Ok(Step::DEFAULT.to_vec())
        );
    }

    #[test]
    fn penalties_find_what_earlier_steps_left() {
        let logits = [1.0f32, 5.0, 4.0, 3.0];
        let config = SamplerConfig {
            temperature: 0.5,
            top_k: 2,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 50.0,
            dry_multiplier: 1.0,
            order: Step::parse_order("top_k;penalties;dry;temperature").unwrap(),
            ..SamplerConfig::default()
        };
        // Tokens 1 and 2 are left. One was used, so it is the other.
        for seed in 0..20 {
            let config = SamplerConfig {
                seed,
                ..config.clone()
            };
            let mut sampler = Sampler::new(config);
            assert_eq!(sampler.sample(&logits, &[1, 3, 1, 3, 0]), 2);
        }
    }

    #[test]
    fn frequency_and_presence_penalties_count_recent_uses() {
        // Four equal logits. Token 1 was used three times, token 2 once.
        let logits = [2.0f32, 2.0, 2.0, 2.0];
        let history = [1, 2, 1, 1];
        let greedy = |frequency_penalty: f32, presence_penalty: f32| {
            let config = SamplerConfig {
                temperature: 0.0,
                frequency_penalty,
                presence_penalty,
                ..SamplerConfig::default()
            };
            let mut sampler = Sampler::new(config);
            sampler.sample(&logits, &history);
            sampler
                .candidates
                .iter()
                .map(|candidate| candidate.logit)
                .collect::<Vec<f32>>()
        };
        // Per use: three uses cost three times as much as one.
        assert_eq!(greedy(0.5, 0.0), [2.0, 0.5, 1.5, 2.0]);
        // Per token: any number of uses costs the same.
        assert_eq!(greedy(0.0, 0.5), [2.0, 1.5, 1.5, 2.0]);
        assert_eq!(greedy(0.5, 0.25), [2.0, 0.25, 1.25, 2.0]);
    }

    #[test]
    fn the_repeat_penalty_applies_once_per_token() {
        let config = SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 2.0,
            ..SamplerConfig::default()
        };
        let mut sampler = Sampler::new(config);
        // Token 0 was used twice and still pays the penalty once.
        assert_eq!(sampler.sample(&[4.0, 3.0, -1.0], &[0, 0, 2]), 1);
        let logits: Vec<f32> = sampler
            .candidates
            .iter()
            .map(|candidate| candidate.logit)
            .collect();
        assert_eq!(logits, [2.0, 3.0, -2.0]);
    }

    fn config() -> SamplerConfig {
        SamplerConfig {
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            ..Default::default()
        }
    }

    /// Draws `n` tokens and counts how often each id comes up.
    fn histogram(config: SamplerConfig, logits: &[f32], n: usize) -> Vec<usize> {
        let mut sampler = Sampler::new(config);
        let mut counts = vec![0; logits.len()];
        for _ in 0..n {
            counts[sampler.sample(logits, &[]) as usize] += 1;
        }
        counts
    }

    #[test]
    fn adaptive_p_keeps_the_choices_near_its_target() {
        // Probabilities 0.4, 0.3, 0.2 and 0.1.
        let logits: Vec<f32> = [0.4f32, 0.3, 0.2, 0.1].iter().map(|p| p.ln()).collect();
        for target in [0.12f32, 0.2, 0.3, 0.38] {
            let mut sampler = Sampler::new(SamplerConfig {
                temperature: 1.0,
                adaptive_target: target,
                ..config()
            });
            let mut total = 0.0;
            for _ in 0..4000 {
                let token = sampler.sample(&logits, &[]);
                sampler.accept();
                total += logits[token as usize].exp();
            }
            let mean = total / 4000.0;
            assert!((mean - target).abs() < 0.04, "{target}: {mean}");
        }
        // A pick that is not accepted changes nothing.
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 1.0,
            adaptive_target: 0.3,
            ..config()
        });
        let before = sampler.adaptive;
        sampler.sample(&logits, &[]);
        assert_eq!(sampler.adaptive, before);
        // Off, it draws as always.
        let counts = histogram(
            SamplerConfig {
                temperature: 1.0,
                ..config()
            },
            &logits,
            20_000,
        );
        assert!(
            (counts[0] as f64 / 20_000.0 - 0.4).abs() < 0.02,
            "{counts:?}"
        );
    }

    #[test]
    fn zero_temperature_is_greedy() {
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        });
        assert_eq!(sampler.sample(&[0.1, 2.0, -1.0, 2.0], &[]), 1);
        assert_eq!(argmax(&[-5.0, -1.0, -3.0]), 1);
        assert_eq!(argmax(&[]), 0);
    }

    #[test]
    fn draws_follow_the_distribution() {
        // Probabilities 0.090, 0.245, 0.665.
        let counts = histogram(
            SamplerConfig {
                temperature: 1.0,
                ..config()
            },
            &[0.0, 1.0, 2.0],
            20_000,
        );
        let share = |index: usize| counts[index] as f64 / 20_000.0;
        assert!((share(0) - 0.090).abs() < 0.015, "{counts:?}");
        assert!((share(1) - 0.245).abs() < 0.02, "{counts:?}");
        assert!((share(2) - 0.665).abs() < 0.02, "{counts:?}");
    }

    #[test]
    fn temperature_sharpens_and_flattens() {
        let logits = [0.0, 1.0, 2.0];
        let cold = histogram(
            SamplerConfig {
                temperature: 0.2,
                ..config()
            },
            &logits,
            5_000,
        );
        let hot = histogram(
            SamplerConfig {
                temperature: 5.0,
                ..config()
            },
            &logits,
            5_000,
        );
        assert!(cold[2] > 4_900, "{cold:?}");
        assert!(hot[0] > 1_200, "{hot:?}");
    }

    #[test]
    fn top_k_limits_the_candidates() {
        let logits = [1.0, 5.0, 4.0, 0.0, 4.5];
        let counts = histogram(
            SamplerConfig {
                top_k: 2,
                temperature: 3.0,
                ..config()
            },
            &logits,
            4_000,
        );
        assert_eq!(counts[0] + counts[2] + counts[3], 0, "{counts:?}");
        assert!(counts[1] > 0 && counts[4] > 0);
    }

    #[test]
    fn top_p_keeps_the_head_of_the_distribution() {
        // Probabilities 0.64, 0.23, 0.09, 0.03: the first two reach 0.8.
        let logits = [3.0, 2.0, 1.0, 0.0];
        let counts = histogram(
            SamplerConfig {
                top_p: 0.8,
                temperature: 1.0,
                ..config()
            },
            &logits,
            4_000,
        );
        assert_eq!(counts[2] + counts[3], 0, "{counts:?}");
        assert!(counts[0] > 0 && counts[1] > 0);
        // The best token always survives.
        let counts = histogram(
            SamplerConfig {
                top_p: 0.0,
                ..config()
            },
            &logits,
            100,
        );
        assert_eq!(counts[0], 100);
    }

    #[test]
    fn min_p_drops_the_unlikely() {
        let logits = [3.0, 2.0, 1.0, -8.0];
        let counts = histogram(
            SamplerConfig {
                min_p: 0.2,
                temperature: 1.0,
                ..config()
            },
            &logits,
            4_000,
        );
        // Relative to the best: 1.0, 0.37, 0.14, 0.00002.
        assert_eq!(counts[2] + counts[3], 0, "{counts:?}");
        assert!(counts[1] > 0);
    }

    #[test]
    fn repetition_penalty_moves_away_from_recent_tokens() {
        let logits = [2.0, 1.9, -1.0];
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.5,
            ..config()
        });
        assert_eq!(sampler.sample(&logits, &[]), 0);
        assert_eq!(sampler.sample(&logits, &[0]), 1);
        // Negative logits are pushed further down, not up.
        assert_eq!(sampler.sample(&[-1.0, -1.2], &[0]), 1);
        // Tokens outside the window are not penalized.
        let mut windowed = Sampler::new(SamplerConfig {
            repeat_last_n: 1,
            ..sampler.config().clone()
        });
        assert_eq!(windowed.sample(&logits, &[0, 2]), 0);
        // Ids outside the vocabulary in the history are ignored.
        assert_eq!(sampler.sample(&logits, &[99]), 0);
    }

    #[test]
    fn a_seed_repeats_its_choices() {
        let logits: Vec<f32> = (0..50).map(|i| (i % 7) as f32 * 0.3).collect();
        let draw = |seed: u64| {
            let mut sampler = Sampler::new(SamplerConfig {
                seed,
                ..Default::default()
            });
            (0..40)
                .map(|_| sampler.sample(&logits, &[]))
                .collect::<Vec<u32>>()
        };
        assert_eq!(draw(7), draw(7));
        assert_ne!(draw(7), draw(8));
    }

    #[test]
    fn random_floats_stay_in_range() {
        let mut rng = Rng::new(0);
        let mut sum = 0.0f64;
        for _ in 0..10_000 {
            let value = rng.next_f32();
            assert!((0.0..1.0).contains(&value));
            sum += value as f64;
        }
        assert!((sum / 10_000.0 - 0.5).abs() < 0.02);
    }

    #[test]
    fn degenerate_inputs_do_not_panic() {
        let mut sampler = Sampler::new(SamplerConfig::default());
        assert_eq!(sampler.sample(&[], &[]), 0);
        assert_eq!(sampler.sample(&[1.0], &[0, 0, 0]), 0);
        let token = sampler.sample(&[f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY], &[]);
        assert_eq!(token, 1);
    }

    /// Logits whose probabilities are `0.5, 0.2, 0.2, 0.1`.
    fn four() -> [f32; 4] {
        [0.5f32.ln(), 0.2f32.ln(), 0.2f32.ln(), 0.1f32.ln()]
    }

    #[test]
    fn logit_bias_raises_and_bans_tokens() {
        let greedy = |logit_bias: Vec<(u32, f32)>| {
            let mut sampler = Sampler::new(SamplerConfig {
                temperature: 0.0,
                logit_bias,
                ..SamplerConfig::default()
            });
            sampler.sample(&[1.0, 2.0, 3.0], &[])
        };
        assert_eq!(greedy(vec![]), 2);
        assert_eq!(greedy(vec![(0, 5.0)]), 0);
        assert_eq!(greedy(vec![(2, f32::NEG_INFINITY)]), 1);
        // A token outside the vocabulary is ignored.
        assert_eq!(greedy(vec![(9, 5.0)]), 2);
    }

    #[test]
    fn top_n_sigma_keeps_tokens_near_the_best() {
        let logits = [10.0, 9.5, 0.0, 0.0, 0.0, 0.0];
        let config = SamplerConfig {
            top_n_sigma: 1.0,
            ..config()
        };
        let counts = histogram(config, &logits, 2000);
        assert!(counts[0] > 0 && counts[1] > 0);
        assert_eq!(counts[2..].iter().sum::<usize>(), 0, "{counts:?}");
    }

    #[test]
    fn typical_keeps_the_tokens_of_typical_surprise() {
        // The entropy is 1.22 nats. Tokens 1 and 2, with a surprise of 1.61,
        // are closer to it than token 0 (0.69), and together pass 0.3.
        let config = SamplerConfig {
            typical_p: 0.3,
            ..config()
        };
        let counts = histogram(config, &four(), 2000);
        assert_eq!((counts[0], counts[3]), (0, 0), "{counts:?}");
        assert!(counts[1] > 0 && counts[2] > 0);
    }

    #[test]
    fn xtc_drops_the_likeliest_tokens_but_the_last_above_its_threshold() {
        // Three tokens reach 0.15, so the first two are dropped every time.
        let config = SamplerConfig {
            xtc_probability: 1.0,
            xtc_threshold: 0.15,
            ..config()
        };
        let counts = histogram(config.clone(), &four(), 2000);
        assert_eq!((counts[0], counts[1]), (0, 0), "{counts:?}");
        assert!(counts[2] > 0 && counts[3] > 0);
        // A threshold above one half turns it off.
        let off = SamplerConfig {
            xtc_threshold: 0.6,
            ..config
        };
        assert!(histogram(off, &four(), 2000)[0] > 0);
    }

    #[test]
    fn dynamic_temperature_follows_the_entropy() {
        let config = SamplerConfig {
            temperature: 1.0,
            dynatemp_range: 0.5,
            ..SamplerConfig::default()
        };
        // A uniform choice gets the highest temperature, a certain one the
        // lowest.
        assert!((dynamic_temperature(&[0.25; 4], &config) - 1.5).abs() < 1e-5);
        assert!((dynamic_temperature(&[1.0, 0.0, 0.0], &config) - 0.5).abs() < 1e-5);
        let half = dynamic_temperature(&[0.5, 0.5, 0.0, 0.0], &config);
        assert!(half > 0.5 && half < 1.5);
        assert_eq!(dynamic_temperature(&[1.0], &config), 1.0);
    }

    #[test]
    fn mirostat_follows_its_target_surprise() {
        for version in [1, 2] {
            // A target far below any token's surprise leaves the best one.
            let mut sampler = Sampler::new(SamplerConfig {
                temperature: 1.0,
                mirostat: version,
                mirostat_tau: 0.01,
                ..SamplerConfig::default()
            });
            for _ in 0..20 {
                assert_eq!(sampler.sample(&four(), &[]), 0, "version {version}");
            }
            // A high target lets every token through, and moves `mu`.
            let config = SamplerConfig {
                temperature: 1.0,
                mirostat: version,
                mirostat_tau: 8.0,
                ..config()
            };
            let counts = histogram(config.clone(), &four(), 2000);
            assert!(
                counts.iter().all(|&count| count > 0),
                "version {version}: {counts:?}"
            );
            let mut sampler = Sampler::new(config);
            let start = sampler.mu;
            sampler.sample(&four(), &[]);
            assert_ne!(sampler.mu, start);
        }
    }

    #[test]
    fn model_files_set_the_defaults_they_recommend() {
        use crate::gguf::Gguf;
        use crate::gguf::testing::Builder;
        let mut builder = Builder::new();
        builder
            .string("general.architecture", "llama")
            .f32("general.sampling.temp", 1.0)
            .u32("general.sampling.top_k", 64)
            .f32("general.sampling.top_p", 0.95)
            .u32("general.sampling.mirostat", 2);
        let file = Gguf::from_bytes(builder.build()).unwrap();
        let config = SamplerConfig::from_model_file(&file);
        assert_eq!(
            (config.temperature, config.top_k, config.top_p),
            (1.0, 64, 0.95)
        );
        assert_eq!(config.mirostat, 2);
        // What the file does not name keeps the built-in default.
        assert_eq!(config.min_p, SamplerConfig::default().min_p);
    }
}
