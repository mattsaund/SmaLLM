//! Diffusion models, which fill in a whole answer at once.
//!
//! The answer starts as a row of mask tokens behind the prompt. Both together
//! are the canvas. Every step reads the canvas, where each token attends to
//! all the others, guesses a token for every mask, and puts in the guesses
//! the model is most sure of. A schedule says how many, so that no mask is
//! left after the last step.
//!
//! The steps, the schedules and the order of the guesses are those of
//! llama.cpp's `llama-diffusion-cli`. A step that would put nothing in is
//! skipped here, and so are the blocks behind the end of the answer.

#[cfg(test)]
mod tests;

use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::model::{CacheType, Diffusion, Model, Session, SessionConfig};
use crate::sampler::{Rng, Sampler, SamplerConfig, Step, argmax};

/// Tokens of a canvas, unless another size is asked for.
pub const DEFAULT_CANVAS: usize = 512;

/// Which guesses are put in first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Algorithm {
    /// Any of them. Each is put in by chance, whatever the others are.
    Origin,
    /// Those chosen among the least alternatives: the lowest entropy.
    Entropy,
    /// Those furthest ahead of the second most likely token.
    Margin,
    /// Any of them, as many as the schedule says.
    Random,
    /// The most likely ones.
    #[default]
    Confidence,
}

impl Algorithm {
    /// Every choice, in the order of llama.cpp's numbers for them.
    pub const ALL: [Algorithm; 5] = [
        Algorithm::Origin,
        Algorithm::Entropy,
        Algorithm::Margin,
        Algorithm::Random,
        Algorithm::Confidence,
    ];

    /// The name of the choice, as given on the command line.
    pub fn name(self) -> &'static str {
        match self {
            Algorithm::Origin => "origin",
            Algorithm::Entropy => "entropy",
            Algorithm::Margin => "margin",
            Algorithm::Random => "random",
            Algorithm::Confidence => "confidence",
        }
    }

    /// Looks up a choice by its name, or by llama.cpp's number for it.
    pub fn from_name(name: &str) -> Option<Algorithm> {
        let mut all = Algorithm::ALL.into_iter().enumerate();
        all.find(|(number, choice)| choice.name() == name || number.to_string() == name)
            .map(|(_, choice)| choice)
    }
}

/// How many guesses each step puts in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Schedule {
    /// The canvas is filled in as a whole. The share of masks goes down
    /// evenly, from one to `eps`, and the last step puts in what is left.
    /// Dream and RND1 were made for this.
    Timesteps { eps: f32 },
    /// Blocks of `length` tokens are filled in one after the other, each with
    /// the same number of steps, and about as many guesses at every one.
    /// LLaDA was made for this.
    Blocks { length: usize },
}

impl Schedule {
    /// The schedule a model was made for, as llama.cpp's documentation has
    /// it.
    fn of(diffusion: &Diffusion) -> Schedule {
        match diffusion.blocks {
            true => Schedule::Blocks { length: 32 },
            false => Schedule::Timesteps { eps: 1e-3 },
        }
    }

    /// The parts of a canvas of `len` tokens to fill in one after the other,
    /// and the steps each of them takes out of `steps`.
    fn parts(self, prompt: usize, len: usize, steps: usize) -> (Vec<Range<usize>>, usize) {
        match self {
            // Masks in the prompt are filled in as well.
            Schedule::Timesteps { .. } => (std::iter::once(0..len).collect(), steps),
            Schedule::Blocks { length } => {
                let starts = (prompt..len).step_by(length);
                let blocks = starts.map(|start| start..(start + length).min(len));
                // As if the prompt had blocks of its own.
                (blocks.collect(), steps.div_ceil(len.div_ceil(length)))
            }
        }
    }

    /// Guesses to put in at step `step` of `steps`, with `left` masks of
    /// `all` left.
    fn count(self, step: usize, steps: usize, left: usize, all: usize) -> usize {
        match self {
            Schedule::Timesteps { .. } if step + 1 == steps => left,
            Schedule::Timesteps { eps } => {
                let time = |step: usize| 1.0 - step as f32 / steps as f32 * (1.0 - eps);
                let share = 1.0 - time(step + 1) / time(step);
                (left as f32 * share) as usize
            }
            // The first steps take one more each where it does not divide.
            Schedule::Blocks { .. } => all / steps + usize::from(step < all % steps),
        }
        .min(left)
    }
}

/// Options for filling in one answer. The defaults are llama.cpp's.
#[derive(Clone, Debug)]
pub struct Options {
    /// Tokens of the canvas, the prompt included. Zero for 512.
    pub canvas: usize,
    /// Times the canvas is read, at most.
    pub steps: usize,
    pub algorithm: Algorithm,
    /// `None` for the one the model was made for.
    pub schedule: Option<Schedule>,
    /// How a token is guessed. Only the temperature, top-k, top-p, the biases
    /// and the seed count. With a temperature of zero it is the most likely
    /// one.
    pub sampler: SamplerConfig,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            canvas: 0,
            steps: 128,
            algorithm: Algorithm::default(),
            schedule: None,
            sampler: SamplerConfig::default(),
        }
    }
}

/// Where filling in an answer has got to.
#[derive(Clone, Copy, Debug)]
pub struct Progress<'a> {
    /// The step that is taken next, of how many.
    pub step: usize,
    pub steps: usize,
    /// The answer, with masks where nothing was put in yet.
    pub answer: &'a [u32],
    /// The token that masks are.
    pub mask: u32,
}

/// An answer that was filled in.
#[derive(Clone, Debug)]
pub struct Answer {
    /// Its tokens, up to the first that ends it. Masks that are left are not
    /// among them.
    pub tokens: Vec<u32>,
    /// Tokens of the canvas, and how often it was read.
    pub canvas: usize,
    pub steps: usize,
    pub time: Duration,
    /// Whether the callback asked to stop.
    pub canceled: bool,
}

/// Runs a diffusion model.
pub struct Diffuser {
    model: Arc<Model>,
    config: SessionConfig,
    /// What reads a canvas, up to the size of the largest so far.
    session: Option<Session>,
}

impl Diffuser {
    /// Prepares to run `model`. Of `config`, the threads and the kernels
    /// count: a canvas is read as one batch, whatever its size.
    pub fn new(model: Arc<Model>, config: SessionConfig) -> Result<Diffuser> {
        if !model.is_diffusion() {
            return Err(Error::invalid(
                "this is not a diffusion model, and a Session runs it",
            ));
        }
        Ok(Diffuser {
            model,
            config,
            session: None,
        })
    }

    /// The model this runs.
    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// A session with room for a canvas of `len` tokens.
    fn session(&mut self, len: usize) -> Result<&mut Session> {
        let enough = |session: &Session| session.n_ctx() >= len;
        if !self.session.as_ref().is_some_and(enough) {
            // The smaller one's buffers go first. Keys and values are kept
            // exactly, since nothing of them outlives a step.
            self.session = None;
            let config = SessionConfig {
                n_ctx: len,
                batch: len,
                cache: CacheType::F32,
                ..self.config.clone()
            };
            self.session = Some(Session::unchecked(Arc::clone(&self.model), config)?);
        }
        Ok(self.session.as_mut().expect("it was just made"))
    }

    /// Reads a canvas and calls `each` with what comes out at some of its
    /// tokens, those whose indices are in `rows`, in order: the index, and
    /// the scores of every token.
    pub fn read(
        &mut self,
        canvas: &[u32],
        rows: &[usize],
        each: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        if canvas.is_empty() {
            return Err(Error::invalid("the canvas is empty"));
        }
        let session = self.session(canvas.len())?;
        session.clear();
        session.eval_some(canvas, rows, each)
    }

    /// Fills in the answer to `prompt`. `on_step` is called before every
    /// step, and returns `false` to stop there.
    pub fn fill(
        &mut self,
        prompt: &[u32],
        options: &Options,
        mut on_step: impl FnMut(&Progress<'_>) -> bool,
    ) -> Result<Answer> {
        let model = Arc::clone(&self.model);
        let tokenizer = model.tokenizer();
        let diffusion = model.config().diffusion.expect("checked by `new`");
        let mask = diffusion
            .mask
            .ok_or_else(|| Error::format("the file names no mask token"))?;
        let schedule = options.schedule.unwrap_or(Schedule::of(&diffusion));
        if schedule == (Schedule::Blocks { length: 0 }) {
            return Err(Error::invalid("blocks of no tokens"));
        }
        if prompt.is_empty() {
            return Err(Error::invalid("the prompt is empty"));
        }
        let len = match options.canvas {
            0 => DEFAULT_CANVAS,
            len => len,
        };
        if prompt.len() >= len {
            return Err(Error::ContextFull {
                n_ctx: len,
                needed: prompt.len() + 1,
            });
        }

        let begun = Instant::now();
        let mut canvas = prompt.to_vec();
        canvas.resize(len, mask);
        let mut guesser = Guesser::new(options);
        let (parts, steps) = schedule.parts(prompt.len(), len, options.steps.max(1));
        let (mut taken, mut canceled) = (0, false);
        'parts: for (number, part) in parts.iter().enumerate() {
            let masks = |canvas: &[u32]| -> Vec<usize> {
                let within = part.clone();
                within.filter(|&index| canvas[index] == mask).collect()
            };
            let all = masks(&canvas).len();
            for step in 0..steps {
                let mut places = masks(&canvas);
                let count = schedule.count(step, steps, places.len(), all);
                if count == 0 {
                    continue;
                }
                let progress = Progress {
                    step: number * steps + step,
                    steps: parts.len() * steps,
                    answer: &canvas[prompt.len()..],
                    mask,
                };
                if !on_step(&progress) {
                    canceled = true;
                    break 'parts;
                }
                // By chance, as many as the schedule says on average.
                if options.algorithm == Algorithm::Origin {
                    let share = count as f32 / places.len() as f32;
                    places.retain(|_| guesser.rng.next_f32() < share);
                }
                let shift = usize::from(diffusion.shifted);
                let rows: Vec<usize> = places.iter().map(|at| at.saturating_sub(shift)).collect();
                let mut guesses = Vec::with_capacity(rows.len());
                self.read(&canvas, &rows, |_, logits| {
                    guesses.push(guesser.guess(logits));
                })?;
                taken += 1;
                // Those it is most sure of, and the first of the same.
                let mut order: Vec<usize> = (0..guesses.len()).collect();
                if options.algorithm != Algorithm::Origin {
                    order.sort_by(|&a, &b| guesses[b].sure.total_cmp(&guesses[a].sure));
                    order.truncate(count);
                }
                for index in order {
                    canvas[places[index]] = guesses[index].token;
                }
            }
            // What follows the end of an answer is not part of it.
            let done = &canvas[prompt.len()..part.end];
            if done.iter().any(|&token| tokenizer.is_end(token)) {
                break;
            }
        }

        let answer = canvas[prompt.len()..].iter().copied();
        let answer = answer.take_while(|&token| !tokenizer.is_end(token));
        Ok(Answer {
            tokens: answer.filter(|&token| token != mask).collect(),
            canvas: len,
            steps: taken,
            time: begun.elapsed(),
            canceled,
        })
    }
}

/// A token for a mask, and how sure the model is of it, as the algorithm
/// takes it.
struct Guess {
    token: u32,
    sure: f32,
}

/// Guesses tokens from scores.
struct Guesser {
    algorithm: Algorithm,
    /// `None` takes the most likely token.
    sampler: Option<Sampler>,
    /// For what else is left to chance.
    rng: Rng,
    /// The probability of every token.
    probabilities: Vec<f32>,
}

impl Guesser {
    fn new(options: &Options) -> Guesser {
        let config = &options.sampler;
        let sampler = (config.temperature > 0.0).then(|| {
            Sampler::new(SamplerConfig {
                temperature: config.temperature,
                top_k: config.top_k,
                top_p: config.top_p,
                logit_bias: config.logit_bias.clone(),
                seed: config.seed,
                order: vec![Step::TopK, Step::TopP, Step::Temperature],
                ..SamplerConfig::default()
            })
        });
        Guesser {
            algorithm: options.algorithm,
            sampler,
            rng: Rng::new(config.seed.wrapping_add(1)),
            probabilities: Vec::new(),
        }
    }

    fn guess(&mut self, logits: &[f32]) -> Guess {
        let odds = &mut self.probabilities;
        odds.clear();
        let (token, own) = match &mut self.sampler {
            Some(sampler) => {
                // The candidates that are left for the draw.
                let token = sampler.sample(logits, &[]);
                let drawn = sampler.odds().find(|&(candidate, _)| candidate == token);
                odds.extend(sampler.odds().map(|(_, probability)| probability));
                (token, drawn.map_or(0.0, |(_, probability)| probability))
            }
            None => {
                odds.extend_from_slice(logits);
                crate::kernels::best().softmax(odds);
                let token = argmax(logits);
                (token, odds[token as usize])
            }
        };
        let sure = match self.algorithm {
            Algorithm::Origin | Algorithm::Confidence => own,
            Algorithm::Random => self.rng.next_f32(),
            Algorithm::Margin => {
                let (mut best, mut next) = (0.0, 0.0);
                for &p in odds.iter() {
                    if p > best {
                        (best, next) = (p, best);
                    } else if p > next {
                        next = p;
                    }
                }
                best - next
            }
            // The entropy with its sign turned, so that the lowest is first.
            Algorithm::Entropy => odds.iter().map(|&p| p * (p + 1e-10).ln()).sum(),
        };
        Guess { token, sure }
    }
}
