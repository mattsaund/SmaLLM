//! When someone begins to speak in a stream of sound, and when they stop: voice
//! activity detection.
//!
//! A conversation by microphone goes on without a button that way: what was
//! said is over after a moment of silence, and an answer ends when someone
//! speaks up. OpenAI's Realtime API calls that `server_vad`.
//!
//! Two things are measured of each hundredth of a second. One is how far the
//! sound stands out from the noise of the room, in ten bands of frequencies.
//! The noise of a band is the least that was in it in the last second and a
//! half, since a voice leaves gaps in every band and a fan does not (R.
//! Martin's "minimum statistics"). The other is whether the sound repeats
//! itself as a voice does, 75 to 400 times a second, which keystrokes and
//! breath do not. That is its autocorrelation over that of the window (P.
//! Boersma's way). Speech is what is loud and voiced again and again. The
//! sounds without a voice around it, such as the `s` of "stop", belong to it.
//!
//! There is no model in this, so it costs next to nothing. But it knows no
//! words: music and the voices of a television count as speech, and whispering
//! does not.

use std::collections::VecDeque;
use std::time::Duration;

use super::fft::{Complex, RealFft};
use super::mel::hann;
use super::resample::Resampler;

/// The rate that the sound is looked at, in samples a second. Speech has nearly
/// all of its power below half of this.
const RATE: u32 = 16_000;

/// The samples from one frame to the next, a hundredth of a second, and those
/// in a frame. Three periods of the lowest voice fit in one.
const HOP: usize = RATE as usize / 100;
const FRAME: usize = 4 * HOP;

/// The ends of the bands in hertz, each about two of the ear's critical bands
/// wide.
const EDGES: [f32; BANDS + 1] = [
    120.0, 300.0, 510.0, 770.0, 1080.0, 1480.0, 2000.0, 2700.0, 3700.0, 5300.0, 7700.0,
];
const BANDS: usize = 10;

/// The least power of noise, relative to full scale. It counts where the sound
/// was made silent between words.
const FLOOR: f32 = 1e-7;

/// The noise of a band is the least power of so many parts of so many frames
/// each.
const PARTS: usize = 10;
const PART: usize = 15;

/// The frames in which the room is not known yet. A voice from the first moment
/// on is noticed at its first gap, so whatever came before that belongs to it.
const UNKNOWN: usize = 100;

/// How much more the noise has on average than it has at its least.
const ABOVE_LEAST: f32 = 2.0;

/// The most decibels that a band counts for. One or two alone are not enough
/// that way, as those of a tone.
const MOST: f32 = 20.0;

/// The frequencies in hertz that are looked at for a voice, and how often it
/// may repeat itself in a second.
const VOICE: (f32, f32) = (80.0, 3000.0);
const PITCH: (usize, usize) = (75, 400);

/// How well a voiced sound repeats itself, where 1 is exactly. Noise reaches
/// 0.5 in one frame of fifty.
const VOICED: f32 = 0.6;

/// Speech begins with so many loud and voiced frames among so many.
const ENOUGH: usize = 6;
const AMONG: usize = 20;

/// The frames that are kept to look back at, for the sound before the first
/// voiced one.
const KEPT: usize = 2 * AMONG;

/// How loud a voice has to be to go on, as a part of how loud it was. Words
/// fade out, and what goes on behind the one who spoke does not hold their
/// turn.
const FADED: f32 = 0.4;

/// The frames after a voiced one that belong to it if they are loud, as the end
/// of "six".
const TAIL: usize = 25;

/// The frames to wait for a voice where sound begins again just as a silence
/// ends a turn.
const GRACE: usize = 20;

/// When a turn begins and ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rules {
    /// How far speech has to stand out from the noise, from 0 to 1. Each tenth
    /// is a decibel, on average over the bands. OpenAI's default is 0.5.
    pub threshold: f32,
    /// The silence after which a turn is over.
    pub silence: Duration,
}

impl Default for Rules {
    fn default() -> Rules {
        Rules {
            threshold: 0.5,
            silence: Duration::from_millis(500),
        }
    }
}

impl Rules {
    /// The decibels above the noise that a voice needs to begin a turn.
    fn needed(&self) -> f32 {
        10.0 * self.threshold.clamp(0.1, 1.0)
    }

    /// Those that it needs to go on.
    fn least(&self) -> f32 {
        self.needed() / 2.0
    }
}

/// Someone began to speak, or stopped. The numbers are those of samples,
/// counted from the first one that was heard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    Began(usize),
    /// The end of the silence that ended it.
    Ended(usize),
}

/// What is measured of a frame.
#[derive(Clone, Copy, Debug, Default)]
struct Measure {
    /// Decibels above the noise.
    level: f32,
    /// How well it repeats itself.
    voice: f32,
}

/// Finds the turns of someone who speaks.
///
/// ```
/// use smallm::audio::vad::{Rules, Turns};
///
/// // Two seconds of silence at 16 kHz, as a microphone sends them.
/// let mut turns = Turns::new(16_000, Rules::default());
/// for piece in vec![0.0; 32_000].chunks(480) {
///     assert!(turns.hear(piece).is_empty());
/// }
/// assert!(!turns.is_speaking());
/// ```
pub struct Turns {
    rules: Rules,
    /// The rate of the sound that comes in, and what brings it to [`RATE`].
    rate: u32,
    ear: Option<Resampler>,
    /// The samples that no frame began with so far.
    waiting: Vec<f32>,
    meter: Meter,
    /// The newest frames, and how many there were in all.
    recent: VecDeque<Measure>,
    count: usize,
    /// The first sample that the next turn can have.
    since: usize,
    speaker: Option<Speaker>,
}

/// Someone who speaks.
#[derive(Clone, Copy)]
struct Speaker {
    /// The numbers of the last frame of theirs, and of the last voiced one.
    last: usize,
    voiced: usize,
    /// How far their voice stands out, in decibels, over its last half second.
    level: f32,
}

impl Turns {
    /// How long before now a turn can have begun that is found now, at most. It
    /// is less than half of this after the first second, in which a turn has all
    /// that came before it.
    pub const LOOK_BACK: Duration = Duration::from_millis(1100);

    /// Listens to sound of `rate` samples a second.
    pub fn new(rate: u32, rules: Rules) -> Turns {
        Turns {
            rules,
            rate,
            ear: (rate != RATE).then(|| Resampler::new(rate, RATE)),
            waiting: Vec::new(),
            meter: Meter::new(rate),
            recent: VecDeque::with_capacity(KEPT + 1),
            count: 0,
            since: 0,
            speaker: None,
        }
    }

    /// Takes other rules. What is known of the room stays.
    pub fn set_rules(&mut self, rules: Rules) {
        self.rules = rules;
    }

    /// Whether someone speaks now.
    pub fn is_speaking(&self) -> bool {
        self.speaker.is_some()
    }

    /// Forgets that someone speaks, as what was said so far is taken care of
    /// otherwise. One who goes on begins a new turn.
    pub fn forget(&mut self) {
        self.speaker = None;
        self.recent.clear();
        self.since = self.sample(self.count);
    }

    /// Hears more sound, and returns what it learned by it.
    pub fn hear(&mut self, samples: &[f32]) -> Vec<Turn> {
        match &mut self.ear {
            Some(ear) => self.waiting.extend(ear.push(samples)),
            None => self.waiting.extend_from_slice(samples),
        }
        let mut turns = Vec::new();
        let mut start = 0;
        while let Some(frame) = self.waiting.get(start..start + FRAME) {
            // Whether there is a voice is only asked where it is loud enough
            // for one.
            let measure = self.meter.measure(frame, self.rules.least());
            turns.extend(self.step(measure));
            start += HOP;
        }
        self.waiting.drain(..start);
        turns
    }

    /// The sample in the middle of frame `number`, where its weight is.
    fn sample(&self, number: usize) -> usize {
        let middle = (number * HOP + FRAME / 2) as u64;
        (middle * u64::from(self.rate) / u64::from(RATE)) as usize
    }

    /// Goes one frame on.
    fn step(&mut self, measure: Measure) -> Option<Turn> {
        let now = self.count;
        self.count += 1;
        self.recent.push_back(measure);
        if self.recent.len() > KEPT {
            self.recent.pop_front();
        }
        let Some(speaker) = &mut self.speaker else {
            return self.begin(now);
        };
        let is_loud = measure.level > self.rules.least().max(FADED * speaker.level);
        if is_loud && measure.voice > VOICED {
            (speaker.last, speaker.voiced) = (now, now);
            speaker.level += 0.02 * (measure.level - speaker.level);
        } else if is_loud && now - speaker.voiced <= TAIL {
            speaker.last = now;
        }
        let silent = now - speaker.last;
        let silence = (self.rules.silence.as_secs_f32() * 100.0).round() as usize;
        // Someone may just go on, with a sound that has no voice yet.
        if silent < silence.max(1) || is_loud && silent < silence + GRACE {
            return None;
        }
        self.forget();
        Some(Turn::Ended(self.since))
    }

    /// Whether someone began to speak by frame `now`, the newest one.
    fn begin(&mut self, now: usize) -> Option<Turn> {
        let needed = self.rules.needed();
        let is_voice = |measure: &&Measure| measure.level > needed && measure.voice > VOICED;
        let before = self.recent.len().saturating_sub(AMONG);
        let found: Vec<Measure> = (self.recent.iter().skip(before))
            .filter(is_voice)
            .copied()
            .collect();
        if found.len() < ENOUGH {
            return None;
        }
        // With the sound that leads to the first of them.
        let levels: f32 = found.iter().map(|measure| measure.level).sum();
        self.speaker = Some(Speaker {
            last: now,
            voiced: now,
            level: levels / found.len() as f32,
        });
        if now < UNKNOWN {
            return Some(Turn::Began(self.since));
        }
        let first = (self.recent.iter().skip(before)).position(|measure| is_voice(&measure));
        let first = before + first.unwrap_or_default();
        let lead = self.recent.iter().take(first).rev();
        let lead = lead.take_while(|measure| measure.level > self.rules.least());
        let first = first - lead.count();
        let first = self.sample(now + 1 + first - self.recent.len());
        Some(Turn::Began(first.max(self.since)))
    }
}

/// Measures frames, and learns the noise of the room by them.
struct Meter {
    window: Vec<f32>,
    fft: RealFft,
    /// The autocorrelation of the window.
    own: Vec<f32>,
    spectrum: Vec<Complex>,
    padded: Vec<f32>,
    /// The bins of each band that the sound can have anything in.
    bands: Vec<(usize, usize)>,
    /// The power of each band, over about two frames and about five, and the
    /// least of the latter in this part and in the ones before it.
    power: [f32; BANDS],
    smooth: [f32; BANDS],
    least: [f32; BANDS],
    parts: VecDeque<[f32; BANDS]>,
    count: usize,
}

impl Meter {
    fn new(rate: u32) -> Meter {
        let window = hann(FRAME, true);
        // Room for a frame and its copy beside it, so that the one does not
        // reach around into the other.
        let fft = RealFft::new(2 * FRAME);
        let bin = |hz: f32| (hz * fft.size() as f32 / RATE as f32).round() as usize;
        let top = rate.min(RATE) as f32 / 2.0;
        let bands = EDGES.windows(2).filter(|edges| edges[1] <= top);
        let bands: Vec<(usize, usize)> = bands.map(|e| (bin(e[0]), bin(e[1]))).collect();
        let mut meter = Meter {
            spectrum: vec![Complex::default(); fft.size() / 2 + 1],
            padded: vec![0.0; fft.size()],
            own: Vec::new(),
            window,
            fft,
            bands,
            power: [0.0; BANDS],
            smooth: [0.0; BANDS],
            least: [f32::MAX; BANDS],
            parts: VecDeque::from(vec![[f32::MAX; BANDS]; PARTS]),
            count: 0,
        };
        meter.transform(&[1.0; FRAME]);
        meter.own = meter.autocorrelation(0..usize::MAX);
        meter
    }

    /// Takes the spectrum of a frame, whose bins become their power.
    fn transform(&mut self, frame: &[f32]) {
        for (padded, (sample, weight)) in
            (self.padded.iter_mut()).zip(frame.iter().zip(&self.window))
        {
            *padded = sample * weight;
        }
        self.fft.forward(&self.padded, &mut self.spectrum);
        for bin in &mut self.spectrum {
            *bin = Complex::new(bin.norm(), 0.0);
        }
    }

    /// How a frame resembles itself so many samples later, by the power in
    /// `bins`.
    fn autocorrelation(&self, bins: std::ops::Range<usize>) -> Vec<f32> {
        let mut power = self.spectrum.clone();
        for (bin, power) in power.iter_mut().enumerate() {
            if !bins.contains(&bin) {
                *power = Complex::default();
            }
        }
        let mut out = vec![0.0; self.fft.size()];
        self.fft.inverse(&power, &mut out);
        out
    }

    /// Measures the next frame, its voice only where it is louder than `loud`.
    fn measure(&mut self, frame: &[f32], loud: f32) -> Measure {
        self.transform(frame);
        let first = self.count == 0;
        let weight: f32 = self.window.iter().map(|weight| weight * weight).sum();
        let mut level = 0.0;
        for (band, &(from, to)) in self.bands.iter().enumerate() {
            let bins = &self.spectrum[from..to];
            let sum: f32 = bins.iter().map(|bin| bin.re).sum();
            // What is no number would stay in the averages for good.
            let sum = if sum.is_finite() { sum } else { 0.0 };
            let now = sum / (weight * bins.len() as f32);
            let follow = |before: f32, share: f32| match first {
                true => now,
                false => before + share * (now - before),
            };
            self.power[band] = follow(self.power[band], 0.5);
            self.smooth[band] = follow(self.smooth[band], 0.2);
            self.least[band] = self.least[band].min(self.smooth[band]);
            let least = self.parts.iter().map(|part| part[band]);
            let noise = least.fold(self.least[band], f32::min).max(FLOOR) * ABOVE_LEAST;
            level += (10.0 * (self.power[band] / noise).log10()).clamp(0.0, MOST);
        }
        level /= self.bands.len() as f32;
        self.count += 1;
        if self.count % PART == 0 {
            self.parts.pop_front();
            self.parts.push_back(self.least);
            self.least = [f32::MAX; BANDS];
        }
        let voice = match level > loud {
            true => self.voice(),
            false => 0.0,
        };
        Measure { level, voice }
    }

    /// How well the frame repeats itself at the best distance of those a voice
    /// has.
    fn voice(&self) -> f32 {
        let bin = |hz: f32| (hz * self.fft.size() as f32 / RATE as f32).round() as usize;
        let likeness = self.autocorrelation(bin(VOICE.0)..bin(VOICE.1));
        let own = &self.own;
        let whole = likeness[0].max(f32::MIN_POSITIVE) / own[0];
        let distances = RATE as usize / PITCH.1..=RATE as usize / PITCH.0;
        distances
            .map(|distance| likeness[distance] / (whole * own[distance]))
            .fold(0.0, f32::max)
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::*;
    use crate::testing::Rng;

    /// A number about zero, whose square is one on average.
    fn normal(rng: &mut Rng) -> f32 {
        (0..6).map(|_| rng.range(-1.0, 1.0)).sum::<f32>() / 2f32.sqrt()
    }

    /// Noise of the power `level` squared.
    fn noise(rng: &mut Rng, seconds: f32, rate: u32, level: f32) -> Vec<f32> {
        let count = (seconds * rate as f32) as usize;
        (0..count).map(|_| level * normal(rng)).collect()
    }

    /// Syllables of a voice: the overtones of a pitch that moves, through two
    /// formants, four times a second, each after a hiss of a twentieth of a
    /// second.
    fn speech(rng: &mut Rng, seconds: f32, rate: u32, level: f32) -> Vec<f32> {
        let count = (seconds * rate as f32) as usize;
        let mut phase = 0.0f32;
        let sample = |i| {
            let time = i as f32 / rate as f32;
            let place = (time * 4.0).fract();
            let pitch = 140.0 + 30.0 * (time * 2.0).sin();
            phase = (phase + pitch / rate as f32).fract();
            if place < 0.2 {
                return 0.2 * level * normal(rng);
            }
            let shape = ((place - 0.2) / 0.8 * std::f32::consts::PI).sin();
            let tone = |overtone: usize| {
                let hz = pitch * overtone as f32;
                let near = |formant: f32| (-((hz - formant) / 250.0).powi(2)).exp();
                let weight = near(500.0) + 0.5 * near(1500.0) + 0.2 * near(2600.0) + 0.05;
                weight * (TAU * phase * overtone as f32).sin()
            };
            level * shape * (1..20).map(tone).sum::<f32>()
        };
        (0..count).map(sample).collect()
    }

    fn add(sound: &mut [f32], more: &[f32], at: usize) {
        for (sample, more) in sound[at..].iter_mut().zip(more) {
            *sample += more;
        }
    }

    /// Two turns in six seconds, the first from 2 to 3 s and the second from 4
    /// to 5.
    fn two_turns(rate: u32, noisy: f32) -> Vec<f32> {
        let mut rng = Rng(5);
        let mut sound = noise(&mut rng, 6.0, rate, noisy);
        let words = speech(&mut rng, 1.0, rate, 0.1);
        add(&mut sound, &words, 2 * rate as usize);
        add(&mut sound, &words, 4 * rate as usize);
        sound
    }

    fn seconds(turns: &[Turn], rate: u32) -> Vec<f32> {
        let at = |turn: &Turn| match turn {
            Turn::Began(at) | Turn::Ended(at) => *at as f32 / rate as f32,
        };
        turns.iter().map(at).collect()
    }

    #[test]
    fn turns_are_found_in_silence_and_in_noise() {
        for rate in [8_000, 16_000, 24_000, 44_100] {
            for noisy in [0.0, 0.001, 0.02] {
                let sound = two_turns(rate, noisy);
                let turns = Turns::new(rate, Rules::default()).hear(&sound);
                let kinds: Vec<bool> = turns
                    .iter()
                    .map(|turn| matches!(turn, Turn::Began(_)))
                    .collect();
                let context = format!("{rate} {noisy}: {turns:?}");
                assert_eq!(kinds, [true, false, true, false], "{context}");
                // Each begins within a few hundredths, and ends half a second
                // after the last word, or less where that fades into the noise.
                let times = seconds(&turns, rate);
                for (time, (from, to)) in
                    times
                        .iter()
                        .zip([(1.95, 2.1), (3.3, 3.65), (3.95, 4.1), (5.3, 5.65)])
                {
                    assert!((from..to).contains(time), "{context}");
                }
            }
        }
    }

    #[test]
    fn a_stream_is_the_same_in_pieces() {
        let sound = two_turns(24_000, 0.005);
        let whole = Turns::new(24_000, Rules::default()).hear(&sound);
        assert_eq!(whole.len(), 4);
        for piece in [1, 77, 480, 5_000] {
            let mut turns = Turns::new(24_000, Rules::default());
            let found: Vec<Turn> = sound.chunks(piece).flat_map(|p| turns.hear(p)).collect();
            assert_eq!(found, whole, "{piece}");
        }
    }

    #[test]
    fn a_turn_begins_in_what_is_kept() {
        for rate in [8_000, 16_000, 44_100] {
            // Also in the first second, when the room is not known yet.
            for start in 0..15 {
                let mut rng = Rng(11);
                let mut sound = noise(&mut rng, 3.0, rate, 0.001);
                let words = speech(&mut rng, 1.0, rate, 0.1);
                add(&mut sound, &words, start * rate as usize / 10);
                let mut turns = Turns::new(rate, Rules::default());
                let (mut heard, mut begun) = (0, None);
                for piece in sound.chunks(rate as usize / 100) {
                    heard += piece.len();
                    if let Some(Turn::Began(at)) = turns.hear(piece).first() {
                        begun = begun.or(Some((heard - at) as f64 / f64::from(rate)));
                    }
                }
                let back = begun.expect("someone spoke");
                let most = Turns::LOOK_BACK.as_secs_f64();
                assert!(back <= most, "{rate} {start}: {back} s before");
            }
        }
    }

    #[test]
    fn noise_is_no_speech() {
        let mut rng = Rng(7);
        let rate = 16_000;
        // A fan that is turned on, keystrokes, and a tone.
        let mut fan = noise(&mut rng, 6.0, rate, 0.0005);
        let loud = noise(&mut rng, 4.0, rate, 0.05);
        add(&mut fan, &loud, 32_000);
        let mut keys = noise(&mut rng, 6.0, rate, 0.0005);
        for stroke in 0..30 {
            let click = noise(&mut rng, 0.006, rate, 0.3);
            add(&mut keys, &click, 3_000 * stroke + 500 * (stroke % 4));
        }
        let tone = |i: usize| {
            let fade = (i.min(16_000 - i) as f32 / 160.0).min(1.0);
            0.1 * fade * (TAU * 1000.0 * i as f32 / 16_000.0).sin()
        };
        let mut beep = noise(&mut rng, 6.0, rate, 0.0005);
        add(
            &mut beep,
            &(0..16_000).map(tone).collect::<Vec<f32>>(),
            32_000,
        );
        for (name, sound) in [("fan", fan), ("keys", keys), ("beep", beep)] {
            let turns = Turns::new(rate, Rules::default()).hear(&sound);
            assert_eq!(turns, [], "{name}");
        }
    }

    #[test]
    fn rules_say_how_loud_and_how_long() {
        let rate = 16_000;
        let sound = two_turns(rate, 0.0005);
        // With a second and a half of silence both are one turn.
        let patient = Rules {
            silence: Duration::from_millis(1500),
            ..Rules::default()
        };
        let mut turns = Turns::new(rate, patient);
        assert_eq!(turns.hear(&sound).len(), 1);
        assert!(turns.is_speaking());
        // What is taken care of otherwise has no end.
        turns.forget();
        assert!(!turns.is_speaking());
        assert_eq!(turns.hear(&vec![0.0; 32_000]), []);

        // A voice in the background is heard by one who listens closely.
        let mut rng = Rng(9);
        let mut sound = noise(&mut rng, 6.0, rate, 0.01);
        let words = speech(&mut rng, 1.0, rate, 0.018);
        add(&mut sound, &words, 48_000);
        let found = |threshold: f32| {
            let rules = Rules {
                threshold,
                ..Rules::default()
            };
            Turns::new(rate, rules).hear(&sound).len()
        };
        assert_eq!((found(0.2), found(0.9)), (2, 0));
    }
}
