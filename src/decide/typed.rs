//! What D1 on LFM3 can be asked beside a noul, a choice and a score: all
//! options that hold, a number, and where things are in an image. How such a
//! question is read from a request, and what its scores say. Its prompt is in
//! `d1.rs`.

use crate::error::{Error, Result};
use crate::json::Json;

use super::answer::{Calibration, shares_of};
use super::request::Question;

/// Values that the grid of a number has at most.
const MOST_VALUES: usize = 128;

/// Things that a question can find at most. The model was trained with as many.
pub const MOST_BOXES: usize = 16;

/// A question of these kinds.
#[derive(Clone, Debug, PartialEq)]
pub enum Typed {
    /// A choice of every option that holds.
    Several,
    /// A number, and its unit.
    Number(Grid, Option<String>),
    /// Where one thing is, if it is in the image.
    Box,
    /// Where things are, up to so many.
    Boxes(usize),
}

/// Numbers from one to another in even steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub low: f64,
    pub high: f64,
    /// How many there are, both ends among them.
    pub count: usize,
}

impl Grid {
    pub fn step(&self) -> f64 {
        (self.high - self.low) / (self.count - 1) as f64
    }

    pub fn values(&self) -> impl Iterator<Item = f64> + use<> {
        let own = *self;
        (0..own.count).map(move |at| match at + 1 == own.count {
            true => own.high,
            false => own.low + at as f64 * own.step(),
        })
    }
}

impl Typed {
    /// Reads what `asked`, a question whose type is `kind`, wants of this
    /// kind, if anything. `known` says whether the model knows such questions.
    pub fn read(
        known: bool,
        kind: Option<&str>,
        asked: &Json,
    ) -> std::result::Result<Option<Typed>, String> {
        let given = |name: &str| asked.get(name);
        let only =
            |name: &str, what: &str| Err(format!("\"{name}\" is for {what} of D1 on LFM3 only"));
        let several = match given("multiple") {
            None | Some(Json::Bool(false)) => false,
            Some(Json::Bool(true)) if known && kind == Some("choice") => true,
            Some(Json::Bool(true)) => return only("multiple", "a choice"),
            Some(_) => return Err("\"multiple\" must be true or false".into()),
        };
        if given("step").is_some() && given("range").is_none() {
            return Err("\"step\" needs a \"range\"".into());
        }
        if given("range").is_some() && !(known && kind == Some("number")) {
            return only("range", "a number");
        }
        if given("max").is_some() && !(known && kind == Some("boxes")) {
            return only("max", "boxes");
        }
        Ok(match kind {
            _ if several => Some(Typed::Several),
            Some("number") if known => {
                let unit = match given("unit") {
                    None | Some(Json::Null) => None,
                    Some(Json::String(unit)) => Some(unit.clone()),
                    Some(_) => return Err("\"unit\" must be text".into()),
                };
                Some(Typed::Number(grid(asked)?, unit))
            }
            Some("box") if known => Some(Typed::Box),
            Some("boxes") if known => {
                let most = given("max").map(|most| {
                    let most = most
                        .as_usize()
                        .filter(|most| (1..=MOST_BOXES).contains(most));
                    most.ok_or(format!(
                        "\"max\" must be a whole number from 1 to {MOST_BOXES}"
                    ))
                });
                Some(Typed::Boxes(most.unwrap_or(Ok(MOST_BOXES))?))
            }
            _ => None,
        })
    }

    /// What a request calls it.
    fn name(&self) -> &'static str {
        match self {
            Typed::Several => "choice",
            Typed::Number(..) => "number",
            Typed::Box => "box",
            Typed::Boxes(_) => "boxes",
        }
    }

    /// Whether it is about an image.
    pub fn looks(&self) -> bool {
        matches!(self, Typed::Box | Typed::Boxes(_))
    }
}

/// The values that a number is one of.
fn grid(asked: &Json) -> std::result::Result<Grid, String> {
    let range = asked.get("range");
    let range = range.ok_or("a number needs a \"range\"")?.as_array();
    let ends = range.and_then(|range| match range {
        [low, high] => Some((low.as_f64()?, high.as_f64()?)),
        _ => None,
    });
    let (low, high) = ends.ok_or("\"range\" must be [low, high]")?;
    if low >= high || !(high - low).is_finite() {
        return Err("\"range\" must go from low to high".into());
    }
    let mut count = MOST_VALUES;
    if let Some(step) = asked.get("step") {
        let steps = step.as_f64().filter(|&step| step > 0.0);
        let steps = steps.map(|step| (high - low) / step);
        // A finer step is read on as many values as there can be.
        let whole = |steps: &f64| {
            let apart = (steps - steps.round()).abs();
            steps.is_finite() && steps.round() >= 1.0 && apart <= 1e-9 * steps.max(steps.round())
        };
        let steps = steps.filter(whole);
        let steps = steps.ok_or("\"step\" must be above 0 and divide the range")?;
        count = (steps.round() + 1.0).min(MOST_VALUES as f64) as usize;
    }
    Ok(Grid { low, high, count })
}

/// A box in shares of the image: its top, bottom, left and right.
type Edges = [f64; 4];

/// The answer to a question of these kinds, from the scores of its outputs.
/// `edges` are the values that an edge of a box can have, if any.
pub fn format(
    question: &Question,
    typed: &Typed,
    scores: &[f32],
    calibration: &Calibration,
    edges: Option<Grid>,
) -> Result<Json> {
    let edges = || edges.ok_or_else(|| Error::unsupported("boxes for this model"));
    if scores
        .iter()
        .any(|score| score.is_nan() || *score == f32::INFINITY)
    {
        return Err(Error::format("the model could not evaluate the decision"));
    }
    let kind = ("type", Json::string(typed.name()));
    match typed {
        Typed::Several => {
            let (mut chosen, mut each) = (Vec::new(), Vec::new());
            for ((key, _), pair) in question.options.iter().zip(scores.chunks_exact(2)) {
                let yes = 1.0 / (1.0 + (f64::from(pair[1]) - f64::from(pair[0])).exp());
                let share = calibration.through("multiple", yes);
                if share >= 0.5 {
                    chosen.push(Json::string(key));
                }
                each.push((key.clone(), Json::Number(share)));
            }
            Ok(Json::object([
                kind,
                ("choices", Json::Array(chosen)),
                ("probabilities", Json::Object(each)),
            ]))
        }
        Typed::Number(grid, unit) => {
            let shares = shares(scores);
            // The table says at which level a quantile is read.
            let levels = [0.1, 0.5, 0.9].map(|level| calibration.back("estimate", level));
            let values: Vec<f64> = grid.values().collect();
            let [low, middle, high] = levels.map(|level| {
                let mut sum = 0.0;
                let reached = shares.iter().position(|share| {
                    sum += share;
                    sum >= level
                });
                Json::Number(values[reached.unwrap_or(values.len() - 1)])
            });
            Ok(Json::object([
                kind,
                ("number", middle),
                ("interval", Json::Array(vec![low, high])),
                ("unit", unit.as_ref().map_or(Json::Null, Json::string)),
            ]))
        }
        Typed::Box => {
            let found = calibration.through("found:box", is_there(scores));
            if found < 0.5 {
                return Ok(Json::object([
                    kind,
                    ("box", Json::Null),
                    ("found", Json::Number(found)),
                    ("confidence", Json::Number(0.0)),
                ]));
            }
            let (place, sure) = place(scores, edges()?);
            Ok(Json::object([
                kind,
                ("box", written(place)),
                ("found", Json::Number(found)),
                ("confidence", Json::Number(calibration.through("box", sure))),
            ]))
        }
        Typed::Boxes(most) => {
            let edges = edges()?;
            let size = 2 + 4 * edges.count;
            let (mut presence, mut boxes) = (Vec::new(), Vec::new());
            // The box of a number is there if there are as many. So one that
            // comes later is not likelier.
            let mut below = 1.0f64;
            for scores in scores.chunks_exact(size) {
                below = below.min(calibration.through("found:boxes", is_there(scores)));
                presence.push(Json::Number(below));
                if below >= 0.5 {
                    let (place, sure) = place(scores, edges);
                    let sure = calibration.through("boxes", sure);
                    let about = Json::object([
                        ("box", written(place)),
                        ("found", Json::Number(below)),
                        ("confidence", Json::Number(sure)),
                    ]);
                    boxes.push((place, about));
                }
            }
            // In reading order: from the left, then from the top.
            boxes.sort_by(|(a, _), (b, _)| a[2].total_cmp(&b[2]).then(a[0].total_cmp(&b[0])));
            let count = boxes.len();
            let boxes = boxes.into_iter().map(|(_, about)| about);
            Ok(Json::object([
                kind,
                ("boxes", Json::Array(boxes.collect())),
                ("count", Json::whole(count as i128)),
                ("at_least", Json::Bool(count > 0 && count == *most)),
                ("presence", Json::Array(presence)),
            ]))
        }
    }
}

/// How likely a box is there: the share of yes in the first two scores.
fn is_there(scores: &[f32]) -> f64 {
    shares(&scores[..2])[0]
}

/// The shares of scores as they are.
fn shares(scores: &[f32]) -> Vec<f64> {
    let scores: Vec<f64> = scores.iter().map(|&score| f64::from(score)).collect();
    shares_of(&scores, 1.0)
}

/// The box that its scores put likeliest, and how sure it is. Its edges are
/// the medians of theirs.
fn place(scores: &[f32], grid: Grid) -> (Edges, f64) {
    let values: Vec<f64> = grid.values().collect();
    let mut sums: [Vec<f64>; 4] = Default::default();
    let mut edges = [0.0; 4];
    let each = scores[2..].chunks_exact(grid.count);
    for ((edge, sums), scores) in edges.iter_mut().zip(&mut sums).zip(each) {
        let mut sum = 0.0;
        sums.extend(shares(scores).iter().map(|share| {
            sum += share;
            sum
        }));
        let middle = sums.iter().position(|&sum| sum >= 0.5);
        *edge = values[middle.unwrap_or(values.len() - 1)];
    }
    let place = rectangle(edges, grid.step());
    (place, sureness(&sums, place, &values, grid.step()))
}

/// The share of boxes drawn from what the edges say that are about the same as
/// `place`: those that share half of what they cover together. The draws are
/// the first points of the Halton sequence in four dimensions.
fn sureness(sums: &[Vec<f64>; 4], place: Edges, values: &[f64], step: f64) -> f64 {
    const DRAWS: usize = 512;
    const BASES: [usize; 4] = [2, 3, 5, 7];
    let hits = (1..=DRAWS).filter(|&draw| {
        let mut drawn = [0.0; 4];
        for ((edge, sums), base) in drawn.iter_mut().zip(sums).zip(BASES) {
            let (mut point, mut scale, mut rest) = (0.0, 1.0, draw);
            while rest > 0 {
                scale /= base as f64;
                point += (rest % base) as f64 * scale;
                rest /= base;
            }
            let at = sums.partition_point(|&sum| sum < point);
            *edge = values[at.min(values.len() - 1)];
        }
        overlap(rectangle(drawn, step), place) >= 0.5
    });
    hits.count() as f64 / DRAWS as f64
}

/// Edges in their order. Those that crossed are a step apart about their middle.
fn rectangle([top, bottom, left, right]: Edges, step: f64) -> Edges {
    let ordered = |a: f64, b: f64| {
        if a < b {
            return (a, b);
        }
        let half = step / 2.0;
        let middle = ((a + b) / 2.0).max(half).min(1.0 - half);
        (middle - half, middle + half)
    };
    let ((top, bottom), (left, right)) = (ordered(top, bottom), ordered(left, right));
    [top, bottom, left, right]
}

/// What two boxes both cover, as a share of what either does.
fn overlap(a: Edges, b: Edges) -> f64 {
    let along = |from: usize| (a[from + 1].min(b[from + 1]) - a[from].max(b[from])).max(0.0);
    let size = |of: Edges| (of[1] - of[0]) * (of[3] - of[2]);
    let both = along(0) * along(2);
    both / (size(a) + size(b) - both)
}

/// A box as an answer has it.
fn written([top, bottom, left, right]: Edges) -> Json {
    Json::object([
        ("top", Json::Number(top)),
        ("bottom", Json::Number(bottom)),
        ("left", Json::Number(left)),
        ("right", Json::Number(right)),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;

    fn json(text: &str) -> Json {
        Json::parse(text).unwrap()
    }

    /// What a file says that has these tables.
    fn calibration(tables: &[(&str, &[f32])]) -> Calibration {
        let mut file = Builder::new();
        file.string("general.architecture", "lfm3");
        for (name, table) in tables {
            file.f32s(&format!("lfm3.decision.calibration.{name}"), table);
        }
        let file = Gguf::from_bytes(file.build()).unwrap();
        Calibration::of(&file, "lfm3").unwrap()
    }

    fn number(answer: &Json, name: &str) -> f64 {
        answer.get(name).and_then(Json::as_f64).unwrap()
    }

    /// The scores that give these shares.
    fn scores(shares: &[f32]) -> Vec<f32> {
        shares.iter().map(|share| share.ln()).collect()
    }

    /// The scores of outputs one of which is certain.
    fn certain(at: usize, count: usize) -> Vec<f32> {
        let score = |other| if other == at { 0.0 } else { f32::NEG_INFINITY };
        (0..count).map(score).collect()
    }

    const FIFTHS: Grid = Grid {
        low: 0.0,
        high: 1.0,
        count: 5,
    };

    #[test]
    fn typed_questions_are_read() {
        let read = |known, asked: &str| {
            let asked = json(asked);
            let kind = asked.get("type").and_then(Json::as_str);
            Typed::read(known, kind, &asked)
        };
        let grid = |asked: &str| match read(true, asked) {
            Ok(Some(Typed::Number(grid, _))) => Some((grid.low, grid.high, grid.count)),
            _ => None,
        };
        for (asked, expected) in [
            (
                r#"{"type": "number", "range": [0, 20], "step": 1}"#,
                (0.0, 20.0, 21),
            ),
            (
                r#"{"type": "number", "range": [-1, 0.5]}"#,
                (-1.0, 0.5, 128),
            ),
            // Steps that are not quite even in binary, and too many.
            (
                r#"{"type": "number", "range": [0, 0.3], "step": 0.1}"#,
                (0.0, 0.3, 4),
            ),
            (
                r#"{"type": "number", "range": [0, 1000], "step": 0.5}"#,
                (0.0, 1000.0, 128),
            ),
            (
                r#"{"type": "number", "range": [2, 5], "step": 3}"#,
                (2.0, 5.0, 2),
            ),
        ] {
            assert_eq!(grid(asked), Some(expected), "{asked}");
        }
        let unit = r#"{"type": "number", "range": [0, 1], "unit": "m"}"#;
        let unit = read(true, unit).unwrap();
        assert!(matches!(unit, Some(Typed::Number(_, Some(unit))) if unit == "m"));
        for (asked, expected) in [
            (
                r#"{"type": "choice", "multiple": true}"#,
                Some(Typed::Several),
            ),
            (r#"{"type": "choice", "multiple": false}"#, None),
            (r#"{"type": "noul"}"#, None),
            (r#"{"type": "box"}"#, Some(Typed::Box)),
            (r#"{"type": "boxes"}"#, Some(Typed::Boxes(16))),
            (r#"{"type": "boxes", "max": 1}"#, Some(Typed::Boxes(1))),
            (r#"{}"#, None),
        ] {
            assert_eq!(read(true, asked), Ok(expected), "{asked}");
        }
        for bad in [
            r#"{"type": "number"}"#,
            r#"{"type": "number", "range": 3}"#,
            r#"{"type": "number", "range": [1]}"#,
            r#"{"type": "number", "range": [1, 2, 3]}"#,
            r#"{"type": "number", "range": [1, "2"]}"#,
            r#"{"type": "number", "range": [1, 1]}"#,
            r#"{"type": "number", "range": [2, 1]}"#,
            r#"{"type": "number", "range": [-1e308, 1e308]}"#,
            r#"{"type": "number", "range": [0, 1], "step": 0.3}"#,
            r#"{"type": "number", "range": [0, 1], "step": 0}"#,
            r#"{"type": "number", "range": [0, 1], "step": -1}"#,
            r#"{"type": "number", "range": [0, 1], "step": 2}"#,
            r#"{"type": "number", "range": [0, 1], "step": "a"}"#,
            r#"{"type": "number", "range": [0, 1], "unit": 3}"#,
            r#"{"type": "noul", "range": [0, 1]}"#,
            r#"{"type": "noul", "step": 1}"#,
            r#"{"type": "noul", "multiple": true}"#,
            r#"{"type": "choice", "multiple": 1}"#,
            r#"{"type": "boxes", "max": 0}"#,
            r#"{"type": "boxes", "max": 17}"#,
            r#"{"type": "boxes", "max": 1.5}"#,
            r#"{"type": "box", "max": 1}"#,
        ] {
            assert!(read(true, bad).is_err(), "{bad}");
        }
        // Other models know none of it.
        assert_eq!(read(false, r#"{"type": "box"}"#), Ok(None));
        assert_eq!(
            read(false, r#"{"type": "choice", "multiple": false}"#),
            Ok(None)
        );
        for bad in [
            r#"{"type": "choice", "multiple": true}"#,
            r#"{"type": "number", "range": [0, 1]}"#,
            r#"{"type": "boxes", "max": 3}"#,
        ] {
            assert!(read(false, bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn grids_have_even_steps() {
        let values: Vec<f64> = FIFTHS.values().collect();
        assert_eq!(values, [0.0, 0.25, 0.5, 0.75, 1.0]);
        let grid = Grid {
            low: -0.3,
            high: 0.6,
            count: 10,
        };
        assert_eq!(grid.values().count(), 10);
        assert_eq!(grid.values().last(), Some(0.6));
    }

    /// Tables are lines between points, read in both directions.
    #[test]
    fn tables_are_lines_between_points() {
        let own = calibration(&[("a", &[0.2, 0.1, 0.4, 0.5, 0.8, 0.6]), ("none", &[])]);
        let near = |got: f64, expected: f64| assert!((got - expected).abs() < 1e-6, "{got}");
        for (said, so) in [
            (0.0, 0.1),
            (0.2, 0.1),
            (0.3, 0.3),
            (0.4, 0.5),
            (0.6, 0.55),
            (1.0, 0.6),
        ] {
            near(own.through("a", said), so);
        }
        for (so, said) in [(0.0, 0.2), (0.1, 0.2), (0.3, 0.3), (0.55, 0.6), (0.9, 0.8)] {
            near(own.back("a", so), said);
        }
        // Without one it is the value itself.
        for name in ["b", "none"] {
            assert_eq!((own.through(name, 0.3), own.back(name, 0.7)), (0.3, 0.7));
        }
        // A table has pairs of numbers.
        let mut file = Builder::new();
        file.f32s("lfm3.decision.calibration.a", &[0.1, 0.2, 0.3]);
        let file = Gguf::from_bytes(file.build()).unwrap();
        assert!(Calibration::of(&file, "lfm3").is_err());
    }

    #[test]
    fn several_options_can_hold() {
        let question = Question {
            options: ["a", "b", "c"]
                .map(|key| (key.to_string(), Json::Null))
                .to_vec(),
            ..Question::default()
        };
        let scores = [2.0, 0.0, 1.0, 1.0, -2.0, 1.0];
        let ask = |calibration: &Calibration| {
            format(&question, &Typed::Several, &scores, calibration, None).unwrap()
        };
        let answer = ask(&calibration(&[]));
        assert_eq!(answer.get("type"), Some(&Json::string("choice")));
        assert_eq!(answer.get("choices"), Some(&json(r#"["a", "b"]"#)));
        let shares = answer.get("probabilities").unwrap();
        assert!((number(shares, "a") - 1.0 / (1.0 + (-2.0f64).exp())).abs() < 1e-9);
        assert_eq!(number(shares, "b"), 0.5);
        assert!((number(shares, "c") - 1.0 / (1.0 + 3f64.exp())).abs() < 1e-9);
        let answer = ask(&calibration(&[(
            "multiple",
            &[0.0, 0.0, 0.5, 0.2, 1.0, 1.0],
        )]));
        assert_eq!(answer.get("choices"), Some(&json(r#"["a"]"#)));
        assert!((number(answer.get("probabilities").unwrap(), "b") - 0.2).abs() < 1e-6);
    }

    #[test]
    fn a_number_is_the_middle_of_its_shares() {
        let grid = Grid {
            high: 4.0,
            ..FIFTHS
        };
        let scores = scores(&[0.05, 0.15, 0.4, 0.35, 0.05]);
        let ask = |calibration: &Calibration, unit: Option<&str>| {
            let typed = Typed::Number(grid, unit.map(String::from));
            format(&Question::default(), &typed, &scores, calibration, None).unwrap()
        };
        let answer = ask(&calibration(&[]), Some("m"));
        let expected = r#"{"type": "number", "number": 2, "interval": [1, 3], "unit": "m"}"#;
        assert_eq!(answer, json(expected));
        // Where a table says that the model is too sure or not sure enough.
        let answer = ask(&calibration(&[("estimate", &[0.3, 0.5, 0.97, 0.9])]), None);
        let expected = r#"{"type": "number", "number": 2, "interval": [2, 4], "unit": null}"#;
        assert_eq!(answer, json(expected));
        let bad = [0.0, f32::NAN, 0.0, 0.0, 0.0];
        let typed = Typed::Number(grid, None);
        assert!(format(&Question::default(), &typed, &bad, &calibration(&[]), None).is_err());
    }

    /// The scores of a box that is there or not, with certain edges.
    fn boxed(there: f32, edges: [usize; 4]) -> Vec<f32> {
        let mut scores = scores(&[there, 1.0 - there]);
        edges
            .iter()
            .for_each(|&edge| scores.extend(certain(edge, 5)));
        scores
    }

    fn edges(of: &Json) -> [f64; 4] {
        ["top", "bottom", "left", "right"].map(|name| number(of, name))
    }

    #[test]
    fn a_box_has_the_middles_of_its_edges() {
        let ask = |scores: &[f32], calibration: &Calibration| {
            format(
                &Question::default(),
                &Typed::Box,
                scores,
                calibration,
                Some(FIFTHS),
            )
            .unwrap()
        };
        let plain = calibration(&[]);
        for (at, expected) in [
            ([1, 3, 0, 4], [0.25, 0.75, 0.0, 1.0]),
            // Edges that crossed, and that are the same at the end.
            ([3, 1, 0, 4], [0.375, 0.625, 0.0, 1.0]),
            ([0, 0, 4, 4], [0.0, 0.25, 0.75, 1.0]),
        ] {
            let answer = ask(&boxed(0.9, at), &plain);
            assert_eq!(edges(answer.get("box").unwrap()), expected);
            assert!((number(&answer, "found") - 0.9).abs() < 1e-6);
            assert_eq!(number(&answer, "confidence"), 1.0);
        }
        let answer = ask(&boxed(0.4, [1, 3, 0, 4]), &plain);
        assert_eq!(answer.get("box"), Some(&Json::Null));
        assert!((number(&answer, "found") - 0.4).abs() < 1e-6);
        assert_eq!(number(&answer, "confidence"), 0.0);
        // Its top is at one of two places, and half of the draws are at each.
        // Those of the second leave too little of the box.
        let mut either = boxed(0.9, [0, 4, 0, 4]);
        either[2 + 3] = 0.0;
        let answer = ask(&either, &plain);
        assert_eq!(edges(answer.get("box").unwrap()), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(number(&answer, "confidence"), 257.0 / 512.0);
        // Both numbers go through tables.
        let tables = calibration(&[("found:box", &[0.0, 0.0, 1.0, 0.5]), ("box", &[0.0, 0.25])]);
        let answer = ask(&boxed(0.9, [0, 4, 0, 4]), &tables);
        assert_eq!(answer.get("box"), Some(&Json::Null));
        let tables = calibration(&[("found:box", &[0.0, 0.75]), ("box", &[0.0, 0.25])]);
        let answer = ask(&boxed(0.1, [0, 4, 0, 4]), &tables);
        assert_eq!(
            (number(&answer, "found"), number(&answer, "confidence")),
            (0.75, 0.25)
        );
        // A model whose vocabulary has no edges.
        let scores = boxed(0.9, [0, 4, 0, 4]);
        assert!(format(&Question::default(), &Typed::Box, &scores, &plain, None).is_err());
    }

    /// Boxes come from the left to the right, and none is likelier than the
    /// one before it.
    #[test]
    fn boxes_are_in_reading_order() {
        let ask = |scores: &[f32], most: usize| {
            let (typed, own) = (Typed::Boxes(most), calibration(&[]));
            format(&Question::default(), &typed, scores, &own, Some(FIFTHS)).unwrap()
        };
        let right = boxed(0.8, [0, 1, 3, 4]);
        let low = boxed(0.95, [2, 3, 0, 1]);
        let high = boxed(0.7, [0, 1, 0, 1]);
        let none = boxed(0.2, [0, 1, 0, 1]);
        let again = boxed(0.9, [0, 1, 0, 1]);
        let answer = ask(&[&right[..], &low, &high, &none, &again].concat(), 5);
        let boxes = answer.get("boxes").and_then(Json::as_array).unwrap();
        let places = boxes.iter().map(|own| edges(own.get("box").unwrap()));
        let expected = [
            [0.0, 0.25, 0.0, 0.25],
            [0.5, 0.75, 0.0, 0.25],
            [0.0, 0.25, 0.75, 1.0],
        ];
        assert!(places.eq(expected));
        assert_eq!(answer.get("count").and_then(Json::as_usize), Some(3));
        assert_eq!(answer.get("at_least"), Some(&Json::Bool(false)));
        let presence = answer.get("presence").and_then(Json::as_array).unwrap();
        for (got, expected) in presence.iter().zip([0.8, 0.8, 0.7, 0.2, 0.2]) {
            assert!((got.as_f64().unwrap() - expected).abs() < 1e-6);
        }
        assert_eq!(presence.len(), 5);
        // As many as were asked for: there may be more.
        let answer = ask(&[&right[..], &low].concat(), 2);
        assert_eq!(answer.get("at_least"), Some(&Json::Bool(true)));
        let answer = ask(&none, 1);
        assert_eq!(answer.get("at_least"), Some(&Json::Bool(false)));
        assert_eq!(answer.get("boxes"), Some(&json("[]")));
    }
}
