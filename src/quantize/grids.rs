//! The formats whose weights lie on a grid: IQ2, IQ3 and IQ1.
//!
//! The sizes of four or eight weights are looked up together there. A grid has
//! only the combinations of levels that matter most, 256 to 2048 of them, so an
//! index says more than as many bits of each weight could. Where the levels of
//! some weights are no point of the grid, one of the points around them takes
//! their place: the one that is the least wrong at the scale that is tried.
//!
//! What comes out is what ggml writes, to the last bit. The layouts are those
//! that `src/tensor/quant.rs` reads.

use std::cmp::Ordering;
use std::sync::OnceLock;

use super::blocks::{blocks, put_half, squares};
use super::search::{nearest, positive};
use crate::tensor::f16::f32_to_f16;
use crate::tensor::iq_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
};

/// Marks a combination of levels that is no point. The other bits say where its
/// neighbors begin in [`Grid::near`].
const OFF: u32 = 1 << 31;

/// More levels than any grid has.
const LEVELS: usize = 8;

/// From so many neighbors on it pays to have the sums for the first four of eight
/// weights ready.
const MANY: usize = 16;

/// A grid for `N` weights.
struct Grid<const N: usize> {
    /// The levels of each point.
    points: Vec<[u8; N]>,
    /// The index of the point for each combination of levels, or [`OFF`].
    places: Vec<u32>,
    /// The points around each combination that is none, the nearest first, after
    /// the number of them. Each is there with the bits of its levels.
    near: Vec<u16>,
}

impl<const N: usize> Grid<N> {
    /// Bits of a level in a combination.
    const BITS: usize = if N == 8 { 2 } else { 3 };
    /// The highest level. With 2 bits that is not the last one.
    const TOP: u8 = if N == 8 { 2 } else { 7 };

    /// Finds the neighbors of all combinations: the points with one of the
    /// `distances` smallest distances.
    fn new(points: Vec<[u8; N]>, distances: usize) -> Grid<N> {
        let mut places = vec![OFF; 1 << (Self::BITS * N)];
        let codes: Vec<u16> = points.iter().map(|at| Self::combined(at) as u16).collect();
        for (index, code) in codes.iter().enumerate() {
            places[usize::from(*code)] = index as u32;
        }
        let mut near = Vec::new();
        let mut far = vec![0u16; points.len()];
        for (combined, place) in places.iter_mut().enumerate() {
            let mask = (1 << Self::BITS) - 1;
            let levels: [u8; N] =
                std::array::from_fn(|at| (combined >> (Self::BITS * at) & mask) as u8);
            if *place != OFF || levels.iter().any(|&level| level > Self::TOP) {
                continue;
            }
            let mut is_there = [false; 4 * 7 * 7 + 1];
            for (far, point) in far.iter_mut().zip(&points) {
                let apart = |at: usize| u16::from(point[at].abs_diff(levels[at]));
                *far = (0..N).map(|at| apart(at) * apart(at)).sum();
                is_there[usize::from(*far)] = true;
            }
            *place = OFF | near.len() as u32;
            let count = near.len();
            near.push(0);
            let there = is_there
                .iter()
                .enumerate()
                .filter(|(_, is_there)| **is_there);
            for (distance, _) in there.take(distances) {
                let at_it = far.iter().enumerate();
                let at_it = at_it.filter(|(_, far)| usize::from(**far) == distance);
                near.extend(at_it.map(|(index, _)| codes[index]));
            }
            near[count] = (near.len() - count - 1) as u16;
        }
        Grid {
            points,
            places,
            near,
        }
    }

    /// The bits of the levels, one after the other.
    #[inline(always)]
    fn combined(levels: &[u8; N]) -> usize {
        let bits = |bits: usize, at: usize| bits | usize::from(levels[at]) << (Self::BITS * at);
        (0..N).fold(0, bits)
    }

    /// The point for some levels, and whether they are one. If not it is the one
    /// around them with the smallest sum of costs, where `cost` says what a level
    /// costs at a place.
    #[inline(always)]
    fn point(&self, levels: &[u8; N], cost: impl Fn(usize, usize) -> f32) -> (u16, bool) {
        let place = self.places[Self::combined(levels)];
        if place & OFF == 0 {
            return (place as u16, true);
        }
        let near = &self.near[(place & !OFF) as usize..];
        let near = &near[1..][..usize::from(near[0])];
        let mut costs = [[0.0; LEVELS]; N];
        for (at, costs) in costs.iter_mut().enumerate() {
            for (level, of_it) in costs[..1 << Self::BITS].iter_mut().enumerate() {
                *of_it = cost(at, level);
            }
        }
        // What the weights from `from` on cost, on top of `sum`. The order in which
        // costs are added is that of ggml, since it decides on the last bit.
        let and_from = |mut sum: f32, from: usize, code: u16| {
            for (at, costs) in costs.iter().enumerate().skip(from) {
                sum += costs[usize::from(code) >> (Self::BITS * at) & ((1 << Self::BITS) - 1)];
            }
            sum
        };
        let code = if N == 8 && near.len() > MANY {
            let sums = Self::sums_of_four(&costs);
            cheapest(near, |code| {
                and_from(sums[usize::from(code) & 255], 4, code)
            })
        } else {
            cheapest(near, |code| and_from(0.0, 0, code))
        };
        (self.places[usize::from(code)] as u16, false)
    }

    /// What the first four of eight weights cost, for all their levels.
    #[inline(always)]
    fn sums_of_four(costs: &[[f32; LEVELS]; N]) -> [f32; 256] {
        let mut sums = [0.0; 256];
        sums[..4].copy_from_slice(&costs[0][..4]);
        let mut count = 4;
        for costs in &costs[1..4] {
            let (before, after) = sums.split_at_mut(count);
            for (sums, cost) in after.chunks_exact_mut(count).zip(&costs[1..3]) {
                for (sum, before) in sums.iter_mut().zip(&*before) {
                    *sum = before + cost;
                }
            }
            for sum in before {
                *sum += costs[0];
            }
            count *= 4;
        }
        sums
    }
}

/// The one of `codes` with the smallest `cost`, the first of several.
#[inline(always)]
fn cheapest(codes: &[u16], cost: impl Fn(u16) -> f32) -> u16 {
    let (mut best, mut least) = (codes[0], f32::MAX);
    for &code in codes {
        let cost = cost(code);
        let is_less = cost < least;
        best = if is_less { code } else { best };
        least = if is_less { cost } else { least };
    }
    best
}

/// The levels of the grids whose points have 2 bits for each of eight weights.
fn eight(codes: &[u16]) -> Vec<[u8; 8]> {
    let levels = |code: &u16| std::array::from_fn(|at| (code >> (2 * at) & 3) as u8);
    codes.iter().map(levels).collect()
}

/// The levels of the grids whose points have a byte for each of four weights. That
/// is its size, which grows by `step` with each level.
fn four(sizes: &[u32], step: u8) -> Vec<[u8; 4]> {
    let levels = |sizes: &u32| sizes.to_le_bytes().map(|size| size / step);
    sizes.iter().map(levels).collect()
}

/// The grids, each made when it is needed first.
macro_rules! grid {
    ($name:ident, $len:literal, $points:expr, $distances:literal) => {
        fn $name() -> &'static Grid<$len> {
            static GRID: OnceLock<Grid<$len>> = OnceLock::new();
            GRID.get_or_init(|| Grid::new($points, $distances))
        }
    };
}

grid!(iq2_xxs_grid, 8, eight(&IQ2XXS_GRID), 2);
grid!(iq2_xs_grid, 8, eight(&IQ2XS_GRID), 2);
grid!(iq2_s_grid, 8, eight(&IQ2S_GRID), 1);
grid!(iq1_grid, 8, eight(&IQ1S_GRID), 3);
grid!(iq3_xxs_grid, 4, four(&IQ3XXS_GRID, 8), 2);
grid!(iq3_s_grid, 4, four(&IQ3S_GRID, 2), 3);

/// What of the weights is rounded again with the best scale.
#[derive(Clone, Copy, PartialEq)]
enum Again {
    /// Those that were no point of the grid.
    Off,
    /// All of them if any was none.
    AllIfOff,
    All,
}

/// How a format looks for a scale.
struct Way {
    /// So many steps to each side of the first scale, and how much each of them
    /// adds to the highest level.
    steps: i32,
    by: f32,
    again: Again,
    /// Begins with the scale of [`positive`], not with the largest weight.
    fitted: bool,
    /// Whether the number of minus signs in eight weights is even, so that seven
    /// of them say the eighth.
    even: bool,
    /// Weights whose largest is below this count as zero.
    nothing: f32,
}

/// The scale of some weights, the points that they have on the grid, and their
/// signs, eight in a byte.
#[derive(Default)]
struct Found {
    scale: f32,
    points: [u16; 8],
    signs: [u8; 4],
}

/// The sums that say which scale is the best for `levels`.
#[inline(always)]
fn fit(sizes: &[f32], weights: &[f32], levels: &[u8]) -> (f32, f32) {
    let (mut sum_lx, mut sum_l2) = (0.0, 0.0);
    for ((x, w), &level) in sizes.iter().zip(weights).zip(levels) {
        let l = f32::from(2 * level + 1);
        sum_lx += w * x * l;
        sum_l2 += w * l * l;
    }
    (sum_lx, sum_l2)
}

/// Finds the scale and the points for `LEN` weights whose sizes become
/// `scale * (2 * level + 1)`.
#[inline(always)]
fn search<const N: usize, const LEN: usize>(
    grid: &Grid<N>,
    way: &Way,
    x: &[f32],
    weights: &[f32; LEN],
) -> Found {
    let mut found = Found::default();
    let mut sizes = [0.0; LEN];
    for (g, signs) in found.signs.iter_mut().enumerate().take(LEN / 8) {
        let (x, weights) = (&x[8 * g..][..8], &weights[8 * g..][..8]);
        let sizes = &mut sizes[8 * g..][..8];
        for (at, (size, &x)) in sizes.iter_mut().zip(x).enumerate() {
            let is_plus = x >= 0.0;
            *size = if is_plus { x } else { -x };
            *signs |= u8::from(!is_plus) << at;
        }
        if way.even && signs.count_ones() % 2 == 1 {
            // The weight that matters the least gets the wrong sign.
            let matters = |at: usize| weights[at] * x[at] * x[at];
            let least = (1..8).fold(0, |least, at| match matters(at) < matters(least) {
                true => at,
                false => least,
            });
            sizes[least] = -sizes[least];
            *signs ^= 1 << least;
        }
    }
    let far = sizes
        .iter()
        .fold(sizes[0], |far, &x| if far > x { far } else { x });
    if far < way.nothing {
        return Found::default();
    }
    let top = f32::from(2 * Grid::<N>::TOP + 1);
    let (far, mut scale) = match way.fitted {
        true => {
            let most = i32::from(Grid::<N>::TOP) + 2;
            let scale = positive(&sizes, weights, most, &mut [0; LEN]);
            (scale * (most - 1) as f32, scale)
        }
        false => (far, far / top),
    };
    if far <= 0.0 {
        return Found::default();
    }
    let roots = weights.map(f32::sqrt);
    // Rounds the weights of the groups in `groups`, and returns which of these
    // are no points.
    let round = |inverse: f32, scale: f32, groups: u8, levels: &mut [u8; LEN], points: &mut _| {
        let points: &mut [u16; 8] = points;
        let mut rounded = [0u8; LEN];
        for (level, x) in rounded.iter_mut().zip(&sizes) {
            let nearest = nearest(0.5 * (inverse * x - 1.0));
            *level = nearest.min(i32::from(Grid::<N>::TOP)).max(0) as u8;
        }
        let mut off = 0;
        for g in (0..LEN / N).filter(|g| groups >> g & 1 == 1) {
            let own: &[u8; N] = rounded[N * g..][..N].try_into().expect("N levels");
            let sizes: &[f32; N] = sizes[N * g..][..N].try_into().expect("N sizes");
            let roots: &[f32; N] = roots[N * g..][..N].try_into().expect("N weights");
            let (point, is_on) = grid.point(own, |at, level| {
                let off = scale * (2 * level + 1) as f32 - sizes[at];
                roots[at] * off * off
            });
            off |= u8::from(!is_on) << g;
            points[g] = point;
            levels[N * g..][..N].copy_from_slice(&grid.points[usize::from(point)]);
        }
        off
    };
    let mut levels = [0; LEN];
    let mut best = 0.0;
    // Weights that do not matter at all have no best scale, and IQ3_S rounds
    // them with the first one.
    let mut off = if way.again == Again::AllIfOff {
        u8::MAX
    } else {
        0
    };
    for step in -way.steps..=way.steps {
        let inverse = (top + step as f32 * way.by) / far;
        let (mut now, mut points) = ([0; LEN], [0; 8]);
        let is_off = round(inverse, 1.0 / inverse, u8::MAX, &mut now, &mut points);
        let (sum_lx, sum_l2) = fit(&sizes, weights, &now);
        if sum_l2 > 0.0 && sum_lx * sum_lx > best * sum_l2 {
            scale = sum_lx / sum_l2;
            best = scale * sum_lx;
            (levels, found.points, off) = (now, points, is_off);
        }
    }
    let again = match way.again {
        Again::Off => off,
        Again::AllIfOff if off == 0 => 0,
        Again::AllIfOff | Again::All => u8::MAX,
    };
    if again != 0 && scale > 0.0 {
        round(1.0 / scale, scale, again, &mut levels, &mut found.points);
        let (sum_lx, sum_l2) = fit(&sizes, weights, &levels);
        if sum_l2 > 0.0 {
            scale = sum_lx / sum_l2;
        }
    }
    if scale < 0.0 {
        scale = -scale;
        found.signs = found.signs.map(|signs| !signs);
    }
    if way.even {
        found.signs = found.signs.map(|signs| signs & 127);
    }
    found.scale = scale;
    found
}

/// The largest scale, and the level of each one against it: up to `most`, where
/// `level` stands for `2 * level + 1` parts of `2 * most + 1`. There are none
/// when all scales are zero.
fn levels_of<const COUNT: usize>(scales: &[f32; COUNT], most: i32) -> Option<(f32, [u8; COUNT])> {
    let largest = scales
        .iter()
        .fold(0.0, |most, &x| if most > x { most } else { x });
    if largest == 0.0 {
        return None;
    }
    let part = largest / (2 * most + 1) as f32;
    let inverse = 1.0 / part;
    let level = |scale: f32| nearest(0.5 * (inverse * scale - 1.0)).min(most).max(0) as u8;
    Some((part, scales.map(level)))
}

/// How much each weight matters: what the importance matrix says of its column
/// times its own size, which `spread` keeps from zero, or `alone` of it.
#[inline(always)]
fn weigh<const LEN: usize>(
    x: &[f32],
    importance: Option<&[f32]>,
    spread: f32,
    alone: impl Fn(f32) -> f32,
) -> [f32; LEN] {
    match importance {
        Some(importance) => {
            std::array::from_fn(|at| importance[at] * (spread + x[at] * x[at]).sqrt())
        }
        None => std::array::from_fn(|at| alone(x[at])),
    }
}

/// [`search`] for all the weights of a block, `LEN` at a time.
#[inline(always)]
fn search_all<const N: usize, const LEN: usize, const COUNT: usize>(
    grid: &Grid<N>,
    way: &Way,
    x: &[f32],
    importance: Option<&[f32]>,
    spread: f32,
    alone: impl Fn(f32) -> f32,
) -> [Found; COUNT] {
    std::array::from_fn(|g| {
        let importance = importance.map(|importance| &importance[LEN * g..]);
        let x = &x[LEN * g..][..LEN];
        search(grid, way, x, &weigh::<LEN>(x, importance, spread, &alone))
    })
}

pub(super) fn iq2_xxs(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    let way = Way {
        steps: 6,
        by: 0.1,
        again: Again::All,
        fitted: true,
        even: true,
        nothing: 1e-15,
    };
    for (x, importance, out) in blocks::<256, 66>(row, importance, out) {
        out.fill(0);
        let spread = squares(x) / 256.0;
        let found: [Found; 8] =
            search_all::<8, 32, 8>(iq2_xxs_grid(), &way, x, importance, spread, |x| x * x);
        let scales: [f32; 8] = std::array::from_fn(|g| found[g].scale);
        let Some((scale, levels)) = levels_of(&scales, 15) else {
            continue;
        };
        put_half(out, scale);
        for ((found, level), out) in found.iter().zip(levels).zip(out[2..].chunks_exact_mut(8)) {
            for (out, point) in out.iter_mut().zip(&found.points[..4]) {
                *out = *point as u8;
            }
            out[4..].copy_from_slice(&signs_and_scale(&found.signs, level));
        }
    }
}

/// Four times seven signs and a scale of 4 bits.
fn signs_and_scale(signs: &[u8; 4], level: u8) -> [u8; 4] {
    let bits = |bits: u32, at: usize| bits | u32::from(signs[at]) << (7 * at);
    (0..4).fold(u32::from(level) << 28, bits).to_le_bytes()
}

/// Puts two levels of 4 bits in each byte.
fn put_pairs(levels: &[u8], out: &mut [u8]) {
    for (levels, out) in levels.chunks_exact(2).zip(out) {
        *out = levels[0] | levels[1] << 4;
    }
}

pub(super) fn iq2_xs(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    let way = Way {
        steps: 9,
        by: 0.1,
        again: Again::Off,
        fitted: false,
        even: true,
        nothing: 1e-15,
    };
    for (x, importance, out) in blocks::<256, 74>(row, importance, out) {
        out.fill(0);
        let spread = squares(x) / 256.0;
        let found: [Found; 16] =
            search_all::<8, 16, 16>(iq2_xs_grid(), &way, x, importance, spread, |x| x * x);
        let scales: [f32; 16] = std::array::from_fn(|g| found[g].scale);
        let Some((scale, levels)) = levels_of(&scales, 15) else {
            continue;
        };
        put_half(out, scale);
        for (found, out) in found.iter().zip(out[2..66].chunks_exact_mut(4)) {
            let word = |g: usize| (found.points[g] | u16::from(found.signs[g]) << 9).to_le_bytes();
            out[..2].copy_from_slice(&word(0));
            out[2..].copy_from_slice(&word(1));
        }
        put_pairs(&levels, &mut out[66..]);
    }
}

pub(super) fn iq2_s(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    let way = Way {
        steps: 9,
        by: 0.1,
        again: Again::Off,
        fitted: false,
        even: false,
        nothing: 1e-8,
    };
    for (x, importance, out) in blocks::<256, 82>(row, importance, out) {
        out.fill(0);
        let spread = 2.0 * squares(x) / 256.0;
        let alone = |x: f32| 0.25 * spread + x * x;
        let found: [Found; 16] =
            search_all::<8, 16, 16>(iq2_s_grid(), &way, x, importance, spread, alone);
        for (g, found) in found.iter().enumerate() {
            for part in 0..2 {
                let at = 2 * g + part;
                out[2 + at] = found.points[part] as u8;
                out[34 + at] = found.signs[part];
                out[66 + at / 4] |= ((found.points[part] >> 8) as u8) << (2 * (at % 4));
            }
        }
        let scales: [f32; 16] = std::array::from_fn(|g| found[g].scale);
        if let Some((scale, levels)) = levels_of(&scales, 15) {
            put_half(out, scale * 0.9875);
            put_pairs(&levels, &mut out[74..]);
        }
    }
}

pub(super) fn iq3_xxs(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    let way = Way {
        steps: 15,
        by: 0.2,
        again: Again::Off,
        fitted: false,
        even: true,
        nothing: 1e-8,
    };
    for (x, importance, out) in blocks::<256, 98>(row, importance, out) {
        out.fill(0);
        let spread = 2.0 * squares(x) / 256.0;
        let found: [Found; 8] =
            search_all::<4, 32, 8>(iq3_xxs_grid(), &way, x, importance, spread, |x| x * x);
        let scales: [f32; 8] = std::array::from_fn(|g| found[g].scale);
        let Some((scale, levels)) = levels_of(&scales, 15) else {
            continue;
        };
        put_half(out, scale * 1.0125);
        for (g, (found, level)) in found.iter().zip(levels).enumerate() {
            for (out, point) in out[2 + 8 * g..].iter_mut().zip(&found.points) {
                *out = *point as u8;
            }
            out[66 + 4 * g..][..4].copy_from_slice(&signs_and_scale(&found.signs, level));
        }
    }
}

pub(super) fn iq3_s(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    let way = Way {
        steps: 9,
        by: 0.2,
        again: Again::AllIfOff,
        fitted: false,
        even: false,
        // The smallest number that there is, so that only zeros are below it.
        nothing: f32::from_bits(1),
    };
    for (x, importance, out) in blocks::<256, 110>(row, importance, out) {
        out.fill(0);
        let spread = 2.0 * squares(x) / 256.0;
        let found: [Found; 8] =
            search_all::<4, 32, 8>(iq3_s_grid(), &way, x, importance, spread, |x| x * x);
        for (g, found) in found.iter().enumerate() {
            for (at, &point) in found.points.iter().enumerate() {
                out[2 + 8 * g + at] = point as u8;
                out[66 + g] |= ((point >> 8) as u8) << at;
            }
            out[74 + 4 * g..][..4].copy_from_slice(&found.signs);
        }
        let scales: [f32; 8] = std::array::from_fn(|g| found[g].scale);
        if let Some((scale, levels)) = levels_of(&scales, 15) {
            put_half(out, scale * 1.033);
            put_pairs(&levels, &mut out[106..]);
        }
    }
}

/// What the three levels of IQ1 stand for. All of them are moved a bit up or
/// down, whichever is better for a group.
const UP: [f32; 3] = [-0.875, 0.125, 1.125];
const DOWN: [f32; 3] = [-1.125, -0.125, 0.875];

/// The indices of the weights from the lowest weight to the highest.
fn from_the_lowest<const LEN: usize>(x: &[f32]) -> [usize; LEN] {
    let mut order: [usize; LEN] = std::array::from_fn(|at| at);
    // Equal ones stay in order, as with the sort of glibc.
    order.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(Ordering::Equal));
    order
}

/// The level of each weight, when those that are the lowest get the first one up
/// to `split.0`, and then the second one up to `split.1`.
fn split_up<const LEN: usize>(
    order: &[usize; LEN],
    split: (usize, usize),
    scale: f32,
) -> [u8; LEN] {
    let mut levels = [0; LEN];
    for (at, &index) in order.iter().enumerate() {
        let level = u8::from(at >= split.0) + u8::from(at >= split.1);
        // Below zero the highest is the lowest.
        levels[index] = if scale < 0.0 { 2 - level } else { level };
    }
    levels
}

/// Finds the points for the levels of a group of IQ1, eight at a time, and the
/// scale that is the best for these. `values` says what the levels of each eight
/// stand for.
fn points_of<const LEN: usize>(
    x: &[f32],
    weights: &[f32; LEN],
    levels: &[u8; LEN],
    values: impl Fn(usize) -> [f32; 3],
    scale: &mut f32,
) -> [u16; 4] {
    let grid = iq1_grid();
    let mut points = [0; 4];
    let mut all_on = true;
    for (g, point) in points.iter_mut().enumerate().take(LEN / 8) {
        let own: &[u8; 8] = levels[8 * g..][..8].try_into().expect("eight levels");
        let x: &[f32; 8] = x[8 * g..][..8].try_into().expect("eight weights");
        let weights: &[f32; 8] = weights[8 * g..][..8].try_into().expect("eight weights");
        let values = values(g);
        let (found, is_on) = grid.point(own, |at, level| {
            // The last of four levels is none.
            let off = *scale * values.get(level).unwrap_or(&0.0) - x[at];
            weights[at] * off * off
        });
        *point = found;
        all_on &= is_on;
    }
    if !all_on {
        let (mut sum_lx, mut sum_l2) = (0.0, 0.0);
        for (at, (x, w)) in x.iter().zip(weights).enumerate() {
            let level = grid.points[usize::from(points[at / 8])][at % 8];
            let l = values(at / 8)[usize::from(level)];
            sum_lx += w * l * x;
            sum_l2 += w * l * l;
        }
        if sum_lx > 0.0 && sum_l2 > 0.0 {
            *scale = sum_lx / sum_l2;
        }
    }
    points
}

/// The largest size of some weights.
fn size_of(x: &[f32]) -> f32 {
    x.iter()
        .fold(0.0, |most, x| if most > x.abs() { most } else { x.abs() })
}

pub(super) fn iq1_s(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    for (x, importance, out) in blocks::<256, 50>(row, importance, out) {
        out.fill(0);
        let spread = 2.0 * squares(x) / 256.0;
        let (mut scales, mut is_down) = ([0.0; 8], [false; 8]);
        for (g, x) in x.chunks_exact(32).enumerate() {
            if size_of(x) < 1e-12 {
                continue;
            }
            let importance = importance.map(|importance| &importance[32 * g..]);
            let weights: [f32; 32] = weigh(x, importance, spread, |x| x * x);
            let order = from_the_lowest::<32>(x);
            let Some((split, down, mut scale)) = best_split(x, &weights, &order) else {
                continue;
            };
            let levels = split_up(&order, split, scale);
            let down = down != (scale < 0.0);
            scale = scale.abs();
            let values = if down { DOWN } else { UP };
            let points = points_of(x, &weights, &levels, |_| values, &mut scale);
            let mut high = 0;
            for (at, point) in points.iter().enumerate() {
                out[2 + 4 * g + at] = *point as u8;
                high |= point >> 8 << (3 * at);
            }
            out[34 + 2 * g..][..2].copy_from_slice(&high.to_le_bytes());
            (scales[g], is_down[g]) = (scale, down);
        }
        let Some((scale, levels)) = levels_of(&scales, 7) else {
            continue;
        };
        put_half(out, scale * 1.125);
        for (g, (level, is_down)) in levels.iter().zip(is_down).enumerate() {
            // After the four times three bits of the points.
            out[35 + 2 * g] |= (level | u8::from(is_down) << 3) << 4;
        }
    }
}

/// The most places where the third part can begin, and up to a multiple of eight.
const PLACES: usize = 40;

/// The sums that say how good a split is, for each of `WAYS` ways and all places where
/// the third part can begin.
struct Sums<const WAYS: usize> {
    lx: [[f32; PLACES]; WAYS],
    l2: [[f32; PLACES]; WAYS],
}

/// The best way to split `count` weights in three: where the second and the third part
/// begin, the number of the way, and the scale. `fill` gets the first of these places,
/// and writes the sums for so many of the second ones, from the same place on.
///
/// Few splits are better than the best one so far. So all places are compared with that
/// one first, which a compiler does with vectors, and only where one is better they are
/// looked at in order.
#[inline(always)]
fn best_of_splits<const WAYS: usize>(
    count: usize,
    fill: impl Fn(usize, usize, &mut Sums<WAYS>),
) -> Option<((usize, usize), usize, f32)> {
    let is_better = |lx: f32, l2: f32, best: f32| (l2 > 0.0) & (lx * lx > best * l2);
    let mut sums = Sums {
        lx: [[0.0; PLACES]; WAYS],
        l2: [[0.0; PLACES]; WAYS],
    };
    let mut best = f32::MIN;
    let mut found = None;
    for first in 0..=count {
        // Vectors take no more places than one by one would.
        let len = (count + 1 - first).next_multiple_of(8);
        fill(first, len, &mut sums);
        let mut better = [0u32; PLACES];
        for (lx, l2) in sums.lx.iter().zip(&sums.l2) {
            for ((better, lx), l2) in better[..len].iter_mut().zip(lx).zip(l2) {
                *better |= u32::from(is_better(*lx, *l2, best));
            }
        }
        // Rounding may make the best one a bit worse than the one before. The others
        // may be better then as well.
        let (before, mut is_worse) = (best, false);
        for (at, better) in better[..len].iter().enumerate() {
            if *better == 0 && !is_worse {
                continue;
            }
            for way in 0..WAYS {
                let (lx, l2) = (sums.lx[way][at], sums.l2[way][at]);
                if is_better(lx, l2, best) {
                    let scale = lx / l2;
                    best = scale * lx;
                    is_worse |= best < before;
                    found = Some(((first, first + at), way, scale));
                }
            }
        }
    }
    found
}

/// The best way to split 32 weights in three: where the second and the third part
/// begin in `order`, whether the levels are moved down, and the scale.
fn best_split(
    x: &[f32],
    weights: &[f32; 32],
    order: &[usize; 32],
) -> Option<((usize, usize), bool, f32)> {
    // The sums of the first weights, for any number of them. After the last one there
    // are no numbers, so that no split there is the best.
    let (mut sum_x, mut sum_w) = ([0.0; PLACES], [f32::NAN; PLACES]);
    sum_w[0] = 0.0;
    for (at, &index) in order.iter().enumerate() {
        sum_x[at + 1] = sum_x[at] + weights[index] * x[index];
        sum_w[at + 1] = sum_w[at] + weights[index];
    }
    let fill = |first: usize, len: usize, sums: &mut Sums<2>| {
        let until = sum_x[first..][..len].iter().zip(&sum_w[first..][..len]);
        let (all_x, all_w) = (sum_x[32], sum_w[32]);
        let (first_x, first_w) = (sum_x[first], sum_w[first]);
        let ways = sums.lx.iter_mut().zip(&mut sums.l2).zip([UP, DOWN]);
        for ((lx, l2), l) in ways {
            for ((lx, l2), (x, w)) in lx.iter_mut().zip(l2).zip(until.clone()) {
                let x = [first_x - sum_x[0], x - first_x, all_x - x];
                let w = [first_w - sum_w[0], w - first_w, all_w - w];
                *lx = x[0] * l[0] + x[1] * l[1] + x[2] * l[2];
                *l2 = w[0] * l[0] * l[0] + w[1] * l[1] * l[1] + w[2] * l[2] * l[2];
            }
        }
    };
    let (split, way, scale) = best_of_splits(32, fill)?;
    Some((split, way == 1, scale))
}

pub(super) fn iq1_m(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    for (x, importance, out) in blocks::<256, 56>(row, importance, out) {
        out.fill(0);
        let spread = 2.0 * squares(x) / 256.0;
        let mut all_weights = [[0.0; 16]; 16];
        let (mut scales, mut points) = ([0.0; 16], [[0; 4]; 16]);
        // Whether the levels of each eight weights are moved down.
        let mut downs = [[false; 2]; 16];
        for (g, x) in x.chunks_exact(16).enumerate() {
            let importance = importance.map(|importance| &importance[16 * g..]);
            all_weights[g] = weigh(x, importance, spread, |x| x * x);
            if size_of(x) < 1e-7 {
                continue;
            }
            let weights = &all_weights[g];
            let order = from_the_lowest::<16>(x);
            let Some((split, down, mut scale)) = best_split_in_halves(x, weights, &order) else {
                continue;
            };
            let levels = split_up(&order, split, scale);
            downs[g] = down.map(|down| down != (scale < 0.0));
            scale = scale.abs();
            let values = |half: usize| if downs[g][half] { DOWN } else { UP };
            points[g] = points_of(x, weights, &levels, values, &mut scale);
            out[2 * g] = points[g][0] as u8;
            out[2 * g + 1] = points[g][1] as u8;
            out[32 + g] = (points[g][0] >> 8 | points[g][1] >> 8 << 4) as u8;
            scales[g] = scale;
        }
        let Some((mut scale, levels)) = levels_of(&scales, 7) else {
            continue;
        };
        // Now that the points are known, the best scale for all of them.
        let (mut sum_lx, mut sum_l2) = (0.0, 0.0);
        let mut words = [0u16; 4];
        for (g, x) in x.chunks_exact(16).enumerate() {
            words[g / 4] |= u16::from(levels[g]) << (3 * (g % 4));
            out[32 + g] |= u8::from(downs[g][0]) << 3 | u8::from(downs[g][1]) << 7;
            for (at, (x, w)) in x.iter().zip(&all_weights[g]).enumerate() {
                let values = if downs[g][at / 8] { DOWN } else { UP };
                let level = iq1_grid().points[usize::from(points[g][at / 8])][at % 8];
                let l = values[usize::from(level)] * f32::from(2 * levels[g] + 1);
                sum_lx += w * l * x;
                sum_l2 += w * l * l;
            }
        }
        if sum_l2 > 0.0 {
            scale = sum_lx / sum_l2;
        }
        // The scale has no place of its own. Each word takes 4 bits of it.
        let half = f32_to_f16(scale * 1.1125);
        for (at, word) in words.iter_mut().enumerate() {
            *word |= (half >> (4 * at) & 15) << 12;
            out[48 + 2 * at..][..2].copy_from_slice(&word.to_le_bytes());
        }
    }
}

/// [`best_split`] for 16 weights, of which each half has its own levels.
fn best_split_in_halves(
    x: &[f32],
    weights: &[f32; 16],
    order: &[usize; 16],
) -> Option<((usize, usize), [bool; 2], f32)> {
    // The sums of the first weights in each half, as above.
    let (mut sum_x, mut sum_w) = ([[0.0; PLACES]; 2], [[f32::NAN; PLACES]; 2]);
    (sum_w[0][0], sum_w[1][0]) = (0.0, 0.0);
    for (at, &index) in order.iter().enumerate() {
        for half in 0..2 {
            let (mut x_until, mut w_until) = (sum_x[half][at], sum_w[half][at]);
            if index / 8 == half {
                x_until += weights[index] * x[index];
                w_until += weights[index];
            }
            (sum_x[half][at + 1], sum_w[half][at + 1]) = (x_until, w_until);
        }
    }
    // One level is as far from the next one as that is from the third, by one. So the
    // sums for three parts need only two numbers.
    let fill = |first: usize, len: usize, sums: &mut Sums<4>| {
        let of_way = |half: usize, way: usize| {
            let l = [UP, DOWN][way];
            let (sum_x, sum_w) = (&sum_x[half], &sum_w[half]);
            let (all_x, first_x) = (sum_x[16] * l[2], sum_x[first]);
            let all_w = sum_w[16] * l[2] * l[2] + sum_w[first] * (l[0] * l[0] - l[1] * l[1]);
            let step = l[1] * l[1] - l[2] * l[2];
            let until = sum_x[first..][..len].iter().zip(&sum_w[first..][..len]);
            until.map(move |(x, w)| (all_x - (first_x + x), all_w + w * step))
        };
        for (way, (lx, l2)) in sums.lx.iter_mut().zip(&mut sums.l2).enumerate() {
            let halves = of_way(0, way / 2).zip(of_way(1, way % 2));
            for ((lx, l2), (one, other)) in lx.iter_mut().zip(l2).zip(halves) {
                (*lx, *l2) = (one.0 + other.0, one.1 + other.1);
            }
        }
    };
    let (split, way, scale) = best_of_splits(16, fill)?;
    Some((split, [way / 2 == 1, way % 2 == 1], scale))
}
