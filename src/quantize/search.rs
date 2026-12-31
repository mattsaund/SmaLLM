//! The searches for the scale of a group of weights: the one with which the
//! rounded weights come closest to what they were.
//!
//! These are the searches of ggml, and they find the same scales to the last bit.
//! Every sum adds its terms in ggml's order, and no product is fused with a sum.
//! What differs is that eight groups are searched side by side, so that the
//! compiler can use vectors. The loops over [`LANES`] are the innermost ones for
//! that, and a group that is through goes along until all are.

/// Groups that are searched side by side.
pub(super) const LANES: usize = 8;

/// A number for each of them.
pub(super) type Lane = [f32; LANES];

/// `N` values of each group: first the first value of every group, then the
/// second of every group, and so on.
pub(super) type Groups<const N: usize> = [Lane; N];

/// The whole numbers that the values round to, in the same order.
pub(super) type Levels<const N: usize> = [[i32; LANES]; N];

/// A group whose largest value is below this counts as zero.
const NOTHING: f32 = 1e-15;

/// The nearest whole number, or the even one of two, for anything between -2^22
/// and 2^22. What becomes of other numbers is what ggml makes of them.
#[inline(always)]
pub(super) fn nearest(value: f32) -> i32 {
    ((value + 12_582_912.0).to_bits() & 0x007f_ffff) as i32 - 0x0040_0000
}

/// `now` where `better` says so, and `before` elsewhere.
#[inline(always)]
fn choose(better: &[bool; LANES], now: &Lane, before: &mut Lane) {
    for g in 0..LANES {
        before[g] = if better[g] { now[g] } else { before[g] };
    }
}

/// The same for the levels of the groups.
#[inline(always)]
fn choose_levels<const N: usize>(better: &[bool; LANES], now: &Levels<N>, before: &mut Levels<N>) {
    if !better.contains(&true) {
        return;
    }
    for (now, before) in now.iter().zip(before) {
        for g in 0..LANES {
            before[g] = if better[g] { now[g] } else { before[g] };
        }
    }
}

/// The size of the largest value of each group, and that value itself. Of
/// several that are as large it is the first.
#[inline(always)]
fn farthest<const N: usize>(x: &Groups<N>) -> (Lane, Lane) {
    let (mut size, mut value) = ([0.0; LANES], [0.0; LANES]);
    for x in x {
        for g in 0..LANES {
            let larger = x[g].abs() > size[g];
            size[g] = if larger { x[g].abs() } else { size[g] };
            value[g] = if larger { x[g] } else { value[g] };
        }
    }
    (size, value)
}

/// Finds scales for values that become `scale * level`, with levels from `-most`
/// to `most - 1`. `weights` says how much each value matters. The levels that
/// come out are `most` higher, so that they begin at zero.
#[inline(always)]
pub(super) fn symmetric<const N: usize>(
    x: &Groups<N>,
    weights: &Groups<N>,
    most: i32,
    levels: &mut Levels<N>,
) -> Lane {
    let (size, far) = farthest(x);
    let (mut scale, mut best) = ([0.0; LANES], [0.0; LANES]);
    // The scale that takes the largest value to the lowest level comes first, and
    // counts whatever it is worth. Then those a little beside it.
    for step in std::iter::once(0).chain(-9..0).chain(1..=9) {
        let mut inverse = [0.0; LANES];
        for g in 0..LANES {
            inverse[g] = -(most as f32 + 0.1 * step as f32) / far[g];
        }
        let mut now = [[0; LANES]; N];
        let (mut sum_lx, mut sum_l2) = ([0.0; LANES], [0.0; LANES]);
        for ((x, w), now) in x.iter().zip(weights).zip(&mut now) {
            for g in 0..LANES {
                let level = nearest(inverse[g] * x[g]).min(most - 1).max(-most);
                let l = level as f32;
                sum_lx[g] += w[g] * x[g] * l;
                sum_l2[g] += w[g] * l * l;
                now[g] = level + most;
            }
        }
        let mut better = [false; LANES];
        let (mut new_scale, mut new_best) = ([0.0; LANES], [0.0; LANES]);
        for g in 0..LANES {
            let gain = sum_lx[g] * sum_lx[g] > best[g] * sum_l2[g];
            better[g] = step == 0 || (sum_l2[g] > 0.0 && gain);
            new_scale[g] = if sum_l2[g] == 0.0 {
                0.0
            } else {
                sum_lx[g] / sum_l2[g]
            };
            new_best[g] = new_scale[g] * sum_lx[g];
        }
        choose(&better, &new_scale, &mut scale);
        choose(&better, &new_best, &mut best);
        choose_levels(&better, &now, levels);
    }
    erase(&size, &mut scale, levels);
    scale
}

/// Gives the groups that count as zero a scale of zero and the lowest level.
#[inline(always)]
fn erase<const N: usize>(size: &Lane, scale: &mut Lane, levels: &mut Levels<N>) {
    let mut nothing = [false; LANES];
    for g in 0..LANES {
        nothing[g] = size[g] < NOTHING;
    }
    choose(&nothing, &[0.0; LANES], scale);
    choose_levels(&nothing, &[[0; LANES]; N], levels);
}

/// Finds scales for the same kind of levels in another way: from the first ones
/// it goes to the best level for one value after the other, as long as anything
/// changes and five times at most. A value matters by its square. Q3_K does this
/// without an importance matrix.
#[inline(always)]
pub(super) fn by_turns<const N: usize>(x: &Groups<N>, most: i32, levels: &mut Levels<N>) -> Lane {
    let (size, far) = farthest(x);
    let mut inverse = [0.0; LANES];
    for g in 0..LANES {
        inverse[g] = -(most as f32) / far[g];
    }
    let (mut sum_lx, mut sum_l2) = ([0.0; LANES], [0.0; LANES]);
    for (x, levels) in x.iter().zip(levels.iter_mut()) {
        for g in 0..LANES {
            levels[g] = nearest(inverse[g] * x[g]).min(most - 1).max(-most);
            let (w, l) = (x[g] * x[g], levels[g] as f32);
            sum_lx[g] += w * x[g] * l;
            sum_l2[g] += w * l * l;
        }
    }
    for _ in 0..5 {
        let mut changes = false;
        for (x, levels) in x.iter().zip(levels.iter_mut()) {
            for g in 0..LANES {
                let (w, l) = (x[g] * x[g], levels[g] as f32);
                // The sums without this value, then with it at its best level.
                let lx = sum_lx[g] - w * x[g] * l;
                let l2 = sum_l2[g] - w * l * l;
                let level = nearest(x[g] * l2 / lx).min(most - 1).max(-most);
                let l = level as f32;
                let (new_lx, new_l2) = (lx + w * x[g] * l, l2 + w * l * l);
                let gain = new_lx * new_lx * sum_l2[g] > sum_lx[g] * sum_lx[g] * new_l2;
                let better = lx > 0.0 && level != levels[g] && new_l2 > 0.0 && gain;
                levels[g] = if better { level } else { levels[g] };
                sum_lx[g] = if better { new_lx } else { sum_lx[g] };
                sum_l2[g] = if better { new_l2 } else { sum_l2[g] };
                changes |= better;
            }
        }
        if !changes {
            break;
        }
    }
    let mut scale = [0.0; LANES];
    for g in 0..LANES {
        scale[g] = if sum_l2[g] > 0.0 {
            sum_lx[g] / sum_l2[g]
        } else {
            0.0
        };
    }
    for levels in levels.iter_mut() {
        for level in levels {
            *level += most;
        }
    }
    erase(&size, &mut scale, levels);
    scale
}

/// Which scales [`affine`] tries.
#[derive(Clone, Copy)]
pub(super) struct Steps {
    /// The highest level is taken for this much more than it is, then for `by`
    /// more each time, and `count` times after the first.
    pub from: f32,
    pub by: f32,
    pub count: i32,
    /// Compares by the distances and not by their squares.
    pub by_distance: bool,
    /// Takes care of steps that are so small that a level is out of reach of a
    /// 32-bit number. ggml does so with an importance matrix only.
    pub careful: bool,
}

/// Finds scales for values that become `scale * level - least`, with levels from
/// zero to `most`. Returns the scales, and `least` of each group, which is not
/// below zero.
#[inline(always)]
pub(super) fn affine<const N: usize>(
    x: &Groups<N>,
    weights: &Groups<N>,
    most: i32,
    steps: Steps,
    levels: &mut Levels<N>,
) -> (Lane, Lane) {
    let (mut low, mut high) = (x[0], x[0]);
    let mut sum_w = weights[0];
    let mut sum_x = [0.0; LANES];
    for g in 0..LANES {
        sum_x[g] = sum_w[g] * x[0][g];
    }
    for (x, w) in x.iter().zip(weights).skip(1) {
        for g in 0..LANES {
            low[g] = if x[g] < low[g] { x[g] } else { low[g] };
            high[g] = if x[g] > high[g] { x[g] } else { high[g] };
            sum_w[g] += w[g];
            sum_x[g] += w[g] * x[g];
        }
    }
    let mut flat = [false; LANES];
    let (mut inverse, mut scale) = ([0.0; LANES], [0.0; LANES]);
    let top = most as f32;
    for g in 0..LANES {
        low[g] = if low[g] > 0.0 { 0.0 } else { low[g] };
        flat[g] = high[g] <= low[g];
        inverse[g] = top / (high[g] - low[g]);
        scale[g] = 1.0 / inverse[g];
    }
    // How far the values are from what they become.
    let distance = |scale: &Lane, low: &Lane, levels: &Levels<N>| {
        let mut sum = [0.0; LANES];
        for ((x, w), levels) in x.iter().zip(weights).zip(levels) {
            for g in 0..LANES {
                let off = scale[g] * levels[g] as f32 + low[g] - x[g];
                let off = if steps.by_distance {
                    off.abs()
                } else {
                    off * off
                };
                sum[g] += w[g] * off;
            }
        }
        sum
    };
    for (x, levels) in x.iter().zip(levels.iter_mut()) {
        for g in 0..LANES {
            levels[g] = nearest(inverse[g] * (x[g] - low[g])).min(most).max(0);
        }
    }
    let mut least_distance = distance(&scale, &low, levels);
    for step in 0..=steps.count {
        let shifted = steps.from + steps.by * step as f32 + top;
        for g in 0..LANES {
            inverse[g] = shifted / (high[g] - low[g]);
        }
        let mut now = [[0; LANES]; N];
        let (mut sum_l, mut sum_l2, mut sum_xl) = ([0.0; LANES], [0.0; LANES], [0.0; LANES]);
        for ((x, w), now) in x.iter().zip(weights).zip(&mut now) {
            for g in 0..LANES {
                let at = inverse[g] * (x[g] - low[g]);
                let level = if steps.careful {
                    // Zero for what is not a number, too.
                    let within = if at < top { at } else { top };
                    nearest(if at > 0.0 { within } else { 0.0 })
                } else {
                    nearest(at).min(most).max(0)
                };
                let l = level as f32;
                sum_l[g] += w[g] * l;
                sum_l2[g] += w[g] * l * l;
                sum_xl[g] += w[g] * l * x[g];
                now[g] = level;
            }
        }
        // The best scale and offset for these levels.
        let (mut new_scale, mut new_low) = ([0.0; LANES], [0.0; LANES]);
        let mut better = [false; LANES];
        for g in 0..LANES {
            let d = sum_w[g] * sum_l2[g] - sum_l[g] * sum_l[g];
            better[g] = d > 0.0 && !flat[g];
            let fitted = (sum_w[g] * sum_xl[g] - sum_x[g] * sum_l[g]) / d;
            let offset = (sum_l2[g] * sum_x[g] - sum_l[g] * sum_xl[g]) / d;
            new_low[g] = if offset > 0.0 { 0.0 } else { offset };
            new_scale[g] = if offset > 0.0 {
                sum_xl[g] / sum_l2[g]
            } else {
                fitted
            };
        }
        let new_distance = distance(&new_scale, &new_low, &now);
        for g in 0..LANES {
            better[g] &= new_distance[g] < least_distance[g];
        }
        choose(&better, &new_distance, &mut least_distance);
        choose(&better, &new_scale, &mut scale);
        choose(&better, &new_low, &mut low);
        choose_levels(&better, &now, levels);
    }
    choose(&flat, &[0.0; LANES], &mut scale);
    choose_levels(&flat, &[[0; LANES]; N], levels);
    (scale, low.map(|low| -low))
}

/// Finds one scale for `x` with levels from zero to `most`. These are the scales
/// of the groups in a block, for one, which have nothing below zero.
///
/// Levels are bytes, and one below zero wraps around as it does in ggml. That
/// happens in IQ2_XXS, where one value of eight may keep its sign. The search
/// begins from afar then, and gets there all the same.
pub(super) fn positive(x: &[f32], weights: &[f32], most: i32, levels: &mut [u8]) -> f32 {
    let mut high = 0.0;
    for &x in x {
        high = if high > x { high } else { x };
    }
    if high < NOTHING {
        levels.fill(0);
        return 0.0;
    }
    let top = most as f32;
    let distance = |inverse: f32, level: fn(i32, i32) -> i32| {
        let scale = 1.0 / inverse;
        let mut sum = 0.0;
        for (&x, &w) in x.iter().zip(weights) {
            let off = x - scale * level(nearest(inverse * x), most) as f32;
            sum += w * off * off;
        }
        sum
    };
    let mut inverse = top / high;
    let mut least = distance(inverse, |level, _| level as u8 as i32);
    for step in (-4..0).chain(1..=4) {
        let beside = (0.1 * step as f32 + top) / high;
        let now = distance(beside, i32::min);
        if now < least {
            (least, inverse) = (now, beside);
        }
    }
    let (mut sum_lx, mut sum_l2) = (0.0, 0.0);
    for ((&x, &w), level) in x.iter().zip(weights).zip(levels.iter_mut()) {
        let now = nearest(inverse * x).min(most);
        let l = now as f32;
        sum_lx += w * x * l;
        sum_l2 += w * l * l;
        *level = now as u8;
    }
    // Then the best level for one after the other, see `by_turns`.
    for _ in 0..5 {
        let mut changes = false;
        for ((&x, &w), level) in x.iter().zip(weights).zip(levels.iter_mut()) {
            let l = f32::from(*level);
            let (lx, l2) = (sum_lx - w * x * l, sum_l2 - w * l * l);
            if !(lx > 0.0 && l2 > 0.0) {
                continue;
            }
            let now = nearest(x * l2 / lx).min(most);
            if now == i32::from(*level) {
                continue;
            }
            let l = now as f32;
            let (new_lx, new_l2) = (lx + w * x * l, l2 + w * l * l);
            if new_lx * new_lx * sum_l2 > sum_lx * sum_lx * new_l2 {
                (*level, sum_lx, sum_l2) = (now as u8, new_lx, new_l2);
                changes = true;
            }
        }
        if !changes {
            break;
        }
    }
    if sum_l2 > 0.0 { sum_lx / sum_l2 } else { 0.0 }
}
