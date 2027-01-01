//! How the kernels of convolutions go over pictures, on the CPU and on a GPU alike.
//!
//! A picture is lines of places. That of a sound has a line for each step of time, and the
//! bands of its spectrogram are the places.

use std::ops::Range;

/// How a convolution walks: its step, the zeros before the first column and
/// before the first line, and the columns and lines it makes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Walk {
    pub stride: usize,
    pub before: (usize, usize),
    pub out: (usize, usize),
}

impl Walk {
    /// The walk of PyTorch's `Conv2d` for a kernel of `size` by `size` over
    /// `width` by `height` places with `pad` zeros on every side.
    pub fn padded((width, height): (usize, usize), size: usize, stride: usize, pad: usize) -> Walk {
        let out = |side: usize| (side + 2 * pad - size) / stride + 1;
        Walk {
            stride,
            before: (pad, pad),
            out: (out(width), out(height)),
        }
    }

    /// Over `n` rows of time, a row for each. The first tap reads the row
    /// `before` rows back, and what lies past either end is zeros.
    pub fn over_time(n: usize, before: usize) -> Walk {
        Walk {
            stride: 1,
            before: (before, 0),
            out: (n, 1),
        }
    }
}

/// One of several convolutions, each of which reads what the one before it made.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Step {
    pub walk: Walk,
    /// The lines of its kernel, and those of the picture that it reads.
    pub taps: usize,
    pub lines: usize,
}

/// `count` convolutions of 3 by 3 places that go over every other one, as most encoders of
/// sounds begin. There is a line of zeros around each picture. The first one has these
/// `sides`.
pub(crate) fn halvings(mut sides: (usize, usize), count: usize) -> Vec<Step> {
    let step = |_| {
        let (walk, lines) = (Walk::padded(sides, 3, 2, 1), sides.1);
        sides = walk.out;
        Step {
            walk,
            taps: 3,
            lines,
        }
    };
    (0..count).map(step).collect()
}

/// What each of `steps` has to do for the lines `made` of what the last one makes: the lines
/// that it reads, and its walk over those alone.
pub(crate) fn for_lines(steps: &[Step], mut made: Range<usize>) -> Vec<(Range<usize>, Walk)> {
    let mut parts = Vec::with_capacity(steps.len());
    for &Step { walk, taps, lines } in steps.iter().rev() {
        let (stride, before) = (walk.stride, walk.before.1);
        let first = (made.start * stride).saturating_sub(before);
        let end = ((made.end - 1) * stride + taps).saturating_sub(before);
        let walk = Walk {
            before: (walk.before.0, before + first - made.start * stride),
            out: (walk.out.0, made.len()),
            ..walk
        };
        made = first..end.min(lines);
        parts.push((made.clone(), walk));
    }
    parts.reverse();
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halvings_read_what_lies_around_every_other_place() {
        let steps = halvings((5, 11), 2);
        assert_eq!((steps[0].walk.out, steps[1].walk.out), ((3, 6), (2, 3)));
        assert_eq!((steps[0].lines, steps[1].lines), (11, 6));
        // The last line needs the last two of six, and those the last four of eleven.
        let parts = for_lines(&steps, 2..3);
        let (read, walk) = &parts[1];
        assert_eq!(
            (read.clone(), walk.before, walk.out),
            (3..6, (1, 0), (2, 1))
        );
        let (read, walk) = &parts[0];
        assert_eq!(
            (read.clone(), walk.before, walk.out),
            (5..11, (1, 0), (3, 3))
        );
        // The first one has the line of zeros before it.
        let parts = for_lines(&steps, 0..1);
        assert_eq!((parts[1].0.clone(), parts[1].1.before), (0..2, (1, 1)));
        assert_eq!((parts[0].0.clone(), parts[0].1.before), (0..4, (1, 1)));
    }
}
