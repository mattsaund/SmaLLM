//! Shaders whose every digit is decided by their source.
//!
//! The compiler of a shader may fuse a product with a sum, and add numbers in
//! another order than the source does. Both move the last digits of a result.
//! That is fine for a compiler that runs once. NVIDIA's driver compiles a
//! shader again while a program runs: it watches how the shader does, makes a
//! second version in the background, and goes back and forth between the two.
//! Driver 620.85 did so on an RTX 4070, and others report the same of versions
//! from 591 on. A step then has other last digits for the same numbers, now and
//! then or in bad minutes in every second answer. The rounding of a small cache
//! makes such a difference larger, so a question could get another answer than
//! it got before.
//!
//! SPIR-V has a mark for a calculation that has to be done as it is written.
//! Here every calculation of a shader gets it. The compiler may not fuse a
//! product with a sum by itself then, which makes a loop that adds up products
//! longer. Prompts of Mamba 2 models were 2 to 4 percent slower that way. So
//! the shaders say `fma` wherever it counts, and are as fast as without marks.
//!
//! The marks are made while a shader is loaded and not when it is compiled for
//! the repository. So the shaders stay small, and other drivers, which compile
//! a shader once, keep their freedom. Some of their GPUs have no fused
//! multiply-add, and would have to imitate the one that a marked `fma` asks
//! for.

use std::ops::RangeInclusive;

/// Words before the first instruction.
const HEADER: usize = 5;
/// `OpExtInst`: a function of GLSL's own, whose number follows.
const EXTENDED: u32 = 12;
/// The number of `fma` there.
const FMA: u32 = 50;
/// The declarations of types. Marks have to come before the first of them.
const TYPES: RangeInclusive<u32> = 19..=39;
/// `OpDecorate`, which marks a result.
const DECORATE: u32 = 71;
/// `NoContraction`: neither fused with another calculation nor reordered.
const NO_CONTRACTION: u32 = 42;

/// Whether an instruction calculates with floating-point numbers: a negation,
/// a sum, a difference, a product, a quotient, a remainder, or a product of
/// vectors and matrices.
fn calculates(op: u32) -> bool {
    matches!(op, 127 | 129 | 131 | 133 | 136 | 140..=148)
}

/// Marks every calculation of a shader, whose SPIR-V words are given.
pub fn mark(shader: &[u32]) -> Vec<u32> {
    let mut marks = Vec::new();
    let mut types = shader.len();
    let mut at = HEADER;
    while at < shader.len() {
        // The first word of an instruction has its length and its number. The
        // type of a result and its name come next.
        let (length, op) = ((shader[at] >> 16) as usize, shader[at] & 0xFFFF);
        if TYPES.contains(&op) {
            types = types.min(at);
        }
        if calculates(op) || op == EXTENDED && shader[at + 4] == FMA {
            marks.extend([(3 << 16) | DECORATE, shader[at + 2], NO_CONTRACTION]);
        }
        at += length.max(1);
    }
    [&shader[..types], &marks, &shader[types..]].concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The instructions of a shader, each with its words.
    fn instructions(shader: &[u32]) -> Vec<&[u32]> {
        let mut rest = &shader[HEADER..];
        let mut found = Vec::new();
        while let Some(first) = rest.first() {
            let (instruction, after) = rest.split_at((first >> 16) as usize);
            found.push(instruction);
            rest = after;
        }
        found
    }

    #[test]
    fn every_calculation_is_marked_once() {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/vulkan/spirv");
        let (mut shaders, mut all) = (0, 0);
        for file in std::fs::read_dir(folder).unwrap() {
            let path = file.unwrap().path();
            if path.extension().is_none_or(|extension| extension != "bin") {
                continue;
            }
            let shader = super::super::words(&std::fs::read(&path).unwrap());
            let marked = mark(&shader);
            let is_mark = |i: &[u32]| i[0] & 0xFFFF == DECORATE && i[2] == NO_CONTRACTION;
            // Nothing else changes, and nothing was marked before.
            assert!(!instructions(&shader).into_iter().any(is_mark), "{path:?}");
            assert_eq!(marked[..HEADER], shader[..HEADER], "{path:?}");
            let rest = instructions(&marked).into_iter().filter(|i| !is_mark(i));
            assert!(rest.eq(instructions(&shader)), "{path:?}");
            // The marks are those of the calculations, all before the types.
            let found = instructions(&marked);
            let first = found.iter().position(|i| TYPES.contains(&(i[0] & 0xFFFF)));
            let (before, after) = found.split_at(first.unwrap());
            assert!(!after.iter().any(|i| is_mark(i)), "{path:?}");
            let marks = before.iter().filter(|i| is_mark(i)).map(|i| i[1]);
            let results = after.iter().filter(|i| {
                let op = i[0] & 0xFFFF;
                calculates(op) || op == EXTENDED && i[4] == FMA
            });
            let marks: Vec<u32> = marks.collect();
            assert!(results.map(|i| i[2]).eq(marks.iter().copied()), "{path:?}");
            shaders += 1;
            all += marks.len();
        }
        assert!(shaders > 20 && all > 1000, "{shaders} shaders, {all} marks");
    }
}
