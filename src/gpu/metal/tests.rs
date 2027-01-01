//! Tests of the Metal backend, on machines that have it.

use super::*;

#[test]
fn every_shader_compiles() {
    let Ok(mut metal) = Metal::open(0) else {
        return;
    };
    let heads = |flags: u32| [0, 64, 64, flags, 64, 4, 0];
    let mut kernels = vec![
        (Kernel::Embed, [0, 4, 1, 0, 0, 0, 0]),
        (Kernel::Reduce, [0, 1, 0, 0, 0, 0, 0]),
        (Kernel::Norm, [0, 1 | 2 | 4 | 32 | 128, 1, 0, 0, 0, 0]),
        (Kernel::Norm, [0, 4 | 8 | 16 | 32, 0, 0, 0, 0, 0]),
        (Kernel::Gate, [0, 0, 1, 0, 1, 0, 0]),
        (Kernel::Gate, [0, 3, 1, 1, 0, 0, 0]),
        (Kernel::Bias, [0; CONSTANTS]),
        (Kernel::Bias, [0, 1, 0, 0, 0, 0, 0]),
        (Kernel::Bias, [0, 0, 1, 0, 0, 0, 0]),
        (Kernel::Bias, [0, 0, 2, 0, 0, 0, 0]),
        (Kernel::Cache, heads(0)),
        (Kernel::Query, heads(0)),
        (Kernel::Attend, heads(2)),
        (Kernel::AttendMany, heads(32768 | 65536)),
        (Kernel::Sort, [0; CONSTANTS]),
        (Kernel::Gather, [0, 1, 0, 0, 0, 0, 0]),
        (
            Kernel::Mix,
            [0, 1 | 2 | 4 | 8 | 16 | 32 | 64, 0, 0, 0, 0, 0],
        ),
        (Kernel::Mix, [0; CONSTANTS]),
        // Convolutions and recurrent blocks, with the shapes of real models.
        (Kernel::Conv, [0, 3, 1, 12, 3, 1 | 2, 0]),
        (Kernel::Conv, [0, 4, 2, 13, 1, 1 | 4, 64]),
        (Kernel::LowRank, [0, 1, 2, 0, 0, 0, 0]),
        (Kernel::Scan, [32, 128, 64, 1 | 2, 1, 0, 0]),
        (Kernel::Scan, [32, 16, 1, 4, 1, 0, 0]),
        (Kernel::ScanMany, [8, 128, 64, 1, 1, 8, 2]),
        (Kernel::ScanMany, [32, 16, 1, 1 | 2 | 4, 1, 4, 1]),
        (Kernel::Delta, [32, 128, 4, 1, 1, 0, 0]),
        (Kernel::Delta, [32, 128, 4, 1, 0, 1, 0]),
        (Kernel::DeltaMany, [28, 128, 4, 1, 0, 0, 0]),
        (Kernel::DeltaMany, [14, 256, 4, 1, 1, 1, 0]),
        (Kernel::Gated, [0, 1, 1, 0, 1 | 2, 0, 0]),
        (Kernel::Gated, [0, 2, 1, 1, 0, 0, 0]),
    ];
    for gating in 0..4 {
        kernels.push((Kernel::Choose, [32, gating, 1 | 2 | 4, 0, 0, 0, 0]));
    }
    for format in 0..15 {
        kernels.push((Kernel::MatVec, [32, format, 4, 1, 0, 2, 1]));
        kernels.push((Kernel::MatVec, [32, format, 2, 8, 2 | 4 | 8, 2 | 8, 1]));
        kernels.push((Kernel::MatMul, [32, format, 64, 256, 0, 4, 8]));
        // The products of experts.
        kernels.push((Kernel::MatVec, [32, format, 2, 1, 8, 1 | 16 | 64, 1]));
        kernels.push((Kernel::MatVec, [32, format, 2, 1, 2 | 4, 16 | 32, 1]));
        kernels.push((Kernel::MatMul, [32, format, 64, 16, 1, 4, 1]));
    }
    let mut problems = Vec::new();
    for (kernel, constants) in kernels {
        if let Err(error) = metal.pipeline(kernel, &constants) {
            problems.push(format!("{kernel:?} {constants:?}: {error}"));
        }
    }
    problems.dedup();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// Bytes of a row of `cols` weights of a format that the measurements take.
fn bytes_of_row(format: usize, cols: usize) -> usize {
    match format {
        4 => cols / 256 * 144,
        5 => cols / 256 * 210,
        2 => cols / 32 * 18,
        3 => cols / 32 * 34,
        13 => cols / 32 * 48,
        14 => cols / 32 * 17,
        1 => cols * 2,
        _ => cols * 4,
    }
}

fn number(name: &str, default: usize) -> usize {
    let text = std::env::var(name).ok();
    text.and_then(|text| text.parse().ok()).unwrap_or(default)
}

/// How fast a kernel runs, at its best.
fn best_time(metal: &mut Metal, program: &Program) -> f64 {
    let compiled = metal.compile(program).unwrap();
    let mut best = f64::INFINITY;
    let begin = Instant::now();
    while begin.elapsed().as_secs_f64() < 1.5 {
        let start = Instant::now();
        metal.submit(compiled).unwrap();
        metal.wait().unwrap();
        best = best.min(start.elapsed().as_secs_f64());
    }
    best
}

/// Memory with noise whose half floats are small numbers.
fn noise(metal: &mut Metal, bytes: usize) -> Span {
    let span = metal.allocate(bytes as u64, Place::Device).unwrap();
    let mut state = 1u64;
    let bytes: Vec<u8> = (0..bytes)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 56) as u8 & 0x37
        })
        .collect();
    metal.write(&span, &bytes).unwrap();
    span
}

#[test]
#[ignore = "a measurement"]
fn matmul_speed() {
    let Ok(mut metal) = Metal::open(0) else {
        return;
    };
    let (rows, cols) = (number("ROWS", 8192), number("COLS", 2048));
    let (batch, format) = (number("BATCH", 512), number("FORMAT", 4));
    let across = number("ACROSS", 256);
    let row_bytes = bytes_of_row(format, cols);
    let weights = noise(&mut metal, rows * row_bytes);
    let x = noise(&mut metal, 2 * cols * batch);
    let y = metal
        .allocate((2 * rows * batch) as u64, Place::Device)
        .unwrap();
    let mut program = Program::new();
    let repeats = number("REPEATS", 2);
    for _ in 0..repeats {
        program.dispatch(super::super::program::Dispatch {
            kernel: Kernel::MatMul,
            constants: [32, format as u32, 64, across as u32, 0, 4, 8],
            push: Push::new()
                .span(&weights)
                .span(&x)
                .span(&y)
                .u32(rows)
                .u32(cols / 32)
                .u32(row_bytes)
                .u32(batch)
                .u32(cols)
                .u32(rows)
                .u32(cols / 32)
                .u32(0)
                .span(&x)
                .u32(0)
                .u32(0),
            groups: Groups([rows.div_ceil(64) as u32, batch.div_ceil(across) as u32, 1]),
            reads: vec![x],
            writes: vec![y],
        });
    }
    let best = best_time(&mut metal, &program);
    let products = (rows * cols * batch * repeats) as f64;
    println!(
        "{:.2} ms, {:.3} TMAC/s",
        best * 1e3 / repeats as f64,
        products / best / 1e12
    );
}

#[test]
#[ignore = "a measurement"]
fn matvec_speed() {
    let Ok(mut metal) = Metal::open(0) else {
        return;
    };
    let (rows, cols) = (number("ROWS", 8192), number("COLS", 2048));
    let (vectors, format) = (number("VECTORS", 1), number("FORMAT", 4));
    let per_group = number("PER", 4);
    let row_bytes = bytes_of_row(format, cols);
    let matrices = number("MATRICES", 20);
    let weights = noise(&mut metal, rows * row_bytes * matrices);
    let x = noise(&mut metal, 4 * cols * vectors);
    let y = metal
        .allocate((4 * rows * vectors * matrices) as u64, Place::Device)
        .unwrap();
    let mut program = Program::new();
    for index in 0..matrices {
        let w = weights.slice((index * rows * row_bytes) as u64, (rows * row_bytes) as u64);
        let out = y.floats(index * rows * vectors, rows * vectors);
        program.dispatch(super::super::program::Dispatch {
            kernel: Kernel::MatVec,
            constants: [32, format as u32, per_group as u32, vectors as u32, 0, 0, 1],
            push: Push::new()
                .span(&w)
                .span(&x)
                .span(&x)
                .span(&x)
                .span(&out)
                .span(&x)
                .span(&x)
                .span(&x)
                .span(&x)
                .f32(0.0)
                .f32(0.0)
                .f32(0.0)
                .f32(0.0)
                .u32(rows)
                .u32(cols / 32)
                .u32(row_bytes)
                .u32(cols / 4)
                .u32(rows)
                .f32(1.0)
                .f32(0.0)
                .u32(0)
                .u32(0)
                .u32(0),
            groups: Groups([rows.div_ceil(per_group) as u32, 1, 1]),
            reads: vec![x],
            writes: vec![out],
        });
    }
    let best = best_time(&mut metal, &program);
    let bytes = (rows * row_bytes * matrices) as f64;
    let products = (rows * cols * vectors * matrices) as f64;
    println!(
        "{:.3} ms each, {:.1} GB/s, {:.3} TMAC/s",
        best * 1e3 / matrices as f64,
        bytes / best / 1e9,
        products / best / 1e12
    );
}
