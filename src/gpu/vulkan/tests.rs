//! Tests of the Vulkan backend on the machine's GPU.

use super::*;
use crate::gpu::pack::{Format, pack_row};
use crate::gpu::program::{Dispatch, Push};
use crate::tensor::TensorType;
use crate::tensor::f16::{f16_to_f32, f32_to_f16};
use crate::tensor::quant::{DecodedRow, dequantize_row};
use crate::testing::{Rng, random_weights};

/// The device to test on, from `SMALLM_TEST_GPU`.
fn device() -> Option<Vulkan> {
    let numbers = std::env::var("SMALLM_TEST_GPU").ok()?;
    let index = numbers.split(',').next()?.parse().ok()?;
    Some(Vulkan::open(index).expect("the test device"))
}

#[test]
#[ignore = "shows the devices"]
fn list() {
    for device in devices() {
        println!("{device:?}");
    }
}

/// NVIDIA's driver may crash where several threads make the first pipelines of a
/// process at once.
#[test]
#[ignore = "needs a GPU"]
fn the_first_pipeline_is_made_alone() {
    let Some(mut vulkan) = device() else { return };
    let norms = [36, 164, 165].map(|flags| (Kernel::Norm, [0, flags, 1, 0, 0, 0, 0]));
    vulkan.start_making(norms.to_vec(), 2).unwrap();
    assert_eq!(vulkan.pipelines.len(), 1);
    assert!(vulkan.take_made(true));
    assert_eq!(vulkan.pipelines.len(), 3);
}

/// Writes floats to new memory, with room for a whole number of groups.
fn floats(vulkan: &mut Vulkan, values: &[f32]) -> Span {
    let mut bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes.resize(bytes.len().next_multiple_of(128), 0);
    let span = vulkan.allocate(bytes.len() as u64, Place::Device).unwrap();
    vulkan.write(&span, &bytes).unwrap();
    span
}

/// Reads floats back.
fn read(vulkan: &mut Vulkan, span: &Span, count: usize) -> Vec<f32> {
    let seen = vulkan
        .allocate(4 * count as u64, Place::Readback)
        .unwrap()
        .slice(0, 4 * count as u64);
    let mut program = Program::new();
    program.copy(span.slice(0, seen.bytes), seen);
    vulkan.run(&program).unwrap();
    // SAFETY: the memory is mapped, and the device is done with it.
    let values = unsafe { std::slice::from_raw_parts(vulkan.mapped(&seen).cast(), count) };
    values.to_vec()
}

#[test]
#[ignore = "needs a GPU"]
fn matvec_multiplies_every_format() {
    let Some(mut vulkan) = device() else { return };
    let mut rng = Rng(9);
    for ty in (0..64).filter_map(TensorType::from_id) {
        let (rows, cols) = (21, 512);
        let row_bytes = ty.row_bytes(cols).unwrap();
        let format = Format::of(ty);
        let quads = format.row_quads(cols);
        let (mut weights, mut packed) = (Vec::new(), vec![0u32; 4 * quads * rows]);
        let mut decoded = DecodedRow::default();
        for out in packed.chunks_exact_mut(4 * quads) {
            let row = random_weights(&mut rng, ty, cols, 1.0);
            assert_eq!(row.len(), row_bytes);
            pack_row(format, ty, cols, (&row, 1.0), &mut decoded, out);
            let mut values = vec![0.0; cols];
            dequantize_row(ty, &row, &mut values);
            weights.push(values);
        }
        let bytes: Vec<u8> = packed.iter().flat_map(|word| word.to_le_bytes()).collect();
        let padded = vulkan
            .allocate(bytes.len() as u64 + 16 * 8 * quads as u64, Place::Device)
            .unwrap();
        vulkan.write(&padded, &bytes).unwrap();
        for vectors in [1, 2, 5, 8] {
            let x = rng.floats(cols * vectors, -2.0, 2.0);
            let x_span = floats(&mut vulkan, &x);
            let y = floats(&mut vulkan, &vec![1.0; rows * vectors]);
            let mut program = Program::new();
            let per_group = 8 / vectors.next_power_of_two();
            let constants = [
                vulkan.subgroup(),
                format as u32,
                per_group.max(1) as u32,
                vectors as u32,
                0,
                2,
                1,
            ];
            program.dispatch(Dispatch {
                kernel: Kernel::MatVec,
                constants,
                push: Push::new()
                    .span(&padded)
                    .span(&x_span)
                    .span(&x_span)
                    .span(&x_span)
                    .span(&y)
                    .span(&x_span)
                    .span(&x_span)
                    .span(&x_span)
                    .span(&x_span)
                    .f32(0.0)
                    .f32(0.0)
                    .f32(0.0)
                    .f32(0.0)
                    .u32(rows)
                    .u32(cols / 32)
                    .u32(quads)
                    .u32(cols / 4)
                    .u32(rows)
                    .f32(0.5)
                    .f32(0.0)
                    .u32(0)
                    .u32(0)
                    .u32(1),
                groups: Groups([rows.div_ceil(per_group.max(1)) as u32, 1, 1]),
                reads: vec![x_span],
                writes: vec![y],
            });
            vulkan.run(&program).unwrap();
            let got = read(&mut vulkan, &y, rows * vectors);
            for v in 0..vectors {
                for (row, weights) in weights.iter().enumerate() {
                    let x = &x[v * cols..(v + 1) * cols];
                    let products = weights.iter().zip(x);
                    let exact: f64 = products.map(|(w, x)| *w as f64 * *x as f64).sum();
                    let exact = 1.0 + 0.5 * exact;
                    let size: f64 = weights.iter().map(|w| w.abs() as f64).sum();
                    let error = (got[v * rows + row] as f64 - exact).abs();
                    assert!(
                        error < 1e-5 * (1.0 + size),
                        "{ty:?}, {vectors} vectors, row {row}: {} and not {exact}",
                        got[v * rows + row]
                    );
                }
            }
        }
        println!("{ty:?} as {format:?}");
    }
}

/// How fast matrices stream past vectors.
#[test]
#[ignore = "a measurement"]
fn matvec_speed() {
    let Some(mut vulkan) = device() else { return };
    let number = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(default)
    };
    let (rows, cols) = (number("ROWS", 8192), number("COLS", 2048));
    let format = number("FORMAT", 4);
    let (per_group, vectors) = (number("PER", 8), number("VECTORS", 1));
    let local = number("LOCAL", vulkan.subgroup() as usize);
    let groups = cols / 32;
    // Quads per row, as the shader reads them.
    let row_quads = [
        Format::F32,
        Format::F16,
        Format::Q4_0,
        Format::Q8_0,
        Format::Q4K,
        Format::Q6K,
        Format::Q5K,
        Format::Q3K,
        Format::Q2K,
        Format::Q4_1,
        Format::Q5_0,
        Format::Q5_1,
        Format::Bf16,
        Format::Wide,
        Format::Mxfp4,
    ][format]
        .row_quads(cols);
    let bytes = (rows * row_quads * 16) as u64;
    let matrices = (number("MB", 800) as u64 * 1_000_000 / bytes).max(1) as usize;
    let weights = vulkan
        .allocate(bytes * matrices as u64 + (1 << 20), Place::Device)
        .unwrap();
    let mut state = 1u64;
    let noise: Vec<u8> = (0..(16usize << 20))
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            // Bytes whose pairs are small half floats.
            (state >> 56) as u8 & 0x3F
        })
        .collect();
    for start in (0..weights.bytes).step_by(noise.len()) {
        let len = (noise.len() as u64).min(weights.bytes - start);
        vulkan
            .write(&weights.slice(start, len), &noise[..len as usize])
            .unwrap();
    }
    vulkan.end_writes();
    let x = vulkan
        .allocate((4 * cols * vectors) as u64, Place::Device)
        .unwrap();
    let ones: Vec<u8> = (0..cols * vectors)
        .flat_map(|i| (i as f32 * 0.001 - 1.0).to_le_bytes())
        .collect();
    vulkan.write(&x, &ones).unwrap();
    let y = vulkan
        .allocate((4 * rows * vectors * matrices) as u64, Place::Device)
        .unwrap();
    let mut program = Program::new();
    let mut constants = [0; CONSTANTS];
    constants[0] = local as u32;
    constants[1] = format as u32;
    constants[2] = per_group as u32;
    constants[3] = vectors as u32;
    constants[4] = number("INPUT", 0) as u32;
    constants[6] = local as u32 / vulkan.subgroup();
    for index in 0..matrices {
        let w = weights.slice(index as u64 * bytes, bytes);
        let out = y.floats(index * rows * vectors, rows * vectors);
        program.dispatch(Dispatch {
            kernel: Kernel::MatVec,
            constants,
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
                .u32(groups)
                .u32(row_quads)
                .u32(cols / 4)
                .u32(rows)
                .f32(1.0)
                .f32(0.0),
            groups: Groups([rows.div_ceil(per_group) as u32, 1, 1]),
            reads: vec![x],
            writes: match std::env::var("CHAIN") {
                Ok(_) => vec![x, out],
                Err(_) => vec![out],
            },
        });
    }
    let compiled = vulkan.compile(&program).unwrap();
    let mut best = f64::INFINITY;
    // A card that was idle takes a while to reach its clocks.
    let begin = Instant::now();
    while begin.elapsed().as_secs_f64() < 1.5 {
        let start = Instant::now();
        vulkan.submit(compiled).unwrap();
        vulkan.wait().unwrap();
        best = best.min(start.elapsed().as_nanos() as f64);
    }
    println!(
        "{matrices} matrices of {rows} x {cols}, {:.1} MB each: {:.3} ms, {:.1} GB/s, {:.1} us each",
        bytes as f64 / 1e6,
        best / 1e6,
        (bytes * matrices as u64) as f64 / best,
        best / 1e3 / matrices as f64,
    );
    vulkan.discard(compiled);
}

/// Large numbers that cancel out leave the small ones nearly as they are, where the
/// sums are whole floats.
#[test]
#[ignore = "needs a GPU"]
fn whole_sums_keep_small_numbers() {
    let Some(mut vulkan) = device() else { return };
    if !vulkan.multiplies_matrices() {
        return;
    }
    let mut rng = Rng(11);
    let (rows, cols, vectors) = (90, 512, 150);
    // Numbers that half floats have.
    let mut some = |count: usize, most: f32| -> Vec<f32> {
        let numbers = rng.floats(count, -most, most);
        numbers.iter().map(|v| (v * 64.0).round() / 64.0).collect()
    };
    let (mut weights, mut x) = (some(rows * cols, 1.0), some(cols * vectors, 2.0));
    let mut bias = some(rows, 1.0);
    for (row, bias) in weights.chunks_exact_mut(cols).zip(&mut bias) {
        // The third of these is what the bias takes back.
        row[300] = row[7];
        *bias -= 1000.0 * row[100];
    }
    for row in x.chunks_exact_mut(cols) {
        (row[7], row[300], row[100]) = (400.0, -400.0, 1000.0);
    }
    let format = Format::of(TensorType::F32);
    let quads = format.row_quads(cols);
    let mut packed = vec![0u32; 4 * quads * rows];
    let mut decoded = DecodedRow::default();
    for (row, out) in weights
        .chunks_exact(cols)
        .zip(packed.chunks_exact_mut(4 * quads))
    {
        let row: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        pack_row(
            format,
            TensorType::F32,
            cols,
            (&row, 1.0),
            &mut decoded,
            out,
        );
    }
    let bytes: Vec<u8> = packed.iter().flat_map(|word| word.to_le_bytes()).collect();
    let matrix = vulkan.allocate(bytes.len() as u64, Place::Device).unwrap();
    vulkan.write(&matrix, &bytes).unwrap();
    let bias_span = floats(&mut vulkan, &bias);

    // Rows of half floats in tiles, see `tiles.glsl`.
    let tile_at = |row: usize, column: usize, width: usize| {
        row / 16 * 16 * width + column / 16 * 256 + row % 16 * 16 + column % 16
    };
    let (padded, padded_vectors) = (rows.next_multiple_of(32), vectors.next_multiple_of(16));
    let mut tiles = vec![0u8; 2 * cols * padded_vectors];
    for (at, value) in x.iter().enumerate() {
        let at = 2 * tile_at(at / cols, at % cols, cols);
        tiles[at..at + 2].copy_from_slice(&f32_to_f16(*value).to_le_bytes());
    }
    let x_span = vulkan.allocate(tiles.len() as u64, Place::Device).unwrap();
    vulkan.write(&x_span, &tiles).unwrap();
    let y = floats(&mut vulkan, &vec![0.0; padded * padded_vectors / 2]);

    // The largest error of sums in half floats, and in whole ones.
    let mut errors = [0.0f64; 2];
    for (error, whole) in errors.iter_mut().zip([false, true]) {
        let kind = if whole { 2 } else { 0 };
        let mut program = Program::new();
        program.dispatch(Dispatch {
            kernel: Kernel::MatMul,
            constants: [2 * vulkan.subgroup(), format as u32, 64, 128, kind, 4, 4],
            push: Push::new()
                .span(&matrix)
                .span(&x_span)
                .span(&y)
                .u32(rows)
                .u32(cols / 32)
                .u32(quads)
                .u32(vectors)
                .u32(cols)
                .u32(padded)
                .u32(cols / 32)
                .u32(0)
                .span(&bias_span)
                .u32(1)
                .u32(0),
            groups: Groups([rows.div_ceil(64) as u32, vectors.div_ceil(128) as u32, 1]),
            reads: vec![x_span],
            writes: vec![y],
        });
        vulkan.run(&program).unwrap();
        let words = read(&mut vulkan, &y, padded * padded_vectors / 2);
        let halves: Vec<u16> = words
            .iter()
            .flat_map(|word| [word.to_bits() as u16, (word.to_bits() >> 16) as u16])
            .collect();
        for (vector, x) in x.chunks_exact(cols).enumerate() {
            for (row, weights) in weights.chunks_exact(cols).enumerate() {
                let products = weights.iter().zip(x).map(|(w, x)| *w as f64 * *x as f64);
                // Sums in halves leave the bias to another shader.
                let bias = if whole { bias[row] as f64 } else { 0.0 };
                // Results are stored 16 times smaller.
                let got = 16.0 * f16_to_f32(halves[tile_at(vector, row, padded)]) as f64;
                *error = error.max((got - products.sum::<f64>() - bias).abs());
            }
        }
    }
    println!("off by {errors:.3?} at most, in halves and in whole floats");
    // Matrix units may drop what is less than a 4,096th of the largest product.
    assert!(errors[1] < 1000.0 / 4096.0, "{errors:?}");
}

/// How fast matrices are multiplied by a batch.
#[test]
#[ignore = "a measurement"]
fn matmul_speed() {
    let Some(mut vulkan) = device() else { return };
    let number = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(default)
    };
    let (rows, cols, batch) = (
        number("ROWS", 8192),
        number("COLS", 2048),
        number("BATCH", 512),
    );
    let format = [
        Format::F32,
        Format::F16,
        Format::Q4_0,
        Format::Q8_0,
        Format::Q4K,
        Format::Q6K,
        Format::Mxfp4,
    ][number("FORMAT", 4)];
    let (tile, across) = (number("TILE", 128), number("ACROSS", 128));
    let ranges = number("RANGES", 1);
    let (part_rows, part_vectors) = (number("PM", 4), number("PN", 4));
    let quads = format.row_quads(cols);
    let weights = vulkan
        .allocate((rows * quads * 16) as u64 + (1 << 20), Place::Device)
        .unwrap();
    let mut state = 1u64;
    let noise: Vec<u8> = (0..(16usize << 20))
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 56) as u8 & 0x3F
        })
        .collect();
    for start in (0..weights.bytes).step_by(noise.len()) {
        let len = (noise.len() as u64).min(weights.bytes - start);
        vulkan
            .write(&weights.slice(start, len), &noise[..len as usize])
            .unwrap();
    }
    let x = floats(&mut vulkan, &vec![0.01; cols * batch]);
    let y = vulkan
        .allocate(
            (4 * ranges * rows.next_multiple_of(32) * batch.next_multiple_of(32)) as u64,
            Place::Device,
        )
        .unwrap();
    let mut program = Program::new();
    let mut constants = [0; CONSTANTS];
    let subgroups = (tile / 16 / part_rows) * (across / 16 / part_vectors);
    constants[0] = vulkan.subgroup() * subgroups as u32;
    constants[1] = format as u32;
    constants[2] = tile as u32;
    constants[3] = across as u32;
    // 2 is for sums in whole floats.
    constants[4] = number("KIND", 0) as u32;
    constants[5] = part_rows as u32;
    constants[6] = part_vectors as u32;
    let repeats = number("REPEATS", 8);
    for _ in 0..repeats {
        program.dispatch(Dispatch {
            kernel: Kernel::MatMul,
            constants,
            push: Push::new()
                .span(&weights)
                .span(&x)
                .span(&y)
                .u32(rows)
                .u32(cols / 32)
                .u32(quads)
                .u32(batch)
                .u32(cols)
                .u32(rows)
                .u32((cols / 32).div_ceil(ranges))
                .u32(rows.next_multiple_of(32) * batch.next_multiple_of(32))
                .span(&x)
                .u32(0)
                .u32(0),
            groups: Groups([
                rows.div_ceil(tile) as u32,
                batch.div_ceil(across) as u32,
                ranges as u32,
            ]),
            reads: vec![x],
            writes: vec![y],
        });
    }
    let compiled = vulkan.compile(&program).unwrap();
    let mut best = f64::INFINITY;
    // A card that was idle takes a while to reach its clocks.
    let begin = Instant::now();
    while begin.elapsed().as_secs_f64() < 1.5 {
        let start = Instant::now();
        vulkan.submit(compiled).unwrap();
        vulkan.wait().unwrap();
        best = best.min(start.elapsed().as_nanos() as f64);
    }
    let products = (rows * cols * batch * repeats) as f64;
    println!(
        "{format:?} {rows} x {cols} by {batch}, tiles of {tile} x {across}, parts {part_rows} x {part_vectors}: {:.1} us, {:.2} TMAC/s",
        best / 1e3 / repeats as f64,
        products / best / 1e3,
    );
}

/// How long the scans of recurrent blocks take for many rows of one
/// conversation: `KERNEL` is `mamba` (Mamba 2's, as Granite 4.0 H 1B has it),
/// `mamba1` (Mamba 1's, as Mamba 370M has it) or `delta` (a gated delta net,
/// as Qwen3.5 0.8B has it). The numbers are what the work is.
#[test]
#[ignore = "a measurement"]
fn scan_speed() {
    let Some(mut vulkan) = device() else { return };
    let number = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(default)
    };
    let rows = number("ROWS", 512);
    let kernel = std::env::var("KERNEL").unwrap_or_default();
    let (delta, mamba1) = (kernel == "delta", kernel == "mamba1");
    // Mamba 1's channels are heads of one channel each.
    let (heads, width, state) = match (delta, mamba1) {
        (true, _) => (number("HEADS", 16), number("WIDTH", 128), 0),
        (_, true) => (number("HEADS", 2048), 1, number("STATE", 16)),
        _ => (
            number("HEADS", 48),
            number("WIDTH", 64),
            number("STATE", 128),
        ),
    };
    let chunk = number("CHUNK", 16) as u32;
    let mut rng = Rng(5);
    let inner = heads * width;
    let channels = match (delta, mamba1) {
        (true, _) => 3 * inner,
        (_, true) => inner,
        _ => inner + 2 * state,
    };
    let signal = floats(&mut vulkan, &rng.floats(rows * channels, -1.0, 1.0));
    // The gates, or Mamba 1's time steps and its B and C.
    let gate_width = if mamba1 { inner.max(2 * state) } else { 64 };
    let gates = floats(&mut vulkan, &rng.floats(rows * gate_width, -1.0, 1.0));
    let per_head = floats(&mut vulkan, &rng.floats(heads, -1.0, -0.1));
    let rates = match mamba1 {
        true => floats(&mut vulkan, &rng.floats(inner * state, -1.0, -0.1)),
        false => per_head,
    };
    let floats_of_state = match delta {
        true => heads * width * width,
        false => inner * state,
    };
    let states = floats(&mut vulkan, &vec![0.0; floats_of_state]);
    let y = floats(&mut vulkan, &vec![0.0; rows * inner]);
    // One conversation, all of whose rows are in the batch.
    let parts = vulkan.allocate(24 * rows as u64, Place::Upload).unwrap();
    for row in 0..rows {
        let mut entry = Vec::with_capacity(24);
        entry.extend_from_slice(&states.address.to_le_bytes());
        for value in [0, rows as u32, row as u32, 0] {
            entry.extend_from_slice(&value.to_le_bytes());
        }
        // SAFETY: the memory is mapped and has room for every row.
        unsafe {
            let to = vulkan.mapped(&parts).add(24 * row);
            std::ptr::copy_nonoverlapping(entry.as_ptr(), to, 24);
        }
    }
    let mut constants = [0; CONSTANTS];
    constants[0] = chunk;
    let (kernel, push, groups) = match delta {
        true => {
            constants[1] = width as u32;
            let push = Push::new()
                .span(&signal)
                .span(&gates)
                .span(&gates)
                .span(&per_head)
                .span(&per_head)
                .span(&y)
                .span(&parts)
                .u32(channels)
                .u32(inner)
                .u32(2 * inner)
                .u32(64)
                .u32(heads)
                .u32(heads)
                .u32(0)
                .f32(1e-6);
            let groups = Groups([(heads * width.div_ceil(32)) as u32, 1, 1]);
            (Kernel::DeltaMany, push, groups)
        }
        false => {
            constants[1] = state as u32;
            constants[2] = width as u32;
            constants[4] = 1;
            constants[5] = number("SPLIT", if mamba1 { 4 } else { 16 }) as u32;
            constants[6] = number("OWN", if mamba1 { 1 } else { 2 }) as u32;
            let per_group = 128 / constants[5] * constants[6];
            // Mamba 2's time steps and B and C are where its projection and
            // its signal have them, Mamba 1's in a buffer of their own.
            let (bc, layout) = match mamba1 {
                true => (gates, [0, inner, 0, 2 * state, 0, state, 0]),
                false => (
                    signal,
                    [channels, 64, 0, channels, inner, inner + state, state],
                ),
            };
            constants[3] = if mamba1 { 4 } else { 0 };
            let push = Push::new()
                .span(&signal)
                .span(&gates)
                .span(&per_head)
                .span(&bc)
                .span(&rates)
                .span(&per_head)
                .span(&y)
                .span(&parts)
                .u32(channels)
                .u32(layout[1])
                .u32(layout[2])
                .u32(layout[3])
                .u32(layout[4])
                .u32(layout[5])
                .u32(layout[6])
                .u32(inner)
                .u32(heads)
                .u32(0);
            let groups = Groups([(inner as u32).div_ceil(per_group), 1, 1]);
            (Kernel::ScanMany, push, groups)
        }
    };
    let mut program = Program::new();
    let repeats = number("REPEATS", 8);
    for _ in 0..repeats {
        program.dispatch(Dispatch {
            kernel,
            constants,
            push: push.clone(),
            groups,
            reads: vec![signal, gates, states],
            writes: vec![y, states],
        });
    }
    let compiled = vulkan.compile(&program).unwrap();
    let mut best = f64::INFINITY;
    let begin = Instant::now();
    while begin.elapsed().as_secs_f64() < 1.5 {
        let start = Instant::now();
        vulkan.submit(compiled).unwrap();
        vulkan.wait().unwrap();
        best = best.min(start.elapsed().as_nanos() as f64);
    }
    println!(
        "{kernel:?}, {heads} heads of {width}, {rows} rows, chunks of {chunk}: {:.1} us",
        best / 1e3 / repeats as f64,
    );
}

/// Speculative tokens and conversations that run together give what single
/// tokens do, to the last bit.
#[test]
#[ignore = "needs a GPU"]
fn rows_do_not_depend_on_how_many_there_are() {
    let Some(mut vulkan) = device() else { return };
    let mut rng = Rng(11);
    let types = [
        TensorType::F32,
        TensorType::F16,
        TensorType::Q4_0,
        TensorType::Q4K,
        TensorType::Q5K,
        TensorType::Q6K,
        TensorType::Q8_0,
        TensorType::Q3K,
        TensorType::Q2K,
        TensorType::Q4_1,
        TensorType::Q5_0,
        TensorType::Q5_1,
        TensorType::Iq4Xs,
        TensorType::Mxfp4,
    ];
    for ty in types {
        let (rows, cols) = (64, 1024);
        let format = Format::of(ty);
        let quads = format.row_quads(cols);
        let mut packed = vec![0u32; 4 * quads * rows];
        let mut decoded = DecodedRow::default();
        for out in packed.chunks_exact_mut(4 * quads) {
            let row = random_weights(&mut rng, ty, cols, 1.0);
            pack_row(format, ty, cols, (&row, 1.0), &mut decoded, out);
        }
        let bytes: Vec<u8> = packed.iter().flat_map(|word| word.to_le_bytes()).collect();
        let padded = vulkan
            .allocate(bytes.len() as u64 + 16 * 8 * quads as u64, Place::Device)
            .unwrap();
        vulkan.write(&padded, &bytes).unwrap();
        let x = floats(&mut vulkan, &rng.floats(cols * 8, -2.0, 2.0));
        let up = floats(&mut vulkan, &rng.floats(cols * 8, -2.0, 2.0));
        let scales = floats(&mut vulkan, &rng.floats(8, 0.5, 2.0));
        let next = floats(&mut vulkan, &rng.floats(rows, 0.5, 2.0));
        // Plain inputs, and gated ones that are scaled.
        for input in [0, 2 | 4 | 8] {
            for output in [0, 2 | 8] {
                let mut results = Vec::new();
                for at_once in [1, 2, 3, 4, 5, 7, 8] {
                    let y = floats(&mut vulkan, &vec![1.0; rows * 8]);
                    let gained = floats(&mut vulkan, &vec![1.0; rows * 8]);
                    let mut program = Program::new();
                    for first in (0..8).step_by(at_once) {
                        let vectors = at_once.min(8 - first);
                        let per_group = if vectors <= 4 { 4 } else { 2 };
                        let part =
                            |span: &Span, width: usize| span.floats(first * width, vectors * width);
                        program.dispatch(Dispatch {
                            kernel: Kernel::MatVec,
                            constants: [
                                vulkan.subgroup(),
                                format as u32,
                                per_group,
                                vectors as u32,
                                input,
                                output,
                                1,
                            ],
                            push: Push::new()
                                .span(&padded)
                                .span(&part(&x, cols))
                                .span(&part(&up, cols))
                                .span(&part(&scales, 1))
                                .span(&part(&y, rows))
                                .span(&x)
                                .span(&part(&gained, rows))
                                .span(&next)
                                .span(&x)
                                .f32(0.0)
                                .f32(0.0)
                                .f32(0.0)
                                .f32(0.0)
                                .u32(rows)
                                .u32(cols / 32)
                                .u32(quads)
                                .u32(cols / 4)
                                .u32(rows)
                                .f32(0.5)
                                .f32(0.0)
                                .u32(0)
                                .u32(0)
                                .u32(1),
                            groups: Groups([rows.div_ceil(per_group as usize) as u32, 1, 1]),
                            reads: vec![x],
                            writes: vec![part(&y, rows)],
                        });
                    }
                    vulkan.run(&program).unwrap();
                    results.push((at_once, read(&mut vulkan, &y, rows * 8)));
                }
                let (_, one) = &results[0];
                for (at_once, several) in &results[1..] {
                    let differ = one.iter().zip(several).filter(|(a, b)| a != b).count();
                    if differ > 0 {
                        println!(
                            "{ty:?}, input {input}, output {output}: {differ} of {} differ with {at_once} at once",
                            one.len()
                        );
                    }
                }
            }
        }
    }
}

/// The shaders are checked in compiled. This sees whether they were compiled
/// again after they were changed.
/// The most likely tokens of rows of logits, against a sort on the CPU, in
/// the passes that `model/device/record.rs` makes: rows shorter and longer
/// than a workgroup's part, ties that the lower token wins, a NaN, and
/// tokens that are never candidates.
#[test]
#[ignore = "needs a GPU"]
fn top_finds_the_most_likely_tokens() {
    let Some(mut vulkan) = device() else { return };
    const PART: usize = 2048;
    const TOP: usize = 128;
    const NONE: u32 = u32::MAX;
    let mut rng = Rng(5);
    let cases = [
        (100, 1, 0..0),
        (2048, 2, 0..0),
        (2049, 3, 2040..2049),
        (49_152, 1, 0..0),
        (151_936, 2, 151_000..151_936),
    ];
    for (n_vocab, rows, masked) in cases {
        let mut logits = rng.floats(rows * n_vocab, -8.0, 8.0);
        for row in logits.chunks_exact_mut(n_vocab) {
            row[n_vocab / 2] = 20.0;
            row[n_vocab / 3] = 20.0;
            row[1] = row[n_vocab - 1];
            row[7] = f32::NAN;
        }
        let span = floats(&mut vulkan, &logits);
        let first = n_vocab.div_ceil(PART) * TOP;
        let lists = [
            vulkan
                .allocate(8 * (rows * first) as u64, Place::Device)
                .unwrap(),
            vulkan
                .allocate(
                    8 * (rows * first.div_ceil(PART) * TOP) as u64,
                    Place::Device,
                )
                .unwrap(),
        ];
        let mut program = Program::new();
        let (mut from, mut values, mut pass) = (span, n_vocab, 0);
        loop {
            let parts = values.div_ceil(PART);
            let kept = parts * TOP;
            let to = lists[pass % 2].slice(0, 8 * (rows * kept) as u64);
            program.dispatch(Dispatch {
                kernel: Kernel::Top,
                constants: [0, u32::from(pass > 0), 0, 0, 0, 0, 0],
                push: Push::new()
                    .span(&from)
                    .span(&from)
                    .span(&to)
                    .u32(values)
                    .u32(values)
                    .u32(kept)
                    .u32(masked.start)
                    .u32(masked.end),
                groups: Groups([parts as u32, rows as u32, 1]),
                reads: vec![from],
                writes: vec![to],
            });
            (from, values, pass) = (to, kept, pass + 1);
            if parts == 1 {
                break;
            }
        }
        vulkan.run(&program).unwrap();
        let got = read(&mut vulkan, &from, 2 * rows * TOP);
        for (row, (logits, got)) in logits
            .chunks_exact(n_vocab)
            .zip(got.chunks_exact(2 * TOP))
            .enumerate()
        {
            let mut expected: Vec<(u32, f32)> = logits
                .iter()
                .enumerate()
                .map(
                    |(token, &logit)| match masked.contains(&token) || logit.is_nan() {
                        true => (token as u32, f32::NEG_INFINITY),
                        false => (token as u32, logit),
                    },
                )
                .collect();
            expected.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            expected.resize(TOP.max(expected.len()), (NONE, f32::NEG_INFINITY));
            let got: Vec<(u32, f32)> = got
                .chunks_exact(2)
                .map(|pair| (pair[0].to_bits(), pair[1]))
                .collect();
            assert_eq!(got, expected[..TOP], "{n_vocab} tokens, row {row}");
        }
    }
}

/// A shader declares what it needs of a device. `Vulkan::open` has to switch that on, or
/// the driver may do as it likes. Most drivers do not say anything then.
///
/// With Vulkan's memory model, barriers and atomics for the whole device are a part that is
/// switched on by itself. No shader needs them.
#[test]
fn shaders_need_what_is_switched_on() {
    // Shaders at all, subgroups with sums, addresses of memory, Vulkan's memory model.
    const ALL: [u32; 5] = [1, 61, 63, 5347, 5345];
    // Half floats, bytes, 16-bit memory, sums over parts of a subgroup, matrices.
    const WITH_MATRIX_UNITS: [u32; 5] = [9, 39, 4433, 67, 6022];
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/vulkan/spirv");
    let mut shaders = 0;
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|end| end != "bin") {
            continue;
        }
        shaders += 1;
        let name = path.file_stem().unwrap().to_str().unwrap();
        // Programs only have these where the device has matrix units.
        let tiles = ["matmul", "attend_many", "delta_many"].contains(&name);
        let words = words(&std::fs::read(&path).unwrap());
        // The constants that are 1, which is the number of that scope.
        let mut ones = Vec::new();
        // After five words each instruction begins with its length and its number.
        let mut at = 5;
        while at < words.len() {
            let instruction = &words[at..][..(words[at] >> 16) as usize];
            at += instruction.len();
            let scopes = match instruction[0] & 0xffff {
                // OpCapability.
                17 => {
                    let needs = instruction[1];
                    assert!(
                        ALL.contains(&needs) || (tiles && WITH_MATRIX_UNITS.contains(&needs)),
                        "{name} needs capability {needs}"
                    );
                    continue;
                }
                // OpConstant.
                43 => {
                    if instruction[3] == 1 {
                        ones.push(instruction[2]);
                    }
                    continue;
                }
                // OpControlBarrier has one for who waits and one for what is seen then,
                // OpMemoryBarrier the latter.
                224 => 1..3,
                225 => 1..2,
                // OpAtomicStore, and the others, which return something.
                228 => 2..3,
                227 | 229..=242 => 4..5,
                _ => continue,
            };
            assert!(
                !instruction[scopes].iter().any(|scope| ones.contains(scope)),
                "{name} names the whole device"
            );
        }
    }
    assert!(shaders > 30, "{shaders} shaders");
}

#[test]
fn shaders_are_those_of_the_sources() {
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/vulkan");
    let mut files: Vec<_> = std::fs::read_dir(folder.join("shaders"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    files.sort();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for file in files {
        for byte in std::fs::read(file).unwrap() {
            // Line ends do not count, since a checkout may change them.
            if byte != b'\r' {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
    }
    let compiled = std::fs::read_to_string(folder.join("spirv/sources")).unwrap();
    assert_eq!(
        compiled.trim(),
        format!("{hash:016x}"),
        "run tools/shaders.py"
    );
}
