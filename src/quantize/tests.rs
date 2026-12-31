//! Blocks and whole files against those of llama.cpp.
//!
//! The models here have the names of tensors that the rules ask for, and matrices
//! of two rows, or of one for each expert. `tests/golden/quantize.txt` has the
//! checksum of what llama.cpp's `llama-quantize` makes of each one with each mix. To
//! write it anew:
//!
//! ```sh
//! SMALLM_LLAMA_QUANTIZE=/path/to/llama-quantize \
//!     cargo test --lib quantize::tests::record -- --ignored
//! ```
//!
//! That has to be a program for x86. Those for ARM multiply and add in one step,
//! which rounds once in place of twice and gives other files now and then.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

use super::*;
use crate::checksum::Checksum;
use crate::gguf::testing::Builder;
use crate::model::plain::damaged_by;
use crate::testing::Rng;

/// Reads the file that `tools/reference/encode.c` writes.
struct Vectors {
    cols: usize,
    rows: Vec<f32>,
    importance: Vec<f32>,
    /// The format, whether it had the importance, and ggml's blocks.
    encoded: Vec<(TensorType, bool, Vec<u8>)>,
}

fn vectors(data: &[u8]) -> Vectors {
    let mut rest = data;
    let mut take = |len: usize| {
        let (taken, after) = rest.split_at(len.min(rest.len()));
        rest = after;
        taken
    };
    let number = |bytes: &[u8]| u32::from_le_bytes(bytes.try_into().unwrap()) as usize;
    let floats = |bytes: &[u8]| -> Vec<f32> {
        let bytes = bytes.chunks_exact(4);
        bytes
            .map(|raw| f32::from_le_bytes(raw.try_into().unwrap()))
            .collect()
    };
    let (count, cols) = (number(take(4)), number(take(4)));
    let rows = floats(take(4 * count * cols));
    let importance = floats(take(4 * cols));
    let mut encoded = Vec::new();
    loop {
        let id = take(4);
        if id.is_empty() {
            break;
        }
        let ty = TensorType::from_id(number(id) as u32).unwrap();
        let with = number(take(4)) == 1;
        let len = number(take(4));
        encoded.push((ty, with, take(len).to_vec()));
    }
    Vectors {
        cols,
        rows,
        importance,
        encoded,
    }
}

/// Every encoder writes the blocks that ggml does. `SMALLM_TEST_ENCODE` names a
/// longer file to check.
#[test]
fn blocks_are_those_of_ggml() {
    let vectors = match std::env::var("SMALLM_TEST_ENCODE") {
        Ok(path) => vectors(&std::fs::read(path).unwrap()),
        // Part of the test, which may run on another system than the one that built it.
        Err(_) => vectors(include_bytes!("../../tests/golden/encode.bin")),
    };
    let mut wrong = Vec::new();
    for (ty, with, expected) in &vectors.encoded {
        let encode = encoder(*ty).unwrap();
        let bytes = ty.row_bytes(vectors.cols).unwrap();
        let importance = with.then_some(vectors.importance.as_slice());
        let rows = vectors.rows.chunks_exact(vectors.cols);
        let differs = |(row, expected): (&[f32], &[u8])| {
            let mut found = vec![0xaa; bytes];
            encode(row, importance, &mut found);
            found != expected
        };
        let pairs = rows.zip(expected.chunks_exact(bytes));
        let off: Vec<usize> = pairs
            .enumerate()
            .filter_map(|(at, pair)| differs(pair).then_some(at))
            .collect();
        if !off.is_empty() {
            let with = if *with { "with" } else { "without" };
            let first = &off[..off.len().min(12)];
            let count = off.len();
            wrong.push(format!(
                "{} {with} importance: {count} rows, {first:?}",
                ty.name()
            ));
        }
    }
    assert_eq!(vectors.encoded.len(), 55);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A model for the rules: how many layers and heads it has, and which tensors.
struct Model {
    name: &'static str,
    architecture: &'static str,
    layers: u32,
    /// Heads of queries, and those of keys and values.
    heads: (u32, u32),
    experts: u32,
    /// How many weights a row has.
    cols: u64,
    /// The tensors of each layer. Those of experts have a matrix for each one, and
    /// vectors have a `|` in front.
    in_layers: &'static str,
    /// The first part of their names, and those that belong to no layer.
    prefix: &'static str,
    beside: &'static str,
}

const LLAMA: Model = Model {
    name: "llama",
    architecture: "llama",
    layers: 16,
    heads: (8, 8),
    experts: 0,
    cols: 256,
    in_layers: "|attn_norm attn_q attn_k attn_v attn_output |ffn_norm ffn_gate ffn_down ffn_up",
    prefix: "blk.",
    beside: "|rope_freqs token_embd |output_norm output single",
};

/// Models that get their types by different rules.
static MODELS: [Model; 9] = [
    LLAMA,
    // Heads share their values, and the table of tokens scores them too.
    Model {
        name: "shared-heads",
        layers: 8,
        heads: (8, 2),
        beside: "token_embd |output_norm",
        ..LLAMA
    },
    // As large as a model of 70 billion weights.
    Model {
        name: "large",
        layers: 80,
        heads: (8, 1),
        in_layers: "attn_v ffn_down",
        ..LLAMA
    },
    // Eight experts have rules of their own.
    Model {
        name: "eight-experts",
        layers: 8,
        heads: (8, 2),
        experts: 8,
        in_layers: "|attn_norm attn_q attn_k attn_v attn_output ffn_gate_inp ffn_gate_exps \
                    ffn_down_exps ffn_up_exps",
        ..LLAMA
    },
    Model {
        name: "five-experts",
        architecture: "qwen3moe",
        layers: 8,
        experts: 5,
        in_layers: "attn_q attn_k attn_v attn_output ffn_gate_inp ffn_gate_exps ffn_down_exps \
                    ffn_up_exps ffn_down_shexp",
        ..LLAMA
    },
    Model {
        name: "falcon",
        architecture: "falcon",
        heads: (8, 1),
        in_layers: "|attn_norm attn_qkv attn_output ffn_down ffn_up",
        ..LLAMA
    },
    // Rows that are no whole blocks of 256.
    Model {
        name: "narrow",
        layers: 8,
        cols: 96,
        ..LLAMA
    },
    // Layers that use the values of others, and tables for each layer.
    Model {
        name: "gemma",
        architecture: "gemma3n",
        layers: 9,
        heads: (8, 2),
        in_layers: "attn_q attn_k attn_v attn_output ffn_gate ffn_down ffn_up altup_router \
                    laurel_l inp_gate per_layer_post_norm",
        beside: "token_embd per_layer_token_embd per_layer_model_proj altup_proj |output_norm",
        ..LLAMA
    },
    Model {
        name: "encoders",
        architecture: "clip",
        layers: 4,
        in_layers: "attn_q attn_k attn_v attn_out |ln1 ffn_down ffn_up",
        prefix: "v.blk.",
        beside: "v.patch_embd v.position_embd |v.post_ln mm.1 mm.2 a.conv1d.1 a.position_embd",
        ..LLAMA
    },
];

impl Model {
    /// The names of all tensors that are not vectors, with the number of matrices
    /// in each one, and those of the vectors with zero.
    fn tensors(&self) -> Vec<(String, u64)> {
        let layers = (0..self.layers).flat_map(|layer| {
            let names = self.in_layers.split_whitespace();
            names.map(move |name| match name.strip_prefix('|') {
                Some(name) => (format!("|{}{layer}.{name}.weight", self.prefix), name),
                None => (format!("{}{layer}.{name}.weight", self.prefix), name),
            })
        });
        let beside = self.beside.split_whitespace();
        let all = layers.chain(beside.map(|name| (format!("{name}.weight"), name)));
        all.map(|(name, short)| match name.strip_prefix('|') {
            Some(name) => (name.to_string(), 0),
            None if short.ends_with("_exps") => (name, u64::from(self.experts)),
            None => (name, 1),
        })
        .collect()
    }

    /// The model in 32 bits.
    fn file(&self) -> Vec<u8> {
        let mut rng = Rng(1 + self.name.len() as u64 * 977);
        let mut file = Builder::new();
        file.string("general.architecture", self.architecture);
        file.string("general.name", self.name);
        let key = |name: &str| format!("{}.{name}", self.architecture);
        for (name, value) in [
            ("context_length", 512),
            ("embedding_length", self.cols as u32),
            ("block_count", self.layers),
            ("feed_forward_length", 512),
            ("attention.head_count", self.heads.0),
            ("attention.head_count_kv", self.heads.1),
        ] {
            file.u32(&key(name), value);
        }
        if self.experts > 0 {
            file.u32(&key("expert_count"), self.experts);
            file.u32(&key("expert_used_count"), 2);
        }
        if self.architecture == "gemma3n" {
            file.u32(&key("attention.sliding_window"), 64);
            file.u32(&key("attention.shared_kv_layers"), 4);
        }
        file.f32(&key("attention.layer_norm_epsilon"), 1e-5);
        file.f32(&key("attention.layer_norm_rms_epsilon"), 1e-5);
        // They move to the end, like those that say the type.
        file.u32("general.file_type", 0);
        file.string("general.license", "none");
        for (name, matrices) in self.tensors() {
            let dims = match matrices {
                0 => vec![self.cols],
                1 if name.contains("single") => vec![self.cols, 1],
                1 => vec![self.cols, 2],
                _ => vec![self.cols, 1, matrices],
            };
            // Most weights are small, and some columns have larger ones.
            let count = dims.iter().product::<u64>();
            let weight = |at: u64| {
                let near_zero = rng.range(-1.0, 1.0) * rng.range(-1.0, 1.0);
                near_zero * (1.0 + (at % self.cols % 7) as f32) / 8.0
            };
            let weights: Vec<f32> = (0..count).map(weight).collect();
            file.tensor_f32(&name, &dims, &weights);
        }
        file.build()
    }

    /// The same in three files, as `llama-gguf-split` cuts it. If the first one is
    /// `bare`, it only has the metadata.
    fn parts(&self, bare: bool) -> Vec<Vec<u8>> {
        let whole = Gguf::from_bytes(self.file()).unwrap();
        let tensors = whole.tensors();
        let each = tensors.len().div_ceil(if bare { 2 } else { 3 });
        let mut own: Vec<&[TensorInfo]> = tensors.chunks(each).collect();
        if bare {
            own.insert(0, &[]);
        }
        let write = |(number, own): (usize, &&[TensorInfo])| {
            let mut header = Header::new();
            for (key, value) in whole.entries().filter(|_| number == 0) {
                header.set(key, value);
            }
            header.set("split.no", Value::U16(number as u16));
            header.set("split.count", Value::U16(3));
            header.set("split.tensors.count", Value::I32(tensors.len() as i32));
            for tensor in *own {
                header.add(&tensor.name, &tensor.dims, tensor.type_id, tensor.size);
            }
            let mut file = header.bytes();
            for tensor in *own {
                file.extend(&whole.mapping().as_slice()[tensor.offset..][..tensor.size]);
                file.resize(file.len() + header.zeros_after(tensor.size), 0);
            }
            file
        };
        own.iter().enumerate().map(write).collect()
    }

    /// An importance matrix for it. The tables of tokens are not in it, since
    /// nothing is multiplied with them, and no token has chosen the last expert.
    fn importance(&self) -> Vec<u8> {
        let mut rng = Rng(5);
        let mut file = Builder::new();
        file.string("general.type", "imatrix");
        file.strings("imatrix.datasets", &[b"/home/someone/text.txt"]);
        file.u32("imatrix.chunk_count", 7);
        file.u32("imatrix.chunk_size", 512);
        for (name, matrices) in self.tensors() {
            if matrices == 0 || name.contains("token_embd") {
                continue;
            }
            let sum = |_| rng.range(0.0, 3.0) * rng.range(0.0, 40.0);
            let sums: Vec<f32> = (0..self.cols * matrices).map(sum).collect();
            let unused = |matrix| matrices > 1 && matrix + 1 == matrices;
            let count = |matrix| if unused(matrix) { 0.0 } else { 7.0 };
            let counts: Vec<f32> = (0..matrices).map(count).collect();
            file.tensor_f32(&format!("{name}.in_sum2"), &[self.cols, matrices], &sums);
            file.tensor_f32(&format!("{name}.counts"), &[1, matrices], &counts);
        }
        file.build()
    }
}

/// An option: what `llama-quantize` is told, and the same for the plan.
type Way = (&'static str, fn(&mut Options));

/// Options that are tried with one model and one mix.
const WAYS: [Way; 9] = [
    ("--pure", |options| options.pure = true),
    ("--leave-output-tensor", |options| {
        options.keep_output = true
    }),
    ("--output-tensor-type q8_0", |options| {
        options.output = Some(TensorType::Q8_0);
    }),
    ("--token-embedding-type f16", |options| {
        options.tokens = Some(TensorType::F16);
    }),
    (
        "--tensor-type blk\\.1[0-9]\\.ffn=q6_k --tensor-type (attn_[qk]|ffn_up)=iq4_xs",
        |options| {
            options.named = vec![
                (pattern("blk\\.1[0-9]\\.ffn"), TensorType::Q6K),
                (pattern("(attn_[qk]|ffn_up)"), TensorType::Iq4Xs),
            ];
        },
    ),
    ("--tensor-type token_embd=q8_0", |options| {
        options.named = vec![(pattern("token_embd"), TensorType::Q8_0)];
    }),
    ("--prune-layers 3,12", |options| {
        options.without = vec![3, 12]
    }),
    (
        "--override-kv general.name=str:other --override-kv llama.new=float:0.1 \
         --override-kv llama.context_length=int:1024 --override-kv llama.is=bool:true",
        |options| {
            options.metadata = [
                ("general.name", Setting::Text("other".to_string())),
                ("llama.new", Setting::Float(0.1)),
                ("llama.context_length", Setting::Int(1024)),
                ("llama.is", Setting::Bool(true)),
            ]
            .map(|(key, setting)| (key.to_string(), setting))
            .into();
        },
    ),
    ("--exclude-weights ffn_", |options| {
        let importance = options.importance.take();
        let without = importance.and_then(|all| all.only(|name| !name.contains("ffn_")));
        options.importance = without;
    }),
];

fn pattern(source: &str) -> NamePattern {
    NamePattern::new(source).unwrap()
}

/// Checksums by what was done, which are in the file of golden results.
fn golden() -> Vec<(String, String)> {
    let text = include_str!("../../tests/golden/quantize.txt");
    let lines = text.lines().filter(|line| !line.starts_with('#'));
    let pair = |line: &str| {
        line.rsplit_once(' ')
            .map(|(what, sum)| (what.into(), sum.into()))
    };
    lines.filter_map(pair).collect()
}

/// A folder for the files of a test, which is empty.
fn folder(name: &str) -> PathBuf {
    let folder = std::env::temp_dir().join(format!("smallm-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

fn checksum(file: &[u8]) -> String {
    let mut sum = Checksum::default();
    sum.add(file);
    format!("{:016x}", sum.value())
}

/// What takes the place of a checksum where a mix needs an importance matrix.
const NEEDS_ONE: &str = "needs-imatrix";

/// The same where llama.cpp fails for a reason of its own: it has no other type for
/// rows that are no whole blocks of Q1_0, and it stops at the encoders of images,
/// which have no count of heads.
const FAILS: &str = "fails";

/// Everything that is tried: the model, whether it has an importance matrix, the
/// mix, and an option.
fn tries() -> Vec<(&'static Model, bool, Mix, Option<&'static Way>)> {
    let mixes = MODELS.iter().flat_map(|model| {
        let both = [false, true].into_iter();
        both.flat_map(move |with| Mix::all().map(move |mix| (model, with, mix, None)))
    });
    let ways = WAYS
        .iter()
        .map(|way| (&MODELS[0], true, Mix::Q4KM, Some(way)));
    mixes.chain(ways).collect()
}

fn name_of(model: &Model, with: bool, mix: Mix, way: Option<&Way>) -> String {
    let with = if with { "with" } else { "without" };
    let option = way.map_or(String::new(), |way| format!(" {}", way.0));
    format!("{} {with} {}{option}", model.name, mix.name())
}

/// The files are those of `llama-quantize`, to the last byte.
#[test]
fn files_are_those_of_llama_quantize() {
    let folder = folder("quantized");
    let pool = ThreadPool::new(2);
    let golden = golden();
    let mut wrong = Vec::new();
    for model in &MODELS {
        let file = Gguf::from_bytes(model.file()).unwrap();
        let path = folder.join("imatrix.gguf");
        std::fs::write(&path, model.importance()).unwrap();
        for (_, with, mix, way) in tries().into_iter().filter(|it| std::ptr::eq(it.0, model)) {
            let mut options = Options::new(mix);
            options.importance = with.then(|| Importance::read(&path).unwrap());
            if let Some((_, set)) = way {
                set(&mut options);
            }
            let plan = Plan::new(&file, &options).unwrap();
            let mut new = Vec::new();
            let sum = match plan.write_to(&mut new, &pool, &mut |_| {}) {
                Ok(()) => {
                    assert_eq!(new.len() as u64, plan.file_size());
                    checksum(&new)
                }
                Err(_) if plan.lacks_importance().is_some() => NEEDS_ONE.to_string(),
                Err(error) => error.to_string(),
            };
            let name = name_of(model, with, mix, way);
            let expected = golden.iter().find(|(what, _)| *what == name);
            let is_right = match expected {
                // These work here, and the file can be read.
                Some((_, expected)) if expected == FAILS => Gguf::from_bytes(new).is_ok(),
                Some((_, expected)) => *expected == sum,
                None => false,
            };
            if !is_right {
                wrong.push(format!("{name}: {sum}"));
            }
        }
    }
    std::fs::remove_dir_all(&folder).unwrap();
    let whole = golden
        .iter()
        .filter(|(what, _)| !what.contains(" in parts"));
    assert_eq!(whole.count(), tries().len());
    assert!(
        wrong.is_empty(),
        "{} differ:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// What a model in several files is told, and whether the first of them has no tensors.
const IN_PARTS: [(&str, bool); 3] = [
    ("--keep-split", false),
    ("--keep-split", true),
    ("--keep-split --prune-layers 3,12", false),
];

/// What `golden` calls the new file with the number `number` of these.
fn name_of_part((option, bare): (&str, bool), number: usize) -> String {
    let first = if bare { "bare" } else { "full" };
    format!("llama in parts, the first {first}, {option}: {number}")
}

/// The files of a model in parts, in `folder`. Returns the first one.
fn write_parts(folder: &Path, bare: bool) -> PathBuf {
    for (index, part) in LLAMA.parts(bare).iter().enumerate() {
        std::fs::write(
            folder.join(format!("old-{:05}-of-00003.gguf", index + 1)),
            part,
        )
        .unwrap();
    }
    folder.join("old-00001-of-00003.gguf")
}

/// A model in several files becomes as many again, if that is asked for.
#[test]
fn parts_are_those_of_llama_quantize() {
    let folder = folder("quantized-parts");
    let pool = ThreadPool::new(2);
    let golden = golden();
    for way in IN_PARTS {
        let file = Gguf::open(write_parts(&folder, way.1)).unwrap();
        let mut options = Options::new(Mix::Q4KM);
        options.keep_parts = true;
        if way.0.contains("prune") {
            options.without = vec![3, 12];
        }
        let plan = Plan::new(&file, &options).unwrap();
        let size = plan.write(&folder.join("new.gguf"), &pool, &mut |_| {});
        assert_eq!(size.unwrap(), plan.file_size());
        for number in 1..=3 {
            let path = folder.join(format!("new-{number:05}-of-00003.gguf"));
            let sum = checksum(&std::fs::read(path).unwrap());
            let name = name_of_part(way, number);
            assert!(
                golden.contains(&(name.clone(), sum.clone())),
                "{name} {sum}"
            );
        }
        // They are a whole again, and the same as one file but for the order.
        let new = Gguf::open(folder.join("new-00002-of-00003.gguf")).unwrap();
        options.keep_parts = false;
        let one = Plan::new(&file, &options).unwrap();
        assert_eq!(new.tensors().len(), one.changes().len());
        for change in one.changes() {
            assert_eq!(new.tensor(&change.name).unwrap().type_id, change.to);
        }
    }
    std::fs::remove_dir_all(&folder).unwrap();
}

/// Models of one's own are quantized too, also where nothing here can run them.
#[test]
fn a_model_of_an_unknown_kind_gets_small() {
    let model = Model {
        architecture: "a-kind-of-ones-own",
        ..LLAMA
    };
    let file = Gguf::from_bytes(model.file()).unwrap();
    let options = Options::new(Mix::Q4KM);
    let plan = Plan::new(&file, &options).unwrap();
    let mut new = Vec::new();
    let (mut most, pool) = (0.0f32, ThreadPool::new(2));
    let done = &mut |change: &Change| most = most.max(change.error);
    plan.write_to(&mut new, &pool, done).unwrap();
    assert!(most > 0.01 && most < 0.1, "{most}");
    let new = Gguf::from_bytes(new).unwrap();
    let ty = |name: &str| new.tensor(name).unwrap().ty.unwrap();
    assert_eq!(ty("blk.7.attn_q.weight"), TensorType::Q4K);
    assert_eq!(ty("output.weight"), TensorType::Q6K);
    assert_eq!(ty("output_norm.weight"), TensorType::F32);
}

/// A server packs what its clients send. A file that is damaged is refused, or packed as
/// what it says it is, and an importance matrix as well. Nothing panics.
#[test]
fn damaged_files_do_no_harm() {
    let model = &Model { layers: 2, ..LLAMA };
    let pool = ThreadPool::new(1);
    let pack = |file: &Gguf, mix: Mix, importance: Option<Importance>| {
        let mut options = Options::new(mix);
        options.importance = importance;
        if let Ok(plan) = Plan::new(file, &options) {
            let _ = plan.write_to(&mut std::io::sink(), &pool, &mut |_| {});
        }
    };
    let whole = Gguf::from_bytes(model.file()).unwrap();
    damaged_by(&model.file(), &|bytes| {
        if let Ok(file) = Gguf::from_bytes(bytes) {
            pack(&file, Mix::Q4KM, None);
        }
    });
    let path = folder("damaged-importance").join("imatrix.gguf");
    damaged_by(&model.importance(), &|bytes| {
        std::fs::write(&path, bytes).unwrap();
        if let Ok(importance) = Importance::read(&path) {
            pack(&whole, Mix::Iq3Xs, Some(importance));
        }
    });
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

/// Writes `tests/golden/quantize.txt` with the program that `SMALLM_LLAMA_QUANTIZE`
/// names, as the text above says.
#[test]
#[ignore = "needs llama-quantize"]
fn record() {
    let program = std::env::var("SMALLM_LLAMA_QUANTIZE").expect("where is llama-quantize?");
    let folder = folder("record");
    let mut text = "# Checksums (XXH64) of the files that llama.cpp's llama-quantize writes from the \
                    models of\n# src/quantize/tests.rs, with and without an importance matrix. That \
                    file says how they are made.\n"
        .to_string();
    for model in &MODELS {
        std::fs::write(folder.join(model.name), model.file()).unwrap();
        std::fs::write(folder.join("imatrix.gguf"), model.importance()).unwrap();
        for (_, with, mix, way) in tries().into_iter().filter(|it| std::ptr::eq(it.0, model)) {
            let mut command = Command::new(&program);
            command.current_dir(&folder);
            if with {
                command.args(["--imatrix", "imatrix.gguf"]);
            }
            if let Some((options, _)) = way {
                command.args(options.split_whitespace());
            }
            command.args([model.name, "new.gguf", mix.name(), "2"]);
            let output = command.output().unwrap();
            let said = String::from_utf8_lossy(&output.stderr);
            let sum = match output.status.success() {
                true => checksum(&std::fs::read(folder.join("new.gguf")).unwrap()),
                false if said.contains("requires an imatrix") => NEEDS_ONE.to_string(),
                false => FAILS.to_string(),
            };
            let name = name_of(model, with, mix, way);
            if sum == FAILS {
                let why = said
                    .lines()
                    .find(|line| line.contains("fail") || line.contains("ASSERT"));
                println!("{name}: {why:?}");
            }
            writeln!(text, "{name} {sum}").unwrap();
            let _ = std::fs::remove_file(folder.join("new.gguf"));
        }
    }
    for way in IN_PARTS {
        write_parts(&folder, way.1);
        let mut command = Command::new(&program);
        command.current_dir(&folder).args(way.0.split_whitespace());
        command.args(["old-00001-of-00003.gguf", "new.gguf", "Q4_K_M", "2"]);
        assert!(command.output().unwrap().status.success());
        for number in 1..=3 {
            let path = folder.join(format!("new-{number:05}-of-00003.gguf"));
            let sum = checksum(&std::fs::read(path).unwrap());
            writeln!(text, "{} {sum}", name_of_part(way, number)).unwrap();
        }
    }
    std::fs::remove_dir_all(&folder).unwrap();
    let own = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/quantize.txt");
    std::fs::write(own, text).unwrap();
}
