//! The encoders that llama.cpp's LLaVA graph runs (`mlp`, `mlp_norm`, `ldp`,
//! `ldpv2`, `adapter`): LLaVA 1.5 and 1.6, BakLLaVA, Yi-VL, moondream2,
//! MobileVLM and MobileVLM V2, Granite Vision, GLM-Edge and others built the
//! same way.
//!
//! The image is padded to a square with LLaVA's gray and resized to the
//! encoder's size. Files that list resolutions (LLaVA 1.6, Granite Vision)
//! fit an image larger than that into the one that keeps most of it, read
//! each tile of it, and read the whole image stretched to a square after
//! them, with nothing between.
//!
//! A CLIP or SigLIP encoder makes a row of each patch. CLIP's class row goes
//! first, as CLIP was trained, each row takes the learned position of its
//! place, and the patches' rows are kept. llama.cpp puts the class row after
//! the patches instead, so its patches take their neighbors' positions and
//! it keeps the class row in place of the first patch. SmaLLM reads the
//! image as the model learned it. The blocks run up to the deepest of the
//! layers that Granite Vision puts side by side, or all of those of CLIP's
//! files, from which llama.cpp's converter left out CLIP's last layer (the
//! layer LLaVA reads is its second to last). llama.cpp runs one block fewer
//! there, and so reads the layer before.
//!
//! The projector maps each row into the language model's embeddings: a GELU
//! network (LLaVA), the same with layer norms (Yi-VL), or MobileVLM V2's,
//! which then averages squares of 2 by 2 rows and adds a depthwise
//! convolution of 3 by 3 of them. GLM-Edge's runs every block, pads with
//! black, merges squares of 2 by 2 rows with a convolution and maps them
//! through a SwiGLU network, between two embeddings of its own.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, read_row};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Piece, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, Norm, hash_bytes};

/// The gray an image is padded with, LLaVA's mean color.
const GRAY: [u8; 3] = [122, 116, 104];

/// The projectors after the encoder.
enum Projection {
    /// `mm.0`, GELU, `mm.2`.
    Mlp { up: Linear, down: Linear },
    /// `mm.0`, a layer norm, GELU, `mm.3` and a layer norm (Yi-VL).
    MlpNorm {
        up: Linear,
        first: Norm,
        down: Linear,
        second: Norm,
    },
    /// MobileVLM V2's: `mlp.0`, GELU, `mlp.2`, squares of 2 by 2 rows
    /// averaged, and a depthwise convolution of 3 by 3 of those added to
    /// them. The kernels are nine floats a channel, line by line.
    Ldpv2 {
        up: Linear,
        down: Linear,
        kernels: Vec<f32>,
        bias: Vec<f32>,
    },
    /// GLM-Edge's adapter, boxed for its size.
    GlmEdge(Box<Adapter>),
    /// MobileVLM's (`ldp`): a GELU network, then two blocks of MobileNet,
    /// the second of stride two, boxed for their size.
    Ldp(Box<Ldp>),
}

/// MobileVLM's projector after its GELU network.
struct Ldp {
    up: Linear,
    down: Linear,
    blocks: [MobileBlock; 2],
}

/// A block of MobileNet over the grid of rows: a depthwise convolution of
/// 3 by 3, a layer norm of each place's channels, hardswish, a squeeze and
/// excitation of the channels, a map of 1 by 1 and a layer norm.
struct MobileBlock {
    /// Nine weights a channel, line by line.
    depthwise: Vec<f32>,
    first_norm: Norm,
    squeeze: Linear,
    excite: Linear,
    map: Linear,
    second_norm: Norm,
}

/// GLM-Edge's adapter: a convolution of 2 by 2 and stride 2, a map, a
/// layer norm, GELU and a SwiGLU network, with the embeddings that open and
/// close the image around the rows.
struct Adapter {
    conv: Linear,
    linear: Linear,
    norm: Norm,
    up: Linear,
    gate: Linear,
    down: Linear,
    open: Vec<f32>,
    close: Vec<f32>,
}

/// An encoder of the LLaVA graph.
pub(crate) struct Llava {
    common: Common,
    patches: PatchEmbedding,
    /// CLIP's class row, where the encoder has one.
    class: Option<Vec<f32>>,
    /// A learned position for each row.
    positions: Vec<f32>,
    /// The blocks that run, and the norm after them where there is one.
    vit: Vit,
    /// The norm before the blocks, where there is one.
    pre_norm: Option<Norm>,
    /// The layers put side by side, by the number of blocks before each,
    /// lowest first. Empty where only the last is read.
    layers: Vec<usize>,
    projection: Projection,
    /// The sizes an image larger than the encoder's is fitted to, where the
    /// file lists them.
    resolutions: Vec<(usize, usize)>,
    /// The color a square is padded with.
    pad: [u8; 3],
}

impl Llava {
    pub fn bind(projector: &Projector) -> Result<Llava> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read(projector)?;
        let file = projector.gguf();
        let width = settings.width;
        let mut layers: Vec<usize> = match file.get_array("clip.vision.feature_layer") {
            Some(array) => (0..array.len())
                .filter_map(|index| array.number(index))
                .filter(|&layer| layer >= 0.0 && layer <= settings.layers as f64)
                .map(|layer| layer as usize)
                .collect(),
            None => Vec::new(),
        };
        layers.sort_unstable();
        layers.dedup();
        // The blocks that run: up to the deepest layer the file names, or
        // all of them for GLM-Edge, or all but the last. llama.cpp's
        // converter already left CLIP's last layer out of the files of
        // LLaVA's family with a class row, so their blocks are the layers
        // LLaVA reads (its second to last) and all of them run. llama.cpp
        // runs one fewer there, as if the file held the whole encoder.
        let glm = settings.projector == "adapter";
        let whole = glm || file.tensor("v.class_embd").is_some();
        let all_but_last = settings.layers - usize::from(!whole);
        let depth = layers.last().copied().unwrap_or(all_but_last);
        if depth == 0 {
            return Err(Error::format("the encoder runs no blocks"));
        }
        let activation = match () {
            _ if file.get_bool("clip.use_gelu") == Some(true) => Activation::Gelu,
            _ if file.get_bool("clip.use_silu") == Some(true) => Activation::Silu,
            _ => Activation::GeluQuick,
        };
        let mut vit = Vit::bind(
            projector,
            depth,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            activation,
        )?;
        let pre_norm = vit.pre_norm.take();
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let class = match file.tensor("v.class_embd") {
            Some(_) => Some(projector.vector("v.class_embd", width)?),
            None => None,
        };
        let side = common.image_size / common.patch_size;
        let rows = side * side + usize::from(class.is_some());
        let table = file
            .tensor("v.position_embd.weight")
            .map(|tensor| tensor.n_elements() / width.max(1))
            .filter(|&count| count >= rows)
            .ok_or_else(|| Error::format("the positions are missing or too few"))?;
        let matrix = vit::matrix_of(projector, "v.position_embd.weight", table)?.matrix;
        let mut positions = vec![0.0f32; rows * width];
        for (index, row) in positions.chunks_mut(width).enumerate() {
            read_row(file.mapping(), &matrix, index, row);
        }
        let features = width * layers.len().max(1);
        let hidden_of = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let projection = match settings.projector.as_str() {
            "ldpv2" => {
                let hidden = hidden_of("mm.model.mlp.0.weight")?;
                let output = hidden_of("mm.model.mlp.2.weight")?;
                let kernels = vit::matrix_of(projector, "mm.model.peg.0.weight", output)?;
                if kernels.matrix.cols != 9 {
                    return Err(Error::format("MobileVLM's convolution is not 3 by 3"));
                }
                let mut flat = vec![0.0f32; output * 9];
                for (index, row) in flat.chunks_mut(9).enumerate() {
                    read_row(file.mapping(), &kernels.matrix, index, row);
                }
                Projection::Ldpv2 {
                    up: projector.linear("mm.model.mlp.0", hidden, features)?,
                    down: projector.linear("mm.model.mlp.2", output, hidden)?,
                    kernels: flat,
                    bias: projector.vector("mm.model.peg.0.bias", output)?,
                }
            }
            "ldp" => {
                let hidden = hidden_of("mm.model.mlp.1.weight")?;
                let output = hidden_of("mm.model.mlp.3.weight")?;
                let block = |index: usize| -> Result<MobileBlock> {
                    let name = |part: &str| format!("mm.model.mb_block.{index}.block.{part}");
                    let kernels = vit::matrix_of(projector, &name("0.0.weight"), output)?;
                    if kernels.matrix.cols != 9 {
                        return Err(Error::format("MobileVLM's convolution is not 3 by 3"));
                    }
                    let mut depthwise = vec![0.0f32; output * 9];
                    for (index, row) in depthwise.chunks_mut(9).enumerate() {
                        read_row(file.mapping(), &kernels.matrix, index, row);
                    }
                    let squeezed = hidden_of(&name("1.fc1.weight"))?;
                    Ok(MobileBlock {
                        depthwise,
                        first_norm: projector.norm(&name("0.1"), output)?,
                        squeeze: projector.linear(&name("1.fc1"), squeezed, output)?,
                        excite: projector.linear(&name("1.fc2"), output, squeezed)?,
                        map: vit::matrix_of(projector, &name("2.0.weight"), output)?,
                        second_norm: projector.norm(&name("2.1"), output)?,
                    })
                };
                Projection::Ldp(Box::new(Ldp {
                    up: projector.linear("mm.model.mlp.1", hidden, features)?,
                    down: projector.linear("mm.model.mlp.3", output, hidden)?,
                    blocks: [block(1)?, block(2)?],
                }))
            }
            "adapter" => {
                let output = hidden_of("adapter.conv.weight")
                    .ok()
                    .and_then(|_| file.tensor("adapter.conv.bias"))
                    .map(|tensor| tensor.n_elements())
                    .ok_or_else(|| Error::format("missing tensor: adapter.conv.bias"))?;
                let mut conv = vit::matrix_of(projector, "adapter.conv.weight", output)?;
                if conv.matrix.cols != width * 4 {
                    return Err(Error::format("GLM-Edge's convolution is not 2 by 2"));
                }
                conv.bias = Some(projector.vector("adapter.conv.bias", output)?);
                let hidden = hidden_of("adapter.linear.dense_h_to_4h.weight")?;
                Projection::GlmEdge(Box::new(Adapter {
                    conv,
                    linear: projector.linear("adapter.linear.linear", output, output)?,
                    norm: projector.norm("adapter.linear.norm1", output)?,
                    up: projector.linear("adapter.linear.dense_h_to_4h", hidden, output)?,
                    gate: projector.linear("adapter.linear.gate", hidden, output)?,
                    down: projector.linear("adapter.linear.dense_4h_to_h", output, hidden)?,
                    open: projector.vector("adapter.boi", output)?,
                    close: projector.vector("adapter.eoi", output)?,
                }))
            }
            // llama.cpp reads `mlp` files with the normed maps as `mlp_norm`.
            "mlp" | "mlp_norm" if file.tensor("mm.3.weight").is_some() => {
                let hidden = hidden_of("mm.0.weight")?;
                let output = hidden_of("mm.3.weight")?;
                Projection::MlpNorm {
                    up: projector.linear("mm.0", hidden, features)?,
                    first: projector.norm("mm.1", hidden)?,
                    down: projector.linear("mm.3", output, hidden)?,
                    second: projector.norm("mm.4", output)?,
                }
            }
            "mlp" => {
                let hidden = hidden_of("mm.0.weight")?;
                let output = hidden_of("mm.2.weight")?;
                Projection::Mlp {
                    up: projector.linear("mm.0", hidden, features)?,
                    down: projector.linear("mm.2", output, hidden)?,
                }
            }
            other => {
                return Err(Error::unsupported(format!(
                    "the '{other}' projector of the LLaVA graph"
                )));
            }
        };
        let resolutions = match file.get_array("clip.vision.image_grid_pinpoints") {
            Some(array) => {
                let numbers: Vec<usize> = (0..array.len())
                    .filter_map(|index| array.number(index))
                    .map(|number| number.max(0.0) as usize)
                    .collect();
                let size = common.image_size;
                let pairs: Vec<(usize, usize)> = numbers
                    .chunks_exact(2)
                    .map(|pair| (pair[0], pair[1]))
                    .collect();
                if pairs
                    .iter()
                    .any(|&(w, h)| w == 0 || h == 0 || w % size != 0 || h % size != 0)
                {
                    return Err(Error::format("a listed resolution is not whole tiles"));
                }
                pairs
            }
            None => Vec::new(),
        };
        Ok(Llava {
            common,
            patches,
            class,
            positions,
            vit,
            pre_norm,
            layers,
            projection,
            resolutions,
            // LLaVA's gray, where GLM-Edge keeps black.
            pad: if glm { [0, 0, 0] } else { GRAY },
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        match &self.projection {
            Projection::Mlp { down, .. }
            | Projection::MlpNorm { down, .. }
            | Projection::Ldpv2 { down, .. } => down.rows,
            Projection::Ldp(ldp) => ldp.down.rows,
            Projection::GlmEdge(adapter) => adapter.down.rows,
        }
    }

    /// The pieces of an image: one, or its tiles and then the whole image.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let size = self.common.image_size;
        let id = media_id(projector, image);
        if self.resolutions.is_empty() {
            let square = resize::fit_and_pad(image, size, size, Filter::Bicubic, self.pad);
            return Ok(vec![Piece::Media(self.tile(projector, &square, id, 0)?)]);
        }
        let mut pieces = Vec::new();
        if image.width() > size || image.height() > size {
            let (width, height) =
                resize::best_resolution(image.width(), image.height(), &self.resolutions);
            let refined = resize::fit_and_pad(image, width, height, Filter::Bicubic, [0, 0, 0]);
            let across = width / size;
            for y in 0..height / size {
                for x in 0..across {
                    let part = resize::crop(&refined, x * size, y * size, size, size);
                    let index = 1 + y * across + x;
                    pieces.push(Piece::Media(self.tile(projector, &part, id, index)?));
                }
            }
        }
        let overview = resize::resize(image, size, size, Filter::Bicubic);
        pieces.push(Piece::Media(self.tile(projector, &overview, id, 0)?));
        Ok(pieces)
    }

    /// The rows of one square of the encoder's size, after the projector.
    fn tile(
        &self,
        projector: &Projector,
        image: &Image,
        id: u64,
        index: usize,
    ) -> Result<Arc<Media>> {
        let size = self.common.image_size;
        let planes = resize::normalize(image, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, size, size);
        let d = self.vit.width;
        let patches = x.len() / d;
        // CLIP's class row before the patches, at the first position.
        if let Some(class) = &self.class {
            let mut rows = Vec::with_capacity(x.len() + d);
            rows.extend_from_slice(class);
            rows.extend_from_slice(&x);
            x = rows;
        }
        for (row, position) in x.chunks_mut(d).zip(self.positions.chunks(d)) {
            vit::add(row, position);
        }
        if let Some(norm) = &self.pre_norm {
            let input = x.clone();
            vit::layer_norm_rows(projector, &input, norm, self.vit.eps, &mut x);
        }
        // The layers put side by side: the input of each block named, and
        // the output of the last block that runs.
        let depth = self.vit.blocks.len();
        let mut stack: Vec<Vec<f32>> = Vec::new();
        if self.layers.first() == Some(&0) {
            stack.push(x.clone());
        }
        let taps: Vec<usize> = self
            .layers
            .iter()
            .filter(|&&layer| layer > 0 && layer < depth)
            .map(|&layer| layer - 1)
            .collect();
        let pass = Pass {
            taps: &taps,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, rows| {
            stack.push(rows.to_vec());
            Ok(())
        })?;
        let (x, cols) = match self.layers.is_empty() {
            true => (x, d),
            false => {
                stack.push(x);
                let cols = d * stack.len();
                let rows = stack[0].len() / d;
                let mut joined = Vec::with_capacity(rows * cols);
                for row in 0..rows {
                    for layer in &stack {
                        joined.extend_from_slice(&layer[row * d..(row + 1) * d]);
                    }
                }
                (joined, cols)
            }
        };
        // The patches' rows, after the class row where there is one.
        let first = usize::from(self.class.is_some());
        let x = &x[first * cols..(first + patches) * cols];
        let side = size / self.common.patch_size;
        let (rows, layout) = self.project(projector, x, cols, side);
        let id = hash_bytes(&[id.to_le_bytes(), (index as u64).to_le_bytes()].concat());
        Ok(Arc::new(Media::new(rows, self.width(), layout, id)?))
    }

    /// The projector over `x`, rows of `cols` of a square of `side` patches a
    /// side: the rows, and how they are laid out.
    fn project(
        &self,
        projector: &Projector,
        x: &[f32],
        cols: usize,
        side: usize,
    ) -> (Vec<f32>, Layout) {
        let n = x.len() / cols;
        let gelu = |rows: &mut [f32], width: usize| {
            let ones = vec![1.0f32; width];
            for row in rows.chunks_mut(width) {
                projector.kernels().gelu_mul(row, &ones);
            }
        };
        match &self.projection {
            Projection::Mlp { up, down } => {
                let mut hidden = vec![0.0f32; n * up.rows];
                vit::multiply(projector, x, cols, &mut [(up, &mut hidden)]);
                gelu(&mut hidden, up.rows);
                let mut out = vec![0.0f32; n * down.rows];
                vit::multiply(projector, &hidden, up.rows, &mut [(down, &mut out)]);
                (out, grid(side))
            }
            Projection::MlpNorm {
                up,
                first,
                down,
                second,
            } => {
                let eps = self.vit.eps;
                let mut hidden = vec![0.0f32; n * up.rows];
                vit::multiply(projector, x, cols, &mut [(up, &mut hidden)]);
                let input = hidden.clone();
                vit::layer_norm_rows(projector, &input, first, eps, &mut hidden);
                gelu(&mut hidden, up.rows);
                let mut out = vec![0.0f32; n * down.rows];
                vit::multiply(projector, &hidden, up.rows, &mut [(down, &mut out)]);
                let input = out.clone();
                vit::layer_norm_rows(projector, &input, second, eps, &mut out);
                (out, grid(side))
            }
            Projection::Ldpv2 {
                up,
                down,
                kernels,
                bias,
            } => {
                let mut hidden = vec![0.0f32; n * up.rows];
                vit::multiply(projector, x, cols, &mut [(up, &mut hidden)]);
                gelu(&mut hidden, up.rows);
                let c = down.rows;
                let mut mapped = vec![0.0f32; n * c];
                vit::multiply(projector, &hidden, up.rows, &mut [(down, &mut mapped)]);
                // Squares of 2 by 2 rows averaged.
                let half = side / 2;
                let mut pooled = vec![0.0f32; half * half * c];
                for (index, out) in pooled.chunks_mut(c).enumerate() {
                    let (px, py) = (index % half, index / half);
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        let at = ((2 * py + dy) * side + 2 * px + dx) * c;
                        vit::add(out, &mapped[at..at + c]);
                    }
                    out.iter_mut().for_each(|value| *value *= 0.25);
                }
                // Each channel's 3 by 3 neighborhood, zeros past the edges,
                // plus the bias and the average itself.
                let mut out = vec![0.0f32; pooled.len()];
                for (index, row) in out.chunks_mut(c).enumerate() {
                    let (px, py) = ((index % half) as isize, (index / half) as isize);
                    for (channel, value) in row.iter_mut().enumerate() {
                        let mut sum = 0.0f32;
                        for ky in 0..3isize {
                            for kx in 0..3isize {
                                let (y, x) = (py + ky - 1, px + kx - 1);
                                if y < 0 || x < 0 || y >= half as isize || x >= half as isize {
                                    continue;
                                }
                                let at = (y as usize * half + x as usize) * c + channel;
                                sum += kernels[channel * 9 + (ky * 3 + kx) as usize] * pooled[at];
                            }
                        }
                        *value = sum + bias[channel] + pooled[index * c + channel];
                    }
                }
                (out, grid(half))
            }
            Projection::Ldp(ldp) => {
                let mut hidden = vec![0.0f32; n * ldp.up.rows];
                vit::multiply(projector, x, cols, &mut [(&ldp.up, &mut hidden)]);
                gelu(&mut hidden, ldp.up.rows);
                let c = ldp.down.rows;
                let mut mapped = vec![0.0f32; n * c];
                vit::multiply(
                    projector,
                    &hidden,
                    ldp.up.rows,
                    &mut [(&ldp.down, &mut mapped)],
                );
                let eps = self.vit.eps;
                let (first, _) = mobile_block(projector, &ldp.blocks[0], &mapped, side, 1, eps);
                let mut x = first;
                vit::add(&mut x, &mapped);
                let (out, out_side) = mobile_block(projector, &ldp.blocks[1], &x, side, 2, eps);
                (out, grid(out_side))
            }
            Projection::GlmEdge(adapter) => {
                let Adapter {
                    conv,
                    linear,
                    norm,
                    up,
                    gate,
                    down,
                    open,
                    close,
                } = &**adapter;
                // Squares of 2 by 2 rows, each channel's square in turn,
                // line by line, as the convolution reads them.
                let half = side / 2;
                let wide = cols * 4;
                let mut gathered = vec![0.0f32; half * half * wide];
                for (index, out) in gathered.chunks_mut(wide).enumerate() {
                    let (ox, oy) = (index % half, index / half);
                    for ky in 0..2 {
                        for kx in 0..2 {
                            let at = ((2 * oy + ky) * side + 2 * ox + kx) * cols;
                            for (channel, &value) in x[at..at + cols].iter().enumerate() {
                                out[channel * 4 + ky * 2 + kx] = value;
                            }
                        }
                    }
                }
                let m = half * half;
                let c = conv.rows;
                let mut merged = vec![0.0f32; m * c];
                vit::multiply(projector, &gathered, wide, &mut [(conv, &mut merged)]);
                let mut h = vec![0.0f32; m * c];
                vit::multiply(projector, &merged, c, &mut [(linear, &mut h)]);
                let input = h.clone();
                vit::layer_norm_rows(projector, &input, norm, self.vit.eps, &mut h);
                gelu(&mut h, c);
                let mut gates = vec![0.0f32; m * gate.rows];
                let mut ups = vec![0.0f32; m * up.rows];
                vit::multiply(projector, &h, c, &mut [(gate, &mut gates), (up, &mut ups)]);
                for (row, by) in gates.chunks_mut(gate.rows).zip(ups.chunks(up.rows)) {
                    projector.kernels().silu_mul(row, by);
                }
                let width = down.rows;
                let mut out = vec![0.0f32; (m + 2) * width];
                out[..width].copy_from_slice(open);
                let gate_rows = gate.rows;
                let middle = &mut out[width..(m + 1) * width];
                vit::multiply(projector, &gates, gate_rows, &mut [(down, middle)]);
                out[(m + 1) * width..].copy_from_slice(close);
                (out, Layout::Line)
            }
        }
    }
}

/// A block of MobileNet over a square grid of `side` places, `stride`
/// apart: the rows of the grid out, and its side.
fn mobile_block(
    projector: &Projector,
    block: &MobileBlock,
    x: &[f32],
    side: usize,
    stride: usize,
    eps: f32,
) -> (Vec<f32>, usize) {
    let c = block.map.rows;
    let out_side = (side - 1) / stride + 1;
    let places = out_side * out_side;
    // The depthwise convolution of 3 by 3, zeros past the edges.
    let mut y = vec![0.0f32; places * c];
    for oy in 0..out_side {
        for ox in 0..out_side {
            let out = &mut y[(oy * out_side + ox) * c..][..c];
            for ky in 0..3 {
                let iy = (oy * stride + ky).wrapping_sub(1);
                if iy >= side {
                    continue;
                }
                for kx in 0..3 {
                    let ix = (ox * stride + kx).wrapping_sub(1);
                    if ix >= side {
                        continue;
                    }
                    let input = &x[(iy * side + ix) * c..][..c];
                    let tap = ky * 3 + kx;
                    for (channel, (out, value)) in out.iter_mut().zip(input).enumerate() {
                        *out += block.depthwise[channel * 9 + tap] * value;
                    }
                }
            }
        }
    }
    let hard_sigmoid = |x: f32| ((x + 3.0) / 6.0).clamp(0.0, 1.0);
    let mut normed = vec![0.0f32; y.len()];
    vit::layer_norm_rows(projector, &y, &block.first_norm, eps, &mut normed);
    normed
        .iter_mut()
        .for_each(|value| *value *= hard_sigmoid(*value));
    // The squeeze and excitation: the channels' averages through a ReLU
    // network scale the channels.
    let mut mean = vec![0.0f32; c];
    for place in normed.chunks(c) {
        vit::add(&mut mean, place);
    }
    mean.iter_mut().for_each(|value| *value /= places as f32);
    let mut squeezed = vec![0.0f32; block.squeeze.rows];
    vit::multiply(projector, &mean, c, &mut [(&block.squeeze, &mut squeezed)]);
    squeezed
        .iter_mut()
        .for_each(|value| *value = value.max(0.0));
    let mut scale = vec![0.0f32; c];
    vit::multiply(
        projector,
        &squeezed,
        block.squeeze.rows,
        &mut [(&block.excite, &mut scale)],
    );
    for place in normed.chunks_mut(c) {
        for (value, scale) in place.iter_mut().zip(&scale) {
            *value *= hard_sigmoid(*scale);
        }
    }
    let mut mapped = vec![0.0f32; places * c];
    vit::multiply(projector, &normed, c, &mut [(&block.map, &mut mapped)]);
    let mut out = vec![0.0f32; mapped.len()];
    vit::layer_norm_rows(projector, &mapped, &block.second_norm, eps, &mut out);
    (out, out_side)
}

/// The layout of a square of `side` rows a side.
fn grid(side: usize) -> Layout {
    Layout::Grid {
        width: side,
        height: side,
    }
}
