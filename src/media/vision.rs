//! Encoders of images: what each kind of projector does with an image, as
//! llama.cpp's `mtmd` does it.
//!
//! Every one prepares the image (resizes it, pads it or cuts it into
//! tiles), cuts it into patches that a convolution turns into rows, runs a
//! vision transformer (`vit.rs`) over them, and maps what comes out into the
//! language model's embeddings. They differ in each step:
//!
//! - **Gemma 3** (SigLIP): a square of 896 pixels, padded to keep the shape,
//!   in 64 by 64 patches with learned positions. The rows are averaged in
//!   squares of four by four, normalized, and projected: 256 rows, which
//!   attend to each other both ways in the language model.
//! - **SmolVLM** (Idefics3, SigLIP too): tiles of 512 pixels of the image
//!   made a whole number of tiles, and the whole image squeezed into one
//!   more. The patches of each are merged in squares of four by four, side
//!   by side, and projected: 64 rows a tile, with text that says which
//!   tile each is.
//! - **Qwen2-VL, Qwen2.5-VL and Qwen3-VL**: in `qwen.rs`.
//! - **LFM2-VL**: SigLIP 2 at the image's own size, in tiles when large, in
//!   `lfm2.rs`.
//! - **Gemma 4**: its own blocks, with positions by column and line, pooled
//!   in squares of 3 by 3, in `gemma4.rs`.
//! - **InternVL**: InternViT on tiles of 448 pixels and the whole image, in
//!   `internvl.rs`.
//! - **DeepSeek-OCR**: SAM's ViT-B, whose output stands in for the patches
//!   of a CLIP ViT-L, or for DeepSeek-OCR 2 is read by a Qwen2 with learned
//!   queries, on tiles and the whole image, in `deepseekocr.rs`.

use std::sync::Arc;

use super::cogvlm::CogVlm;
use super::cohere::Cohere;
use super::deepseekocr::DeepseekOcr;
use super::deepseekv4::DeepseekV4;
use super::gemm;
use super::gemma4::Gemma4;
use super::glimmer::Glimmer;
use super::granite4v::Granite4Vision;
use super::hunyuan::HunyuanOcr;
use super::inkling::Inkling;
use super::internvl::InternVl;
use super::kimi::KimiVision;
use super::lfm2::Lfm2;
use super::lfm3vl::Lfm3Vision;
use super::llama4::Llama4;
use super::llava::Llava;
use super::magevl::MageVl;
use super::mimovl::MimoVl;
use super::minicpmv::MiniCpmV;
use super::minimax::MiniMax;
use super::mobilenet::MobileNet;
use super::nemotron::NemotronVision;
use super::paddle::PaddleVision;
use super::phi4::Phi4;
use super::pixtral::Pixtral;
use super::qwen::Qwen;
use super::resize::{self, Filter};
use super::sensenova::SenseNova;
use super::step3::Step3;
use super::vit::{self, Activation, Pass, Vit};
use super::yasa::Yasa;
use super::{Kind, Piece, Projector};
use crate::error::{Error, Result};
use crate::gguf::Mapping;
use crate::image::Image;
use crate::model::{Layout, Linear, Matrix, Media};
use crate::tensor::TensorType;
use crate::tensor::f16::f32_to_f16;

/// An encoder of images, by the kind of its projector.
pub(crate) enum Vision {
    Gemma3(Gemma3),
    Idefics3(Idefics3),
    Qwen(Qwen),
    Lfm2(Lfm2),
    Gemma4(Gemma4),
    InternVl(InternVl),
    Pixtral(Pixtral),
    Llava(Box<Llava>),
    MobileNet(Box<MobileNet>),
    Lfm3(Box<Lfm3Vision>),
    Nemotron(Box<NemotronVision>),
    Kimi(Box<KimiVision>),
    Llama4(Box<Llama4>),
    Granite4(Box<Granite4Vision>),
    MiniCpm(Box<MiniCpmV>),
    Janus(Box<Janus>),
    Paddle(Box<PaddleVision>),
    DeepseekOcr(Box<DeepseekOcr>),
    Hunyuan(Box<HunyuanOcr>),
    MageVl(Box<MageVl>),
    Phi4(Box<Phi4>),
    Inkling(Box<Inkling>),
    Glimmer(Box<Glimmer>),
    DeepseekV4(Box<DeepseekV4>),
    Step3(Box<Step3>),
    MiniMax(Box<MiniMax>),
    Yasa(Box<Yasa>),
    SenseNova(Box<SenseNova>),
    Cohere(Box<Cohere>),
    Mimo(Box<MimoVl>),
    CogVlm(Box<CogVlm>),
}

impl Vision {
    /// Binds the image encoder of `projector`.
    pub fn bind(projector: &Projector) -> Result<Vision> {
        let settings = projector
            .settings(Kind::Image)
            .ok_or_else(|| Error::invalid("the file has no encoder of images"))?;
        match settings.projector.as_str() {
            "gemma3" => Ok(Vision::Gemma3(Gemma3::bind(projector)?)),
            "idefics3" => Ok(Vision::Idefics3(Idefics3::bind(projector)?)),
            // Qwen2.5-Omni's encoder of images is Qwen2.5-VL's.
            "qwen2vl_merger" | "qwen2.5vl_merger" | "qwen3vl_merger" | "qwen2.5o" | "glm4v"
            | "glm5v" | "exaone4_5" | "ling3vl" | "youtuvl" => {
                Ok(Vision::Qwen(Qwen::bind(projector)?))
            }
            "lfm2" | "d1omni_v" => Ok(Vision::Lfm2(Lfm2::bind(projector)?)),
            "gemma4v" => Ok(Vision::Gemma4(Gemma4::bind(projector)?)),
            "internvl" => Ok(Vision::InternVl(InternVl::bind(projector)?)),
            "pixtral" | "lightonocr" => Ok(Vision::Pixtral(Pixtral::bind(projector)?)),
            "gemma3nv" => Ok(Vision::MobileNet(Box::new(MobileNet::bind(projector)?))),
            "lfm3vl" => Ok(Vision::Lfm3(Box::new(Lfm3Vision::bind(projector)?))),
            "nemotron_v2_vl" | "nemotron_omni" => {
                Ok(Vision::Nemotron(Box::new(NemotronVision::bind(projector)?)))
            }
            "kimivl" | "kimik25" | "kimik31" => {
                Ok(Vision::Kimi(Box::new(KimiVision::bind(projector)?)))
            }
            "llama4" => Ok(Vision::Llama4(Box::new(Llama4::bind(projector)?))),
            "granite4_vision" => Ok(Vision::Granite4(Box::new(Granite4Vision::bind(projector)?))),
            "resampler" | "minicpm_ocr_1_0" | "minicpmv4_6" | "minicpmv4_7" => {
                Ok(Vision::MiniCpm(Box::new(MiniCpmV::bind(projector)?)))
            }
            "janus_pro" => Ok(Vision::Janus(Box::new(Janus::bind(projector)?))),
            "paddleocr" | "dots_ocr" | "dots3note_v" => {
                Ok(Vision::Paddle(Box::new(PaddleVision::bind(projector)?)))
            }
            "deepseekocr" | "deepseekocr2" => {
                Ok(Vision::DeepseekOcr(Box::new(DeepseekOcr::bind(projector)?)))
            }
            "hunyuanvl" | "hy_v4_flash" => {
                Ok(Vision::Hunyuan(Box::new(HunyuanOcr::bind(projector)?)))
            }
            "magevl" => Ok(Vision::MageVl(Box::new(MageVl::bind(projector)?))),
            "phi4" => Ok(Vision::Phi4(Box::new(Phi4::bind(projector)?))),
            "inkling2v" => Ok(Vision::Inkling(Box::new(Inkling::bind(projector)?))),
            "muse-glimmer" => Ok(Vision::Glimmer(Box::new(Glimmer::bind(projector)?))),
            "deepseek4v" | "deepseek41v" => {
                Ok(Vision::DeepseekV4(Box::new(DeepseekV4::bind(projector)?)))
            }
            "step3vl" => Ok(Vision::Step3(Box::new(Step3::bind(projector)?))),
            "minimax_m3" => Ok(Vision::MiniMax(Box::new(MiniMax::bind(projector)?))),
            "yasa2" => Ok(Vision::Yasa(Box::new(Yasa::bind(projector)?))),
            "sensenova_u1" => Ok(Vision::SenseNova(Box::new(SenseNova::bind(projector)?))),
            "cohere2v" => Ok(Vision::Cohere(Box::new(Cohere::bind(projector)?))),
            "mimovl" => Ok(Vision::Mimo(Box::new(MimoVl::bind(projector)?))),
            "cogvlm" => Ok(Vision::CogVlm(Box::new(CogVlm::bind(projector)?))),
            "mlp" | "mlp_norm" | "ldp" | "ldpv2" | "adapter" => {
                Ok(Vision::Llava(Box::new(Llava::bind(projector)?)))
            }
            other => Err(Error::unsupported(format!(
                "images through the projector {other}"
            ))),
        }
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        match self {
            Vision::Gemma3(gemma) => gemma.output,
            Vision::Idefics3(idefics) => idefics.projection.rows,
            Vision::Qwen(qwen) => qwen.output(),
            Vision::Lfm2(lfm2) => lfm2.width(),
            Vision::Gemma4(gemma) => gemma.width(),
            Vision::InternVl(internvl) => internvl.width(),
            Vision::Pixtral(pixtral) => pixtral.width(),
            Vision::Llava(llava) => llava.width(),
            Vision::MobileNet(mobilenet) => mobilenet.width(),
            Vision::Lfm3(lfm3) => lfm3.width(),
            Vision::Nemotron(nemotron) => nemotron.width(),
            Vision::Kimi(kimi) => kimi.width(),
            Vision::Llama4(llama4) => llama4.width(),
            Vision::Granite4(granite) => granite.width(),
            Vision::MiniCpm(minicpm) => minicpm.width(),
            Vision::Janus(janus) => janus.width(),
            Vision::Paddle(paddle) => paddle.width(),
            Vision::DeepseekOcr(deepseek) => deepseek.width(),
            Vision::Hunyuan(hunyuan) => hunyuan.width(),
            Vision::MageVl(mage) => mage.width(),
            Vision::Phi4(phi4) => phi4.width(),
            Vision::Inkling(inkling) => inkling.width(),
            Vision::Glimmer(glimmer) => glimmer.width(),
            Vision::DeepseekV4(deepseek) => deepseek.width(),
            Vision::Step3(step3) => step3.width(),
            Vision::MiniMax(minimax) => minimax.width(),
            Vision::Yasa(yasa) => yasa.width(),
            Vision::SenseNova(sensenova) => sensenova.width(),
            Vision::Cohere(cohere) => cohere.width(),
            Vision::Mimo(mimo) => mimo.width(),
            Vision::CogVlm(cogvlm) => cogvlm.width(),
        }
    }

    /// The pieces of an image: rows of media, and the markup around them.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let (begin, end) = projector.marks(Kind::Image);
        let mut pieces = Vec::new();
        if !begin.is_empty() {
            pieces.push(Piece::Markup(begin.to_string()));
        }
        match self {
            Vision::Gemma3(gemma) => pieces.push(Piece::Media(gemma.encode(projector, image)?)),
            Vision::Idefics3(idefics) => pieces.extend(idefics.encode(projector, image)?),
            Vision::Qwen(qwen) => pieces.push(Piece::Media(qwen.encode(projector, image)?)),
            Vision::Lfm2(lfm2) => pieces.extend(lfm2.encode(projector, image)?),
            Vision::Gemma4(gemma) => pieces.push(Piece::Media(gemma.encode(projector, image)?)),
            Vision::InternVl(internvl) => pieces.extend(internvl.encode(projector, image)?),
            Vision::Pixtral(pixtral) => {
                pieces.push(Piece::Media(pixtral.encode(projector, image)?))
            }
            Vision::Llava(llava) => pieces.extend(llava.encode(projector, image)?),
            Vision::MobileNet(mobilenet) => {
                pieces.push(Piece::Media(mobilenet.encode(projector, image)?))
            }
            Vision::Lfm3(lfm3) => pieces.push(Piece::Media(lfm3.encode(projector, image)?)),
            Vision::Nemotron(nemotron) => {
                pieces.push(Piece::Media(nemotron.encode(projector, image)?))
            }
            Vision::Kimi(kimi) => pieces.extend(kimi.encode(projector, image)?),
            Vision::Llama4(llama4) => pieces.extend(llama4.encode(projector, image)?),
            Vision::Granite4(granite) => {
                pieces.push(Piece::Media(granite.encode(projector, image)?))
            }
            Vision::MiniCpm(minicpm) => pieces.extend(minicpm.encode(projector, image)?),
            Vision::Janus(janus) => pieces.push(Piece::Media(janus.encode(projector, image)?)),
            Vision::Paddle(paddle) => pieces.push(Piece::Media(paddle.encode(projector, image)?)),
            Vision::DeepseekOcr(deepseek) => pieces.extend(deepseek.encode(projector, image)?),
            Vision::Hunyuan(hunyuan) => {
                pieces.push(Piece::Media(hunyuan.encode(projector, image)?))
            }
            Vision::MageVl(mage) => pieces.push(Piece::Media(mage.encode(projector, image)?)),
            Vision::Phi4(phi4) => pieces.push(Piece::Media(phi4.encode(projector, image)?)),
            Vision::Inkling(inkling) => {
                pieces.push(Piece::Media(inkling.encode(projector, image)?))
            }
            Vision::Glimmer(glimmer) => {
                pieces.push(Piece::Media(glimmer.encode(projector, image)?))
            }
            Vision::DeepseekV4(deepseek) => {
                pieces.push(Piece::Media(deepseek.encode(projector, image)?))
            }
            Vision::Step3(step3) => pieces.extend(step3.encode(projector, image)?),
            Vision::MiniMax(minimax) => {
                pieces.push(Piece::Media(minimax.encode(projector, image)?))
            }
            Vision::Yasa(yasa) => pieces.push(Piece::Media(yasa.encode(projector, image)?)),
            Vision::SenseNova(sensenova) => {
                pieces.push(Piece::Media(sensenova.encode(projector, image)?))
            }
            Vision::Cohere(cohere) => pieces.extend(cohere.encode(projector, image)?),
            Vision::Mimo(mimo) => pieces.push(Piece::Media(mimo.encode(projector, image)?)),
            Vision::CogVlm(cogvlm) => pieces.extend(cogvlm.encode(projector, image)?),
        }
        if !end.is_empty() {
            pieces.push(Piece::Markup(end.to_string()));
        }
        Ok(pieces)
    }
}

/// What every image encoder reads its settings from.
pub(crate) struct Common {
    pub image_size: usize,
    pub patch_size: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Common {
    pub fn read(projector: &Projector) -> Result<Common> {
        Common::read_sized(projector, true)
    }

    /// [`read`](Self::read) for encoders that size each image themselves and
    /// whose files may give no image size, as dots.ocr's give none: zero
    /// then.
    pub fn read_unsized(projector: &Projector) -> Result<Common> {
        Common::read_sized(projector, false)
    }

    fn read_sized(projector: &Projector, sized: bool) -> Result<Common> {
        let file = projector.gguf();
        let number = |key: &str| {
            file.get_usize(key)
                .filter(|&value| value > 0 && value <= 1 << 16)
                .ok_or_else(|| Error::format(format!("{key} is missing or out of range")))
        };
        let triple = |key: &str, default: f32| -> [f32; 3] {
            let array = file.get_array(key);
            std::array::from_fn(|i| {
                let value = array.as_ref().and_then(|a| a.number(i)).map(|v| v as f32);
                value.unwrap_or(default)
            })
        };
        let std = triple("clip.vision.image_std", 1.0);
        if std.iter().any(|&s| s == 0.0 || !s.is_finite()) {
            return Err(Error::format("the image's deviations are not usable"));
        }
        let image_size = match sized {
            true => number("clip.vision.image_size")?,
            false => file
                .get_usize("clip.vision.image_size")
                .filter(|&value| value <= 1 << 16)
                .unwrap_or(0),
        };
        Ok(Common {
            image_size,
            patch_size: number("clip.vision.patch_size")?,
            mean: triple("clip.vision.image_mean", 0.0),
            std,
        })
    }
}

/// The convolution that turns patches into rows: a weight per output,
/// channel and pixel of a patch, and a bias.
pub(crate) struct PatchEmbedding {
    kernel: Linear,
    /// The kernel of the second frame of a video, which a still image
    /// reads as well, where the encoder asks for it (LFM3-VL).
    second: Option<Linear>,
    patch: usize,
}

impl PatchEmbedding {
    pub fn bind(projector: &Projector, width: usize, patch: usize) -> Result<PatchEmbedding> {
        PatchEmbedding::bind_named(projector, "v.patch_embd", width, patch)
    }

    /// [`bind`](Self::bind) for the convolution `{name}.weight`, with the
    /// bias `{name}.bias` where there is one: DeepSeek-OCR's SAM has its
    /// own.
    pub fn bind_named(
        projector: &Projector,
        name: &str,
        width: usize,
        patch: usize,
    ) -> Result<PatchEmbedding> {
        let mut kernel = vit::matrix_of(projector, &format!("{name}.weight"), width)?;
        if kernel.matrix.cols != 3 * patch * patch {
            return Err(Error::format("the patch convolution has another size"));
        }
        // Gemma 4's convolution has no bias.
        let bias = format!("{name}.bias");
        if projector.gguf().tensor(&bias).is_some() {
            kernel.bias = Some(projector.vector(&bias, width)?);
        }
        Ok(PatchEmbedding {
            kernel,
            second: None,
            patch,
        })
    }

    /// The same, with the kernel of the second frame of a video added to
    /// each patch's row, `v.patch_embd.weight.1`, as llama.cpp reads a
    /// still image through both.
    pub fn with_second_frame(mut self, projector: &Projector) -> Result<PatchEmbedding> {
        let rows = self.kernel.rows;
        let second = vit::matrix_of(projector, "v.patch_embd.weight.1", rows)?;
        if second.matrix.cols != self.kernel.matrix.cols {
            return Err(Error::format(
                "the second patch convolution has another size",
            ));
        }
        self.second = Some(second);
        Ok(self)
    }

    /// The rows of the patches of planes of `width` by `height` floats, one
    /// plane per channel: patch after patch, a row of patches at a time.
    pub fn apply(
        &self,
        projector: &Projector,
        planes: &[f32],
        width: usize,
        height: usize,
    ) -> Vec<f32> {
        let p = self.patch;
        let (across, down) = (width / p, height / p);
        let cols = 3 * p * p;
        let mut patches = vec![0.0f32; across * down * cols];
        for (index, patch) in patches.chunks_mut(cols).enumerate() {
            let (px, py) = (index % across, index / across);
            for channel in 0..3 {
                let plane = &planes[channel * width * height..];
                for ky in 0..p {
                    let row = (py * p + ky) * width + px * p;
                    let at = (channel * p + ky) * p;
                    patch[at..at + p].copy_from_slice(&plane[row..row + p]);
                }
            }
        }
        let mut rows = vec![0.0f32; across * down * self.kernel.rows];
        match &self.second {
            Some(second) => {
                let mut other = vec![0.0f32; rows.len()];
                vit::multiply(
                    projector,
                    &patches,
                    cols,
                    &mut [(&self.kernel, &mut rows), (second, &mut other)],
                );
                vit::add(&mut rows, &other);
            }
            None => vit::multiply(projector, &patches, cols, &mut [(&self.kernel, &mut rows)]),
        }
        rows
    }
}

/// A convolution: the kernel of each output as a row of the matrix, each
/// input channel's square in turn, line by line, with a bias where the file
/// has one.
pub(crate) struct Conv {
    pub kernels: Linear,
    pub size: usize,
    pub inputs: usize,
}

impl Conv {
    /// The convolution `{name}.weight` of the file, `size` by `size`, with
    /// the bias `{name}.bias` where there is one.
    pub fn bind(projector: &Projector, name: &str, size: usize) -> Result<Conv> {
        let weight = format!("{name}.weight");
        let outputs = projector
            .gguf()
            .tensor(&weight)
            .and_then(|tensor| tensor.dims.last().copied())
            .ok_or_else(|| Error::format(format!("the encoder has no {weight}")))?;
        let mut kernels = vit::matrix_of(projector, &weight, outputs)?;
        let inputs = kernels.matrix.cols / (size * size);
        if inputs == 0 || inputs * size * size != kernels.matrix.cols {
            return Err(Error::format(format!(
                "{weight} is not a {size} by {size} kernel"
            )));
        }
        let bias = format!("{name}.bias");
        if projector.gguf().tensor(&bias).is_some() {
            kernels.bias = Some(projector.vector(&bias, outputs)?);
        }
        Ok(Conv {
            kernels,
            size,
            inputs,
        })
    }
}

/// Floats of patches that a convolution gathers at once.
const PATCH_FLOATS: usize = 1 << 21;

/// A convolution of `conv.size` by `conv.size` over every channel of `x`,
/// `width` by `height` places of `conv.inputs` channels each, line by line,
/// with `pad` zeros around it and a step of `stride`, as PyTorch's `Conv2d`
/// computes it. The patches are gathered a band of lines at a time, so they
/// stay small. Returns the places out and their sides.
pub(crate) fn convolve(
    projector: &Projector,
    x: &[f32],
    (width, height): (usize, usize),
    conv: &Conv,
    stride: usize,
    pad: usize,
) -> (Vec<f32>, (usize, usize)) {
    let (k, inputs, outputs) = (conv.size, conv.inputs, conv.kernels.rows);
    let out_w = (width + 2 * pad - k) / stride + 1;
    let out_h = (height + 2 * pad - k) / stride + 1;
    let cols = inputs * k * k;
    let band = (PATCH_FLOATS / (out_w * cols)).clamp(1, out_h);
    let mut out = vec![0.0f32; out_w * out_h * outputs];
    let mut patches = Vec::new();
    for first in (0..out_h).step_by(band) {
        let lines = band.min(out_h - first);
        patches.clear();
        patches.resize(lines * out_w * cols, 0.0);
        for (index, patch) in patches.chunks_mut(cols).enumerate() {
            let (oy, ox) = (first + index / out_w, index % out_w);
            for ky in 0..k {
                let y = (oy * stride + ky).wrapping_sub(pad);
                if y >= height {
                    continue;
                }
                for kx in 0..k {
                    let column = (ox * stride + kx).wrapping_sub(pad);
                    if column >= width {
                        continue;
                    }
                    let place = &x[(y * width + column) * inputs..][..inputs];
                    for (channel, &value) in place.iter().enumerate() {
                        patch[(channel * k + ky) * k + kx] = value;
                    }
                }
            }
        }
        let rows = &mut out[first * out_w * outputs..(first + lines) * out_w * outputs];
        vit::multiply(projector, &patches, cols, &mut [(&conv.kernels, rows)]);
    }
    (out, (out_w, out_h))
}

/// What the encoders of SigLIP share: square images in patches with
/// learned positions, and the blocks.
pub(crate) struct Siglip {
    common: Common,
    vit: Vit,
    patches: PatchEmbedding,
    /// The learned position of each patch.
    positions: Matrix,
}

impl Siglip {
    pub(crate) fn bind(projector: &Projector) -> Result<Siglip> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read(projector)?;
        let width = settings.width;
        let vit = Vit::bind(
            projector,
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            Activation::Gelu,
        )?;
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let side = common.image_size / common.patch_size;
        let positions = vit::matrix_of(projector, "v.position_embd.weight", side * side)?.matrix;
        if positions.cols != width {
            return Err(Error::format(
                "the positions of the patches have another width",
            ));
        }
        Ok(Siglip {
            common,
            vit,
            patches,
            positions,
        })
    }

    /// The patches of a side of the square images it reads.
    pub(crate) fn side(&self) -> usize {
        self.common.image_size / self.common.patch_size
    }

    /// The side of the square images it reads, in pixels.
    pub(crate) fn image_size(&self) -> usize {
        self.common.image_size
    }

    /// The width of its rows.
    pub(crate) fn width(&self) -> usize {
        self.vit.width
    }

    /// The rows of the patches of `image`, a square of the size it reads,
    /// after the blocks: a row of patches after another.
    pub(crate) fn rows(&self, projector: &Projector, image: &Image) -> Result<Vec<f32>> {
        let size = self.common.image_size;
        let planes = resize::normalize(image, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, size, size);
        let width = self.vit.width;
        let map = projector.gguf().mapping();
        let mut row = vec![0.0f32; width];
        for (index, patch) in x.chunks_mut(width).enumerate() {
            read_row(map, &self.positions, index, &mut row);
            vit::add(patch, &row);
        }
        self.vit
            .run(projector, &mut x, &Pass::default(), |_, _| Ok(()))?;
        Ok(x)
    }
}

/// Janus Pro's encoder (`janus_pro`): SigLIP on the image padded to a
/// square of gray, and a GELU network.
pub(crate) struct Janus {
    siglip: Siglip,
    up: Linear,
    down: Linear,
}

impl Janus {
    fn bind(projector: &Projector) -> Result<Janus> {
        let siglip = Siglip::bind(projector)?;
        let file = projector.gguf();
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let width = siglip.vit.width;
        let hidden = rows("mm.0.weight")?;
        let output = rows("mm.1.weight")?;
        Ok(Janus {
            up: projector.linear("mm.0", hidden, width)?,
            down: projector.linear("mm.1", output, hidden)?,
            siglip,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The rows of an image: one for each of its patches.
    fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let size = self.siglip.common.image_size;
        let square = resize::fit_and_pad(image, size, size, Filter::Bicubic, [127, 127, 127]);
        let x = self.siglip.rows(projector, &square)?;
        let width = self.siglip.vit.width;
        let n = x.len() / width;
        let hidden = self.up.rows;
        let mut up = vec![0.0f32; n * hidden];
        vit::multiply(projector, &x, width, &mut [(&self.up, &mut up)]);
        let ones = vec![1.0f32; hidden];
        for row in up.chunks_mut(hidden) {
            projector.kernels().gelu_mul(row, &ones);
        }
        let mut rows = vec![0.0f32; n * self.down.rows];
        vit::multiply(projector, &up, hidden, &mut [(&self.down, &mut rows)]);
        let side = self.siglip.side();
        let layout = Layout::Grid {
            width: side,
            height: side,
        };
        let media = Media::new(rows, self.down.rows, layout, media_id(projector, image))?;
        Ok(Arc::new(media))
    }
}

/// Gemma 3's encoder: SigLIP with a pooling projector.
pub(crate) struct Gemma3 {
    siglip: Siglip,
    /// What the pooled rows are normalized with.
    soft_norm: Vec<f32>,
    /// The projection into the language model, stored the other way round
    /// in the file, so kept here as the multiply reads it.
    projection: Linear,
    projection_map: Mapping,
    /// Patches per side are averaged in squares of this side.
    pool: usize,
    output: usize,
}

impl Gemma3 {
    fn bind(projector: &Projector) -> Result<Gemma3> {
        let siglip = Siglip::bind(projector)?;
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let pool = projector
            .gguf()
            .get_usize("clip.vision.projector.scale_factor")
            .unwrap_or(4);
        if pool == 0 || siglip.side() % pool != 0 {
            return Err(Error::format("the pooling does not divide the patches"));
        }
        let (width, output) = (settings.width, settings.output);
        let (projection, projection_map) =
            transposed(projector, "mm.input_projection.weight", width, output)?;
        Ok(Gemma3 {
            siglip,
            soft_norm: projector.vector("mm.soft_emb_norm.weight", width)?,
            projection,
            projection_map,
            pool,
            output,
        })
    }

    /// The rows of an image: a grid of 16 by 16 that sees itself both ways.
    fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let size = self.siglip.common.image_size;
        let fitted = resize::fit_and_pad(image, size, size, Filter::Bilinear, [0, 0, 0]);
        let x = self.siglip.rows(projector, &fitted)?;
        // Squares of patches averaged into one row each.
        let (width, side) = (self.siglip.vit.width, self.siglip.side());
        let (pool, pooled_side) = (self.pool, side / self.pool);
        let mut pooled = vec![0.0f32; pooled_side * pooled_side * width];
        for (index, out) in pooled.chunks_mut(width).enumerate() {
            let (px, py) = (index % pooled_side, index / pooled_side);
            for ky in 0..pool {
                for kx in 0..pool {
                    let patch = (py * pool + ky) * side + px * pool + kx;
                    vit::add(out, &x[patch * width..(patch + 1) * width]);
                }
            }
            let count = (pool * pool) as f32;
            out.iter_mut().for_each(|value| *value /= count);
            vit::rms_norm(out, &self.soft_norm, self.siglip.vit.eps);
        }
        let mut rows = vec![0.0f32; pooled_side * pooled_side * self.output];
        let projection = (&self.projection_map, &self.projection);
        gemm::multiply(
            projector,
            projection.0,
            &pooled,
            width,
            projection.1,
            &mut rows,
        );
        let layout = Layout::Grid {
            width: pooled_side,
            height: pooled_side,
        };
        let media = Media::new(rows, self.output, layout, media_id(projector, image))?;
        Ok(Arc::new(media.together(true)))
    }
}

/// SmolVLM's encoder (Idefics3): SigLIP on tiles of the image, whose
/// patches are merged side by side and projected.
pub(crate) struct Idefics3 {
    siglip: Siglip,
    /// The longest side the image is resized to before it is cut, where
    /// the file says. Older files do not, and are cut as they come.
    longest: Option<usize>,
    /// Patches merged into a row, per side.
    scale: usize,
    projection: Linear,
}

impl Idefics3 {
    fn bind(projector: &Projector) -> Result<Idefics3> {
        let siglip = Siglip::bind(projector)?;
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let file = projector.gguf();
        let scale = file
            .get_usize("clip.vision.projector.scale_factor")
            .unwrap_or(2);
        if scale < 2 || siglip.side() % scale != 0 {
            return Err(Error::format("the merging of patches does not divide them"));
        }
        let merged = settings.width * scale * scale;
        let longest = file
            .get_usize("clip.vision.preproc_image_size")
            .filter(|&size| size > 0 && size <= 1 << 14);
        Ok(Idefics3 {
            siglip,
            longest,
            scale,
            projection: projector.linear("mm.model.fc", settings.output, merged)?,
        })
    }

    /// The pieces of an image, as llama.cpp's `mtmd` lays them out: each
    /// tile after the text that names its row and column, a line end
    /// between rows of tiles, and the whole image last, after the text
    /// that names it the global image.
    fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let tile = self.siglip.common.image_size;
        let (overview, refined) = self.prepare(image, tile);
        let (across, down) = (refined.width() / tile, refined.height() / tile);
        let id = media_id(projector, image);
        let mut pieces = Vec::new();
        for y in 0..down {
            for x in 0..across {
                let marks = format!("<fake_token_around_image><row_{}_col_{}>", y + 1, x + 1);
                pieces.push(Piece::Markup(marks));
                let part = resize::crop(&refined, x * tile, y * tile, tile, tile);
                pieces.push(Piece::Media(self.tile(
                    projector,
                    &part,
                    id,
                    1 + y * across + x,
                )?));
            }
            if y + 1 < down {
                pieces.push(Piece::Markup("\n".to_string()));
            }
        }
        let global = "\n\n<fake_token_around_image><global-img>".to_string();
        pieces.push(Piece::Markup(global));
        pieces.push(Piece::Media(self.tile(projector, &overview, id, 0)?));
        pieces.push(Piece::Markup("<fake_token_around_image>".to_string()));
        Ok(pieces)
    }

    /// The whole image as one tile, and the image made a whole number of
    /// tiles, as llama.cpp's `mtmd` makes them of `image`. With a longest
    /// side, the image is resized to it, keeping its shape, then stretched to
    /// whole tiles, and the whole is made of that, all with Lanczos' filter.
    /// Without, the tiles are the image fitted into the nearest number of
    /// them and padded, and the whole is the image squeezed, both bicubic.
    fn prepare(&self, image: &Image, tile: usize) -> (Image, Image) {
        let (width, height) = (image.width(), image.height());
        match self.longest {
            Some(longest) => {
                let ratio = width as f64 / height as f64;
                let (mut w, mut h) = match width >= height {
                    true => (longest, (longest as f64 / ratio) as usize),
                    false => ((longest as f64 * ratio) as usize, longest),
                };
                // An odd side is made even, as llama.cpp makes it.
                w = (w + w % 2).max(1);
                h = (h + h % 2).max(1);
                let resized = resize::resize(image, w, h, Filter::Lanczos);
                let (across, down) = (w.div_ceil(tile), h.div_ceil(tile));
                let refined = resize::resize(&resized, across * tile, down * tile, Filter::Lanczos);
                let overview = resize::resize(&refined, tile, tile, Filter::Lanczos);
                (overview, refined)
            }
            None => {
                // Each side rounded to whole tiles, halves away from zero, in
                // single precision.
                let whole = |side: usize| {
                    let tiles = (side as f32 / tile as f32).round() as usize;
                    tiles.max(1) * tile
                };
                let overview = resize::resize(image, tile, tile, Filter::Bicubic);
                let (w, h) = (whole(width), whole(height));
                let refined = resize::fit_and_pad(image, w, h, Filter::Bicubic, [0, 0, 0]);
                (overview, refined)
            }
        }
    }

    /// The rows of one tile: its patches after the blocks, merged in
    /// squares side by side and projected. `index` tells the tiles of an
    /// image apart.
    fn tile(
        &self,
        projector: &Projector,
        image: &Image,
        id: u64,
        index: usize,
    ) -> Result<Arc<Media>> {
        let side = self.siglip.side();
        let x = self.siglip.rows(projector, image)?;
        let merged = merge_patches(&x, self.siglip.vit.width, side, side, self.scale);
        let cols = self.projection.matrix.cols;
        let count = merged.len() / cols;
        let mut rows = vec![0.0f32; count * self.projection.rows];
        vit::multiply(
            projector,
            &merged,
            cols,
            &mut [(&self.projection, &mut rows)],
        );
        let grid = side / self.scale;
        let layout = Layout::Grid {
            width: grid,
            height: grid,
        };
        let id =
            crate::model::hash_bytes(&[id.to_le_bytes(), (index as u64).to_le_bytes()].concat());
        Ok(Arc::new(Media::new(
            rows,
            self.projection.rows,
            layout,
            id,
        )?))
    }
}

/// The rows of a grid of `across` by `down` patches, `width` floats each,
/// merged in squares of `scale` by `scale` patches into one row each: the
/// patches of a square side by side, a line of them after another, and the
/// squares a line after another. A grid that `scale` does not divide is
/// padded with zeros, as llama.cpp's pixel shuffle pads it.
pub(crate) fn merge_patches(
    x: &[f32],
    width: usize,
    across: usize,
    down: usize,
    scale: usize,
) -> Vec<f32> {
    let (squares_across, squares_down) = (across.div_ceil(scale), down.div_ceil(scale));
    let mut out = vec![0.0f32; squares_across * squares_down * scale * scale * width];
    for (index, square) in out.chunks_mut(scale * scale * width).enumerate() {
        let (sx, sy) = (index % squares_across, index / squares_across);
        for dy in 0..scale {
            for dx in 0..scale {
                let (px, py) = (sx * scale + dx, sy * scale + dy);
                if px < across && py < down {
                    let patch = py * across + px;
                    let at = (dy * scale + dx) * width;
                    square[at..at + width].copy_from_slice(&x[patch * width..(patch + 1) * width]);
                }
            }
        }
    }
    out
}

/// A table of `side` by `side` learned positions, rows of `d`, resized to a
/// grid of `across` by `down` patches as ggml interpolates them by default:
/// bilinear, widened when it shrinks (`GGML_SCALE_FLAG_ANTIALIAS`), in
/// single precision and in its order, so the sums are its own.
pub(crate) fn resize_positions(
    table: &[f32],
    side: usize,
    d: usize,
    across: usize,
    down: usize,
) -> Vec<f32> {
    if across == side && down == side {
        return table[..side * side * d].to_vec();
    }
    let triangle = |x: f32| (1.0 - x.abs()).max(0.0);
    let (scale_x, scale_y) = (across as f32 / side as f32, down as f32 / side as f32);
    let (support_x, support_y) = ((1.0 / scale_x).max(1.0), (1.0 / scale_y).max(1.0));
    let (inverse_x, inverse_y) = (1.0 / support_x, 1.0 / support_y);
    let mut out = vec![0.0f32; across * down * d];
    let mut sum = vec![0.0f32; d];
    for (index, row) in out.chunks_mut(d).enumerate() {
        let (i0, i1) = (index % across, index / across);
        let y = (i1 as f32 + 0.5) / scale_y;
        let x = (i0 as f32 + 0.5) / scale_x;
        let x_min = ((x - support_x + 0.5) as i64).max(0) as usize;
        let x_max = ((x + support_x + 0.5) as i64).min(side as i64) as usize;
        let y_min = ((y - support_y + 0.5) as i64).max(0) as usize;
        let y_max = ((y + support_y + 0.5) as i64).min(side as i64) as usize;
        sum.fill(0.0);
        let mut total = 0.0f32;
        for sy in y_min..y_max {
            let weight_y = triangle((sy as f32 - y + 0.5) * inverse_y);
            for sx in x_min..x_max {
                let weight_x = triangle((sx as f32 - x + 0.5) * inverse_x);
                let weight = weight_x * weight_y;
                if weight <= 0.0 {
                    continue;
                }
                let source = &table[(sy * side + sx) * d..(sy * side + sx + 1) * d];
                for (sum, value) in sum.iter_mut().zip(source) {
                    *sum += value * weight;
                }
                total += weight;
            }
        }
        for (out, sum) in row.iter_mut().zip(&sum) {
            *out = if total > 0.0 { sum / total } else { *sum };
        }
    }
    out
}

/// The learned positions, a table of `side` by `side`, resized to `across`
/// by `down` as ggml's plain bilinear filter resizes: the four nearest
/// places, half a place in from the edges, with no smoothing when it
/// shrinks. Kimi K3.1 resizes its table so.
pub(crate) fn bilinear_positions(
    table: &[f32],
    side: usize,
    d: usize,
    across: usize,
    down: usize,
) -> Vec<f32> {
    if across == side && down == side {
        return table[..side * side * d].to_vec();
    }
    // The two places and the weight of the second, for each place of an
    // axis of `count`, in single precision as ggml computes them.
    let taps = |count: usize| -> Vec<(usize, usize, f32)> {
        let scale = count as f32 / side as f32;
        (0..count)
            .map(|i| {
                let x = (i as f32 + 0.5) / scale - 0.5;
                let first = x.floor() as i64;
                let last = side as i64 - 1;
                let (x0, x1) = (first.clamp(0, last), (first + 1).clamp(0, last));
                let dx = (x - x0 as f32).clamp(0.0, 1.0);
                (x0 as usize, x1 as usize, dx)
            })
            .collect()
    };
    let (lines, columns) = (taps(down), taps(across));
    let mut out = vec![0.0f32; across * down * d];
    for (index, row) in out.chunks_mut(d).enumerate() {
        // ggml's first axis is the line here, and its second the column.
        let (h0, h1, dh) = lines[index / across];
        let (w0, w1, dw) = columns[index % across];
        let at = |line: usize, column: usize| &table[(line * side + column) * d..][..d];
        let (a, b, c, e) = (at(h0, w0), at(h1, w0), at(h0, w1), at(h1, w1));
        for (i, out) in row.iter_mut().enumerate() {
            *out = a[i] * (1.0 - dh) * (1.0 - dw)
                + b[i] * dh * (1.0 - dw)
                + c[i] * (1.0 - dh) * dw
                + e[i] * dh * dw;
        }
    }
    out
}

/// The learned positions, a table of `side` by `side`, resized to `across`
/// by `down` as ggml's bicubic filter resizes: Keys' cubic (a = -0.75) on
/// the four nearest places of each axis, with the edges repeated and no
/// smoothing when it shrinks. Kimi K2.5 and GLM-4V resize their tables so.
pub(crate) fn bicubic_positions(
    table: &[f32],
    side: usize,
    d: usize,
    across: usize,
    down: usize,
) -> Vec<f32> {
    if across == side && down == side {
        return table[..side * side * d].to_vec();
    }
    let a = -0.75f32;
    let near = |x: f32| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    let far = |x: f32| ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    // The four places and weights of each place of an axis of `count`.
    let taps = |count: usize| -> Vec<([usize; 4], [f32; 4])> {
        let scale = count as f32 / side as f32;
        (0..count)
            .map(|i| {
                let x = (i as f32 + 0.5) / scale - 0.5;
                let first = x.floor();
                let dx = x - first;
                let at = |offset: i64| (first as i64 + offset).clamp(0, side as i64 - 1) as usize;
                let places = [at(-1), at(0), at(1), at(2)];
                (
                    places,
                    [far(dx + 1.0), near(dx), near(1.0 - dx), far(2.0 - dx)],
                )
            })
            .collect()
    };
    let (lines, columns) = (taps(down), taps(across));
    let mut out = vec![0.0f32; across * down * d];
    let mut inner = vec![0.0f32; d];
    for (index, row) in out.chunks_mut(d).enumerate() {
        let (line_places, line_weights) = lines[index / across];
        let (column_places, column_weights) = columns[index % across];
        // Down the lines first, then across, in ggml's order.
        for (column, column_weight) in column_places.iter().zip(column_weights) {
            inner.fill(0.0);
            for (line, line_weight) in line_places.iter().zip(line_weights) {
                let from = &table[(line * side + column) * d..][..d];
                for (sum, value) in inner.iter_mut().zip(from) {
                    *sum += line_weight * value;
                }
            }
            for (out, value) in row.iter_mut().zip(&inner) {
                *out += column_weight * value;
            }
        }
    }
    out
}

/// Row `row` of a matrix of the file, as floats.
pub(crate) fn read_row(map: &Mapping, matrix: &Matrix, row: usize, out: &mut [f32]) {
    let start = matrix.offset + row * matrix.row_bytes;
    let bytes = &map.as_slice()[start..start + matrix.row_bytes];
    crate::tensor::quant::dequantize_row(matrix.ty, bytes, out);
}

/// A matrix the file stores as `inputs` rows of `outputs`, turned into one
/// of `outputs` rows of `inputs` that the multiply reads, in memory of its
/// own. Half floats stay half floats.
fn transposed(
    projector: &Projector,
    name: &str,
    inputs: usize,
    outputs: usize,
) -> Result<(Linear, Mapping)> {
    let stored = projector.linear(name.trim_end_matches(".weight"), inputs, outputs)?;
    let matrix = stored.matrix;
    let mut row = vec![0.0f32; outputs];
    let mut values = vec![0.0f32; inputs * outputs];
    let map = projector.gguf().mapping();
    for input in 0..inputs {
        read_row(map, &matrix, input, &mut row);
        for (output, &value) in row.iter().enumerate() {
            values[output * inputs + input] = value;
        }
    }
    let (ty, bytes): (TensorType, Vec<u8>) = match matrix.ty {
        TensorType::F16 => (
            TensorType::F16,
            values
                .iter()
                .flat_map(|&v| f32_to_f16(v).to_le_bytes())
                .collect(),
        ),
        _ => (
            TensorType::F32,
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    };
    let row_bytes = ty.row_bytes(inputs).expect("whole rows");
    let linear = Linear {
        matrix: Matrix {
            ty,
            rows: outputs,
            cols: inputs,
            offset: 0,
            row_bytes,
        },
        first_row: 0,
        rows: outputs,
        bias: None,
    };
    Ok((linear, Mapping::from_vec(bytes)))
}

/// The id of the rows an image makes: the image's, and the projector's, so
/// that another encoder's rows of the same image are told apart.
pub(crate) fn media_id(projector: &Projector, image: &Image) -> u64 {
    let file = projector.gguf();
    let kind = file.get_str("clip.projector_type").unwrap_or("");
    let mut id = image.id() ^ crate::model::hash_bytes(kind.as_bytes());
    id ^= (file.tensors().len() as u64).rotate_left(17);
    id ^= (file.mapping().len() as u64).rotate_left(41);
    crate::model::hash_bytes(&id.to_le_bytes())
}
