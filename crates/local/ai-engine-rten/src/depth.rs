//! Depth Anything V2 Small on rten as a [`ModelRunner`] for `image.depth`: how near each part of
//! the picture is, as a 16-bit grayscale PNG the size of the picture, white the nearest and black
//! the farthest. The values are relative: they order the picture's surfaces, they are not
//! distances. An app uses them for effects that follow a surface's shape, such as text printed
//! on folded cloth.
//!
//! The request is a PNG or JPEG `source`; it takes no parameters. The answer travels inline,
//! under the shared inline limit ([`Limits::default`]), and is checked against it before it is
//! returned.
//!
//! The recipe is in `pipeline`. The file is the publisher's ONNX export, read as it is:
//! `depth-anything-v2-small.onnx` (Depth Anything V2 Small, Apache-2.0). The larger Depth
//! Anything V2 models are under a non-commercial licence and are not offered.

use std::path::Path;
use std::sync::Arc;

use craft_ai_core::{
    AiError, CapabilityId, CapabilitySpec, ErrorKind, InputRole, Limits, ModelId, ModelInfo,
    Output, Payload, Request,
};
use craft_ai_engine::{LoadedModel, ModelRunner, RunContext};
use png::{BitDepth, ColorType};
use rten::Model;
use rten_tensor::NdTensor;
use rten_tensor::prelude::*;

use crate::picture::decode_picture;
use crate::runner::ENGINE;
use crate::sam21::read_bounded;

pub(crate) mod pipeline;

/// The model id as the catalogue writes it (`NativeRoute`).
pub const MODEL: &str = "depth-anything-v2-small";
/// The file the client gives as the weights path.
pub const FILE: &str = "depth-anything-v2-small.onnx";

/// The largest file read: the export is 99 MB.
const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;

const CAPABILITY: &str = "image.depth";

/// Depth Anything V2 Small on the rten engine. It runs on the processor, on every system.
pub struct DepthRunner;

impl ModelRunner for DepthRunner {
    fn engine(&self) -> &str {
        ENGINE
    }

    /// `image.depth` from one required picture.
    fn model(&self) -> ModelInfo {
        let mut info = ModelInfo::new(model_id(), "Depth Anything V2 Small, built in");
        if let Ok(capability) = CapabilityId::parse(CAPABILITY) {
            info = info.with(
                CapabilitySpec::new(capability)
                    .accepting(InputRole::Source, 1)
                    .requiring(InputRole::Source),
            );
        }
        info
    }

    /// Loads the model when `weights` is `depth-anything-v2-small.onnx`.
    fn load(&self, weights: &Path) -> Result<Box<dyn LoadedModel>, AiError> {
        let named = weights
            .file_name()
            .is_some_and(|n| n == std::ffi::OsStr::new(FILE));
        if !named || !weights.is_file() {
            return Err(AiError::unsupported(
                "Depth Anything V2 Small needs depth-anything-v2-small.onnx. Open Set up AI to download it.",
            ));
        }
        let bytes = read_bounded(weights, MAX_FILE_BYTES).map_err(|e| match e {
            Some(e) => failed("could not be read", e),
            None => not_this_model(),
        })?;
        let model = Model::load(bytes).map_err(|e| failed("could not be loaded", e))?;
        Ok(Box::new(Loaded { model: Rten(model) }))
    }
}

/// The model id, from a literal that always parses.
#[allow(clippy::expect_used)] // `depth-anything-v2-small` is a valid id: a literal that cannot fail
fn model_id() -> ModelId {
    ModelId::new(MODEL).expect("depth-anything-v2-small is a valid model id")
}

fn failed(what: &str, e: impl std::fmt::Display) -> AiError {
    AiError::new(
        ErrorKind::Provider,
        format!("Depth Anything V2 Small {what}: {e}"),
    )
}

fn not_this_model() -> AiError {
    AiError::unsupported(
        "This file is not the Depth Anything V2 Small model Craft AI expects. Open Set up AI to download it again.",
    )
}

/// The graph loaded by rten.
pub(crate) struct Rten(Model);

impl pipeline::DepthModel for Rten {
    fn depth(&mut self, input: Vec<f32>, h: usize, w: usize) -> Result<Vec<f32>, AiError> {
        if input.len() != 3 * h * w {
            return Err(AiError::invalid("A model input of the wrong size."));
        }
        let x = NdTensor::from_data([1, 3, h, w], input);
        let out = self
            .0
            .run_one(x.view().into(), None)
            .map_err(|e| failed("failed", e))?;
        let t: NdTensor<f32, 3> = out.try_into().map_err(|_| not_this_model())?;
        if t.shape() != [1, h, w] {
            return Err(not_this_model());
        }
        Ok(t.to_vec())
    }
}

/// The model in memory, behind the recipe.
pub(crate) struct Loaded<M: pipeline::DepthModel> {
    model: M,
}

impl<M: pipeline::DepthModel> Loaded<M> {
    /// Wraps a model.
    #[cfg(test)]
    pub(crate) fn new(model: M) -> Self {
        Self { model }
    }
}

impl<M: pipeline::DepthModel + Send + 'static> LoadedModel for Loaded<M> {
    /// Decodes the picture, runs the recipe, and returns the depth as a 16-bit grayscale PNG the
    /// size of the picture as a person sees it.
    fn run(&mut self, request: &Request, ctx: &RunContext) -> Result<Vec<Output>, AiError> {
        let Some(source) = request
            .inputs
            .iter()
            .find(|i| i.role == InputRole::Source)
            .map(|i| &i.payload)
        else {
            return Err(AiError::invalid("A picture is needed."));
        };
        let Payload::Inline { data, .. } = source else {
            return Err(AiError::unsupported(
                "Depth Anything V2 Small needs the picture itself, not a link to it.",
            ));
        };
        let picture = decode_picture(data)?;
        ctx.check_cancelled()?;
        ctx.notice("Measuring how near each part of the picture is.");
        let depth = pipeline::depth(
            &picture.bytes,
            picture.width,
            picture.height,
            &mut self.model,
        )?;
        drop(picture.bytes);
        ctx.check_cancelled()?;
        let png = encode_depth(&depth, picture.width, picture.height)?;
        drop(depth);
        Ok(vec![answer(png, &Limits::default())?])
    }
}

/// Depth 0..1 per pixel as a 16-bit grayscale PNG (white is the nearest).
pub fn encode_depth(depth: &[f32], width: usize, height: usize) -> Result<Vec<u8>, AiError> {
    /// Turns any encoder or size-conversion error into an internal "could not be saved" error.
    fn fail<E>(_: E) -> AiError {
        AiError::new(ErrorKind::Internal, "The depth map could not be saved.")
    }
    if depth.len() != width * height {
        return Err(fail(()));
    }
    // PNG stores 16-bit samples big-endian.
    let samples: Vec<u8> = depth
        .iter()
        .flat_map(|d| ((d.clamp(0.0, 1.0) * 65535.0).round() as u16).to_be_bytes())
        .collect();
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(
        &mut out,
        u32::try_from(width).map_err(fail)?,
        u32::try_from(height).map_err(fail)?,
    );
    encoder.set_color(ColorType::Grayscale);
    encoder.set_depth(BitDepth::Sixteen);
    let mut writer = encoder.write_header().map_err(fail)?;
    writer.write_image_data(&samples).map_err(fail)?;
    writer.finish().map_err(fail)?;
    Ok(out)
}

/// The depth map as the one output, refused in words if it is over the inline limit.
fn answer(png: Vec<u8>, limits: &Limits) -> Result<Output, AiError> {
    let size = png.len();
    let payload = Payload::inline("image/png", png)?;
    payload.check(limits).map_err(|_| {
        AiError::invalid(format!(
            "The depth map is {size} bytes, over the {} byte limit for an answer. Try a smaller picture.",
            limits.max_inline_bytes
        ))
    })?;
    Ok(Output {
        payload,
        label: None,
    })
}

/// This runner, for [`crate::runners`].
pub(crate) fn runner() -> Arc<dyn ModelRunner> {
    Arc::new(DepthRunner)
}

#[cfg(test)]
mod tests;
