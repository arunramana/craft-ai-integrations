//! Depth Anything V2 Small for Surface depth, run by the built-in rten engine. The recipe is in
//! `craft-ai-engine-rten`'s `depth` module.

use crate::recipe::{Licence, LocalRecipe, ModelFile, NativeRoute, Source};

/// The publisher's ONNX export at a pinned revision, read as it is: no conversion, nothing hosted
/// by us.
fn depth_anything_files() -> Vec<ModelFile> {
    vec![ModelFile {
        folder: "depth_anything".to_owned(),
        filename: "depth-anything-v2-small.onnx".to_owned(),
        size_bytes: 99_060_839,
        sha256: "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c".to_owned(),
        source: Source::HuggingFace {
            repo: "onnx-community/depth-anything-v2-small".to_owned(),
            file: "onnx/model.onnx".to_owned(),
            revision: Some("4472b7362082ad9968fee890ca0f1e5aca36b93d".to_owned()),
        },
        licence: Licence {
            name: "Apache-2.0, ONNX conversion".to_owned(),
            url: Some("https://huggingface.co/depth-anything/Depth-Anything-V2-Small".to_owned()),
            accept_required: false,
            note: Some(
                "This file is an ONNX conversion of the Depth Anything V2 Small weights, which their authors release under Apache 2.0. The larger Depth Anything V2 models are non-commercial and are not offered."
                    .to_owned(),
            ),
        },
    }]
}

/// Depth Anything V2 Small for Surface depth, built in only (rten, on the processor).
pub(super) fn depth_anything() -> LocalRecipe {
    LocalRecipe {
        label: "Depth Anything V2 Small".to_owned(),
        usable: true,
        workflow: "depth-anything-v2-small-depth".to_owned(),
        comfyui: false,
        models: Vec::new(),
        packs: Vec::new(),
        min_vram_mb: None,
        native: vec![NativeRoute {
            provider: "rten".to_owned(),
            model: "depth-anything-v2-small".to_owned(),
            label: "Depth Anything V2 Small, built in (on the processor)".to_owned(),
            models: depth_anything_files(),
            note: Some(
                "Relative depth: it orders the picture's surfaces, it does not measure distances. About a second for a 1280 × 850 picture on one Windows PC."
                    .to_owned(),
            ),
            fast_on_processor: true,
        }],
        components: Vec::new(),
    }
}
