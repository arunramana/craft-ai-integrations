//! Edit graphs: one picture and an instruction in, the edited picture out. The picture loads
//! through a `LoadImage` node (for example as the reference image of a FLUX.2 klein edit graph),
//! and the request's source image replaces the file saved in the graph.
use super::{Binding, Workflow};
use craft_ai_core::{AiError, capability::CapabilityId};
use serde_json::Value;

impl Workflow {
    /// Import an `image.edit` graph with its picture mapped: a text prompt and one source image
    /// in, one image out. The source must map to a ComfyUI image loader and feed the output, like
    /// a selection source, and every request must then carry the image.
    pub fn import_edit(
        id: &str,
        graph: Value,
        prompt: Binding,
        output_node: &str,
        source: Binding,
    ) -> Result<Self, AiError> {
        let mut workflow =
            Self::import_with_source(id, "image.generate", graph, prompt, output_node, source)?;
        workflow.capability = CapabilityId::parse("image.edit")
            .map_err(|_| AiError::invalid("invalid edit capability"))?;
        Ok(workflow)
    }
}
