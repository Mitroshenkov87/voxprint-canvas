use std::fmt;

use canvas_core::{PictureMetadata, Seed};
use canvas_minors::{EditGateInput, Gate, Refusal, TextToImageGateInput};

use crate::{GenerationJob, GenerationKind};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeneratedImage {
    pub encoded: Vec<u8>,
    pub seed: Seed,
    pub metadata: PictureMetadata,
}

pub trait Engine {
    fn generate(&self, job: &GenerationJob) -> Result<GeneratedImage, EngineError>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineError {
    pub message: String,
}

impl fmt::Display for EngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for EngineError {}

#[derive(Debug)]
pub enum GenerateError {
    Refused(Refusal),
    Engine(EngineError),
}

impl fmt::Display for GenerateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(refusal) => refusal.fmt(formatter),
            Self::Engine(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for GenerateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Refused(refusal) => Some(refusal),
            Self::Engine(error) => Some(error),
        }
    }
}

impl From<Refusal> for GenerateError {
    fn from(value: Refusal) -> Self {
        Self::Refused(value)
    }
}

impl From<EngineError> for GenerateError {
    fn from(value: EngineError) -> Self {
        Self::Engine(value)
    }
}

/// Runs the minors gate before handing the job to the engine.
pub fn generate(
    engine: &dyn Engine,
    gate: &Gate,
    job: &GenerationJob,
) -> Result<GeneratedImage, GenerateError> {
    match &job.kind {
        GenerationKind::TextToImage(text) => gate.check_text_to_image(TextToImageGateInput {
            prompt: &text.prompt,
            adult_content: job.adult_content,
        })?,
        GenerationKind::Edit(edit) => gate.check_edit(EditGateInput {
            uploaded_photo: &edit.input_image,
            adult_content: job.adult_content,
        })?,
    }

    engine.generate(job).map_err(GenerateError::from)
}
