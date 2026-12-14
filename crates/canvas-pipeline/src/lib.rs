//! Generation jobs and the engine boundary.
//! Planned craft-ai-core integration will align these jobs with the model contract.

mod engine;
mod job;

pub use engine::{Engine, EngineError, GenerateError, GeneratedImage, generate};
pub use job::{
    EditJob, EditMode, GenerationJob, GenerationKind, Inpaint, Outpaint, Region, Restyle, Size,
    TextToImage,
};
