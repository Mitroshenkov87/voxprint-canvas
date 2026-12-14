//! Model pack descriptors and MDL-installed LoRA access.
//! Planned craft-ai-core integration will provide the model and job contract.

pub mod lora;
pub mod mdl;
pub mod pack;

pub use lora::{LoraLibrary, LoraRecord};
pub use mdl::MdlLayout;
pub use pack::{MODEL_PACK, MODEL_PACK_ID, ModelPackDescriptor};
