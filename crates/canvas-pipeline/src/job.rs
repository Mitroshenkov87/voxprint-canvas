use canvas_core::{OutputFormat, SeedMode};
use canvas_models::{MODEL_PACK, ModelPackDescriptor};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerationJob {
    pub kind: GenerationKind,
    pub seed_mode: SeedMode,
    pub output_format: OutputFormat,
    pub write_metadata: bool,
    pub adult_content: bool,
}

impl GenerationJob {
    pub const fn model_pack(&self) -> ModelPackDescriptor {
        MODEL_PACK
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GenerationKind {
    TextToImage(TextToImage),
    Edit(EditJob),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextToImage {
    pub prompt: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditJob {
    pub prompt: String,
    pub input_image: Vec<u8>,
    pub mode: EditMode,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EditMode {
    Restyle(Restyle),
    Inpaint(Inpaint),
    Outpaint(Outpaint),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Restyle {
    pub strength_percent: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inpaint {
    pub region: Region,
    pub region_refine: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outpaint {
    pub target_size: Size,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub width: u32,
    pub height: u32,
}
