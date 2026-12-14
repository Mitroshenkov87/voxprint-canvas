pub const MODEL_PACK_ID: &str = "z-image-turbo-fp8";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelPackDescriptor {
    pub id: &'static str,
    pub display_name: &'static str,
}

pub const MODEL_PACK: ModelPackDescriptor = ModelPackDescriptor {
    id: MODEL_PACK_ID,
    display_name: "Z-Image Turbo FP8",
};
