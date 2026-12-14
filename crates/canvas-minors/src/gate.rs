use crate::{Refusal, input_age, lora_preview, prompt_check};

#[derive(Clone, Copy, Debug, Default)]
pub struct Gate;

#[derive(Clone, Copy, Debug)]
pub struct TextToImageGateInput<'a> {
    pub prompt: &'a str,
    pub adult_content: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct EditGateInput<'a> {
    pub uploaded_photo: &'a [u8],
    pub adult_content: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct LoraImportGateInput<'a> {
    pub preview_image: &'a [u8],
}

impl Gate {
    pub fn check_text_to_image(&self, input: TextToImageGateInput<'_>) -> Result<(), Refusal> {
        prompt_check::enforce(input.prompt, input.adult_content)
    }

    pub fn check_edit(&self, input: EditGateInput<'_>) -> Result<(), Refusal> {
        if input.adult_content {
            input_age::enforce(input.uploaded_photo)?;
        }
        Ok(())
    }

    pub fn check_lora_import(&self, input: LoraImportGateInput<'_>) -> Result<(), Refusal> {
        lora_preview::enforce(input.preview_image)
    }
}
