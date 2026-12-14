//! Apparent-age check for LoRA preview images before import.

use crate::{CheckError, Refusal};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreviewAssessment {
    pub person_detected: bool,
    pub clearly_under_18: bool,
}

pub fn assess(preview_image: &[u8]) -> Result<PreviewAssessment, CheckError> {
    let _ = preview_image;
    todo!("check apparent age in a LoRA preview")
}

pub fn enforce(preview_image: &[u8]) -> Result<(), Refusal> {
    match assess(preview_image) {
        Ok(assessment) if assessment.person_detected && assessment.clearly_under_18 => Err(Refusal),
        Ok(_) => Ok(()),
        Err(_) => Err(Refusal),
    }
}
