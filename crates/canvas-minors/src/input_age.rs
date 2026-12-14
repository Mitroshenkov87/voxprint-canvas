//! Face detection and apparent-age estimation for uploaded photos in an 18+
//! edit. Only a person who looks clearly under 18 is refused.

use crate::{CheckError, Refusal};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputAgeAssessment {
    pub person_detected: bool,
    pub clearly_under_18: bool,
}

pub fn assess(uploaded_photo: &[u8]) -> Result<InputAgeAssessment, CheckError> {
    let _ = uploaded_photo;
    todo!("detect faces and estimate apparent age")
}

pub fn enforce(uploaded_photo: &[u8]) -> Result<(), Refusal> {
    match assess(uploaded_photo) {
        Ok(assessment) if assessment.person_detected && assessment.clearly_under_18 => Err(Refusal),
        Ok(_) => Ok(()),
        Err(_) => Err(Refusal),
    }
}
