//! Qwen3Guard-Gen-0.6B prompt reading for text-to-image, restricted to minors
//! categories and applied only when the adult toggle is on or the guard reads
//! the prompt as sexual.

use crate::{CheckError, Refusal};

pub const GUARD_MODEL_ID: &str = "Qwen3Guard-Gen-0.6B";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptAssessment {
    pub sexual_context: bool,
    pub clearly_under_18: bool,
}

pub fn assess(prompt: &str, adult_content: bool) -> Result<PromptAssessment, CheckError> {
    let _ = (prompt, adult_content);
    todo!("run the minors-only prompt assessment")
}

pub fn enforce(prompt: &str, adult_content: bool) -> Result<(), Refusal> {
    match assess(prompt, adult_content) {
        Ok(assessment)
            if (adult_content || assessment.sexual_context) && assessment.clearly_under_18 =>
        {
            Err(Refusal)
        }
        Ok(_) => Ok(()),
        Err(_) => Err(Refusal),
    }
}
