//! Adult prompt direction stops a line for a stated age under 18 or youth
//! wording. This is minors protection only.

use crate::{CheckError, Refusal};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectionAssessment {
    pub under_18_or_youth_wording: bool,
}

pub fn assess(line: &str) -> Result<DirectionAssessment, CheckError> {
    let _ = line;
    todo!("assess age statements and youth wording")
}

pub fn enforce(line: &str) -> Result<(), Refusal> {
    match assess(line) {
        Ok(assessment) if assessment.under_18_or_youth_wording => Err(Refusal),
        Ok(_) => Ok(()),
        Err(_) => Err(Refusal),
    }
}
