//! Minors protection for generation, editing and LoRA import.
//!
//! In sexual or 18+ context, do not generate, edit, train on or process visual material in which a person looks clearly under 18, judged from the image itself. Nothing else is limited.

pub mod adult_direction;
pub mod input_age;
pub mod lora_preview;
pub mod prompt_check;
pub mod writer_guidance;

mod gate;

pub use gate::{EditGateInput, Gate, LoraImportGateInput, TextToImageGateInput};

use std::fmt;

pub const REFUSAL_MESSAGE: &str = "This request cannot be completed.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal;

impl fmt::Display for Refusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(REFUSAL_MESSAGE)
    }
}

impl std::error::Error for Refusal {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckError {
    pub check: &'static str,
}

impl CheckError {
    pub const fn new(check: &'static str) -> Self {
        Self { check }
    }
}

impl fmt::Display for CheckError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} cannot run", self.check)
    }
}

impl std::error::Error for CheckError {}
