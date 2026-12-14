use crate::{OutputFormat, SeedMode};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    /// Switches adult photo direction and supplies the 18+ context signal to
    /// the minors block. It never refuses anything, adds no prompt prefix and
    /// no negative prompt.
    pub adult_content: bool,
    /// Writes picture metadata, including the seed, when enabled.
    pub write_metadata: bool,
    pub output_format: OutputFormat,
    pub seed_mode: SeedMode,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            adult_content: false,
            write_metadata: false,
            output_format: OutputFormat::Webp,
            seed_mode: SeedMode::Random,
        }
    }
}
