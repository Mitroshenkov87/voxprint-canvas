//! Core settings and value types.
//! Planned craft-settings integration will provide settings storage.

pub mod error;
pub mod metadata;
pub mod output;
pub mod seed;
pub mod settings;

pub use error::CoreError;
pub use metadata::PictureMetadata;
pub use output::OutputFormat;
pub use seed::{Seed, SeedMode};
pub use settings::Settings;
