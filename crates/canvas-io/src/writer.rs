use std::fmt;
use std::path::Path;

use canvas_core::{OutputFormat, PictureMetadata};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageWriter {
    pub format: OutputFormat,
    pub write_metadata: bool,
}

impl Default for ImageWriter {
    fn default() -> Self {
        Self {
            format: OutputFormat::Webp,
            write_metadata: false,
        }
    }
}

impl ImageWriter {
    /// Writes WebP by default and uses JPEG as the fallback format.
    pub fn write(
        &self,
        destination: &Path,
        encoded: &[u8],
        metadata: &PictureMetadata,
    ) -> Result<(), IoError> {
        let _ = (destination, encoded, metadata);
        todo!("encode and atomically write the picture")
    }
}

#[derive(Debug)]
pub enum IoError {
    Encode(OutputFormat),
    Metadata(String),
    Write(std::io::Error),
}

impl fmt::Display for IoError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encode(format) => write!(formatter, "could not encode {format:?}"),
            Self::Metadata(message) => write!(formatter, "could not write metadata: {message}"),
            Self::Write(error) => write!(formatter, "could not write picture: {error}"),
        }
    }
}

impl std::error::Error for IoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Write(error) => Some(error),
            _ => None,
        }
    }
}
