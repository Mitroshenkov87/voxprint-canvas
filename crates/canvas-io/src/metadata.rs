use canvas_core::{OutputFormat, PictureMetadata};

use crate::IoError;

/// Embeds the seed in XMP/EXIF picture metadata.
pub fn embed_seed(
    encoded: &[u8],
    format: OutputFormat,
    metadata: &PictureMetadata,
) -> Result<Vec<u8>, IoError> {
    let _ = (encoded, format, metadata);
    todo!("embed the seed with craft-metadata")
}
