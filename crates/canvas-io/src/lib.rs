//! Picture output and metadata embedding.
//! Planned craft-atomic integration will provide crash-safe writes.
//! Planned craft-webp and craft-jpeg integration will provide the containers.
//! Planned craft-metadata integration will write the XMP/EXIF seed field.
//! Planned craft-image-codecs integration will decode uploaded images.

pub mod metadata;
pub mod writer;

pub use writer::{ImageWriter, IoError};
