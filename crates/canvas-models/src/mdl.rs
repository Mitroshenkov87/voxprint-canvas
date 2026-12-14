use std::path::{Path, PathBuf};

use crate::lora::LoraRecord;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MdlLayout {
    root: PathBuf,
}

impl MdlLayout {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Reads user LoRAs already installed by MDL. Canvas does not download models.
    pub fn installed_user_loras(&self) -> std::io::Result<Vec<LoraRecord>> {
        todo!("read the MDL user LoRA layout")
    }
}
