use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoraRecord {
    pub name: String,
    pub weights_path: PathBuf,
    pub preview_path: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct LoraLibrary {
    records: Vec<LoraRecord>,
}

impl LoraLibrary {
    pub fn from_installed(records: Vec<LoraRecord>) -> Self {
        Self { records }
    }

    pub fn records(&self) -> &[LoraRecord] {
        &self.records
    }

    pub fn import_from_mdl(&mut self, weights_path: &Path) -> std::io::Result<LoraRecord> {
        let _ = weights_path;
        todo!("import an installed MDL user LoRA")
    }
}
