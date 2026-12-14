use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreError {
    InvalidSetting { field: &'static str, reason: String },
}

impl fmt::Display for CoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSetting { field, reason } => {
                write!(formatter, "invalid setting {field}: {reason}")
            }
        }
    }
}

impl std::error::Error for CoreError {}
