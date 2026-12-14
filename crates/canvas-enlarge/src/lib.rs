//! Client for the external voxprint-enlarge-cli program.
//! Canvas locates the binary, supplies stable arguments and spawns it.

use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;
use std::process::Child;

pub const BINARY_NAME: &str = "voxprint-enlarge-cli";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale {
    TwoK,
    FourK,
}

impl Scale {
    pub const fn argument(self) -> &'static str {
        match self {
            Self::TwoK => "2k",
            Self::FourK => "4k",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnlargeRequest {
    pub input: PathBuf,
    pub output: PathBuf,
    pub scale: Scale,
}

#[derive(Clone, Debug)]
pub struct EnlargeClient {
    binary: PathBuf,
}

impl EnlargeClient {
    pub fn find() -> Result<Self, EnlargeError> {
        todo!("locate voxprint-enlarge-cli on PATH")
    }

    pub fn build_args(request: &EnlargeRequest) -> Vec<OsString> {
        vec![
            OsString::from("--input"),
            request.input.as_os_str().to_owned(),
            OsString::from("--output"),
            request.output.as_os_str().to_owned(),
            OsString::from("--scale"),
            OsString::from(request.scale.argument()),
        ]
    }

    pub fn spawn(&self, request: &EnlargeRequest) -> Result<Child, EnlargeError> {
        let _ = (&self.binary, request);
        todo!("spawn voxprint-enlarge-cli")
    }
}

#[derive(Debug)]
pub enum EnlargeError {
    BinaryNotFound,
    Spawn(std::io::Error),
    Failed(Option<i32>),
}

impl fmt::Display for EnlargeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BinaryNotFound => write!(formatter, "{BINARY_NAME} was not found"),
            Self::Spawn(error) => write!(formatter, "could not spawn {BINARY_NAME}: {error}"),
            Self::Failed(code) => write!(formatter, "{BINARY_NAME} exited with status {code:?}"),
        }
    }
}

impl std::error::Error for EnlargeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spawn(error) => Some(error),
            _ => None,
        }
    }
}
