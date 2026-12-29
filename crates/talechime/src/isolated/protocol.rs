//! Bounded synthesis protocol. Both endpoints ship together.
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const VERSION: u16 = 1;
pub const MAX_FRAME: usize = 64 * 1024;
pub const MAX_PCM_BYTES: usize = 64 * 1024 * 1024;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request<T> {
    pub version: u16,
    pub id: u32,
    pub command: Command<T>,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command<T> {
    Probe,
    Load {
        backend: String,
        model: String,
        hub_cache: PathBuf,
        voices: PathBuf,
    },
    Synthesize {
        unit: T,
    },
    Shutdown,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Reply {
    pub version: u16,
    pub id: u32,
    pub outcome: Outcome,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum Outcome {
    Available { models: Vec<ModelKey> },
    Loaded,
    Audio,
    Closed,
    Failed { reason: Failure },
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Failure {
    RegistryFailed,
    DeviceUnavailable,
    ModelUnavailable,
    UnexpectedCommand,
    SynthesisFailed,
    OutputFailed,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelKey {
    pub backend: String,
    pub model: String,
}
