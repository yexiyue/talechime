//! Bounded synthesis protocol. Incompatible revisions fail before executing a command.
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const VERSION: u16 = 4;
pub(super) const MAX_REPLY: usize = 2 * 1024 * 1024;
pub const MAX_FRAME: usize = 64 * 1024;
pub const MAX_PCM_BYTES: usize = 64 * 1024 * 1024;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub version: u16,
    pub id: u32,
    pub command: Command,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    Probe,
    Load {
        key: ModelKey,
        hub_cache: PathBuf,
        readback: bool,
    },
    Install {
        id: String,
        digest: String,
    },
    Synthesize {
        unit: Synthesis,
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
    Available {
        models: Vec<ModelKey>,
    },
    Loaded {
        capabilities: Box<crate::Capabilities>,
        readback: bool,
    },
    Installed {
        voice: String,
        capabilities: Box<crate::Capabilities>,
    },
    /// The JSON header is followed immediately by exactly `count` LE f32 samples.
    Audio {
        sample_rate: u32,
        count: u32,
        #[serde(skip)]
        samples: Vec<f32>,
    },
    Closed,
    Failed {
        reason: Failure,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Failure {
    RegistryFailed,
    DeviceUnavailable,
    ModelUnavailable,
    UnexpectedCommand,
    InstallationFailed,
    SynthesisFailed,
    InvalidPcm,
    AudioLimit,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelKey {
    pub backend: String,
    pub model: String,
    pub revision: String,
    pub text_revision: String,
}

impl ModelKey {
    /// Compare both the model files and the text processing used for saved audio.
    pub fn resolve(registry: &crate::Registry, backend: &str, model: &str) -> anyhow::Result<Self> {
        let resolved = registry.resolve(backend, Some(model))?;
        Ok(Self {
            backend: backend.into(),
            model: model.into(),
            revision: resolved.revision().into(),
            text_revision: resolved.text_semantics_revision().into(),
        })
    }
}

/// Model-independent, already planned input. Never include paths to reference recordings.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Synthesis {
    pub(super) text: String,
    pub(super) voice: String,
    pub(super) style: Option<String>,
    pub(super) planned: bool,
    seed: Option<u64>,
    params: std::collections::BTreeMap<String, crate::ParamValue>,
    verification: crate::VerificationOptions,
}

impl Synthesis {
    pub fn new(
        text: &str,
        voice: &str,
        style: Option<String>,
        planned: bool,
        options: crate::SynthesisOptions,
    ) -> Self {
        Self {
            text: text.into(),
            voice: voice.into(),
            style,
            planned,
            seed: match options.seed {
                crate::SeedPolicy::Auto => None,
                crate::SeedPolicy::Pinned(seed) => Some(seed),
            },
            params: options
                .params
                .iter()
                .map(|(name, value)| (name.to_owned(), value.clone()))
                .collect(),
            verification: options.verification,
        }
    }

    pub(super) fn options(&self) -> crate::SynthesisOptions {
        let mut options = crate::SynthesisOptions {
            verification: self.verification.clone(),
            seed: self.seed.map(crate::SeedPolicy::Pinned).unwrap_or_default(),
            ..Default::default()
        };
        for (name, value) in &self.params {
            options.params.insert(name, value.clone());
        }
        options
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesis_round_trip_preserves_typed_options() -> anyhow::Result<()> {
        let mut original = crate::SynthesisOptions {
            seed: crate::SeedPolicy::Pinned(u64::MAX),
            ..Default::default()
        };
        original
            .params
            .insert("temperature", crate::ParamValue::Float(0.65));
        original
            .params
            .insert("language", crate::ParamValue::Text("chinese".into()));
        original.verification.policy = crate::VerificationPolicy::Gate {
            max_retries: 1,
            strict_suspect: false,
        };
        original.verification.timeout_ms = 120_000;
        let unit = Synthesis::new(
            "测试",
            "fixed",
            Some("neutral".into()),
            true,
            original.clone(),
        );
        let unit: Synthesis = serde_json::from_slice(&serde_json::to_vec(&unit)?)?;
        assert!(unit.planned);
        assert_eq!(unit.voice, "fixed");
        assert_eq!(unit.style.as_deref(), Some("neutral"));
        assert_eq!(unit.options().seed, original.seed);
        assert_eq!(unit.options().params, original.params);
        assert_eq!(unit.options().verification, original.verification);
        Ok(())
    }
}
