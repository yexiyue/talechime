//! Offline single-model transcription, independent of synthesis and dual-model readback.
use crate::snapshot::Snapshot;
use crate::{PinnedFile, PinnedManifest};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::LazyLock,
};
#[cfg(feature = "asr")]
use talechime_backends::asr::SenseVoice;
use talechime_qwen3_asr::{AsrInference, TranscribeOptions};

struct Resources {
    repo: &'static str,
    revision: &'static str,
    files: Vec<PinnedFile>,
}

fn resources(json: &'static str) -> Resources {
    #[derive(Deserialize)]
    struct Entry<'a> {
        repo: &'a str,
        revision: &'a str,
        filename: &'a str,
        size: u64,
        sha256: &'a str,
    }

    let entries: Vec<Entry<'static>> =
        serde_json::from_str(json).expect("invalid embedded ASR manifest");
    let (repo, revision) = (entries[0].repo, entries[0].revision);
    let files = entries
        .into_iter()
        .map(|entry| {
            assert_eq!((entry.repo, entry.revision), (repo, revision));
            PinnedFile {
                name: entry.filename,
                size: entry.size,
                sha256: entry.sha256,
            }
        })
        .collect::<Vec<_>>();
    Resources {
        repo,
        revision,
        files,
    }
}

impl Resources {
    fn manifest(&'static self) -> PinnedManifest {
        PinnedManifest {
            repo: self.repo,
            revision: self.revision,
            files: &self.files,
        }
    }
}

/// Text and first detected language across non-silent segments.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Transcript {
    /// Recognized text in recording order.
    pub text: String,
    /// Empty if the recognizer reported no language.
    pub language: String,
}

trait Model: Sized {
    fn manifest() -> PinnedManifest;
    fn load_files(required: impl Fn(&str) -> Result<PathBuf>) -> Result<Self>;
    fn recognize(&mut self, samples: &[f32]) -> Result<Transcript>;
}

impl Model for AsrInference {
    fn manifest() -> PinnedManifest {
        static FILES: LazyLock<Resources> =
            LazyLock::new(|| resources(talechime_backends::QWEN_ASR_MANIFEST));
        FILES.manifest()
    }

    fn load_files(required: impl Fn(&str) -> Result<PathBuf>) -> Result<Self> {
        Ok(AsrInference::load_files(
            &required("config.json")?,
            &required("tokenizer.json")?,
            &required("model.safetensors")?,
            candle_core::Device::Cpu,
        )?)
    }

    fn recognize(&mut self, samples: &[f32]) -> Result<Transcript> {
        let result = self.transcribe_samples(
            samples,
            TranscribeOptions::default().with_max_new_tokens(512),
        )?;
        Ok(Transcript {
            text: result.text,
            language: result.language,
        })
    }
}

#[cfg(feature = "asr")]
impl Model for SenseVoice {
    fn manifest() -> PinnedManifest {
        static FILES: LazyLock<Resources> =
            LazyLock::new(|| resources(talechime_backends::asr::SENSEVOICE_MANIFEST));
        FILES.manifest()
    }

    fn load_files(required: impl Fn(&str) -> Result<PathBuf>) -> Result<Self> {
        Self::for_transcription(&required("model.int8.onnx")?, &required("tokens.txt")?)
    }

    fn recognize(&mut self, samples: &[f32]) -> Result<Transcript> {
        let result = self.transcribe_samples(samples)?;
        Ok(Transcript {
            text: result.text,
            language: sensevoice_language(&result.labels).to_owned(),
        })
    }
}

#[cfg(feature = "asr")]
fn sensevoice_language(labels: &[String]) -> &str {
    labels
        .iter()
        .find_map(|label| {
            let code = label.strip_prefix("<|")?.strip_suffix("|>")?;
            matches!(code, "zh" | "en" | "ja" | "ko" | "yue").then_some(code)
        })
        .unwrap_or_default()
}

struct Loaded<M> {
    snapshot: Snapshot,
    model: M,
}

impl<M: Model> Loaded<M> {
    fn open(cache: &Path) -> Result<Self> {
        let manifest = M::manifest();
        let snapshot = Snapshot::read(cache, manifest)?;
        let mut paths = HashMap::new();
        for file in manifest.files {
            let path = manifest
                .verified_path(cache, file.name)?
                .with_context(|| format!("missing or invalid ASR file {}", file.name))?;
            paths.insert(file.name, path);
        }
        let required = |name: &str| {
            paths
                .get(name)
                .cloned()
                .with_context(|| format!("missing ASR manifest entry {name}"))
        };
        let model = M::load_files(required)?;
        ensure!(
            snapshot == Snapshot::read(cache, manifest)?,
            "ASR snapshot changed while loading"
        );
        Ok(Self { snapshot, model })
    }

    fn transcribe(slot: &mut Option<Self>, cache: &Path, samples: &[f32]) -> Result<Transcript> {
        if let Some(loaded) = slot.as_ref()
            && !loaded.snapshot.is_current(cache, M::manifest())
        {
            *slot = None;
        }
        ensure!(
            samples.iter().all(|s| s.is_finite()),
            "non-finite ASR samples"
        );
        let mut output = Transcript::default();
        for chunk in samples.chunks(480_000) {
            if chunk.len() < 400 || chunk.iter().all(|s| s.abs() <= 1e-7) {
                continue;
            }
            let loaded = match &mut *slot {
                Some(loaded) => loaded,
                slot @ None => slot.insert(Loaded::open(cache)?),
            };
            let result = loaded.model.recognize(chunk)?;
            let text = result.text.trim();
            if !text.is_empty() {
                if !output.text.is_empty() {
                    output.text.push(' ');
                }
                output.text.push_str(text);
            }
            if output.language.is_empty() {
                output.language = result.language.trim().to_owned();
            }
        }
        Ok(output)
    }
}

/// Reusable Qwen3-ASR CPU recognizer.
/// Use on a blocking worker. No method downloads files.
#[derive(Default)]
pub struct QwenTranscriber {
    loaded: Option<Loaded<AsrInference>>,
}

impl QwenTranscriber {
    /// Fixed resources for explicit inspection and preparation.
    pub fn manifest() -> PinnedManifest {
        AsrInference::manifest()
    }

    /// Verify the pinned snapshot and load immediately, even without audio.
    pub fn load(cache: &Path) -> Result<Self> {
        Ok(Self {
            loaded: Some(Loaded::open(cache)?),
        })
    }

    /// Recognize mono 16 kHz PCM. A default session loads lazily on speech.
    /// A changed cache, link or file stamp requires full verification again.
    pub fn transcribe(&mut self, cache: &Path, samples: &[f32]) -> Result<Transcript> {
        Loaded::transcribe(&mut self.loaded, cache, samples)
    }
}

/// Reusable SenseVoiceSmall INT8 CPU recognizer with automatic language detection and ITN.
/// Use on a blocking worker. No method downloads files.
#[cfg(feature = "asr")]
#[derive(Default)]
pub struct SenseVoiceTranscriber {
    loaded: Option<Loaded<SenseVoice>>,
}

#[cfg(feature = "asr")]
impl SenseVoiceTranscriber {
    /// Fixed resources for explicit inspection and preparation.
    pub fn manifest() -> PinnedManifest {
        SenseVoice::manifest()
    }

    /// Verify the pinned snapshot and load immediately, even without audio.
    pub fn load(cache: &Path) -> Result<Self> {
        Ok(Self {
            loaded: Some(Loaded::open(cache)?),
        })
    }

    /// Recognize mono 16 kHz PCM. A default session loads lazily on speech.
    /// A changed cache, link or file stamp requires full verification again.
    pub fn transcribe(&mut self, cache: &Path, samples: &[f32]) -> Result<Transcript> {
        Loaded::transcribe(&mut self.loaded, cache, samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "asr")]
    #[test]
    fn sensevoice_uses_the_complete_readback_snapshot() {
        let manifest = crate::SenseVoiceTranscriber::manifest();
        assert_eq!(
            manifest.revision,
            talechime_backends::asr::SENSEVOICE_REVISION
        );
        let mut names: Vec<_> = manifest.files.iter().map(|file| file.name).collect();
        names.sort_unstable();
        assert_eq!(names, ["LICENSE", "model.int8.onnx", "tokens.txt"]);
    }

    #[cfg(feature = "asr")]
    #[test]
    fn sensevoice_offline_session_skips_silence_and_rejects_missing_files() -> Result<()> {
        fn assert_send<T: Send>() {}
        assert_send::<crate::SenseVoiceTranscriber>();
        let root = tempfile::tempdir()?;
        let cache = root.path();
        let mut session = crate::SenseVoiceTranscriber::default();
        for samples in [&[][..], &[0.25; 399], &[0.; 400], &[1e-7; 800]] {
            assert_eq!(session.transcribe(cache, samples)?, Transcript::default());
        }
        assert!(session.transcribe(cache, &[f32::NAN]).is_err());
        assert!(session.transcribe(cache, &[0.25; 400]).is_err());
        assert!(session.loaded.is_none());
        assert!(crate::SenseVoiceTranscriber::load(cache).is_err());
        assert!(cache.read_dir()?.next().is_none());
        Ok(())
    }

    #[cfg(feature = "asr")]
    #[test]
    fn sensevoice_language_ignores_emotion_event_and_itn_tags() {
        let labels = [
            "<|NEUTRAL|>",
            "<|Speech|>",
            "<|withitn|>",
            "<|yue|>",
            "<|en|>",
        ]
        .map(String::from);
        assert_eq!(sensevoice_language(&labels[..3]), "");
        assert_eq!(sensevoice_language(&labels), "yue");
    }

    #[test]
    fn lazy_session_needs_no_model_for_silence() -> Result<()> {
        fn assert_send<T: Send>() {}
        assert_send::<QwenTranscriber>();
        let root = tempfile::tempdir()?;
        let mut session = QwenTranscriber::default();
        assert_eq!(
            session.transcribe(root.path(), &[0.; 400])?,
            Transcript::default()
        );
        assert!(session.transcribe(root.path(), &[0.25; 400]).is_err());
        assert!(session.loaded.is_none());
        Ok(())
    }

    #[test]
    #[ignore = "uses an existing verified Qwen3-ASR cache, never downloads"]
    fn cached_session_reuses_weights_and_releases_on_cache_change() -> Result<()> {
        let cache = PathBuf::from(
            std::env::var_os("TALECHIME_TEST_HUB").context("set TALECHIME_TEST_HUB")?,
        );
        let mut session = QwenTranscriber::load(&cache)?;
        let samples = vec![0.001; 8000];
        for _ in 0..2 {
            // A stable snapshot must retain its allocation across both calls.
            let before = session.loaded.as_ref().unwrap().snapshot.allocation();
            session.transcribe(&cache, &samples)?;
            assert_eq!(
                session.loaded.as_ref().unwrap().snapshot.allocation(),
                before
            );
        }
        let empty = tempfile::tempdir()?;
        assert!(session.transcribe(empty.path(), &samples).is_err());
        assert!(session.loaded.is_none());
        Ok(())
    }
}
