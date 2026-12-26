//! Offline Qwen3-ASR transcription, independent of synthesis and dual-model readback.
use crate::{PinnedFile, PinnedManifest};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    path::{Path, PathBuf},
    sync::LazyLock,
    time::SystemTime,
};
use talechime_qwen3_asr::{AsrInference, TranscribeOptions};

struct Resources {
    repo: &'static str,
    revision: &'static str,
    files: Vec<PinnedFile>,
}

static RESOURCES: LazyLock<Resources> = LazyLock::new(|| {
    #[derive(Deserialize)]
    struct Entry<'a> {
        repo: &'a str,
        revision: &'a str,
        filename: &'a str,
        size: u64,
        sha256: &'a str,
    }

    let entries: Vec<Entry<'static>> = serde_json::from_str(talechime_backends::QWEN_ASR_MANIFEST)
        .expect("invalid embedded Qwen3-ASR manifest");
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
});

/// Text and first detected language across non-silent segments.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Transcript {
    /// Recognized text in recording order.
    pub text: String,
    /// Empty if the recognizer reported no language.
    pub language: String,
}

#[derive(Debug, PartialEq, Eq)]
struct FileStamp {
    target: PathBuf,
    len: u64,
    modified: SystemTime,
    created: Option<SystemTime>,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

impl FileStamp {
    fn read(target: PathBuf) -> Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        let meta = target.metadata()?;
        Ok(Self {
            target,
            len: meta.len(),
            modified: meta.modified()?,
            created: meta.created().ok(),
            #[cfg(unix)]
            identity: (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()),
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Snapshot {
    cache: PathBuf,
    files: Vec<FileStamp>,
}

impl Snapshot {
    // Re-resolve snapshot links on each call so a replaced link invalidates
    // the session even if the old blob still exists.
    fn read(cache: &Path, manifest: PinnedManifest) -> Result<Self> {
        let files = manifest
            .files
            .iter()
            .map(|file| {
                let target = manifest
                    .cached_path(cache, file.name)?
                    .with_context(|| format!("missing ASR file {}", file.name))?;
                let stamp = FileStamp::read(target)?;
                ensure!(
                    stamp.len == file.size,
                    "invalid ASR file size for {}",
                    file.name
                );
                Ok(stamp)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            cache: cache.to_owned(),
            files,
        })
    }
}

struct Loaded {
    snapshot: Snapshot,
    model: AsrInference,
}

impl Loaded {
    fn open(cache: &Path) -> Result<Self> {
        let manifest = QwenTranscriber::manifest();
        let snapshot = Snapshot::read(cache, manifest)?;
        let mut paths = std::collections::HashMap::new();
        for file in manifest.files {
            let path = manifest
                .verified_path(cache, file.name)?
                .with_context(|| format!("missing or invalid ASR file {}", file.name))?;
            paths.insert(file.name, path);
        }
        let required = |name: &str| {
            paths
                .get(name)
                .with_context(|| format!("missing ASR manifest entry {name}"))
        };
        let model = AsrInference::load_files(
            required("config.json")?,
            required("tokenizer.json")?,
            required("model.safetensors")?,
            candle_core::Device::Cpu,
        )?;
        ensure!(
            snapshot == Snapshot::read(cache, manifest)?,
            "ASR snapshot changed while loading"
        );
        Ok(Self { snapshot, model })
    }
}

/// Reusable CPU recognizer. Use on a blocking worker. No method downloads files.
#[derive(Default)]
pub struct QwenTranscriber {
    loaded: Option<Loaded>,
}

impl QwenTranscriber {
    /// Fixed resources for explicit inspection and preparation.
    pub fn manifest() -> PinnedManifest {
        PinnedManifest {
            repo: RESOURCES.repo,
            revision: RESOURCES.revision,
            files: &RESOURCES.files,
        }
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
        if let Some(loaded) = &self.loaded
            && (cache != loaded.snapshot.cache
                || !Snapshot::read(cache, QwenTranscriber::manifest())
                    .is_ok_and(|s| s == loaded.snapshot))
        {
            self.loaded = None;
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
            let loaded = match &mut self.loaded {
                Some(loaded) => loaded,
                slot @ None => slot.insert(Loaded::open(cache)?),
            };
            let result = loaded
                .model
                .transcribe_samples(chunk, TranscribeOptions::default().with_max_new_tokens(512))?;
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

#[cfg(test)]
mod tests {
    use super::*;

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
            let before = session.loaded.as_ref().unwrap().snapshot.files.as_ptr();
            session.transcribe(&cache, &samples)?;
            assert_eq!(
                session.loaded.as_ref().unwrap().snapshot.files.as_ptr(),
                before
            );
        }
        let empty = tempfile::tempdir()?;
        assert!(session.transcribe(empty.path(), &samples).is_err());
        assert!(session.loaded.is_none());
        Ok(())
    }

    #[test]
    fn snapshot_detects_root_change_replacement_and_removal() -> Result<()> {
        let manifest = PinnedManifest {
            repo: "test/model",
            revision: QwenTranscriber::manifest().revision,
            files: &[PinnedFile {
                name: "config.json",
                size: 2,
                sha256: "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
            }],
        };
        let root = tempfile::tempdir()?;
        let create = |cache: &Path| -> Result<PathBuf> {
            let dir = cache
                .join("models--test--model/snapshots")
                .join(manifest.revision);
            std::fs::create_dir_all(&dir)?;
            let file = dir.join("config.json");
            std::fs::write(&file, b"{}")?;
            Ok(file)
        };
        let cache = root.path().join("a");
        let other = root.path().join("b");
        let file = create(&cache)?;
        let replacement = create(&other)?;
        let original = Snapshot::read(&cache, manifest)?;
        assert_eq!(original, Snapshot::read(&cache, manifest)?);
        assert_ne!(original, Snapshot::read(&other, manifest)?);
        std::fs::File::options()
            .write(true)
            .open(&replacement)?
            .set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000))?;
        std::fs::remove_file(&file)?;
        assert!(Snapshot::read(&cache, manifest).is_err());
        std::fs::rename(replacement, file)?;
        assert_ne!(original, Snapshot::read(&cache, manifest)?);
        Ok(())
    }
}
