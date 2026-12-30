//! Invalidate cached model sessions when a verified Hub snapshot changes.
use crate::PinnedManifest;
use anyhow::{Context, Result, ensure};
use std::{
    path::{Path, PathBuf},
    time::SystemTime,
};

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
        ensure!(meta.is_file(), "model resource is not a regular file");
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
pub(crate) struct Snapshot {
    cache: PathBuf,
    files: Vec<FileStamp>,
}

impl Snapshot {
    pub(crate) fn is_current(&self, cache: &Path, manifest: PinnedManifest) -> bool {
        cache == self.cache && Self::read(cache, manifest).is_ok_and(|current| current == *self)
    }

    // Re-resolve snapshot links on each call so a replaced link invalidates
    // the session even if the old blob still exists.
    pub(crate) fn read(cache: &Path, manifest: PinnedManifest) -> Result<Self> {
        let files = manifest
            .files
            .iter()
            .map(|file| {
                let target = manifest
                    .cached_path(cache, file.name)?
                    .with_context(|| format!("missing model file {}", file.name))?;
                let stamp = FileStamp::read(target)?;
                ensure!(
                    stamp.len == file.size,
                    "invalid model file size for {}",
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

#[cfg(all(test, feature = "transcription"))]
impl Snapshot {
    pub(crate) fn allocation(&self) -> *const () {
        self.files.as_ptr().cast()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PinnedFile;

    #[test]
    fn snapshot_detects_root_change_replacement_and_removal() -> Result<()> {
        let manifest = PinnedManifest {
            repo: "test/model",
            revision: "0123456789abcdef0123456789abcdef01234567",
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
        assert!(original.is_current(&cache, manifest));
        assert!(!original.is_current(&other, manifest));
        std::fs::File::options()
            .write(true)
            .open(&replacement)?
            .set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000))?;
        std::fs::remove_file(&file)?;
        assert!(!original.is_current(&cache, manifest));
        std::fs::rename(replacement, file)?;
        assert!(!original.is_current(&cache, manifest));
        Ok(())
    }
}
