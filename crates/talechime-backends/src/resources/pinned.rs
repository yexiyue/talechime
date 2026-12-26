//! Host-defined resources share the same validation, inventory and transfer as backends.
use super::{CacheInventory, Resource, ResourcePlan, scan_entries};
use crate::{ResourceInventory, ResourceStatus, downloads::Downloads};
use std::{
    io::Read,
    path::{Path, PathBuf},
};
#[cfg(test)]
use tokio::sync::mpsc;

/// An immutable repository-relative file and its expected contents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedFile {
    pub name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// A nonempty collection of files at one immutable Hub commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedManifest {
    pub repo: &'static str,
    pub revision: &'static str,
    pub files: &'static [PinnedFile],
}

/// Offline inventory and the exact subset eligible for confirmation.
pub struct PinnedScan {
    pub status: ResourceStatus,
    pub inventory: ResourceInventory,
    pub missing: Vec<PinnedFile>,
}

fn open(
    cache: &Path,
    entry: &Resource,
) -> anyhow::Result<Option<(PathBuf, std::io::Take<std::fs::File>)>> {
    let Some(path) = check_destinations(cache, entry)? else {
        return Ok(None);
    };
    let metadata = path.metadata()?;
    if !metadata.is_file() || metadata.len() != entry.size {
        return Ok(None);
    }
    let file = std::fs::File::open(&path)?.take(entry.size.saturating_add(1));
    Ok(Some((path, file)))
}

fn verified(
    cache: &Path,
    entry: &Resource,
    cancelled: impl Fn() -> bool,
) -> anyhow::Result<Option<PathBuf>> {
    let Some((path, mut file)) = open(cache, entry)? else {
        return Ok(None);
    };
    let digest = super::hash_file(&mut file, cancelled)?;
    Ok((digest == entry.sha256 && file.limit() == 1).then_some(path))
}

// Check the nearest existing ancestor even for a missing file. A dangling
// symlink must never be treated as a safe location for future writes.
fn checked(cache: &Path, path: &Path) -> anyhow::Result<Option<PathBuf>> {
    for candidate in path.ancestors().take_while(|p| *p != cache) {
        match candidate.canonicalize() {
            Ok(resolved) => {
                anyhow::ensure!(
                    resolved.starts_with(cache.canonicalize()?),
                    "resource outside Hub cache"
                );
                return Ok((candidate == path).then_some(resolved));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match candidate.symlink_metadata() {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e.into()),
                    Ok(_) => anyhow::bail!("unresolved Hub cache link"),
                }
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(None)
}

pub(super) fn check_destinations(
    cache: &Path,
    entry: &Resource,
) -> anyhow::Result<Option<PathBuf>> {
    let repo = format!("models--{}", entry.repo.replace('/', "--"));
    checked(cache, &cache.join(&repo).join("blobs"))?;
    checked(cache, &cache.join(".locks").join(&repo))?;
    checked(
        cache,
        &cache
            .join(repo)
            .join("snapshots")
            .join(&entry.revision)
            .join(&entry.filename),
    )
}

impl PinnedManifest {
    fn entry(self, file: PinnedFile) -> Resource {
        Resource {
            path: file.name.into(),
            repo: self.repo.into(),
            revision: self.revision.into(),
            filename: file.name.into(),
            size: file.size,
            sha256: file.sha256.into(),
        }
    }

    pub(super) fn entries(self) -> Vec<Resource> {
        self.files.iter().map(|&file| self.entry(file)).collect()
    }

    async fn scan(self, cache: &Path) -> anyhow::Result<CacheInventory> {
        let cache = cache.to_owned();
        crate::resource_worker::run(move |control| {
            scan_entries(self.entries(), |entry| {
                control.check()?;
                verified(&cache, entry, || control.check().is_err())
            })
        })
        .await
    }

    /// Hash files off the calling thread without downloading or writing to the cache.
    pub async fn inspect(self, cache: &Path) -> anyhow::Result<PinnedScan> {
        let scan = self.scan(cache).await?;
        debug_assert_eq!(
            scan.first_missing.is_none(),
            scan.status == ResourceStatus::Ready
        );
        Ok(PinnedScan {
            status: scan.status,
            inventory: ResourceInventory {
                missing_bytes: scan.status.missing_bytes(),
                fingerprint: scan.fingerprint,
            },
            missing: self
                .files
                .iter()
                .copied()
                .filter(|file| !scan.paths.contains_key(file.name))
                .collect(),
        })
    }

    /// Freeze missing files and their download configuration together. The caller
    /// cannot substitute files or expand the plan between confirmation and use.
    pub async fn plan(self, downloads: &Downloads) -> anyhow::Result<ResourcePlan> {
        Ok(ResourcePlan::pinned(
            self.scan(downloads.cache_dir()).await?,
            downloads,
        ))
    }

    fn named(self, name: &str) -> anyhow::Result<Resource> {
        super::validate_entries(&self.entries())?;
        let file = self
            .files
            .iter()
            .find(|file| file.name == name)
            .ok_or_else(|| anyhow::anyhow!("unknown model resource"))?;
        Ok(self.entry(*file))
    }

    /// Check the cache boundary only. For loaders that verify the exact bytes they consume.
    pub fn cached_path(self, cache: &Path, name: &str) -> anyhow::Result<Option<PathBuf>> {
        check_destinations(cache, &self.named(name)?)
    }

    /// Resolve a single file offline, including size and digest verification.
    pub fn verified_path(self, cache: &Path, name: &str) -> anyhow::Result<Option<PathBuf>> {
        verified(cache, &self.named(name)?, || false)
    }

    /// Bound the read and verify the exact buffer passed to an in-memory loader.
    pub fn read_verified(self, cache: &Path, name: &str) -> anyhow::Result<Vec<u8>> {
        let entry = self.named(name)?;
        let (_, mut file) = open(cache, &entry)?
            .ok_or_else(|| anyhow::anyhow!("missing or truncated resource: {name}"))?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(usize::try_from(file.limit())?)?;
        file.read_to_end(&mut bytes)?;
        anyhow::ensure!(
            bytes.len() as u64 == entry.size
                && super::hash_file(&mut bytes.as_slice(), || false)? == entry.sha256,
            "invalid resource: {name}"
        );
        Ok(bytes)
    }

    /// Metadata-only planning hint. Does not verify file digests.
    pub fn present(self, cache: &Path) -> bool {
        super::validate_entries(&self.entries()).is_ok()
            && self.files.iter().all(|&file| {
                check_destinations(cache, &self.entry(file))
                    .ok()
                    .flatten()
                    .is_some_and(|path| crate::resource_state::entry_ready(&path, file.size))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    const A: PinnedFile = PinnedFile {
        name: "a",
        size: 3,
        sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    };
    const B: PinnedFile = PinnedFile {
        name: "nested/b",
        ..A
    };
    const MANIFEST: PinnedManifest = PinnedManifest {
        repo: "owner/model",
        revision: "0123456789012345678901234567890123456789",
        files: &[A, B],
    };

    fn snapshot(cache: &Path) -> PathBuf {
        cache
            .join("models--owner--model/snapshots")
            .join(MANIFEST.revision)
    }

    #[tokio::test]
    async fn offline_inventory_tracks_each_digest_and_preserves_the_confirmed_subset()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let downloads = Downloads::test(root.path());
        let cache = downloads.cache_dir();
        let dir = snapshot(cache);
        let empty = MANIFEST.inspect(cache).await?;
        assert_eq!(empty.missing, [A, B]);
        assert!(!dir.exists());
        fs::create_dir_all(dir.join("nested"))?;
        fs::write(dir.join(A.name), b"abc")?;
        fs::write(dir.join(B.name), b"bad")?;
        assert!(MANIFEST.present(cache));
        assert!(MANIFEST.verified_path(cache, B.name)?.is_none());
        assert!(MANIFEST.read_verified(cache, B.name).is_err());
        assert_eq!(MANIFEST.read_verified(cache, A.name)?, b"abc");
        let first = MANIFEST.inspect(cache).await?;
        let plan = MANIFEST.plan(&downloads).await?;
        assert_eq!(plan.inventory().fingerprint, first.inventory.fingerprint);
        assert_eq!(first.missing, [B]);
        assert_eq!(
            first.status,
            ResourceStatus::Partial {
                ready: 1,
                total: 2,
                missing_bytes: 3
            }
        );
        fs::remove_file(dir.join(A.name))?;
        fs::write(dir.join(B.name), b"abc")?;
        let second = MANIFEST.inspect(cache).await?;
        assert_eq!(second.missing, [A]);
        assert_eq!(
            first.inventory.missing_bytes,
            second.inventory.missing_bytes
        );
        assert_ne!(first.inventory.fingerprint, second.inventory.fingerprint);
        // The approved file is now cached. Only it may be retried.
        let (tx, _rx) = mpsc::channel(4);
        plan.prepare(tx).await?;
        assert!(!dir.join(A.name).exists());
        Ok(())
    }

    #[tokio::test]
    async fn rejects_ambiguous_manifests_and_unapproved_transfers() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let downloads = Downloads::test(root.path());
        let cache = downloads.cache_dir();
        const INVALID: [&[PinnedFile]; 3] = [
            &[A, A],
            &[PinnedFile {
                name: "../escape",
                ..A
            }],
            &[],
        ];
        for files in INVALID {
            let invalid = PinnedManifest { files, ..MANIFEST };
            assert!(invalid.inspect(cache).await.is_err());
            assert!(!invalid.present(cache));
            assert!(invalid.plan(&downloads).await.is_err());
        }
        assert!(MANIFEST.cached_path(cache, "unlisted").is_err());
        assert!(!snapshot(cache).exists());
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rejects_dangling_snapshot_ancestors_before_writing() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let cache = root.path().join("hub");
        let dir = snapshot(&cache);
        fs::create_dir_all(&dir)?;
        std::os::unix::fs::symlink(root.path().join("absent"), dir.join("nested"))?;
        assert!(MANIFEST.cached_path(&cache, B.name).is_err());
        assert!(MANIFEST.inspect(&cache).await.is_err());
        assert!(!MANIFEST.present(&cache));
        Ok(())
    }
}
