//! Offline, single-owner removal. Never recursively delete a cache directory.
use super::{Resource, validate_entries};
use crate::{PinnedManifest, Registry, resource_worker};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::Mutex,
};

/// One compiled model or one host-supplied immutable manifest.
#[derive(Clone, Copy, Debug)]
pub enum RemovalTarget<'a> {
    Speech(&'a str, &'a str),
    Design(&'a str),
    Pinned(PinnedManifest),
}

#[derive(Debug, Clone)]
struct Selection {
    root: PathBuf,
    selected: Vec<Resource>,
    others: Vec<Resource>,
}

/// Opaque confirmation. Retain this in the host, never accept paths from a client.
#[derive(Debug, Clone)]
pub struct RemovalPlan {
    selection: std::sync::Arc<Selection>,
    fingerprint: String,
    reclaimable: u64,
    retained: u64,
    files: Vec<Item>,
}
impl RemovalPlan {
    /// Logical bytes of exclusive files, excluding snapshot symlinks.
    pub fn reclaimable_bytes(&self) -> u64 {
        self.reclaimable
    }
    /// Logical bytes protected by other references.
    pub fn retained_bytes(&self) -> u64 {
        self.retained
    }
    /// Identity of this inventory and cache, for confirmation.
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
}

/// Stop on the first failed unlink. Always refresh inventory after execution.
#[derive(Debug, Clone, Copy)]
pub struct RemovalReport {
    pub removed_bytes: u64,
    pub remaining_bytes: u64,
    pub complete: bool,
}

// A shared codec alone does not represent a partially installed model.
// Keep missing_bytes from the verified inventory so preparation still skips it.
pub(crate) async fn only_shared(root: &Path, backend: &str, model: &str) -> Result<bool> {
    let selection = Selection::new(root, RemovalTarget::Speech(backend, model), &[])?;
    resource_worker::run(move |control| {
        for entry in &selection.selected {
            control.check()?;
            if !selection.others.iter().any(|other| {
                other.repo == entry.repo
                    && other.revision == entry.revision
                    && other.filename == entry.filename
                    && other.sha256 == entry.sha256
            }) && super::pinned::check_destinations(&selection.root, entry)?.is_some()
            {
                return Ok(false);
            }
        }
        Ok(true)
    })
    .await
}

impl Registry {
    /// Probe a missing model for removable files, including orphan blobs and stale links.
    pub async fn has_removal_residue(
        &self,
        target: RemovalTarget<'_>,
        all_pinned: &[PinnedManifest],
    ) -> Result<bool> {
        let selection = Selection::new(self.downloads().cache_dir(), target, all_pinned)?;
        resource_worker::run(move |control| {
            if !selection.root.try_exists()? {
                return Ok(false);
            }
            // Use the same ownership and sharing rules as confirmation. A failed
            // unlink can leave a complete blob, a stale link or only a range file.
            Ok(!scan(selection.into(), &control)?.files.is_empty())
        })
        .await
    }

    /// Supply all custom manifests including the selected one. Complete design aliases
    /// share one owner with their speech model. This call does no writes or downloads.
    pub async fn removal_plan(
        &self,
        target: RemovalTarget<'_>,
        all_pinned: &[PinnedManifest],
    ) -> Result<RemovalPlan> {
        let selection = Selection::new(self.downloads().cache_dir(), target, all_pinned)?;
        let plan = resource_worker::run(move |control| scan(selection.into(), &control)).await?;
        ensure!(!plan.files.is_empty(), "no exclusive cached resources");
        Ok(plan)
    }
    /// Serialize removals within this process. The caller must exclude preparation
    /// and inference until this returns. Other Hub clients cannot be locked out.
    pub async fn execute_removal(&self, plan: &RemovalPlan) -> Result<RemovalReport> {
        ensure!(
            self.downloads().cache_dir() == plan.selection.root,
            "cache changed"
        );
        let plan = plan.clone();
        resource_worker::run(move |control| {
            static LOCK: Mutex<()> = Mutex::new(());
            let _guard = LOCK
                .lock()
                .map_err(|_| anyhow::anyhow!("removal lock poisoned"))?;
            let current = scan(plan.selection, &control)?;
            ensure!(
                current.fingerprint == plan.fingerprint,
                "removal plan changed"
            );
            control.check()?;
            Ok(current.apply(|path| fs::remove_file(path)))
        })
        .await
    }
}

impl Selection {
    fn new(root: &Path, mut target: RemovalTarget<'_>, pinned: &[PinnedManifest]) -> Result<Self> {
        let mut selection = Self {
            root: root.into(),
            selected: vec![],
            others: vec![],
        };
        let mut identities = BTreeMap::new();
        let mut add = |selected: bool, entries: Vec<Resource>| -> Result<()> {
            validate_entries(&entries)?;
            for entry in &entries {
                let path = snapshot(&repository(root, entry), entry);
                if let Some((repo, hash, size)) =
                    identities.insert(path, (entry.repo.clone(), entry.sha256.clone(), entry.size))
                {
                    ensure!(
                        repo == entry.repo && hash == entry.sha256 && size == entry.size,
                        "conflicting resource identities"
                    );
                }
            }
            if selected {
                selection.selected.extend(entries)
            } else {
                selection.others.extend(entries)
            }
            Ok(())
        };
        let aliases = Registry::shared_design_models();
        if let RemovalTarget::Design(id) = target
            && let Some(&(_, backend, model)) = aliases.iter().find(|a| a.0 == id)
        {
            target = RemovalTarget::Speech(backend, model);
        }
        for (backend, id, manifests) in crate::registry::speech_manifests() {
            for manifest in manifests {
                add(
                    matches!(target, RemovalTarget::Speech(b, m) if (b, m) == (backend, id)),
                    serde_json::from_str(manifest)?,
                )?;
            }
        }
        for (id, manifests) in crate::design::design_manifests() {
            if aliases.iter().any(|a| a.0 == id) {
                continue;
            }
            for manifest in manifests {
                add(
                    matches!(target, RemovalTarget::Design(m) if m == id),
                    serde_json::from_str(manifest)?,
                )?;
            }
        }
        if let RemovalTarget::Pinned(selected) = target {
            ensure!(
                pinned.iter().filter(|&&m| m == selected).count() == 1,
                "missing or ambiguous custom target"
            );
        }
        for manifest in pinned {
            add(
                matches!(target, RemovalTarget::Pinned(m) if m == *manifest),
                manifest.entries(),
            )?;
        }
        ensure!(
            !selection.selected.is_empty(),
            "unknown model removal target"
        );
        Ok(selection)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Item {
    path: PathBuf,
    bytes: u64,
    modified: std::time::SystemTime,
    link: Option<PathBuf>,
    #[cfg(unix)]
    identity: (u64, u64, u64, i64, i64),
}
impl Item {
    fn read(path: &Path) -> Result<Option<Self>> {
        let Some(meta) = path.symlink_metadata().map(Some).or_else(missing)? else {
            return Ok(None);
        };
        ensure!(
            meta.is_file() || meta.is_symlink(),
            "unexpected cache object"
        );
        let link = meta.is_symlink().then(|| fs::read_link(path)).transpose()?;
        Ok(Some(Self {
            path: path.into(),
            bytes: if link.is_some() { 0 } else { meta.len() },
            modified: meta.modified()?,
            link,
            #[cfg(unix)]
            identity: {
                use std::os::unix::fs::MetadataExt;
                (
                    meta.dev(),
                    meta.ino(),
                    meta.nlink(),
                    meta.ctime(),
                    meta.ctime_nsec(),
                )
            },
        }))
    }
}

fn missing<T>(error: std::io::Error) -> std::io::Result<Option<T>> {
    if error.kind() == std::io::ErrorKind::NotFound {
        Ok(None)
    } else {
        Err(error)
    }
}

// Reject even in-cache directory aliases. Only final snapshot links are valid.
fn directory(path: &Path) -> Result<bool> {
    let Some(meta) = path.symlink_metadata().map(Some).or_else(missing)? else {
        return Ok(false);
    };
    ensure!(
        meta.is_dir() && path.canonicalize()? == path,
        "unsafe cache directory"
    );
    Ok(true)
}

fn repository(root: &Path, entry: &Resource) -> PathBuf {
    root.join(format!("models--{}", entry.repo.replace('/', "--")))
}

fn blob_key(entry: &Resource) -> &str {
    crate::downloads::git_blob(&entry.repo, &entry.revision, &entry.filename)
        .unwrap_or(&entry.sha256)
}

fn residue(blobs: &Path, entry: &Resource) -> [PathBuf; 2] {
    [".incomplete", ".incomplete.ranges.json"]
        .map(|suffix| blobs.join(format!("{}{suffix}", blob_key(entry))))
}

fn snapshot(repo: &Path, entry: &Resource) -> PathBuf {
    repo.join("snapshots")
        .join(&entry.revision)
        .join(&entry.filename)
}

fn references(repo: &Path, excluded: &BTreeSet<PathBuf>) -> Result<BTreeSet<PathBuf>> {
    let mut refs = BTreeSet::new();
    let mut pending = vec![repo.join("snapshots")];
    while let Some(dir) = pending.pop() {
        if !directory(&dir)? {
            continue;
        }
        for child in fs::read_dir(dir)? {
            let child = child?;
            let path = child.path();
            let kind = child.file_type()?;
            if kind.is_dir() {
                pending.push(path)
            } else if kind.is_symlink() && !excluded.contains(&path) {
                // Preserve intermediate snapshot links as well as the final blob.
                path.canonicalize()?; // Reject broken links and cycles before walking.
                let mut link = path;
                while link.symlink_metadata()?.is_symlink() {
                    let target = link.with_file_name(fs::read_link(&link)?);
                    let parent = target
                        .parent()
                        .ok_or_else(|| anyhow::anyhow!("invalid snapshot link"))?;
                    let name = target
                        .file_name()
                        .ok_or_else(|| anyhow::anyhow!("invalid snapshot target"))?;
                    link = parent.canonicalize()?.join(name);
                    if !refs.insert(link.clone()) {
                        break;
                    }
                }
            }
        }
    }
    Ok(refs)
}

fn scan(
    selection: std::sync::Arc<Selection>,
    control: &resource_worker::Cancellation,
) -> Result<RemovalPlan> {
    let root = selection.root.canonicalize()?;
    ensure!(
        root.parent().is_some() && directory(&root)?,
        "invalid cache root"
    );
    let mut candidates = BTreeMap::new();
    let mut protected = BTreeSet::new();
    let mut repos = BTreeSet::new();
    let mut digest = Sha256::new();
    digest.update(root.as_os_str().as_encoded_bytes());
    digest.update(format!("{selection:?}").as_bytes());
    for entry in &selection.selected {
        control.check()?;
        let repo = repository(&root, entry);
        if !directory(&repo)? {
            continue;
        }
        repos.insert(repo.clone());
        let path = snapshot(&repo, entry);
        let mut parent = repo.clone();
        for part in path.strip_prefix(&repo)?.parent().unwrap().components() {
            parent.push(part);
            if !directory(&parent)? {
                break;
            }
        }
        let blobs = repo.join("blobs");
        directory(&blobs)?;
        let mut blob = blobs.join(blob_key(entry));
        for other in selection.others.iter().filter(|r| r.repo == entry.repo) {
            if snapshot(&repo, other) == path {
                protected.insert(path.clone());
            }
            if other.sha256 == entry.sha256 {
                protected.insert(blobs.join(blob_key(entry)));
                protected.extend(residue(&blobs, entry));
            }
        }
        for file in residue(&blobs, entry) {
            if let Some(item) = Item::read(&file)? {
                ensure!(item.link.is_none(), "unexpected download link");
                candidates.insert(file, item);
            }
        }
        if let Some(item) = Item::read(&path)? {
            if let Some(link) = &item.link {
                let Some(resolved) = path.canonicalize().map(Some).or_else(missing)? else {
                    // A previous attempt may have removed the blob but not its
                    // snapshot link. Only unlink the exact manifest link, never
                    // follow a missing destination or infer a new blob from it.
                    let target = path.with_file_name(link);
                    let name = target
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or_default();
                    ensure!(
                        target
                            .parent()
                            .is_some_and(|p| p.canonicalize().is_ok_and(|p| p == blobs))
                            && (name == entry.sha256
                                || (name.len() == 40
                                    && name.bytes().all(|b| b.is_ascii_hexdigit())))
                            && target
                                .symlink_metadata()
                                .map(Some)
                                .or_else(missing)?
                                .is_none(),
                        "unrecognized missing snapshot target"
                    );
                    candidates.insert(path, item);
                    continue;
                };
                blob = resolved;
                ensure!(
                    blob.parent() == Some(blobs.as_path()),
                    "snapshot link outside repository blobs"
                );
                let name = blob
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default();
                if name != entry.sha256 && name != blob_key(entry) {
                    ensure!(
                        name.len() == 40
                            && name.bytes().all(|b| b.is_ascii_hexdigit())
                            && blob.metadata()?.is_file()
                            && blob.metadata()?.len() == entry.size
                            && super::hash_file(&mut fs::File::open(&blob)?, || control
                                .check()
                                .is_err())?
                                == entry.sha256,
                        "unverified snapshot blob"
                    );
                }
                if protected.contains(&path) {
                    protected.insert(blob.clone());
                }
            }
            candidates.insert(path, item);
        }
        if let Some(item) = Item::read(&blob)? {
            ensure!(item.link.is_none(), "unexpected blob link");
            // A copied snapshot (Windows) or an orphan has no link proving ownership.
            if blob_key(entry) != entry.sha256
                && blob.file_name().is_some_and(|n| n == blob_key(entry))
            {
                ensure!(
                    blob.metadata()?.len() == entry.size
                        && super::hash_file(&mut fs::File::open(&blob)?, || control
                            .check()
                            .is_err())?
                            == entry.sha256,
                    "unverified Git object"
                );
            }
            candidates.insert(blob, item);
        }
    }
    let excluded = candidates
        .keys()
        .filter(|p| !protected.contains(*p))
        .cloned()
        .collect();
    for repo in repos {
        protected.extend(references(&repo, &excluded)?);
    }
    let mut files = vec![];
    let mut retained = 0u64;
    let mut reclaimable = 0u64;
    for (path, item) in candidates {
        let shared = protected.contains(&path);
        #[cfg(unix)]
        let shared = shared || item.identity.2 > 1;
        digest.update(format!("{shared}:{item:?}").as_bytes());
        if shared {
            retained = retained
                .checked_add(item.bytes)
                .ok_or_else(|| anyhow::anyhow!("size overflow"))?;
        } else {
            reclaimable = reclaimable
                .checked_add(item.bytes)
                .ok_or_else(|| anyhow::anyhow!("size overflow"))?;
            files.push(item);
        }
    }

    // Preserve the only ownership evidence for Git-style blobs until
    // their unlink succeeds. A leftover link is recoverable on the next scan.
    files.sort_by_key(|i| i.link.is_some());
    Ok(RemovalPlan {
        selection,
        files,
        reclaimable,
        retained,
        fingerprint: hex::encode(digest.finalize()),
    })
}

impl RemovalPlan {
    fn apply(&self, mut unlink: impl FnMut(&Path) -> std::io::Result<()>) -> RemovalReport {
        let mut report = RemovalReport {
            removed_bytes: 0,
            remaining_bytes: self.reclaimable,
            complete: false,
        };
        for item in &self.files {
            let path = &item.path;
            if !matches!(path.parent().map(directory), Some(Ok(true)))
                || Item::read(path).ok().flatten().as_ref() != Some(item)
                || unlink(path).is_err()
            {
                return report;
            }
            report.removed_bytes += item.bytes;
            report.remaining_bytes -= item.bytes;
        }
        report.complete = true;
        report
    }
}

#[cfg(test)]
mod tests;
