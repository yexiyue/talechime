use super::{CacheInventory, Resource, prepare_cached};
use crate::{ResourceInventory, downloads::Downloads};
use sha2::{Digest, Sha256};
use talechime_protocol::Event;
use tokio::sync::mpsc;

/// A frozen transfer for one synthesis or design model. Each manifest retains
/// its own namespace because model and codec files can share logical names.
pub struct ResourcePlan {
    name: String,
    downloads: Downloads,
    inventory: ResourceInventory,
    batches: Vec<Vec<Resource>>,
}

impl ResourcePlan {
    pub(super) fn pinned(scan: CacheInventory, downloads: &Downloads) -> Self {
        Self {
            name: String::new(),
            downloads: downloads.clone(),
            inventory: ResourceInventory {
                missing_bytes: scan.status.missing_bytes(),
                fingerprint: scan.fingerprint,
            },
            batches: vec![scan.missing],
        }
    }
    #[cfg(any(
        feature = "voxcpm",
        feature = "omnivoice",
        feature = "qwen",
        feature = "moss",
        feature = "kokoro",
        feature = "cosyvoice3",
        feature = "indextts"
    ))]
    pub(crate) async fn scan(
        name: &str,
        manifests: &[&str],
        downloads: &Downloads,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(!manifests.is_empty(), "no model resource manifests");
        let mut hash = Sha256::new();
        let mut missing_bytes = 0u64;
        let mut batches = Vec::with_capacity(manifests.len());
        for manifest in manifests {
            let scan = super::scan_manifest(manifest, downloads.clone()).await?;
            hash.update(scan.fingerprint.as_bytes());
            missing_bytes = missing_bytes
                .checked_add(scan.status.missing_bytes())
                .ok_or_else(|| anyhow::anyhow!("model resource size overflow"))?;
            batches.push(scan.missing);
        }
        Ok(Self {
            name: name.into(),
            downloads: downloads.clone(),
            inventory: ResourceInventory {
                missing_bytes,
                fingerprint: hex::encode(hash.finalize()),
            },
            batches,
        })
    }

    /// Total missing bytes and fingerprint of all inspected files.
    pub fn inventory(&self) -> &ResourceInventory {
        &self.inventory
    }

    /// Discard the transfer and keep only its inventory.
    pub fn into_inventory(self) -> ResourceInventory {
        self.inventory
    }

    /// Each entry covers its manifest namespace, logical path and immutable identity.
    pub fn missing_identities(&self) -> std::collections::BTreeSet<[u8; 32]> {
        let mut ids = std::collections::BTreeSet::new();
        for (batch, files) in self.batches.iter().enumerate() {
            for file in files {
                let mut digest = Sha256::new();
                digest.update((batch as u64).to_le_bytes());
                digest.update(file.size.to_le_bytes());
                for s in [
                    &self.name,
                    &file.repo,
                    &file.revision,
                    &file.filename,
                    &file.path,
                    &file.sha256,
                ] {
                    digest.update((s.len() as u64).to_le_bytes());
                    digest.update(s.as_bytes());
                }
                ids.insert(digest.finalize().into());
            }
        }
        ids
    }

    /// Opt into anonymous platform routing for explicitly catalogued weights in
    /// this frozen plan. Token-bearing and Xet-only clients stay on their Hub.
    /// Hosts must leave this off for user-defined single-origin sources.
    pub fn with_automatic_weight_sources(mut self, enabled: bool) -> Self {
        self.downloads.automatic_weights(enabled);
        self
    }

    /// Rust-only observation of a single transfer. Use a fresh channel per plan.
    pub async fn prepare_observed(
        mut self,
        allow_plain_http: bool,
        updates: tokio::sync::watch::Sender<crate::downloads::TransferSnapshot>,
    ) -> anyhow::Result<()> {
        self.downloads = self.downloads.observed(allow_plain_http, updates);
        let (tx, rx) = mpsc::channel(1);
        drop(rx);
        self.prepare(tx).await
    }

    /// Fetch only the approved subset. Inspect again to observe external cache changes.
    pub async fn prepare(self, tx: mpsc::Sender<Event>) -> anyhow::Result<()> {
        for (index, batch) in self.batches.into_iter().enumerate() {
            let namespace = if self.name.is_empty() {
                String::new()
            } else {
                format!("{}/{index}", self.name)
            };
            prepare_cached(&namespace, batch, &self.downloads, tx.clone()).await?;
        }
        Ok(())
    }
}

#[cfg(any(
    feature = "voxcpm",
    feature = "omnivoice",
    feature = "qwen",
    feature = "moss",
    feature = "kokoro",
    feature = "cosyvoice3",
    feature = "indextts"
))]
#[cfg(test)]
mod tests {
    use super::*;
    const MANIFEST: &str = r#"[
        {"repo":"owner/model","revision":"0123456789012345678901234567890123456789","path":"a","filename":"a","size":3,"sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"repo":"owner/model","revision":"0123456789012345678901234567890123456789","path":"b","filename":"b","size":3,"sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
    ]"#;

    #[tokio::test]
    async fn plan_never_expands_after_confirmation() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let downloads = Downloads::test(root.path());
        let dir = downloads
            .cache_dir()
            .join("models--owner--model/snapshots/0123456789012345678901234567890123456789");
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("a"), b"abc")?;
        let manifests = [MANIFEST];
        let scan = || ResourcePlan::scan("test", &manifests, &downloads);
        let first = scan().await?;
        std::fs::write(dir.join("a"), b"bad")?;
        std::fs::write(dir.join("b"), b"abc")?;
        let second = scan().await?;
        assert_eq!(first.inventory().missing_bytes, 3);
        assert_eq!(second.inventory().missing_bytes, 3);
        assert_ne!(
            first.inventory().fingerprint,
            second.inventory().fingerprint
        );
        assert!(
            !second
                .missing_identities()
                .is_subset(&first.missing_identities())
        );
        let combined = ResourcePlan::scan("test", &[MANIFEST, MANIFEST], &downloads).await?;
        assert_eq!(combined.missing_identities().len(), 2);
        assert!(
            second
                .missing_identities()
                .is_subset(&combined.missing_identities())
        );
        assert_eq!(first.batches[0].len(), 1);
        assert_eq!(first.batches[0][0].path, "b");
        std::fs::write(dir.join("a"), b"abc")?;
        let ready = scan().await?;
        assert_eq!(ready.inventory().missing_bytes, 0);
        std::fs::remove_file(dir.join("b"))?;
        // A fully approved empty plan stays empty even after cache eviction.
        ready.prepare(mpsc::channel(1).0).await?;
        assert!(!dir.join("b").exists());
        Ok(())
    }
}
