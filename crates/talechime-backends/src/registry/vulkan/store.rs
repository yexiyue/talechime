//! The only mutable pointer is a per-model acceptance record. Candle owns
//! immutable operator snapshots. Neither contains a speaker name or audio.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::ErrorKind,
    path::{Path, PathBuf},
};
use talechime_protocol::text_hash;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Record {
    pub key: String,
    pub generation: u64,
    pub snapshot: Option<String>,
    pub automatic: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    version: u32,
    record: Record,
    checksum: String,
}

fn digest(record: &Record) -> Result<String> {
    Ok(text_hash(&serde_json::to_string(record)?))
}

pub(super) struct Store {
    pub root: PathBuf,
    key: String,
}

impl Store {
    pub fn new(cache: &Path, key: String) -> Self {
        Self {
            root: cache.join("vulkan-calibration-v1"),
            key,
        }
    }

    fn path(&self) -> PathBuf {
        self.root.join(format!("{}.json", self.key))
    }

    pub fn lock(&self, physical: &str) -> Result<File> {
        fs::create_dir_all(&self.root)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.root.join(format!("{}.lock", text_hash(physical))))?;
        lock.try_lock()
            .context("Vulkan calibration already running")?;
        Ok(lock)
    }

    pub fn read(&self) -> Result<Option<Record>> {
        let path = self.path();
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            meta => {
                let meta = meta?;
                ensure!(
                    meta.is_file() && meta.len() <= 8192,
                    "invalid Vulkan calibration file"
                );
            }
        }
        let Envelope {
            version,
            record,
            checksum,
        } = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(
            version == 1
                && record.key == self.key
                && record.generation > 0
                && (record.snapshot.is_some() || record.automatic.is_some())
                && digest(&record)? == checksum,
            "unknown or corrupt Vulkan calibration record"
        );
        Ok(Some(record))
    }

    // Called under the device lock, after the candidate has been re-opened.
    pub fn publish(
        &self,
        previous: Option<&Record>,
        snapshot: Option<String>,
        automatic: Option<String>,
    ) -> Result<()> {
        ensure!(
            snapshot.is_some() || automatic.is_some(),
            "no accepted decision"
        );
        let record = Record {
            key: self.key.clone(),
            generation: previous
                .map_or(0, |r| r.generation)
                .checked_add(1)
                .context("generation overflow")?,
            snapshot,
            automatic,
        };
        let mut file = tempfile::NamedTempFile::new_in(&self.root)?;
        serde_json::to_writer(
            &mut file,
            &Envelope {
                version: 1,
                checksum: digest(&record)?,
                record,
            },
        )?;
        file.as_file().sync_all()?;
        ensure!(
            self.read()?.as_ref() == previous,
            "Vulkan calibration generation changed"
        );
        if previous.is_some() {
            file.persist(self.path())?;
        } else {
            file.persist_noclobber(self.path())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_or_unknown_records_are_never_overwritten() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let store = Store::new(dir.path(), text_hash("model"));
        let _lock = store.lock("gpu")?;
        assert!(store.lock("gpu").is_err());
        store.publish(None, Some("winner".into()), None)?;
        let frozen = store.read()?.unwrap();
        store.publish(Some(&frozen), None, Some("cpu".into()))?;
        assert!(
            store
                .publish(Some(&frozen), Some("stale".into()), None)
                .is_err()
        );
        assert_eq!(frozen.snapshot.as_deref(), Some("winner"));
        assert_eq!(store.read()?.unwrap().generation, 2);
        assert!(
            Store::new(dir.path(), text_hash("different"))
                .read()?
                .is_none()
        );
        let data = fs::read_to_string(store.path())?;
        for invalid in [
            data.replace("cpu", "gpu"),
            data.replace("\"version\":1", "\"version\":2"),
            "{".into(),
        ] {
            fs::write(store.path(), &invalid)?;
            assert!(store.read().is_err());
            assert!(store.publish(None, None, Some("cpu".into())).is_err());
            assert_eq!(fs::read_to_string(store.path())?, invalid);
        }
        Ok(())
    }
}
