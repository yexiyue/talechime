use std::{fs::File, io::Write, path::Path};

pub(crate) fn json_bytes(value: &impl serde::Serialize) -> std::io::Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

pub(crate) fn save(path: &Path, value: &impl serde::Serialize) -> std::io::Result<()> {
    save_bytes(path, &json_bytes(value)?)
}

/// Replace within the destination directory, so a failed write preserves the old file.
pub(crate) fn save_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| std::io::Error::other("missing parent directory"))?;
    std::fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    file.write_all(bytes)?;
    file.as_file().sync_all()?;
    file.persist(path).map_err(|error| error.error)?;
    // Unix directory fsync makes the rename durable; Windows cannot open a directory this way.
    #[cfg(unix)]
    File::open(parent)?.sync_all()?;
    Ok(())
}

pub(crate) struct FileLock(File);

impl FileLock {
    pub(crate) fn acquire(file: File) -> Result<Self, std::fs::TryLockError> {
        file.try_lock()?;
        Ok(Self(file))
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        // On Unix a concurrent fork can briefly retain a duplicate descriptor.
        // Closing our copy alone would then leave the next transaction locked out.
        let _ = self.0.unlock();
    }
}

/// Shared files are locked only during a read/modify/write transaction.
pub(crate) fn lock(path: &Path) -> std::io::Result<FileLock> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)?;
    FileLock::acquire(file).map_err(std::io::Error::other)
}

#[cfg(all(test, unix))]
#[test]
fn transaction_ends_even_if_a_descriptor_is_still_open() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("checkpoint.lock");
    let transaction = lock(&path)?;
    // As with a descriptor inherited across fork, both handles share one lock.
    let inherited = transaction.0.try_clone()?;
    assert!(lock(&path).is_err());
    drop(transaction);
    let _next = lock(&path)?;
    drop(inherited);
    Ok(())
}
