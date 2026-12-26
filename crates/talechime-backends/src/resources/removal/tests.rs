use super::*;
use crate::PinnedFile;
const A: PinnedFile = PinnedFile {
    name: "a",
    size: 3,
    sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
};
const B: PinnedFile = PinnedFile {
    name: "b",
    size: 1,
    sha256: "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881",
};
const MODEL: PinnedManifest = PinnedManifest {
    repo: "test/model",
    revision: "0123456789012345678901234567890123456789",
    files: &[A, B],
};
const SHARED: PinnedManifest = PinnedManifest {
    files: &[B],
    ..MODEL
};
const TARGET: RemovalTarget<'static> = RemovalTarget::Pinned(MODEL);

fn fixture() -> Result<(tempfile::TempDir, Registry, PathBuf, PathBuf)> {
    let dir = tempfile::tempdir()?;
    let hub = dir.path().join("hub");
    let registry = Registry::with_storage_paths(
        dir.path().join("data"),
        dir.path().join("cache"),
        &crate::downloads::DownloadConfig {
            cache_dir: hub.clone(),
            ..Default::default()
        },
        Default::default(),
    )?;
    let repo = hub.join("models--test--model");
    let snapshot = repo.join("snapshots").join(MODEL.revision);
    let blobs = repo.join("blobs");
    fs::create_dir_all(&snapshot)?;
    fs::create_dir_all(&blobs)?;
    Ok((dir, registry, snapshot, blobs))
}

#[tokio::test]
async fn confirms_only_exclusive_files_and_rejects_changed_scope() -> Result<()> {
    let (_dir, r, s, b) = fixture()?;
    let pinned = &[MODEL, SHARED];
    fs::write(s.join("a"), "abc")?;
    fs::write(s.join("b"), "x")?;
    fs::write(s.join("unknown"), "keep")?;
    let partial = b.join(format!("{}.incomplete", A.sha256));
    fs::write(&partial, "ab")?;
    fs::write(b.join(format!("{}.incomplete", B.sha256)), "x")?;
    assert!(r.has_removal_residue(TARGET, pinned).await?);
    assert!(r.removal_plan(TARGET, &[]).await.is_err());
    let plan = r.removal_plan(TARGET, pinned).await?;
    assert_eq!((plan.reclaimable_bytes(), plan.retained_bytes()), (5, 2));
    fs::write(b.join(format!("{}.incomplete.ranges.json", A.sha256)), "{}")?;
    assert!(r.execute_removal(&plan).await.is_err());
    assert!(partial.exists() && s.join("a").exists());
    let refreshed = r.removal_plan(TARGET, pinned).await?;
    let (first, second) =
        tokio::join!(r.execute_removal(&refreshed), r.execute_removal(&refreshed));
    assert_ne!(first.is_ok(), second.is_ok());
    let result = first.or(second)?;
    assert!(result.complete);
    assert_eq!(result.removed_bytes, 7);
    assert!(!r.has_removal_residue(TARGET, pinned).await?);
    assert!(s.join("b").exists() && s.join("unknown").exists() && b.exists());
    assert!(r.removal_plan(TARGET, pinned).await.is_err());
    assert_eq!(
        MODEL.inspect(r.downloads().cache_dir()).await?.missing,
        vec![A]
    );
    fs::write(s.join("a"), "abc")?;
    assert_eq!(
        MODEL.inspect(r.downloads().cache_dir()).await?.status,
        crate::ResourceStatus::Ready
    );
    Ok(())
}

#[tokio::test]
async fn stop_on_failure_and_replan() -> Result<()> {
    let (_dir, r, s, _) = fixture()?;
    fs::write(s.join("a"), "abc")?;
    fs::write(s.join("b"), "x")?;
    let plan = r.removal_plan(TARGET, &[MODEL]).await?;
    let result = plan.apply(|path| {
        if path.ends_with("b") {
            Err(std::io::ErrorKind::PermissionDenied.into())
        } else {
            fs::remove_file(path)
        }
    });
    assert!(!result.complete);
    assert_eq!((result.removed_bytes, result.remaining_bytes), (3, 1));
    let retry = r.removal_plan(TARGET, &[MODEL]).await?;
    assert_eq!(retry.reclaimable_bytes(), 1);
    assert!(r.execute_removal(&retry).await?.complete);
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn links_cannot_escape_or_break_another_snapshot() -> Result<()> {
    use std::os::unix::fs::symlink;
    let (dir, r, s, b) = fixture()?;
    let outside = dir.path().join("outside");
    fs::write(&outside, "abc")?;
    let a = s.join("a");
    symlink(&outside, &a)?;
    assert!(r.removal_plan(TARGET, &[MODEL]).await.is_err());
    fs::remove_file(&a)?;
    let blob = b.join(A.sha256);
    fs::write(&blob, "abc")?;
    symlink(&blob, &a)?;
    let plan = r.removal_plan(TARGET, &[MODEL]).await?;
    assert_eq!(plan.reclaimable_bytes(), 3);
    symlink(&blob, s.join("unknown"))?;
    assert!(r.execute_removal(&plan).await.is_err());
    let plan = r.removal_plan(TARGET, &[MODEL]).await?;
    assert_eq!(plan.retained_bytes(), 3);
    assert!(r.execute_removal(&plan).await?.complete);
    assert_eq!(fs::read(s.join("unknown"))?, b"abc");
    assert!(outside.exists());
    Ok(())
}

#[cfg(feature = "moss")]
#[tokio::test]
async fn codec_alone_is_shared_and_design_excludes_it() -> Result<()> {
    let (_dir, r, _, _) = fixture()?;
    let root = r.downloads().cache_dir();
    let speech = RemovalTarget::Speech("moss", "realtime-1.7b");
    let selection = Selection::new(root, speech, &[])?;
    let mut exclusive = None;
    for entry in &selection.selected {
        let path = snapshot(
            &root.join(format!("models--{}", entry.repo.replace('/', "--"))),
            entry,
        );
        fs::create_dir_all(path.parent().unwrap())?;
        if selection.others.iter().any(|o| {
            o.repo == entry.repo && o.filename == entry.filename && o.revision == entry.revision
        }) {
            fs::write(path, "fixture")?;
        } else {
            exclusive = Some(path)
        }
    }
    let path = exclusive.unwrap();
    fs::write(&path, "unique")?;
    let plan = r.removal_plan(speech, &[]).await?;
    assert!(plan.retained_bytes() > 0);
    assert!(r.execute_removal(&plan).await?.complete);
    assert!(only_shared(root, "moss", "realtime-1.7b").await?);
    assert!(
        r.removal_plan(RemovalTarget::Design("moss-voicedesign"), &[])
            .await
            .is_err()
    );
    Ok(())
}

#[tokio::test]
async fn residue_without_snapshot_and_foreign_registry() -> Result<()> {
    let (_dir, r, s, b) = fixture()?;
    let (_other, foreign, _, _) = fixture()?;
    let file = b.join(format!("{}.incomplete", A.sha256));
    fs::write(&file, "ab")?;
    assert!(r.has_removal_residue(TARGET, &[MODEL]).await?);
    let plan = r.removal_plan(TARGET, &[MODEL]).await?;
    assert!(foreign.execute_removal(&plan).await.is_err());
    assert!(r.removal_plan(TARGET, &[MODEL, MODEL]).await.is_err());
    assert!(file.exists());
    assert!(r.execute_removal(&plan).await?.complete);
    assert!(s.is_dir() && !file.exists());
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn directory_swap_after_confirmation_is_rejected() -> Result<()> {
    let (dir, r, s, b) = fixture()?;
    fs::write(s.join("a"), "abc")?;
    let plan = r.removal_plan(TARGET, &[MODEL]).await?;
    let outside = dir.path().join("moved");
    fs::rename(&s, &outside)?;
    std::os::unix::fs::symlink(&outside, &s)?;
    assert!(r.execute_removal(&plan).await.is_err());
    assert!(outside.join("a").exists() && b.exists());
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn another_snapshot_can_reference_a_selected_link() -> Result<()> {
    use std::os::unix::fs::symlink;
    let (_dir, registry, snapshot, blobs) = fixture()?;
    let blob = blobs.join(A.sha256);
    fs::write(&blob, "abc")?;
    symlink(&blob, snapshot.join("a"))?;
    fs::write(snapshot.join("b"), "x")?;
    let plan = registry.removal_plan(TARGET, &[MODEL]).await?;
    symlink("a", snapshot.join("alias"))?;
    assert!(registry.execute_removal(&plan).await.is_err());
    let plan = registry.removal_plan(TARGET, &[MODEL]).await?;
    assert_eq!(plan.reclaimable_bytes(), 1);
    assert!(registry.execute_removal(&plan).await?.complete);
    assert_eq!(fs::read(snapshot.join("alias"))?, b"abc");
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn failed_blob_or_snapshot_unlink_can_be_retried() -> Result<()> {
    use std::os::unix::fs::symlink;
    for name in [A.sha256, "1234567890123456789012345678901234567890"] {
        let (_dir, r, s, b) = fixture()?;
        let blob = b.join(name);
        let link = s.join("a");
        fs::write(&blob, "abc")?;
        symlink(&blob, &link)?;
        let plan = r.removal_plan(TARGET, &[MODEL]).await?;
        let denied = || std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        let blocked = plan.apply(|_| Err(denied()));
        assert!(!blocked.complete && link.exists());
        let partial = plan.apply(|p| {
            if p.ends_with("a") {
                Err(denied())
            } else {
                fs::remove_file(p)
            }
        });
        assert!(!partial.complete && !blob.exists() && link.is_symlink());
        assert!(r.has_removal_residue(TARGET, &[MODEL]).await?);
        let retry = r.removal_plan(TARGET, &[MODEL]).await?;
        assert!(r.execute_removal(&retry).await?.complete);
        assert!(!link.is_symlink());
        assert!(!r.has_removal_residue(TARGET, &[MODEL]).await?);
    }
    Ok(())
}

#[tokio::test]
async fn complete_orphan_remains_discoverable() -> Result<()> {
    let (_dir, r, _, b) = fixture()?;
    fs::write(b.join(A.sha256), "abc")?;
    assert!(r.has_removal_residue(TARGET, &[MODEL]).await?);
    let plan = r.removal_plan(TARGET, &[MODEL]).await?;
    assert_eq!(r.execute_removal(&plan).await?.removed_bytes, 3);
    Ok(())
}
