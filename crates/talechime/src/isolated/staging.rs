//! Private scratch storage for session data and verified voice references.
use anyhow::ensure;
use std::path::Path;

pub fn create(root: &Path) -> anyhow::Result<tempfile::TempDir> {
    std::fs::create_dir_all(root)?;
    Ok(tempfile::tempdir_in(root.canonicalize()?)?)
}

/// Stage verified bytes, never a mutable external library path. Owned by the private session.
pub fn stage_candidate(
    scratch: &Path,
    candidate: &crate::VoiceCandidate,
) -> anyhow::Result<super::Command> {
    let asset = crate::VoiceLibrary::open(scratch.join("references"))?.save_candidate(candidate)?;
    Ok(super::Command::Install {
        id: asset.id().into(),
        digest: asset.asset_digest().into(),
    })
}

pub(super) fn candidate(
    scratch: &Path,
    id: &str,
    digest: &str,
) -> anyhow::Result<crate::VoiceCandidate> {
    let (asset, wav) = crate::VoiceLibrary::open(scratch.join("references"))?.load(id)?;
    ensure!(
        asset.asset_digest() == digest,
        "reference identity mismatch"
    );
    Ok(crate::VoiceCandidate::new(
        asset.id(),
        asset.name(),
        wav,
        asset.transcript(),
        asset.description(),
        asset.source().clone(),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_reference_rejects_digest_substitution() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 24000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut bytes = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut bytes, spec)?;
        for n in 0..48000 {
            writer.write_sample((n % 4000) as i16)?;
        }
        writer.finalize()?;
        let voice = crate::VoiceCandidate::new(
            "fixture",
            "Test",
            bytes.into_inner(),
            "test voice",
            None,
            crate::VoiceSource::Imported,
        )?;
        let super::super::Command::Install { id, digest } = stage_candidate(dir.path(), &voice)?
        else {
            anyhow::bail!("wrong command")
        };
        assert_eq!(candidate(dir.path(), &id, &digest)?.wav(), voice.wav());
        assert!(candidate(dir.path(), &id, &"0".repeat(64)).is_err());
        Ok(())
    }
}
