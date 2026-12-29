//! Synchronous scratch directory and PCM handoff for the isolated engine.
use crate::Pcm;
use anyhow::ensure;
use std::{io::BufWriter, path::Path};

pub fn create(root: &Path) -> anyhow::Result<tempfile::TempDir> {
    std::fs::create_dir_all(root)?;
    Ok(tempfile::tempdir_in(root.canonicalize()?)?)
}

pub fn take_pcm(scratch: &Path, id: u32, max_bytes: usize) -> anyhow::Result<Pcm> {
    let path = scratch.join(format!("{id}.wav"));
    let scratch_path = scratch.canonicalize()?;
    ensure!(
        path.canonicalize()?.parent() == Some(scratch_path.as_path()),
        "audio is outside the private staging directory"
    );
    let pcm = read_pcm(&path, max_bytes)?;
    std::fs::remove_file(path)?;
    Ok(pcm)
}

fn read_pcm(path: &Path, max_bytes: usize) -> anyhow::Result<Pcm> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    ensure!(
        spec.sample_format == hound::SampleFormat::Float
            && spec.bits_per_sample == 32
            && spec.channels == 1
            && (8_000..=96_000).contains(&spec.sample_rate),
        "invalid PCM format"
    );
    ensure!(
        reader.len() > 0
            && reader.len() as usize <= max_bytes.min(super::MAX_PCM_BYTES) / size_of::<f32>()
            && reader.duration() <= 180 * spec.sample_rate,
        "PCM exceeds audio budget"
    );
    let samples = reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?;
    ensure!(
        samples.iter().all(|sample| sample.is_finite()),
        "invalid samples"
    );
    Ok(Pcm {
        samples,
        channels: spec.channels,
        sample_rate: spec.sample_rate,
    })
}

pub(super) fn write_audio(scratch: &Path, id: u32, pcm: Pcm) -> anyhow::Result<()> {
    ensure!(pcm.channels == 1 && (8_000..=96_000).contains(&pcm.sample_rate));
    ensure!(
        !pcm.samples.is_empty()
            && pcm.samples.len() <= super::MAX_PCM_BYTES / 4
            && pcm.samples.len() <= 180 * pcm.sample_rate as usize
            && pcm.samples.iter().all(|x| x.is_finite())
    );
    let spec = hound::WavSpec {
        channels: pcm.channels,
        sample_rate: pcm.sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut staged = tempfile::NamedTempFile::new_in(scratch)?;
    {
        let mut writer = hound::WavWriter::new(BufWriter::new(staged.as_file_mut()), spec)?;
        for sample in pcm.samples {
            writer.write_sample(sample)?;
        }
        writer.finalize()?;
    }
    staged.persist_noclobber(scratch.join(format!("{id}.wav")))?;
    Ok(())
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
    fn validates_the_worker_output_before_consuming_it_once() -> anyhow::Result<()> {
        for rate in [16_000, 22_050, 24_000, 48_000] {
            let root = tempfile::tempdir()?;
            let dir = create(&root.path().join("worker"))?;
            let path = dir.path().join("7.wav");
            let pcm = |value| Pcm {
                sample_rate: rate,
                channels: 1,
                samples: vec![value],
            };
            assert!(write_audio(dir.path(), 7, pcm(f32::NAN)).is_err());
            write_audio(dir.path(), 7, pcm(0.5))?;
            assert!(write_audio(dir.path(), 7, pcm(0.7)).is_err());
            assert!(take_pcm(dir.path(), 7, 3).is_err());
            assert!(path.is_file());
            let pcm = take_pcm(dir.path(), 7, 4)?;
            assert_eq!(pcm.sample_rate, rate);
            assert_eq!(pcm.samples.as_slice(), &[0.5]);
            assert!(!path.exists());
            assert!(take_pcm(dir.path(), 7, 4).is_err());
        }
        Ok(())
    }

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
