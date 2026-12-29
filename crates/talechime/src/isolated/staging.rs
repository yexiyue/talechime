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
}
