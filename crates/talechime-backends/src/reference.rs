//! Shared WAV validation and mono resampling for reference-based adapters.
use std::path::Path;
/// The model owns the prompt format and revision. Replacing either input
/// under the same voice ID invalidates both disk and in-memory prompts.
#[cfg(any(feature = "qwen", feature = "omnivoice"))]
pub(crate) fn prompt_digest(path: &Path, transcript: &str) -> anyhow::Result<String> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update((transcript.len() as u64).to_le_bytes());
    hash.update(transcript.as_bytes());
    crate::resources::update_hash(
        &mut hash,
        &mut std::fs::File::open(path.join("reference.wav"))?,
        || false,
    )?;
    Ok(hex::encode(hash.finalize()))
}

pub fn load(path: &Path, target_rate: u32) -> anyhow::Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    anyhow::ensure!(
        (1..=2).contains(&spec.channels) && (8000..=192000).contains(&spec.sample_rate),
        "reference WAV must be mono/stereo at 8..192 kHz"
    );
    let duration = reader.duration() as f64 / spec.sample_rate as f64;
    anyhow::ensure!(
        (1.0..=30.0).contains(&duration),
        "reference WAV must contain 1..30 seconds"
    );
    let samples = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            anyhow::ensure!(
                (1..=32).contains(&spec.bits_per_sample),
                "unsupported reference PCM depth"
            );
            let scale = 2f32.powi(spec.bits_per_sample as i32 - 1);
            reader
                .samples::<i32>()
                .map(|v| v.map(|v| v as f32 / scale))
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    anyhow::ensure!(
        samples.len().is_multiple_of(spec.channels as usize)
            && samples.iter().all(|v| v.is_finite()),
        "reference WAV is invalid or silent"
    );
    let mono: Vec<_> = samples
        .chunks_exact(spec.channels as usize)
        .map(|frame| frame.iter().sum::<f32>() / spec.channels as f32)
        .collect();
    anyhow::ensure!(
        mono.iter().all(|v| v.is_finite()) && mono.iter().any(|v| v.abs() > 0.0001),
        "reference WAV is invalid or silent after mono conversion"
    );
    crate::resample::interleaved(mono, 1, spec.sample_rate, target_rate, f64::round)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn wav(path: &Path, rate: u32, channels: u16, samples: impl IntoIterator<Item = f32>) {
        let mut writer = hound::WavWriter::create(
            path,
            hound::WavSpec {
                channels,
                sample_rate: rate,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )
        .unwrap();
        for sample in samples {
            writer.write_sample(sample).unwrap();
        }
        writer.finalize().unwrap();
    }
    #[test]
    fn resampling_preserves_duration_and_rejects_nonfinite_or_silent_mono() {
        let temporary = tempfile::tempdir().unwrap();
        let path = temporary.path().join("reference.wav");
        wav(
            &path,
            48000,
            1,
            (0..48000).map(|i| 0.1 * (std::f32::consts::TAU * 500.0 * i as f32 / 48000.0).sin()),
        );
        let samples = load(&path, 16000).unwrap();
        assert_eq!(samples.len(), 16000);
        let rms = (samples.iter().map(|v| v * v).sum::<f32>() / samples.len() as f32).sqrt();
        assert!((0.069..0.073).contains(&rms));
        wav(&path, 24000, 2, (0..24000).flat_map(|_| [0.1, -0.1]));
        assert!(load(&path, 24000).is_err());
        wav(&path, 24000, 1, std::iter::repeat_n(f32::NAN, 24000));
        assert!(load(&path, 24000).is_err());
    }
}
