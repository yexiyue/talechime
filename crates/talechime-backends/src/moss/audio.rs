//! WAV validation, channel conversion and band-limited resampling.
use std::path::Path;
pub(super) fn read_wav(path: &Path) -> anyhow::Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    anyhow::ensure!(
        (1..=2).contains(&spec.channels) && spec.sample_rate > 0,
        "WAV must be mono or stereo"
    );
    let duration = reader.duration() as f64 / spec.sample_rate as f64;
    anyhow::ensure!(
        (1.0..=30.0).contains(&duration),
        "reference audio must be 1..30 seconds"
    );
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            anyhow::ensure!(
                spec.bits_per_sample > 0 && spec.bits_per_sample <= 32,
                "unsupported PCM depth"
            );
            let scale = 2f32.powi(spec.bits_per_sample as i32 - 1);
            reader
                .samples::<i32>()
                .map(|v| v.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    };
    anyhow::ensure!(
        samples.iter().all(|v| v.is_finite()) && samples.iter().any(|v| v.abs() > 0.0001),
        "reference audio is invalid or silent"
    );
    let samples = crate::resample::interleaved(
        samples,
        spec.channels as usize,
        spec.sample_rate,
        48000,
        f64::round,
    )?;
    if spec.channels == 1 {
        return Ok(samples
            .into_iter()
            .flat_map(|sample| [sample, sample])
            .collect());
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stereo_reference_remains_interleaved_for_native_encoder() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("stereo.wav");
        let mut writer = hound::WavWriter::create(
            &path,
            hound::WavSpec {
                channels: 2,
                sample_rate: 48000,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )
        .unwrap();
        for _ in 0..48000 {
            writer.write_sample(0.25f32).unwrap();
            writer.write_sample(-0.5f32).unwrap();
        }
        writer.finalize().unwrap();
        let samples = read_wav(&path).unwrap();
        assert_eq!(samples.len(), 96000);
        assert!(
            samples
                .as_chunks::<2>()
                .0
                .iter()
                .all(|frame| *frame == [0.25, -0.5])
        );
    }
    #[test]
    fn wav_resampling_and_silence_validation() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("reference.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&path, spec).unwrap();
        for i in 0..16000 {
            writer
                .write_sample(((i as f32 * 0.05).sin() * 8000.) as i16)
                .unwrap();
        }
        writer.finalize().unwrap();
        let waveform = read_wav(&path).unwrap();
        assert_eq!(waveform.len(), 96000);
        assert!(
            waveform
                .as_chunks::<2>()
                .0
                .iter()
                .all(|frame| frame[0] == frame[1])
        );
        let mut writer = hound::WavWriter::create(&path, spec).unwrap();
        for _ in 0..16000 {
            writer.write_sample(0i16).unwrap();
        }
        writer.finalize().unwrap();
        assert!(read_wav(&path).is_err());
    }
}
