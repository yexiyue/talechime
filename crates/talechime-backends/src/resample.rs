//! Whole-clip conversion for reference WAVs and ASR PCM.
use audioadapter_buffers::direct::InterleavedSlice;
use rubato::{
    Async, FixedAsync, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};

pub(crate) fn interleaved(
    samples: Vec<f32>,
    channels: usize,
    source: u32,
    target: u32,
    round_frames: fn(f64) -> f64,
) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(source > 0 && target > 0, "invalid sample rate");
    anyhow::ensure!(
        channels > 0 && samples.len().is_multiple_of(channels),
        "invalid PCM layout"
    );
    if source == target || samples.is_empty() {
        return Ok(samples);
    }
    let frames = samples.len() / channels;
    let input = InterleavedSlice::new(&samples, channels, frames)?;
    let ratio = target as f64 / source as f64;
    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: Some(0.95),
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };
    let mut resampler =
        Async::<f32>::new_sinc(ratio, 1.0, &params, 1024, channels, FixedAsync::Input)?;
    let mut output = resampler.process_all(&input, frames, None)?.take_data();
    // ASR retains partial frames, while reference clips use the nearest frame.
    let expected = round_frames(frames as f64 * target as f64 / source as f64) as usize;
    output.truncate(expected * channels);
    anyhow::ensure!(
        output.len() == expected * channels && output.iter().all(|v| v.is_finite()),
        "invalid resampled waveform"
    );
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_frame_and_stereo_layout() {
        let stereo = [0.5, 0.0].repeat(1025);
        let output = interleaved(stereo, 2, 48000, 16000, f64::round).unwrap();
        assert_eq!(output.len(), 342 * 2);
        assert!(
            output
                .as_chunks::<2>()
                .0
                .iter()
                .all(|frame| frame[1] == 0.0)
        );
        assert!(output[340 * 2] > 0.25);
        for (round, expected) in [(f64::round as fn(f64) -> f64, 341), (f64::ceil, 342)] {
            let mono = interleaved(vec![0.5; 1024], 1, 48000, 16000, round).unwrap();
            assert_eq!(mono.len(), expected);
        }
    }
}
