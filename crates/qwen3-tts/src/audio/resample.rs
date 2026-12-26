//! Audio resampling using rubato
//!
//! Provides high-quality resampling for converting between different sample rates.

use anyhow::{Result, ensure};
use audioadapter_buffers::direct::InterleavedSlice;
use rubato::{
    Async, FixedAsync, PolynomialDegree, Resampler as RubatoResampler, SincInterpolationParameters,
    SincInterpolationType, WindowFunction,
};

use super::AudioBuffer;

/// Resampling quality preset
#[derive(Debug, Clone, Copy, Default)]
pub enum ResampleQuality {
    /// Fast resampling, lower quality
    Fast,
    /// Balanced speed and quality
    #[default]
    Normal,
    /// High quality, slower
    High,
}

/// Audio resampler
pub struct Resampler {
    quality: ResampleQuality,
}

impl Resampler {
    /// Create a new resampler
    pub fn new(quality: ResampleQuality) -> Self {
        Self { quality }
    }

    /// Resample audio to a target sample rate
    pub fn resample(&self, audio: &AudioBuffer, target_rate: u32) -> Result<AudioBuffer> {
        ensure!(
            audio.sample_rate > 0 && target_rate > 0,
            "invalid sample rate"
        );
        if audio.sample_rate == target_rate || audio.samples.is_empty() {
            return Ok(AudioBuffer::new(audio.samples.clone(), target_rate));
        }
        let ratio = target_rate as f64 / audio.sample_rate as f64;
        let mut resampler = match self.quality {
            ResampleQuality::Fast => Async::<f32>::new_poly(
                ratio,
                1.0,
                PolynomialDegree::Cubic,
                1024,
                1,
                FixedAsync::Input,
            )?,
            ResampleQuality::Normal | ResampleQuality::High => {
                let size = if matches!(self.quality, ResampleQuality::High) {
                    256
                } else {
                    128
                };
                let params = SincInterpolationParameters {
                    sinc_len: size,
                    f_cutoff: Some(0.95),
                    interpolation: SincInterpolationType::Linear,
                    oversampling_factor: size,
                    window: WindowFunction::BlackmanHarris2,
                };
                Async::<f32>::new_sinc(ratio, 1.0, &params, 1024, 1, FixedAsync::Input)?
            }
        };
        let frames = audio.samples.len();
        let input = InterleavedSlice::new(&audio.samples, 1, frames)?;
        let output = resampler.process_all(&input, frames, None)?.take_data();
        Ok(AudioBuffer::new(output, target_rate))
    }
}

impl Default for Resampler {
    fn default() -> Self {
        Self::new(ResampleQuality::Normal)
    }
}

/// Convenience function to resample audio
pub fn resample(audio: &AudioBuffer, target_rate: u32) -> Result<AudioBuffer> {
    Resampler::default().resample(audio, target_rate)
}

/// Resample to Qwen3-TTS's native 24kHz
pub fn resample_to_24k(audio: &AudioBuffer) -> Result<AudioBuffer> {
    resample(audio, 24000)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn test_resample_quality_default() {
        let resampler = Resampler::default();
        // Should use Normal quality
        assert!(matches!(resampler.quality, ResampleQuality::Normal));
    }

    #[test]
    fn test_resample_quality_variants() {
        let _fast = Resampler::new(ResampleQuality::Fast);
        let _normal = Resampler::new(ResampleQuality::Normal);
        let _high = Resampler::new(ResampleQuality::High);
    }

    #[test]
    fn test_no_resample_needed() {
        let audio = AudioBuffer::new(vec![0.0; 1000], 24000);
        let result = resample(&audio, 24000).unwrap();
        assert_eq!(result.sample_rate, 24000);
        assert_eq!(result.len(), audio.len());
    }

    #[test]
    fn test_downsample() {
        // 48kHz -> 24kHz (half)
        let audio = AudioBuffer::new(vec![0.0; 4800], 48000);
        let result = resample(&audio, 24000).unwrap();
        assert_eq!(result.sample_rate, 24000);
        assert_eq!(result.len(), 2400);
    }

    #[test]
    fn test_upsample() {
        // 16kHz -> 24kHz (1.5x)
        let audio = AudioBuffer::new(vec![0.0; 1600], 16000);
        let result = resample(&audio, 24000).unwrap();
        assert_eq!(result.sample_rate, 24000);
        assert_eq!(result.len(), 2400);
    }

    #[test]
    fn test_resample_to_24k() {
        let audio = AudioBuffer::new(vec![0.0; 1600], 16000);
        let result = resample_to_24k(&audio).unwrap();
        assert_eq!(result.sample_rate, 24000);
    }

    #[test]
    fn test_resample_fast_quality() {
        let resampler = Resampler::new(ResampleQuality::Fast);
        let audio = AudioBuffer::new(vec![0.0; 2048], 48000);
        let result = resampler.resample(&audio, 24000).unwrap();
        assert_eq!(result.sample_rate, 24000);
    }

    #[test]
    fn test_resample_high_quality() {
        let resampler = Resampler::new(ResampleQuality::High);
        let audio = AudioBuffer::new(vec![0.0; 2048], 48000);
        let result = resampler.resample(&audio, 24000).unwrap();
        assert_eq!(result.sample_rate, 24000);
    }

    #[test]
    fn test_resample_preserves_sine_wave() {
        // Create a low frequency sine wave that should survive resampling
        let freq = 100.0; // 100 Hz - well below Nyquist for both sample rates
        let audio = AudioBuffer::new(
            (0..4800)
                .map(|i| (2.0 * PI * freq * i as f32 / 48000.0).sin())
                .collect(),
            48000,
        );

        let result = resample(&audio, 24000).unwrap();

        // Check that output has non-zero values
        let max_val = result
            .samples
            .iter()
            .map(|s| s.abs())
            .fold(0.0f32, f32::max);
        assert!(max_val > 0.5); // Sine wave should maintain amplitude
    }

    #[test]
    fn test_resample_empty_audio() {
        let audio = AudioBuffer::new(vec![], 24000);
        let result = resample(&audio, 48000).unwrap();
        assert!(result.samples.is_empty());
        assert_eq!(result.sample_rate, 48000);
    }

    #[test]
    fn test_resample_small_audio() {
        let audio = AudioBuffer::new(vec![0.5, -0.5], 24000);
        let result = resample(&audio, 48000).unwrap();
        assert_eq!(result.sample_rate, 48000);
        assert_eq!(result.len(), 4);
        assert!(result.samples.iter().any(|s| s.abs() > 0.1));
    }
}
