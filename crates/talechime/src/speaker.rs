//! CPU speaker embeddings. Hosts supply verified encoder weights and own the
//! application-specific meaning of comparisons between vectors.
use anyhow::{Result, ensure};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use talechime_qwen3_tts::{
    audio::{AudioBuffer, resample},
    models::{SpeakerEncoderConfig, speaker::SpeakerEncoder},
};

/// Convert a mono PCM recording without exposing the backend's buffer type.
pub fn resample_mono(samples: Vec<f32>, rate: u32, target: u32) -> Result<Vec<f32>> {
    ensure!(
        rate > 0 && target > 0 && !samples.is_empty(),
        "invalid recording"
    );
    ensure!(
        samples.iter().all(|sample| sample.is_finite()),
        "invalid PCM sample"
    );
    if rate == target {
        return Ok(samples);
    }
    Ok(resample(&AudioBuffer::new(samples, rate), target)?.samples)
}

/// ECAPA speaker encoder from a Qwen3-TTS speaker_encoder checkpoint.
pub struct EcapaEncoder(SpeakerEncoder);

impl EcapaEncoder {
    /// Width of a single embedding.
    pub const DIM: usize = 1024;

    /// Load a dedicated, previously verified safetensors buffer on CPU.
    pub fn load(weights: Vec<u8>) -> Result<Self> {
        let vb = VarBuilder::from_buffered_safetensors(weights, DType::F32, &Device::Cpu)?;
        let config = SpeakerEncoderConfig {
            enc_dim: Self::DIM,
            sample_rate: 24000,
            ..Default::default()
        };
        Ok(Self(SpeakerEncoder::new(config, vb.pp("speaker_encoder"))?))
    }

    /// Encode one mono recording at its original sample rate.
    pub fn encode(&self, samples: Vec<f32>, rate: u32) -> Result<Vec<f32>> {
        let audio = AudioBuffer::new(resample_mono(samples, rate, 24000)?, 24000);
        let vector = self.0.encode(&audio)?.flatten_all()?.to_vec1::<f32>()?;
        ensure!(
            vector.len() == Self::DIM && vector.iter().all(|v| v.is_finite()),
            "invalid speaker embedding"
        );
        Ok(vector)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_recordings_and_weights() {
        assert!(resample_mono(vec![0.], 0, 16000).is_err());
        assert!(resample_mono(vec![f32::NAN], 16000, 16000).is_err());
        assert!(EcapaEncoder::load(vec![0; 64]).is_err());
        assert_eq!(resample_mono(vec![0.1], 16000, 16000).unwrap(), vec![0.1]);
    }
}
