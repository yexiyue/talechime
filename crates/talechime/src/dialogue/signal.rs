//! 48 kHz Bandit front end. Keep only one chunk of spectra alive. The outer
//! overlap is in waveform samples and is independent of the inner STFT hop.
use super::{IsolationError, Result, checkpoint};
use audioadapter_buffers::direct::InterleavedSlice;
use rubato::Resampler;
use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use std::{f32::consts::TAU, sync::Arc};

const RATE: u32 = 48_000;
const WINDOW: usize = 3 * RATE as usize;
const OVERLAP: usize = RATE as usize / 2;
const FFT: usize = 2048;
const HALF: usize = FFT / 2;
const HOP: usize = 512;
pub(super) const BINS: usize = HALF + 1;

/// Synchronous rate conversion for mono tracks that must remain aligned
/// with their originals. Keep a partial last frame until the return trip.
fn resample_mono_aligned(samples: &[f32], source: u32, target: u32) -> anyhow::Result<Vec<f32>> {
    let frames = samples.len();
    let input = InterleavedSlice::new(samples, 1, frames)?;
    let mut converter = rubato::Fft::<f32>::new(
        source as usize,
        target as usize,
        1024,
        1,
        rubato::FixedSync::Both,
    )?;
    let mut output = converter.process_all(&input, frames, None)?.take_data();
    // process bounds the clip to 60 seconds. Use u64 for the intermediate
    // frame-rate product, which can exceed usize on 32-bit targets.
    let expected =
        usize::try_from((frames as u64 * u64::from(target)).div_ceil(u64::from(source)))?;
    output.truncate(expected);
    anyhow::ensure!(
        output.len() == expected && output.iter().all(|v| v.is_finite()),
        "invalid resampled waveform"
    );
    Ok(output)
}

pub(super) fn process(
    samples: &[f32],
    rate: u32,
    cancelled: &impl Fn() -> bool,
    mut filter: impl FnMut(&[f32]) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    if !(8000..=192000).contains(&rate)
        || samples.is_empty()
        || samples.len() > rate as usize * 60
        || samples.iter().any(|v| !(-1.0..=1.0).contains(v))
    {
        return Err(IsolationError::InvalidInput);
    }
    checkpoint(cancelled)?;
    if samples.iter().all(|s| *s == 0.) {
        return Ok(vec![0.; samples.len()]);
    }
    let resampled;
    let input = if rate == RATE {
        samples
    } else {
        resampled =
            resample_mono_aligned(samples, rate, RATE).map_err(|_| IsolationError::InvalidInput)?;
        &resampled
    };
    let mut output = vec![0.; input.len()];
    let mut start = 0;
    loop {
        checkpoint(cancelled)?;
        let end = (start + WINDOW).min(input.len());
        let chunk = filter(&input[start..end])?;
        checkpoint(cancelled)?;
        if chunk.len() != end - start || chunk.iter().any(|v| !v.is_finite()) {
            return Err(IsolationError::InvalidOutput);
        }
        for (i, (out, sample)) in output[start..end].iter_mut().zip(chunk).enumerate() {
            if start > 0 && i < OVERLAP {
                let weight = (i + 1) as f32 / (OVERLAP + 1) as f32;
                *out = *out * (1.0 - weight) + sample * weight;
            } else {
                *out = sample;
            }
        }
        if end == input.len() {
            break;
        }
        start = end - OVERLAP;
    }
    if rate != RATE {
        output = resample_mono_aligned(&output, RATE, rate)
            .map_err(|_| IsolationError::InvalidOutput)?;
    }
    checkpoint(cancelled)?;
    // Both resamplers round up, so only the right guard can be longer.
    output.truncate(samples.len());
    if output.len() != samples.len() || output.iter().any(|x| !x.is_finite()) {
        return Err(IsolationError::InvalidOutput);
    }
    Ok(output)
}

pub(super) struct Transform {
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
    hann: Vec<f32>,
    frame: Vec<Complex32>,
    scratch: Vec<Complex32>,
}

impl Transform {
    pub(super) fn new() -> Self {
        let mut planner = FftPlanner::new();
        let forward = planner.plan_fft_forward(FFT);
        let inverse = planner.plan_fft_inverse(FFT);
        let len = forward
            .get_inplace_scratch_len()
            .max(inverse.get_inplace_scratch_len());
        Self {
            forward,
            inverse,
            hann: (0..FFT)
                .map(|i| 0.5 - 0.5 * (TAU * i as f32 / FFT as f32).cos())
                .collect(),
            frame: vec![Complex32::default(); FFT],
            scratch: vec![Complex32::default(); len],
        }
    }

    pub(super) fn filter(
        &mut self,
        input: &[f32],
        infer: impl FnOnce(Vec<f32>) -> Result<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let frames = input.len() / HOP + 1;
        let len = frames * BINS * 2;
        let mut spectrum = Vec::with_capacity(len);
        for center in (0..=input.len()).step_by(HOP) {
            for (i, (v, w)) in self.frame.iter_mut().zip(&self.hann).enumerate() {
                let index = (center + i).abs_diff(HALF);
                // Reflect without repeating the boundary. For very short
                // recordings where reflection is undefined, use zero padding.
                let sample = if index < input.len() {
                    input[index]
                } else if input.len() > HALF {
                    input[2 * input.len() - 2 - index]
                } else {
                    0.
                };
                *v = Complex32::new(sample * w, 0.);
            }
            self.forward
                .process_with_scratch(&mut self.frame, &mut self.scratch);
            for bin in &self.frame[..BINS] {
                spectrum.extend([bin.re, bin.im]);
            }
        }
        let filtered = infer(spectrum)?;
        if filtered.len() != len || filtered.iter().any(|v| !v.is_finite()) {
            return Err(IsolationError::InvalidOutput);
        }
        let mut pcm = vec![0.; input.len() + FFT];
        let mut norm = vec![0.; pcm.len()];
        for (n, pairs) in filtered.as_chunks::<{ 2 * BINS }>().0.iter().enumerate() {
            for (v, pair) in self.frame.iter_mut().zip(pairs.as_chunks::<2>().0) {
                *v = Complex32::new(pair[0], pair[1]);
            }
            for i in 1..HALF {
                self.frame[FFT - i] = self.frame[i].conj();
            }
            self.inverse
                .process_with_scratch(&mut self.frame, &mut self.scratch);
            for (i, (v, w)) in self.frame.iter().zip(&self.hann).enumerate() {
                pcm[n * HOP + i] += v.re * w;
                norm[n * HOP + i] += w * w;
            }
        }
        Ok((HALF..HALF + input.len())
            .map(|i| pcm[i] / (FFT as f32 * norm[i]))
            .collect())
    }
}
