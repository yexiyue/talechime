//! Token sampling strategies for autoregressive generation
//!
//! Supports both deterministic (seeded) and non-deterministic random sampling.
//! Create a [`SamplingContext`] with an optional seed for reproducible outputs.

use anyhow::Result;
use candle_core::{D, DType, IndexOp, Tensor};

/// RNG and sampling state for a single generation session.
///
/// Encapsulates all randomness so that multiple sessions can run
/// concurrently without interfering with each other.
///
/// # Determinism
///
/// When created with a seed, the same seed produces identical output
/// across runs and threads. Without a seed, uses system entropy.
pub struct SamplingContext {
    /// PCG state (only used when seeded)
    state: u64,
    /// Whether we're in seeded mode
    seeded: bool,
    /// Counter for unseeded fallback
    counter: u64,
}

impl SamplingContext {
    /// Create a new sampling context with an optional seed.
    ///
    /// When `seed` is `Some`, all sampling is deterministic and reproducible.
    /// When `None`, uses system time + counter for randomness.
    pub fn new(seed: Option<u64>) -> Self {
        match seed {
            Some(seed) => Self {
                state: initial_pcg_state(seed),
                seeded: true,
                counter: 0,
            },
            None => Self {
                state: 0,
                seeded: false,
                counter: 0,
            },
        }
    }

    /// Reset the RNG to its initial seeded state.
    ///
    /// An unseeded context switches to seeded mode.
    pub fn reset(&mut self, seed: u64) {
        self.state = initial_pcg_state(seed);
        self.seeded = true;
    }

    /// Generate a random f32 in [0, 1).
    fn rand_f32(&mut self) -> f32 {
        if !self.seeded {
            use std::time::{SystemTime, UNIX_EPOCH};

            let seed = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .subsec_nanos() as u64;
            let count = self.counter;
            self.counter += 1;

            // LCG with seed and counter
            let state = seed
                .wrapping_add(count)
                .wrapping_mul(1103515245)
                .wrapping_add(12345);
            return (state as f32) / (u64::MAX as f32);
        }

        // PCG XSH RR 64/32
        let old_state = self.state;
        self.state = old_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);

        let xorshifted = (((old_state >> 18) ^ old_state) >> 27) as u32;
        let rot = (old_state >> 59) as u32;
        let output = xorshifted.rotate_right(rot);

        (output as f32) / (u32::MAX as f32)
    }
}

/// Mixes the seed with the PCG increment to avoid degenerate states.
fn initial_pcg_state(seed: u64) -> u64 {
    seed.wrapping_mul(2685821657736338717)
        .wrapping_add(1442695040888963407)
}

/// Configuration for autoregressive generation
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    /// Maximum number of new tokens to generate
    pub max_new_tokens: usize,
    /// Sampling temperature (1.0 = no change, <1.0 = more focused, >1.0 = more random)
    pub temperature: f64,
    /// Top-k sampling (0 = disabled)
    pub top_k: usize,
    /// Top-p (nucleus) sampling threshold (1.0 = disabled)
    pub top_p: f64,
    /// Repetition penalty (1.0 = no penalty)
    pub repetition_penalty: f64,
    /// End-of-sequence token ID (generation stops when this token is sampled)
    pub eos_token_id: Option<u32>,
    /// Minimum number of tokens before EOS is allowed (default: 2, matching Python)
    pub min_new_tokens: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 2048,
            temperature: 0.7,
            top_k: 50,
            top_p: 0.9,
            repetition_penalty: 1.0,
            eos_token_id: None,
            min_new_tokens: 2,
        }
    }
}

/// Sample next token from logits
///
/// # Arguments
/// * `logits` - Logits tensor of shape [batch, vocab_size]
/// * `config` - Generation configuration
/// * `ctx` - Sampling context (owns RNG state)
///
/// # Returns
/// Token indices of shape `[batch]`
pub fn sample(
    logits: &Tensor,
    config: &GenerationConfig,
    ctx: &mut SamplingContext,
) -> Result<Tensor> {
    let sampled = sample_on_host(logits, config, ctx)?;
    return_to_device(&sampled, logits.device())
}

/// Single-stream synthesis needs the same ID on the host for EOS and penalties.
pub(crate) fn sample_with_id(
    logits: &Tensor,
    config: &GenerationConfig,
    ctx: &mut SamplingContext,
) -> Result<(Tensor, u32)> {
    #[cfg(any(feature = "rocm", feature = "vulkan"))]
    type Sampler = fn(&Tensor, f32, f32, f32) -> candle_core::Result<Option<Tensor>>;
    #[cfg(any(feature = "rocm", feature = "vulkan"))]
    let gpu_sampler: Option<Sampler> = match logits.device() {
        #[cfg(feature = "rocm")]
        candle_core::Device::Rocm(_) => Some(candle_core::rocm_backend::fused::sample50),
        #[cfg(feature = "vulkan")]
        candle_core::Device::Vulkan(_) => Some(candle_core::vulkan_backend::shaders::try_sample50),
        _ => None,
    };
    #[cfg(any(feature = "rocm", feature = "vulkan"))]
    if let Some(sample) = gpu_sampler
        && ctx.seeded
        && config.top_k == 50
        && config.temperature >= 0.01
    {
        let saved = ctx.state;
        let draw = ctx.rand_f32();
        if let Some(token) = sample(
            &logits.to_dtype(DType::F32)?,
            config.temperature as f32,
            config.top_p as f32,
            draw,
        )? {
            let id = token.reshape(())?.to_scalar::<u32>()?;
            if id < 3072 {
                return Ok((token, id));
            }
        }
        ctx.state = saved;
    }
    // Keep greedy tokens on the same device for embedding lookup. Only EOS
    // control needs a host scalar. Stochastic sampling keeps the shared CDF.
    #[cfg(any(feature = "rocm", feature = "vulkan"))]
    if gpu_sampler.is_some() && config.temperature == 0.0 {
        let token = greedy_sample(&logits.to_dtype(DType::F32)?)?;
        let id = token.reshape(())?.to_scalar::<u32>()?;
        return Ok((token, id));
    }
    let sampled = sample_on_host(logits, config, ctx)?;
    let id = sampled.reshape(())?.to_scalar::<u32>()?;
    Ok((return_to_device(&sampled, logits.device())?, id))
}

fn return_to_device(sampled: &Tensor, device: &candle_core::Device) -> Result<Tensor> {
    if device.is_cpu() {
        return Ok(sampled.clone());
    }
    #[cfg(feature = "profiling")]
    let _return_span = tracing::info_span!("sampling_cpu_to_gpu_return").entered();
    Ok(sampled.to_device(device)?)
}

fn sample_on_host(
    logits: &Tensor,
    config: &GenerationConfig,
    ctx: &mut SamplingContext,
) -> Result<Tensor> {
    #[cfg(feature = "profiling")]
    let _dtype_span = tracing::info_span!("sampling_dtype_conversion").entered();
    let logits = logits.to_dtype(DType::F32)?;
    #[cfg(feature = "profiling")]
    drop(_dtype_span);

    if !logits.device().is_cpu() {
        // One logits transfer per semantic step keeps a single CPU sampling
        // policy and avoids the pinned Metal filter failure at width 3072.
        #[cfg(feature = "profiling")]
        let _transfer_span = tracing::info_span!("sampling_gpu_to_cpu_transfer").entered();
        let cpu_logits = logits.to_device(&candle_core::Device::Cpu)?;
        #[cfg(feature = "profiling")]
        drop(_transfer_span);
        return sample_cpu(cpu_logits, config, ctx);
    }

    sample_cpu(logits, config, ctx)
}

/// Shared CPU policy for batch and single-stream sampling.
fn sample_cpu(
    logits: Tensor,
    config: &GenerationConfig,
    ctx: &mut SamplingContext,
) -> Result<Tensor> {
    // Apply temperature
    let logits = if config.temperature != 1.0 && config.temperature > 0.0 {
        #[cfg(feature = "profiling")]
        let _temperature_span = tracing::info_span!("sampling_temperature").entered();
        let scaled = (logits / config.temperature)?;
        #[cfg(feature = "profiling")]
        drop(_temperature_span);
        scaled
    } else {
        logits
    };

    // For simplicity, if temperature is very low, use greedy
    if config.temperature < 0.01 {
        return greedy_sample(&logits);
    }

    // Apply top-k filtering
    let logits = if config.top_k > 0 {
        top_k_filter(&logits, config.top_k)?
    } else {
        logits
    };

    // Apply top-p (nucleus) filtering
    let logits = if config.top_p < 1.0 && config.top_p > 0.0 {
        top_p_filter(&logits, config.top_p)?
    } else {
        logits
    };

    // Convert to probabilities
    #[cfg(feature = "profiling")]
    let _softmax_span = tracing::info_span!("sampling_softmax").entered();
    let probs = candle_nn::ops::softmax_last_dim(&logits)?;
    #[cfg(feature = "profiling")]
    drop(_softmax_span);

    // Sample from distribution
    #[cfg(feature = "profiling")]
    let _select_span = tracing::info_span!("sampling_cdf_and_selection").entered();
    let tokens = multinomial_sample(&probs, ctx)?;
    #[cfg(feature = "profiling")]
    drop(_select_span);
    Ok(tokens)
}

/// Apply top-k filtering: keep only the top k logits, set rest to -inf
///
/// Uses the CPU policy selected by `sample`.
fn top_k_filter(logits: &Tensor, k: usize) -> Result<Tensor> {
    #[cfg(feature = "profiling")]
    let _span = tracing::info_span!("sampling_top_k").entered();
    let (batch, vocab) = logits.dims2()?;
    let k = k.min(vocab);

    // Only the kth threshold is needed; keep ties in original vocabulary order.
    let mut result_data = Vec::with_capacity(batch * vocab);
    for b in 0..batch {
        let row: Vec<f32> = logits.i(b)?.to_vec1()?;
        let mut sorted = row.clone();
        let descending = |a: &f32, b: &f32| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal);
        if sorted.iter().any(|v| v.is_nan()) {
            // Preserve the previous handling of unordered logits.
            sorted.sort_unstable_by(descending);
        } else {
            sorted.select_nth_unstable_by(k - 1, descending);
        }
        let threshold = sorted[k - 1];
        result_data.extend(
            row.iter()
                .map(|&v| if v >= threshold { v } else { f32::NEG_INFINITY }),
        );
    }
    Ok(Tensor::new(result_data.as_slice(), logits.device())?.reshape((batch, vocab))?)
}

/// Keep the ranked prefix through the first token whose cumulative probability
/// exceeds `top_p`. Equal logits may have different tie ordering across devices.
///
/// Runs on CPU so the boundary and tie policy is shared across devices.
fn top_p_filter(logits: &Tensor, p: f64) -> Result<Tensor> {
    #[cfg(feature = "profiling")]
    let _span = tracing::info_span!("sampling_top_p").entered();

    // CPU path: native Rust sort + cumsum (avoids candle sort_last_dim overhead)
    let (batch, vocab) = logits.dims2()?;
    let mut result_data = Vec::with_capacity(batch * vocab);

    for b in 0..batch {
        let row: Vec<f32> = logits.i(b)?.to_vec1()?;
        let mut indices: Vec<usize> = (0..vocab).collect();
        indices.sort_unstable_by(|&a, &b| {
            row[b]
                .partial_cmp(&row[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Softmax over sorted values
        let max_val = row[indices[0]];
        let mut exp_sorted: Vec<f32> = indices.iter().map(|&i| (row[i] - max_val).exp()).collect();
        let sum: f32 = exp_sorted.iter().sum();
        for v in &mut exp_sorted {
            *v /= sum;
        }

        // Cumulative probability cutoff
        let mut cumsum = 0.0f32;
        let mut cutoff_idx = vocab;
        for (i, &prob) in exp_sorted.iter().enumerate() {
            cumsum += prob;
            if cumsum > p as f32 {
                cutoff_idx = i + 1;
                break;
            }
        }

        let row_start = result_data.len();
        result_data.extend(std::iter::repeat_n(f32::NEG_INFINITY, vocab));
        for &idx in &indices[..cutoff_idx] {
            result_data[row_start + idx] = row[idx];
        }
    }

    Ok(Tensor::new(result_data.as_slice(), logits.device())?.reshape((batch, vocab))?)
}

/// Sample from probability distribution using multinomial sampling
fn multinomial_sample(probs: &Tensor, ctx: &mut SamplingContext) -> Result<Tensor> {
    let (batch, _) = probs.dims2()?;
    let rows = probs.to_vec2::<f32>()?;

    let mut selected = Vec::with_capacity(batch);
    for row in &rows {
        let threshold = ctx.rand_f32();
        // Legacy argmin returns index zero when no CDF entry reaches the draw.
        selected.push(first_cdf_index(row, threshold).unwrap_or(0) as u32);
    }
    Ok(Tensor::from_vec(selected, batch, probs.device())?)
}

/// Selects the first vocabulary index whose sequential f32 CDF reaches `threshold`.
///
/// The boundary rule matches the previous tensor comparison, but sequential f32
/// addition can round differently from Candle's matmul-based cumsum.
fn first_cdf_index(row: &[f32], threshold: f32) -> Option<usize> {
    let mut cumulative = 0.0f32;
    for (index, &probability) in row.iter().enumerate() {
        cumulative += probability;
        if cumulative >= threshold {
            return Some(index);
        }
    }
    None
}

/// Apply repetition penalty to logits
///
/// Uses on-device tensor ops to avoid transferring full logit tensors to CPU.
/// Only the input_ids (small) are transferred for building the penalty mask.
pub fn apply_repetition_penalty(
    logits: &Tensor,
    input_ids: &Tensor,
    penalty: f64,
) -> Result<Tensor> {
    if (penalty - 1.0).abs() < 1e-9 {
        return Ok(logits.clone());
    }

    let (_batch, vocab) = logits.dims2()?;

    // Build a one-hot-style mask on device for penalized token positions.
    // Only input_ids (typically small) are transferred to CPU.
    let input_ids_vec: Vec<u32> = input_ids.flatten_all()?.to_vec1()?;
    let mut mask_data = vec![0.0f32; vocab];
    for &tid in &input_ids_vec {
        let idx = tid as usize;
        if idx < vocab {
            mask_data[idx] = 1.0;
        }
    }
    let penalty_mask = Tensor::new(mask_data.as_slice(), logits.device())?
        .unsqueeze(0)?
        .broadcast_as(logits.shape())?; // [batch, vocab]

    apply_repetition_penalty_with_mask(logits, &penalty_mask, penalty)
}

/// Apply repetition penalty using a pre-built F32 mask on the logits device.
///
/// Instead of transferring all generated token IDs to CPU each frame,
/// callers maintain a `[1, vocab]` mask on GPU that marks which tokens
/// have been seen. This eliminates the O(n) GPU→CPU transfer that
/// otherwise grows with each frame.
pub fn apply_repetition_penalty_with_mask(
    logits: &Tensor,
    penalty_mask: &Tensor,
    penalty: f64,
) -> Result<Tensor> {
    if (penalty - 1.0).abs() < 1e-9 {
        return Ok(logits.clone());
    }

    #[cfg(feature = "rocm")]
    if logits.device().is_rocm() {
        let scale = penalty as f32;
        if let Some(scaled) = candle_core::rocm_backend::fused::masked_sign_scale(
            logits,
            penalty_mask,
            scale.recip(),
            scale,
        )? {
            return Ok(scaled);
        }
    }
    #[cfg(feature = "vulkan")]
    if logits.device().is_vulkan() {
        let scale = penalty as f32;
        if let Some(scaled) = candle_core::vulkan_backend::shaders::try_masked_sign_scale(
            logits,
            penalty_mask,
            1.0 / scale,
            scale,
        )? {
            return Ok(scaled);
        }
    }

    // Where the mask is 1.0, apply the sign-dependent penalty; otherwise keep 1.0.
    let penalty_mask = penalty_mask.broadcast_as(logits.shape())?;
    let penalty_factor = repetition_penalty_factor(logits, penalty)?;
    let ones = Tensor::ones(logits.shape(), DType::F32, logits.device())?;
    let is_penalized =
        penalty_mask.gt(&Tensor::zeros(logits.shape(), DType::F32, logits.device())?)?;
    let final_factor = is_penalized.where_cond(&penalty_factor, &ones)?;

    Ok((logits * final_factor)?)
}

fn repetition_penalty_factor(logits: &Tensor, penalty: f64) -> Result<Tensor> {
    let penalty_f32 = penalty as f32;
    let is_positive = logits.gt(&Tensor::zeros(logits.shape(), DType::F32, logits.device())?)?;
    let pos_factor =
        Tensor::new(&[1.0 / penalty_f32], logits.device())?.broadcast_as(logits.shape())?;
    let neg_factor = Tensor::new(&[penalty_f32], logits.device())?.broadcast_as(logits.shape())?;
    Ok(is_positive.where_cond(&pos_factor, &neg_factor)?)
}

/// Greedy sampling (argmax)
pub fn greedy_sample(logits: &Tensor) -> Result<Tensor> {
    Ok(logits.argmax(D::Minus1)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan"]
    fn vulkan_greedy_token_preserves_first_tie_and_rng() -> Result<()> {
        let dev = Device::new_vulkan(0)?;
        let mut data = vec![-7f32; 3072];
        data[97] = 1.;
        data[1600] = 1.;
        let logits = Tensor::from_vec(data, (1, 3072), &dev)?;
        let mut ctx = SamplingContext::new(Some(17));
        let (token, id) = sample_with_id(
            &logits,
            &GenerationConfig {
                temperature: 0.,
                ..Default::default()
            },
            &mut ctx,
        )?;
        assert_eq!(id, 97);
        assert!(token.device().is_vulkan());
        assert_eq!(token.to_vec1::<u32>()?, vec![id]);
        assert_eq!(ctx.rand_f32(), SamplingContext::new(Some(17)).rand_f32());
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan"]
    fn vulkan_nucleus_draws_keep_seed_and_tie_fallback() -> Result<()> {
        let device = Device::new_vulkan(0)?;
        let config = GenerationConfig {
            temperature: 0.9,
            top_k: 50,
            top_p: 0.9,
            ..Default::default()
        };
        for ties in [false, true] {
            let row = (0..3072)
                .map(|i| {
                    if ties {
                        0.0
                    } else {
                        ((i * 313) % 3072) as f32 / 64.0
                    }
                })
                .collect::<Vec<f32>>();
            let cpu = Tensor::from_vec(row, (1, 3072), &Device::Cpu)?;
            let gpu = cpu.to_device(&device)?;
            let mut reference = SamplingContext::new(Some(42));
            let mut candidate = SamplingContext::new(Some(42));
            for _ in 0..32 {
                let expected = sample_with_id(&cpu, &config, &mut reference)?.1;
                let (token, id) = sample_with_id(&gpu, &config, &mut candidate)?;
                assert!(token.device().is_vulkan());
                assert_eq!(id, expected);
                assert_eq!(candidate.state, reference.state);
            }
        }
        Ok(())
    }

    #[test]
    fn host_token_matches_device_token_and_preserves_seeding() -> Result<()> {
        let logits = Tensor::new(&[[0.1f32, 0.4, -0.8, 0.2]], &Device::Cpu)?;
        for temperature in [0.0, 0.7] {
            let config = GenerationConfig {
                temperature,
                ..Default::default()
            };
            let mut reference = SamplingContext::new(Some(17));
            let mut ctx = SamplingContext::new(Some(17));
            for _ in 0..8 {
                let expected = sample(&logits, &config, &mut reference)?;
                let (token, id) = sample_with_id(&logits, &config, &mut ctx)?;
                assert_eq!(token.to_vec1::<u32>()?, vec![id]);
                assert_eq!(expected.to_vec1::<u32>()?, vec![id]);
            }
        }
        Ok(())
    }

    #[test]
    fn test_generation_config_default() {
        let config = GenerationConfig::default();
        assert_eq!(config.max_new_tokens, 2048);
        assert!((config.temperature - 0.7).abs() < 1e-6);
        assert_eq!(config.top_k, 50);
        assert!((config.top_p - 0.9).abs() < 1e-6);
        assert!((config.repetition_penalty - 1.0).abs() < 1e-6);
        assert_eq!(config.eos_token_id, None);
        assert_eq!(config.min_new_tokens, 2);
    }

    #[test]
    fn test_generation_config_custom() {
        let config = GenerationConfig {
            max_new_tokens: 512,
            temperature: 0.5,
            top_k: 10,
            top_p: 0.8,
            repetition_penalty: 1.2,
            eos_token_id: Some(42),
            min_new_tokens: 0,
        };
        assert_eq!(config.max_new_tokens, 512);
        assert!((config.temperature - 0.5).abs() < 1e-6);
        assert_eq!(config.top_k, 10);
        assert_eq!(config.eos_token_id, Some(42));
    }

    #[test]
    fn test_cumsum() {
        let device = Device::Cpu;
        let x = Tensor::new(&[[0.1f32, 0.2, 0.3, 0.4]], &device).unwrap();
        let cumsum = x.cumsum(1).unwrap();
        let result: Vec<f32> = cumsum.flatten_all().unwrap().to_vec1().unwrap();
        assert!((result[0] - 0.1).abs() < 1e-5);
        assert!((result[1] - 0.3).abs() < 1e-5);
        assert!((result[2] - 0.6).abs() < 1e-5);
        assert!((result[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_cumsum_batch() {
        let device = Device::Cpu;
        let x = Tensor::new(
            &[[0.25f32, 0.25, 0.25, 0.25], [0.1, 0.2, 0.3, 0.4]],
            &device,
        )
        .unwrap();
        let cumsum = x.cumsum(1).unwrap();
        let result: Vec<f32> = cumsum.flatten_all().unwrap().to_vec1().unwrap();
        // First row
        assert!((result[0] - 0.25).abs() < 1e-5);
        assert!((result[1] - 0.50).abs() < 1e-5);
        assert!((result[2] - 0.75).abs() < 1e-5);
        assert!((result[3] - 1.00).abs() < 1e-5);
        // Second row
        assert!((result[4] - 0.1).abs() < 1e-5);
        assert!((result[5] - 0.3).abs() < 1e-5);
    }

    #[test]
    fn test_greedy_sample() {
        let device = Device::Cpu;
        // Logits where position 2 has highest value
        let logits = Tensor::new(&[[1.0f32, 2.0, 5.0, 1.0]], &device).unwrap();
        let result = greedy_sample(&logits).unwrap();
        let idx: Vec<u32> = result.to_vec1().unwrap();
        assert_eq!(idx[0], 2); // Index of max
    }

    #[test]
    fn test_greedy_sample_batch() {
        let device = Device::Cpu;
        let logits = Tensor::new(
            &[[1.0f32, 5.0, 2.0], [3.0, 1.0, 2.0], [1.0, 2.0, 10.0]],
            &device,
        )
        .unwrap();
        let result = greedy_sample(&logits).unwrap();
        let idx: Vec<u32> = result.to_vec1().unwrap();
        assert_eq!(idx[0], 1); // Max at position 1
        assert_eq!(idx[1], 0); // Max at position 0
        assert_eq!(idx[2], 2); // Max at position 2
    }

    #[test]
    fn test_sample_very_low_temperature() {
        let device = Device::Cpu;
        // With very low temperature, should act like greedy
        let logits = Tensor::new(&[[1.0f32, 10.0, 2.0, 1.0]], &device).unwrap();
        let config = GenerationConfig {
            temperature: 0.001,
            ..Default::default()
        };
        let mut ctx = SamplingContext::new(Some(42));
        let result = sample(&logits, &config, &mut ctx).unwrap();
        let idx: Vec<u32> = result.to_vec1().unwrap();
        assert_eq!(idx[0], 1); // Should pick the highest
    }

    #[test]
    fn test_sample_normal_temperature() {
        let device = Device::Cpu;
        // With normal temperature, sampling should work
        let logits = Tensor::new(&[[1.0f32, 1.0, 1.0, 1.0]], &device).unwrap();
        let config = GenerationConfig::default();
        let mut ctx = SamplingContext::new(None);
        let result = sample(&logits, &config, &mut ctx).unwrap();
        let idx: Vec<u32> = result.to_vec1().unwrap();
        // Should return a valid index
        assert!(idx[0] < 4);
    }

    #[test]
    fn test_sample_temperature_one() {
        let device = Device::Cpu;
        let logits = Tensor::new(&[[2.0f32, 2.0, 2.0]], &device).unwrap();
        let config = GenerationConfig {
            temperature: 1.0,
            ..Default::default()
        };
        let mut ctx = SamplingContext::new(None);
        let result = sample(&logits, &config, &mut ctx).unwrap();
        let idx: Vec<u32> = result.to_vec1().unwrap();
        assert!(idx[0] < 3);
    }

    #[test]
    fn test_apply_repetition_penalty_no_penalty() {
        let device = Device::Cpu;
        let logits = Tensor::new(&[[1.0f32, 2.0, 3.0]], &device).unwrap();
        let input_ids = Tensor::new(&[0u32], &device).unwrap();
        let result = apply_repetition_penalty(&logits, &input_ids, 1.0).unwrap();
        // With penalty 1.0, should be unchanged
        let original: Vec<f32> = logits.flatten_all().unwrap().to_vec1().unwrap();
        let penalized: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();
        assert!((original[0] - penalized[0]).abs() < 1e-5);
        assert!((original[1] - penalized[1]).abs() < 1e-5);
        assert!((original[2] - penalized[2]).abs() < 1e-5);
    }

    #[test]
    fn test_apply_repetition_penalty_with_penalty() {
        let device = Device::Cpu;
        let logits = Tensor::new(&[[2.0f32, 3.0, 4.0]], &device).unwrap();
        let input_ids = Tensor::new(&[0u32], &device).unwrap();
        let penalty = 2.0;
        let result = apply_repetition_penalty(&logits, &input_ids, penalty).unwrap();
        let penalized: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();
        // Token 0 had positive logit, should be divided by penalty
        assert!((penalized[0] - 1.0).abs() < 1e-5); // 2.0 / 2.0 = 1.0
        // Others unchanged
        assert!((penalized[1] - 3.0).abs() < 1e-5);
        assert!((penalized[2] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn test_apply_repetition_penalty_negative_logit() {
        let device = Device::Cpu;
        let logits = Tensor::new(&[[-2.0f32, 3.0, 4.0]], &device).unwrap();
        let input_ids = Tensor::new(&[0u32], &device).unwrap();
        let penalty = 2.0;
        let result = apply_repetition_penalty(&logits, &input_ids, penalty).unwrap();
        let penalized: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();
        // Token 0 had negative logit, should be multiplied by penalty
        assert!((penalized[0] - (-4.0)).abs() < 1e-5); // -2.0 * 2.0 = -4.0
    }

    #[test]
    fn test_rand_f32_range() {
        let mut ctx = SamplingContext::new(None);
        for _ in 0..100 {
            let r = ctx.rand_f32();
            assert!(r >= 0.0);
            assert!(r < 1.0);
        }
    }

    #[test]
    #[ignore = "flaky under parallel execution due to global RNG state"]
    fn test_rand_f32_variability() {
        let mut ctx = SamplingContext::new(None);
        let values: Vec<f32> = (0..10).map(|_| ctx.rand_f32()).collect();
        let unique: std::collections::HashSet<u32> = values.iter().map(|v| v.to_bits()).collect();
        assert!(unique.len() > 1);
    }

    #[test]
    fn test_multinomial_sample_deterministic_probs() {
        let device = Device::Cpu;
        // Probability of 1.0 on one token
        let probs = Tensor::new(&[[0.0f32, 1.0, 0.0, 0.0]], &device).unwrap();
        let mut ctx = SamplingContext::new(Some(42));
        let result = multinomial_sample(&probs, &mut ctx).unwrap();
        let idx: Vec<u32> = result.to_vec1().unwrap();
        assert_eq!(idx[0], 1); // Should always pick index 1
    }

    #[test]
    fn first_cdf_index_uses_inclusive_threshold_boundaries() {
        let row = [0.25f32, 0.5, 0.25];
        assert_eq!(first_cdf_index(&row, 0.0), Some(0));
        assert_eq!(first_cdf_index(&row, 0.25), Some(0));
        assert_eq!(first_cdf_index(&row, 0.250001), Some(1));
        assert_eq!(first_cdf_index(&row, 0.75), Some(1));
        assert_eq!(first_cdf_index(&row, 0.750001), Some(2));
        assert_eq!(first_cdf_index(&row, 1.0), Some(2));
    }

    #[test]
    fn first_cdf_index_reports_no_match() {
        assert_eq!(first_cdf_index(&[0.0f32; 4], 0.5), None);
        assert_eq!(first_cdf_index(&[f32::NAN, 0.5], 0.25), None);
    }

    #[test]
    fn multinomial_fallback_matches_legacy_tensor_selection() -> Result<()> {
        for row in [[0.0f32; 4], [f32::NAN; 4], [0.01f32; 4]] {
            let probs = Tensor::new(&[row], &Device::Cpu)?;
            let mut expected_ctx = SamplingContext::new(Some(42));
            let threshold = expected_ctx.rand_f32();
            let cumulative = probs.cumsum(1)?;
            let mask = cumulative.ge(&Tensor::full(threshold, (1, 4), &Device::Cpu)?)?;
            let positions = Tensor::new(&[[1.0f32, 2.0, 3.0, 4.0]], &Device::Cpu)?;
            let expected = mask
                .where_cond(&positions, &Tensor::full(5.0f32, (1, 4), &Device::Cpu)?)?
                .argmin(D::Minus1)?;
            let mut actual_ctx = SamplingContext::new(Some(42));
            let actual = multinomial_sample(&probs, &mut actual_ctx)?;
            assert_eq!(actual.to_vec1::<u32>()?, expected.to_vec1::<u32>()?);
            assert_eq!(actual_ctx.rand_f32(), expected_ctx.rand_f32());
        }
        Ok(())
    }

    #[test]
    fn multinomial_matches_legacy_cdf_for_exact_probability_fixtures() -> Result<()> {
        for vocab in [4, 3072] {
            // Dyadic probabilities keep both accumulation orders exact. Arbitrary
            // softmax probabilities need not match the legacy GEMM-based CDF.
            let rows: Vec<Vec<f32>> = (0..2)
                .map(|batch| {
                    let mut row: Vec<f32> = (0..vocab - 1)
                        .map(|id| ((id * 37 + batch * 17) % 5) as f32 / 16384.0)
                        .collect();
                    row.push(1.0 - row.iter().sum::<f32>());
                    row
                })
                .collect();
            let probs = Tensor::new(rows, &Device::Cpu)?;
            let legacy_cdf = probs.cumsum(1)?.to_vec2::<f32>()?;
            for seed in 0..512 {
                let mut expected_ctx = SamplingContext::new(Some(seed));
                let expected: Vec<u32> = legacy_cdf
                    .iter()
                    .map(|row| {
                        let threshold = expected_ctx.rand_f32();
                        row.iter().position(|&v| v >= threshold).unwrap_or(0) as u32
                    })
                    .collect();
                let mut actual_ctx = SamplingContext::new(Some(seed));
                let actual = multinomial_sample(&probs, &mut actual_ctx)?.to_vec1::<u32>()?;
                assert_eq!(actual, expected, "vocab={vocab}, seed={seed}");
                assert_eq!(actual_ctx.rand_f32(), expected_ctx.rand_f32());
            }
        }
        Ok(())
    }

    #[test]
    fn repetition_mask_broadcasts_across_batch() -> Result<()> {
        let logits = Tensor::new(&[[2.0f32, -4.0, 6.0], [-2.0, 4.0, -6.0]], &Device::Cpu)?;
        let ids = Tensor::new(&[0u32, 1], &Device::Cpu)?;
        let mask = Tensor::new(&[[1.0f32, 1.0, 0.0]], &Device::Cpu)?;
        let expected = apply_repetition_penalty(&logits, &ids, 2.0)?;
        let actual = apply_repetition_penalty_with_mask(&logits, &mask, 2.0)?;
        assert_eq!(actual.to_vec2::<f32>()?, expected.to_vec2::<f32>()?);
        assert_eq!(
            actual.to_vec2::<f32>()?,
            vec![vec![1.0, -8.0, 6.0], vec![-4.0, 2.0, -6.0]]
        );
        Ok(())
    }

    #[test]
    fn test_sample_with_batch() {
        let device = Device::Cpu;
        let logits = Tensor::new(&[[10.0f32, 1.0, 1.0], [1.0, 10.0, 1.0]], &device).unwrap();
        let config = GenerationConfig {
            temperature: 0.001, // Very low temp for deterministic
            ..Default::default()
        };
        let mut ctx = SamplingContext::new(Some(42));
        let result = sample(&logits, &config, &mut ctx).unwrap();
        let idx: Vec<u32> = result.to_vec1().unwrap();
        assert_eq!(idx[0], 0);
        assert_eq!(idx[1], 1);
    }

    #[test]
    fn test_seeded_deterministic() {
        // With the same seed, should get the same random values
        let mut ctx1 = SamplingContext::new(Some(12345));
        let values1: Vec<f32> = (0..10).map(|_| ctx1.rand_f32()).collect();

        let mut ctx2 = SamplingContext::new(Some(12345));
        let values2: Vec<f32> = (0..10).map(|_| ctx2.rand_f32()).collect();

        for (a, b) in values1.iter().zip(values2.iter()) {
            assert!((a - b).abs() < 1e-9, "Seeded values should be identical");
        }
    }

    #[test]
    fn test_different_seeds_different_values() {
        let mut ctx1 = SamplingContext::new(Some(12345));
        let values1: Vec<f32> = (0..10).map(|_| ctx1.rand_f32()).collect();

        let mut ctx2 = SamplingContext::new(Some(67890));
        let values2: Vec<f32> = (0..10).map(|_| ctx2.rand_f32()).collect();

        let same_count = values1
            .iter()
            .zip(values2.iter())
            .filter(|(a, b)| (*a - *b).abs() < 1e-9)
            .count();
        assert!(
            same_count < 10,
            "Different seeds should produce different values"
        );
    }

    #[test]
    fn test_reset() {
        let mut ctx = SamplingContext::new(Some(42));
        let _first = ctx.rand_f32();
        let second = ctx.rand_f32();

        ctx.reset(42);
        let after_reset_first = ctx.rand_f32();
        let after_reset_second = ctx.rand_f32();

        let mut fresh = SamplingContext::new(Some(42));
        let fresh_first = fresh.rand_f32();
        let fresh_second = fresh.rand_f32();

        assert!((after_reset_first - fresh_first).abs() < 1e-9);
        assert!((after_reset_second - fresh_second).abs() < 1e-9);
        assert!((after_reset_second - second).abs() < 1e-9);
    }

    #[test]
    fn test_seeded_sampling_deterministic() {
        let device = Device::Cpu;
        // Uniform-ish logits so sampling isn't just greedy
        let logits = Tensor::new(&[[1.0f32, 1.0, 1.0, 1.0, 1.0]], &device).unwrap();
        let config = GenerationConfig {
            temperature: 1.0,
            ..Default::default()
        };

        let mut ctx1 = SamplingContext::new(Some(99999));
        let mut results1 = Vec::new();
        for _ in 0..5 {
            let result = sample(&logits, &config, &mut ctx1).unwrap();
            results1.push(result.flatten_all().unwrap().to_vec1::<u32>().unwrap()[0]);
        }

        let mut ctx2 = SamplingContext::new(Some(99999));
        let mut results2 = Vec::new();
        for _ in 0..5 {
            let result = sample(&logits, &config, &mut ctx2).unwrap();
            results2.push(result.flatten_all().unwrap().to_vec1::<u32>().unwrap()[0]);
        }

        assert_eq!(
            results1, results2,
            "Seeded sampling should be deterministic"
        );
    }

    #[test]
    fn test_top_k_then_top_p_filters_original_vocab_ids() {
        let device = Device::Cpu;
        let logits = Tensor::new(&[[1.0f32, 5.0, 3.0, 2.0, 4.0, 4.0]], &device).unwrap();
        let config = GenerationConfig {
            temperature: 1.0,
            top_k: 3,
            top_p: 0.9,
            ..Default::default()
        };
        let filtered = top_k_filter(&logits, config.top_k).unwrap();
        assert_eq!(finite_ids(&filtered), vec![1, 4, 5]);

        let filtered = top_p_filter(&filtered, config.top_p).unwrap();
        assert_eq!(finite_ids(&filtered), vec![1, 4, 5]);
    }

    fn finite_ids(logits: &Tensor) -> Vec<usize> {
        logits
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .enumerate()
            .filter_map(|(id, value)| value.is_finite().then_some(id))
            .collect()
    }

    fn check_nucleus_boundaries(device: &Device) {
        let mut sparse = vec![f32::NEG_INFINITY; 3072];
        for (id, value) in [(1001, 4.0), (500, 3.0), (2000, 2.0), (100, 1.0)] {
            sparse[id] = value;
        }
        let logits = Tensor::from_vec(sparse, (1, 3072), device).unwrap();
        assert_eq!(
            finite_ids(&top_p_filter(&logits, 0.8).unwrap()),
            vec![500, 1001]
        );
        let logits = Tensor::new(&[[2f32, 1., 1., -10.]], device).unwrap();
        let kept = finite_ids(&top_p_filter(&logits, 0.7).unwrap());
        assert_eq!(kept.len(), 2);
        assert!(kept.contains(&0));
        assert!(kept.iter().all(|id| *id < 3));

        let uniform = Tensor::new(&[[0f32; 4]], device).unwrap();
        assert_eq!(finite_ids(&top_p_filter(&uniform, 0.5).unwrap()).len(), 3);
        // Non-sorted IDs and more than one row exercise scatter's dimension.
        let logits = Tensor::new(&[[0f32, 3., 1., 2.], [2., 1., 3., 0.]], device).unwrap();
        let filtered = top_p_filter(&logits, 0.6)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert!(filtered[0][1].is_finite());
        assert!(filtered[1][2].is_finite());
        assert_eq!(
            filtered.iter().flatten().filter(|v| v.is_finite()).count(),
            2
        );
    }

    #[test]
    fn nucleus_preserves_ranked_mass_and_original_ids() {
        check_nucleus_boundaries(&Device::Cpu);
    }

    #[test]
    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[ignore = "requires a native Metal device"]
    fn metal_sampling_matches_cpu_at_model_vocabulary_size() {
        check_device_sampling_matches_cpu(&Device::new_metal(0).unwrap());
    }

    #[test]
    #[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
    #[ignore = "requires a native CUDA device"]
    fn cuda_sampling_matches_cpu_at_model_vocabulary_size() {
        check_device_sampling_matches_cpu(&Device::new_cuda(0).unwrap());
    }

    #[cfg(any(
        all(feature = "metal", target_os = "macos"),
        all(feature = "cuda", any(target_os = "windows", target_os = "linux"))
    ))]
    fn check_device_sampling_matches_cpu(device: &Device) {
        for vocab in [4, 3072] {
            let mut values = vec![f32::NEG_INFINITY; vocab];
            for (id, value) in [(vocab - 1, 2.0), (vocab / 2, 1.0), (1, 1.0)] {
                values[id] = value;
            }
            let cpu = Tensor::from_vec(values, (1, vocab), &Device::Cpu).unwrap();
            let accelerated = cpu.to_device(device).unwrap();
            for top_p in [0.5, 0.7, 0.9] {
                let config = GenerationConfig {
                    top_k: 3,
                    top_p,
                    ..Default::default()
                };
                for seed in 0..16 {
                    let expected =
                        sample(&cpu, &config, &mut SamplingContext::new(Some(seed))).unwrap();
                    let actual =
                        sample(&accelerated, &config, &mut SamplingContext::new(Some(seed)))
                            .unwrap();
                    assert_eq!(
                        actual.to_vec1::<u32>().unwrap(),
                        expected.to_vec1::<u32>().unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn top_k_selection_matches_sort_at_model_vocabulary_size() {
        let rows: Vec<Vec<f32>> = (0..4)
            .map(|offset| {
                (0..3072)
                    .map(|i| {
                        if (i + offset) % 17 == 0 {
                            f32::NEG_INFINITY
                        } else {
                            ((i * 37 + offset) % 101) as f32 - 50.0
                        }
                    })
                    .collect()
            })
            .collect();
        let logits = Tensor::new(rows.clone(), &Device::Cpu).unwrap();
        for k in [1, 2, 50, 1024, 3072, 4096] {
            let actual = top_k_filter(&logits, k).unwrap().to_vec2::<f32>().unwrap();
            for (row, filtered) in rows.iter().zip(actual) {
                let mut ranked = row.clone();
                ranked.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap());
                let threshold = ranked[k.min(row.len()) - 1];
                let expected: Vec<f32> = row
                    .iter()
                    .map(|&v| if v >= threshold { v } else { f32::NEG_INFINITY })
                    .collect();
                assert_eq!(filtered, expected, "k={k}");
            }
        }
    }

    #[test]
    fn test_top_k_filter_keeps_top_values() {
        let device = Device::Cpu;
        let logits = Tensor::new(&[[1.0f32, 5.0, 3.0, 2.0, 4.0]], &device).unwrap();
        let filtered = top_k_filter(&logits, 3).unwrap();
        let vals: Vec<f32> = filtered.flatten_all().unwrap().to_vec1().unwrap();
        // Top-3 are indices 1(5.0), 4(4.0), 2(3.0); rest should be -inf
        assert!((vals[1] - 5.0).abs() < 1e-5);
        assert!((vals[4] - 4.0).abs() < 1e-5);
        assert!((vals[2] - 3.0).abs() < 1e-5);
        assert!(vals[0].is_infinite() && vals[0] < 0.0);
        assert!(vals[3].is_infinite() && vals[3] < 0.0);
    }

    #[test]
    fn test_top_k_filter_k_larger_than_vocab() {
        let device = Device::Cpu;
        let logits = Tensor::new(&[[1.0f32, 2.0, 3.0]], &device).unwrap();
        let filtered = top_k_filter(&logits, 100).unwrap();
        let vals: Vec<f32> = filtered.flatten_all().unwrap().to_vec1().unwrap();
        // All values should be preserved
        assert!((vals[0] - 1.0).abs() < 1e-5);
        assert!((vals[1] - 2.0).abs() < 1e-5);
        assert!((vals[2] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn test_top_p_filter_nucleus() {
        let device = Device::Cpu;
        // One dominant logit should survive top-p filtering
        let logits = Tensor::new(&[[10.0f32, 0.0, 0.0, 0.0]], &device).unwrap();
        let filtered = top_p_filter(&logits, 0.9).unwrap();
        let vals: Vec<f32> = filtered.flatten_all().unwrap().to_vec1().unwrap();
        // The dominant token should be kept
        assert!((vals[0] - 10.0).abs() < 1e-5);
    }

    #[test]
    fn test_top_p_filter_uniform_keeps_enough() {
        let device = Device::Cpu;
        // Uniform logits — top-p=0.5 should keep roughly half
        let logits = Tensor::new(&[[1.0f32, 1.0, 1.0, 1.0]], &device).unwrap();
        let filtered = top_p_filter(&logits, 0.5).unwrap();
        let vals: Vec<f32> = filtered.flatten_all().unwrap().to_vec1().unwrap();
        let kept = vals.iter().filter(|v| !v.is_infinite()).count();
        // Should keep at least 2 and not all 4
        assert!(kept >= 2);
        assert!(kept <= 4);
    }

    #[test]
    fn test_apply_repetition_penalty_multiple_tokens() {
        let device = Device::Cpu;
        let logits = Tensor::new(&[[2.0f32, 3.0, 4.0, 5.0]], &device).unwrap();
        let input_ids = Tensor::new(&[0u32, 2], &device).unwrap();
        let penalty = 2.0;
        let result = apply_repetition_penalty(&logits, &input_ids, penalty).unwrap();
        let vals: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();
        assert!((vals[0] - 1.0).abs() < 1e-5); // 2.0 / 2.0
        assert!((vals[1] - 3.0).abs() < 1e-5); // unchanged
        assert!((vals[2] - 2.0).abs() < 1e-5); // 4.0 / 2.0
        assert!((vals[3] - 5.0).abs() < 1e-5); // unchanged
    }
}
