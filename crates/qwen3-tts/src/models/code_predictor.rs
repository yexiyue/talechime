//! Code Predictor for Qwen3-TTS
//!
//! The code predictor generates acoustic tokens (groups 2-16) given the
//! semantic token (group 1) and the hidden state from the talker model.
//!
//! Architecture:
//! - 5 transformer layers with same structure as talker
//! - 15 codec embeddings (one per acoustic group)
//! - 15 lm_heads (one per acoustic group)

use anyhow::Result;
use candle_core::{D, DType, IndexOp, Module, Tensor};
use candle_nn::{Embedding, Linear, RmsNorm, VarBuilder, embedding, linear_no_bias, rms_norm};

use super::config::Qwen3TTSConfig;
use super::kv_cache::{AnyKVCache, KVCache, PreAllocKVCache};
use super::transformer::{DecoderLayer, RoPEType, RotaryEmbedding};

#[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
mod graph;
mod session;

pub use session::CodePredictorSession;

/// Code predictor configuration
#[derive(Debug, Clone)]
pub struct CodePredictorConfig {
    /// Hidden dimension
    pub hidden_size: usize,
    /// Intermediate size for MLP
    pub intermediate_size: usize,
    /// Number of transformer layers
    pub num_hidden_layers: usize,
    /// Number of attention heads
    pub num_attention_heads: usize,
    /// Number of KV heads (for GQA)
    pub num_key_value_heads: usize,
    /// Head dimension
    pub head_dim: usize,
    /// RMS norm epsilon
    pub rms_norm_eps: f64,
    /// RoPE theta
    pub rope_theta: f64,
    /// Vocabulary size for codec tokens
    pub vocab_size: usize,
    /// Number of code groups (total, including semantic)
    pub num_code_groups: usize,
    /// Codec embedding dimension (may differ from hidden_size for CustomVoice models)
    /// When different from hidden_size, a small_to_mtp_projection is used
    pub codec_embed_dim: Option<usize>,
}

impl Default for CodePredictorConfig {
    fn default() -> Self {
        Self {
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 5,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1000000.0,
            vocab_size: 2048,
            num_code_groups: 16,
            codec_embed_dim: None, // When None, uses hidden_size
        }
    }
}

impl CodePredictorConfig {
    /// Create config from parsed HuggingFace config.json.
    ///
    /// When the talker hidden_size differs from the code predictor hidden_size
    /// (e.g. 1.7B models: talker=2048, CP=1024), `codec_embed_dim` is set to
    /// the talker's hidden_size so the `small_to_mtp_projection` layer is created.
    pub fn from_parsed(parsed: &super::config::ParsedModelConfig) -> Self {
        let codec_embed_dim = if parsed.talker_hidden_size != parsed.cp_hidden_size {
            Some(parsed.talker_hidden_size)
        } else {
            None
        };
        Self {
            hidden_size: parsed.cp_hidden_size,
            intermediate_size: parsed.cp_intermediate_size,
            num_hidden_layers: parsed.cp_num_hidden_layers,
            num_attention_heads: parsed.cp_num_attention_heads,
            num_key_value_heads: parsed.cp_num_key_value_heads,
            head_dim: parsed.cp_head_dim,
            rms_norm_eps: parsed.cp_rms_norm_eps,
            rope_theta: parsed.cp_rope_theta,
            vocab_size: parsed.cp_vocab_size,
            num_code_groups: parsed.cp_num_code_groups,
            codec_embed_dim,
        }
    }

    /// Get the codec embedding dimension (defaults to hidden_size)
    pub fn codec_embed_dim(&self) -> usize {
        self.codec_embed_dim.unwrap_or(self.hidden_size)
    }

    /// Create config for CustomVoice model
    pub fn custom_voice() -> Self {
        Self {
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 5,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1000000.0,
            vocab_size: 2048,
            num_code_groups: 16,
            codec_embed_dim: Some(2048), // CustomVoice uses 2048-dim codec embeddings
        }
    }

    /// Create a Qwen3TTSConfig for building decoder layers
    fn to_layer_config(&self) -> Qwen3TTSConfig {
        Qwen3TTSConfig {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: Some(self.num_key_value_heads),
            head_dim_override: Some(self.head_dim),
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            vocab_size: self.vocab_size,
            ..Default::default()
        }
    }
}

/// Code predictor model
pub struct CodePredictor {
    /// Codec embeddings for each acoustic group (0-14 for groups 2-16)
    codec_embeddings: Vec<Embedding>,
    #[cfg(feature = "vulkan")]
    normalized_embeddings: Option<Vec<Tensor>>,
    /// Projection from codec_embed_dim to hidden_size (for CustomVoice models)
    small_to_mtp_projection: Option<Linear>,
    /// Transformer layers
    layers: Vec<DecoderLayer>,
    /// Final normalization
    norm: RmsNorm,
    /// LM heads for each acoustic group (0-14 for groups 2-16)
    lm_heads: Vec<Linear>,
    /// Rotary embeddings
    rope: RoPEType,
    /// Configuration
    config: CodePredictorConfig,
    /// Cached causal mask for prefill (always 2×2, created once)
    prefill_mask: Tensor,
    /// Device (needed for PreAllocKVCache creation)
    device: candle_core::Device,
    /// Compute dtype (needed for PreAllocKVCache creation)
    dtype: DType,
}

impl CodePredictor {
    /// Input width of `talker_hidden` and `semantic_embed`: the talker hidden
    /// size, which differs from `config.hidden_size` when a
    /// `small_to_mtp_projection` bridges the two.
    pub fn codec_embed_dim(&self) -> usize {
        self.config.codec_embed_dim()
    }

    /// Create new code predictor
    pub fn new(config: CodePredictorConfig, vb: VarBuilder) -> Result<Self> {
        anyhow::ensure!(
            config.num_code_groups >= 2,
            "expected at least one acoustic code group"
        );
        let layer_config = config.to_layer_config();
        let num_acoustic_groups = config.num_code_groups - 1;
        let codec_embed_dim = config.codec_embed_dim();

        // Create codec embeddings (one per acoustic group)
        // Note: for CustomVoice, codec_embed_dim (2048) differs from hidden_size (1024)
        let mut codec_embeddings = Vec::with_capacity(num_acoustic_groups);
        for i in 0..num_acoustic_groups {
            codec_embeddings.push(embedding(
                config.vocab_size,
                codec_embed_dim,
                vb.pp(format!("model.codec_embedding.{}", i)),
            )?);
        }

        // Projection layer for CustomVoice models (2048 -> 1024)
        let small_to_mtp_projection = if codec_embed_dim != config.hidden_size {
            Some(candle_nn::linear(
                codec_embed_dim,
                config.hidden_size,
                vb.pp("small_to_mtp_projection"),
            )?)
        } else {
            None
        };

        // Create transformer layers
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(DecoderLayer::new(
                &layer_config,
                vb.pp(format!("model.layers.{}", i)),
            )?);
        }

        // Final norm
        let norm = rms_norm(config.hidden_size, config.rms_norm_eps, vb.pp("model.norm"))?;

        // LM heads (one per acoustic group)
        let mut lm_heads = Vec::with_capacity(num_acoustic_groups);
        for i in 0..num_acoustic_groups {
            lm_heads.push(linear_no_bias(
                config.hidden_size,
                config.vocab_size,
                vb.pp(format!("lm_head.{}", i)),
            )?);
        }

        // Rotary embeddings
        let rope = RoPEType::Standard(RotaryEmbedding::new(
            config.head_dim,
            1024, // Max sequence length for code predictor
            config.rope_theta,
            vb.device(),
        )?);

        // Pre-build the 2×2 causal mask for prefill (talker_hidden + semantic_embed).
        // This never changes, so building it once avoids per-frame allocation.
        let prefill_mask = super::transformer::create_causal_mask(2, 0, vb.device())?;

        let device = vb.device().clone();
        let dtype = vb.dtype();

        // Freeze the F32 normalization and rounding of the lookup table at load.
        // Recomputing RMS per token can change sampled codes when reduction
        // order varies. Residuals and the talker still use the raw embedding.
        #[cfg(feature = "vulkan")]
        let normalized_embeddings =
            if device.is_vulkan() && small_to_mtp_projection.is_none() && !layers.is_empty() {
                Some(
                    codec_embeddings
                        .iter()
                        .take(num_acoustic_groups - 1)
                        .map(|e| layers[0].normalize_table(e.embeddings()))
                        .collect::<Result<Vec<_>>>()?,
                )
            } else {
                None
            };

        Ok(Self {
            #[cfg(feature = "vulkan")]
            normalized_embeddings,
            codec_embeddings,
            small_to_mtp_projection,
            layers,
            norm,
            lm_heads,
            rope,
            config,
            prefill_mask,
            device,
            dtype,
        })
    }

    /// Generate next token logits for a specific group
    ///
    /// # Arguments
    /// * `hidden` - Hidden states from forward pass, shape [batch, seq, hidden]
    /// * `group_idx` - Which acoustic group (0-14 for groups 2-16)
    /// * `position` - Which position to use for prediction
    pub fn get_logits(&self, hidden: &Tensor, group_idx: usize, position: usize) -> Result<Tensor> {
        let pos_hidden = hidden.i((.., position..position + 1, ..))?;
        Ok(self.lm_heads[group_idx].forward(&pos_hidden)?)
    }

    /// Run a prefill pass through the code predictor transformer layers.
    ///
    /// Takes pre-built hidden states (e.g. talker_hidden concatenated with code
    /// embeddings), runs through all layers with KV caches, and returns the
    /// normed hidden states. Use `get_logits` to extract per-group predictions.
    ///
    /// This is a low-level method for reference validation.
    pub fn forward_prefill(
        &self,
        hidden: &Tensor,
        _prev_codes: &[u32],
        kv_caches: &mut [AnyKVCache],
    ) -> Result<Tensor> {
        let device = hidden.device();
        let input = if let Some(proj) = &self.small_to_mtp_projection {
            proj.forward(hidden)?
        } else {
            hidden.clone()
        };

        let seq_len = input.dim(1)?;
        let mask = self.create_causal_mask(seq_len, device)?;

        let mut h = input;
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &self.rope, Some(&mask), Some(&mut kv_caches[i]), 0)?;
        }
        Ok(self.norm.forward(&h)?)
    }

    /// Create a set of KV caches for the code predictor (one per layer).
    ///
    /// Callers should create this once and pass it to [`CodePredictor::generate_acoustic_codes`]
    /// on each frame — the method resets the caches internally, avoiding
    /// per-frame allocation.
    pub fn new_kv_caches(&self) -> Vec<AnyKVCache> {
        // Code predictor: 2 prefill + 15 decode = 17 max tokens
        const CP_MAX_SEQ: usize = 17;
        #[cfg(feature = "vulkan")]
        let preallocate_prefix =
            self.device.is_vulkan() && self.config.num_code_groups <= CP_MAX_SEQ;
        #[cfg(not(feature = "vulkan"))]
        let preallocate_prefix = false;
        #[cfg(feature = "rocm")]
        let preallocate_prefix = preallocate_prefix
            || (self.device.is_rocm() && self.config.num_code_groups <= CP_MAX_SEQ);

        (0..self.config.num_hidden_layers)
            .map(|_| {
                if self.device.is_cuda() || self.device.is_metal() || preallocate_prefix {
                    PreAllocKVCache::new(
                        1, // batch
                        self.config.num_key_value_heads,
                        CP_MAX_SEQ,
                        self.config.head_dim,
                        self.dtype,
                        &self.device,
                    )
                    .map(AnyKVCache::PreAlloc)
                    .unwrap_or_else(|_| AnyKVCache::Concat(KVCache::new()))
                } else {
                    AnyKVCache::Concat(KVCache::new())
                }
            })
            .collect()
    }

    /// Generate all 15 acoustic tokens autoregressively.
    ///
    /// Each acoustic code is predicted conditioned on the talker hidden state,
    /// the semantic token embedding, and all previously generated acoustic codes.
    /// Uses KV caching for sequential generation.
    ///
    /// # Arguments
    /// * `talker_hidden` - Hidden state from talker model, shape `[batch, 1, hidden]`
    /// * `semantic_embed` - Embedding of semantic token, shape `[batch, 1, hidden]`
    /// * `cp_kv_caches` - Reusable KV caches (created via [`CodePredictor::new_kv_caches`]). Reset internally each call.
    ///
    /// # Returns
    /// GPU tensor of shape `[num_acoustic]` containing the 15 acoustic code IDs.
    /// Stays on device to avoid GPU→CPU sync; callers should use tensor ops directly.
    pub fn generate_acoustic_codes(
        &self,
        talker_hidden: &Tensor,
        semantic_embed: &Tensor,
        cp_kv_caches: &mut [AnyKVCache],
    ) -> Result<Tensor> {
        self.generate_inner(talker_hidden, semantic_embed, cp_kv_caches, None)
    }

    fn generate_inner(
        &self,
        talker_hidden: &Tensor,
        semantic_embed: &Tensor,
        cp_kv_caches: &mut [AnyKVCache],
        mut embeddings: Option<&mut Vec<Tensor>>,
    ) -> Result<Tensor> {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!("code_predictor_inner").entered();

        // Reset caches from previous frame
        #[cfg(feature = "profiling")]
        let _reset_span = tracing::info_span!("code_predictor_cache_reset").entered();
        for cache in cp_kv_caches.iter_mut() {
            cache.reset();
        }
        #[cfg(feature = "profiling")]
        drop(_reset_span);

        let device = talker_hidden.device();
        let num_acoustic = self.config.num_code_groups - 1; // 15 acoustic codes

        // Step 1: Prefill with [talker_hidden, semantic_embed]
        #[cfg(feature = "profiling")]
        let _prefill_span = tracing::info_span!("code_predictor_prefill").entered();
        let input = Tensor::cat(&[talker_hidden, semantic_embed], 1)?;

        // Apply projection if needed (CustomVoice: 2048 -> 1024)
        let input = if let Some(proj) = &self.small_to_mtp_projection {
            proj.forward(&input)?
        } else {
            input
        };

        let seq_len = input.dim(1)?;
        // Use cached mask for the standard 2-token prefill, create on-the-fly otherwise
        let dynamic_mask;
        let attention_mask = if seq_len == 2 {
            Some(&self.prefill_mask)
        } else {
            dynamic_mask = self.create_causal_mask(seq_len, device)?;
            Some(&dynamic_mask)
        };

        // The cache was reset above. For a short prefill, Vulkan SDPA
        // implements the same causal triangle without materializing scores.
        #[cfg(feature = "vulkan")]
        let attention_mask = attention_mask.filter(|_| {
            !super::transformer::use_vulkan_sdpa(device, seq_len, self.config.head_dim)
        });
        let mut hidden = input;
        for (i, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward(
                &hidden,
                &self.rope,
                attention_mask,
                Some(&mut cp_kv_caches[i]),
                0,
            )?;
        }
        hidden = self.norm.forward(&hidden)?;
        #[cfg(feature = "profiling")]
        drop(_prefill_span);

        // Step 2: Predict first acoustic code from last position
        // Keep each argmax output intact for the following embedding lookup.
        // Rebuilding the full vector with slice_assign would force a host
        // fallback at every step on Vulkan.
        let last_hidden = hidden.i((.., seq_len - 1..seq_len, ..))?;
        let logits = self.lm_heads[0].forward(&last_hidden)?;
        let codes = Tensor::zeros(num_acoustic, DType::U32, device)?;
        let mut prev_code = logits.argmax(D::Minus1)?.reshape(1)?;
        codes.slice_set(&prev_code, 0, 0)?;

        // Step 3: Autoregressively generate remaining 14 codes
        for (offset, group_idx) in (seq_len..).zip(1..num_acoustic) {
            #[cfg(feature = "profiling")]
            let _step_span =
                tracing::info_span!("code_predictor_acoustic_step", group = group_idx).entered();
            // Embed previous code using the previous group's embedding (stays on GPU)
            let code_embed = self.codec_embeddings[group_idx - 1].forward(&prev_code)?;
            let code_embed = code_embed.unsqueeze(0)?; // [1, 1, codec_embed_dim]

            // The residual sum uses the original codebook width, before projection.
            if let Some(ref mut saved) = embeddings {
                saved.push(code_embed.clone());
            }

            // Apply projection if needed
            let code_embed = if let Some(proj) = &self.small_to_mtp_projection {
                proj.forward(&code_embed)?
            } else {
                code_embed
            };

            // Single token attending to all previous positions via KV cache —
            // no masking needed (all-zeros mask is a no-op).
            let mut h = code_embed;
            for (i, layer) in self.layers.iter().enumerate() {
                #[cfg(feature = "vulkan")]
                if i == 0
                    && let Some(tables) = &self.normalized_embeddings
                {
                    let normed = tables[group_idx - 1].embedding(&prev_code)?.unsqueeze(0)?;
                    h = layer.forward_normed(
                        &h,
                        &normed,
                        &self.rope,
                        None,
                        Some(&mut cp_kv_caches[i]),
                        offset,
                    )?;
                    continue;
                }
                h = layer.forward(&h, &self.rope, None, Some(&mut cp_kv_caches[i]), offset)?;
            }
            h = self.norm.forward(&h)?;

            // Predict next code (stays on GPU)
            let logits = self.lm_heads[group_idx].forward(&h)?;
            prev_code = logits.argmax(D::Minus1)?.reshape(1)?;
            codes.slice_set(&prev_code, 0, group_idx)?;
        }

        if let Some(saved) = embeddings {
            let last = num_acoustic - 1;
            saved.push(
                self.codec_embeddings[last]
                    .forward(&prev_code)?
                    .unsqueeze(0)?,
            );
        }
        Ok(codes)
    }

    fn create_causal_mask(&self, seq_len: usize, device: &candle_core::Device) -> Result<Tensor> {
        super::transformer::create_causal_mask(seq_len, 0, device)
    }

    /// Get acoustic code embedding for a specific group
    ///
    /// group_idx: 0-14 for acoustic groups 2-16
    /// Returns: [1, 1, codec_embed_dim] tensor
    pub fn get_acoustic_embedding(
        &self,
        code: u32,
        group_idx: usize,
        device: &candle_core::Device,
    ) -> Result<Tensor> {
        if group_idx >= self.codec_embeddings.len() {
            anyhow::bail!(
                "Invalid group_idx {} (max {})",
                group_idx,
                self.codec_embeddings.len() - 1
            );
        }
        let code_tensor = Tensor::new(&[code], device)?;
        let embed = self.codec_embeddings[group_idx].forward(&code_tensor)?;
        Ok(embed.unsqueeze(0)?) // [1, 1, codec_embed_dim]
    }

    /// Embed a sequence of codes for a specific acoustic group.
    ///
    /// Used by ICL voice cloning to build reference codec embeddings.
    ///
    /// # Arguments
    /// * `group_idx` — acoustic group (0–14 for codebook groups 2–16)
    /// * `codes` — 1-D i64 tensor of codec token IDs, shape `[T]`
    ///
    /// # Returns
    /// Tensor of shape `[1, T, codec_embed_dim]`
    pub fn embed_codes_for_group(&self, group_idx: usize, codes: &Tensor) -> Result<Tensor> {
        if group_idx >= self.codec_embeddings.len() {
            anyhow::bail!(
                "Invalid group_idx {} (max {})",
                group_idx,
                self.codec_embeddings.len() - 1
            );
        }
        let embed = self.codec_embeddings[group_idx].forward(codes)?; // [T, codec_embed_dim]
        Ok(embed.unsqueeze(0)?) // [1, T, codec_embed_dim]
    }

    /// Get sum of all acoustic code embeddings
    ///
    /// acoustic_codes: 15 acoustic codes for groups 2-16
    /// Returns: [1, 1, codec_embed_dim] tensor with summed embeddings
    pub fn get_acoustic_embeddings_sum(
        &self,
        acoustic_codes: &[u32],
        device: &candle_core::Device,
    ) -> Result<Tensor> {
        if acoustic_codes.len() != self.codec_embeddings.len() {
            anyhow::bail!(
                "Expected {} acoustic codes, got {}",
                self.codec_embeddings.len(),
                acoustic_codes.len()
            );
        }

        let embeddings = acoustic_codes
            .iter()
            .enumerate()
            .map(|(i, &code)| self.get_acoustic_embedding(code, i, device))
            .collect::<Result<Vec<_>>>()?;
        sum_codebook_embeddings(&embeddings)
    }

    /// Get sum of all acoustic code embeddings from a GPU tensor.
    ///
    /// Like `get_acoustic_embeddings_sum` but takes codes as a \[num_acoustic\] tensor
    /// already on device, avoiding 15 small CPU→GPU transfers.
    pub fn get_acoustic_embeddings_sum_from_tensor(
        &self,
        acoustic_codes: &Tensor,
    ) -> Result<Tensor> {
        sum_codebook_embeddings(&self.acoustic_embeddings_from_tensor(acoustic_codes)?)
    }

    /// Sum semantic and acoustic embeddings with one final dtype conversion.
    pub(crate) fn get_codec_embeddings_sum_from_tensor(
        &self,
        semantic_embed: &Tensor,
        acoustic_codes: &Tensor,
    ) -> Result<Tensor> {
        let mut embeddings = self.acoustic_embeddings_from_tensor(acoustic_codes)?;
        embeddings.insert(0, semantic_embed.clone());
        sum_codebook_embeddings(&embeddings)
    }

    fn acoustic_embeddings_from_tensor(&self, acoustic_codes: &Tensor) -> Result<Vec<Tensor>> {
        let n = acoustic_codes.dim(0)?;
        if n != self.codec_embeddings.len() {
            anyhow::bail!(
                "Expected {} acoustic codes, got {}",
                self.codec_embeddings.len(),
                n
            );
        }

        (0..n)
            .map(|i| {
                let code = acoustic_codes.narrow(0, i, 1)?;
                let embed = self.codec_embeddings[i].forward(&code)?.unsqueeze(0)?;
                Ok(embed)
            })
            .collect()
    }
}

pub(crate) fn sum_codebook_embeddings(embeddings: &[Tensor]) -> Result<Tensor> {
    anyhow::ensure!(!embeddings.is_empty(), "empty codebook embeddings");
    #[cfg(feature = "rocm")]
    if let Some(sum) = candle_core::rocm_backend::fused::sum_tensors(embeddings)? {
        return Ok(sum);
    }
    let dtype = embeddings[0].dtype();
    #[cfg(feature = "vulkan")]
    if embeddings[0].device().is_vulkan()
        && let Some(sum) = candle_core::vulkan_backend::shaders::try_sum_tensors(embeddings)?
    {
        return Ok(sum);
    }
    let stacked = Tensor::stack(embeddings, 0)?;
    // Avoid rounding after each addition of a low-precision codebook vector.
    let accumulated = match dtype {
        DType::BF16 | DType::F16 => stacked.to_dtype(DType::F32)?,
        _ => stacked,
    };
    Ok(accumulated.sum(0)?.to_dtype(dtype)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::VarMap;

    fn create_mock_vb(device: &Device) -> VarBuilder<'static> {
        let varmap = VarMap::new();
        VarBuilder::from_varmap(&varmap, DType::F32, device)
    }

    #[test]
    fn codebook_sum_retains_small_bf16_contributions() -> Result<()> {
        let embeddings = [256.0f32, 1.0, -256.0]
            .iter()
            .map(|&v| Tensor::new(&[[[v]]], &Device::Cpu)?.to_dtype(DType::BF16))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let actual = sum_codebook_embeddings(&embeddings)?;
        assert_eq!(actual.dtype(), DType::BF16);
        assert_eq!(
            actual
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![1.0]
        );
        assert!(sum_codebook_embeddings(&[]).is_err());
        Ok(())
    }

    #[test]
    fn test_config_default() {
        let config = CodePredictorConfig::default();
        assert_eq!(config.num_hidden_layers, 5);
        assert_eq!(config.num_code_groups, 16);
        assert_eq!(config.hidden_size, 1024);
    }

    #[test]
    fn test_code_predictor_construction() {
        let device = Device::Cpu;
        let vb = create_mock_vb(&device);

        let config = CodePredictorConfig {
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            vocab_size: 64,
            num_code_groups: 4,
            ..Default::default()
        };

        let predictor = CodePredictor::new(config, vb);
        assert!(predictor.is_ok());

        let predictor = predictor.unwrap();
        assert_eq!(predictor.codec_embeddings.len(), 3); // 4-1 acoustic groups
        assert_eq!(predictor.layers.len(), 2);
        assert_eq!(predictor.lm_heads.len(), 3);
    }
}
