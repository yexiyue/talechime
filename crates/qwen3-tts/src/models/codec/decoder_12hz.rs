//! 12Hz Audio Decoder for Qwen3-TTS
//!
//! Full decoder that converts discrete codec tokens to audio waveforms.
//! Uses the Mimi-based architecture with BigVGAN-style upsampling.

use anyhow::Result;
use candle_core::{D, DType, Device, IndexOp, Tensor};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

mod streaming;
mod tables;
pub(crate) use streaming::DecoderState;
#[cfg(test)]
use tables::decoder_attention_mask;
use tables::{DecoderTables, TableCache};

#[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
mod graph;

use super::{CausalConv1d, CausalTransConv1d, ConvNeXtBlock, DecoderBlock, SnakeBeta};

/// Configuration for the 12Hz decoder
#[derive(Debug, Clone)]
pub struct Decoder12HzConfig {
    /// Codebook dimension (512)
    pub codebook_dim: usize,
    /// Latent dimension for transformer (1024)
    pub latent_dim: usize,
    /// Hidden size for transformer (512)
    pub hidden_size: usize,
    /// Number of transformer layers (8)
    pub num_layers: usize,
    /// Causal attention window in codec frames, including the current frame.
    pub sliding_window: usize,
    /// Number of attention heads (16)
    pub num_heads: usize,
    /// Head dimension (64)
    pub head_dim: usize,
    /// Intermediate size for MLP (1024)
    pub intermediate_size: usize,
    /// Number of quantizers (16)
    pub num_quantizers: usize,
    /// Codebook size (2048)
    pub codebook_size: usize,
    /// Upsampling ratios for pre-upsampling (2, 2)
    pub upsampling_ratios: Vec<usize>,
    /// Decoder dimension (1536)
    pub decoder_dim: usize,
    /// Upsample rates for decoder blocks (8, 5, 4, 3)
    pub upsample_rates: Vec<usize>,
    /// RMS norm epsilon
    pub rms_norm_eps: f64,
    /// RoPE theta
    pub rope_theta: f64,
    /// Layer scale initial value
    pub layer_scale: f64,
}

impl Default for Decoder12HzConfig {
    fn default() -> Self {
        Self {
            codebook_dim: 512,
            latent_dim: 1024,
            hidden_size: 512,
            num_layers: 8,
            sliding_window: 72,
            num_heads: 16,
            head_dim: 64,
            intermediate_size: 1024,
            num_quantizers: 16,
            codebook_size: 2048,
            upsampling_ratios: vec![2, 2],
            decoder_dim: 1536,
            upsample_rates: vec![8, 5, 4, 3],
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            layer_scale: 0.01,
        }
    }
}

/// Upsample stage with CausalTransConv + ConvNeXtBlock
pub struct UpsampleStage {
    /// Transposed convolution for upsampling
    pub trans_conv: CausalTransConv1d,
    convnext: ConvNeXtBlock,
}

impl UpsampleStage {
    /// Create from weight tensors
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        trans_conv_weight: Tensor,
        trans_conv_bias: Tensor,
        convnext_dwconv_weight: Tensor,
        convnext_dwconv_bias: Tensor,
        convnext_norm_weight: Tensor,
        convnext_norm_bias: Tensor,
        convnext_pwconv1_weight: Tensor,
        convnext_pwconv1_bias: Tensor,
        convnext_pwconv2_weight: Tensor,
        convnext_pwconv2_bias: Tensor,
        convnext_gamma: Tensor,
        stride: usize,
    ) -> Result<Self> {
        let trans_conv =
            CausalTransConv1d::from_weights(trans_conv_weight, Some(trans_conv_bias), stride)?;
        let convnext = ConvNeXtBlock::from_weights(
            convnext_dwconv_weight,
            Some(convnext_dwconv_bias),
            convnext_norm_weight,
            convnext_norm_bias,
            convnext_pwconv1_weight,
            convnext_pwconv1_bias,
            convnext_pwconv2_weight,
            convnext_pwconv2_bias,
            convnext_gamma,
        )?;

        Ok(Self {
            trans_conv,
            convnext,
        })
    }

    /// Forward pass
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let hidden = self.trans_conv.forward(x)?;
        self.convnext.forward(&hidden)
    }
}

/// Freeze placement before loading speech weights. The native window keeps
/// the full receptive field on a shared heap. Separate heaps use stage-local
/// history to avoid moving or recomputing the full window every chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodePlan {
    Native,
    #[cfg(feature = "vulkan")]
    Vulkan,
    #[cfg(feature = "vulkan")]
    CpuCodec,
}

impl DecodePlan {
    pub(crate) fn for_device(device: &Device) -> Self {
        #[cfg(feature = "vulkan")]
        if let Device::Vulkan(gpu) = device {
            return Self::vulkan(gpu.prefers_device_decode(), gpu.host_shared_memory());
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = device;
        Self::Native
    }

    #[cfg(feature = "vulkan")]
    fn vulkan(prefer_device: bool, shared: bool) -> Self {
        match (prefer_device, shared) {
            (false, _) => Self::CpuCodec,
            (true, true) => Self::Native,
            (true, false) => Self::Vulkan,
        }
    }

    pub(crate) fn codec_device(self, backbone: &Device) -> &Device {
        #[cfg(feature = "vulkan")]
        if self == Self::CpuCodec {
            return &Device::Cpu;
        }
        backbone
    }

    #[cfg(feature = "vulkan")]
    fn per_stage(self) -> bool {
        matches!(self, Self::Vulkan | Self::CpuCodec)
    }
}

/// Full 12Hz decoder
pub struct Decoder12Hz {
    // Drop graphs before any weights or cached tensors whose addresses they captured.
    #[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
    graphs: Mutex<graph::DecoderGraphs>,
    pub(crate) plan: DecodePlan,
    config: Decoder12HzConfig,
    /// Codebook embeddings for first quantizer [codebook_size, 256]
    first_codebook: Tensor,
    /// Codebook embeddings for rest quantizers (15 codebooks) [15, codebook_size, 256]
    rest_codebooks: Vec<Tensor>,
    /// Integer divisor used by CUDA semantic-code folding.
    codebook_divisor: Tensor,
    /// Inverse RoPE frequencies `[head_dim / 2]`
    inv_freq: Tensor,
    /// Per-frame-count decoder transformer constants, see [`Self::tables`]
    table_cache: Mutex<TableCache>,
    /// Output projection for first quantizer (semantic) [512, 256, 1]
    first_output_proj: Tensor,
    /// Output projection for rest quantizers (acoustic) [512, 256, 1]
    rest_output_proj: Tensor,
    /// Pre-conv: [codebook_dim, latent_dim, 3]
    pre_conv: CausalConv1d,
    /// Input projection for transformer
    input_proj_weight: Tensor,
    input_proj_bias: Tensor,
    /// Transformer layers weights
    transformer_weights: TransformerWeights,
    /// Final norm for transformer
    final_norm_weight: Tensor,
    /// Output projection for transformer
    output_proj_weight: Tensor,
    output_proj_bias: Tensor,
    /// Upsample stages (2 stages)
    upsample_stages: Vec<UpsampleStage>,
    /// Initial decoder conv: [latent_dim, decoder_dim, 7]
    decoder_init_conv: CausalConv1d,
    /// Decoder blocks (4 blocks with rates 8, 5, 4, 3)
    decoder_blocks: Vec<DecoderBlock>,
    /// Final SnakeBeta activation
    final_snake: SnakeBeta,
    /// Final conv: [output_dim, 1, 7]
    final_conv: CausalConv1d,
}

/// Transformer layer weights
struct TransformerLayerWeights {
    input_ln_weight: Tensor,
    q_proj_weight: Tensor,
    k_proj_weight: Tensor,
    v_proj_weight: Tensor,
    o_proj_weight: Tensor,
    attn_layer_scale: Tensor,
    post_ln_weight: Tensor,
    gate_proj_weight: Tensor,
    up_proj_weight: Tensor,
    down_proj_weight: Tensor,
    mlp_layer_scale: Tensor,
}

/// All transformer weights
struct TransformerWeights {
    layers: Vec<TransformerLayerWeights>,
}

const FIRST_CODEBOOK: &str = "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum";

/// Fetch a weight tensor by key, returning a helpful error if missing.
fn get_weight(weights: &HashMap<String, Tensor>, key: &str) -> Result<Tensor> {
    let weight = weights
        .get(key)
        .ok_or_else(|| anyhow::anyhow!("Missing weight: {}", key))?;
    Ok(weight.to_dtype(DType::F32)?)
}

impl Decoder12Hz {
    /// Load decoder from safetensors weights
    pub fn from_weights(
        weights: &HashMap<String, Tensor>,
        config: Decoder12HzConfig,
    ) -> Result<Self> {
        let backbone = weights
            .get(FIRST_CODEBOOK)
            .ok_or_else(|| anyhow::anyhow!("missing first decoder codebook"))?
            .device();
        Self::from_plan(weights, config, backbone, DecodePlan::for_device(backbone))
    }

    pub(crate) fn from_plan(
        weights: &HashMap<String, Tensor>,
        config: Decoder12HzConfig,
        backbone: &Device,
        plan: DecodePlan,
    ) -> Result<Self> {
        // Preloaded tensors may have been supplied on the backbone device.
        let device = plan.codec_device(backbone);
        let placed;
        let weights = if weights
            .iter()
            .any(|(name, t)| name.starts_with("decoder.") && !t.device().same_device(device))
        {
            placed = weights
                .iter()
                .filter(|(name, _)| name.starts_with("decoder."))
                .map(|(name, t)| Ok((name.clone(), t.to_device(device)?)))
                .collect::<candle_core::Result<HashMap<_, _>>>()?;
            &placed
        } else {
            weights
        };
        // Load codebooks - normalize by cluster_usage as per official implementation
        // embedding = embedding_sum / cluster_usage
        let first_embedding_sum = get_weight(weights, FIRST_CODEBOOK)?;
        let first_cluster_usage = get_weight(
            weights,
            "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage",
        )?;
        // Normalize: embedding = embedding_sum / cluster_usage.clamp(min=epsilon).unsqueeze(-1)
        // Per official implementation, clamp cluster_usage to avoid divide-by-zero
        let epsilon = 1e-7f32;
        let first_cluster_usage_clamped = first_cluster_usage.clamp(epsilon, f32::MAX)?;
        let first_codebook =
            first_embedding_sum.broadcast_div(&first_cluster_usage_clamped.unsqueeze(1)?)?;

        let mut rest_codebooks = Vec::with_capacity(15);
        for i in 0..15 {
            let embedding_sum = get_weight(
                weights,
                &format!(
                    "decoder.quantizer.rvq_rest.vq.layers.{}._codebook.embedding_sum",
                    i
                ),
            )?;
            let cluster_usage = get_weight(
                weights,
                &format!(
                    "decoder.quantizer.rvq_rest.vq.layers.{}._codebook.cluster_usage",
                    i
                ),
            )?;
            let cluster_usage_clamped = cluster_usage.clamp(epsilon, f32::MAX)?;
            let cb = embedding_sum.broadcast_div(&cluster_usage_clamped.unsqueeze(1)?)?;
            rest_codebooks.push(cb);
        }

        // Load output projections
        let first_output_proj =
            get_weight(weights, "decoder.quantizer.rvq_first.output_proj.weight")?;
        let rest_output_proj =
            get_weight(weights, "decoder.quantizer.rvq_rest.output_proj.weight")?;
        anyhow::ensure!(config.codebook_size > 0, "codebook size must be positive");
        let codebook_divisor = Tensor::new(config.codebook_size as i64, first_codebook.device())?;
        let inv_freq = Tensor::from_vec(
            (0..config.head_dim)
                .step_by(2)
                .map(|i| 1.0 / (config.rope_theta as f32).powf(i as f32 / config.head_dim as f32))
                .collect::<Vec<_>>(),
            (config.head_dim / 2,),
            first_codebook.device(),
        )?;

        // Load pre_conv
        let pre_conv = CausalConv1d::from_weights(
            get_weight(weights, "decoder.pre_conv.conv.weight")?,
            Some(get_weight(weights, "decoder.pre_conv.conv.bias")?),
            1,
        )?;

        // Load transformer projections
        let input_proj_weight = get_weight(weights, "decoder.pre_transformer.input_proj.weight")?;
        let input_proj_bias = get_weight(weights, "decoder.pre_transformer.input_proj.bias")?;
        let output_proj_weight = get_weight(weights, "decoder.pre_transformer.output_proj.weight")?;
        let output_proj_bias = get_weight(weights, "decoder.pre_transformer.output_proj.bias")?;

        // Load transformer layer weights
        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let p = format!("decoder.pre_transformer.layers.{}", i);
            let layer = TransformerLayerWeights {
                input_ln_weight: get_weight(weights, &format!("{p}.input_layernorm.weight"))?,
                q_proj_weight: get_weight(weights, &format!("{p}.self_attn.q_proj.weight"))?,
                k_proj_weight: get_weight(weights, &format!("{p}.self_attn.k_proj.weight"))?,
                v_proj_weight: get_weight(weights, &format!("{p}.self_attn.v_proj.weight"))?,
                o_proj_weight: get_weight(weights, &format!("{p}.self_attn.o_proj.weight"))?,
                attn_layer_scale: get_weight(weights, &format!("{p}.self_attn_layer_scale.scale"))?,
                post_ln_weight: get_weight(
                    weights,
                    &format!("{p}.post_attention_layernorm.weight"),
                )?,
                gate_proj_weight: get_weight(weights, &format!("{p}.mlp.gate_proj.weight"))?,
                up_proj_weight: get_weight(weights, &format!("{p}.mlp.up_proj.weight"))?,
                down_proj_weight: get_weight(weights, &format!("{p}.mlp.down_proj.weight"))?,
                mlp_layer_scale: get_weight(weights, &format!("{p}.mlp_layer_scale.scale"))?,
            };
            layers.push(layer);
        }
        let transformer_weights = TransformerWeights { layers };

        // Load final norm weight
        let final_norm_weight = get_weight(weights, "decoder.pre_transformer.norm.weight")?;

        // Load upsample stages
        let mut upsample_stages = Vec::with_capacity(config.upsampling_ratios.len());
        for (i, &ratio) in config.upsampling_ratios.iter().enumerate() {
            let p = format!("decoder.upsample.{}", i);
            let stage = UpsampleStage::from_weights(
                get_weight(weights, &format!("{p}.0.conv.weight"))?,
                get_weight(weights, &format!("{p}.0.conv.bias"))?,
                get_weight(weights, &format!("{p}.1.dwconv.conv.weight"))?,
                get_weight(weights, &format!("{p}.1.dwconv.conv.bias"))?,
                get_weight(weights, &format!("{p}.1.norm.weight"))?,
                get_weight(weights, &format!("{p}.1.norm.bias"))?,
                get_weight(weights, &format!("{p}.1.pwconv1.weight"))?,
                get_weight(weights, &format!("{p}.1.pwconv1.bias"))?,
                get_weight(weights, &format!("{p}.1.pwconv2.weight"))?,
                get_weight(weights, &format!("{p}.1.pwconv2.bias"))?,
                get_weight(weights, &format!("{p}.1.gamma"))?,
                ratio,
            )?;
            upsample_stages.push(stage);
        }

        // Load decoder.0 (initial conv)
        let decoder_init_conv = CausalConv1d::from_weights(
            get_weight(weights, "decoder.decoder.0.conv.weight")?,
            Some(get_weight(weights, "decoder.decoder.0.conv.bias")?),
            1,
        )?;

        // Load decoder blocks (1-4)
        let mut decoder_blocks = Vec::with_capacity(config.upsample_rates.len());
        for (i, &rate) in config.upsample_rates.iter().enumerate() {
            let block_idx = i + 1;
            let bp = format!("decoder.decoder.{}.block", block_idx);

            // Helper to load residual unit weights
            #[allow(clippy::type_complexity)]
            let load_res = |unit_idx: usize| -> Result<(
                Tensor,
                Tensor,
                Tensor,
                Tensor,
                Tensor,
                Tensor,
                Tensor,
                Tensor,
            )> {
                let u = format!("{bp}.{unit_idx}");
                Ok((
                    get_weight(weights, &format!("{u}.act1.alpha"))?,
                    get_weight(weights, &format!("{u}.act1.beta"))?,
                    get_weight(weights, &format!("{u}.conv1.conv.weight"))?,
                    get_weight(weights, &format!("{u}.conv1.conv.bias"))?,
                    get_weight(weights, &format!("{u}.act2.alpha"))?,
                    get_weight(weights, &format!("{u}.act2.beta"))?,
                    get_weight(weights, &format!("{u}.conv2.conv.weight"))?,
                    get_weight(weights, &format!("{u}.conv2.conv.bias"))?,
                ))
            };

            let (r1_a1a, r1_a1b, r1_c1w, r1_c1b, r1_a2a, r1_a2b, r1_c2w, r1_c2b) = load_res(2)?;
            let (r2_a1a, r2_a1b, r2_c1w, r2_c1b, r2_a2a, r2_a2b, r2_c2w, r2_c2b) = load_res(3)?;
            let (r3_a1a, r3_a1b, r3_c1w, r3_c1b, r3_a2a, r3_a2b, r3_c2w, r3_c2b) = load_res(4)?;

            let block = DecoderBlock::from_weights(
                get_weight(weights, &format!("{bp}.0.alpha"))?,
                get_weight(weights, &format!("{bp}.0.beta"))?,
                get_weight(weights, &format!("{bp}.1.conv.weight"))?,
                get_weight(weights, &format!("{bp}.1.conv.bias"))?,
                r1_a1a,
                r1_a1b,
                r1_c1w,
                r1_c1b,
                r1_a2a,
                r1_a2b,
                r1_c2w,
                r1_c2b,
                r2_a1a,
                r2_a1b,
                r2_c1w,
                r2_c1b,
                r2_a2a,
                r2_a2b,
                r2_c2w,
                r2_c2b,
                r3_a1a,
                r3_a1b,
                r3_c1w,
                r3_c1b,
                r3_a2a,
                r3_a2b,
                r3_c2w,
                r3_c2b,
                rate,
            )?;
            decoder_blocks.push(block);
        }

        // Load final SnakeBeta (decoder.5)
        let final_snake = SnakeBeta::from_weights(
            get_weight(weights, "decoder.decoder.5.alpha")?,
            get_weight(weights, "decoder.decoder.5.beta")?,
        )?;

        // Load final conv (decoder.6)
        let final_conv = CausalConv1d::from_weights(
            get_weight(weights, "decoder.decoder.6.conv.weight")?,
            Some(get_weight(weights, "decoder.decoder.6.conv.bias")?),
            1,
        )?;

        Ok(Self {
            plan,
            config,
            first_codebook,
            rest_codebooks,
            codebook_divisor,
            #[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
            graphs: Mutex::new(graph::DecoderGraphs::default()),
            inv_freq,
            table_cache: Mutex::new(TableCache::default()),
            first_output_proj,
            rest_output_proj,
            pre_conv,
            input_proj_weight,
            input_proj_bias,
            transformer_weights,
            final_norm_weight,
            output_proj_weight,
            output_proj_bias,
            upsample_stages,
            decoder_init_conv,
            decoder_blocks,
            final_snake,
            final_conv,
        })
    }

    /// Decode codec tokens to audio waveform
    ///
    /// # Arguments
    /// * `codes` - Token indices of shape [batch, num_quantizers, seq_len]
    ///
    /// # Returns
    /// Audio tensor of shape [batch, 1, samples]
    pub fn decode(&self, codes: &Tensor) -> Result<Tensor> {
        let (_, _, seq_len) = codes.dims3()?;
        let quantized = self.quantize(codes)?;
        self.decode_quantized(&quantized, seq_len)
    }

    fn quantize(&self, codes: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "profiling")]
        let _quantizer_span = tracing::info_span!("codec_quantizer").entered();
        #[cfg(feature = "vulkan")]
        let codes = &codes.to_device(self.first_codebook.device())?;
        let device = codes.device();
        let (batch_size, _num_quantizers, seq_len) = codes.dims3()?;

        // 1. Quantizer decode - official Qwen3-TTS architecture:
        //    rvq_first.decode(): embed first codes → first_output_proj
        //    rvq_rest.decode(): sum rest embeds → rest_output_proj
        //    Then SUM the two projected outputs

        // First quantizer (semantic) - single codebook
        let first_codes = codes.i((.., 0, ..))?; // [batch, seq]
        let first_codes_flat = first_codes.flatten_all()?;
        // Apply modulo to map the 3072-token codec vocabulary → 2048 codebook.
        let first_codes_tensor = if device.is_cuda() {
            // Integer division preserves remainder semantics for all I64 tokens,
            // including values beyond the talker's 3072-token vocabulary.
            let quotient = first_codes_flat.broadcast_div(&self.codebook_divisor)?;
            (&first_codes_flat - quotient.broadcast_mul(&self.codebook_divisor)?)?
        } else {
            let values = first_codes_flat.to_vec1::<i64>()?;
            Tensor::from_vec(
                values
                    .into_iter()
                    .map(|code| code % self.config.codebook_size as i64)
                    .collect::<Vec<_>>(),
                first_codes_flat.shape(),
                device,
            )?
        };
        let first_embed = self.first_codebook.index_select(&first_codes_tensor, 0)?;
        let first_embed = first_embed.reshape((batch_size, seq_len, 256))?;

        // Apply first output projection
        let first_embed_t = first_embed.transpose(1, 2)?; // [batch, 256, seq]
        let first_proj = self.conv1d_1x1(&first_embed_t, &self.first_output_proj)?; // [batch, 512, seq]

        // Rest quantizers (acoustic) - 15 codebooks, sum embeddings then project
        let mut rest_embed = Tensor::zeros((batch_size, seq_len, 256), DType::F32, device)?;
        for (i, codebook) in self.rest_codebooks.iter().enumerate() {
            let layer_codes = codes.i((.., i + 1, ..))?;
            let layer_codes_flat = layer_codes.flatten_all()?;

            let embed = codebook.index_select(&layer_codes_flat, 0)?;
            let embed = embed.reshape((batch_size, seq_len, 256))?;
            rest_embed = (rest_embed + embed)?;
        }
        // Apply rest output projection
        let rest_embed_t = rest_embed.transpose(1, 2)?; // [batch, 256, seq]
        let rest_proj = self.conv1d_1x1(&rest_embed_t, &self.rest_output_proj)?; // [batch, 512, seq]

        // Sum the two projected outputs
        Ok((first_proj + rest_proj)?)
    }

    fn decode_quantized(&self, quantized: &Tensor, seq_len: usize) -> Result<Tensor> {
        // 2. Pre-conv
        // quantized is already [batch, 512, seq] from projections
        #[cfg(feature = "profiling")]
        let _pre_conv_span = tracing::info_span!("codec_pre_conv").entered();
        let hidden = self.pre_conv.forward(quantized)?; // [batch, 1024, seq]
        #[cfg(feature = "profiling")]
        drop(_pre_conv_span);

        // 3. Pre-transformer
        let hidden = hidden.transpose(1, 2)?; // [batch, seq, 1024]
        let hidden = self.linear_3d(
            &hidden,
            &self.input_proj_weight,
            Some(&self.input_proj_bias),
        )?;

        // Run transformer layers
        #[cfg(feature = "profiling")]
        let _transformer_span = tracing::info_span!("codec_transformer").entered();
        let hidden = self.run_transformer(hidden, seq_len)?;
        #[cfg(feature = "profiling")]
        drop(_transformer_span);

        let hidden = self.project_features(&hidden)?;
        self.vocode(&hidden)
    }

    fn project_features(&self, hidden: &Tensor) -> Result<Tensor> {
        // Final norm before output projection
        let hidden = self.rms_norm(hidden, &self.final_norm_weight)?;

        // Output projection
        let hidden = self.linear_3d(
            &hidden,
            &self.output_proj_weight,
            Some(&self.output_proj_bias),
        )?;

        // 4. Transpose for conv: [batch, seq, 1024] -> [batch, 1024, seq]
        Ok(hidden.transpose(1, 2)?)
    }

    fn vocode(&self, features: &Tensor) -> Result<Tensor> {
        let mut hidden = features.clone();
        // 5. Upsample stages
        #[cfg(feature = "profiling")]
        let _upsample_span = tracing::info_span!("codec_upsample_stages").entered();
        for stage in self.upsample_stages.iter() {
            hidden = stage.forward(&hidden)?;
        }
        #[cfg(feature = "profiling")]
        drop(_upsample_span);

        // 6. Decoder.0 (initial conv)
        hidden = self.decoder_init_conv.forward(&hidden)?;

        // 7. Decoder blocks
        #[cfg(feature = "profiling")]
        let _blocks_span = tracing::info_span!("codec_decoder_blocks").entered();
        for block in self.decoder_blocks.iter() {
            hidden = block.forward(&hidden)?;
        }
        #[cfg(feature = "profiling")]
        drop(_blocks_span);

        // 8. Final SnakeBeta
        hidden = self.final_snake.forward(&hidden)?;

        // 9. Final conv
        hidden = self.final_conv.forward(&hidden)?;

        // 10. Clamp to [-1, 1] per official implementation
        // The decoder outputs values in a large range (e.g., [-27, 27])
        // Official code uses: wav.clamp(min=-1, max=1)
        Ok(hidden.clamp(-1.0f32, 1.0f32)?)
    }

    /// 1x1 convolution (pointwise conv)
    /// Input: [batch, in_channels, seq_len]
    /// Weight: [out_channels, in_channels, 1]
    /// Output: [batch, out_channels, seq_len]
    fn conv1d_1x1(&self, x: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let weight_2d = weight.squeeze(2)?; // [out_channels, in_channels]
        let (batch, in_ch, seq) = x.dims3()?;
        // Reshape to [batch * seq, in_ch] for matmul
        let x_t = x.transpose(1, 2)?; // [batch, seq, in_ch]
        let x_flat = x_t.reshape((batch * seq, in_ch))?;
        let out_flat = x_flat.matmul(&weight_2d.t()?)?; // [batch * seq, out_ch]
        let out_ch = out_flat.dim(1)?;
        let out = out_flat.reshape((batch, seq, out_ch))?;
        Ok(out.transpose(1, 2)?) // [batch, out_ch, seq]
    }

    /// Linear projection for 3D tensors
    fn linear_3d(&self, x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        let (batch, seq, _features) = x.dims3()?;
        let x_2d = x.reshape((batch * seq, x.dim(2)?))?;
        let out_2d = x_2d.matmul(&weight.t()?)?;
        let out = out_2d.reshape((batch, seq, out_2d.dim(1)?))?;
        match bias {
            Some(b) => Ok(out.broadcast_add(b)?),
            None => Ok(out),
        }
    }

    /// Run transformer layers
    fn run_transformer(&self, mut hidden: Tensor, seq_len: usize) -> Result<Tensor> {
        let (batch_size, _, _) = hidden.dims3()?;
        let tables = self.tables(seq_len)?;

        for (layer_idx, layer) in self.transformer_weights.layers.iter().enumerate() {
            hidden = self.run_layer(
                &hidden,
                layer,
                &tables.cos,
                &tables.sin,
                &tables.mask,
                batch_size,
                seq_len,
                layer_idx,
                None,
            )?;
        }

        Ok(hidden)
    }

    fn tables(&self, frames: usize) -> Result<Arc<DecoderTables>> {
        self.table_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(
                frames,
                self.config.head_dim,
                self.config.sliding_window,
                &self.inv_freq,
            )
    }

    #[cfg(all(
        test,
        feature = "cuda",
        any(target_os = "windows", target_os = "linux")
    ))]
    pub(crate) fn recorded_shapes(&self) -> usize {
        self.graphs.lock().unwrap().recorded_shapes()
    }

    #[cfg(all(
        test,
        feature = "cuda",
        any(target_os = "windows", target_os = "linux")
    ))]
    pub(crate) fn recorded_frame_sizes(&self) -> Vec<usize> {
        self.graphs.lock().unwrap().recorded_frame_sizes()
    }

    /// Historical stateless graph qualification; production owns causal state per session.
    #[cfg(all(
        test,
        feature = "cuda",
        any(target_os = "windows", target_os = "linux")
    ))]
    pub(crate) fn decode_streaming(&self, codes: &Tensor) -> Result<Tensor> {
        #[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
        if codes.device().is_cuda() {
            return self
                .graphs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .decode(self, codes);
        }
        self.decode(codes)
    }

    /// Run a single transformer layer
    #[allow(clippy::too_many_arguments, unused_variables)]
    fn run_layer(
        &self,
        hidden: &Tensor,
        layer: &TransformerLayerWeights,
        cos: &Tensor,
        sin: &Tensor,
        causal_mask: &Tensor,
        batch_size: usize,
        seq_len: usize,
        layer_idx: usize,
        cache: Option<&mut streaming::LayerCache>,
    ) -> Result<Tensor> {
        // RMS Norm
        let normed = self.rms_norm(hidden, &layer.input_ln_weight)?;

        // Self attention
        let q = self.linear_3d(&normed, &layer.q_proj_weight, None)?;
        let k = self.linear_3d(&normed, &layer.k_proj_weight, None)?;
        let v = self.linear_3d(&normed, &layer.v_proj_weight, None)?;

        // Reshape for multi-head attention
        let q = q
            .reshape((
                batch_size,
                seq_len,
                self.config.num_heads,
                self.config.head_dim,
            ))?
            .transpose(1, 2)?; // [batch, heads, seq, head_dim]
        let k = k
            .reshape((
                batch_size,
                seq_len,
                self.config.num_heads,
                self.config.head_dim,
            ))?
            .transpose(1, 2)?;
        let v = v
            .reshape((
                batch_size,
                seq_len,
                self.config.num_heads,
                self.config.head_dim,
            ))?
            .transpose(1, 2)?;

        // Apply RoPE
        let q = self.apply_rope(&q, cos, sin)?;
        let k = self.apply_rope(&k, cos, sin)?;
        let (k, v) = match cache {
            Some(cache) => cache.append(k, v, self.config.sliding_window)?,
            None => (k, v),
        };

        // Attention
        let scale = (self.config.head_dim as f64).powf(-0.5);
        let q = q.contiguous()?;
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        let attn = q.matmul(&k.transpose(D::Minus2, D::Minus1)?.contiguous()?)?;
        let attn = (attn * scale)?;
        let attn = attn.broadcast_add(causal_mask)?;
        let attn = candle_nn::ops::softmax_last_dim(&attn)?;
        let attn_out = attn.matmul(&v)?;

        // Reshape back
        let attn_out = attn_out.transpose(1, 2)?.reshape((
            batch_size,
            seq_len,
            self.config.num_heads * self.config.head_dim,
        ))?;

        // Output projection
        let attn_out = self.linear_3d(&attn_out, &layer.o_proj_weight, None)?;

        // Layer scale and residual
        let attn_out = attn_out.broadcast_mul(&layer.attn_layer_scale)?;
        let hidden = (hidden + attn_out)?;

        // MLP
        let normed = self.rms_norm(&hidden, &layer.post_ln_weight)?;
        let gate = self.linear_3d(&normed, &layer.gate_proj_weight, None)?;
        let up = self.linear_3d(&normed, &layer.up_proj_weight, None)?;
        let mlp_out = candle_nn::ops::silu(&gate)?.mul(&up)?;
        let mlp_out = self.linear_3d(&mlp_out, &layer.down_proj_weight, None)?;

        // Layer scale and residual
        let mlp_out = mlp_out.broadcast_mul(&layer.mlp_layer_scale)?;
        let hidden = (hidden + mlp_out)?;

        Ok(hidden)
    }

    /// RMS normalization
    fn rms_norm(&self, x: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let variance = x.sqr()?.mean_keepdim(D::Minus1)?;
        let x_normed = x.broadcast_div(&(variance + self.config.rms_norm_eps)?.sqrt()?)?;
        Ok(x_normed.broadcast_mul(weight)?)
    }

    /// Apply rotary position embedding
    fn apply_rope(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let x1 = x.narrow(D::Minus1, 0, self.config.head_dim / 2)?;
        let x2 = x.narrow(
            D::Minus1,
            self.config.head_dim / 2,
            self.config.head_dim / 2,
        )?;
        let rotated = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
        Ok((x.broadcast_mul(cos)? + rotated.broadcast_mul(sin)?)?)
    }

    /// Get total upsampling factor
    pub fn total_upsample(&self) -> usize {
        let pre_upsample: usize = self.config.upsampling_ratios.iter().product();
        let decoder_upsample: usize = self.config.upsample_rates.iter().product();
        pre_upsample * decoder_upsample
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_attention_excludes_expired_history_and_future() -> Result<()> {
        let device = candle_core::Device::Cpu;
        let mask = decoder_attention_mask(75, 72, &device)?
            .squeeze(0)?
            .squeeze(0)?
            .to_vec2::<f32>()?;
        assert_eq!(mask[71][0], 0.0);
        assert_eq!(mask[72][0], f32::NEG_INFINITY);
        assert_eq!(mask[72][1], 0.0);
        assert_eq!(mask[72][72], 0.0);
        assert_eq!(mask[72][73], f32::NEG_INFINITY);
        assert_eq!(mask[74][2], f32::NEG_INFINITY);
        assert_eq!(mask[74][3], 0.0);
        assert!(decoder_attention_mask(1, 0, &device).is_err());
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn decode_preference_fixes_placement_and_history_without_a_driver() {
        let native = DecodePlan::for_device(&Device::Cpu);
        assert!(!native.per_stage());
        assert_eq!(DecodePlan::vulkan(true, true), DecodePlan::Native);
        let device = DecodePlan::vulkan(true, false);
        let hybrid = DecodePlan::vulkan(false, false);
        assert_eq!(device, DecodePlan::Vulkan);
        assert_eq!(hybrid, DecodePlan::CpuCodec);
        assert!(device.per_stage() && hybrid.per_stage());
    }

    #[test]
    fn test_config_default() {
        let config = Decoder12HzConfig::default();
        assert_eq!(config.codebook_dim, 512);
        assert_eq!(config.num_quantizers, 16);
        assert_eq!(config.upsample_rates, vec![8, 5, 4, 3]);
    }

    #[test]
    fn test_total_upsample() {
        let config = Decoder12HzConfig::default();
        // pre: 2 * 2 = 4
        // decoder: 8 * 5 * 4 * 3 = 480
        // total: 4 * 480 = 1920
        let pre: usize = config.upsampling_ratios.iter().product();
        let dec: usize = config.upsample_rates.iter().product();
        assert_eq!(pre * dec, 1920);
    }
}
