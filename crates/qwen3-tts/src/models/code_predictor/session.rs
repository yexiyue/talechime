//! Per-generation acoustic code decoding state.
use super::CodePredictor;
use crate::models::kv_cache::AnyKVCache;
use anyhow::Result;
use candle_core::Tensor;

#[cfg(feature = "vulkan")]
struct VkPass {
    graph: candle_core::vulkan_backend::shaders::Frame,
    h: Tensor,
    s: Tensor,
    codes: Tensor,
    sum: Tensor,
}

#[cfg(feature = "vulkan")]
impl VkPass {
    fn outputs(&self) -> Result<(Tensor, Tensor)> {
        Ok((self.codes.force_contiguous()?, self.sum.force_contiguous()?))
    }

    fn replay(&mut self, h: &Tensor, s: &Tensor) -> Result<bool> {
        for (bound, input) in [(&self.h, h), (&self.s, s)] {
            if bound.shape() != input.shape() || bound.dtype() != input.dtype() {
                return Ok(false);
            }
        }
        self.h.slice_set(&h.contiguous()?, 0, 0)?;
        self.s.slice_set(&s.contiguous()?, 0, 0)?;
        // SAFETY: The session still owns the fixed bindings from capture.
        Ok(unsafe { self.graph.replay()? })
    }
}

/// Decodes the acoustic codes of every frame for exactly one generation.
///
/// Owns the code predictor KV caches and the optional CUDA or Vulkan frame graph.
/// Full synthesis creates one per call and streaming keeps one per stream, so
/// caches and captured device addresses are never shared between requests.
/// The predictor and its weights must outlive the session.
pub struct CodePredictorSession<'a> {
    #[cfg(feature = "vulkan")]
    pass: Option<VkPass>,
    #[cfg(feature = "vulkan")]
    warmed: usize,
    predictor: &'a CodePredictor,
    // Declared before `caches`: a graph must be destroyed before the buffers
    // whose addresses it captured are released.
    #[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
    graph: Option<super::graph::AcousticGraph>,
    caches: Vec<AnyKVCache>,
}

impl<'a> CodePredictorSession<'a> {
    pub fn new(predictor: &'a CodePredictor) -> Self {
        Self {
            #[cfg(feature = "vulkan")]
            pass: None,
            #[cfg(feature = "vulkan")]
            warmed: 0,
            predictor,
            #[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
            graph: super::graph::AcousticGraph::new(&predictor.device),
            caches: predictor.new_kv_caches(),
        }
    }

    /// Acoustic codes for one frame: `[num_code_groups - 1]` `U32` on device.
    pub fn generate(&mut self, talker_hidden: &Tensor, semantic_embed: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "vulkan")]
        {
            // Direct generation may repurpose the captured KV storage.
            self.pass = None;
        }
        #[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
        if let Some(graph) = &mut self.graph
            && let Some(codes) = graph.try_generate(
                self.predictor,
                &mut self.caches,
                talker_hidden,
                semantic_embed,
            )?
        {
            return Ok(codes);
        }
        self.predictor
            .generate_acoustic_codes(talker_hidden, semantic_embed, &mut self.caches)
    }

    /// Return the frame IDs and the semantic + acoustic residual for the talker.
    /// Reuse already gathered vectors so no lookup reads the concatenated IDs.
    pub(crate) fn generate_with_sum(
        &mut self,
        talker_hidden: &Tensor,
        semantic_embed: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        // The CUDA graph captures only codes, not the intermediate embeddings.
        if self.predictor.device.is_cuda() {
            let codes = self.generate(talker_hidden, semantic_embed)?;
            let sum = self
                .predictor
                .get_codec_embeddings_sum_from_tensor(semantic_embed, &codes)?;
            return Ok((codes, sum));
        }
        #[cfg(feature = "vulkan")]
        if let candle_core::Device::Vulkan(dev) = &self.predictor.device
            && std::env::var_os("TALECHIME_CP_REPLAY").is_some_and(|v| v == "1")
            && [talker_hidden, semantic_embed].iter().all(|x| {
                matches!(x.dims(), [1, 1, _])
                    && !x.track_op()
                    && x.device().same_device(&self.predictor.device)
            })
            && self
                .caches
                .iter()
                .all(|x| matches!(x, AnyKVCache::PreAlloc(_)))
        {
            self.warmed += 1;
            // Only keep the graph after a successful replay and output copy.
            if let Some(mut pass) = self.pass.take()
                && pass.replay(talker_hidden, semantic_embed)?
            {
                if std::env::var_os("TALECHIME_TRACE_FRAME").is_some() {
                    eprintln!("CP replay");
                }
                let result = pass.outputs()?;
                self.pass = Some(pass);
                return Ok(result);
            }
            if self.warmed >= 3 && (self.warmed <= 6 || self.warmed.is_multiple_of(16)) {
                let h = talker_hidden.force_contiguous()?;
                let s = semantic_embed.force_contiguous()?;
                let dev = dev.clone();
                // SAFETY: The session borrows the weights and owns the preallocated
                // caches. VkPass drops the graph before its bindings. Only copies escape.
                let ((codes, sum), graph) = unsafe {
                    candle_core::vulkan_backend::shaders::capture_frame(&dev, || {
                        self.eager_sum(&h, &s)
                    })?
                };
                if std::env::var_os("TALECHIME_TRACE_FRAME").is_some() {
                    eprintln!("CP capture {}", graph.is_some());
                }
                if let Some(graph) = graph {
                    let pass = VkPass {
                        graph,
                        h,
                        s,
                        codes,
                        sum,
                    };
                    let result = pass.outputs()?;
                    self.pass = Some(pass);
                    return Ok(result);
                }
                return Ok((codes, sum));
            }
        }
        #[cfg(feature = "vulkan")]
        {
            self.pass = None;
        }
        self.eager_sum(talker_hidden, semantic_embed)
    }

    fn eager_sum(
        &mut self,
        talker_hidden: &Tensor,
        semantic_embed: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let mut embeddings = Vec::with_capacity(self.predictor.config.num_code_groups);
        embeddings.push(semantic_embed.clone());
        let codes = self.predictor.generate_inner(
            talker_hidden,
            semantic_embed,
            &mut self.caches,
            Some(&mut embeddings),
        )?;
        Ok((codes, super::sum_codebook_embeddings(&embeddings)?))
    }

    #[cfg(test)]
    pub fn replaying(&self) -> bool {
        #[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
        {
            self.graph
                .as_ref()
                .is_some_and(super::graph::AcousticGraph::active)
        }
        #[cfg(not(all(feature = "cuda", any(target_os = "windows", target_os = "linux"))))]
        {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::code_predictor::CodePredictorConfig;
    use candle_core::{DType, Device};
    use candle_nn::{VarBuilder, VarMap};

    fn tiny_predictor(device: &Device, codec_embed_dim: Option<usize>) -> CodePredictor {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
        let config = CodePredictorConfig {
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            vocab_size: 64,
            num_code_groups: 4,
            codec_embed_dim,
            ..Default::default()
        };
        CodePredictor::new(config, vb).expect("tiny code predictor")
    }

    fn frame(predictor: &CodePredictor, seed: usize, device: &Device) -> Result<(Tensor, Tensor)> {
        let dim = predictor.codec_embed_dim();
        let hidden = Tensor::from_vec(
            (0..dim)
                .map(|i| ((i + seed * 7) as f32 * 0.31).sin())
                .collect::<Vec<_>>(),
            (1, 1, dim),
            device,
        )?;
        let semantic = Tensor::from_vec(
            (0..dim)
                .map(|i| ((i + seed * 13 + 1) as f32 * 0.17).cos())
                .collect::<Vec<_>>(),
            (1, 1, dim),
            device,
        )?;
        Ok((hidden, semantic))
    }

    #[test]
    fn session_matches_direct_eager_across_frames() -> Result<()> {
        check_session(None)
    }

    #[test]
    fn projected_predictor_sums_in_talker_width() -> Result<()> {
        check_session(Some(64))
    }

    fn check_session(codec_embed_dim: Option<usize>) -> Result<()> {
        let device = Device::Cpu;
        let predictor = tiny_predictor(&device, codec_embed_dim);
        let mut session = CodePredictorSession::new(&predictor);
        let mut direct = predictor.new_kv_caches();
        assert!(!session.replaying());
        for seed in 0..5 {
            let (hidden, semantic) = frame(&predictor, seed, &device)?;
            let expected = predictor.generate_acoustic_codes(&hidden, &semantic, &mut direct)?;
            let actual = session.generate(&hidden, &semantic)?;
            assert_eq!(actual.dtype(), DType::U32);
            assert_eq!(actual.dims(), &[predictor.config.num_code_groups - 1]);
            // The session must reset its caches exactly like a direct caller.
            assert_eq!(actual.to_vec1::<u32>()?, expected.to_vec1::<u32>()?);
            let (codes, sum) = session.generate_with_sum(&hidden, &semantic)?;
            let reference = predictor.get_codec_embeddings_sum_from_tensor(&semantic, &expected)?;
            assert_eq!(codes.to_vec1::<u32>()?, expected.to_vec1::<u32>()?);
            assert_eq!(sum.dims(), semantic.dims());
            assert_eq!(sum.to_vec3::<f32>()?, reference.to_vec3::<f32>()?);
        }
        Ok(())
    }
}
