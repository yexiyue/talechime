//! Per-generation acoustic code decoding state.
use super::CodePredictor;
use crate::models::kv_cache::AnyKVCache;
use anyhow::Result;
use candle_core::Tensor;

/// Decodes the acoustic codes of every frame for exactly one generation.
///
/// Owns the code predictor KV caches and the optional GPU frame graph.
/// Full synthesis creates one per call and streaming keeps one per stream, so
/// caches and captured device addresses are never shared between requests.
/// The predictor and its weights must outlive the session.
pub struct CodePredictorSession<'a> {
    predictor: &'a CodePredictor,
    // Declared before `caches`: a graph must be destroyed before the buffers
    // whose addresses it captured are released.
    #[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
    graph: Option<super::graph::AcousticGraph>,
    #[cfg(feature = "rocm")]
    hip: Option<candle_core::rocm_backend::RocmReplay<2>>,
    #[cfg(feature = "rocm")]
    capture: bool,
    caches: Vec<AnyKVCache>,
}

impl<'a> CodePredictorSession<'a> {
    pub fn new(predictor: &'a CodePredictor) -> Self {
        Self {
            predictor,
            #[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
            graph: super::graph::AcousticGraph::new(&predictor.device),
            #[cfg(feature = "rocm")]
            hip: None,
            #[cfg(feature = "rocm")]
            capture: predictor.device.is_rocm()
                && std::env::var("TALECHIME_HIP_GRAPH").as_deref() != Ok("0"),
            caches: predictor.new_kv_caches(),
        }
    }

    /// Acoustic codes for one frame: `[num_code_groups - 1]` `U32` on device.
    pub fn generate(&mut self, talker_hidden: &Tensor, semantic_embed: &Tensor) -> Result<Tensor> {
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
        #[cfg(feature = "rocm")]
        if self.capture {
            return Ok(self.generate_with_sum(talker_hidden, semantic_embed)?.0);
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
        #[cfg(feature = "rocm")]
        if self.capture {
            let inputs = [talker_hidden, semantic_embed];
            if let Some(g) = self.hip.as_mut() {
                let [codes, sum] = g.launch(&inputs)?;
                return Ok((codes, sum));
            }
            let result = self.eager_with_sum(talker_hidden, semantic_embed)?;
            // SAFETY: predictor, masks and KV buffers outlive this session's graph.
            // Each frame rewrites all KV positions it reads. Both outputs are copied.
            let replay = unsafe {
                candle_core::rocm_backend::RocmReplay::record(&inputs, |x| {
                    self.eager_with_sum(&x[0], &x[1])
                        .map(|(codes, sum)| [codes, sum])
                        .map_err(|e| candle_core::Error::Msg(e.to_string()))
                })
            };
            match replay {
                Ok(g) => self.hip = Some(g),
                Err(error) => {
                    tracing::warn!(%error, "HIP acoustic capture failed, keeping eager output");
                    self.capture = false;
                }
            }
            return Ok(result);
        }
        if self.predictor.device.is_cuda() {
            let codes = self.generate(talker_hidden, semantic_embed)?;
            let sum = self
                .predictor
                .get_codec_embeddings_sum_from_tensor(semantic_embed, &codes)?;
            return Ok((codes, sum));
        }
        self.eager_with_sum(talker_hidden, semantic_embed)
    }

    fn eager_with_sum(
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
        #[cfg(feature = "rocm")]
        if self.hip.is_some() {
            return true;
        }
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

    // Exercise more frames than the old replay warmup, then repeat earlier
    // inputs. Interleaving generate() would invalidate a captured frame.
    fn check_frame_isolation(device: &Device) -> Result<()> {
        let predictor = tiny_predictor(device, None);
        let mut session = CodePredictorSession::new(&predictor);
        for seed in (0..17).chain([0, 3, 0]) {
            let (hidden, semantic) = frame(&predictor, seed, device)?;
            let (codes, sum) = session.generate_with_sum(&hidden, &semantic)?;
            let expected = predictor.generate_acoustic_codes(
                &hidden,
                &semantic,
                &mut predictor.new_kv_caches(),
            )?;
            let residual = predictor.get_codec_embeddings_sum_from_tensor(&semantic, &expected)?;
            assert_eq!(codes.to_vec1::<u32>()?, expected.to_vec1::<u32>()?);
            assert_eq!(sum.to_vec3::<f32>()?, residual.to_vec3::<f32>()?);
        }
        Ok(())
    }

    #[test]
    fn consecutive_frames_match_fresh_caches() -> Result<()> {
        check_frame_isolation(&Device::Cpu)
    }

    #[cfg(feature = "rocm")]
    #[test]
    #[ignore = "requires ROCm hardware, no model files"]
    fn rocm_graph_frames_match_fresh_caches() -> Result<()> {
        let ordinal = std::env::var("TALECHIME_ROCM_DEVICE")
            .unwrap_or_else(|_| "0".into())
            .parse()?;
        let device = Device::new_rocm(ordinal)?;
        let start = candle_core::rocm_backend::counters();
        check_frame_isolation(&device)?;
        let end = candle_core::rocm_backend::counters();
        assert!(end.graph_launch > start.graph_launch);
        assert_eq!(start.free_failures, end.free_failures);
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan hardware, no model files"]
    fn vulkan_consecutive_frames_match_fresh_caches() -> Result<()> {
        check_frame_isolation(&crate::device::vulkan(0)?)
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
