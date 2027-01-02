//! Fixed-shape HIP replay for a single model. Weights outlive both graphs.
use crate::codec::Codec;
use candle_core::{DType, Result, Tensor, rocm_backend::RocmReplay};

pub(crate) struct HipCfm {
    pub replay: RocmReplay<2>,
    // A profiled request may replace the schedule while the graph is idle.
    pub _schedule: Vec<Tensor>,
    pub key: (usize, u64, DType),
}

pub(crate) struct Decoder {
    replay: RocmReplay,
    state: Vec<Option<Tensor>>,
}
impl Decoder {
    pub fn decode(
        slot: &mut Option<Self>,
        codec: &mut Codec,
        input: &Tensor,
        first: bool,
        cancel: &impl Fn() -> bool,
    ) -> Result<Tensor> {
        if cancel() {
            candle_core::bail!("generation cancelled");
        }
        if let Some(graph) = slot {
            if first {
                // Never carry overlap or receptive fields across requests.
                for tensor in graph.state.iter().flatten() {
                    tensor.slice_set(&tensor.zeros_like()?, 0, 0)?;
                }
                codec.restore_decoder_state(&graph.state)?;
            }
            // Never retry an uncertain frame. A failed launch aborts this request.
            let [pcm] = graph.replay.launch(&[input])?;
            return Ok(pcm);
        }
        let pcm = codec.decode(input, cancel)?;
        if !first || cancel() {
            return Ok(pcm);
        }
        let state = codec
            .decoder_state()
            .iter()
            .map(|t| t.as_ref().map(Tensor::force_contiguous).transpose())
            .collect::<Result<Vec<_>>>()?;
        codec.restore_decoder_state(&state)?;
        // SAFETY: graph owns fixed history tensors, rewrites each after all reads
        // and drops before codec weights. Capture does not execute another frame.
        let recorded = unsafe {
            RocmReplay::record(&[input], |x| {
                let operation = (|| {
                    let output = codec.decode(&x[0], &|| false)?;
                    let next = codec.decoder_state();
                    if next.len() != state.len() {
                        candle_core::bail!("decoder history count changed")
                    }
                    for (dst, src) in state.iter().zip(&next) {
                        match (dst, src) {
                            (Some(dst), Some(src)) if dst.shape() == src.shape() => {
                                dst.slice_set(src, 0, 0)?;
                            }
                            (None, None) => (),
                            _ => candle_core::bail!("decoder history changed"),
                        }
                    }
                    Ok([output])
                })();
                // Release captured temporaries while the capture pool is active.
                // Restoring only after record would recycle live graph addresses.
                codec.restore_decoder_state(&state)?;
                operation
            })
        };
        codec.restore_decoder_state(&state)?;
        match recorded {
            Ok(replay) => *slot = Some(Self { replay, state }),
            Err(error) => {
                tracing::warn!(%error, "HIP decoder capture failed, keeping eager output")
            }
        }
        Ok(pcm)
    }
}
