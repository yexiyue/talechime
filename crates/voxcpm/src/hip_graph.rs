//! Fixed-shape HIP replay for a single model. Weights outlive both graphs.
use crate::{acoustic::Acoustic, codec::Codec, model::Options};
use candle_core::{DType, Result, Tensor, rocm_backend::RocmReplay};

pub(crate) struct HipCfm {
    replay: RocmReplay<2>,
    // A profiled request may replace the schedule while the graph is idle.
    _schedule: Vec<Tensor>,
    key: (usize, u64, DType),
}

impl HipCfm {
    /// Warmup returns only the patch. Replay also provides its encoding.
    pub(crate) fn sample(
        slot: &mut Option<Self>,
        acoustic: &mut Acoustic,
        inputs: [&Tensor; 3],
        options: &Options,
        cancel: &impl Fn() -> bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let [mu, prefix, initial] = inputs;
        let (steps, cfg) = (options.steps, options.cfg);
        let key = (steps, cfg.to_bits(), mu.dtype());
        // A stale specialization or an uncertain launch must not be reused.
        if let Some(mut graph) = slot.take().filter(|g| g.key == key) {
            let [patch, current] = graph.replay.launch(&inputs)?;
            *slot = Some(graph);
            return Ok((patch, Some(current)));
        }
        let patch = acoustic.sample(mu, prefix, initial, steps, cfg, cancel)?;
        if cancel() {
            candle_core::bail!("generation cancelled");
        }
        let schedule = acoustic.schedule_tensors();
        // SAFETY: the graph drops before weights and owns its schedule.
        // Noise and cancellation stay outside the captured operations.
        let recorded = unsafe {
            RocmReplay::record(&inputs, |x| {
                let patch = acoustic.sample(&x[0], &x[1], &x[2], steps, cfg, &|| false)?;
                let current = acoustic.encode(&patch.transpose(1, 2)?, &|| false)?;
                Ok([patch, current])
            })
        };
        match recorded {
            Ok(replay) => {
                *slot = Some(Self {
                    replay,
                    _schedule: schedule,
                    key,
                })
            }
            Err(error) => tracing::warn!(%error, "HIP CFM capture failed, keeping eager output"),
        }
        Ok((patch, None))
    }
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
        if let Some(mut graph) = slot.take() {
            if first {
                // Never carry overlap or receptive fields across requests.
                for tensor in graph.state.iter().flatten() {
                    tensor.slice_set(&tensor.zeros_like()?, 0, 0)?;
                }
                codec.restore_decoder_state(&graph.state)?;
            }
            // Never retry an uncertain frame. A failed launch aborts this request.
            let [pcm] = graph.replay.launch(&[input])?;
            *slot = Some(graph);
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
