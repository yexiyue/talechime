use serde_json::{Value, json};
use talechime_backends::native_probe::{Generation, Segment, VoxOutcome, Vulkan};

/// Use the whole iteration's wall time (including segmentation and decoding),
/// exactly as for RTF. Loading, the stdin gate and writing WAVs are excluded.
pub(super) fn summary(
    backend: &str,
    expected: usize,
    observations: &[Segment],
    generate_ms: u128,
) -> anyhow::Result<Value> {
    if !matches!(backend, "qwen" | "voxcpm" | "omnivoice") {
        return Ok(json!({"model_eos":"not_exposed"}));
    }
    anyhow::ensure!(
        expected > 0 && observations.len() == expected,
        "expected {expected} model observations, got {}",
        observations.len()
    );
    let rate = |count: usize| (generate_ms > 0).then(|| count as f64 * 1000.0 / generate_ms as f64);
    let mut count = 0;
    let mut input = 0;
    let mut reason = "eos";
    let mut vulkan = Vulkan::default();
    let mut vk_segments = 0;
    for segment in observations {
        match (backend, segment.generation) {
            (
                "qwen",
                Generation::Qwen {
                    frames_generated,
                    eos,
                },
            ) => {
                count += frames_generated;
                if !eos {
                    reason = "frame_limit";
                }
            }
            ("voxcpm", Generation::Vox { patches, outcome }) => {
                count += patches;
                match outcome {
                    VoxOutcome::Eos => (),
                    VoxOutcome::Truncated => reason = "truncated",
                    VoxOutcome::Cancelled => reason = "cancelled",
                }
            }
            (
                "omnivoice",
                Generation::Omni {
                    input_tokens,
                    output_tokens,
                },
            ) => {
                input += input_tokens;
                count += output_tokens;
                reason = "pipeline_completed";
            }
            _ => anyhow::bail!("unexpected model observation for {backend}"),
        }
        if let Some(vk) = segment.vulkan {
            vk_segments += 1;
            vulkan.upload_bytes += vk.upload_bytes;
            vulkan.download_bytes += vk.download_bytes;
            vulkan.host_fallbacks += vk.host_fallbacks;
            vulkan.context_peak_allocated_bytes = vulkan
                .context_peak_allocated_bytes
                .max(vk.context_peak_allocated_bytes);
        }
    }
    anyhow::ensure!(
        vk_segments == 0 || vk_segments == expected,
        "partial Vulkan observations"
    );
    let mut fields = match backend {
        "qwen" => json!({"frames_generated":count, "frames_per_second":rate(count)}),
        "voxcpm" => json!({"outcome":reason, "patches":count, "patches_per_second":rate(count)}),
        // Pipeline::generate_with_usage reports target lengths. Internal
        // long-form chunks can be replanned. This is not a decoder step count.
        "omnivoice" => json!({
            "usage":{"input_tokens":input, "output_tokens":count, "total_tokens":input + count},
            "usage_basis":"pipeline_target_length",
            "output_tokens_per_second":rate(count),
        }),
        _ => unreachable!(),
    };
    fields["completion_reason"] = json!(reason);
    fields["model_eos"] = json!(match reason {
        "pipeline_completed" => "not_applicable",
        "eos" => "eos",
        _ => "not_reached",
    });
    if vk_segments > 0 {
        fields["vulkan"] = json!(vulkan);
    }
    Ok(fields)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(generation: Generation) -> Segment {
        Segment {
            generation,
            vulkan: None,
        }
    }

    #[test]
    fn qwen_sums_model_frames_and_requires_eos_on_every_segment() {
        let qwen = |frames_generated, eos| {
            segment(Generation::Qwen {
                frames_generated,
                eos,
            })
        };
        let row = summary("qwen", 2, &[qwen(17, true), qwen(3, true)], 500).unwrap();
        assert_eq!(row["frames_generated"], 20);
        assert_eq!(row["frames_per_second"], 40.0);
        assert_eq!(row["model_eos"], "eos");
        let row = summary("qwen", 2, &[qwen(17, false), qwen(3, true)], 0).unwrap();
        assert_eq!(row["model_eos"], "not_reached");
        assert_eq!(row["completion_reason"], "frame_limit");
        assert!(row["frames_per_second"].is_null());
    }

    #[test]
    fn vox_keeps_the_model_outcome_and_counts_the_stop_patch() {
        for (outcome, reason) in [
            (VoxOutcome::Eos, "eos"),
            (VoxOutcome::Truncated, "truncated"),
            (VoxOutcome::Cancelled, "cancelled"),
        ] {
            let vox = |outcome| {
                segment(Generation::Vox {
                    patches: 7,
                    outcome,
                })
            };
            let row = summary("voxcpm", 2, &[vox(VoxOutcome::Eos), vox(outcome)], 2000).unwrap();
            assert_eq!(row["outcome"], reason);
            assert_eq!(row["model_eos"] == "eos", outcome == VoxOutcome::Eos);
            assert_eq!(row["patches"], 14);
            assert_eq!(row["patches_per_second"], 7.0);
        }
    }

    #[test]
    fn omni_reports_pipeline_usage_without_claiming_eos() {
        let omni = |input_tokens, output_tokens| {
            segment(Generation::Omni {
                input_tokens,
                output_tokens,
            })
        };
        let row = summary("omnivoice", 2, &[omni(7, 13), omni(1, 3)], 250).unwrap();
        assert_eq!(
            row["usage"],
            json!({"input_tokens":8,"output_tokens":16,"total_tokens":24})
        );
        assert_eq!(row["output_tokens_per_second"], 64.0);
        assert_eq!(row["completion_reason"], "pipeline_completed");
        assert_eq!(row["model_eos"], "not_applicable");
        assert!(row.get("frames_generated").is_none());
    }

    #[test]
    fn vulkan_sums_deltas_but_retains_device_lifetime_peak() {
        let qwen = |peak| Segment {
            generation: Generation::Qwen {
                frames_generated: 5,
                eos: true,
            },
            vulkan: Some(Vulkan {
                upload_bytes: 7,
                download_bytes: 3,
                host_fallbacks: 1,
                context_peak_allocated_bytes: peak,
            }),
        };
        let row = summary("qwen", 2, &[qwen(100), qwen(120)], 50).unwrap();
        assert_eq!(
            row["vulkan"],
            json!({
                "upload_bytes":14, "download_bytes":6, "host_fallbacks":2, "context_peak_allocated_bytes":120
            })
        );
        let mut missing = qwen(120);
        missing.vulkan = None;
        assert!(summary("qwen", 2, &[qwen(100), missing], 50).is_err());
    }

    #[test]
    fn no_partial_cross_round_or_wrong_model_counts() {
        let qwen = segment(Generation::Qwen {
            frames_generated: 1,
            eos: true,
        });
        assert!(summary("qwen", 1, &[], 1).is_err());
        assert!(summary("qwen", 2, std::slice::from_ref(&qwen), 1).is_err());
        assert!(summary("voxcpm", 1, &[qwen], 1).is_err());
        assert_eq!(
            summary("moss", 1, &[], 1).unwrap(),
            json!({"model_eos":"not_exposed"})
        );
    }
}
