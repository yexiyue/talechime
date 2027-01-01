//! Single-process, serial native_probe only. The owner publishes before End (or
//! a completion error), so the consumer never has to wait for a second channel.
use std::sync::{OnceLock, mpsc};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Generation {
    Qwen {
        frames_generated: usize,
        eos: bool,
    },
    Vox {
        patches: usize,
        outcome: VoxOutcome,
    },
    Omni {
        input_tokens: usize,
        output_tokens: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoxOutcome {
    Eos,
    Truncated,
    Cancelled,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct Vulkan {
    pub upload_bytes: u64,
    pub download_bytes: u64,
    pub host_fallbacks: u64,
    /// Absolute high water mark since device creation, including model loading.
    pub context_peak_allocated_bytes: u64,
}

#[derive(Debug)]
pub struct Segment {
    pub generation: Generation,
    pub vulkan: Option<Vulkan>,
}

static SENDER: OnceLock<mpsc::Sender<Segment>> = OnceLock::new();

pub fn subscribe() -> mpsc::Receiver<Segment> {
    let (tx, rx) = mpsc::channel();
    SENDER.set(tx).expect("native_probe already subscribed");
    rx
}

#[cfg(not(any(
    feature = "qwen-vulkan",
    feature = "voxcpm-vulkan",
    feature = "omnivoice-vulkan"
)))]
pub(crate) fn begin<D>(_: &D) -> Option<impl FnOnce(Generation)> {
    let sender = SENDER.get()?;
    Some(move |generation| {
        let _ = sender.send(Segment {
            generation,
            vulkan: None,
        });
    })
}

#[cfg(any(
    feature = "qwen-vulkan",
    feature = "voxcpm-vulkan",
    feature = "omnivoice-vulkan"
))]
pub(crate) fn begin(device: &candle_core::Device) -> Option<impl FnOnce(Generation) + '_> {
    let sender = SENDER.get()?;
    let start = match device {
        candle_core::Device::Vulkan(vk) => Some((vk, vk.diagnostics())),
        _ => None,
    };
    Some(move |generation| {
        let vulkan = start.map(|(vk, before)| {
            let after = vk.diagnostics();
            Vulkan {
                upload_bytes: after.upload_bytes - before.upload_bytes,
                download_bytes: after.readback_bytes - before.readback_bytes,
                host_fallbacks: after.host_fallbacks - before.host_fallbacks,
                context_peak_allocated_bytes: after.peak_allocated_bytes,
            }
        });
        let _ = sender.send(Segment { generation, vulkan });
    })
}
