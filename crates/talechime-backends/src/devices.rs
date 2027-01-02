//! Provider selection is explicit; registration never implies measured acceleration.
pub mod calibration;
#[cfg(any(
    feature = "moss-nano-candle-metal",
    feature = "moss",
    feature = "qwen",
    feature = "voxcpm",
    feature = "omnivoice",
    feature = "cosyvoice3",
    feature = "indextts",
    feature = "kokoro",
))]
pub(crate) mod metal;

#[cfg(any(feature = "qwen", feature = "voxcpm", feature = "omnivoice"))]
pub(crate) mod execution;

#[cfg(any(
    feature = "qwen-rocm",
    feature = "voxcpm-rocm",
    feature = "omnivoice-rocm"
))]
pub(crate) mod rocm;

use std::sync::atomic::{AtomicBool, Ordering};

static METAL_ALLOWED: AtomicBool = AtomicBool::new(true);
static VULKAN_ALLOWED: AtomicBool = AtomicBool::new(true);

/// Restrict in-process TTS device discovery after a host's isolated driver checks.
/// Both probes are allowed by default. Set before discovery, then update on recheck.
/// This process-wide policy does not unload active models or affect child processes.
pub fn set_host_gpu_probes(metal: bool, vulkan: bool) {
    METAL_ALLOWED.store(metal, Ordering::Relaxed);
    VULKAN_ALLOWED.store(vulkan, Ordering::Relaxed);
}

#[cfg(any(feature = "qwen", feature = "voxcpm", feature = "omnivoice"))]
pub(crate) fn probe_allowed(device: &talechime_protocol::Device) -> bool {
    *device != talechime_protocol::Device::Vulkan || VULKAN_ALLOWED.load(Ordering::Relaxed)
}
