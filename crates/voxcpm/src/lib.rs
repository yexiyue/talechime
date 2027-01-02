//! VoxCPM2 using the workspace Candle runtime.
//!
//! The production adapter uses the existing GGUF path. Original Safetensors
//! weights are available for explicit precision and performance qualification.
mod acoustic;
mod attention;
mod codec;
#[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
mod cuda_graph;
#[cfg(feature = "rocm")]
mod hip_graph;
mod model;
mod timing;
mod transformer;
#[cfg(test)]
mod validation;
mod weights;
pub use model::{CudaGraphStatus, Model, Options, Outcome, Reference, SAMPLE_RATE};
pub use timing::Timings;
pub mod tokenizer;

/// Open a Vulkan GPU by ordinal. CPU-based software adapters are not accelerators.
#[cfg(feature = "vulkan")]
pub fn vulkan_device(ordinal: usize) -> candle_core::Result<candle_core::Device> {
    let device = candle_core::Device::new_vulkan(ordinal)?;
    if device.as_vulkan_device()?.is_cpu_device() {
        candle_core::bail!("VoxCPM2 requires a hardware Vulkan adapter");
    }
    Ok(device)
}
