//! Concrete model adapters. The core and reader never import inference types.
/// Shared text/conditioning semantics. Bump when a change can alter saved speech
/// without changing the selected model's immutable resource revision.
pub const TEXT_SEMANTICS_REVISION: &str = "official-backend-text-v4";
#[cfg(feature = "asr")]
pub mod asr;
#[cfg(any(
    feature = "moss",
    feature = "qwen",
    feature = "voxcpm",
    feature = "omnivoice"
))]
mod cache_identity;
pub mod design;
pub mod devices;
pub mod downloads;
#[cfg(feature = "indextts")]
pub mod indextts;
#[cfg(feature = "kokoro")]
pub mod kokoro;
#[cfg(feature = "moss")]
pub mod moss;
#[cfg(any(
    feature = "moss",
    feature = "qwen",
    feature = "voxcpm",
    feature = "omnivoice",
    feature = "cosyvoice3",
    feature = "indextts"
))]
mod observation;
#[cfg(any(feature = "qwen", feature = "voxcpm", feature = "omnivoice"))]
#[doc(hidden)]
pub use observation::probe as native_probe;
#[cfg(feature = "omnivoice")]
pub mod omnivoice;
#[cfg(feature = "performance-tools")]
pub mod performance;
#[cfg(feature = "qwen")]
pub mod qwen;
#[cfg(any(
    feature = "qwen",
    feature = "voxcpm",
    feature = "cosyvoice3",
    feature = "indextts",
    feature = "omnivoice",
    feature = "moss"
))]
pub mod reference;
#[cfg(feature = "pcm-resampling")]
mod resample;
mod resources;
pub use resources::pinned::{PinnedFile, PinnedManifest, PinnedScan};
pub use resources::removal::{RemovalPlan, RemovalReport, RemovalTarget};
#[cfg(feature = "voxcpm")]
pub mod voxcpm;

#[cfg(feature = "cosyvoice3")]
pub mod cosyvoice3;

mod registry;
pub use registry::{PrepareOptions, ReferenceVoice, Registry, ResolvedModel, ResourceInventory};
mod resource_state;
mod resource_worker;
pub use resource_state::ResourceStatus;

/// Fixed Qwen3-ASR 0.6B files shared by standalone transcription and readback.
pub const QWEN_ASR_MANIFEST: &str = include_str!("asr/qwen06.json");

pub use resources::ResourcePlan;

#[cfg(any(
    feature = "qwen",
    feature = "voxcpm",
    feature = "cosyvoice3",
    feature = "indextts",
    feature = "omnivoice",
    feature = "kokoro",
    feature = "moss"
))]
fn validate_unit_chars(
    text: &str,
    limit: usize,
) -> Result<(), talechime_core::backend::BackendError> {
    if !(1..=limit).contains(&text.trim().chars().count()) {
        return Err(talechime_core::backend::BackendError::Unsupported(format!(
            "planned unit must contain 1 to {limit} characters"
        )));
    }
    Ok(())
}
