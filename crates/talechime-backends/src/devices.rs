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
