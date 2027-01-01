//! Snapshot the selected adapter once for discovery and all owner threads.
use candle_core::{Device, Result};
use std::sync::OnceLock;

pub(crate) fn ordinal() -> Result<usize> {
    static SELECTED: OnceLock<Option<usize>> = OnceLock::new();
    SELECTED
        .get_or_init(|| match std::env::var("TALECHIME_ROCM_DEVICE") {
            Ok(s) => s.parse().ok(),
            Err(std::env::VarError::NotPresent) => Some(0),
            Err(_) => None,
        })
        .ok_or_else(|| candle_core::Error::Msg("invalid TALECHIME_ROCM_DEVICE".into()))
}
pub(crate) fn open() -> Result<Device> {
    Device::new_rocm(ordinal()?)
}
