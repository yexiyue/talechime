//! Offline dialogue extraction from short mono recordings. The caller owns
//! downloads, scheduling, cancellation and the decision to use the output.
//!
//! ```no_run
//! use talechime::dialogue::{DialogueIsolator, IsolationError};
//! use std::path::Path;
//! fn extract(cache: &Path, mono: &[f32]) -> Result<Vec<f32>, IsolationError> {
//!     let mut model = DialogueIsolator::load(cache)?;
//!     model.isolate(cache, mono, 48_000, || false)
//! }
//! ```
mod model;
mod signal;
#[cfg(test)]
mod tests;

use crate::{PinnedManifest, snapshot::Snapshot};
use std::path::Path;

/// Failure categories without private paths, PCM or runtime diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum IsolationError {
    /// Invalid PCM, duration or sample rate.
    #[error("invalid dialogue input")]
    InvalidInput,
    /// The pinned weights are absent or did not pass verification.
    #[error("dialogue resource unavailable")]
    ResourceUnavailable,
    /// Drop this session and inspect the new snapshot before loading again.
    #[error("dialogue resource changed")]
    ResourceChanged,
    /// The caller requested cancellation before delivery.
    #[error("dialogue isolation cancelled")]
    Cancelled,
    /// The CPU runtime failed to initialize or execute.
    #[error("dialogue inference failed")]
    InferenceFailed,
    /// The model returned unexpected dimensions or invalid samples.
    #[error("invalid dialogue output")]
    InvalidOutput,
}

type Result<T> = std::result::Result<T, IsolationError>;

/// A single-owner CPU session. Reuse on a blocking worker, drop to release.
pub struct DialogueIsolator {
    model: model::Bandit,
    signal: signal::Transform,
    snapshot: Snapshot,
}

impl DialogueIsolator {
    /// Immutable resource list for explicit inspection and preparation.
    pub fn manifest() -> PinnedManifest {
        model::MANIFEST
    }

    /// Load only the verified weights in this Hub cache. Never downloads.
    pub fn load(cache: &Path) -> Result<Self> {
        let snapshot = Snapshot::read(cache, Self::manifest())
            .map_err(|_| IsolationError::ResourceUnavailable)?;
        let model = model::Bandit::load(cache)?;
        let this = Self {
            model,
            signal: signal::Transform::new(),
            snapshot,
        };
        this.check_cache(cache)?;
        Ok(this)
    }

    fn check_cache(&self, cache: &Path) -> Result<()> {
        if self.snapshot.is_current(cache, Self::manifest()) {
            Ok(())
        } else {
            Err(IsolationError::ResourceChanged)
        }
    }

    /// Extract a dialogue candidate at the input rate and exact frame count.
    /// Accepts (0, 60] seconds of mono [-1, 1] PCM at 8–192 kHz. No gain
    /// normalization is applied. Cancellation is cooperative between windows.
    pub fn isolate(
        &mut self,
        cache: &Path,
        samples: &[f32],
        sample_rate: u32,
        cancelled: impl Fn() -> bool,
    ) -> Result<Vec<f32>> {
        checkpoint(&cancelled)?;
        self.check_cache(cache)?;
        let result = signal::process(samples, sample_rate, &cancelled, |chunk| {
            self.signal
                .filter(chunk, |spectrum| self.model.infer(spectrum))
        })?;
        self.check_cache(cache)?;
        checkpoint(&cancelled)?;
        Ok(result)
    }
}

fn checkpoint(cancelled: &impl Fn() -> bool) -> Result<()> {
    if cancelled() {
        Err(IsolationError::Cancelled)
    } else {
        Ok(())
    }
}
