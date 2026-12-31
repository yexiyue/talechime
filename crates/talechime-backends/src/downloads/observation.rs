//! Per-file snapshots for Rust hosts. The wire protocol keeps its existing counters.
use hf_hub::repository::pinned::{Phase, Platform, Sample};
use std::collections::BTreeMap;
use tokio::sync::watch;

/// An observation belongs to a single invocation of a frozen resource plan.
pub type TransferSnapshot = BTreeMap<String, TransferUpdate>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransferPhase {
    Connecting,
    Http,
    Xet,
    Verifying,
    Publishing,
    Complete,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TransferUpdate {
    /// Public platform label only. None identifies the configured Hub or cache.
    pub platform: Option<&'static str>,
    pub phase: TransferPhase,
    pub attempt: u32,
    pub total: u64,
    /// Persisted coverage at the start of this attempt, even if samples coalesce.
    pub baseline: u64,
    pub covered: u64,
    pub durable: u64,
    pub verified: u64,
    /// Compressed transport payload can differ from reconstructed file size.
    pub network: Option<u64>,
    pub output_timeout: bool,
}

pub(super) fn report(
    sender: &watch::Sender<TransferSnapshot>,
    key: &str,
    total: u64,
    sample: Sample,
) {
    sender.send_if_modified(|files| {
        let old = files.get(key);
        if old.is_some_and(|prev| {
            prev.attempt > sample.attempt || prev.phase == TransferPhase::Complete
        }) {
            return false;
        }
        let phase = match sample.phase {
            Phase::Connecting => TransferPhase::Connecting,
            Phase::Xet => TransferPhase::Xet,
            Phase::Http => TransferPhase::Http,
            Phase::Verifying => TransferPhase::Verifying,
            Phase::Publishing => TransferPhase::Publishing,
            Phase::Complete => TransferPhase::Complete,
        };
        let prior = old.filter(|p| p.attempt == sample.attempt);
        let next = TransferUpdate {
            platform: sample.platform.map(|p| match p {
                Platform::ModelScope => "ModelScope",
                Platform::GitCode => "GitCode",
                Platform::Modelers => "Modelers",
            }),
            phase,
            attempt: sample.attempt,
            total,
            baseline: match prior {
                // Xet announces stream setup before it loads the range journal.
                Some(p)
                    if p.phase == TransferPhase::Xet
                        && p.covered == 0
                        && phase == TransferPhase::Xet =>
                {
                    sample.durable
                }
                Some(p) => p.baseline,
                None => sample.durable,
            },
            covered: sample.covered,
            durable: sample.durable,
            verified: sample.verified,
            network: sample.network.or_else(|| prior.and_then(|p| p.network)),
            output_timeout: sample.output_timeout,
        };
        if old == Some(&next) {
            return false;
        }
        files.insert(key.to_owned(), next);
        true
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baselines_survive_coalescing_and_old_attempts_cannot_replace_new_ones() {
        let (tx, rx) = watch::channel(TransferSnapshot::new());
        let initial = Sample {
            source_index: None,
            platform: None,
            phase: Phase::Xet,
            attempt: 1,
            network: None,
            covered: 0,
            durable: 0,
            verified: 0,
            output_timeout: false,
        };
        report(&tx, "a", 100, initial);
        report(
            &tx,
            "a",
            100,
            Sample {
                covered: 30,
                durable: 30,
                ..initial
            },
        );
        report(
            &tx,
            "a",
            100,
            Sample {
                covered: 60,
                durable: 40,
                ..initial
            },
        );
        assert_eq!(rx.borrow()["a"].baseline, 30);
        assert_eq!(rx.borrow()["a"].network, None);
        let reset = Sample {
            phase: Phase::Http,
            attempt: 2,
            network: Some(0),
            output_timeout: true,
            ..initial
        };
        report(&tx, "a", 100, reset);
        report(
            &tx,
            "a",
            100,
            Sample {
                covered: 95,
                ..initial
            },
        );
        report(
            &tx,
            "b",
            100,
            Sample {
                phase: Phase::Verifying,
                verified: 50,
                covered: 100,
                durable: 100,
                ..initial
            },
        );
        let snapshot = rx.borrow();
        assert_eq!(snapshot["a"].covered, 0);
        assert_eq!(snapshot["a"].network, Some(0));
        assert!(snapshot["a"].output_timeout);
        assert_eq!(snapshot["b"].verified, 50);
    }
}
