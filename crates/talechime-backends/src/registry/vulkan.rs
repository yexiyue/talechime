//! Explicit, offline model acceptance. Only this module can promote a trial.
mod measure;
mod store;

use super::{
    Backend, Device, Event, PrepareOptions, ResolvedModel, reference, validate_storage_paths,
};
use crate::devices::execution::vulkan::{CALIBRATION, Lease, SESSION, Session};
use anyhow::{Context, Result, ensure};
use candle_core::{Device as CandleDevice, vulkan_backend::tuning::Plan};
use measure::{SEED, TEXTS, Workload};
use std::{
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use store::Store;
use talechime_protocol::text_hash;
use tokio::sync::mpsc;

const LIMIT: Duration = Duration::from_secs(30 * 60);
const RULES: &str = "abba2-pcm-exact-v1;plan-5/3;auto-15/0;first-10";

fn condition(model: &ResolvedModel, voice: &str) -> Result<String> {
    let reference = match (model.capabilities.backend.as_str(), voice) {
        ("qwen", "vivian") if model.adapter.id().ends_with("-customvoice") => None,
        ("omnivoice", "narrator") => None,
        ("voxcpm", id) if model.adapter.id() == "2b-q8_0" && id.starts_with("custom:") => {
            let entry = model.adapter.reference_entry(&model.root, id)?;
            reference::validate_location(&model.root, &entry)?;
            Some(entry.digest()?)
        }
        _ => anyhow::bail!(
            "calibration requires Qwen CustomVoice vivian, OmniVoice narrator or an authorized VoxCPM2 Q8 custom: reference"
        ),
    };
    Ok(text_hash(&serde_json::to_string(&(
        voice, reference, TEXTS, SEED,
    ))?))
}

fn eligible(record: &store::Record, selected: Device, key: Option<&str>) -> bool {
    selected == Device::Vulkan
        || key.is_some_and(|key| record.automatic == Some(comparator(key, selected)))
}

fn comparator(key: &str, device: Device) -> String {
    text_hash(&format!("{key}:{device:?}"))
}

struct Target {
    device: CandleDevice,
    profile: String,
    physical: String,
    store: Store,
    path: &'static str,
}

impl Target {
    fn open(model: &ResolvedModel, condition: &str) -> Result<Self> {
        let device = CandleDevice::new_vulkan(0)?;
        let gpu = device.as_vulkan_device()?;
        ensure!(
            !gpu.is_cpu_device() && !gpu.diagnostics().failed,
            "Vulkan hardware unavailable"
        );
        let physical = gpu
            .physical_id()
            .context("no stable Vulkan device identity")?;
        let profile = gpu.profile_key().context("no persistent Vulkan profile")?;
        let path = match model.capabilities.backend.as_str() {
            "qwen" if gpu.prefers_device_decode() => "qwen-bf16-vulkan-f32-codec",
            "qwen" => "qwen-bf16-cpu-f32-codec",
            "voxcpm" => "voxcpm-q8-f16",
            "omnivoice" => "omnivoice-f16-f32-codec-zh",
            _ => anyhow::bail!("unsupported Vulkan model"),
        };
        let key = text_hash(&serde_json::to_string(&(
            RULES,
            &model.capabilities.backend,
            model.adapter.id(),
            model.revision(),
            model
                .adapter
                .manifests()
                .iter()
                .map(|m| text_hash(m))
                .collect::<Vec<_>>(),
            model.text_semantics_revision(),
            crate::cache_identity::CANDLE_RUNTIME,
            env!("CARGO_PKG_VERSION"),
            cfg!(debug_assertions),
            std::env::consts::OS,
            std::env::consts::ARCH,
            condition,
            &profile,
            &physical,
            path,
        ))?);
        Ok(Self {
            device,
            physical,
            profile,
            store: Store::new(&model.cache, key),
            path,
        })
    }

    // Keep synchronous kernel timing off the LocalSet. Join before releasing
    // either lease, including on timeout or when the caller drops the future.
    async fn tune(&self, observer: Arc<Plan>, cache: &std::path::Path) -> Result<String> {
        struct Worker(Arc<AtomicBool>, Option<std::thread::JoinHandle<()>>);
        impl Drop for Worker {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
                if let Some(thread) = self.1.take() {
                    let _ = thread.join();
                }
            }
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let profile = self.profile.clone();
        let root = cache.to_owned();
        let (send, receive) = tokio::sync::oneshot::channel();
        let thread = std::thread::Builder::new()
            .name("vulkan-calibration".into())
            .spawn(move || {
                let result = (|| -> Result<String> {
                    let device = CandleDevice::new_vulkan(0)?;
                    ensure!(
                        device.as_vulkan_device()?.profile_key().as_ref() == Some(&profile),
                        "Vulkan profile changed"
                    );
                    Ok(observer.tune_with_cancel(&device, &root, &flag)?)
                })();
                let _ = send.send(result);
            })?;
        let _worker = Worker(cancel, Some(thread));
        receive.await.context("Vulkan calibration thread exited")?
    }

    async fn load(
        &self,
        model: &ResolvedModel,
        progress: &mpsc::Sender<Event>,
        plan: Arc<Plan>,
        lease: &Arc<Lease>,
    ) -> Result<Rc<dyn Backend>> {
        let session = Session {
            plan,
            profile: self.profile.clone(),
            _lease: Arc::clone(lease),
        };
        SESSION
            .scope(
                session,
                model.adapter.load(
                    &model.root,
                    &model.downloads,
                    progress.clone(),
                    Device::Vulkan,
                    false,
                ),
            )
            .await
    }
}

pub(super) async fn accepted(
    model: &ResolvedModel,
    voice: &str,
    selected: Device,
    key: Option<&str>,
    progress: mpsc::Sender<Event>,
) -> Result<Option<(Rc<dyn Backend>, String)>> {
    // Missing identity, incompatible files and damaged snapshots are cache misses.
    let Ok(condition) = condition(model, voice) else {
        return Ok(None);
    };
    let Ok(target) = Target::open(model, &condition) else {
        return Ok(None);
    };
    let Ok(Some(record)) = target.store.read() else {
        return Ok(None);
    };
    if !eligible(&record, selected, key) {
        return Ok(None);
    }
    let plan = match record.snapshot {
        Some(id) => match Plan::load(&model.cache, &target.profile, &id) {
            Ok(plan) if plan.has_overrides() => plan,
            _ => return Ok(None),
        },
        None => Plan::baseline(),
    };
    let reason = format!(
        "accepted Vulkan {} plan {} generation {}",
        target.path,
        plan.id(),
        record.generation
    );
    let lease = Lease::acquire(false)?;
    let backend = target.load(model, &progress, plan, &lease).await?;
    Ok(Some((backend, reason)))
}

pub(super) async fn calibrate(
    model: &ResolvedModel,
    voice: &str,
    progress: mpsc::Sender<Event>,
    compare_auto: bool,
) -> Result<String> {
    tokio::time::timeout(
        LIMIT,
        CALIBRATION.scope((), job(model, voice, progress, compare_auto)),
    )
    .await
    .context("Vulkan calibration timed out")?
}

async fn job(
    model: &ResolvedModel,
    voice: &str,
    progress: mpsc::Sender<Event>,
    compare_auto: bool,
) -> Result<String> {
    let start = Instant::now();
    validate_storage_paths(&model.root, &model.cache, model.downloads.cache_dir())?;
    ensure!(
        model.compiled_devices().contains(&Device::Vulkan),
        "Vulkan is not compiled for this model"
    );
    let initial = condition(model, voice)?;
    model.ensure_ready().await?;
    let lease = Lease::acquire(true)?;
    let target = Target::open(model, &initial)?;
    let _lock = target.store.lock(&target.physical)?;
    let previous = target.store.read()?;
    let gpu = target.device.as_vulkan_device()?;
    let (free, total) = gpu.mem_info()?;
    let budget = free.min(total) as u64;
    ensure!(budget > 0, "no Vulkan memory budget");
    let check = || -> Result<u64> {
        ensure!(start.elapsed() < LIMIT, "Vulkan calibration timed out");
        let stats = gpu.diagnostics();
        ensure!(!stats.failed && !stats.device_lost, "Vulkan context failed");
        ensure!(
            stats.peak_allocated_bytes <= budget,
            "Vulkan memory budget exceeded"
        );
        Ok(stats.peak_allocated_bytes)
    };
    let work = Workload::new(voice, model.capabilities.backend == "omnivoice");
    let status = |message: &str| {
        let _ = progress.try_send(model.device_status(Device::Vulkan, Some(message.into())));
    };
    status("observing Vulkan model projections");
    let observer = Plan::observe();
    let observed = target
        .load(model, &progress, observer.clone(), &lease)
        .await?;
    let initial_dispatches = gpu.diagnostics().native_dispatches;
    work.observe(&*observed).await?;
    drop(observed);
    target.device.synchronize()?;
    ensure!(
        check()? > 0 && gpu.diagnostics().native_dispatches > initial_dispatches,
        "missing Vulkan execution or memory evidence"
    );
    status("tuning isolated Vulkan operators");
    let id = target.tune(observer, &model.cache).await?;
    check()?;
    let trial = Plan::load(&model.cache, &target.profile, &id)?;
    let changed = trial.has_overrides();
    status("comparing resident Vulkan plans");
    let load = Instant::now();
    let baseline = target
        .load(model, &progress, Plan::baseline(), &lease)
        .await?;
    let baseline_load_seconds = load.elapsed().as_secs_f64();
    let (winner, snapshot, plans, candidate_load_seconds) = if changed {
        let load = Instant::now();
        let candidate = target.load(model, &progress, trial, &lease).await?;
        let seconds = load.elapsed().as_secs_f64();
        check()?;
        let comparison = work.compare(&*baseline, &*candidate, false, check).await?;
        if comparison.accepted {
            drop(baseline);
            (candidate, Some(id.clone()), Some(comparison), Some(seconds))
        } else {
            drop(candidate);
            (baseline, None, Some(comparison), Some(seconds))
        }
    } else {
        (baseline, None, None, None)
    };
    let (selected, automatic) = if compare_auto {
        // Resolve the same healthy non-Vulkan choice as ordinary calibrated Auto,
        // including its own cache and fallback. No recovery during measurements.
        status("comparing Vulkan with the current automatic backend");
        let options = PrepareOptions {
            device: Device::Auto,
            calibrate: true,
            recovery: false,
            voice: Some(voice.into()),
        };
        let (preferred, selected) = model
            .prepare_inner(options, progress.clone(), false, false)
            .await?;
        let automatic = work.compare(&*preferred, &*winner, true, check).await?;
        (Some(selected), Some(automatic))
    } else {
        (None, None)
    };
    drop(winner);
    target.device.synchronize()?;
    ensure!(
        initial == condition(model, voice)?,
        "calibration reference changed"
    );
    let auto_key = selected
        .zip(automatic.as_ref())
        .filter(|(_, comparison)| comparison.accepted)
        .map(|(device, _)| comparator(&model.calibration_key(), device));
    let publish = should_publish(
        previous.as_ref(),
        snapshot.is_some(),
        auto_key.is_some(),
        compare_auto,
    );
    if publish {
        if let Some(snapshot) = &snapshot {
            Plan::load(&model.cache, &target.profile, snapshot)?;
        }
        check()?;
        target
            .store
            .publish(previous.as_ref(), snapshot, auto_key)?;
    }
    Ok(serde_json::json!({
        "rules": RULES, "path": target.path, "candidate": id, "baseline_load_seconds": baseline_load_seconds,
        "candidate_load_seconds": candidate_load_seconds, "memory_budget_bytes": budget,
        "preferred": selected, "plan_comparison": plans, "auto_comparison": automatic,
        "candidate_changed": changed,
        "review_required": plans.as_ref().is_some_and(|plan| !plan.same_audio) || automatic.as_ref().is_some_and(|result| !result.same_audio),
        "compared_auto": compare_auto,
        "published": publish, "elapsed_seconds": start.elapsed().as_secs_f64()
    }).to_string())
}

// A single record binds the snapshot and the Auto decision. A plan-only
// trial cannot carry an Auto decision across snapshots or invalidate it.
fn should_publish(
    previous: Option<&store::Record>,
    snapshot: bool,
    auto_accepted: bool,
    compare_auto: bool,
) -> bool {
    if !compare_auto {
        return snapshot && previous.is_none_or(|record| record.automatic.is_none());
    }
    snapshot || (auto_accepted && previous.is_none_or(|record| record.snapshot.is_none()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn plan_only_preserves_auto_and_requires_a_winning_snapshot() {
        let mut prior = store::Record {
            key: "model".into(),
            generation: 1,
            snapshot: None,
            automatic: Some("device".into()),
        };
        assert!(!should_publish(None, false, false, false));
        assert!(should_publish(None, true, false, false));
        assert!(!should_publish(Some(&prior), true, false, false));
        prior.snapshot = Some("old".into());
        assert!(!should_publish(Some(&prior), true, false, false));
        assert!(!should_publish(Some(&prior), false, true, true));
        assert!(should_publish(Some(&prior), true, true, true));
        prior.automatic = None;
        assert!(should_publish(Some(&prior), true, false, false));
    }

    use super::*;
    #[test]
    fn explicit_and_auto_require_different_evidence() {
        let mut record = store::Record {
            key: "model".into(),
            generation: 1,
            snapshot: Some("candidate".into()),
            automatic: None,
        };
        assert!(eligible(&record, Device::Vulkan, None));
        assert!(!eligible(&record, Device::Cpu, Some("platform")));
        record.automatic = Some(comparator("platform", Device::Metal));
        assert!(!eligible(&record, Device::Metal, None));
        assert!(!eligible(&record, Device::Cuda, Some("platform")));
        assert!(!eligible(&record, Device::Metal, Some("different")));
        assert!(eligible(&record, Device::Metal, Some("platform")));
        record.snapshot = None;
        assert!(eligible(&record, Device::Metal, Some("platform")));
    }
}
