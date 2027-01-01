use super::*;
use crate::devices::calibration;

/// Preparation policy shared by explicit library and automatic CLI selection.
#[derive(Debug, Clone)]
pub struct PrepareOptions {
    pub device: Device,
    pub calibrate: bool,
    pub recovery: bool,
    /// Voice to use for calibration; defaults to the resolved model's default voice.
    pub voice: Option<String>,
}
impl Default for PrepareOptions {
    fn default() -> Self {
        Self {
            device: Device::Cpu,
            calibrate: false,
            recovery: false,
            voice: None,
        }
    }
}
impl ResolvedModel {
    /// Calibrate a supported Vulkan model using existing, verified local weights.
    /// Run on a LocalSet. Dropping the future cancels without promoting a trial.
    /// Returns a JSON report; only accepted decisions are published.
    pub async fn calibrate_vulkan(
        &self,
        voice: &str,
        progress: mpsc::Sender<Event>,
    ) -> anyhow::Result<String> {
        self.calibrate_vulkan_inner(voice, progress, true).await
    }

    /// Compare explicit Vulkan plans without loading the Auto backend.
    /// Never grants Auto eligibility or replaces an accepted Auto record.
    pub async fn calibrate_vulkan_plan(
        &self,
        voice: &str,
        progress: mpsc::Sender<Event>,
    ) -> anyhow::Result<String> {
        self.calibrate_vulkan_inner(voice, progress, false).await
    }

    async fn calibrate_vulkan_inner(
        &self,
        voice: &str,
        progress: mpsc::Sender<Event>,
        compare_auto: bool,
    ) -> anyhow::Result<String> {
        #[cfg(any(
            feature = "qwen-vulkan",
            feature = "voxcpm-vulkan",
            feature = "omnivoice-vulkan"
        ))]
        {
            super::vulkan::calibrate(self, voice, progress, compare_auto).await
        }
        #[cfg(not(any(
            feature = "qwen-vulkan",
            feature = "voxcpm-vulkan",
            feature = "omnivoice-vulkan"
        )))]
        {
            let _ = (voice, progress, compare_auto);
            anyhow::bail!("Vulkan calibration is not compiled")
        }
    }

    /// Inspect once and retain precisely the missing files for explicit host confirmation.
    #[cfg(any(
        feature = "voxcpm",
        feature = "omnivoice",
        feature = "qwen",
        feature = "moss",
        feature = "kokoro",
        feature = "cosyvoice3",
        feature = "indextts"
    ))]
    pub async fn resource_plan(&self) -> anyhow::Result<crate::ResourcePlan> {
        crate::ResourcePlan::scan(
            self.adapter.id(),
            &self.adapter.manifests(),
            &self.downloads,
        )
        .await
    }

    /// Download and verify this model's resources without loading it. Hosts use
    /// this for explicit resource preparation; [`Self::prepare`] still runs the
    /// same download pass before loading.
    pub async fn prepare_resources(&self, progress: mpsc::Sender<Event>) -> anyhow::Result<()> {
        self.adapter
            .prepare(&self.root, &self.downloads, progress)
            .await
    }
    pub async fn prepare(
        &self,
        options: PrepareOptions,
        progress: mpsc::Sender<Event>,
    ) -> anyhow::Result<Rc<dyn Backend>> {
        Ok(self.prepare_inner(options, progress, true, true).await?.0)
    }
    /// Load only existing files. This path never invokes resource preparation.
    pub async fn load_existing(
        &self,
        options: PrepareOptions,
        progress: mpsc::Sender<Event>,
    ) -> anyhow::Result<Rc<dyn Backend>> {
        self.ensure_ready().await?;
        Ok(self.prepare_inner(options, progress, false, true).await?.0)
    }
    pub(super) async fn ensure_ready(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.adapter
                .resource_status(&self.root, &self.downloads)
                .await?
                == crate::ResourceStatus::Ready,
            "model resources are not ready; prepare explicitly first"
        );
        Ok(())
    }
    pub(super) fn calibration_key(&self) -> String {
        calibration::key(
            "tts",
            &format!(
                "{}:{}:{}",
                self.capabilities.backend,
                self.adapter.id(),
                self.revision()
            ),
        )
    }

    pub(super) async fn prepare_inner(
        &self,
        options: PrepareOptions,
        progress: mpsc::Sender<Event>,
        prepare_resources: bool,
        _use_vulkan_records: bool,
    ) -> anyhow::Result<(Rc<dyn Backend>, Device)> {
        super::validate_storage_paths(&self.root, &self.cache, self.downloads.cache_dir())?;
        if self.capabilities.cloning {
            let entry = self
                .adapter
                .reference_entry(&self.root, "custom:storage-probe")?;
            super::reference::validate_location(&self.root, &entry)?;
        }
        let mut available = self.available_devices();
        // Ordinary calibration cannot promote Vulkan. Resolve the actual comparator first.
        #[cfg(any(
            feature = "qwen-vulkan",
            feature = "voxcpm-vulkan",
            feature = "omnivoice-vulkan"
        ))]
        let vulkan_available = available.contains(&Device::Vulkan);
        if options.device == Device::Auto {
            available.retain(|device| !matches!(device, Device::Vulkan | Device::Rocm));
        }
        anyhow::ensure!(
            options.device == Device::Auto || available.contains(&options.device),
            "device {:?} is unavailable for {}/{}",
            options.device,
            self.capabilities.backend,
            self.adapter.id()
        );
        let voice = options
            .voice
            .as_deref()
            .unwrap_or(&self.capabilities.default_voice);
        let candidate = available.iter().copied().find(|d| *d != Device::Cpu);
        let mut selected = if options.device == Device::Auto {
            available
                .iter()
                .copied()
                .find(|device| *device == Device::Cpu)
                .or(candidate)
                .ok_or_else(|| anyhow::anyhow!("no available device for this model"))?
        } else {
            options.device
        };
        let key =
            (options.device == Device::Auto && options.calibrate && self.adapter.calibrates())
                .then(|| self.calibration_key());
        let cached = key
            .as_deref()
            .and_then(|key| calibration::cached_for(&self.cache, "tts", key, &available));
        if let Some(record) = &cached {
            selected = record.device;
        }
        if prepare_resources {
            self.prepare_resources(progress.clone()).await?;
        }
        let pending = candidate.filter(|_| {
            options.device == Device::Auto
                && cached.is_none()
                && !voice.is_empty()
                && available.contains(&Device::Cpu)
                && options.calibrate
                && self.adapter.calibrates()
        });
        #[cfg(any(
            feature = "qwen-vulkan",
            feature = "voxcpm-vulkan",
            feature = "omnivoice-vulkan"
        ))]
        if _use_vulkan_records
            && vulkan_available
            && pending.is_none()
            && (options.device == Device::Vulkan
                || (options.device == Device::Auto && key.is_some()))
        {
            match super::vulkan::accepted(self, voice, selected, key.as_deref(), progress.clone())
                .await
            {
                Ok(Some((backend, reason))) => {
                    let _ = progress
                        .send(self.device_status(Device::Vulkan, Some(reason)))
                        .await;
                    return Ok((backend, Device::Vulkan));
                }
                Ok(None) => {}
                Err(error) if options.device == Device::Auto => {
                    let _ = progress
                        .send(self.device_status(
                            selected,
                            Some(format!("Vulkan preparation failed: {error}")),
                        ))
                        .await;
                }
                Err(error) => return Err(error),
            }
        }
        let mut backend = match self
            .adapter
            .load(
                &self.root,
                &self.downloads,
                progress.clone(),
                selected,
                false,
            )
            .await
        {
            Ok(backend) => backend,
            Err(error)
                if options.device == Device::Auto
                    && selected != Device::Cpu
                    && available.contains(&Device::Cpu) =>
            {
                selected = Device::Cpu;
                let _ = progress
                    .send(self.device_status(
                        selected,
                        Some(format!("provider initialization failed: {error}")),
                    ))
                    .await;
                self.adapter
                    .load(
                        &self.root,
                        &self.downloads,
                        progress.clone(),
                        Device::Cpu,
                        false,
                    )
                    .await?
            }
            Err(error) => return Err(error),
        };
        if let Some(device) = pending {
            let _ = progress
                .send(self.device_status(
                    Device::Cpu,
                    Some("calibrating: 3 warmups + 5 measurements".into()),
                ))
                .await;
            let evaluation = async {
                let accelerated = self
                    .adapter
                    .load(&self.root, &self.downloads, progress.clone(), device, false)
                    .await?;
                let cpu = calibration::synthesis(&*backend, voice).await?;
                let gpu = calibration::synthesis(&*accelerated, voice).await?;
                Ok::<_, anyhow::Error>((accelerated, cpu, gpu))
            }
            .await;
            let measured = evaluation.is_ok();
            let reason = match evaluation {
                Ok((accelerated, cpu, gpu)) => {
                    if gpu.improves(cpu) {
                        selected = device;
                        backend = accelerated;
                    }
                    format!(
                        "CPU {:.1} ms / first {:.1} ms; {device:?} {:.1} ms / first {:.1} ms",
                        cpu.total_ms, cpu.first_ms, gpu.total_ms, gpu.first_ms
                    )
                }
                Err(error) => format!("accelerator calibration failed: {error}"),
            };
            if let Some(key) = key.filter(|_| measured) {
                calibration::save(
                    &self.cache,
                    "tts",
                    &calibration::Record {
                        key,
                        device: selected,
                        reason: reason.clone(),
                    },
                )?;
            }
            let _ = progress
                .send(self.device_status(selected, Some(reason)))
                .await;
        } else {
            let _ = progress
                .send(self.device_status(selected, cached.map(|r| r.reason)))
                .await;
        }
        if options.device == Device::Auto
            && options.recovery
            && selected != Device::Cpu
            && self.adapter.supports_recovery()
        {
            drop(backend);
            backend = self
                .adapter
                .load(&self.root, &self.downloads, progress, selected, true)
                .await?;
        }
        Ok((backend, selected))
    }
}

#[cfg(test)]
#[path = "preparation_tests.rs"]
mod tests;
