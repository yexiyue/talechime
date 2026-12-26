use crate::{Registry, ResourceInventory, ResourcePlan};

impl Registry {
    /// Inspect pinned files offline. Missing resources require an available design device.
    pub async fn design_inventory(&self, engine: &str) -> anyhow::Result<ResourceInventory> {
        Ok(self.design_plan(engine).await?.into_inventory())
    }

    /// Freeze the exact missing files using this registry's download settings.
    pub async fn design_plan(&self, engine: &str) -> anyhow::Result<ResourcePlan> {
        let (manifests, devices) = match engine {
            #[cfg(feature = "voxcpm")]
            super::voxcpm::ID => (
                vec![crate::voxcpm::models::Model::Q8.manifest()],
                super::voxcpm::devices(),
            ),
            #[cfg(feature = "omnivoice")]
            super::omnivoice::ID => (
                vec![crate::omnivoice::resources::MANIFEST],
                crate::omnivoice::available_devices(),
            ),
            #[cfg(feature = "qwen")]
            super::qwen::ID => (
                vec![crate::qwen::models::Model::Design17.manifest()],
                crate::qwen::available_devices(),
            ),
            #[cfg(feature = "moss")]
            super::moss::ID => (
                vec![
                    talechime_moss_tts::manifests::VOICE_DESIGN,
                    talechime_moss_tts::manifests::CODEC,
                ],
                crate::moss::candle::available_devices(),
            ),
            _ => anyhow::bail!("unknown design engine: {engine}"),
        };
        let plan = ResourcePlan::scan(engine, &manifests, self.downloads()).await?;
        anyhow::ensure!(
            plan.inventory().missing_bytes == 0 || !devices.is_empty(),
            "design engine has no available device: {engine}"
        );
        Ok(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn shared_engines_match_the_exact_speech_manifest() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let registry = Registry::with_storage_paths(
            root.path().join("data"),
            root.path().join("cache"),
            &crate::downloads::DownloadConfig {
                cache_dir: root.path().join("hub"),
                ..Default::default()
            },
            Default::default(),
        )?;
        assert!(registry.design_plan("unknown").await.is_err());
        let shared = Registry::shared_design_models();
        for info in registry.designers().await? {
            let owner = shared.iter().find(|(id, _, _)| *id == info.id);
            assert_eq!(owner.is_some(), info.reuses_synthesis_model);
            if info.devices.is_empty() {
                assert!(registry.design_inventory(info.id).await.is_err());
                continue;
            }
            let design = registry.design_inventory(info.id).await?;
            assert_eq!(design.missing_bytes, info.extra_download_bytes);
            if let Some(&(_, backend, model)) = owner {
                let speech = registry
                    .resolve(backend, Some(model))?
                    .resource_plan()
                    .await?;
                assert_eq!(design.fingerprint, speech.inventory().fingerprint);
            }
        }
        Ok(())
    }
}
