//! Execute portable engine requests without knowledge of the caller's application.
use super::{MAX_PCM_BYTES, Synthesis, staging};
use crate::{Engine, Pcm, Registry};
use std::path::Path;

pub(super) async fn enable_readback(
    engine: &mut Engine,
    registry: &Registry,
) -> anyhow::Result<bool> {
    #[cfg(feature = "asr")]
    if let Ok(pair) = crate::load_cached_readback(Default::default(), registry.downloads()).await {
        engine.set_verifier(std::rc::Rc::new(pair.review_insertions_and_deletions()))?;
        return Ok(true);
    }
    #[cfg(not(feature = "asr"))]
    let _ = (engine, registry);
    Ok(false)
}

pub(super) async fn install(
    engine: &Engine,
    scratch: &Path,
    id: &str,
    digest: &str,
) -> anyhow::Result<String> {
    let candidate = staging::candidate(scratch, id, digest)?;
    Ok(engine.install_candidate(&candidate).await?)
}

pub(super) async fn synthesize(engine: &Engine, unit: Synthesis) -> anyhow::Result<Pcm> {
    // Do not let the engine resolve an unknown voice through library lookup.
    anyhow::ensure!(
        engine.capabilities()?.voices.contains(&unit.voice),
        "unknown session voice"
    );
    let options = unit.options();
    let stream = if unit.planned {
        engine
            .synthesize_unit_with_options(unit.text, unit.voice.as_str(), unit.style, options)
            .await?
    } else {
        engine
            .synthesize_with_options(unit.text, unit.voice.as_str(), unit.style, options)
            .await?
    };
    Ok(stream.collect(MAX_PCM_BYTES).await?)
}
