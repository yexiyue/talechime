//! Embed local synthesis and listening without CLI configuration or protocol plumbing.
//!
//! The host owns the runtime and thread. Call [`run_local`] inside that runtime,
//! prepare an [`Engine`] with explicit resources, and close owned executions.
//! Engines/streams remain local; [`ListeningHandle`] and [`CancellationHandle`]
//! carry Send controls without moving models or audio devices.
//!
//! ```no_run
//! use talechime::{Engine, ModelOptions, SynthesisState, run_local};
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! run_local(async {
//!     // Explicit preparation may download model resources to this directory.
//!     let mut engine = Engine::prepare(ModelOptions::new("moss", "./models"), |_| {}).await?;
//!     let voice = engine.capabilities()?.default_voice;
//!     let mut stream = engine.synthesize("你好。", &voice, None).await?;
//!     while let Some(block) = stream.recv().await {
//!         let block = block?;
//!         println!("{} samples", block.pcm().samples.len());
//!     }
//!     assert_eq!(stream.state(), SynthesisState::Completed);
//!     engine.close().await?;
//!     Ok::<_, Box<dyn std::error::Error>>(())
//! }).await?;
//! # Ok(())
//! # }
//! ```
mod catalog;
#[cfg(feature = "dialogue-isolation")]
pub mod dialogue;
mod engine;
#[cfg(feature = "isolated")]
pub mod isolated;
mod listening;
mod model_preparation;
#[cfg(feature = "playback")]
mod player;
#[cfg(any(feature = "dialogue-isolation", feature = "transcription"))]
mod snapshot;
mod voice_studio;

#[cfg(feature = "speaker-embedding")]
pub mod speaker;
pub use catalog::{ModelInfo, model_catalog};
pub use talechime_backends::devices::set_host_gpu_probes;
/// Host-facing download configuration and registry access for model resources.
pub use talechime_backends::downloads::{
    DownloadConfig, DownloadFailure, DownloadOptions, DownloadTransport, Downloads,
    FileProgressBridge, TransferPhase, TransferSnapshot, TransferUpdate, default_cache_dir,
};
pub use talechime_backends::{PinnedFile, PinnedManifest, PinnedScan};
pub use talechime_backends::{
    PrepareOptions, Registry, ResolvedModel, ResourceInventory, ResourceStatus,
};
pub use talechime_backends::{RemovalPlan, RemovalReport, RemovalTarget};
#[cfg(feature = "transcription")]
pub mod transcription;
pub use talechime_core::design;
pub use talechime_core::design::{
    DesignOutput, DesignRequest, EngineInfo, InputConstraints, VoiceDesigner,
};
pub use talechime_core::paths::VOICE_LIBRARY_DIR;
#[cfg(feature = "transcription")]
pub use transcription::QwenTranscriber;
#[cfg(all(feature = "transcription", feature = "asr"))]
pub use transcription::SenseVoiceTranscriber;
pub type DesignerHandle = std::rc::Rc<dyn VoiceDesigner>;
pub use engine::{Engine, EngineError, ModelOptions, PcmStream, run_local};
pub use listening::{Listening, ListeningHandle, ListeningOptions, ListeningSession};
pub use talechime_core::voices::{
    ExportReport, ExportTarget, ImportAction, ImportConflict, ImportDecision, ImportEntry,
    ImportItemResult, ImportPlan, ImportPreview, ImportReport, ImportSource, ImportStatus,
    LibraryInventory, TransferControl, TransferLimits, TransferProgress, TransferStage, VoiceAsset,
    VoiceCandidate, VoiceId, VoiceLibrary, VoiceLibraryError, VoiceSource,
};
pub use talechime_core::{
    CancellationHandle, ChapterCacheOptions, DEFAULT_MAX_BYTES, GenerationParams, PlanError,
    PlanProgress, PlanSessionOptions, PlanState, Playback, PlaybackPolicy, SeedPolicy,
    SourceSnapshot, SpeechAudio, SpeechPlan, SpeechSpan, StagingError, StagingOptions,
    SynthesisItem, SynthesisOptions, SynthesisState, VoiceSnapshot,
    backend::{
        AudioChunk, Backend, BackendError, Pcm, SegmentRequest, Segmentation, SegmentationRequest,
        Streaming,
    },
    session::{SessionError, SessionEvent},
};
pub use talechime_protocol::{
    Capabilities, Device, EndReason, Event, ParamKind, ParamValue, ParameterSpec, SessionState,
    SourceId, StyleOption, StyleSpec, StyleTagGroup, TextRange, text_hash,
};
pub use voice_studio::{DEFAULT_TRIAL_TEXT, DesignOptions, VoiceStudio, VoiceStudioError};

pub use talechime_core::verification::{
    DifferenceKind, ReadbackAudio, ReadbackDifference, ReadbackEvidence, ReadbackRequest,
    Recognition, RecognitionRequest, Recognizer, RecognizerIdentity, VerificationError,
    VerificationOptions, VerificationPolicy, VerificationReport, VerificationVerdict, Verifier,
};

/// Typed per-model generation parameter builders; available with each backend feature.
#[cfg(feature = "indextts")]
pub use talechime_backends::indextts::params::IndexTtsParams;
#[cfg(feature = "moss")]
pub use talechime_backends::moss::candle::params::MossParams;
#[cfg(feature = "omnivoice")]
pub use talechime_backends::omnivoice::params::OmniVoiceParams;
#[cfg(feature = "qwen")]
pub use talechime_backends::qwen::params::QwenParams;
#[cfg(feature = "voxcpm")]
pub use talechime_backends::voxcpm::params::VoxCpmParams;

#[cfg(feature = "asr")]
pub use talechime_backends::asr::ReadbackModelOptions;
/// Explicitly prepare the selected native CPU ASR group and drain progress concurrently.
#[cfg(feature = "asr")]
pub async fn prepare_readback(
    options: ReadbackModelOptions,
    downloads: &Downloads,
    progress: impl FnMut(Event),
) -> Result<std::rc::Rc<Verifier>, EngineError> {
    model_preparation::with_progress(
        |tx| talechime_backends::asr::prepare(&options, downloads, tx),
        progress,
    )
    .await
}

pub use talechime_backends::ResourcePlan;

/// Load a verified local pair without preparing or downloading resources.
/// SenseVoice performs the quick first pass. Qwen3-ASR reviews differences.
#[cfg(feature = "asr")]
pub async fn load_cached_readback(
    options: ReadbackModelOptions,
    downloads: &Downloads,
) -> anyhow::Result<Verifier> {
    let primary = talechime_backends::asr::load_sensevoice(downloads, options.threads).await?;
    let reviewer = talechime_backends::asr::load_qwen(downloads).await?;
    Ok(Verifier::new(primary, reviewer)?)
}
