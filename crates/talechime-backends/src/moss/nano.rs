//! Candle Nano synthesis and reference encoding, isolated to this model revision.
use candle_core::{DType, Device as CandleDevice};
use sentencepiece_rs::SentencePieceProcessor;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};
use talechime_core::backend::{AudioChunk, Backend, BackendError, Pcm, Segmentation, Streaming};
use talechime_protocol::{Capabilities, Device, Event};
use tokio::sync::{mpsc, oneshot};
pub const REVISION: &str = "44502f80dbf9743528fa921cc544d662c685ebec";
pub(crate) const MANIFEST: &str = include_str!("nano/resources.json");
pub(crate) struct NanoFiles {
    config: PathBuf,
    weights: PathBuf,
    tokenizer: PathBuf,
    codec: CodecFiles,
}
struct CodecFiles {
    config: PathBuf,
    shards: Vec<PathBuf>,
}
impl CodecFiles {
    fn from_resolved(
        paths: &mut std::collections::BTreeMap<String, PathBuf>,
    ) -> anyhow::Result<Self> {
        let mut take = |name: &str| {
            paths
                .remove(name)
                .ok_or_else(|| anyhow::anyhow!("missing Nano resource {name}"))
        };
        Ok(Self {
            config: take("codec/config.json")?,
            shards: vec![take("codec/model-00001-of-00001.safetensors")?],
        })
    }
}
impl NanoFiles {
    pub(crate) fn from_resolved(
        mut paths: std::collections::BTreeMap<String, PathBuf>,
    ) -> anyhow::Result<Self> {
        let codec = CodecFiles::from_resolved(&mut paths)?;
        let mut take = |name: &str| {
            paths
                .remove(name)
                .ok_or_else(|| anyhow::anyhow!("missing Nano resource {name}"))
        };
        Ok(Self {
            config: take("tts/config.json")?,
            weights: take("tts/pytorch_model.bin")?,
            tokenizer: take("tts/tokenizer.model")?,
            codec,
        })
    }
}
pub(crate) fn data_directory(root: &Path) -> PathBuf {
    root.join("moss/nano-candle").join(REVISION)
}
pub fn capabilities(root: &Path) -> anyhow::Result<Capabilities> {
    let mut caps = super::nano_capabilities(&data_directory(root))?;
    caps.model = Some("nano-candle".into());
    caps.model_name = "MOSS Nano Candle".into();
    caps.compiled_devices = compiled_devices();
    Ok(caps)
}
pub fn compiled_devices() -> Vec<Device> {
    vec![
        Device::Cpu,
        #[cfg(all(feature = "moss-nano-candle-metal", target_os = "macos"))]
        Device::Metal,
        #[cfg(all(
            feature = "moss-nano-candle-cuda",
            any(target_os = "windows", target_os = "linux")
        ))]
        Device::Cuda,
    ]
}
fn device(device: Device) -> anyhow::Result<CandleDevice> {
    Ok(match device {
        Device::Cpu => CandleDevice::Cpu,
        #[cfg(all(feature = "moss-nano-candle-metal", target_os = "macos"))]
        Device::Metal => {
            anyhow::ensure!(
                crate::devices::metal::metal_is_available(),
                "Metal device unavailable"
            );
            CandleDevice::new_metal(0)?
        }
        #[cfg(all(
            feature = "moss-nano-candle-cuda",
            any(target_os = "windows", target_os = "linux")
        ))]
        Device::Cuda => CandleDevice::new_cuda(0)?,
        _ => anyhow::bail!("Nano Candle device is not compiled"),
    })
}
pub fn available_devices() -> Vec<Device> {
    compiled_devices()
        .into_iter()
        .filter(|d| device(*d).is_ok())
        .collect()
}
pub async fn prepare(
    downloads: &crate::downloads::Downloads,
    progress: mpsc::Sender<Event>,
) -> anyhow::Result<()> {
    crate::resources::prepare_cached(
        "moss/nano-candle",
        serde_json::from_str(MANIFEST)?,
        downloads,
        progress,
    )
    .await?;
    Ok(())
}
struct Request {
    #[cfg(feature = "performance-tools")]
    pub(crate) perf: crate::performance::OwnerContext,
    tokens: Vec<i32>,

    voice: String,
    seed: u64,
    audio: mpsc::Sender<Result<AudioChunk, BackendError>>,
}
pub struct NanoBackend {
    requests: Option<mpsc::Sender<Request>>,
    thread: Option<std::thread::JoinHandle<()>>,
    tokenizer: Option<Arc<SentencePieceProcessor>>,
    caps: Capabilities,
    root: PathBuf,
    cache_identity: String,
}
impl NanoBackend {
    pub async fn load_on(root: PathBuf, selected: Device) -> Result<Self, BackendError> {
        let downloads = crate::downloads::Downloads::new(&Default::default())
            .map_err(|error| BackendError::Initialize(error.to_string()))?;
        crate::registry::validate_model_data_root(
            &root,
            &data_directory(&root),
            downloads.cache_dir(),
        )
        .map_err(|error| BackendError::Initialize(error.to_string()))?;
        let reference_path = super::voices::VoiceStore::new(&data_directory(&root))
            .path("custom:storage-probe")
            .map_err(|error| BackendError::Initialize(error.to_string()))?;
        crate::registry::validate_model_data_root(&root, &reference_path, downloads.cache_dir())
            .map_err(|error| BackendError::Initialize(error.to_string()))?;
        let paths = crate::resources::resolve_manifest(MANIFEST, downloads)
            .await
            .map_err(|error| BackendError::Initialize(error.to_string()))?;
        let files = NanoFiles::from_resolved(paths)
            .map_err(|error| BackendError::Initialize(error.to_string()))?;
        Self::load_files_on(root, files, selected).await
    }
    pub(crate) async fn load_files_on(
        root: PathBuf,
        files: NanoFiles,
        selected: Device,
    ) -> Result<Self, BackendError> {
        let caps = capabilities(&root).map_err(|e| BackendError::Initialize(e.to_string()))?;
        let cache_identity = crate::cache_identity::identity(
            "moss-nano-candle",
            REVISION,
            selected,
            &data_directory(&root),
        );
        let voice_root = root.clone();
        let (requests, mut jobs) = mpsc::channel::<Request>(1);
        let (ready, loaded) = oneshot::channel();
        let thread = std::thread::Builder::new()
            .name("moss-nano-candle".into())
            .spawn(move || {
                let load = || -> anyhow::Result<_> {
                    let device = device(selected)?;
                    let model = talechime_moss_tts::nano::Nano::load_files(
                        &files.config,
                        &files.weights,
                        &device,
                    )?;
                    anyhow::ensure!(!ready.is_closed(), "Nano loading cancelled");
                    let codec = talechime_moss_tts::codec::AudioCodec::load_files(
                        &files.codec.config,
                        &files.codec.shards,
                        &device,
                        DType::F32,
                    )?;
                    let tokenizer = Arc::new(SentencePieceProcessor::open(&files.tokenizer)?);
                    Ok((model, codec, tokenizer))
                };
                let (mut model, mut codec, tokenizer) = match load() {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = ready.send(Err(BackendError::Initialize(e.to_string())));
                        return;
                    }
                };
                if ready.send(Ok(tokenizer)).is_err() {
                    return;
                }
                while let Some(job) = jobs.blocking_recv() {
                    #[cfg(feature = "performance-tools")]
                    let _owner_context = job.perf.enter();
                    if job.audio.is_closed() {
                        continue;
                    }
                    let result =
                        generate(&root, &mut model, &mut codec, &job, &|| jobs.is_closed());
                    if let Err(e) = result
                        && !job.audio.is_closed()
                        && !jobs.is_closed()
                    {
                        let _ = send_audio(
                            &job.audio,
                            Err(BackendError::Synthesis(e.to_string())),
                            &|| jobs.is_closed(),
                        );
                    }
                }
            })
            .map_err(|e| BackendError::Initialize(e.to_string()))?;
        // Acquire the owner before awaiting so cancellation always joins the thread.
        let backend = Self {
            requests: Some(requests),
            thread: Some(thread),
            tokenizer: None,
            caps,
            root: voice_root,
            cache_identity,
        };
        struct Loading {
            receiver: oneshot::Receiver<Result<Arc<SentencePieceProcessor>, BackendError>>,
            backend: Option<NanoBackend>,
        }
        impl Drop for Loading {
            fn drop(&mut self) {
                self.receiver.close();
                self.backend.take();
            }
        }
        let mut loading = Loading {
            receiver: loaded,
            backend: Some(backend),
        };
        let tokenizer = (&mut loading.receiver)
            .await
            .map_err(|_| BackendError::Initialize("Nano thread exited".into()))??;
        let mut backend = loading.backend.take().expect("loading owner");
        backend.tokenizer = Some(tokenizer);
        Ok(backend)
    }
    pub async fn stream_seeded(
        &self,
        text: &str,
        voice: &str,
        seed: u64,
    ) -> Result<talechime_core::backend::AudioStream, BackendError> {
        let text = super::text::normalize(text);
        if text.is_empty() || !self.capabilities().voices.iter().any(|v| v == voice) {
            return Err(BackendError::Unsupported(
                "empty text or unknown Nano voice".into(),
            ));
        }
        let tokens: Vec<i32> = self
            .tokenizer
            .as_ref()
            .expect("loaded tokenizer")
            .encode_to_ids(&text)
            .map_err(|e| BackendError::Synthesis(e.to_string()))?
            .into_iter()
            .map(|id| id as i32)
            .collect();
        if std::env::var("TALECHIME_TEXT_DIAGNOSTICS").is_ok_and(|value| value == "1") {
            eprintln!(
                "TALECHIME_TEXT_DIAGNOSTIC {}",
                serde_json::json!({"backend":"moss-nano","phase":"model_tokens","execution_text":text,"tokens":tokens})
            );
        }
        let (audio, stream) = mpsc::channel(1);
        self.requests
            .as_ref()
            .expect("live Nano owner")
            .send(Request {
                #[cfg(feature = "performance-tools")]
                perf: crate::performance::OwnerContext::capture(),
                tokens,

                voice: voice.into(),
                seed,
                audio,
            })
            .await
            .map_err(|_| BackendError::Synthesis("Nano thread exited".into()))?;
        Ok(stream)
    }
}
impl Drop for NanoBackend {
    fn drop(&mut self) {
        self.requests.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
impl Backend for NanoBackend {
    fn cache_identity(&self) -> Option<String> {
        Some(self.cache_identity.clone())
    }
    fn capabilities(&self) -> Capabilities {
        // Library references can be installed after this model was prepared.
        capabilities(&self.root).unwrap_or_else(|_| self.caps.clone())
    }
    fn stream<'a>(&'a self, request: talechime_core::backend::SegmentRequest<'a>) -> Streaming<'a> {
        Box::pin(async move {
            request.reject_unsupported(self.caps.style)?;
            self.stream_seeded(request.text, request.voice, request.seed)
                .await
        })
    }
    fn paragraph_end(&self, segment: &str, remaining: &str) -> bool {
        super::text::paragraph_end(segment, remaining)
    }
    fn validate_unit(&self, text: &str) -> Result<(), BackendError> {
        crate::validate_unit_chars(text, 68)?;
        if self
            .tokenizer
            .as_ref()
            .ok_or_else(|| BackendError::Initialize("missing Nano tokenizer".into()))?
            .encode_to_ids(&super::text::normalize(text))
            .map_err(|e| BackendError::Synthesis(e.to_string()))?
            .len()
            > 75
        {
            return Err(BackendError::Unsupported(
                "planned unit exceeds budget".into(),
            ));
        }
        Ok(())
    }

    fn next_segment<'a>(
        &'a self,
        request: talechime_core::backend::SegmentationRequest<'a>,
    ) -> Segmentation<'a> {
        Box::pin(async move {
            super::text::first_segment(
                request.text,
                self.tokenizer.as_ref().expect("loaded tokenizer"),
                request.duration,
            )
        })
    }
}
fn generate(
    root: &Path,
    model: &mut talechime_moss_tts::nano::Nano,
    codec: &mut talechime_moss_tts::codec::AudioCodec,
    job: &Request,
    owner_closed: &impl Fn() -> bool,
) -> anyhow::Result<()> {
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("assets/nano-prompt.json"))?;
    let cancelled = || job.audio.is_closed() || owner_closed();
    let codes =
        super::voices::VoiceStore::new(&data_directory(root)).codes(&job.voice, &manifest)?;
    let flat = super::prompt::rows(&manifest, &job.tokens, &codes)?;
    let rows: Vec<Vec<u32>> = flat
        .as_chunks::<17>()
        .0
        .iter()
        .map(|row| row.iter().map(|id| *id as u32).collect())
        .collect();
    codec.reset_decoder();
    let mut pending = Vec::new();
    let send = |codec: &mut talechime_moss_tts::codec::AudioCodec,
                pending: &mut Vec<Vec<u32>>|
     -> anyhow::Result<()> {
        let samples = codec.decode(pending, &cancelled)?;
        let pcm = Pcm {
            samples,
            sample_rate: codec.sample_rate,
            channels: codec.channels as u16,
        };
        pcm.duration_ms()?;
        send_audio(&job.audio, Ok(AudioChunk::Pcm(pcm)), &cancelled)?;
        pending.clear();
        Ok(())
    };
    let generate = |seed| {
        let mut generated = 0usize;
        model.generate(&rows, 375, seed, &cancelled, |frame| {
            generated += 1;
            pending.push(frame);
            if pending.len() == 3 {
                send(codec, &mut pending)?;
            }
            Ok(())
        })?;
        Ok(generated)
    };
    generate_nonempty(job.seed, generate)?;
    if !pending.is_empty() {
        send(codec, &mut pending)?;
    }
    send_audio(&job.audio, Ok(AudioChunk::End), &cancelled)?;
    Ok(())
}

/// Nano may sample EOS at its first step. Retry only that zero-frame result:
/// the decoder and consumer have received no new frames, so no PCM is replayed.
/// Seed derivation stays reproducible and distinct in Nano's 32-bit sampler.
fn generate_nonempty(
    seed: u64,
    mut generate: impl FnMut(u64) -> anyhow::Result<usize>,
) -> anyhow::Result<()> {
    for attempt in 0..3u32 {
        let attempt_seed = (seed as u32).wrapping_add(attempt.wrapping_mul(0x9e37_79b9));
        if generate(u64::from(attempt_seed))? > 0 {
            return Ok(());
        }
    }
    anyhow::bail!("Nano produced empty speech after 3 attempts")
}

#[cfg(test)]
mod empty_eos_tests {
    use super::*;
    #[test]
    fn empty_eos_retries_with_distinct_reproducible_seeds() {
        let mut seeds = Vec::new();
        generate_nonempty(u64::MAX, |seed| {
            seeds.push(seed);
            Ok(usize::from(seeds.len() == 2))
        })
        .unwrap();
        assert_eq!(seeds, [u64::from(u32::MAX), 0x9e37_79b8]);
    }

    #[test]
    fn empty_eos_has_a_fixed_attempt_limit() {
        let mut attempts = 0;
        let error = generate_nonempty(42, |_| {
            attempts += 1;
            Ok(0)
        })
        .unwrap_err();
        assert_eq!(attempts, 3);
        assert!(error.to_string().contains("empty speech after 3 attempts"));
    }

    #[test]
    fn successful_generation_and_other_errors_are_never_retried() {
        for fail in [false, true] {
            let mut attempts = 0;
            let result = generate_nonempty(42, |_| {
                attempts += 1;
                if fail {
                    anyhow::bail!("cancelled or failed after partial output");
                }
                Ok(1)
            });
            assert_eq!(attempts, 1);
            assert_eq!(result.is_err(), fail);
        }
    }
}

/// Keep bounded backpressure while allowing the owner to cancel a full queue.
fn send_audio(
    sender: &mpsc::Sender<Result<AudioChunk, BackendError>>,
    mut chunk: Result<AudioChunk, BackendError>,
    cancelled: &impl Fn() -> bool,
) -> anyhow::Result<()> {
    #[cfg(feature = "performance-tools")]
    let observation = crate::observation::SendObservation::new(&chunk);
    loop {
        anyhow::ensure!(!cancelled(), "Nano cancelled");
        match sender.try_send(chunk) {
            Ok(()) => {
                #[cfg(feature = "performance-tools")]
                observation.complete(true);
                return Ok(());
            }
            Err(mpsc::error::TrySendError::Closed(_)) => anyhow::bail!("Nano stream closed"),
            Err(mpsc::error::TrySendError::Full(value)) => {
                chunk = value;
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    }
}

/// Encode and publish one reference with the native CPU codec.
/// Missing codec resources are prepared on demand; synthesis weights are not downloaded.
pub async fn import_voice(
    root: PathBuf,
    downloads: &crate::downloads::Downloads,
    id: String,
    name: String,
    wav: PathBuf,
) -> anyhow::Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let reference_path = super::voices::VoiceStore::new(&data_directory(&root)).path(&id)?;
    crate::registry::validate_model_data_root(&root, &reference_path, downloads.cache_dir())?;
    // Reject unreadable/invalid audio before preparing any codec resources.
    let samples = super::audio::read_wav(&wav)?;
    let resources: Vec<crate::resources::Resource> =
        serde_json::from_str(include_str!("nano/resources.json"))?;
    let codec = resources
        .into_iter()
        .filter(|resource| resource.path.starts_with("codec/"))
        .collect();
    let (progress, receiver) = mpsc::channel(1);
    drop(receiver);
    let cached =
        crate::resources::prepare_cached("moss/nano-candle/reference", codec, downloads, progress)
            .await?;
    let mut paths = cached.into_iter().collect();
    let codec = CodecFiles::from_resolved(&mut paths)?;
    let cancelled = Arc::new(AtomicBool::new(false));
    let signal = cancelled.clone();
    let (reply, result) = oneshot::channel();
    let handle = std::thread::Builder::new()
        .name("moss-nano-voice-import".into())
        .spawn(move || {
            let encoded = (|| {
                let check = || signal.load(Ordering::Relaxed);
                anyhow::ensure!(!check(), "Nano voice import cancelled");
                let mut codec = talechime_moss_tts::codec::AudioCodec::load_files(
                    &codec.config,
                    &codec.shards,
                    &CandleDevice::Cpu,
                    DType::F32,
                )?;
                let codes = codec
                    .encode(&samples, 16, &check)?
                    .into_iter()
                    .map(|row| row.into_iter().map(|id| id as i32).collect())
                    .collect();
                anyhow::ensure!(!check(), "Nano voice import cancelled");
                super::voices::VoiceStore::new(&data_directory(&root)).save(id, name, codes)
            })();
            let _ = reply.send(encoded);
        })?;
    let _owner = ImportThread {
        cancelled,
        handle: Some(handle),
    };
    result
        .await
        .map_err(|_| anyhow::anyhow!("Nano voice import thread exited"))?
}

struct ImportThread {
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}
impl Drop for ImportThread {
    fn drop(&mut self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn prepared_capabilities_discover_references_installed_after_load() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let backend = super::NanoBackend {
            requests: None,
            thread: None,
            tokenizer: None,
            caps: super::capabilities(root.path())?,
            root: root.path().into(),
            cache_identity: "fixture".into(),
        };
        use talechime_core::backend::Backend;
        assert!(
            !backend
                .capabilities()
                .voices
                .contains(&"custom:later".to_owned())
        );
        super::super::voices::VoiceStore::new(&super::data_directory(root.path())).save(
            "custom:later".into(),
            "Later".into(),
            vec![vec![42; 16]; 3],
        )?;
        assert!(
            backend
                .capabilities()
                .voices
                .contains(&"custom:later".to_owned())
        );
        Ok(())
    }

    use super::*;
    #[tokio::test]
    async fn reference_import_rejects_data_root_in_hub_before_reading_audio() {
        let root = tempfile::tempdir().unwrap();
        let downloads = crate::downloads::Downloads::test(root.path());
        let error = import_voice(
            downloads.cache_dir().to_path_buf(),
            &downloads,
            "custom:test".into(),
            "Test".into(),
            root.path().join("missing.wav"),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("must not overlap"));
        assert!(!downloads.cache_dir().exists());
    }

    #[tokio::test(flavor = "current_thread")]
    #[ignore = "explicit complete local Nano resources and selected compiled device"]
    async fn real_cancel_full_queue_and_reuse_preserves_pcm() -> anyhow::Result<()> {
        tokio::task::LocalSet::new()
            .run_until(async {
                let root = PathBuf::from(
                    std::env::var_os("TALECHIME_NANO_LIFECYCLE_ROOT")
                        .ok_or_else(|| anyhow::anyhow!("TALECHIME_NANO_LIFECYCLE_ROOT required"))?,
                );
                let device = match std::env::var("TALECHIME_NANO_LIFECYCLE_DEVICE").as_deref() {
                    Ok("metal") => Device::Metal,
                    Ok("cuda") => Device::Cuda,
                    Ok("cpu") | Err(_) => Device::Cpu,
                    _ => anyhow::bail!("invalid Nano lifecycle device"),
                };
                let backend = NanoBackend::load_on(root, device).await?;
                let text = "你好，欢迎使用叙铃。";
                async fn collect(backend: &NanoBackend, text: &str) -> anyhow::Result<Vec<u32>> {
                    let mut stream = backend.stream_seeded(text, "Weiguo", 42).await?;
                    let mut bits = Vec::new();
                    let mut ended = false;
                    while let Some(chunk) = stream.recv().await {
                        match chunk? {
                            AudioChunk::Pcm(pcm) => {
                                anyhow::ensure!(pcm.sample_rate == 48000 && pcm.channels == 2);
                                anyhow::ensure!(pcm.samples.iter().all(|s| s.is_finite()));
                                bits.extend(pcm.samples.into_iter().map(f32::to_bits));
                            }
                            AudioChunk::End => {
                                ended = true;
                                break;
                            }
                        }
                    }
                    anyhow::ensure!(ended && !bits.is_empty(), "incomplete Nano request");
                    Ok(bits)
                }
                let seconds = if device == Device::Cpu { 300 } else { 60 };
                tokio::time::timeout(std::time::Duration::from_secs(seconds), async {
                    let expected = collect(&backend, text).await?;
                    // Drop before consuming any PCM, then verify the same owner recovers.
                    drop(backend.stream_seeded(text, "Weiguo", 42).await?);
                    assert_eq!(collect(&backend, text).await?, expected);
                    let mut stream = backend.stream_seeded(text, "Weiguo", 42).await?;
                    assert_eq!(stream.max_capacity(), 1);
                    assert!(matches!(stream.recv().await, Some(Ok(AudioChunk::Pcm(_)))));
                    // Observe a genuinely full bounded PCM queue before cancellation.
                    tokio::time::timeout(std::time::Duration::from_secs(10), async {
                        while stream.len() != 1 {
                            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
                        }
                    })
                    .await?;
                    drop(stream);
                    assert_eq!(collect(&backend, text).await?, expected);
                    assert!(backend.stream_seeded(text, "missing-voice", 42).await.is_err());
                    assert_eq!(collect(&backend, text).await?, expected);
                    eprintln!("Nano {device:?} owner reused after unconsumed/full-queue cancellation and rejected voice; {} PCM samples identical", expected.len());
                    Ok::<_, anyhow::Error>(())
                })
                .await??;
                Ok(())
            })
            .await
    }

    #[tokio::test]
    async fn real_first_step_eos_recovers_without_skipping_text() -> anyhow::Result<()> {
        let Some(root) = std::env::var_os("TALECHIME_NANO_EMPTY_ROOT") else {
            return Ok(());
        };
        let root = PathBuf::from(root);
        let downloads = crate::downloads::Downloads::new(&Default::default())?;
        let paths = crate::resources::resolve_manifest(MANIFEST, downloads).await?;
        let files = NanoFiles::from_resolved(paths)?;
        let device = CandleDevice::Cpu;
        let mut model =
            talechime_moss_tts::nano::Nano::load_files(&files.config, &files.weights, &device)?;
        let mut codec = talechime_moss_tts::codec::AudioCodec::load_files(
            &files.codec.config,
            &files.codec.shards,
            &device,
            DType::F32,
        )?;
        let tokenizer = SentencePieceProcessor::open(&files.tokenizer)?;
        let tokens: Vec<i32> = tokenizer
            .encode_to_ids(&super::super::text::normalize("陆鸣喃喃。"))?
            .into_iter()
            .map(|id| id as i32)
            .collect();
        let manifest: serde_json::Value =
            serde_json::from_str(include_str!("assets/nano-prompt.json"))?;
        let codes = super::super::voices::VoiceStore::new(&data_directory(&root))
            .codes("Yuewen", &manifest)?;
        let flat = super::super::prompt::rows(&manifest, &tokens, &codes)?;
        let rows: Vec<Vec<u32>> = flat
            .as_chunks::<17>()
            .0
            .iter()
            .map(|row| row.iter().map(|id| *id as u32).collect())
            .collect();
        // This LCG seed's first draw is 1 - 2^-24: it selects EOS for
        // this real prompt, reproducing the original zero-frame failure.
        let seed = 653_637_408;
        let mut frames = 0;
        model.generate(&rows, 375, seed, &|| false, |_| {
            frames += 1;
            Ok(())
        })?;
        assert_eq!(frames, 0, "probe must first reproduce empty EOS");
        let (audio, mut stream) = mpsc::channel::<Result<AudioChunk, BackendError>>(1);
        let consumer = std::thread::spawn(move || {
            let mut samples = 0;
            let mut ended = false;
            while let Some(chunk) = stream.blocking_recv() {
                match chunk.unwrap() {
                    AudioChunk::Pcm(pcm) => samples += pcm.samples.len(),
                    AudioChunk::End => {
                        ended = true;
                        break;
                    }
                }
            }
            (samples, ended)
        });
        let job = Request {
            #[cfg(feature = "performance-tools")]
            perf: crate::performance::OwnerContext::capture(),
            tokens,

            voice: "Yuewen".into(),
            seed,
            audio,
        };
        let result = generate(&root, &mut model, &mut codec, &job, &|| false);
        drop(job);
        let (samples, ended) = consumer.join().unwrap();
        result?;
        eprintln!("Nano first-step EOS: zero initial frames; recovered {samples} PCM samples");
        assert!(samples > 0 && ended);
        Ok(())
    }

    #[test]
    fn cancellation_releases_a_full_pcm_queue() {
        let (sender, _receiver) = mpsc::channel(1);
        sender.try_send(Ok(AudioChunk::End)).unwrap();
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let signal = cancelled.clone();
        let thread = std::thread::spawn(move || {
            send_audio(&sender, Ok(AudioChunk::End), &|| {
                signal.load(std::sync::atomic::Ordering::Relaxed)
            })
        });
        cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(thread.join().unwrap().is_err());
    }
    #[test]
    fn catalog_uses_only_candle_voices_and_defaults_to_candle() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let registry = crate::Registry::new(Some(root.path().into()))?;
        let candle = registry.capabilities_for("moss", None)?;
        assert_eq!(candle.model.as_deref(), Some("nano-candle"));
        assert_eq!(candle.default_voice, "Weiguo");
        assert!(candle.compiled_devices.contains(&Device::Cpu));
        assert!(!root.path().join("moss").exists());
        super::super::voices::VoiceStore::new(&data_directory(root.path())).save(
            "custom:shared".into(),
            "shared".into(),
            vec![vec![42; 16]; 3],
        )?;
        assert!(
            registry
                .capabilities_for("moss", Some("nano-candle"))?
                .voices
                .iter()
                .any(|id| id == "custom:shared")
        );
        Ok(())
    }
}
