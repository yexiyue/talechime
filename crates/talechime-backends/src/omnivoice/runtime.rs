use super::voice_store;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};
use talechime_core::backend::{AudioChunk, BackendError, Pcm, SegmentRequest};
use talechime_omnivoice::{
    contracts::{
        GenerationRequest, I64Tensor2, ReferenceAudioInput, VoiceClonePrompt, WaveformInput,
    },
    pipeline::Pipeline,
    runtime::{DeviceSpec, RuntimeOptions},
};
use talechime_protocol::Device;
use tokio::sync::{mpsc, oneshot};

pub(super) struct Request {
    #[cfg(feature = "performance-tools")]
    pub(crate) perf: crate::performance::OwnerContext,

    text: String,
    single_unit: bool,
    voice: String,
    seed: u64,
    resolved: super::params::Resolved,
    /// Per-utterance instruct; the frontend validates its vocabulary.
    style: Option<String>,
    audio: mpsc::Sender<Result<AudioChunk, BackendError>>,
}
impl Request {
    pub(super) fn new(
        request: SegmentRequest<'_>,
        audio: mpsc::Sender<Result<AudioChunk, BackendError>>,
        single_unit: bool,
    ) -> Result<Self, BackendError> {
        Ok(Self {
            #[cfg(feature = "performance-tools")]
            perf: crate::performance::OwnerContext::capture(),
            text: request.text.into(),
            single_unit,
            voice: request.voice.into(),
            seed: request.seed,
            resolved: super::params::resolve(request.params)?,
            style: request
                .style
                .filter(|value| !value.trim().is_empty())
                .map(str::to_owned),
            audio,
        })
    }
}
pub(super) fn options_device(device: Device) -> Option<DeviceSpec> {
    match device {
        Device::Cpu => Some(DeviceSpec::Cpu),
        Device::Cuda => Some(DeviceSpec::Cuda(0)),
        Device::Metal => Some(DeviceSpec::Metal),
        #[cfg(feature = "omnivoice-rocm")]
        Device::Rocm => crate::devices::rocm::ordinal().ok().map(DeviceSpec::Rocm),
        #[cfg(feature = "omnivoice-vulkan")]
        Device::Vulkan => Some(DeviceSpec::Vulkan),
        _ => None,
    }
}
pub(super) fn run(
    directory: PathBuf,
    source: super::ModelFiles,
    execution: crate::devices::execution::Execution,
    mut jobs: mpsc::Receiver<Request>,
    ready: oneshot::Sender<Result<(), BackendError>>,
) {
    let pipeline = match execution.initialize(|| pipeline(source, execution.device, 42)) {
        Ok(model) => model,
        Err(error) => {
            let _ = ready.send(Err(BackendError::Initialize(error.to_string())));
            return;
        }
    };
    if ready.send(Ok(())).is_err() {
        return;
    }
    while let Some(request) = jobs.blocking_recv() {
        #[cfg(feature = "performance-tools")]
        let _owner_context = request.perf.enter();
        if request.audio.is_closed() {
            continue;
        }
        let audio = request.audio.clone();
        pipeline.set_cancellation_probe(Some(
            talechime_omnivoice::stage0_model::CancellationProbe(Arc::new(move || {
                audio.is_closed()
            })),
        ));
        if let Err(error) = pipeline.set_seed(request.seed)
            && !request.audio.is_closed()
        {
            let _ = crate::observation::send_audio(
                &request.audio,
                Err(BackendError::Synthesis(error.to_string())),
            );
            continue;
        }
        if let Err(error) = generate(&pipeline, &directory, &request)
            && !request.audio.is_closed()
        {
            let _ = crate::observation::send_audio(&request.audio, Err(error));
        }
    }
}

pub(super) fn pipeline(
    source: super::ModelFiles,
    device: Device,
    seed: u64,
) -> anyhow::Result<Pipeline> {
    let device =
        options_device(device).ok_or_else(|| anyhow::anyhow!("unsupported Omni device"))?;
    Ok(Pipeline::from_runtime_artifacts(
        RuntimeOptions::for_resolved_files()
            .with_device(device)
            .with_seed(seed),
        talechime_omnivoice::artifacts::RuntimeArtifacts::from_files(&source)?,
    )?)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct CachedPrompt {
    dims: (usize, usize),
    tokens: Vec<i64>,
    transcript: String,
    source_transcript: String,
    rms: Option<f32>,
}

fn prompt_path(path: &Path, transcript: &str) -> anyhow::Result<PathBuf> {
    let digest = crate::reference::prompt_digest(path, transcript)?;
    Ok(path.join(format!("prompt-v2-{digest}.json")))
}

fn prompt(pipeline: &Pipeline, directory: &Path, voice: &str) -> anyhow::Result<VoiceClonePrompt> {
    cached_prompt(directory, voice, |wav, transcript| {
        let samples = crate::reference::load(wav, 24000)?;
        Ok(pipeline.create_voice_clone_prompt_from_audio(
            &ReferenceAudioInput::Waveform(WaveformInput::mono(samples, 24000)),
            Some(transcript),
            true,
            None,
        )?)
    })
}

fn cached_prompt(
    directory: &Path,
    voice: &str,
    encode: impl FnOnce(&Path, &str) -> anyhow::Result<VoiceClonePrompt>,
) -> anyhow::Result<VoiceClonePrompt> {
    let store = voice_store(directory)?;
    let record = store.load(voice)?;
    let path = store.path(voice)?;
    let cache = prompt_path(&path, &record.transcript)?;
    if cache.exists() {
        let cached: CachedPrompt = serde_json::from_reader(std::fs::File::open(&cache)?)?;
        anyhow::ensure!(
            cached.dims.0 == 8
                && (1..=750).contains(&cached.dims.1)
                && cached.source_transcript == record.transcript
                && cached.transcript
                    == talechime_omnivoice::frontend::add_punctuation(&record.transcript)
                && cached.tokens.iter().all(|v| (0..1024).contains(v))
                && cached.rms.is_none_or(|r| r.is_finite() && r > 0.0),
            "invalid Omni reference cache; re-import {voice}"
        );
        return Ok(VoiceClonePrompt {
            ref_audio_tokens: I64Tensor2::new(cached.dims, cached.tokens)?,
            ref_text: cached.transcript,
            ref_rms: cached.rms,
        });
    }
    let prompt = encode(&path.join("reference.wav"), &record.transcript)?;
    anyhow::ensure!(
        prompt_path(&path, &store.load(voice)?.transcript)? == cache,
        "OmniVoice reference changed during encoding"
    );
    let cached = CachedPrompt {
        dims: prompt.ref_audio_tokens.dims(),
        tokens: prompt.ref_audio_tokens.data.clone(),
        transcript: prompt.ref_text.clone(),
        source_transcript: record.transcript,
        rms: prompt.ref_rms,
    };
    let temporary = tempfile::NamedTempFile::new_in(&path)?;
    serde_json::to_writer(temporary.as_file(), &cached)?;
    temporary.persist(cache)?;
    Ok(prompt)
}

fn generate(pipeline: &Pipeline, directory: &Path, request: &Request) -> Result<(), BackendError> {
    let started = std::time::Instant::now();
    let observe = crate::native_probe::begin(pipeline.stage0().device());
    let mut input = GenerationRequest::new_text_only(&request.text)
        .with_generation_config(request.resolved.config.clone());
    if let Some(language) = &request.resolved.language {
        input = input.with_language(language.clone());
    }
    if let Some(speed) = request.resolved.speed {
        input.speeds = vec![Some(speed)];
    }
    if let Some(style) = &request.style {
        input = input.with_instruct(style);
    }
    if request.voice.starts_with("custom:") {
        input = input.with_voice_clone_prompt(
            prompt(pipeline, directory, &request.voice)
                .map_err(|e| BackendError::Unsupported(e.to_string()))?,
        );
    }
    if request.audio.is_closed() {
        return Ok(());
    }
    // generate_with_usage shares generate_inner(false) with generate. Never
    // bypass generate_unit's mandatory rejection of long-form chunking.
    let mut result = if request.single_unit {
        pipeline.generate_unit(&input)
    } else if let Some(report) = observe {
        pipeline.generate_with_usage(&input).map(|results| {
            if let [result] = results.as_slice() {
                report(crate::native_probe::Generation::Omni {
                    input_tokens: result.usage.input_tokens,
                    output_tokens: result.usage.output_tokens,
                });
            }
            results.into_iter().map(|result| result.audio).collect()
        })
    } else {
        pipeline.generate(&input)
    }
    .map_err(|e| BackendError::Synthesis(e.to_string()))?;
    if request.audio.is_closed() {
        return Ok(());
    }
    if result.len() != 1 {
        return Err(BackendError::Synthesis(
            "Omni returned an invalid audio batch".into(),
        ));
    }
    let audio = result.remove(0);
    let pcm = Pcm {
        samples: audio.samples,
        sample_rate: audio.sample_rate,
        channels: 1,
    };
    let audio_ms = pcm.duration_ms()?;
    if std::env::var("NOVEL_TTS_DIAGNOSTICS").is_ok_and(|v| v == "1") {
        eprintln!(
            "omnivoice generation_ms={} audio_ms={audio_ms}",
            started.elapsed().as_millis()
        );
    }
    if crate::observation::send_audio(&request.audio, Ok(AudioChunk::Pcm(pcm))).is_ok() {
        let _ = crate::observation::send_audio(&request.audio, Ok(AudioChunk::End));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use talechime_core::{
        backend::{Backend, SegmentationRequest},
        params::GenerationParams,
    };

    #[test]
    fn prompt_cache_tracks_wav_and_exact_transcript_under_one_id() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let directory = root.path();
        let voice = "custom:test";
        let store = voice_store(directory)?;
        let source = directory.join("sample.wav");
        fs::write(&source, [1])?;
        store.import(voice, "Test", &source, "你好", None)?;
        let path = store.path(voice)?;
        let legacy = path.join("prompt.json");
        fs::write(&legacy, "unbound")?;
        let wav = path.join("reference.wav");
        let encode = |wav: &Path, transcript: &str| -> anyhow::Result<VoiceClonePrompt> {
            Ok(VoiceClonePrompt {
                ref_audio_tokens: I64Tensor2::new((8, 1), vec![i64::from(fs::read(wav)?[0]); 8])?,
                ref_text: talechime_omnivoice::frontend::add_punctuation(transcript),
                ref_rms: Some(0.1),
            })
        };
        let first = cached_prompt(directory, voice, encode)?;
        let hit = cached_prompt(directory, voice, |_, _| panic!("expected a cache hit"))?;
        assert_eq!(hit, first);
        fs::write(&wav, [2])?;
        let second = cached_prompt(directory, voice, encode)?;
        assert_ne!(second.ref_audio_tokens, first.ref_audio_tokens);

        // Identical normalized text still needs a distinct key.
        let mut record = store.load(voice)?;
        record.transcript = "你好。".into();
        fs::write(path.join("voice.json"), serde_json::to_vec(&record)?)?;
        assert_eq!(cached_prompt(directory, voice, encode)?, second);
        assert!(prompt_path(&path, "你好。")?.exists());
        assert_ne!(prompt_path(&path, "你好")?, prompt_path(&path, "你好。")?);
        assert_eq!(fs::read_to_string(legacy)?, "unbound");

        fs::write(&wav, [3])?;
        let pending = prompt_path(&path, "你好。")?;
        assert!(
            cached_prompt(directory, voice, |wav, transcript| {
                let prompt = encode(wav, transcript)?;
                fs::write(wav, [4])?;
                Ok(prompt)
            })
            .is_err()
        );
        assert!(!pending.exists());
        fs::remove_file(wav)?;
        assert!(cached_prompt(directory, voice, encode).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn planned_units_keep_the_whole_text_and_native_requests_still_segment()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let (requests, mut jobs) = mpsc::channel(1);
        let backend = super::super::OmniBackend {
            requests: Some(requests),
            thread: None,
            caps: super::super::capabilities(root.path())?.into(),
            directory: root.path().to_owned(),
            cache_identity: String::new(),
        };
        let source = root.path().join("sample.wav");
        std::fs::write(&source, [1])?;
        voice_store(root.path())?.import("custom:test", "Test", &source, "你好", None)?;
        backend.refresh_reference_voices()?;
        assert_eq!(backend.capabilities().default_voice, "narrator");
        let text = format!("  {}  ", "春风吹过。".repeat(16));
        let overflow = format!("{}！", text.trim());
        let params = GenerationParams::new();
        let request = |text| SegmentRequest {
            text,
            voice: "custom:test",
            style: Some("male"),
            seed: 13,
            params: &params,
        };
        assert!(backend.validate_unit("  ").is_err());
        backend.validate_unit(&text)?;
        assert!(backend.stream_unit(request(&overflow)).await.is_err());
        assert!(jobs.try_recv().is_err());
        let _audio = backend.stream_unit(request(&text)).await?;
        let job = jobs.try_recv()?;
        assert!(job.single_unit);
        assert_eq!(job.text, text);
        assert_eq!(job.seed, 13);
        assert_eq!(job.style.as_deref(), Some("male"));
        assert_eq!(job.voice, "custom:test");

        let first = backend
            .next_segment(SegmentationRequest {
                text: &text,
                voice: "custom:test",
                duration: &Default::default(),
            })
            .await?
            .unwrap();
        assert!(first.end < text.len());
        let _audio = backend.stream(request(&overflow)).await?;
        assert!(!jobs.try_recv()?.single_unit);
        Ok(())
    }
}
