//! Model ownership, generation and recovery are confined to this thread.
use super::{available_devices, compiled_devices};
use std::path::PathBuf;
use talechime_core::backend::{AudioChunk, BackendError, Pcm};
use talechime_protocol::{Device, Event};
use talechime_qwen3_tts::{Language, Qwen3TTS, Speaker, SynthesisOptions};
use tokio::sync::{mpsc, oneshot};

pub(super) struct Request {
    #[cfg(feature = "performance-tools")]
    pub(crate) perf: crate::performance::OwnerContext,

    pub(super) text: String,
    pub(super) voice: String,
    pub(super) style: Option<String>,
    pub(super) options: SynthesisOptions,
    /// None selects the official automatic language prefix.
    pub(super) language: Option<Language>,
    /// None uses the device default (CUDA 20, otherwise 10).
    pub(super) chunk_frames: Option<usize>,
    pub(super) audio: mpsc::Sender<Result<AudioChunk, BackendError>>,
}

pub(super) fn run(
    directory: PathBuf,
    source: talechime_qwen3_tts::ModelFiles,
    variant: super::models::Model,
    execution: crate::devices::execution::Execution,
    recovery: Option<mpsc::Sender<Event>>,
    mut jobs: mpsc::Receiver<Request>,
    ready: oneshot::Sender<Result<(), BackendError>>,
) {
    let device = execution.device;
    let model = execution.initialize(|| load(&source, device));
    let mut model = match model {
        Ok(model) => model,
        Err(error) => {
            let _ = ready.send(Err(BackendError::Initialize(error.to_string())));
            return;
        }
    };
    if ready.send(Ok(())).is_err() {
        return;
    }
    let mut active_device = device;
    let mut prompts = std::collections::HashMap::new();
    while let Some(request) = jobs.blocking_recv() {
        #[cfg(feature = "performance-tools")]
        let _owner_context = request.perf.enter();
        if request.audio.is_closed() {
            continue;
        }
        if let Err(error) = generate(&model, &directory, variant, &mut prompts, &request) {
            let recover = !request.audio.is_closed()
                && recovery.is_some()
                && !matches!(active_device, Device::Cpu | Device::Rocm)
                && matches!(error, BackendError::Synthesis(_));
            let _ = crate::observation::send_audio(&request.audio, Err(error));
            if recover {
                match load(&source, Device::Cpu) {
                    Ok(cpu) => {
                        model = cpu;
                        prompts.clear();
                        active_device = Device::Cpu;
                        if let Some(progress) = &recovery {
                            let status = Event::DeviceStatus {
                                component: "tts".into(),
                                compiled: compiled_devices(),
                                available: available_devices(),
                                selected: Device::Cpu,
                                reason: Some("Qwen accelerator inference failed; CPU rebuilt for the next explicit playback; incomplete audio was not replayed".into()),
                            };
                            let _ = progress.blocking_send(status);
                        }
                    }
                    Err(_) => return,
                }
            }
        }
    }
}

pub(super) fn device(selected: Device) -> anyhow::Result<talechime_qwen3_tts::Device> {
    match selected {
        Device::Cpu => Ok(talechime_qwen3_tts::Device::Cpu),
        #[cfg(all(feature = "qwen-cuda", any(target_os = "windows", target_os = "linux")))]
        Device::Cuda => Ok(talechime_qwen3_tts::device::cuda(0)?),
        #[cfg(all(feature = "qwen-metal", target_os = "macos"))]
        Device::Metal => Ok(talechime_qwen3_tts::device::metal(0)?),
        #[cfg(feature = "qwen-rocm")]
        Device::Rocm => Ok(crate::devices::rocm::open()?),
        #[cfg(feature = "qwen-vulkan")]
        Device::Vulkan => talechime_qwen3_tts::device::vulkan(0),
        _ => anyhow::bail!("Qwen device {selected:?} is unavailable"),
    }
}

pub(super) fn load(
    source: &talechime_qwen3_tts::ModelFiles,
    selected: Device,
) -> anyhow::Result<Qwen3TTS> {
    Qwen3TTS::from_files(source, device(selected)?)
}

fn inference_error(error: anyhow::Error) -> BackendError {
    BackendError::Synthesis(error.to_string())
}
type Prompts = std::collections::HashMap<String, (PathBuf, talechime_qwen3_tts::VoiceClonePrompt)>;

// The parent already scopes the cache to backend/model/revision/voice.
// Never accept the old, unbound v2 file, even after an in-place replacement.
pub(super) fn prompt_path(path: &std::path::Path, transcript: &str) -> anyhow::Result<PathBuf> {
    let digest = crate::reference::prompt_digest(path, transcript)?;
    Ok(path.join(format!("prompt-rope-v3-{digest}.json")))
}

fn generate(
    model: &Qwen3TTS,
    directory: &std::path::Path,
    variant: super::models::Model,
    prompts: &mut Prompts,
    request: &Request,
) -> Result<(), BackendError> {
    let observe = crate::native_probe::begin(model.device());
    let language = request.language.unwrap_or(Language::Auto);
    let initialization = std::time::Instant::now();
    let mut options = request.options.clone();
    options.chunk_frames =
        request
            .chunk_frames
            .unwrap_or(if model.device().is_cuda() { 20 } else { 10 });
    let mut stream = if request.voice.starts_with("custom:") {
        let store = super::voice_store(directory, variant).map_err(inference_error)?;
        let voice = store.load(&request.voice).map_err(inference_error)?;
        let path = store.path(&request.voice).map_err(inference_error)?;
        let cache = prompt_path(&path, &voice.transcript).map_err(inference_error)?;
        if prompts
            .get(&request.voice)
            .is_none_or(|(key, _)| key != &cache)
        {
            let prompt = if cache.exists() {
                talechime_qwen3_tts::VoiceClonePrompt::load(&cache, model.device())
                    .map_err(inference_error)?
            } else {
                let reference = talechime_qwen3_tts::AudioBuffer::load(path.join("reference.wav"))
                    .map_err(inference_error)?;
                super::validate_reference(&reference).map_err(inference_error)?;
                let prompt = model
                    .create_voice_clone_prompt(&reference, Some(&voice.transcript))
                    .map_err(inference_error)?;
                if prompt_path(&path, &voice.transcript).map_err(inference_error)? != cache {
                    return Err(BackendError::Synthesis(
                        "Qwen reference changed during encoding".into(),
                    ));
                }
                let temp = tempfile::NamedTempFile::new_in(&path)
                    .map_err(|e| inference_error(e.into()))?;
                prompt.save(temp.path()).map_err(inference_error)?;
                temp.persist(&cache)
                    .map_err(|e| inference_error(e.into()))?;
                prompt
            };
            if prompt.ref_codes.is_none() || prompt.ref_text_ids.as_ref().is_none_or(Vec::is_empty)
            {
                return Err(BackendError::Synthesis(
                    "incomplete Qwen ICL reference".into(),
                ));
            }
            prompts.insert(request.voice.clone(), (cache, prompt));
        }
        model.synthesize_voice_clone_streaming(
            &request.text,
            &prompts[&request.voice].1,
            language,
            options,
        )
    } else if let Some(style) = &request.style {
        model.synthesize_styled_streaming(
            &request.text,
            style,
            request.voice.parse::<Speaker>().map_err(inference_error)?,
            language,
            options,
        )
    } else {
        model.synthesize_streaming(
            &request.text,
            request.voice.parse::<Speaker>().map_err(inference_error)?,
            language,
            options,
        )
    }
    .map_err(inference_error)?;
    let mut emitted = false;
    let diagnostics = std::env::var("NOVEL_TTS_DIAGNOSTICS").is_ok_and(|value| value == "1");
    if diagnostics {
        eprintln!(
            "qwen initialization_ms={}",
            initialization.elapsed().as_millis()
        );
    }
    let mut chunk_index = 0;
    while !request.audio.is_closed() {
        let generated = std::time::Instant::now();
        let Some(audio) = stream
            .next_chunk_with_cancel(|| request.audio.is_closed())
            .map_err(inference_error)?
        else {
            if request.audio.is_closed() {
                return Ok(());
            }
            let eos = stream.is_done();
            if let Some(report) = observe {
                report(crate::native_probe::Generation::Qwen {
                    frames_generated: stream.frames_generated(),
                    eos,
                });
            }
            validate_completion(eos, emitted)?;
            let _ = crate::observation::send_audio(&request.audio, Ok(AudioChunk::End));
            return Ok(());
        };
        let pcm = Pcm {
            samples: audio.samples,
            sample_rate: audio.sample_rate,
            channels: 1,
        };
        let duration_ms = pcm.duration_ms()?;
        let generation_ms = generated.elapsed().as_millis();
        chunk_index += 1;
        emitted = true;
        let waiting = std::time::Instant::now();
        let sent = crate::observation::send_audio(&request.audio, Ok(AudioChunk::Pcm(pcm)));
        if diagnostics {
            eprintln!(
                "qwen chunk={chunk_index} generation_ms={generation_ms} audio_ms={duration_ms} channel_wait_ms={} rtf={:.3}",
                waiting.elapsed().as_millis(),
                generation_ms as f64 / f64::from(duration_ms)
            );
        }
        if sent.is_err() {
            break;
        }
    }
    Ok(())
}
pub(super) fn validate_completion(eos: bool, emitted: bool) -> Result<(), BackendError> {
    if !eos {
        return Err(BackendError::Unsupported(
            "Qwen frame limit reached before end-of-speech; current segment is incomplete".into(),
        ));
    }
    if !emitted {
        return Err(BackendError::Unsupported("Qwen produced no audio".into()));
    }
    Ok(())
}

#[test]
fn prompt_identity_tracks_audio_and_exact_transcript() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let wav = root.join("reference.wav");
    assert!(prompt_path(root, "你好。").is_err());
    std::fs::write(&wav, b"first")?;
    let first = prompt_path(root, "你好。")?;
    assert_eq!(first, prompt_path(root, "你好。")?);
    assert_ne!(first, prompt_path(root, "你好！")?);
    std::fs::write(wav, b"other")?;
    assert_ne!(first, prompt_path(root, "你好。")?);
    Ok(())
}
