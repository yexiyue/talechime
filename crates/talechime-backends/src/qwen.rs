//! Candle adapter; model tensors remain on a dedicated inference thread.
#[cfg(all(test, feature = "qwen-cuda"))]
mod cuda_tests;
pub mod design;
pub mod models;
pub mod params;
pub mod resources;
mod runtime;
mod text;
use runtime::Request;

use std::path::PathBuf;
use talechime_core::backend::{Backend, BackendError, Segmentation, Streaming};
use talechime_protocol::{Capabilities, Device};
use tokio::sync::{mpsc, oneshot};

const VOICES: [&str; 9] = [
    "uncle_fu", "serena", "vivian", "ryan", "aiden", "ono_anna", "sohee", "eric", "dylan",
];
const MAX_FRAMES: usize = 375;

pub fn capabilities() -> Capabilities {
    Capabilities {
        model: Some(models::Model::Custom06.id().into()),
        model_name: models::Model::Custom06.name().into(),
        backend: "qwen".into(),
        voices: VOICES.iter().map(|voice| (*voice).into()).collect(),
        default_voice: "uncle_fu".into(),
        voice_names: VOICES
            .iter()
            .zip([
                "福叔（中文男声）",
                "Serena（中文女声）",
                "Vivian（中文女声）",
                "Ryan（英文男声）",
                "Aiden（英文男声）",
                "Anna（日语女声）",
                "Sohee（韩语女声）",
                "Eric（四川话男声）",
                "Dylan（北京话男声）",
            ])
            .map(|(id, name)| ((*id).into(), name.into()))
            .collect(),
        native_streaming: true,
        cloning: false,
        style: false,
        style_spec: None,
        compiled_devices: Vec::new(),
        pronunciation: false,

        parameters: params::catalog(),
    }
}
pub fn model_capabilities(model: models::Model) -> Capabilities {
    let mut caps = capabilities();
    caps.model = Some(model.id().into());
    caps.model_name = model.name().into();
    caps.style = model == models::Model::Custom17;
    caps.style_spec = (model == models::Model::Custom17).then(custom_voice_style_spec);
    if model.is_base() {
        caps.voices.clear();
        caps.voice_names.clear();
        caps.default_voice.clear();
        caps.cloning = true;
    }
    caps
}

fn custom_voice_style_spec() -> talechime_protocol::StyleSpec {
    use talechime_protocol::{StyleOption, StyleSpec};
    StyleSpec::FreeText {
        max_chars: 200,
        forbidden_substrings: vec![],
        recommended_max_chars: None,
        placeholder_zh: "自然语言描述情绪、语速或场景，例如：用温柔、平静的语气讲述。".into(),
        placeholder_en: "Describe emotion, pacing, or delivery, e.g. Speak in a warm, calm tone."
            .into(),
        presets: vec![
            StyleOption::new("用温柔、平静的语气讲述。", "温柔平静", "Warm & calm"),
            StyleOption::new("用轻快、愉悦的语气讲述。", "轻快愉悦", "Cheerful"),
            StyleOption::new("用略带伤感的语气讲述。", "略带伤感", "Slightly sad"),
            StyleOption::new("语气带些怒意，保持克制。", "克制怒意", "Restrained anger"),
            StyleOption::new("用略显紧张、低沉的语气讲述。", "紧张低沉", "Tense & low"),
            StyleOption::new("语气中带一点惊讶。", "略带惊讶", "Surprised"),
        ],
    }
}
pub fn voice_store(
    directory: &std::path::Path,
    model: models::Model,
) -> anyhow::Result<talechime_core::voices::VoiceStore> {
    talechime_core::voices::VoiceStore::new(directory, "qwen", model.id(), model.revision())
}
pub fn validate_reference(audio: &talechime_qwen3_tts::AudioBuffer) -> anyhow::Result<()> {
    anyhow::ensure!(
        audio.sample_rate >= 8000
            && audio.sample_rate <= 192000
            && !audio.samples.is_empty()
            && audio.samples.iter().all(|value| value.is_finite()),
        "invalid WAV reference: use finite mono audio at 8..192 kHz"
    );
    let seconds = audio.samples.len() as f64 / audio.sample_rate as f64;
    anyhow::ensure!(
        (1.0..=15.0).contains(&seconds),
        "Qwen reference duration must be 1..15 seconds"
    );
    anyhow::ensure!(
        audio.samples.iter().any(|value| value.abs() > 0.001),
        "reference WAV contains only silence"
    );
    Ok(())
}
pub fn validate_wav(path: &std::path::Path) -> anyhow::Result<()> {
    validate_reference(&talechime_qwen3_tts::AudioBuffer::load(path)?)
}
pub fn capabilities_at(
    directory: &std::path::Path,
    model: models::Model,
) -> anyhow::Result<Capabilities> {
    let mut caps = model_capabilities(model);
    if model.is_base() {
        for voice in voice_store(directory, model)?.list()? {
            caps.voice_names.insert(voice.id.clone(), voice.name);
            caps.voices.push(voice.id);
        }
        // Base has no built-in speaker. Installed clones are never implicit defaults.
    }
    Ok(caps)
}

pub fn compiled_devices() -> Vec<Device> {
    vec![
        Device::Cpu,
        #[cfg(all(feature = "qwen-cuda", any(target_os = "windows", target_os = "linux")))]
        Device::Cuda,
        #[cfg(all(feature = "qwen-metal", target_os = "macos"))]
        Device::Metal,
        #[cfg(feature = "qwen-rocm")]
        Device::Rocm,
        #[cfg(feature = "qwen-vulkan")]
        Device::Vulkan,
    ]
}
pub fn available_devices() -> Vec<Device> {
    compiled_devices()
        .into_iter()
        .filter(crate::devices::probe_allowed)
        .filter(|device| {
            (*device != Device::Metal || crate::devices::metal::metal_is_available())
                && runtime::device(*device).is_ok()
        })
        .collect()
}

pub struct QwenBackend {
    requests: Option<mpsc::Sender<Request>>,
    thread: Option<std::thread::JoinHandle<()>>,
    model: models::Model,
    directory: PathBuf,
    cache_identity: Option<String>,
}
impl QwenBackend {
    /// Load fixed cached resources without downloading. The root owns writable voice data.
    pub async fn load_on(
        root: PathBuf,
        model: models::Model,
        device: Device,
    ) -> Result<Self, BackendError> {
        let downloads =
            crate::downloads::Downloads::new(&crate::downloads::DownloadConfig::default())
                .map_err(|error| BackendError::Initialize(error.to_string()))?;
        crate::registry::validate_model_data_root(
            &root,
            &model.directory(&root),
            downloads.cache_dir(),
        )
        .map_err(|error| BackendError::Initialize(error.to_string()))?;
        let reference_path = (|| -> anyhow::Result<_> {
            voice_store(&model.directory(&root), model)?.path("custom:storage-probe")
        })()
        .map_err(|error| BackendError::Initialize(error.to_string()))?;
        crate::registry::validate_model_data_root(&root, &reference_path, downloads.cache_dir())
            .map_err(|error| BackendError::Initialize(error.to_string()))?;
        let paths = crate::resources::resolve_manifest(model.manifest(), downloads)
            .await
            .map_err(|error| BackendError::Initialize(error.to_string()))?;
        let files = models::Model::resolved_files(paths)
            .map_err(|error| BackendError::Initialize(error.to_string()))?;
        Self::load_source(model.directory(&root), model, files, device, None).await
    }
    pub(crate) async fn load_source(
        directory: PathBuf,
        model: models::Model,
        source: talechime_qwen3_tts::ModelFiles,
        device: Device,
        recovery: Option<mpsc::Sender<talechime_protocol::Event>>,
    ) -> Result<Self, BackendError> {
        let detected = models::Model::detect_file(&source.config)
            .map_err(|e| BackendError::Initialize(e.to_string()))?;
        if detected != model {
            return Err(BackendError::Initialize(
                "Qwen model metadata does not match selection".into(),
            ));
        }
        if !matches!(
            model,
            models::Model::Custom06
                | models::Model::Custom17
                | models::Model::Base06
                | models::Model::Base17
        ) {
            return Err(BackendError::Unsupported(
                "this Qwen variant requires voice creation support".into(),
            ));
        }
        if !available_devices().contains(&device) {
            return Err(BackendError::Initialize(format!(
                "Qwen device {device:?} is unavailable"
            )));
        }
        // Recovery may replace the execution device; only fixed paths can reuse audio.
        let execution = crate::devices::execution::Execution::capture(device)?;
        let cache_identity = (recovery.is_none() || device == Device::Cpu).then(|| {
            execution.cache_identity(crate::cache_identity::identity(
                "qwen-candle",
                model.revision(),
                device,
                &directory,
            ))
        });
        let (requests, jobs) = mpsc::channel::<Request>(1);
        let (ready, loaded) = oneshot::channel();
        let model_directory = directory.clone();
        let thread = std::thread::Builder::new()
            .name("qwen-inference".into())
            .spawn(move || {
                runtime::run(directory, source, model, execution, recovery, jobs, ready);
            })
            .map_err(|error| BackendError::Initialize(error.to_string()))?;
        // Own the thread before awaiting initialization: cancellation must join it.
        let backend = Self {
            requests: Some(requests),
            thread: Some(thread),
            model,
            directory: model_directory,
            cache_identity,
        };
        loaded
            .await
            .map_err(|_| BackendError::Initialize("Qwen inference thread exited".into()))??;
        Ok(backend)
    }
}

impl Backend for QwenBackend {
    fn cache_identity(&self) -> Option<String> {
        self.cache_identity.clone()
    }
    fn capabilities(&self) -> Capabilities {
        // A corrupt voice record is reported by catalog/stream validation; do not invent a voice.
        capabilities_at(&self.directory, self.model)
            .unwrap_or_else(|_| model_capabilities(self.model))
    }
    fn stream<'a>(&'a self, request: talechime_core::backend::SegmentRequest<'a>) -> Streaming<'a> {
        Box::pin(async move {
            let (text, voice, style) = (request.text, request.voice, request.style);
            if style.is_some_and(|v| !v.trim().is_empty())
                && (self.model != models::Model::Custom17
                    || style.is_some_and(|v| v.chars().count() > 200))
            {
                return Err(BackendError::Unsupported(
                    "style requires Qwen 1.7B CustomVoice, up to 200 characters".into(),
                ));
            }
            let valid = if self.model.is_base() {
                voice_store(&self.directory, self.model)
                    .and_then(|store| store.load(voice))
                    .is_ok()
            } else {
                VOICES.contains(&voice)
            };
            if !valid {
                return Err(BackendError::Unsupported(format!(
                    "unknown Qwen voice {voice}"
                )));
            }
            let text = text::normalize(text);
            if text.is_empty() {
                return Err(BackendError::Unsupported(
                    "empty Qwen synthesis text".into(),
                ));
            }
            let resolved = params::resolve(request.params, request.seed)?;
            let (audio, receiver) = mpsc::channel(1);
            self.requests
                .as_ref()
                .expect("inference thread exists while the backend is alive")
                .send(Request {
                    #[cfg(feature = "performance-tools")]
                    perf: crate::performance::OwnerContext::capture(),
                    text,
                    voice: voice.into(),

                    style: style.filter(|v| !v.trim().is_empty()).map(str::to_owned),
                    options: resolved.options,
                    language: resolved.language,
                    chunk_frames: resolved.chunk_frames,
                    audio,
                })
                .await
                .map_err(|_| BackendError::Synthesis("Qwen inference thread exited".into()))?;
            Ok(receiver)
        })
    }
    fn validate_unit(&self, text: &str) -> Result<(), BackendError> {
        crate::validate_unit_chars(text, 100)
    }

    fn next_segment<'a>(
        &'a self,
        request: talechime_core::backend::SegmentationRequest<'a>,
    ) -> Segmentation<'a> {
        Box::pin(async move { Ok(text::segments(request.text).into_iter().next()) })
    }
    fn paragraph_end(&self, segment: &str, remaining: &str) -> bool {
        remaining.trim().is_empty()
            || talechime_core::text::is_heading_line(segment.trim())
            || remaining.starts_with('\n') && segment.ends_with('\n')
    }
}
impl Drop for QwenBackend {
    fn drop(&mut self) {
        // Session teardown drops the audio receiver first, releasing bounded sends.
        self.requests.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runtime::validate_completion;
    use talechime_core::backend::AudioChunk;
    use talechime_qwen3_tts::Speaker;

    #[tokio::test]
    async fn resolved_model_rejects_wrong_variant_before_loading_weights() {
        let root = tempfile::tempdir().unwrap();
        let config = root.path().join("config");
        std::fs::write(
            &config,
            br#"{"tts_model_size":"0b6","tts_model_type":"custom_voice"}"#,
        )
        .unwrap();
        let missing = root.path().join("not-loaded");
        let files = talechime_qwen3_tts::ModelFiles {
            config,
            weights: missing.clone(),
            speech_weights: missing.clone(),
            vocab: missing.clone(),
            merges: missing.clone(),
            tokenizer_config: missing,
        };
        let result = QwenBackend::load_source(
            root.path().join("data"),
            models::Model::Base06,
            files,
            Device::Cpu,
            None,
        )
        .await;
        assert!(
            matches!(result, Err(BackendError::Initialize(message)) if message.contains("does not match"))
        );
        assert!(!root.path().join("data").exists());
    }

    #[tokio::test(flavor = "current_thread")]
    #[ignore = "requires fixed Qwen Base Hub cache and public reference WAV"]
    async fn real_base_auto_language_generates_with_isolated_reference() -> anyhow::Result<()> {
        use talechime_core::{backend::SegmentRequest, params::GenerationParams};
        let cache = PathBuf::from(std::env::var("TALECHIME_QWEN_AUTO_HUB")?);
        let wav = PathBuf::from(std::env::var("TALECHIME_QWEN_AUTO_WAV")?);
        let root = tempfile::tempdir()?;
        let directory = models::Model::Base06.directory(root.path());
        let store = voice_store(&directory, models::Model::Base06)?;
        store.import(
            "custom:auto",
            "Public test",
            &wav,
            "Hello, welcome to our story today.",
            None,
        )?;
        let downloads = crate::downloads::Downloads::new(&crate::downloads::DownloadConfig {
            cache_dir: cache,
            endpoint: Some("http://127.0.0.1:9".into()),
            token: None,
        })?;
        let paths =
            crate::resources::resolve_manifest(models::Model::Base06.manifest(), downloads).await?;
        let files = models::Model::resolved_files(paths)?;
        let backend =
            QwenBackend::load_source(directory, models::Model::Base06, files, Device::Cpu, None)
                .await?;
        let params = GenerationParams::new();
        let text =
            std::env::var("TALECHIME_QWEN_AUTO_TEXT").unwrap_or_else(|_| "Hello, welcome.".into());
        let mut stream = backend
            .stream(SegmentRequest {
                text: &text,
                voice: "custom:auto",
                style: None,
                seed: 42,
                params: &params,
            })
            .await?;
        let mut samples = Vec::new();
        let mut format = None;
        let mut ended = false;
        while let Some(chunk) = stream.recv().await {
            match chunk? {
                AudioChunk::Pcm(pcm) => {
                    let current = (pcm.sample_rate, pcm.channels);
                    anyhow::ensure!(format.is_none_or(|previous| previous == current));
                    format = Some(current);
                    samples.extend(pcm.samples);
                }
                AudioChunk::End => ended = true,
            }
        }
        assert!(ended && !samples.is_empty());
        assert!(samples.iter().all(|sample| sample.is_finite()));
        assert!(samples.iter().any(|sample| sample.abs() > 0.001));
        if let Some(output) = std::env::var_os("TALECHIME_QWEN_AUTO_OUTPUT") {
            let (sample_rate, channels) = format.ok_or_else(|| anyhow::anyhow!("no PCM format"))?;
            let mut writer = hound::WavWriter::new(
                std::fs::File::create_new(output)?,
                hound::WavSpec {
                    channels,
                    sample_rate,
                    bits_per_sample: 32,
                    sample_format: hound::SampleFormat::Float,
                },
            )?;
            for sample in samples {
                writer.write_sample(sample)?;
            }
            writer.finalize()?;
        }
        Ok(())
    }
    #[test]
    fn base_cloning_uses_imported_fixed_references() {
        for model in [
            models::Model::Custom06,
            models::Model::Custom17,
            models::Model::Design17,
        ] {
            assert!(!model_capabilities(model).cloning);
        }
        let temp = tempfile::tempdir().unwrap();
        let reference = temp.path().join("test.wav");
        std::fs::write(&reference, b"placeholder").unwrap();
        for model in [models::Model::Base06, models::Model::Base17] {
            let directory = model.directory(temp.path());
            let caps = capabilities_at(&directory, model).unwrap();
            assert!(caps.cloning && caps.voices.is_empty());
            voice_store(&directory, model)
                .unwrap()
                .import("custom:test", "Test", &reference, "准确参考转写", None)
                .unwrap();
            let installed = capabilities_at(&directory, model).unwrap();
            assert_eq!(installed.voices, ["custom:test"]);
            assert!(installed.default_voice.is_empty());
        }
        assert_eq!(models::Model::parse(None).unwrap(), models::Model::Custom06);
    }
    #[test]
    fn voices_and_devices_match_adapter() {
        let caps = capabilities();
        assert!(caps.voices.contains(&caps.default_voice));
        for voice in caps.voices {
            assert!(voice.parse::<Speaker>().is_ok());
        }
        assert!(available_devices().contains(&Device::Cpu));
        assert!(!compiled_devices().contains(&Device::Coreml));
        assert_eq!(
            compiled_devices().contains(&Device::Cuda),
            cfg!(all(
                feature = "qwen-cuda",
                any(target_os = "windows", target_os = "linux")
            ))
        );
    }
    #[test]
    fn only_eos_with_pcm_completes_segment() {
        assert!(validate_completion(true, true).is_ok());
        assert!(validate_completion(false, true).is_err());
        assert!(validate_completion(true, false).is_err());
    }
    fn request<'a>(
        params: &'a talechime_core::params::GenerationParams,
        text: &'a str,
        voice: &'a str,
    ) -> talechime_core::backend::SegmentRequest<'a> {
        talechime_core::backend::SegmentRequest {
            text,
            voice,
            style: None,

            seed: 42,
            params,
        }
    }
    #[tokio::test]
    async fn real_model_streams_and_releases_cancelled_request() {
        let Some(cache) = std::env::var_os("TALECHIME_QWEN_HUB") else {
            return;
        };
        let root = tempfile::tempdir().unwrap();
        let downloads = crate::downloads::Downloads::new(&crate::downloads::DownloadConfig {
            cache_dir: cache.into(),
            endpoint: Some("http://127.0.0.1:9".into()),
            token: None,
        })
        .unwrap();
        let paths =
            crate::resources::resolve_manifest(models::Model::Custom06.manifest(), downloads)
                .await
                .unwrap();
        let files = models::Model::resolved_files(paths).unwrap();
        let backend = QwenBackend::load_source(
            models::Model::Custom06.directory(root.path()),
            models::Model::Custom06,
            files,
            Device::Cpu,
            None,
        )
        .await
        .unwrap();
        let params = talechime_core::params::GenerationParams::new();
        assert!(
            backend
                .stream(request(&params, "hello", "invalid"))
                .await
                .is_err()
        );
        let params = talechime_core::params::GenerationParams::new();
        let mut stream = backend
            .stream(request(&params, "你好。", "uncle_fu"))
            .await
            .unwrap();
        let pcm = match stream.recv().await.unwrap().unwrap() {
            AudioChunk::Pcm(pcm) => pcm,
            _ => panic!("missing PCM"),
        };
        assert_eq!(pcm.sample_rate, 24000);
        pcm.duration_ms().unwrap();
        drop(stream);
        let params = talechime_core::params::GenerationParams::new();
        let mut stream = backend
            .stream(request(&params, "谢谢。", "uncle_fu"))
            .await
            .unwrap();
        let mut samples = 0;
        while let Some(chunk) = stream.recv().await {
            match chunk.unwrap() {
                AudioChunk::Pcm(pcm) => samples += pcm.samples.len(),
                AudioChunk::End => {
                    assert!(samples > 0);
                    return;
                }
            }
        }
        panic!("no EOS");
    }
}
