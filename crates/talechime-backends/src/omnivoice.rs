//! Semantic-segment synthesis on the shared Candle runtime.
pub mod design;
pub mod params;
pub mod resources;
mod runtime;
use std::{
    cell::RefCell,
    path::{Path, PathBuf},
};
use talechime_core::backend::{Backend, BackendError, SegmentRequest, Segmentation, Streaming};
use talechime_protocol::{Capabilities, Device, StyleOption, StyleSpec, StyleTagGroup};
use tokio::sync::{mpsc, oneshot};
pub const MODEL: &str = "0.6b";
pub(crate) type ModelFiles = std::collections::BTreeMap<PathBuf, PathBuf>;
pub fn directory(root: &Path) -> PathBuf {
    root.join("omnivoice/models")
        .join(MODEL)
        .join(resources::REVISION)
}
pub fn voice_store(directory: &Path) -> anyhow::Result<talechime_core::voices::VoiceStore> {
    talechime_core::voices::VoiceStore::new(directory, "omnivoice", MODEL, resources::REVISION)
}
pub fn capabilities(directory: &Path) -> anyhow::Result<Capabilities> {
    let mut caps = Capabilities {
        backend: "omnivoice".into(),
        model: Some(MODEL.into()),
        model_name: "OmniVoice 0.6B".into(),
        voices: vec!["narrator".into()],
        default_voice: "narrator".into(),
        voice_names: [("narrator".into(), "自然音色（模型默认）".into())].into(),
        native_streaming: false,
        cloning: true,
        style: true,
        style_spec: Some(style_spec()),
        compiled_devices: Vec::new(),
        pronunciation: false,

        parameters: params::catalog(),
    };
    for voice in voice_store(directory)?.list()? {
        caps.voice_names.insert(voice.id.clone(), voice.name);
        caps.voices.push(voice.id);
    }
    Ok(caps)
}

fn title_case(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut capitalize = true;
    for ch in input.chars() {
        if capitalize && ch.is_ascii_alphabetic() {
            out.push(ch.to_ascii_uppercase());
            capitalize = false;
        } else {
            out.push(ch);
            if ch == ' ' || ch == '-' {
                capitalize = true;
            }
        }
    }
    out
}

fn translated_options(pairs: &[(&str, &str)]) -> Vec<StyleOption> {
    pairs
        .iter()
        .map(|(en, zh)| StyleOption::new(*en, *zh, title_case(en)).with_alias(*zh))
        .collect()
}

fn dialect_label_en(zh: &str) -> &'static str {
    match zh {
        "河南话" => "Henan dialect",
        "陕西话" => "Shaanxi dialect",
        "四川话" => "Sichuan dialect",
        "贵州话" => "Guizhou dialect",
        "云南话" => "Yunnan dialect",
        "桂林话" => "Guilin dialect",
        "济南话" => "Jinan dialect",
        "石家庄话" => "Shijiazhuang dialect",
        "甘肃话" => "Gansu dialect",
        "宁夏话" => "Ningxia dialect",
        "青岛话" => "Qingdao dialect",
        "东北话" => "Northeast dialect",
        _ => "Chinese dialect",
    }
}

fn accent_label_zh(en: &str) -> &'static str {
    match en {
        "american accent" => "美式口音",
        "british accent" => "英式口音",
        "australian accent" => "澳式口音",
        "chinese accent" => "中式英语口音",
        "canadian accent" => "加拿大口音",
        "indian accent" => "印度口音",
        "korean accent" => "韩式口音",
        "portuguese accent" => "葡式口音",
        "russian accent" => "俄式口音",
        "japanese accent" => "日式口音",
        _ => "英文口音",
    }
}

fn style_spec() -> StyleSpec {
    use talechime_omnivoice::frontend::{ACCENTS, AGES, DIALECTS, GENDERS, PITCHES, STYLES};
    StyleSpec::TagGroups {
        separator: ", ".into(),
        groups: vec![
            StyleTagGroup {
                id: "gender".into(),
                label_zh: "性别".into(),
                label_en: "Gender".into(),
                exclusive_with: vec![],
                options: translated_options(GENDERS),
            },
            StyleTagGroup {
                id: "age".into(),
                label_zh: "年龄".into(),
                label_en: "Age".into(),
                exclusive_with: vec![],
                options: translated_options(AGES),
            },
            StyleTagGroup {
                id: "pitch".into(),
                label_zh: "音调".into(),
                label_en: "Pitch".into(),
                exclusive_with: vec![],
                options: translated_options(PITCHES),
            },
            StyleTagGroup {
                id: "style".into(),
                label_zh: "风格".into(),
                label_en: "Delivery".into(),
                exclusive_with: vec![],
                options: translated_options(STYLES),
            },
            StyleTagGroup {
                id: "dialect".into(),
                label_zh: "中文方言".into(),
                label_en: "Chinese dialect".into(),
                exclusive_with: vec!["accent".into()],
                options: DIALECTS
                    .iter()
                    .map(|zh| StyleOption::new(*zh, *zh, dialect_label_en(zh)))
                    .collect(),
            },
            StyleTagGroup {
                id: "accent".into(),
                label_zh: "英文口音".into(),
                label_en: "English accent".into(),
                exclusive_with: vec!["dialect".into()],
                options: ACCENTS
                    .iter()
                    .map(|en| StyleOption::new(*en, accent_label_zh(en), title_case(en)))
                    .collect(),
            },
        ],
    }
}
pub fn compiled_devices() -> Vec<Device> {
    vec![
        Device::Cpu,
        #[cfg(all(
            feature = "omnivoice-cuda",
            any(target_os = "windows", target_os = "linux")
        ))]
        Device::Cuda,
        #[cfg(all(feature = "omnivoice-metal", target_os = "macos"))]
        Device::Metal,
        #[cfg(feature = "omnivoice-rocm")]
        Device::Rocm,
        #[cfg(feature = "omnivoice-vulkan")]
        Device::Vulkan,
    ]
}
pub fn available_devices() -> Vec<Device> {
    compiled_devices()
        .into_iter()
        .filter(crate::devices::probe_allowed)
        .filter(|device| {
            if *device == Device::Metal && !crate::devices::metal::metal_is_available() {
                return false;
            }
            runtime::options_device(*device).is_some_and(|device| device.resolve().is_ok())
        })
        .collect()
}
pub struct OmniBackend {
    requests: Option<mpsc::Sender<runtime::Request>>,
    thread: Option<std::thread::JoinHandle<()>>,
    caps: RefCell<Capabilities>,
    directory: PathBuf,
    cache_identity: String,
}
impl OmniBackend {
    pub(crate) async fn load_source_on(
        directory: PathBuf,
        source: ModelFiles,
        device: Device,
    ) -> Result<Self, BackendError> {
        if !available_devices().contains(&device) {
            return Err(BackendError::Initialize(format!(
                "OmniVoice device {device:?} is unavailable"
            )));
        }
        let caps = capabilities(&directory).map_err(|e| BackendError::Initialize(e.to_string()))?;
        let execution = crate::devices::execution::Execution::capture(device)?;
        let cache_identity = execution.cache_identity(crate::cache_identity::identity(
            "omnivoice-candle",
            resources::REVISION,
            device,
            &directory,
        ));
        let (requests, jobs) = mpsc::channel(1);
        let (ready, loaded) = oneshot::channel();
        let voice_directory = directory.clone();
        let thread = std::thread::Builder::new()
            .name("omnivoice-inference".into())
            .spawn(move || runtime::run(directory, source, execution, jobs, ready))
            .map_err(|e| BackendError::Initialize(e.to_string()))?;
        // Own the thread before awaiting initialization: cancellation must join it.
        let backend = Self {
            requests: Some(requests),
            thread: Some(thread),
            caps: RefCell::new(caps),
            directory: voice_directory,
            cache_identity,
        };
        loaded
            .await
            .map_err(|_| BackendError::Initialize("Omni inference thread exited".into()))??;
        Ok(backend)
    }

    fn dispatch<'a>(&'a self, request: SegmentRequest<'a>, single_unit: bool) -> Streaming<'a> {
        Box::pin(async move {
            if single_unit {
                self.validate_unit(request.text)?;
            }
            {
                let caps = self.caps.borrow();
                request.reject_unsupported(caps.style)?;
                if !caps.voices.iter().any(|id| id == request.voice)
                    || request.text.trim().is_empty()
                {
                    return Err(BackendError::Unsupported(
                        "unknown Omni voice or empty text".into(),
                    ));
                }
            }
            let (audio, receiver) = mpsc::channel(1);
            let job = runtime::Request::new(request, audio, single_unit)?;
            self.requests
                .as_ref()
                .expect("live inference thread")
                .send(job)
                .await
                .map_err(|_| BackendError::Synthesis("Omni inference thread exited".into()))?;
            Ok(receiver)
        })
    }
}
impl Drop for OmniBackend {
    fn drop(&mut self) {
        self.requests.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
impl Backend for OmniBackend {
    fn cache_identity(&self) -> Option<String> {
        Some(self.cache_identity.clone())
    }
    fn capabilities(&self) -> Capabilities {
        self.caps.borrow().clone()
    }
    fn refresh_reference_voices(&self) -> Result<(), BackendError> {
        let updated = capabilities(&self.directory)
            .map_err(|error| BackendError::Unsupported(error.to_string()))?;
        *self.caps.borrow_mut() = updated;
        Ok(())
    }
    fn validate_unit(&self, text: &str) -> Result<(), BackendError> {
        crate::validate_unit_chars(text, 80)
    }
    fn stream<'a>(&'a self, request: SegmentRequest<'a>) -> Streaming<'a> {
        self.dispatch(request, false)
    }
    fn stream_unit<'a>(&'a self, request: SegmentRequest<'a>) -> Streaming<'a> {
        self.dispatch(request, true)
    }
    fn next_segment<'a>(
        &'a self,
        request: talechime_core::backend::SegmentationRequest<'a>,
    ) -> Segmentation<'a> {
        Box::pin(async move {
            Ok(talechime_core::text::preprocess_text(request.text, 180)
                .into_iter()
                .next())
        })
    }
}
