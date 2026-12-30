# Rust 库入口

`talechime` 包现在同时提供 library 和原有 executable。应用可只调用库，不需要解析 CLI 配置、发送 JSON Lines 或手动装配 Registry/SessionManager。首期一个 Engine 固定一个已准备的 backend/model/device，同时只拥有一个执行；多音色限同模型内。

## 入口选择与能力发现

- 需要 PCM：`Engine::prepare` → `synthesize`（有界流）或 `synthesize_pcm`（有限收集）。
- 需要播放：同一个 Engine 构造计划，再 `listen` / `listen_with`；默认播放器需要 `playback` feature。
- 设计/导入音色：独立 `VoiceStudio`，不用先创建合成 Engine。
- 非 Rust 宿主控制播放：使用 JSON Lines v7 worker，协议不传 PCM。

`model_catalog(resources)` 不下载权重、不读取 CLI 配置，返回 `Vec<ModelInfo>`：每项含
`capabilities`（准确模型身份、内建/模型缓存音色、克隆、风格、参数）和 `available_devices`。
`capabilities.compiled_devices` 是编入的设备，不能替代本机可用性；目录也不证明权重已准备。
`VoiceDesigner`、`EngineInfo`、`DesignRequest`、`DesignOutput`、`InputConstraints` 与
`DesignerHandle` 均从 facade 导出，宿主扩展设计引擎无需直接依赖 backends。

## 准备和直接合成

当前说明对应本仓库源码；尚未发布的接口请通过本地 path 或固定 Git revision 试用，不假定同版本的 registry 包包含这些改动。模型 feature 沿用现有名称：

```toml
[dependencies]
talechime = { path = "/path/to/talechime/crates/talechime", default-features = false, features = ["moss-nano-candle"] }
tokio = { version = "1", features = ["rt", "macros", "time"] }
```

JSON Lines 宿主只需 `talechime-protocol = "0.3.1"`（协议 v7），模型和音频继续留在独立进程。
计算库的发布包名为 `talechime-qwen3-tts` 和 `talechime-qwen3-asr`，Rust 导入名为
`talechime_qwen3_tts` / `talechime_qwen3_asr`。

```rust,no_run
use talechime::{Engine, ModelOptions, SynthesisState, run_local};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_local(async {
        let options = ModelOptions::new("moss", "./my-app-models");
        let mut engine = Engine::prepare(options, |event| eprintln!("{event:?}")).await?;
        let voice = engine.capabilities()?.default_voice;
        let mut stream = engine.synthesize("你好，世界。", &voice, None).await?;
        while let Some(block) = stream.recv().await {
            let block = block?;
            // Feed a host-owned sink here, then release the block's budget permit.
            println!("{} samples for {:?}", block.pcm().samples.len(), block.range());
        }
        assert_eq!(stream.state(), SynthesisState::Completed);
        engine.close().await?;
        Ok::<_, Box<dyn std::error::Error>>(())
    }).await
}
```

准备是显式操作，可能下载指定模型；资源父路径由宿主传入，不读取或写入全局 CLI 配置。默认 CPU，可显式选择 Registry 报告可用的设备；`Auto` 由统一准备服务解析，宿主通过 `calibrate` / `recovery` 显式控制校准与恢复。实际模型身份由准备后的 capabilities 返回。直接合成不打开音频设备、不写检查点或暂存文件；仍使用同一声音校验、模型分段、边界静音与原文范围规则。

`SpeechAudio` 持有 PCM 和预算许可，提供只读 `pcm()`、`range()`。保留块会施加背压，释放后归还预算；队列以 30 秒/16 MiB 限制，原始输入块在边界处理前也检查同一限制。宿主自行复制/缓存 PCM 的内存由宿主管理。简单收集使用 `engine.synthesize_pcm(text, voice, style, max_bytes)`；限制必须非零，超限或跨片段格式改变返回错误并取消执行，不返回截断音频。空白/空文本可以正常生成完成，但收集辅助方法报 `EmptyAudio`。

有效 PCM 前缀之后仍可能合成失败。`recv()` 返回错误后保持 Failed；None 也可能来自取消，不能仅靠流耗尽认定成功，需检查 `SynthesisState::Completed`。生成完成不表示播放完成。

## 参考录音转写

当前源码启用 `transcription` 可用 `talechime::QwenTranscriber`，同时启用 `asr` 可用 `talechime::SenseVoiceTranscriber`。两者的接口相同，宿主只需准备所选模型的 `manifest()`。SenseVoiceSmall INT8 使用与回读相同的固定快照，包含 `model.int8.onnx`、`tokens.txt` 和 `LICENSE`。会话只读本地 Hub 缓存，不会自动下载或启动双模型回读。

```rust,no_run
use std::path::Path;
use talechime::{SenseVoiceTranscriber, transcription::Transcript};

fn draft(cache: &Path, mono16k: &[f32]) -> anyhow::Result<Transcript> {
    let mut session = SenseVoiceTranscriber::default();
    session.transcribe(cache, mono16k)
}
```

在阻塞工作线程上复用会话，传入 16 kHz 单声道 `f32` PCM。非有限采样会报错。SDK 每 30 秒分段，跳过静音和不足 400 个采样点的片段。`default()` 遇到有效片段才加载模型，全静音即使没有缓存也返回空结果。`load(cache)?` 可提前校验并加载。缓存目录、文件目标或文件元数据变化后，下一次识别会重新校验。

SenseVoice 自动识别语种并启用逆文本归一化。`Transcript.text` 保留模型标点、移除控制标签，`language` 取首个识别出的语种代码（`zh`、`en`、`ja`、`ko`、`yue`），未识别时为空。宿主负责核对草稿，尤其是数字和专名，再用于音色导入。

## 可选回读校验

显式 `prepare_readback` 后用 `engine.set_verifier` 装配一次，按次 `synthesize_verified(..., VerificationOptions)` 或设置 `PlanSessionOptions.verification`；默认关闭。`Verifier::report` 支持只有已有音频的报告场景，不需要 TTS 或播放。完整策略、事件、取消与示例见[回读校验](readback.md)。

## 构造计划

```rust,no_run
# use talechime::*;
# async fn plan(engine: &Engine, source: SourceSnapshot) -> Result<SpeechPlan, EngineError> {
let mut plan = engine.plan(source, vec!["A".into(), "B".into()], PlaybackPolicy::Streaming).await?;
plan.append(vec![SpeechSpan::new(TextRange { start: 0, end: 3 }, "A", None)])
    .map_err(SessionError::from)?;
// 可直接启动开放计划，随后通过控制句柄追加和封闭。
# Ok(plan)
# }
```

`Engine::plan` 自动绑定本 Engine 已准备的准确模型身份和能力，宿主只提供正文快照、允许的音色和策略。单音色直接使用 `single_voice_plan(source, voice, style, policy)`，得到已封闭的完整计划；空正文也会检查音色和风格。完整多音色计划仍由同一路径 append 全部范围再 seal，不维护第二套执行逻辑。

## 播放和计划控制

```rust,no_run
# use talechime::*;
# async fn attach(engine: &Engine, chapter: SpeechPlan) -> Result<(), EngineError> {
let mut listening = engine.listen(ListeningOptions::default())?;
let control = listening.control();
control.start("chapter-1", chapter, PlanSessionOptions::default()).await?;
while let Some(event) = listening.recv().await {
    if let Event::SessionEnded { reason, .. } = event.event {
        println!("{reason:?}");
        break;
    }
}
listening.close().await?;
# Ok(())
# }
```

`listen` 才打开默认音频设备；高级宿主通过 `listen_with` 注入 Playback。宿主已有有界事件队列时，用 `listen_to(options, events)`；同时注入播放器则用 `listen_with_events(player, options, events)`。这两个入口返回 `ListeningSession`，会话直接投递到宿主队列，没有转发任务或第二个事件队列。宿主掌握队列容量（最多 4096），`ListeningOptions::event_capacity` 只控制库自建队列。`ListeningOptions::checkpoints` 默认 None，不建立磁盘检查点；恢复检查点必须提供路径，否则在替换旧执行前报错。显式目录仍采用既有检查点格式和原文校验。

`ListeningHandle` 有界控制队列最多 16 项，每个操作返回确认或错误。`start / append / seal / fail_input / pause / resume / seek / configure_playback / progress / status / stop` 直接复用 SessionManager。旧 ID 操作不能影响新执行；stop 明确取消当前执行、保留监听装配，close 则结束整个 Listening 所有权。原有多音色、增量输入和 AfterChapterReady 暂存规则见[架构说明](architecture.md)。

事件队列容量为 1..=4096，默认 64；宿主须在等待控制时并行消费事件。事件保持原有可靠有界背压，慢观察者仍会影响执行；高频观察快照/协议调度属于后续阶段，不宣称已解决。`Listening::close` 独立于事件消费：关闭投递、丢弃尚未消费事件、取消并等待生成/读回和在途 I/O，之后释放 Engine 预约；不会把行政关闭当 Completed。丢弃 Listening 会请求相同清理，但 Drop 不代表异步清理已经完成。`ListeningSession::close` 同样绕过观察者压力并等待清理，已经投递的事件由宿主保留和消费。

## 执行环境和关闭

```mermaid
flowchart LR
    H[宿主线程与 Tokio runtime] --> L[run_local / 已有 LocalSet]
    L --> E[Engine / 已准备 Backend]
    E --> S[直接 PCM 流]
    E --> A[Listening 本地 owner]
    C[其他任务或线程] -->|有界控制及确认| A
    A --> P[可选播放器 / 检查点 / 暂存]
```

库不创建会话后台线程或全局 runtime；`run_local` 在宿主已有 runtime 内建立 LocalSet，高级宿主可以使用自己的 LocalSet。Engine、PcmStream 和 Listening 保留 Rc 所有权，不能跨线程移动。`ListeningHandle`、`CancellationHandle` 为 Send + Sync，控制不会移动模型和音频对象。控制方法需要所属 LocalSet 保持运行。

直接流可以克隆 `cancellation()` 请求跨线程取消；这只是请求，流的 `cancel().await` 才释放接收端/排队 PCM 并等待生产者清理。`CancellationHandle::closed` 等待本地生产者释放资源，不能推断宿主所有 PCM 消费已完成。丢弃直接流后 Engine 保持 Busy，直到取消生产者完成；Engine::close 会等待这类已丢弃流。尚存活的流或 Listening 必须先显式关闭，Engine::close 返回 Busy，不偷偷结束宿主拥有的执行。

准备好的 Engine 可以在执行结束后复用模型；Engine::close 释放模型所有权。原生适配器的 owner 负责关闭请求通道和等待线程退出；MOSS Nano 本阶段补齐了与其他生产适配器一致的线程持有/初始化取消顺序。自定义 Backend 或 Playback 的额外所有者与异步资源仍由提供方管理，外部 Rc 不会被强行销毁。

## 无模型示例和边界

```sh
cargo run --locked -p talechime --example synthesize
cargo run --locked -p talechime --example listen_text
cargo run --locked -p talechime --example listen_plan
cargo run --locked -p talechime --example host_thread
```

上述示例用确定性 Backend/Playback，验证直接合成、单音色、多音色和宿主自建线程，不下载模型、不打开真实音频设备、不写用户目录。`prepare_model` 是明确会准备/可能下载模型的示例，普通测试只编译，不运行；使用 `cargo run --locked -p talechime --example prepare_model -- BACKEND RESOURCE_DIR [MODEL]` 手动执行。

库沿用现有模型 feature；`default-features = false` 可仅启用所需适配器或注入自定义 backend。`cli` feature 控制 executable 与 clap/crossterm 等 CLI 依赖；嵌入库设置 default-features=false，再选择所需模型，或直接注入自定义 Backend。默认音频设备由 facade 的 `playback` feature 控制；core 不链接音频输出或 HTTP 实现，宿主仍可注入 Playback。CLI/worker 现在复用这个库入口，协议 v7 只有计划 start 路径，无旧版本协商层。音色资源版本/租约保护、真实模型听感和平台性能不能由本阶段夹具验证推断。

首期交付顺序是 Talechime API 与确定性验收，再等待 CastGlean 标注契约完成，最后共同接入 TRNovel；当前不把阅读器兼容作为库接口约束。

## 生成参数、seed 与原生语速

`PlanSessionOptions` 与 `SynthesisOptions` 携带 `params: GenerationParams` 与
`seed: SeedPolicy`。参数按准备后模型的能力目录（`Capabilities.parameters`，每项
`ParameterSpec` 含名称/类型/范围/默认/描述）在会话启动时校验：未声明、类型不符或
越界均显式拒绝，不静默忽略。协议侧 `PlanRequest.params` / `PlanRequest.seed` 是同一
数据的 v7 加法式字段。

```rust,ignore
let mut params = talechime::GenerationParams::new();
params.insert("steps", talechime::ParamValue::Int(32));
let options = talechime::PlanSessionOptions {
    params,
    seed: talechime::SeedPolicy::Pinned(7), // 默认 Auto：每次尝试独立随机
    ..Default::default()
};
```

`SeedPolicy::Auto` 为每次合成尝试解析新随机数，回读门禁重试因此换新采样，可逃逸采样
性错读；`Pinned(u64)` 按 hash(seed, 合成序号, 重试次数) 派生，同计划可复现且重试仍
变化。Pinned 复现以同一工具链与相同分段为前提（后端时长学习可能改变分段边界）。
每后端的类型化构造器（`VoxCpmParams` / `QwenParams` / `OmniVoiceParams` /
`MossParams` / `IndexTtsParams`，`to_generation_params()` 转换）随对应后端 feature 从本 crate 导出。

会话 `speed` 在模型声明 `speed` 参数（包括 OmniVoice、Kokoro）且宿主未显式设置时自动路由
到生成期无损变速，播放 sink 置 1.0；运行期 `configure_playback` 的改速按
新值÷原生值 换算 sink，不叠加。未声明 `speed` 的后端维持播放端变速。

自定义 Backend 实现者现在实现单个入口 `fn stream(&self, request: SegmentRequest)
-> Streaming`；请求携带 text/voice/style、本次尝试的具体 `seed` 与已校验的
`params`。不支持逐段风格的后端用 `request.reject_unsupported(style)`
显式拒绝，不要静默忽略。

## 风格与情绪

逐段 `SpeechSpan.style` 与直接合成的 style 由各模型解释：Qwen 1.7B CustomVoice、
CosyVoice3 使用指令；VoxCPM2 使用官方描述前缀；OmniVoice 使用其受限
属性词表。IndexTTS 接受八种命名情绪，并通过 `IndexTtsParams` / 能力目录开放
情绪向量、强度、随机锚点与独立情绪参考音色。未设置时沿用各模型默认表达。
控制方法与边界见 [CosyVoice3](cosyvoice3.md#逐段风格) 和 [IndexTTS](indextts.md#情绪控制)。
这些能力不要求开启接续，能力声明也不等同于所有情绪或语言的听感验收。

## 固定参考合成

每个片段复用所选音色的固定条件。Nano 使用固定参考 codes，Qwen Base 使用固定完整 ICL prompt，
VoxCPM 使用官方单参考，OmniVoice、CosyVoice3、IndexTTS 使用固定 clone prompt/说话人条件，
MOSS Realtime 使用独立请求的固定参考。预置音色和无参考自然生成遵循模型原有接口。
需要跨块保持一个设计音色时，先通过 VoiceStudio 生成一次、试听并选用该音色资产，再使用其固定参考。

`PlanSessionOptions`、`SynthesisOptions` 和 `SegmentRequest` 不提供前段音频或重锚配置。
协议旧滚动字段作为未知字段拒绝。原生单请求流式/KV/codec 状态、语义分段、门禁与取消保持不变。
参考不会被新生成 PCM 替换；不会自动添加静音。完整策略及官方依据见[固定参考合成](reference-synthesis.md)。

## 音色资产（VoiceStudio）

音色库是模型无关的资产层：设计/导入音色存于 `~/.talechime/data/voices-v3/`（`ModelOptions.voices`
可覆盖），一条音色 = 原始 WAV + 转写 + 描述 + 来源，可跨模型使用、单文件导出导入。
`VoiceStudio` 与 `Engine` 相互独立——设计不需要先准备任何合成模型。

```rust,no_run
use talechime::{Engine, ModelOptions, SynthesisState, VoiceStudio, run_local};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_local(async {
        let root = std::path::PathBuf::from("./my-app-speech");
        let studio = VoiceStudio::at(root.join("resources"), root.join(talechime::VOICE_LIBRARY_DIR))?;
        let asset = studio.design("低沉温和的中年男声").await?;
        let mut options = ModelOptions::new("qwen", root.join("resources"));
        options.model = Some("1.7b-base".into());
        options.voices = Some(root.join(talechime::VOICE_LIBRARY_DIR));
        let mut engine = Engine::prepare(options, |_| {}).await?;
        let mut stream = engine.synthesize("你好。", asset.id(), None).await?;
        while let Some(block) = stream.recv().await { let _ = block?; }
        if stream.state() != SynthesisState::Completed {
            return Err("synthesis did not complete".into());
        }
        engine.close().await?;
        Ok::<_, Box<dyn std::error::Error>>(())
    }).await
}
```

显式层暴露同一内部路径的全部控制点：`engines()`（设备/就绪/下载代价）、
`design_with(DesignOptions { engine, id, name, text, device, seed, .. }, progress)`
（future drop 即取消）、`install_voice_for(backend, model, id)`（显式物化，含 MOSS Nano
的后台编码，缺失时仅准备编码器资源）、`import_voice` / `rename` / `remove`；批量搬运由独立 `VoiceLibrary` API 提供。
`list()` 返回 `Result`；损坏、未知格式或不可读的库不会伪装成空清单。
`Engine::synthesize`、`synthesize_verified`、`synthesize_with_options`、`plan` 与
`single_voice_plan` 均为异步方法，调用时需要 `.await`。
自动层是显式层的薄封装：`design(desc)` ≡ `design_with(DesignOptions::auto(desc), no-op)`。
输入约束（文本/描述长度等按引擎声明）在加载权重前校验；自动层错误信息不泄露引擎内部模型名。

合成入口的音色解析顺序：模型内建音色 → `custom:` 模型本地音色 → 音色库 id（首次引用
异步物化为 `custom:<id>`，指纹不符自动重物化）。`Engine::synthesize*`、`plan`/
`single_voice_plan`、CLI `--voice` 与 JSON Lines 计划共用该顺序；计划的 `VoiceSnapshot` 保存
别名，首次及后续 Append 均接受原库 id。`custom:` 音色暂不参与整章缓存；库音色
经物化后按 `custom:` 语义同样不缓存。

## 整章缓存

封闭的 `AfterChapterReady` 计划在确定性条件下可复用持久化整章音频：从正文第 0 字节开始、
采样 seed 为 `Pinned`、回读策略为 Off，且 Backend 提供 `cache_identity()`。
身份须覆盖实现版本、实际设备、模型与预置音色资源；不能保证稳定身份的 Backend 返回
`None`。`custom:` 音色暂不缓存，避免同名参考资源变化后错误重放。
`ChapterCacheOptions` 指定目录与字节预算（默认 8 GiB）；worker 的标准目录为
`~/.talechime/cache/chapters`。SHA-256 键覆盖 core 版本、Backend 资源身份、后端/模型、
正文摘要、seed、接续设置、生成参数与逐段音色/风格。原生生成语速属于生成参数，参与键；
仅播放侧音量与速度不参与键。
命中经过完整校验后跳过合成直接重放，生成进度已完成，播放进度仍按实际消费推进。
未命中时，每次执行持有独立临时 spool；全章成功校验后以硬链接原子发布，不覆盖
其他 worker 的已发布结果；执行保留独立路径与打开句柄，淘汰发布条目不影响播放。
候选持有执行文件锁；正常取消或失败移除该执行候选，强制退出遗留的已标记候选在下一次
缓存淘汰扫描时回收，活跃候选保留。目录扫描与音频校验在阻塞线程
执行，mtime 淘汰将已发布文件降到预算内。发布竞争或失败时仍播放当前成功生成的音频。
Auto seed、开放增量计划、断点续播及开启回读的执行使用一次性 staging。

当前六个模型适配器提供身份，包含适配器版本、具体实现、固定模型资源 revision、实际设备、
操作系统、架构与资源目录；MOSS Local / Realtime 同时纳入 codec revision。
Qwen 和 MOSS ONNX 若启用非 CPU 设备故障恢复，执行设备可能切换，因此不使用整章缓存。
缓存冻结首次成功执行的完整音频与分段，运行期间学习的时长估计不会使它失效。
固定 seed 支持重新合成时尽力复现，不能保证跨设备或不同执行状态的 PCM 完全相同。

当前 MOSS Candle/Nano、VoxCPM、OmniVoice 和稳定设备的 Qwen/ONNX 实现提供资源身份。
启用 CPU 自动恢复的非 CPU Qwen/ONNX 实例保持一次性 staging，避免运行中设备改变后
误命中缓存。缓存冻结首次完成执行的分段与音频，后续自适应时长估计不会重分已有条目。

## 架构重构后的 API

本次 Rust API 调整不提供兼容别名。会话统一用 `start_plan`、`seek_plan` 和 `configure_playback`；单音色先构造封闭计划。`StartRequest`、配置驱动的 start/seek/update_settings 与历史迁移入口已删除。

`Backend::next_segment` 接收 `SegmentationRequest { text, voice, duration }`，返回一个可选片段；不再提供 select_voice、observe_duration 或整篇 segments 接口。时长估计属于执行，适配器不得保存隐式当前音色或跨执行学习状态。自定义后端和观察包装器须完整传递请求。

`ModelOptions` 的 `device` 可选择 Auto，`calibrate` / `recovery` 默认 false；准备通过 backends 的 ResolvedModel 和 PrepareOptions 执行。开启校准可能额外准备 CPU 与加速模型并写入独立应用缓存目录的校准记录。

具体播放器位于 facade 私有模块，仅 `playback` feature 开放 Engine::listen/listen_to；注入播放器的方法无需该 feature。core 不再导出 AudioPlayer、download、ResourceError 或通用 Result 别名。

## 模型无关音色库与批量搬运

`VoiceLibrary` 独立于 `VoiceStudio` / Registry，可直接在没有模型与网络的环境使用。
资产字段只读，`VoiceId` 通过校验构造；包格式、锁、暂存和发布实现保持私有。
传输用 `inspect_import → plan_import → import_selected`，导出用 `export_bundle`；
检查返回拥有冻结参考录音的 `ImportPreview`，释放它会回收暂存。`TransferLimits` 只允许收紧硬上限。
错误为 `VoiceLibraryError`，输入包错误保留索引和嵌套的类型化原因，调用方不解析错误文本。
模型适配器只消费已验证资产，角色与工程绑定继续归宿主。

库默认数据根为 `~/.talechime/data/voices-v3`，宿主可显式传入自己的独立目录。
当前记录是 `talechime/voice/3`，包是 `talechime/voice-bundle/3`，不读旧格式、不迁移或删除历史目录。
包内 `manifest.json` 的 `assets` 数组和 `voices/<id>/reference.wav` 构成自包含资产；
原始创建时间、来源及精确录音保留，本机导入时间和内部重试标识不随包输出。
`VoiceLibrary::describe` 修改或清空展示说明前验证原始录音。`VoiceAsset::fingerprint()` 只标识精确转写和原始 WAV，`asset_digest()` 另行保护当前名称、说明、身份、来源等元数据。原库重导来源包或最新导出包会保留本机说明。新库导入同一条参考仍得到同一录音指纹，不保存旧说明。
已确认声音的宿主可调用 `VoiceLibrary::load_reference(id, expected_fingerprint)`，获得核验过录音和转写的 `VoiceCandidate`。候选的模型缓存 ID 使用参考指纹。工程中继续保存原始本机 ID。录音变化或文件损坏时中止合成并让用户重新确认。
同 ID 不同声音必须跳过或 `ImportAsNew`；同名允许共存；相同内容提示重复；本地信息不默认覆盖。
导入逐项原子发布，报告区分成功、已存在、跳过、失败、取消与未执行，已完成项不回滚；
作为新音色导入的同一输入重试返回既有本地 ID。导出整体原子发布，替换目标需要 `ReplaceConfirmed`。

上限：32 个输入包、合计 256 个资产，单清单 4 MiB、清单合计 16 MiB，单 WAV 64 MiB，
输入文件及解压音频分别合计 1 GiB。不载入整批 WAV 到内存，不支持模型 prompt/embedding 缓存搬运。
取消由 `TransferControl` 协作执行，已经进入原子发布的单项允许完成，结果以实际文件事实为准。

可运行示例：`cargo run -p talechime-core --example voice_transfer`，只使用合成短 WAV 和临时目录。
CLI 对应 `voices export reader hero --output voices.voice` 与 `voices import-packages a.voice b.voice --inspect`；
确认后去掉 `--inspect`，有身份冲突时显式使用 `--as-new`。旧 `import-bundle` 命令和单包 API 已删除。
