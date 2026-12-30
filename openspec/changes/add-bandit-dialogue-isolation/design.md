# Design

## Context

本仓提供 [固定清单](../../../crates/talechime-backends/src/resources/pinned.rs)、[独立转写](../../../crates/talechime/src/transcription.rs)和[共享 ORT 环境](../../../crates/talechime-ort/src/lib.rs)。本设计是两仓唯一的推理契约，消费方见 [TaleTwill 设计](../../../../castglean/openspec/changes/add-listen-and-clone/design.md)。行为以[对白提取规格](specs/dialogue-isolation/spec.md)为准。

## Goals / Non-Goals

- 提供有限 PCM 到等长对白 PCM 的单一离线操作。CPU 可独立运行，宿主决定何时加载、取消、回收。
- 不接管录音、实时语音检测、设备、文件选择、播放、说话人识别、降噪开关、情绪和克隆策略。不暴露张量、频谱、ORT 会话或业务标识，不加入合成 Registry。

## Decisions

### D1 · SDK 边界与交付顺序

在 `talechime` 增加默认关闭的 `dialogue-isolation` feature 与 `dialogue` 模块。沿用 [Qwen 单模型资源边界](../../../docs/knowledge/decisions/model-resource-ownership.md)。先交付以下公开面及无权重契约测试，交给宿主同一修订联编，再完成真模型对照。签名是计划，不能据此宣称 API 已存在。

| 拟定公开面 | 双方约定 |
| --- | --- |
| `dialogue::DialogueIsolator::manifest() -> PinnedManifest` | 读取固定清单，不产生文件或网络请求。宿主通过既有准备、移除计划操作。 |
| `DialogueIsolator::load(cache: &Path)` | 返回已验证的本地 CPU 会话或 `IsolationError`。磁盘读取与创建会话放在调用方选择的阻塞执行位置。 |
| `isolate(&mut self, cache: &Path, samples: &[f32], sample_rate: u32, cancelled: impl Fn() -> bool)` | 返回 `Result<Vec<f32>, IsolationError>`。单声道、有限、幅值在 [-1,1]、8–192 kHz、(0,60] 秒；等长、同率、同时间原点。停止条件由调用方持有，丢弃会话即释放。 |
| `IsolationError` | 区分 `InvalidInput`、`ResourceUnavailable`、`ResourceChanged`、`Cancelled`、`InferenceFailed`、`InvalidOutput`。宿主分类处理，错误不携带波形，不把内部诊断直接发往 UI。 |

公开面集中在 `dialogue.rs`，私有 `dialogue/model.rs` 处理清单、缓存身份、模型契约与推理，`dialogue/signal.rs` 处理分块、频谱和还原。按 SOLID 隔离运行时与信号算法，恒等算子可独立验算拼接。按 DRY 复用既有资源检查与重采样；若文件身份检查确有重复，从转写模块提取私有共用方法并保持原有强度。按 KISS 和 YAGNI 只提供具体会话和只读取消检查，无新增 crate、注册框架、旧接口代理、后台服务或并行依赖版本。

### D2 · 一个来源，一次完整核验

首期固定 [Rostrum 转换版](https://huggingface.co/rostrumstudios/bandit-v2/tree/45ebc82c605dd67b730a357ff0917cf1add6e2a6)，仅包含对白头。下表是实现清单的输入。宿主读取 SDK 清单，不复制常量。

| 项 | 固定值 |
| --- | --- |
| repo / revision | `rostrumstudios/bandit-v2` / `45ebc82c605dd67b730a357ff0917cf1add6e2a6` |
| 文件 / 字节 | `bandit_v2_speech.onnx` / `80780627` |
| SHA-256 | `33a0c717281c33d582a6d958da12c7e50aa2a91281f0e8e525784b236bf509fb` |
| 来源 | [作者权重与署名](https://zenodo.org/records/12701995)、[原实现](https://github.com/kwatcharasupat/bandit-v2)、[转换说明](https://huggingface.co/rostrumstudios/bandit-v2)、[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

固定清单按已有 Hub 缓存策略走 `ResourcePlan`。首次加载用完整摘要核验，后续比对规范缓存根、修订、快照目标及文件身份，变化则拒绝旧会话并重新盘点。快速存在性检查不能替代加载验证。不同缓存或损坏资源不隐式修复。模型许可与代码许可分列，记录作者、来源及转换，权重不入 Git、不随包内嵌；实际分发前复核许可义务。

### D3 · 固定计算边界

1. 先验证长度、采样率、数值和乘法上界，检查取消。使用既有音频重采样到 48 kHz，保存原始帧数。纯静音在资源有效时可直接返回等长零值。
2. 逐个处理 3 秒窗，重叠 0.5 秒，步长 120000 样本，末窗只补必要长度。首尾短帧允许安全补零，不能对过短数据做非法反射。前后端不切两次。
3. 用工作区 `rustfft`，2048 点周期 Hann 窗、步幅 512、居中反射填充、正变换不归一化。输入 f32 实虚对，逻辑顺序为批次、帧、1025 频点、实虚部。校验导出图的实际输出轴和长度再还原，不能只依赖动态维度标签。反变换校正 FFT 缩放、窗平方叠加和中心偏移。
4. 块间线性交叉淡化，按实际权重和归一化，首末有效采样不衰减。去除填充，重采样回输入频率并校正精确长度。拒绝非有限值或异常长度，不做响度美化；必要的 PCM 量化与削波告警属于宿主。
5. 使用 `talechime_ort::session_builder()` 创建会话。一次只运行一窗，复用 FFT 计划和缓冲区，不同时物化所有频谱。入队取消由宿主负责，SDK 在预处理、每窗运行前后和交付前检查，单次原生调用可能需等待返回。任何错误丢弃整个未交付结果。

### D4 · 选型依据与复测

2026-12-30，M4 Pro 24 GB，独立 Python + ORT CPU 4 线程。四段 TaleTwill 官方 AI 合成中文参考按 8 秒对齐，与同一原创器乐配乐不同片段按等 RMS 混合。ORT 1.31.0 实测如下，耗时不含会话加载，内存为整个测试进程峰值。

| 方式 | 平均处理 | 峰值 RSS | 平均 SI-SDR |
| --- | ---: | ---: | ---: |
| 整段 | 2.80 秒 | 1284 MiB | 17.06 dB |
| 3 秒分块 | 3.11 秒 | 669 MiB | 16.94 dB |

选分块以降低峰值并增加取消检查点。第三方 TIGER-DnR 与 Inworld Q8 导出在另一轮单例试跑开销较高，未作跨模型质量排名。小样本结果只支持选型，尚未验证原生性能、真实配音或克隆相似度。

## Risks / Trade-offs

- 分块边界可能损伤气声 → 同输入对齐参考实现，覆盖边界脉冲、弱音和非整窗。先比同分块数值，再独立对比整段和分块听感。
- 会话加载与申请内存会阻塞 → 宿主提前准备、串行复用、重型任务前释放。记录冷启动、热调用、峰值和取消尾延迟，CPU 默认不要求加速器。
- 持续配乐或重叠对白仍有残留 → 返回候选，禁止宣称已验证说话人或自动替换原件。

## Migration Plan

只新增可选 SDK 功能。先测试关闭、独立开启和与现有模型共同开启，再由消费方锁定匹配的源码修订。撤回时先移除宿主调用和 feature，再回退 SDK。既有缓存、音色及 JSON Lines v7 不迁移。
