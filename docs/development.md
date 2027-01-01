# 开发与验证

独立推理检查运行 `cargo test -p talechime --no-default-features --features transcription,speaker-embedding --lib`。本机已有 Qwen 权重时，将 `TALECHIME_TEST_HUB` 指向 Hub 根目录并在命令末尾加 `cached_session_reuses_weights -- --ignored`，离线验证会话复用和缓存切换。

SenseVoice 的免权重测试分两组。SDK 测试覆盖固定清单、空缓存、静音、非法采样和语言标签，后端测试覆盖转写与回读参数、CTC 解码和前端数值。真实语音识别质量与回读对照需另行验证。

```sh
cargo test --locked -p talechime --no-default-features --features transcription,asr --lib -- transcription::tests snapshot::tests
cargo test --locked -p talechime-backends --no-default-features --features asr --lib asr::sensevoice::tests
```

任务开始前先查[知识库索引](knowledge/README.md)及相关规格；规划、决策、踩坑和规范提炼遵循 [AGENTS.md](../AGENTS.md#开发与知识积累工作流)。可复用结论在知识库持续维护，带日期、设备与版本的验收证据按 [records 规则](records/README.md)保存，当前开发约束仍由本文和所属领域指南负责。

Rust 性能开发入口、Windows 资源准备命令、任务复用及 Mac 接续边界见
[性能工具](performance-harness.md)。

## 工具链

Rust 2024，工作区统一使用 Rust 1.99+。Linux 安装 `libasound2-dev libssl-dev pkg-config`。CUDA 可选构建需要匹配 Toolkit；显式设备不可用时不能静默替代。ORT 固定 rc.15，Candle core/nn/transformers 固定 0.11.1；保持 Windows 动态 CRT。

TTS 热路径修改先按 [性能优化方法](knowledge/tts-performance.md) 固定基线与输出门禁。
优化保留不设默认的整链改善百分比；可保留有可信局部显著收益的改动，组合后再测整链，
并评估维护成本和其他阶段的回退。输出与公共行为的验证要求不变。
当前性能主线见[双设备优化 #5](https://github.com/yexiyue/talechime/issues/5)：Windows
RTX 5070 的 CUDA，与 MacBook Pro M4 Pro 的 Metal / CPU Accelerate 分别实机验收。
性能报告在结果表旁注明设备和执行路径，不把 Accelerate feature 启用当作逐算子 AMX 验证；
各后端固定参考策略与上游依据见[固定参考合成](reference-synthesis.md)。
Candle core/nn/transformers/metal-kernels 的 fork 来源统一在根 `[patch.crates-io]`，
CUDA、Metal、Vulkan feature 由各模型 manifest 直接启用，Metal 探测保留在 backends 内部；详见
[来源与发布策略](legal/candle/SOURCE.md)。组合启用模型时须检查 feature 合并后的依赖与测试。

三模型跨平台接续时直接使用仓库锁文件。Windows 请使用 `spec/portable-vulkan-runtime` 的锁定来源，按[本地校准和验收](knowledge/decisions/candle-vulkan.md#本地校准和验收)分别记录 RTX 与核显。无需本地 Candle 路径或额外构建开关。
从其他工作区通过路径引用 TaleChime 时，宿主根清单也要同步上述四个补丁及 revision，
并更新宿主锁文件。更换 Candle 提交时同步检查 `cache_identity::CANDLE_RUNTIME`。

```bash
# macOS 上检查 Metal 组合编译
cargo check --locked -p talechime-backends --no-default-features --features qwen-metal,voxcpm-metal,omnivoice-metal
# Windows 上检查 Vulkan 探针
cargo test --locked -p talechime-backends --no-default-features --features qwen-vulkan,voxcpm-vulkan,omnivoice-vulkan --example native_probe
```

```bash
cargo test --locked --workspace --lib --tests --examples
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo fmt --all --check
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --document-private-items --workspace --examples
```

不带 GPU Toolkit 的机器可验证 CPU 适配器组合：

```bash
cargo test --locked --workspace --features talechime/qwen,talechime/voxcpm,talechime/omnivoice,talechime/moss-candle,talechime/asr --lib --tests --examples
cargo build --locked -p talechime --bins
```

GPU feature 必须按目标平台显式选择，不能用 `--all-features` 同时启用 CUDA 和 Metal；
移除 platform 辅助包后，Cargo 不再自动过滤异平台 GPU feature。CUDA 与 Metal 编译分别在原生 CI 中检查。普通测试不下载大模型；真实模型测试使用显式环境变量，保留历史 `TRNOVEL_*` 变量以兼容已有验收脚本。历史 `tools/` 脚本已删除；性能工具使用 Rust `cargo xtask perf`。历史对照和转换脚本可从 Git revision `e591c94` 取回，不是当前运行时依赖。

Kokoro 的构建使用 `kokoro` / `kokoro-metal` / `kokoro-cuda`，可选
`kokoro-g2pw` 单独启用上下文读音模型。显式官方导出与无下载测试入口见
[Kokoro 指南](kokoro.md)；跨框架数值对照、真模型生命周期与试听分别记录。

最小 CLI 组合也须运行测试；仅 Clippy 不能发现运行期的默认模型假设：

```bash
for features in cli "cli moss" "cli moss-nano-candle"; do
  cargo test --locked -p talechime --no-default-features --features "$features" --lib --tests --examples
done
```

只编入 `cli` 时，协议可握手、查询空模型目录与读写播放偏好；模型准备请求明确失败。
音色库命令独立于合成配置，损坏或当前未编译后端的合成设置不阻止库操作。

## 编译 feature 分层

独立进程两端启用 `isolated`。只在 Windows 或 Linux 辅助进程构建启用 `cuda-tts`，组合 Kokoro、Qwen、VoxCPM、两种 MOSS、OmniVoice 和 CosyVoice3。要让 cuDNN 可选，另行构建 `isolated,indextts-cuda-cudnn`，在对应进程探测 IndexTTS。cuDNN 会影响整个二进制的动态依赖。普通 CPU 宿主不要与加速进程统一编译 feature。

CLI 与 backends 使用同名开关，计算库只提供 `cuda` / `metal` 平台开关：

| 层次 | 开关 | 含义 |
| --- | --- | --- |
| 模型适配器 | `moss`、`qwen`、`voxcpm`、`omnivoice`、`cosyvoice3`、`indextts` | 启用对应模型；默认构建启用 `moss-nano-candle`；单独启用 `moss` 仅提供 Realtime Candle；IndexTTS 仅源码构建 |
| 回读模型组 | `asr` | Qwen3-ASR 0.6B Candle CPU + SenseVoiceSmall INT8 ORT CPU；合成策略仍默认关闭 |
| SDK 独立转写 | `transcription` | Qwen3-ASR，另启用 `asr` 可用 SenseVoiceSmall。仅加载选定模型 |
| SDK [对白提取](dialogue.md) | `dialogue-isolation` | Bandit v2 Speech CPU，可独立启用，不依赖转写 |
| Nano 默认实现 | `moss-nano-candle` | 启用原生 Nano 并将它选为 MOSS 默认模型 |
| MOSS Realtime | `moss-candle` | 启用 `moss`；Realtime 生产入口仅开放 GPU |
| Windows ROCm 实验 | `qwen-rocm`、`voxcpm-rocm`、`omnivoice-rocm` | 显式选择，需同套 HIP SDK 和匹配目标。[构建和验收](knowledge/decisions/candle-rocm.md) |
| Vulkan 硬件推理 | `qwen-vulkan`、`voxcpm-vulkan`、`omnivoice-vulkan` | 本地显式选择或已验收的校准 Auto，VoxCPM2 仅 Q8；[组合测试和驱动检测](knowledge/decisions/candle-vulkan.md) |
| Candle 加速 | `qwen-cuda` / `qwen-metal`、`voxcpm-cuda` / `voxcpm-metal`、`omnivoice-cuda` / `omnivoice-metal`、`cosyvoice3-cuda` / `cosyvoice3-metal`、`moss-candle-cuda` / `moss-candle-metal`、`moss-nano-candle-cuda` / `moss-nano-candle-metal` | 启用对应适配器及计算库加速；按目标平台门控 |
| IndexTTS 加速 | `indextts-metal`、`indextts-cuda-cudnn` | 启用 IndexTTS 及对应设备；CUDA 使用 cuDNN 卷积，需要原生工具链 |
| Candle cuDNN 卷积 | `indextts-cuda-cudnn` | indextts 的 cuda 变体：卷积走 cuDNN，绕开 candle unfold 回退对跨步布局的限制（普通 `cuda` 行为不变） |

MOSS 专属的 `ort-dynamic`、`ort-cuda`、`ort-coreml` 与 `directml-probe` 已删除；ASR 与 CosyVoice 的 CPU ORT 依赖保留。

macOS 上所有 Candle 模型库（含 Qwen3-ASR）的 CPU 默认启用系统 Accelerate，
通过 macOS target 依赖激活，无需额外 feature。Windows/Linux 不启用 Apple framework；
AMD CPU 在这些平台不能使用 Accelerate。ORT CPU provider 的计算实现独立于 Candle feature。
Accelerate 不代表每个算子都由 AMX 执行，也不覆盖量化算子的全部路径。
BLAS 切换可能改变浮点结果，不能保证与其他平台的纯 Rust `gemm` 逐位一致。
Qwen/CosyVoice 的历史验收见[性能记录](records/cosyvoice3/cosyvoice3-performance-2026-10-17.md)
与 [Qwen 记录](records/qwen/qwen-tts-acceptance.md)；其他模型的编译/普通测试不等于真实音频验收。
后续 macOS CPU 性能实验以 Accelerate 为默认基线；标准全模型发行配置此前已合并启用它。

适配器层不提供通用 `metal` / `cuda` 开关；选择加速时必须明确模型。例如使用 `qwen-metal` 或 `moss-nano-candle-metal`。加速开关包含对应模型开关，发行配置无需重复列出模型。

Cargo 会统一同一计算库的 feature，可能使依赖同时拥有多个加速实现；各适配器仍按自己的开关报告设备，不能以底层 Candle 的统一 feature 推断模型可用性。MOSS 两种实现共用一个后端目录，`moss-candle` 依赖 `moss` 是当前设计；CPU Nano 与 GPU 实验模型的差异保留。

MOSS Candle 的共用 codec 在注意力完成后才裁剪 K/V，避免提前丢失当前块早期 query
需要的历史。各后端的
流式边界、真实 codec 回放和未验收范围见[流式边界审查](records/tts-core/streaming-boundary-audit-2026-10-25.md)。

## Rust 库发布

当前依赖 fork 独有 API 的三个模型及其上层 backends、facade 已暂停 crates.io 发布。CLI 保留独立发行配置。详见[来源与恢复条件](legal/candle/SOURCE.md)。

`talechime-libs-v*` 标签触发独立库发布流程，不触发应用安装包构建。流程先完成 CPU
模型组合的测试、Clippy、格式、rustdoc 和纯库检查，再按依赖顺序执行 `cargo publish`。
协议仍为 v7；当前源码已移除滚动参考字段，旧宿主须更新请求，不提供旧策略兼容层。
已发布包的历史行为以对应版本为准；宿主需适配已移除的 Rust API 和请求字段。

库批次 `talechime-libs-v0.7.1` 先发布独立下载补丁与文本库，再发布 protocol 0.5、core 0.7、推理库、backends 0.5 和 facade 0.7.1。实验性云端库独立于该依赖图。

库发布批次 `talechime-libs-v0.6.0` 包含 facade/core 0.6.0、backends/protocol 0.4.0、
MOSS/VoxCPM 0.2.0、Kokoro 0.1.0、Qwen3-TTS 0.4.1、Qwen3-ASR 0.1.2，
以及 OmniVoice/CosyVoice3/IndexTTS 0.1.1。公共 API 移除以次版本升级标记。
协议 wire version 不变；protocol 补丁版不增加 wire 字段。各包在 Cargo 发布校验中
使用 registry 依赖验证打包源码，不能以工作区 fork 下编译成功替代下游编译。
所有对外模型计算库统一使用 `talechime-` 前缀，包括 MOSS、VoxCPM、OmniVoice、CosyVoice3、IndexTTS 和 Qwen；
Rust 导入名统一使用 `talechime_` 前缀，依赖键与包名一致；目录保留短名。旧裸名包保留历史版本，新版本使用品牌包名。
`tts-candle-platform` 与 `talechime-candle-cuda-graph` 已移除；GPU feature、Metal 探测及 CUDA recorder
分别由模型 manifest、backends 内部模块和模型私有模块承担，不再进入发布依赖链。旧 `voxcpm-sys` 开发对照已退役，历史复现见[来源与许可证归档](legal/retired-voxcpm-native/README.md)。

发布失败后只重跑原提交的工作流；脚本查询同版本并核验 `.cargo_vcs_info.json` 的提交和包目录。
已从该提交发布的包跳过；来自可验证祖先提交的版本，仅在该包目录与根 `Cargo.toml`
相对当前发布提交完全未变时跳过，允许新的库版本复用未修改的计算库。
同版本源码已变、来源未知或不属于当前发布历史、包目录不符及 yanked 版本明确失败。
发布及恢复 checkout 保留完整历史；上传结果未知时不会自动换版本。
若只在上传阶段失败，可调用 `Resume validated library release`，传入原发布 run ID；流程
通过 GitHub API 核验该提交的全部检查成功，再 checkout 原提交并继续发布，不重复已通过的检查。
恢复流程仅对明确拒绝上传的 429 新包限流按服务端时间等待，再重新核验已发布版本；
其他错误停止。等待总预算一小时、最多十次，不变更原版本或移动原标签。
恢复时在 checkout 原始已验证源码前保留当前发布辅助脚本；辅助脚本显式指向原始
工作区，因此可修复发布顺序而不改包源码身份。发布顺序同时考虑 Cargo 打包会解析的
dev-dependencies，core 须早于把它作为测试依赖的 VoxCPM。
Cargo 发布验证会从打包源码构建，不依赖兄弟 crate 的文件系统路径。共享资源清单由计算库
导出常量，核心测试夹具包含在核心包内。

## 原生验收

迁移不升级模型、不改 PCM、EOS、取消、用户数据和检查点语义。历史数值与人工试听结论位于 `docs/records/`，平台差异、未通过项与实验入口必须如实记录。迁移后仍应执行独立协议握手、配置隔离、默认/扩展 CPU 构建及 GPU 编译检查。

Qwen ICL 直接使用调用方的 repetition penalty 和帧上限，不再隐式提升至 1.5 或按文本长度截断。
12Hz codec 默认使用 72 帧滑动注意力；每个流式会话保留每层最近 71 帧 K/V，使用连续的
RoPE 位置，并保留前置卷积所需输入。声码器仅重放按已加载卷积结构推导的历史特征
（当前模型为 10 帧），输出时剔除历史样本。首块保留完整参考；解码和 PCM 转换成功后
才提交会话状态。适配器仍默认输出 10 帧新块（CUDA 为 20 帧），不再用 25 帧 codes 重算
近似的 transformer 历史。CUDA 图只录制无会话状态的声码器，新的 CUDA 音频/性能仍需实机验收。
参考 encoder 加载 HF 权重时适配半组/交错 RoPE 布局；自定义音色使用新的
`prompt-encoder-rope-v2.json` 缓存，保留旧 `prompt.json`，从原参考音频自动重建。
参考与逐帧的 BF16/F16 codebook 向量统一在 F32 中累加，最后转换回原 dtype。
官方开发对照工具默认保护空历史 repetition penalty，规避本机 Torch 2.7.1 MPS
返回复用缓冲区内容的问题；历史模式需显式 `--empty_repetition original`，两者分别记录。
固定 codes 的官方 F32 交叉验证与人工试听反馈见 [Qwen 正确性记录](records/qwen/qwen-performance-review-2026-10-18.md)。
Metal depthwise ConvNeXt fast path 及实现内性能边界见
[Qwen 性能优化记录](records/qwen/qwen-performance-optimization-2026-10-18.md)；
该路径只适用于符合条件的 causal depthwise 卷积，路由测试要求与原路径逐元素一致，
不改变固定 seed codes 或 PCM。
Qwen 的设备传输与 CPU 采样策略分别负责；depthwise fast path 封装在 causal conv
模块，流式 decoder 状态独立负责 codes 历史、PCM 裁剪和成功后提交，会话负责生成与取消。
修改这些边界时，应同时验证多 batch mask 广播、旧 CDF fallback、解码失败重试、
末尾短块与真实模型输出 hash；不能仅用两条调用路径共用同一实现的测试证明等价。

构建产物不进入 Git；也不提交模型权重、用户参考音频、正文、凭据和临时运行输出。第三方源码更新保留固定 revision、许可证和对照夹具。PR 使用 Conventional Commit，说明行为、兼容和验证。

## 发行

只保留 dist-workspace.toml，使用 cargo-dist 0.32.0 的原生 Cargo 构建。运行 `python3 .github/scripts/generate-release.py`、同脚本的 `--check` 和 `dist plan`。生成脚本使用固定版本 cargo-dist，再从 `dist-workspace.toml` 的 `required-host-jobs` 生成严格门禁；任何前置作业失败、取消或跳过都不能进入 host。原生 `dist generate --check` 通过 `allow-dirty = ["ci"]` 将 CI 定制交由此脚本检查。`.github/workflows/ci.yml` 在三个平台构建标准包、解压至隔离目录并执行无模型、无 CUDA 的帮助/握手检查；Mac 标准包编译全部 Metal 路径。许可证由 `.github/scripts/prepare-notices.py` 汇集到 target/third-party-licenses 并随包分发。

应用 0.7.1 使用 `talechime-v0.7.1` 标签，独立于 crates.io 库发布。上一次应用 0.6.1 的发布入口为 `talechime-v0.6.1` 标签；Rust 库另由
`talechime-libs-v0.6.1` 发布 facade 0.6.1，并复用 0.6.0 批次已发布的其余库，两类标签独立触发，不移动既有标签。发布计划生成后，CPU CI、三平台性能契约与原生安装包构建并行运行；发布前的 `release-smoke.yml` 下载实际归档，在原生平台验证帮助、
v7 握手与本地生成的同版本 shell/PowerShell 安装器，检查无模型权重及 CUDA 库。
各阶段通过后才公开 GitHub Release 并更新 Homebrew tap。

仅 main 写入 Rust 依赖缓存。手动在 main 运行 CI 时，安装测试矩阵会按目标平台为后续标签构建预热 dist 缓存。
PR 和版本标签只读取可见的缓存，未命中时正常编译。CPU、性能契约与原生打包使用独立缓存，避免不同构建配置相互挤占同一个键。
无需为每个标签额外启动预热任务。

cargo-dist 0.32.0 只有一份 Cargo feature 列表，`dist-workspace.toml` 的基础列表因此
使用 CPU 模型 feature；同文件的 `[talechime-release].macos-features` 保存 Metal 列表。
`.github/scripts/configure-release.py` 在原生构建前确定性选择并写入本次平台的 feature，
随后收集该组合的许可证并交给原生 Cargo 构建；不会调整依赖版本、模型或 CRT。
本地复现可执行 `python .github/scripts/distribution-smoke.py talechime <target>`；
脚本自动选择平台、准备 notices、构建并验证归档和安装器。平台选择会修改工作区的
`dist.features`，本地 Mac 构建结束后应恢复该列表的 CPU 基础值，再提交源码。

性能契约 CI 将证据写入 runner 临时目录中的 run ID/attempt 专属目录，避免 Cargo 缓存
恢复已存在的冻结结果。Windows 的显式 commit 预算先于 GPU 环境采集检查，
因此预算拒绝测试不要求托管 runner 安装 NVIDIA 工具。

协议库单独发布 `talechime-protocol-v*` 标签到 crates.io，应用标签使用 `talechime-v*`。CARGO_REGISTRY_TOKEN 与 HOMEBREW_TAP_TOKEN 由 GitHub Secrets 管理；Homebrew 发布到 yexiyue/homebrew-tap。正式应用标签需发布时再创建，普通验证不下载模型、不代替试听。

GNU release runner 为 Ubuntu 24.04，最低 glibc 2.39，ORT 1.31 采用原生预编译库。Mac 标准包 macOS 15+，构建设置 MACOSX_DEPLOYMENT_TARGET=15.0；Metal 探测先枚举设备，避免无 GPU 的 hosted VM 调用 Candle 0.11 构造函数时 abort。非空 HOME 可用于隔离主目录。许可收集包括 Cargo registry 依赖和 pinned ONNX Runtime 的完整 notices。

## 文档归档

使用与架构指南直接放在 `docs/`，历史验收与实验放在 `docs/records/` 的主题子目录（划分与归档规则见 [records/README.md](records/README.md)），开发知识放在 `docs/knowledge/`，原生第三方声明放在 `docs/legal/`。[文档索引](README.md)是统一入口。搬迁记录时只更新路径引用，保留验收日期、设备、未通过项及原始结论；当前行为变化写入指南和知识库。


## 仅库构建

`talechime` 默认启用 cli 与 moss-nano-candle。嵌入库用 `default-features = false` 再选择模型 feature；cli 门控 executable、clap/crossterm 与终端控制依赖。无模型库测试可运行：

```sh
cargo test --locked -p talechime --no-default-features --test library
cargo clippy --locked -p talechime --no-default-features --all-targets -- -D warnings
```

无默认 feature 的二进制构建需显式加 cli，例如 `--features cli,qwen-metal`。core 不编译播放器或 HTTP 依赖。facade 的 `playback` feature 启用默认音频设备，`cli` 自动启用它；无默认 feature 仍支持直接合成及注入播放器。

ASR 普通测试使用确定性转写和合成夹具，不下载权重；原生前端用固定整数合成波形对照独立 kaldi-native-fbank 数值。手工真实模型探针：`cargo run --release --locked -p talechime-backends --features asr --example asr_readback -- HUB_CACHE CORPUS_JSON OUTPUT_JSON`，缓存路径须为绝对路径，探针只读取已准备的固定资源。语料、模型、结果只放 Git 忽略目录；验证范围见[原生验收](records/asr/asr-readback-mainline-2026-10-09.md)。

## 固定参考验证

滚动/双参考对照探针及 narration runner 已退役。使用公共 Engine PCM API 或现有 `performance_probe`
验证固定参考合成；回读使用 `asr_readback`，输入及真实音频放忽略目录。
真实检查覆盖固定参考冷/热缓存、音色切换、取消后复用及内容完整性，单次生成的流式状态不变。
历史听感记录只作为退役策略的证据，不再提供可运行的旧命令。各模型策略见[固定参考合成](reference-synthesis.md)。
CosyVoice3 资源准备与检查见[后端说明](cosyvoice3.md)。

## Mac 性能工具契约

`cargo test --locked -p xtask` 包含 Mac 原生进程/采集测试。构建免模型 performance_probe 后设置 `TALECHIME_PERF_PROBE_BUILD` 为 build receipt 的绝对路径，再运行 `cargo test --locked -p xtask --test cancellation_cli`，才能验证实际 SIGINT/SIGTERM CLI 取消；未设置时测试仅提示跳过。Mac CI 运行相同显式流程，不下载模型。命令与平台保证见 [性能工具](performance-harness.md#mac-原生工具接线)。

## 有界真实下载诊断

`cargo run -p talechime-backends --no-default-features --example download_progress_probe -- bridge /绝对路径/独立缓存`：通过当前 Downloads Auto 通道下载固定 MOSS Realtime 权重，120 秒后取消，不加载模型。`http` 强制 HTTP，`xet` 优先 Xet 且不回退，`raw` 查看 hf-hub 直接事件。日志不输出令牌或签名 URL，额外记录是否发生 HTTP 回退。缓存须与用户正在下载的缓存分开。普通测试不联网。

工作区用 `hf-hub` 别名固定 crates.io 的 `hf-hub-multi`。升级时同步核对 [来源和测试](knowledge/hf-hub-fork.md)、Git 对象表和宿主锁文件。下载客户端在独立仓库通过标签发布。

Xet 的文件进度为零不代表网络没收到数据；真实对照、小批量实验命令与镜像重定向问题见 [Xet 与镜像诊断](records/downloads/xet-mirror-diagnosis-2026-11-05.md)。

`DownloadOptions { connections: 2, ..Default::default() }` 默认 Auto；通过 `transport: DownloadTransport::Http` 可强制 HTTP。并发（1–4）表示每文件缺失范围任务数；Xet 自行并发获取压缩块。诊断末尾可传连接数、秒数和字节预算。回归命令：`cargo test -p talechime-backends --no-default-features --lib --test downloads_hf_local --test downloads_parallel`。最新行为与真实下载见[Auto 验证](records/downloads/xet-auto-fallback-2026-11-05.md)。


文本前端、语言条件或分段改变已保存语音的语义而权重不变时，更新 backends 的
`TEXT_SEMANTICS_REVISION`；宿主应冻结 `ResolvedModel::revision()` 和
`text_semantics_revision()`。资源升级仍更新所属模型/配方 revision，不能只改共享
算法常量代替资源完整性身份，也不为了算法修正复制相同权重。

工作区内的示例名称须保持唯一；`cargo doc --workspace --examples` 将所有示例写入同一输出目录，同名示例会冲突。云语音示例使用供应商前缀（例如 `fish_synthesize`、`heygen_synthesize`）。

## GPU 引擎交付

独立的 [talechime-gpu](../crates/talechime-gpu/Cargo.toml) 不发布到 crates.io，也不进入 CLI 的 cargo-dist 安装包。分别只启用它的 `cuda` 或 `cudnn` feature。[GPU engine](../.github/workflows/gpu-engine.yml) 在手动运行或向 `gpu-build/**` 分支推送时独立构建。默认只产生 Actions 归档。仅在获准交付组件时，从 main 手动选择 publish，生成 `gpu-<完整提交>` 预发布和 GitHub 构建证明，不改变 CLI 的 Latest。每个平台和目标架构各一份 ZIP，包含普通 CUDA 程序、可选 cuDNN 程序、licenses.zip 和 component.json。主机使用系统动态库。任何产物缺失都不能声称支持对应设备。

运行 `cargo test --locked -p talechime --no-default-features --features isolated,asr,kokoro --lib` 验证本地协议。运行 `python3 -B -m unittest discover -s .github/scripts -p test_gpu_engine.py` 验证工具链和动态依赖检查。协议 v4 的合成响应使用二进制管道，不能经过文本转码。协议变化同步更新 SDK 和消费端锁定版本。真实显卡上需分别验证普通 CUDA、缺 cuDNN 和可用 cuDNN 的模型探测与合成。
