# 2026-12-26 · 推理环境和音频依赖

本记录适用于开发工作区，取代工具链笔记中 Candle 0.11.0、ORT rc.13、Rust 1.89 的选型。旧平台数据仍只代表当时的实现。

- Rust 1.99 与发布构建保持一致。直接依赖以工作区清单和锁文件为准。只对直接依赖选择新版本，避免覆盖第三方包声明的兼容范围。
- Candle 0.11.1 使用 [固定补丁](../../legal/candle/SOURCE.md)。外层宿主必须重复四条 patch。仅修改 TaleChime 无法让 Cargo 在宿主里选择同一来源。
- ORT 2.0.0-rc.15 的 Environment 每个进程只允许构建一次，销毁后也不能重新创建。模型与宿主都通过 [talechime-ort](../../../crates/talechime-ort/src/lib.rs) 创建 builder。进程只共享环境，模型单独配置 CPU、线程数、输入、取消和生命周期。宿主不要再次调用 ort::init。原生库 1.31.0 和 API 21 的选择相互独立。
- Tokenizers 1.x 直接读取既有模型文件，特殊标记按真实词表 ID 检查。分词、文本归一化及采样可能改变生成值，统一提升为 official-backend-text-v4。旧质量记录和已存音频不能自动视为新执行结果。SenseVoice 和 Qwen 回读身份分别包含新的依赖版本。
- ASR 和音色参考共用交错 PCM 转换。ASR 向上取整以覆盖末帧，参考音频按最近帧取整。Qwen 的质量档位和模型专用的变换保留在自己的实现中。Rodio 仅由播放层持有。ZIP 文件名解码失败按无效包返回。

macOS ARM 使用无权重测试、隔离特性编译和桌面宿主编译验证。需要分别验证平台链接、真实设备播放、GPU 推理及端到端听感，不能由 CPU 测试推导。

## 2026-12-26 · Apple Silicon 发布链接

0.8.0 的 macOS 15 dist 构建在最终链接时找不到 `___isPlatformVersionAtLeast`。ORT 1.31 的 CoreML 静态对象调用此函数，Rust 的 `-nodefaultlibs` 省略了 Clang 默认运行库。由 [共享运行时](../../../crates/talechime-ort/build.rs) 从当前 Xcode 获取资源路径并链接 clang_rt.osx，避免各个宿主分别补参数。最小 C 程序在相同链接参数下复现，补库后运行成功；本机普通 Rust 测试原先也能通过，不能替代发布包链接。修复后共享环境测试已在 Apple Silicon 的 dist 配置通过。

## 独立推理与可选依赖

2026-12-29，Windows 和 Linux 桌面宿主需要生成可编辑音频。播放协议没有音频输出，复用其会话会把播放完成与生成完成混在一起。采用[独立推理接口](../../architecture.md#独立推理)，共用模型注册与加载。Candle 0.11.1 通过 cudarc 动态链接，启用 IndexTTS 的 cuDNN 会将额外依赖并入整个进程，因此从普通 GPU 组合排除。已在 macOS 用 CPU 构建验证帧、设备过滤与音频文件往返。未验证 Windows/Linux 多模型 GPU 推理。

2026-12-29，IndexTTS 2.5 在 CUDA 设备可打开时仍可能因延迟加载的 cuDNN 组件失败。沿用 Candle 02188fc 与 cudarc 0.19.10 的 indextts-cuda-cudnn 组合，在[适配器](../../../crates/talechime-backends/src/indextts/runtime.rs)执行小型 F32 卷积并核对同步回读。普通 cuda-tts 不增加依赖。macOS 下后端 CPU 测试 67 项通过、1 项忽略，卷积基准值通过。Windows 和 Linux 上的 cuDNN 加载、真实克隆及吞吐未验。

2026-12-29，试构建 v2 移除了宿主自定义回调。首发组件使用协议 v3，增加资源与文本修订检查并移除外部音色库路径。引擎提供预编译程序，加载模型后返回能力和回读状态。候选音色在私有目录按资产摘要核对，合成使用已规划文本、风格、种子与验证选项。引擎不解析宿主业务标识。系统动态库不包含 Candle 专用内核，编译留在引擎仓库。[交付流程](../../development.md#gpu-引擎交付)区分构建、发布与真机验收。

2026-12-29，cargo-dist 0.32.0 在同一 crate 内即使有 required-features 也把两个程序列入 CLI 安装计划。将 [talechime-gpu](../../../crates/talechime-gpu/Cargo.toml) 拆成非发布 crate 后，重新执行 `dist plan --tag talechime-v0.8.1 --output-format=json`，三个平台均只列出 CLI。GPU 归档另外携带该平台 CUDA、cuDNN 组合的许可证。

2026-12-30，Windows 独立推理 v3 在模型已返回 PCM 后报告 OutputFailed。旧错误合并了采样验证、创建 WAV、写入和提交文件，无法定位具体系统调用。v4 用同一私有管道交接结果，避免成功生成后再次依赖文件系统。保留参考暂存和样本检查，区分音频格式与预算错误。macOS 的 [管道回归](../../../crates/talechime/src/isolated/audio.rs)覆盖分块、小端、帧边界与损坏响应。Windows、Linux 实机 GPU 仍待验证。
