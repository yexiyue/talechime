# 2026-12-31 · 三模型融合算子与本地 Vulkan

首次在正式模型库和本地适配器中启用，来源固定为
[Candle 0.11.1 的 9d8617ea](https://github.com/yexiyue/candle/commit/9d8617ea724b4cb0d057433cdb1de20e757c53e6)。
本次没有发版。性能探针的历史结果不代表正式流式交付速度。

## 2027-01-01 · 固定 Windows 优化版本

工作区固定来源已更新到 [89cc2e5d](https://github.com/yexiyue/candle/commit/89cc2e5d7737d12bed45f4ffdbe28e39d7bf3922)。
此前 Windows 测试依赖本地补丁和构建开关，其他机器只拉取 TaleChime 会遗漏采样和残差算子。
现在直接由模型的 Vulkan feature 编译，运行时仍检查设备能力。跨工作区接入见[开发指南](../../development.md)。
[RTX 5070 长句记录](../../records/tts-core/rtx5070-vulkan-decoder-2027-01-01.md)对应清理前的测试。
Qwen 跨帧重放存在输出漂移，保持默认关闭。Metal 性能和音质需在 Mac 上独立验证。

## 模型选择

| 本地 feature | 适用范围 | 模型实现 |
| --- | --- | --- |
| `qwen-vulkan` | Qwen3-TTS CustomVoice 与 Base | [注意力与投影](../../../crates/qwen3-tts/src/models/transformer.rs)、[码本求和](../../../crates/qwen3-tts/src/models/code_predictor.rs)、[采样和重复惩罚](../../../crates/qwen3-tts/src/generation/sampling.rs)。保留 CUDA Graph，普通合成与流式共享采样入口。 |
| `voxcpm-vulkan` | VoxCPM2 2B Q8_0，原始 BF16 实验模型仍限 CUDA | [分组注意力](../../../crates/voxcpm/src/attention.rs)、[前馈与旋转位置编码](../../../crates/voxcpm/src/transformer.rs)、[音频卷积与 Snake](../../../crates/voxcpm/src/codec.rs)。保留量化权重和非末端缓存窗口的掩码语义。 |
| `omnivoice-vulkan` | OmniVoice 0.6B | [注意力](../../../crates/omnivoice/src/stage0_qwen3.rs)、[置信度与 token 更新](../../../crates/omnivoice/src/stage0_model.rs)和[解码](../../../crates/omnivoice/src/stage1_model.rs)。默认 GPU 主干 F16，音频解码 F32。 |

三个模型的 Metal 和 CUDA 开关继续沿用原名，适用的计算图共用 fork 的算子。CPU 和不支持的布局保留常规计算路径。
Vulkan 仅在指定模型启用，按 ordinal 0 选卡。系统需有加载器及硬件驱动，macOS 需要 MoltenVK 等实现。
不把 Vulkan 软件 CPU 设备计为可用加速器。探测成功只表明设备可初始化，显存、各算子及输出仍需按机型验证。

## 构建和选择

```sh
features=cli,qwen-vulkan,voxcpm-vulkan,omnivoice-vulkan
cargo build --release --locked -p talechime --no-default-features --features "$features"
target/release/talechime models --json
target/release/talechime --backend omnivoice --model 0.6b --tts-device vulkan chapter.txt
```

Rust 宿主选择相同的模型 feature 后可指定 `talechime::Device::Vulkan`。
JSON Lines v7 的设备值为 `"vulkan"`。旧客户端若穷举设备值需要更新。通过
`compiled_devices` 确认编译选择，通过 `available_devices` 确认当前设备。显式指定不可用设备时在加载前报错。
自动选择和自动校准仍使用原候选，语音设计也需显式选择。独立 GPU 引擎继续负责 CUDA。

外层 Cargo 工作区要复制[根清单](../../../Cargo.toml)的四条 patch 并刷新锁文件。
不要混用 registry 的同版 Candle 或旧的 Metal 补丁。[发布范围和许可归属](../../legal/candle/SOURCE.md)。
切换实现后重新校准。合成缓存身份包括运行时版本及设备，VoxCPM2 编码缓存还区分设备位置，避免不同后端共用同精度但数值不同的参考特征。保留原始音频和模型 revision。

## 验证记录

Apple M4 Pro，macOS 26.6.2，Metal 与 MoltenVK 1.4.2。使用当前工作区源码和锁定依赖。
在单独的应用目录和 Hub 缓存中运行 [performance_probe](../../../crates/talechime-backends/examples/performance_probe.rs)，通过注册表校验文件、加载正式适配器、消费 PCM 到完成。Release 禁用 LTO。每个样本一次测量，后台有编译和下载，记录功能结果与音频时长，不据此比较速度。

| 文本均为「你好，欢迎使用织声。」 | Vulkan 音频 | Metal 音频 |
| --- | ---: | ---: |
| Qwen 0.6B CustomVoice，Vivian，seed 42 | 2.21 秒 | 2.37 秒 |
| OmniVoice 0.6B，narrator，seed 42，自动语言 | 1.63 秒 | 1.62 秒 |
| OmniVoice 同条件，显式 `language=zh` | 1.57 秒 | 1.64 秒 |
| VoxCPM2 2B Q8_0，固定参考，seed 7330414270409262323 | 2.37 秒 | 2.38 秒 |

VoxCPM2 的两份 GGUF 通过模型清单 SHA-256 校验。参考音频为 7.04 秒、16 kHz 单声道，原始 F32LE 的 SHA-256 为 `98c5bf32d47e040969fd142b34728856d5dff0761d5eb646a1d48b0cdc083bb2`，带固定转写。两个后端都以 EOS 结束并输出 48 kHz 音频。参考录音和生成文件不入库。

以上八份输出的浮点 PCM 均有限，PCM16 非静音，产物摘要校验通过。Qwen 和 VoxCPM2 由原生流式入口输出，OmniVoice 按语义段输出。另用
`NOVEL_TTS_PROBE_CANCEL=1` 运行 native_probe，两个模型在 Vulkan 收到首段 PCM 后丢弃流，下一次请求正常完成。
本次 OmniVoice 短句自动语言时两个后端均读为粤语，指定 `zh` 后均为普通话。保留自动语言默认值。
听感不代表其他文本、音色和种子。尚未完成针对朦胧感的盲听验收，跨后端自回归样本也不要求逐位相同。

通过格式、Clippy、严格 rustdoc，以及 CPU、三组单模型 Vulkan、全 Vulkan、Metal、Metal 与 Vulkan 混合构建。CPU 组合通过 449 项测试，Metal 与 Vulkan 混合组合通过 467 项，纯 Vulkan 的 facade 与 backends 库、二进制、示例和集成测试通过 184 项。各组合用例有重叠，忽略项不计入。25 项 CI 脚本测试通过。单独运行了需要真机的无权重测试：

```sh
cargo test --locked -p talechime-voxcpm -p talechime-omnivoice --no-default-features \
  --features talechime-voxcpm/vulkan,talechime-omnivoice/vulkan --lib vulkan -- --ignored --test-threads=1
```

将 `VK_DRIVER_FILES` 和 `VK_ICD_FILENAMES` 临时设为不存在的路径后，模型列表保留 CPU、Metal，显式 Vulkan 请求返回不可用。
桌面宿主 Rust 库通过锁定依赖检查，未添加桌面 Vulkan 设置入口。未覆盖原生 AMD、NVIDIA CUDA、Windows/Linux 驱动、独立引擎或正式安装包验收。
