# 2026-12-31 · 三模型融合算子与本地 Vulkan

首次在正式模型库和本地适配器中启用，来源固定为
[Candle 0.11.1 的 9d8617ea](https://github.com/yexiyue/candle/commit/9d8617ea724b4cb0d057433cdb1de20e757c53e6)。
本次没有发版。性能探针的历史结果不代表正式流式交付速度。

## 2027-01-01 · 固定 Windows 优化版本

Windows 分支当时固定到 [89cc2e5d](https://github.com/yexiyue/candle/commit/89cc2e5d7737d12bed45f4ffdbe28e39d7bf3922)。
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
Vulkan 仅在指定模型启用，使用逻辑序号 0，物理绑定见下文 UUID 配置。系统需有加载器及硬件驱动，macOS 需要 MoltenVK 等实现。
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
普通 Auto 和语音设计保留原策略。显式后端不会被校准结果覆盖。独立 GPU 引擎继续负责 CUDA。

外层 Cargo 工作区要复制[根清单](../../../Cargo.toml)的四条 patch 并刷新锁文件。
不要混用 registry 的同版 Candle 或旧的 Metal 补丁。[发布范围和许可归属](../../legal/candle/SOURCE.md)。
切换实现后重新校准。合成缓存身份包括运行时版本及设备，VoxCPM2 编码缓存还区分设备位置，避免不同后端共用同精度但数值不同的参考特征。保留原始音频和模型 revision。

## 本地校准和验收

2027-01-01 的实现固定到 [Candle f507043e](https://github.com/yexiyue/candle/commit/f507043e3a644f7088f0e33061b4d678d81e0722)。设备按物理 UUID 和能力绑定。多卡机器可在进程启动前设置 `CANDLE_VULKAN_DEVICE` 为 `uuid:` 加 32 位十六进制标识，或唯一匹配的设备名子串。后者只适合当前机器。无唯一身份时允许显式默认推理，无法持久化调优。设备丢失后终止当前请求，该进程隔离故障设备。

先备好本地模型与获授权的参考音色。使用和实际合成一致的构建、模型目录及缓存根。关闭占用该卡的推理进程，逐条执行。Windows RTX 对照需在有 CUDA 工具链的机器上同时编入对应 CUDA feature，macOS 对照使用 Metal。只编入 Vulkan 时首选对照可能是 CPU。核显与独显分别启动新进程，明确核对对照设备。

```sh
cargo build --locked --release -p talechime --no-default-features --features cli,qwen-vulkan,voxcpm-vulkan,omnivoice-vulkan,qwen-cuda,voxcpm-cuda,omnivoice-cuda
target/release/talechime calibrate-vulkan --backend qwen --model 0.6b-customvoice --voice vivian
target/release/talechime calibrate-vulkan --backend omnivoice --model 0.6b --voice narrator
target/release/talechime calibrate-vulkan --backend voxcpm --model 2b-q8_0 --voice custom:fixed
```

`custom:fixed` 需替换成已安装的固定参考 ID。可通过 `--model-dir` 指定资源根。库入口为 `ResolvedModel::calibrate_vulkan`，与 CLI 共用本地适配器。入口校验本地文件，不负责下载。整个作业限时 30 分钟，在批次边界响应中断。进度走 stderr，报告走 stdout。不要并行运行多个基准。

1. 用内置长短句和 seed 42 收集投影形状，OmniVoice 固定普通话。Candle 按估算运算量和出现次数选择至多五组半精度投影，独立检查输出、预热并交替计时。搜索上限为 30 秒、200 次运行额度、128 MiB 估算工作空间。注意力、融合算子与卷积按能力和布局分派。
2. 有有效候选才对照默认 Vulkan 计划。每档预热后两轮 ABBA，保留四次热样本。至少一档 RTF 改善 5%，另一档退化不超过 3%，首段退化不超过 10%。固定样本的 PCM 必须完全一致。显式 Vulkan 无记录时走安全默认计划。
3. 独立对照当前 Auto 实际选择的后端。两档生成时间均至少节省 15%，RTF 不得退化，首段退化不超过 10%。不匹配的 PCM 标记为 `review_required`。查看 `plan_comparison`、`auto_comparison` 和 `published`，仅有候选文件不能改变选卡。峰值为整个 Vulkan 上下文的分配高水位，包括同时常驻的对照实例。停止标记来自适配器的正常完成约束。
4. `prepare` 与 `load_existing` 使用同一决策。仅 Auto 且 `PrepareOptions.calibrate` 开启时读取自动资格。普通请求不触发 Vulkan 搜索。运行中不替换快照，不跨后端重发音频。

缓存根下的 `vulkan-tuning-v1` 存放不可变算子快照，`vulkan-calibration-v1` 保存按模型和条件原子替换的验收引用。驱动、精度、参考、计划或对照条件变化需要重新校准。编译缓存与两者独立。清理性能缓存前先停止校准，保留原始模型与参考音色。损坏或不匹配的记录不参与选择。

[本轮记录](../../records/tts-core/portable-vulkan-macos-2027-01-01.md)列出真机覆盖和未决事项。以下为早期版本结果。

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

## 2027-01-01 · Windows Radeon 半精度与计划身份

[RX 9060 XT 实测](../../records/tts-core/radeon-gfx1200-2027-01-01.md)发现 packHalf2x16 与最近偶数舍入不一致。Candle 1043dff9 在逻辑设备实际执行动态输入探针，必要时改用整数舍入，计划身份包含探测结果。模型修订与设备相同也不能直接沿用此前的调优记录。校准后用 native_probe 的 accepted_vulkan_plan 复核实际加载，缺失时不得算作已使用候选。

## 2027-01-02 · 仅校准显式 Vulkan

在 RX 9060 XT 上，显存可以容纳候选，系统只有约 15 GiB 可用物理内存总量。另载入 Auto 的 CPU 模型时可用内存一度降到 594 MiB，测试保护中止。复测使用 `calibrate-vulkan --vulkan-only` 或 `ResolvedModel::calibrate_vulkan_plan`。该模式仍保留形状采集、隔离调优、同设备默认与候选比较和逐样 PCM 门槛，跳过 Auto 的模型准备与比较。它不能决定 Auto 的优先级，也不覆盖包含 Auto 资格的旧记录。候选未改变时没有第二组计划成绩。需要评估 Auto 的环境继续用完整校准。

`compared_auto=false` 时 `preferred` 和 `auto_comparison` 均为空。仅当 `published=true` 且探针复核实际加载同一计划，才记录为生效。详见[三机与 Radeon 复测](../../records/tts-core/radeon-gfx1200-abba-2027-01-02.md)。

## 2027-01-02 · 超出融合注意力上限的批量半精度乘法

在 RX 9060 XT 上单独复测 OmniVoice 校准长句的第二句，键数为 267。现有融合路径的上限为 256。额外诊断抓到 1792 次 F16 矩阵乘法主机回退，整次合成累计下载约 20.8 GiB。此数为传输量，不能解释为驻留显存。

[手动注意力](../../../crates/omnivoice/src/stage0_qwen3.rs)中每个头使用各自的 K 和 V。固定修订的 [shaders::matmul](https://github.com/yexiyue/candle/blob/040a989ddf569d65757e6bf844d0b03ba6b502ba/candle-core/src/vulkan_backend/shaders.rs) 与 [act_matmul](https://github.com/yexiyue/candle/blob/040a989ddf569d65757e6bf844d0b03ba6b502ba/candle-core/src/vulkan_backend/qgpu.rs) 要求两边为 F32。投影用的 dense_matmul 要求右侧矩阵在批次维上共享，不能处理这种按头变化的右操作数。上述路径都不适用时，会在[存储层](https://github.com/yexiyue/candle/blob/040a989ddf569d65757e6bf844d0b03ba6b502ba/candle-core/src/vulkan_backend/mod.rs)回读操作数。仅降低小算子门槛无法补齐该能力。下一轮应单独验证通用的批量半精度乘法与掩码布局，逐层比较打分、归一化、声码和波形。扩宽融合路径改变了输出，因此本轮保留原有上限。
