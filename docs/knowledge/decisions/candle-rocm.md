# Windows Radeon 独显的 ROCm 实验构建

2027-01-01。适用于两个仓库的 `feat/gpu-inference` 分支。基线为 TaleChime `a290acd` 和 Candle `f507043e`，与 Windows 的 `perf/rtx-vulkan` 分开。TaleChime 根补丁和锁文件统一使用 [Candle 3e26ed85](https://github.com/yexiyue/candle/blob/3e26ed850955bc4292c446e8f07fa0192bcbf449/rocm/README.md)。外部宿主需要在自己的工作区同步根补丁。

## 构建与排错

1. 在 Windows 11 x64 的开发者 PowerShell 中安装同一套 AMD HIP SDK，确认 `ROCM_PATH` 指向它。用 hipInfo 核对目标独显的序号和 gfx。不要把核显序号或示例架构直接当作独显配置。
2. 使用同一 SDK 和编译目标，按上方 Candle 指南在锁定提交构建 `candle-rocm-probe.exe`，设定同样的 SDK、架构与序号，先跑 hip、rocblas 子进程和设备测试。保留指向探针的绝对路径变量 `$probe`。
3. 切到本仓库根目录。将下面的架构和序号替换为实测值。为 ROCm 单独设置构建与缓存目录。

```powershell
Remove-Item Env:CANDLE_ROCM_CHECK_ONLY -ErrorAction SilentlyContinue
$env:HIP_PATH = $env:ROCM_PATH
$env:PATH = "$env:ROCM_PATH\bin;$env:PATH"
$env:CANDLE_ROCM_ARCHS = "gfx1100"
$env:TALECHIME_ROCM_DEVICE = "0"
$env:CARGO_TARGET_DIR = Join-Path $PWD "target-rocm"
$env:CANDLE_CACHE_DIR = Join-Path $env:CARGO_TARGET_DIR "cache"
$models = "qwen-rocm,voxcpm-rocm,omnivoice-rocm"
cargo build --locked --release -p talechime --no-default-features --features "cli,$models"
if ($LASTEXITCODE) { throw "CLI build failed" }
cargo build --locked --release -p talechime-backends --example native_probe --no-default-features --features $models
if ($LASTEXITCODE) { throw "native_probe build failed" }
$release = Join-Path $env:CARGO_TARGET_DIR "release"
Copy-Item $probe $release
Copy-Item $probe "$release\examples"
& "$release\examples\native_probe.exe" --identity
```

协议 v7 增加显式设备 `rocm`，命令行使用 `--tts-device rocm`。Auto 不会选择 ROCm。序号默认 0，进程首次读取后固定。切换适配器或 SDK 时重启进程。特性可按模型单独启用。标准安装包不包含 AMD 库。缺 HIP DLL 时 Windows 可能在程序启动前报错，先核对 SDK 和 PATH。缺架构时重新编译。缺探针或 rocBLAS 试算未通过时，矩阵运算使用同设备 HIP 路径。算子执行失败时检查错误，勿将失败的请求计入性能样本。回滚时退出实验程序，换回原先的二进制和对应缓存目录即可。

## 验证范围

- Candle 负责 HIP 设备、存储、量化、内核与 rocBLAS 分派。CUDA 和 HIP 共用 SwiGLU、Snake、RoPE 和逐通道卷积的数学逻辑。直接接入 hipBLASLt、MIOpen 的决定留待同卡实测。
- TaleChime 负责显式设备选择、缓存身份和模型接线。Qwen3-TTS 接入采样和码本求和，VoxCPM2 接入 Q8_0、KV 和残差归一化，OmniVoice 接入注意力及置信度计算。非默认采样、随机数生成和重新量化等路径仍可能访问主机。
- Apple Silicon 上完成 Rust 类型检查、CPU 回归和部分融合算法的主机模拟。无 SDK 时仅可用 `CANDLE_ROCM_CHECK_ONLY=1` 检查 Rust 代码，该模式跳过 HIP 编译和链接。Windows Core SDK 10.2.0 构建机已验证 HIP 编译、链接、DLL 加载与不匹配目标拒绝。独显计算、取消恢复、音质与性能待验，见[Windows 记录](../../records/tts-core/gpu-inference-windows-2027-01-01.md)。

## 真机验收

准备已验证的本地资源。调用格式为 `native_probe.exe backend application-data-root output.wav rocm text voice`。可用 `TALECHIME_PROBE_REPEATS` 指定次数。逐轮 JSON 的 `rocm` 字段记录 HIP 提交、rocBLAS 调用、显式同步和双向传输字节。同步复制不计入显式同步。诊断时可临时开启 `CANDLE_ROCM_TRACE=1`，计时前关闭。流结束不能证明模型自然终止，需另核对模型结束原因。

按[验收规格](../../../openspec/changes/add-rocm-tts-backend/specs/tts-rocm-integration/spec.md)在同一张 Radeon 上分别构建 Vulkan 与 ROCm，短句、长句各按 ABBA 交替，单列冷启动，每个进程冷启动后预热两次，ABBA 三轮各测六次。两端核对权重摘要、精度、采样参数与种子 42。Qwen3-TTS 使用 0.6B CustomVoice 的 Vivian，OmniVoice 0.6B 使用 narrator 和 zh。VoxCPM2 2B Q8_0 必须核对固定授权参考音频的 SHA-256、转写与续写状态，缺失时停止该项验收。

在 Windows 上分别构建 Vulkan、ROCm，使用不同的目标和缓存目录。指定 ROCm 时需要与构建一致的 DLL。联合构建将 `$models` 设为 `qwen-rocm,voxcpm-rocm,omnivoice-rocm,qwen-vulkan,voxcpm-vulkan,omnivoice-vulkan`，也需在进程启动前部署 HIP DLL。只用 CPU 或 Vulkan 时选不带 ROCm 的产物。

[自然结束对照脚本](../../../scripts/perf/radeon_pair.py)需要 Python 3.10+、vulkaninfo、锁定版本的两个 native_probe 和 ROCm 同目录探针。先用 `candle-rocm-probe.exe list` 和 `vulkaninfo` 确认同一独显。示例变量分别指向探针、独立数据根、各自已准备同一 Hub 权重的 HOME、实测序号和不存在的本地输出目录。

```powershell
python scripts/perf/radeon_pair.py --vulkan $vkProbe $vkData --rocm $hipProbe $hipData --vulkan-home $vkHome --rocm-home $hipHome --ordinal $ordinal --model voxcpm --text long --out $out
```

脚本要求 AMD 独显、有唯一 PCI 地址对应和有效 UUID。缺任何证据即停止。支持 qwen、voxcpm、omnivoice 和 short、long。Vox 开始前校验原始 WAV 与转写摘要。两份数据目录须预先验证相同来源的权重，独立准备参考，禁止复用旧派生特征。保留每侧冷运行、两次预热和六次热运行的 WAV 与 JSONL。汇总采用最近秩 P95。脚本只覆盖常驻自然合成，硬件缺失时仅验证了拒绝路径和统计单元测试。校准、固定帧、利用率和人工复听需独立记录。

分别记录等工作量与自然结束的首包、RTF、显存峰值和传输，测试取消后的复用。另用固定声码解码和匿名配对试听检查音色、吐字与尾部完整性。未完成的证据见[任务清单](../../../openspec/changes/add-rocm-tts-backend/tasks.md)。权重、样音和原始日志留在仓库外。
