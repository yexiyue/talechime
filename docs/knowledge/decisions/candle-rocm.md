# Windows Radeon 独显的 ROCm 实验构建

2027-01-02 更新。适用于两个仓库的 `feat/gpu-inference` 分支。2027-01-02 同卡对照的旧版基线为 TaleChime `fc84f0e5` 和 Candle `1043dff9`。TaleChime 根补丁和锁文件统一使用 [Candle 4c273d3c](https://github.com/yexiyue/candle/blob/4c273d3c8608ae343cff87d158601b4239b73561/rocm/README.md)。外部宿主需要在自己的工作区同步根补丁。

## 构建与排错

1. 在 Windows 11 x64 的开发者 PowerShell 中安装同一套 AMD HIP SDK，确认 `ROCM_PATH` 指向它。用 hipInfo 核对目标独显的序号和 gfx。不要把核显序号或示例架构直接当作独显配置。
2. 使用同一 SDK 和编译目标，按上方 Candle 指南在锁定提交构建 `candle-rocm-probe.exe`，设定同样的 SDK、架构与序号，先跑 hip、rocblas 子进程和设备测试。保留指向探针的绝对路径变量 `$probe`。
3. 切到本仓库根目录。将下面的架构和序号替换为实测值。为 ROCm 单独设置构建与缓存目录。

```powershell
Remove-Item Env:CANDLE_ROCM_CHECK_ONLY -ErrorAction SilentlyContinue
$env:HIP_PATH = $env:ROCM_PATH
$env:PATH = "$env:ROCM_PATH\bin;$env:PATH"
$env:CANDLE_ROCM_ARCHS = "gfx1200"
$env:TALECHIME_ROCM_DEVICE = "1"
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

协议 v7 增加显式设备 `rocm`，命令行使用 `--tts-device rocm`。Auto 不会选择 ROCm。序号默认 0，进程首次读取后固定。切换适配器或 SDK 时重启进程。特性可按模型单独启用。标准安装包不包含 AMD 库。缺 HIP DLL 时 Windows 可能在程序启动前报错，先核对 SDK 和 PATH。缺架构时重新编译。默认策略下缺探针或 rocBLAS 试算未通过时，矩阵运算使用同设备 HIP 路径。强制 CANDLE_ROCM_GEMM=rocblas 则拒绝这次加载。算子执行失败时检查错误，勿将失败的请求计入性能样本。回滚时退出实验程序，换回原先的二进制和对应缓存目录即可。

## 验证范围

- Candle 负责 HIP 设备、存储、量化、内核与 rocBLAS 分派。CUDA 和 HIP 共用 SwiGLU、Snake、RoPE 和逐通道卷积的数学逻辑。直接接入 hipBLASLt、MIOpen 的决定留待同卡实测。
- TaleChime 负责显式设备选择、缓存身份和模型接线。Qwen3-TTS 接入采样和码本求和，VoxCPM2 接入 Q8_0、KV 和残差归一化，OmniVoice 接入注意力及置信度计算。非默认采样、随机数生成和重新量化等路径仍可能访问主机。
- Apple Silicon 上完成 Rust 类型检查、CPU 回归和部分融合算法的主机模拟。无 SDK 时仅可用 `CANDLE_ROCM_CHECK_ONLY=1` 检查 Rust 代码，该模式跳过 HIP 编译和链接。Windows Core SDK 10.2.0 构建机已验证 HIP 编译、链接、DLL 加载与不匹配目标拒绝。此前仅验证 gfx1100 离线构建，见[Windows 记录](../../records/tts-core/gpu-inference-windows-2027-01-01.md)。

- [RX 9060 XT 实测](../../records/tts-core/radeon-gfx1200-2027-01-01.md)补充 gfx1200 的计算证据与 Vulkan 舍入修复。系统目录的旧 HIP 运行库可能优先于 PATH。使用专用目录放置匹配的运行库和可执行文件，保留 SDK 布局与许可，启动时复核探针报告的版本。

## Windows 临时缓冲复用

[同卡对照](../../records/tts-core/radeon-gfx1200-abba-2027-01-02.md)覆盖三模型、两种句长、默认 Vulkan、纯 HIP 和 rocBLAS。ROCm 在模型端继续使用原来的设备接口。Candle 仅在同一设备实例及同一有序流上复用同字节数的短期存储。Windows 的默认路径需支持流序分配、同步时不修剪、内存池保留阈值至少 32 MiB。每个设备缓存上限 32 MiB、256 块，单块最多 4 MiB。同步和显存不足时会清空复用缓存。驱动池与库工作区还会单独占用显存。

若显存紧张或怀疑复用导致输出变化，在启动前设置 `CANDLE_ROCM_REUSE=0` 并用新进程复测。对比同一模型与同一输入的每轮 WAV 摘要、结束原因及释放失败计数。切换 Candle 修订后重新生成参考特征，不搬运旧缓存。显式同步次数未覆盖阻塞复制。定位重复的 CPU 回退请单独采样，保留无诊断开销的正式计时组。

## 真机验收

准备已验证的本地资源。调用格式为 `native_probe.exe backend application-data-root output.wav rocm text voice`。可用 `TALECHIME_PROBE_REPEATS` 指定次数。逐轮 JSON 的 `rocm` 字段记录 HIP 提交、rocBLAS 调用、显式同步和双向传输字节。同步复制不计入显式同步。诊断时可临时开启 `CANDLE_ROCM_TRACE=1`，计时前关闭。流结束不能证明模型自然终止，需另核对模型结束原因。

按[验收规格](../../../openspec/changes/add-rocm-tts-backend/specs/tts-rocm-integration/spec.md)在同一张 Radeon 上分别构建 Vulkan 与 ROCm，短句、长句各按 ABBA 交替，单列冷启动，每个进程冷启动后预热两次，ABBA 三轮各测六次。两端核对权重摘要、精度、采样参数与种子 42。Qwen3-TTS 使用 0.6B CustomVoice 的 Vivian，OmniVoice 0.6B 使用 narrator 和 zh。VoxCPM2 2B Q8_0 必须核对固定授权参考音频的 SHA-256、转写与续写状态，缺失时停止该项验收。

在 Windows 上分别构建 Vulkan、ROCm，使用不同的目标和缓存目录。指定 ROCm 时需要与构建一致的 DLL。联合构建将 `$models` 设为 `qwen-rocm,voxcpm-rocm,omnivoice-rocm,qwen-vulkan,voxcpm-vulkan,omnivoice-vulkan`，也需在进程启动前部署 HIP DLL。只用 CPU 或 Vulkan 时选不带 ROCm 的产物。

[自然结束对照脚本](../../../scripts/perf/radeon_pair.py)需要 Python 3.10+、vulkaninfo、锁定版本的两个 native_probe 和 ROCm 同目录探针。先用 `candle-rocm-probe.exe list` 和 `vulkaninfo` 确认同一独显。示例变量分别指向探针、独立数据根、各自已准备同一 Hub 权重的 HOME、实测序号和不存在的本地输出目录。

```powershell
python scripts/perf/radeon_pair.py --vulkan $vkProbe $vkData --rocm $hipProbe $hipData --vulkan-home $vkHome --rocm-home $hipHome --ordinal $ordinal --model voxcpm --text long --out $out
```

脚本要求 AMD 独显、有唯一 PCI 地址对应和有效 UUID。缺任何证据即停止。支持 qwen、voxcpm、omnivoice 和 short、long。Vox 开始前校验原始 WAV 与转写摘要。两份数据目录须预先验证相同来源的权重，独立准备参考，禁止复用旧派生特征。保留每侧冷运行、两次预热和六次热运行的 WAV 与 JSONL。汇总采用最近秩 P95。单段且均以 EOS 结束的 Qwen 同帧、Vox 同块样本达到五对时另列统计。Omni 的目标长度无法证明实际计算量。校准、固定帧、利用率和人工复听需独立记录。

分别记录等工作量与自然结束的首包、RTF、显存峰值和传输，测试取消后的复用。另用固定声码解码和匿名配对试听检查音色、吐字与尾部完整性。未完成的证据见[任务清单](../../../openspec/changes/add-rocm-tts-backend/tasks.md)。权重、样音和原始日志留在仓库外。

## 对照与离线报告

1. 用空的应用缓存跑默认组。按进程指定 `CANDLE_ROCM_GEMM=hip` 或 `rocblas`，每组分别运行同卡配对脚本，使用不同输出目录，切换时保持同一权重与固定参考。强制库组必须每个热样本都观察到库调用。
2. 用同一 Vulkan HOME、同一二进制修订及音色执行 `talechime calibrate-vulkan`。只在候选被接受后用 `--require-plan <id>` 测该方案。应用记录位于 HOME 下的 `.talechime/cache`，Candle 着色器缓存另行隔离。校准记录可能只接受默认方案用于 Auto，检查实际加载的 plan ID，不能仅凭生成候选或 published 判断。
3. Vulkan 未提供 PCI 扩展时，脚本要求 Windows PnP 的显示设备实例、位置、厂商与设备 ID 唯一对应，并用 UUID 固定后续进程。缺证据或冲突时停止。
4. 在 Mac 或 Windows 将输出置于“阶段/模型-句长”下。可附加脱敏的 samples.jsonl 整组监控。运行 `python scripts/perf/radeon_report.py --root results --env environment.txt --out report.html`。报告内嵌配对音频，A/B 隐藏界面标签，不能视为人工验收。不要把报告、缓存、原始日志或音频提交到仓库。

## 2027-01-02 · 调度与缓冲复用

Windows 上复用只适用于同一设备的有序流和精确尺寸。每块至多 4 MiB，总计至多 32 MiB、256 块。关闭试验时在初始化前设置 `CANDLE_ROCM_REUSE=0`，单独重启探针进程。显式设备同步清空缓存，有缓存时发生显存不足会先清理并重试一次。设备缓冲高水位、整卡驻留和 HIP 默认池保留量分别核对。释放失败计数非零的样本不进入对照。

用相同二进制的开关隔离单项收益，再用独立进程同卡配对判断最终表现。三模型固定参考和逐轮 WAV 复核见[三平台实测](../../records/tts-core/radeon-gfx1200-abba-2027-01-02.md)。Windows 异步复制和清零的增益不稳定。长序列融合注意力上限实验中，Vulkan 和 ROCm 的速度变化方向相反，且都改变了输出。保留各后端已有资格判断，不能仅以分派数下降推导性能或正确性。

## HIP Graph 回放与诊断

2027-01-02 在 Windows RX 9060 XT 上验证。Qwen 的每请求声学图一次输出码本 ID 和语义残差。VoxCPM2 的固定形状 CFM 与局部编码器共用一张图，AudioVAE 单独回放。步数、引导系数位模式和类型决定声学图是否可复用。模型持有录图用的时间表，解码图持有感受野历史和重叠尾部。每个请求首帧重置解码状态，逐模块同步计时不录图。采样、噪声、停止和取消留在图外，取消不会中断已提交的图。

在新进程设置 `TALECHIME_HIP_GRAPH=0` 可关闭两模型的 HIP Graph，`TALECHIME_HIP_DECODER=0` 只关闭 Vox 解码图，`CANDLE_ROCM_Q8_WAVE=0` 关闭小批量 Q8_0 新路径。看 `native_probe` 的 `rocm.graph_launch` 判断是否实际回放。首次录制失败保留预热结果，回放提交失败终止请求，不能对可能已经更新的历史再执行一遍。

一次失败实验在九次短句中出现五次尾部变长。抓取第一个差异时，前两帧完全一致，第三帧起发生偏离。录制解码器时会把新生成的临时张量写入模型的历史槽位。若等录图结束才恢复槽位，临时存储会进入普通复用池，但图中仍保存着这些地址。必须在捕获闭包返回前恢复外部引用，连同错误路径一起处理，让图接管这些缓冲。只测第二次请求会漏掉此问题。修复后按冷启动、预热、每轮热样分别校验 WAV，不能仅检查中位耗时。

同日还验证了 KV 布局的取舍。单 token 解码可按原步长读预分配前缀，减少缓存拼接和物化。多查询共同遍历序列优先的 K/V 时，反复跨步读取可能比一次性连续化更慢。应同时对照实际音频、整段耗时和提交量，不能只按启动数选择布局。详见[本轮设备记录](../../records/tts-core/radeon-hip-graph-2027-01-02.md)。

### 2027-01-02 残差融合与图生命周期

[RX 9060 XT 与 M4 Pro 复测](../../records/tts-core/radeon-residual-2027-01-02.md)。Qwen 原路径先按输入精度相加，再由 RMSNorm 依宽度选择线程块，使用除法。直接换用固定 256 线程、乘倒数的融合会改变后续采样。使用 Candle 的 `residual_rms_norm`，注意把返回顺序从「和、归一化」转为调用方的「归一化、和」。布局不合适时保留独立路径。VoxCPM2 原先的 `residual_norm` 保持计算顺序。

Qwen 仍按会话持有 HIP Graph。试验中跨请求保留图减少了主机调用，短句两轮耗时均增加。固定帧测试能验证状态隔离，不能证明长时间回放的吞吐量。预填充改用无显式掩码的融合注意力也改变了波形，未采用。

## 主分支审查补充

2027-01-02，Candle `4c273d3c`。HIP 录制先检查全部输入再分配，回放先检查全部形状、类型和设备再修改固定缓冲。VoxCPM2 的 CFM 录图和时间表所有权集中到模型的 `hip_graph` 模块。声学或解码回放失败时丢弃当前图，终止该请求，不在同一帧重算。下一请求没有可用图时从预热开始。

本次只验证代码整理后的正确性，性能仍引用[上一轮矩阵](../../records/tts-core/radeon-residual-2027-01-02.md)。未向驱动注入提交失败，错误分支的验证限于代码审查、输入拒绝和录制失败恢复。

RX 9060 XT 上 9 项 ROCm 设备测试通过。固定参考 VoxCPM2 长短句和 Qwen3-TTS 短句各 9 轮，两模型取消后各 2 轮完整生成，共 31 份 WAV 与整理前同后端逐字节一致。Windows 的 ROCm、Vulkan 及两者联合构建已通过。未重测 OmniVoice 真模型和 CUDA。
