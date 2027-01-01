# 2027-01-01 · Windows GPU 统一分支与 ROCm 首次编译

**Radeon 独显真机验收阻塞。** 当前主机为 Windows 11 x64 10.0.28000，PCI、Vulkan 和 HIP 仅识别到 AMD 核显。不能给出同卡性能排名、加速比、实时性、音质或原生算子通过清单。没有修改驱动，也未将其他硬件或模拟测试列为通过。

## 两仓库整合

Git fetch 后从各自的 `origin/feat/rocm-tts` 创建独立 `feat/gpu-inference` 工作树。下表列出当时相对 ROCm 起点的分支独有提交数与落后数。旧远端分支都保留。后续清理前需重新核实分支未前移、无依赖它的自动化与打开的 PR。

| 仓库 | 来源 | 提交 | 独有 / 落后 |
|---|---|---|---|
| Candle | codex/vulkan-tts | 9d8617ea | 0 / 18 |
| Candle | perf/rtx-vulkan | 89cc2e5d | 0 / 5 |
| Candle | feat/portable-vulkan-runtime | f507043e | 0 / 2 |
| Candle | feat/rocm-tts | 1ba15123 | 0 / 0 |
| TaleChime | gpu-build/standalone-engine-v2 | 42bded0 | 0 / 23 |
| TaleChime | perf/rtx-vulkan | c01ae46 | 0 / 2 |
| TaleChime | spec/portable-vulkan-runtime | a290acd | 0 / 1 |
| TaleChime | feat/rocm-tts | 70121e1 | 0 / 0 |

上述八个旧分支的提交全部可由新分支到达，可列入清理候选。Windows 本地两份 test/windows-portable-vulkan 提交均已包含。TaleChime 工作树额外保留的手动注意力 Q/V 布局修复、回归测试、[Windows Vulkan 记录](portable-vulkan-windows-2027-01-01.md)和 OpenSpec 进度已纳入。不要直接清理仍有修改的工作树。另一个独立基准工作树的 Vox 原生参考实验与本次整合无关，未动。

## 构建与设备

| 设备 | Windows 驱动 | 身份 | 验收边界 |
|---|---|---|---|
| AMD Radeon(TM) Graphics | 32.0.21042.62 | 1002:13C0，PCI 0000:0c:00.0，HIP 0，gfx1036，integrated=true | HIP 报告 wave32，1 CU，6639583232 字节全局内存，属于共享内存。Vulkan 报告子组 64。不可把子组或序号跨 API 套用 |
| NVIDIA GeForce RTX 5070 | 32.0.16.2147 | 10de:2f04，PCI 0000:01:00.0，Vulkan UUID 47ec030c3790308f0973ed09327adf6d | 独显，12 GiB，仅用于原有后端回归 |

选用 [AMD ROCm Core SDK Windows gfx110X 10.2.0](https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx110X-all-10.2.0.tar.gz) 作为独立构建环境。HIP 7.17.26434、AMD clang 24、Rust 1.99.0。仅在构建及测试进程指定同一绝对 SDK 根和 PATH，不开启 CHECK_ONLY。显式目标 gfx1100 是离线编译目标。待实际显卡接入后重新核对官方支持、驱动及目标，不能推断 FP16、BF16、矩阵能力或库性能。

Windows 首次构建实际遇到找不到设备库、找不到 HIP 头文件。Core SDK 的 bitcode 在 LLVM 子目录。将规范化产生的 Windows 扩展路径传给 clang 还会破坏 include 探测。Candle 现按布局定位同一 SDK 内的设备库，仅在验证根目录一致时使用规范化路径。混装负测被拒绝。12 个 HIP 模块生成并链接。amdhip64_7、rocBLAS、hipBLASLt 和 MIOpen DLL 分别成功加载。后两者尚未接入，未做无证据的替换。

探针 list 枚举设备、PCI、gfx、集成标记、波宽和内存。GEMM 验证使用两批不同的非对称置换和精确整数输入，用于暴露转置及批步长错误。HIP 与 rocBLAS 计算探针和四项 rocm_tts 测试均因 gfx1036 与 gfx1100 不匹配退出，未提交模型计算。此结果只证明拒绝路径有效。未尝试重现此前核显的驱动超时。

## 参考条件与同卡验收

固定参考 WAV 的 SHA-256 为 `1db1fec3f637df23bb60b1eae6ef4a07a43a6f63a566fd8b17c8881a03d267d4`，24 kHz，9.52 秒，原转写非空且摘要匹配。原缓存标记为 f507043e，不能跨版本复用。参考内容、日志和音频保存在仓库外。使用 [Windows 指南](../../knowledge/decisions/candle-rocm.md) 分别设置构建、缓存和参考目录。脚本要求独显、唯一 PCI 匹配、有效 UUID 和原始参考摘要。本机在模型加载前明确拒绝核显。

以下各项对 Qwen、Vox、Omni 的长短句均未取得 Radeon 同卡数据，保持待验。包括默认与校准后 Vulkan、HIP 与 rocBLAS 矩阵、固定工作量与自然终止、P95、利用率、显存、同步与传输、取消复用、长稳、同码解码、ASR 和人工盲听。优先取得受支持独显上的算子与实际形状证据，再决定是否引入 hipBLASLt 或 MIOpen。

## 复测与构建隔离

Candle 最终提交 [3e26ed85](https://github.com/yexiyue/candle/commit/3e26ed850955bc4292c446e8f07fa0192bcbf449)。TaleChime 四个根补丁、锁文件、来源声明、运行时缓存身份同步更新。全特性 cargo metadata --locked 中的 8 个 Candle 和 HIP 包来源唯一。加入缓存版本对照锁文件的回归测试。旧特征和旧计划不可视为本次命中。

首版 CLI 列举模型时，6 次请求同一不匹配设备都会启动外部 rocBLAS 试算。将启动移到设备和运行时版本校验之后，已指定后端的子进程不再递归选择。四个硬件用例前后均明确返回目标不匹配，额外试算从 4 次降至 0 次。这里只优化失败路径，不能外推到推理吞吐。

Candle 通过 CPU 22 项、Vulkan 常规 60 项、CUDA 26 项、开启 ROCm 的主机库测试 23 项及 HIP 运行时 2 项。格式、ROCm 目标严格 Clippy 和 rustdoc 通过。具体硬件用例与普通测试分开记录。未在 Windows 执行 Metal。

用同套 SDK 的 clang 静态断言验证设备属性枚举值、结构大小和 gcnArchName 偏移。LLVM 拆包 12 个模块，合计 739 个 gfx1100 内核描述符。43 个 HIP 与 6 个 rocBLAS FFI 符号可解析。静态验证涵盖打包和 ABI，不包含内核执行。各模型后续重点如下。

| 模型 | 已接线的关键路径 | 仍需同卡证据 |
|---|---|---|
| Qwen3-TTS | 采样、重复惩罚、码本累加、SDPA | 跨帧 ID、KV 更新、BF16 精度、每帧回读和解码 |
| VoxCPM2 | Q8 行点积、多行分块解量化与 GEMM、残差归一化、深度卷积 | 续写一致性、LocDiT 中间值、解码裁剪和复制开销 |
| OmniVoice | 注意力、置信度及手动注意力布局修正 | 去噪轮间回读、掩码更新、整句首包与高频衰减 |

TaleChime 默认 CPU 在不指定 SDK 的环境中构建，协议和后端测试 25 + 87 项。单模型分别启用 ROCm 完成库构建。联合特性适配器与探针测试 101 + 2 项，三模型常规测试 53 + 235 + 20 项，另在 RTX Vulkan 上运行 8 项硬件用例。CLI 显式 ROCm 参数测试、三模型 CUDA 检查、格式、联合特性适配器与探针严格 Clippy、适配器 rustdoc 和配对工具 5 项单测通过。

最终 HIP、Vulkan、联合 Release CLI 分目录构建。HIP 版六个模型配置均列出已编译的 ROCm，实际只列 CPU，外部试算由 6 次降至 0 次。联合版本保留 CPU 和 RTX Vulkan，架构不匹配的 ROCm 不可用。普通 Auto 排除 ROCm，显式选择不得静默转为 CPU。

Windows PE 导入表仅在 ROCm 和联合 CLI 中找到 amdhip64_7.dll。默认与独立 Vulkan CLI 在没有 HIP SDK 环境变量时启动。三种正式 native_probe 均构建并检查特性。ROCm 独立与联合版共六次三模型显式请求均报设备不可用，没有输出 WAV。Qwen 单独指定越界序号和非法序号也被拒绝。

## RTX Vulkan 独立回归

使用独立 Vulkan Release、显式 UUID、新 HOME 与着色器缓存、同一 Hub 权重，seed 42。输入与[历史记录](portable-vulkan-windows-2027-01-01.md)相同。每句一个进程，短句先在首段取消一次并复用，随后一次完整合成、两次预热、五次热运行。中位数与最近秩 P95 分列。没有和其他 GPU 推理并发。以下结果不能用于 AMD 后端比较。

| 模型 | 文本 | RTF 中位 / P95 | 首段 ms 中位 / P95 | 整句 ms 中位 / P95 | 音频秒 | 倍速 |
|---|---|---|---|---|---|---|
| Qwen | 短 | 0.423 / 0.459 | 437 / 447 | 1217 / 1322 | 2.88 | 2.37 |
| Qwen | 长 | 0.422 / 0.437 | 449 / 473 | 4420 / 4584 | 10.48 | 2.37 |
| Vox | 短、长 | 设备丢失 | 未输出 | 未完成 | — | — |
| Omni | 短 | 0.365 / 0.371 | 643 / 653 | 643 / 653 | 1.76 | 2.74 |
| Omni | 长 | 0.301 / 0.304 | 2406 / 2429 | 2406 / 2429 | 8.00 | 3.33 |

Qwen 和 Omni 共 32 份 WAV，20 次正式热样本 PCM 均匹配各自的历史默认热样本。全部扫描无满幅或非有限值。SenseVoice 长句 CER 0，短句「织声」识别为「之声」，CER 12.5%。Qwen 长句冷运行 10.32 秒、热运行 10.48 秒，冷热漂移仍在。Omni 首包仍需等待整句。试听页用原始音频的同一时钟做 A/B 切换和匿名播放，四组浏览器控件测试通过，未完成主观听感评估。

### 原始阻断项 · 固定参考首次编码

以下保留故障现场。[分块修复与复测](voxcpm-vulkan-reference-2027-01-01.md)更新了 RTX Vulkan 首次编码状态，不改变 Radeon 待验结论。

本地时间 19:15:41 与 19:15:55，两个独立 Vox 进程均在加载 2B Q8_0 后、写出首份参考特征缓存或音频前返回 `vulkan wait_for_fences failed: ERROR_DEVICE_LOST`。Windows 两次 nvlddmkm 153，另见 LiveKernelEvent 141 和 WATCHDOG。短句请求包含首段取消，长句未设置取消。仅能确认固定参考和转写输入正确，未确认续写成功。两次均失败后停止该路径。未替换音色、复用旧特征或修改系统超时。后续独立 Omni 进程可执行，不说明故障上下文已恢复。

从 f507043e 到本次 Candle 的 Vulkan 私有目录无差异，Vox 声码器主体未改。先定位参考路径中的 16 kHz 重采样、左侧补齐至 153600 个样本、codec.encode、特征布局转换和首次主机读回。等待栅栏报错不能判断具体故障内核。后续应先对单个编码层和有界分派采集标记，核查长卷积分派与同步预算，再恢复全量回归。不能由本次证据推断 ROCm 实现导致该超时。
