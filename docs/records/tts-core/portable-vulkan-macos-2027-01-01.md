# 跨设备 Vulkan 运行时的 macOS 验证

## Windows 分支的本机对照

2027-01-01，在 Apple M4 Pro 上从 TaleChime `c01ae46` 独立导出原始源码，使用 Cargo.lock 和 release 构建，四个 Candle patch 同为 `89cc2e5d`。Rust 1.99，MoltenVK 1.4.2。启用 CLI 和 qwen、voxcpm、omnivoice 各自的 metal 与 vulkan feature。正式适配器 `native_probe` 只加载本地核验过的模型。该表仅用于对照重构前的行为，不采用清理前的 Windows 时间作为基线。

同一句「你好，欢迎使用织声。」，seed 42。每模型单独进程显式 Vulkan 首次合成。记录 ordinal 0，Apple M4 Pro，首选 type 1、heap 0、共享内存、local mask 2，通用原生路径开启，协作矩阵和 shuffle32 未启用。该设备共享物理内存，基线探针没有进程显存峰值。列出的是调度、提交、因主机而等待的次数，不能换算为显存或耗时。

| 模型与条件 | 音频秒 | 调度 / 提交 / 等待 | WAV SHA-256 前 16 位 |
|---|---:|---:|---|
| Qwen3-TTS 0.6B CustomVoice Vivian | 3.04 | 69803 / 210 / 139 | 6379ee1c203f4b87 |
| VoxCPM2 2B Q8，固定参考与转写 | 2.40 | 42742 / 165 / 59 | 8bddd3c9b937a0b3 |
| OmniVoice 0.6B narrator，language=zh | 1.76 | 16340 / 229 / 35 | adb02e30557a5a3f |

以上均收到流结束。探针报告 model_eos 为 not_exposed。机器同时执行构建，故不使用这轮时间评价性能。计时验收需另外常驻、预热、交替测试长短句。

## 风险样本

- [Windows 对照](rtx5070-vulkan-decoder-2027-01-01.md)中 AMD 的 `channel_broadcast_and_sine_stay_in_one_batch` 曾出现 0.63427734 与 0.6347656，需在相同驱动复核精度和舍入。保留原断言。
- AMD 核显的 VoxCPM2 设备丢失、RTX 的 Qwen 跨帧重放漂移和高矩阵端到端退化，均需原机单列。移除生产重放与高矩阵实验路径不等于解决硬件故障。
- 三款模型的 Metal、MoltenVK 和 Windows 驱动证据各自独立。整句哈希用于检测行为变动，不证明音色、吐字或朦胧感已改善。

## 可移植分支的回归

`spec/portable-vulkan-runtime` 分支的首轮对照使用 [Candle 8070a465](https://github.com/yexiyue/candle/commit/8070a4656647bba9f6de424e33c1ba40dbfbef7d)。在相同的 M4 Pro 上以锁文件构建 release，Cargo metadata 确认四个包都只解析到同一个 Git 来源。原分支和当前实现分别启动独立进程，保持本页的模型、音色、文本与种子。长句为「雨停了，孩子们跑出教室，去操场上看彩虹。远处的山坡上，几只白鸟正迎着晚霞慢慢飞过。」

表中时长单位为秒，摘要为原始 WAV 的 SHA-256 前 16 位。基线比对限定同模型、同设备和同输入。取消列在 Vulkan 首次收到 PCM 后丢弃流，再用同一引擎生成短句，与未取消的当前短句比较。横线表示未测。机器有其他构建或回归负载，这组测试只验证输出。

| 模型 | 后端 | 短句 | 摘要 | 短句基线 | 取消复用 | 长句 | 摘要 | 长句基线 |
|---|---|---:|---|---|---|---:|---|---|
| qwen | vulkan | 3.04 | 6379ee1c203f4b87 | 一致 | 一致 | 12.32 | 291c7c72892d078e | 一致 |
| qwen | metal | 2.8 | ca454e0dd54e95d3 | 一致 | — | 12.08 | 6859b0e93431323a | 一致 |
| voxcpm | vulkan | 2.4 | 8bddd3c9b937a0b3 | 一致 | 一致 | 10.08 | 47219ea62bd34b45 | 一致 |
| voxcpm | metal | 2.56 | 9887c1da46236a9b | 一致 | — | 10.08 | bc3d629382e9281e | 一致 |
| omnivoice | vulkan | 1.76 | adb02e30557a5a3f | 一致 | 一致 | 8.0 | 50f0fa379838f9b6 | 一致 |
| omnivoice | metal | 1.76 | 6049f88c8cdd9e3e | 一致 | — | 8.0 | 8da4bda78c0a2675 | 一致 |

- Qwen 试验版移除预归一化表，同时改变共享内存设备的 BF16 归约和流式历史，短句从 3.04 秒变到 2.72 秒。只恢复预归一化表后时长相同但波形仍有差异。最终在加载阶段冻结表，统一内存使用经过基线验证的归约与历史窗口，独立显存使用逐层历史。未根据厂商名判断，也未恢复跨帧重放。
- VoxCPM2 的 FP16 残差归一化只使用工作组共享内存。移除错误的协作矩阵前置条件，按实际工作组、共享内存、描述符和输入跨度过滤，保留半精度中间舍入。Vulkan 短句调度从 42742 降到 39037，提交 165、主机等待 59 不变。这个计数变化不能推出耗时收益。
- 模拟无驱动时，Qwen 仍列出编译支持的 CPU、Metal 和 Vulkan，实际可用仅 CPU 和 Metal。显式指定无驱动或不存在的 UUID 均在加载前报错，未输出 WAV。

## 并发设备发现与最终修订

TaleChime 只编入 Vulkan 的适配器测试在并发执行时全部通过，MoltenVK 却输出 `Adjust value of kMVKQueueFamilyCount`。串行测试未复现。将问题缩小到 Candle 进程首次并发打开设备，8 个线程同步起跑。修复前 6 个进程共记录 7 条报错。将队列族数量和属性的查询放入同一个发现临界区，保持每次重新枚举，执行与提交无需该锁。修复后 30 个独立进程未再输出报错。TaleChime 适配器测试在 6 个线程下另跑 4 轮，每轮通过 108 项，无该驱动报错。该证据限于本机驱动。

最终锁定 [Candle f507043e](https://github.com/yexiyue/candle/commit/f507043e3a644f7088f0e33061b4d678d81e0722)，相对首轮对照版本只增加并发发现保护和回归用例。用最终锁文件重新构建 CLI 和探针，复测三模型的 6 组 Vulkan 长短句，原始 WAV 与表中摘要及重构前同后端基线均逐字节一致。Metal 与取消复用沿用首轮结果。最终 CLI 对不支持的校准音色明确报错。

## 校准与自动选卡

开发阶段以本地权重、隔离缓存试跑 OmniVoice 的 `calibrate-vulkan`。这一轮用于验证拒绝流程，早于最终 Candle 修订。投影搜索没有选出覆盖项，因此跳过候选与默认计划的比较。原 Auto 选择 Metal。两轮 ABBA 的四个热样本中，Metal 短句均为 2.02 秒，Vulkan 均为 1.98 秒，长句均为 12.68 秒。PCM 不一致，报告 `review_required=true`、`published=false`，没有授予自动资格。校准内置文本与上面回归文本不同，两个实验不能相互替代。

## 可复查范围

- Candle 的 CPU 相关测试通过 110 项，Metal 与 Vulkan 集成和后端单元测试通过 114 项，包含真实 GPU 测量、损坏快照、等待失败、模拟丢卡后重新打开，以及两种归约宽度。计数按执行的测试项统计。
- TaleChime 的三模型、协议、适配器和 facade 库与二进制测试，CPU 组合通过 457 项，Metal 与 Vulkan 组合通过 483 项。纯 Vulkan 的 facade、适配器及探针组合通过 137 项。另跑了 9 项 Vulkan 硬件测试和 2 项探针测试，均通过。重复组合的结果不能相加作为独立用例数。三种单模型 Vulkan 及组合构建、格式、Clippy、严格 rustdoc 和 OpenSpec 严格验证通过。
- 待验证范围包括 Windows RTX 与 CUDA 对照、AMD 核显、固定帧工作量、同码解码、系统复听及全部模型的独立计时。当前调优按观测次数和估算运算量挑选半精度投影，使用批次同步计时。GPU 时间戳与其他算子的搜索不在本轮验证范围。没有发布安装包、归档提案或切换桌面宿主。
