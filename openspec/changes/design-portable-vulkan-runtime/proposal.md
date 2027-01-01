# Proposal

## Why

Windows 的 `perf/rtx-vulkan` 已让三款模型在 RTX 5070 上实现实时合成，也暴露了跨设备的风险。同一块显卡的不同内存类型会改变读回代价，较快的投影可能拖慢整句，AMD 核显仍有精度与设备丢失记录。当前模型还在按厂商名决定解码器位置和历史缓存。再加一张显卡，不应要求修改三个模型。

本提案以 [TaleChime c01ae46](https://github.com/yexiyue/talechime/commit/c01ae4697e0fafe24042fa554adb2cfbb1d83142) 与其锁定的 [Candle 89cc2e5d](https://github.com/yexiyue/candle/commit/89cc2e5d7737d12bed45f4ffdbe28e39d7bf3922) 为起点。目标是让一份模型代码在不同设备上获得可解释、可复验的执行计划，并且首次合成不承担搜索成本。

## What Changes

- **BREAKING** 重建 Candle Vulkan 的内部接口。设备事实、内存放置、算子合法性、执行与测量各有一个责任主体。删除重复的环境开关与厂商分支，废弃旧调优记录，不做双轨兼容。
- 将通用计算、子组、协作矩阵和量化等实现作为同一算子的候选。先过滤不合法的实现，再在显式校准期间按形状实测。合成只读取已验证的选择或安全默认值。
- 将 Qwen3-TTS、VoxCPM2 Q8 和 OmniVoice 的解码、缓存和精度约束留在模型内。TaleChime 负责模型级校准与会话决策。只有显式校准通过且绑定当前设备的 Vulkan 方案才可参与后续自动选卡。
- 确定跨平台验证门槛、失败恢复、性能回退与可观测性。不得将耗时更短但输出异常的实现写入正式策略。

## Capabilities

### New Capabilities

- `vulkan-execution` 规定跨设备能力、资源所有权、算子分派与安全执行。
- `vulkan-autotuning` 规定受控测量、结果验证、复用与失效。
- `tts-vulkan-calibration` 规定模型准备、整句验收和设备选择如何消费调优结果。

### Modified Capabilities

无已归档能力变更。前序 `integrate-candle-vulkan` 的 `tts-devices` 仍是待归档提案。本变更只扩展明确开启校准的自动模式，普通自动选择和显式设备语义见设计。归档顺序和条款合并列入任务。

## Impact

实现跨 Candle fork、TaleChime 三个模型 crate、backends 以及校准入口。允许调整内部 API、诊断参数和派生缓存格式，不迁移历史数据。宿主后续需同步固定依赖。本提案不更改 JSON Lines v7、模型权重、用户音色、独立 CUDA 引擎、桌面 UI 或安装包默认构建，不引入第二套计算框架。
