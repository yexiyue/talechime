# Proposal

## Why

Windows 上的 Radeon 独显需要一条能直接使用 AMD 优化库的 TTS 推理路径。Qntology 已有可参考的 HIP 后端，但其算子回退、量化精度和打包方式仍需按三个模型的实际工作量验证。

## What Changes

- 在自有 Candle fork 内按模块移植 HIP 运行时和 ROCm 存储，优先使用 rocBLAS，按设备能力验证 hipBLASLt 和 MIOpen。以纯 HIP 实现覆盖官方库无法处理的必要形状。
- 复用 CUDA 算子的数学语义、布局校验、可移植设备函数和回归数据，补齐 Qwen3-TTS、VoxCPM2、OmniVoice 的量化、注意力、采样、码本和音频解码路径。
- TaleChime 增加按模型显式启用的 `rocm` 设备，隔离构建产物、运行时依赖和缓存。保持现有默认选卡与各后端入口。
- 为热点回退、跨设备传输、精度和音质设验收条件。在同一张 Radeon 上与 Vulkan 对测，固定 VoxCPM2 参考音色。
- 在独立分支开发，集中合入共享接口和依赖锁定，保留 Windows Vulkan 优化的独立演进空间。

## Capabilities

### New Capabilities

- `rocm-execution`: Candle 后端的构建、设备资格、资源生命周期、库选择和可观测性。
- `rocm-tts-operators`: 三款模型共用的算子契约、数值约束与缺失路径处理。
- `tts-rocm-integration`: TaleChime 的设备请求、模型接入、隔离与真机验收。

### Modified Capabilities

无。当前没有已归档的相关主规格。本变更只约束 ROCm 增量，保留进行中的 Vulkan 和 CUDA 变更各自的职责。

## Impact

涉及 Candle 的可选依赖、核心设备与存储、量化及神经网络算子，以及 TaleChime 的模型特性、设备协议、缓存身份、测试和打包说明。需审查上游许可和 AMD 运行库分发条件。本次交付仅含提案和验收计划，不修改代码、已有依赖版本、桌面宿主或发布配置。
