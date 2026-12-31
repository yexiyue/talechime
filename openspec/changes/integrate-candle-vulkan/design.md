## Context
Candle fork 的通用算子可以跨设备使用。Cargo 会合并依赖特性，宿主工作区需独立固定来源。

## Goals / Non-Goals
覆盖三个已验证模型的本地推理。保持默认构建和 Auto 的选择顺序。其他模型和发行包暂不增加 Vulkan。

## Decisions
使用按模型开关，显式选择 Vulkan 时验证硬件设备并保留失败。CPU、Metal、CUDA 的设备可见性由原有开关控制。设备不可用时不得把软件 Vulkan 报告为 GPU。融合算子沿用原有模型生成配置及安全回退。按 Candle 来源策略隔离依赖 fork API 的发布风险。

## Risks / Trade-offs
MoltenVK 的结果不能证明原生 AMD 性能。跨设备浮点舍入可能改变自回归输出。模型测试与无权重测试各自记录。
