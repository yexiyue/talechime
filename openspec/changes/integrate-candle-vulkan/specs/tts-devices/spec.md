## ADDED Requirements

### Requirement: 按模型启用 Vulkan
系统 SHALL 仅在对应模型启用 Vulkan 并探测到可用硬件时公开可用 Vulkan 设备，保留现有自动选择策略与 CPU 路径。

#### Scenario: 单一模型启用
- **WHEN** 构建仅为 Qwen3-TTS 开启 Vulkan，同时编入其他 CPU 模型
- **THEN** 只有 Qwen3-TTS 的编译设备包含 Vulkan

#### Scenario: 无驱动或软件实现
- **WHEN** 用户显式指定不可用的 Vulkan
- **THEN** 返回设备不可用错误，其他设备仍可正常发现和使用

### Requirement: 复用融合推理
三个模型 SHALL 通过同一 Candle 来源调用适用的融合算子，维持现有请求、采样、取消和 PCM 交付契约。

#### Scenario: 指定可用 GPU
- **WHEN** 使用已启用的模型和设备发起推理
- **THEN** 正式模型加载与生成使用该设备，并在算子不适用时保留等价计算
