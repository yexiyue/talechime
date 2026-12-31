## Why

三个模型的融合算子与 Vulkan 仅在独立探针验证。正式加载、设备发现和流式生成需要共用这些实现。

## What Changes

- 将 Candle 固定到已推送的 9d8617ea，接入 Qwen3-TTS、VoxCPM2 和 OmniVoice。
- 在库、适配器和 CLI 中按模型开放显式 Vulkan 选择，保留当前自动策略。
- 维护许可来源、消费方依赖与发布边界。

## Capabilities

### New Capabilities
- `tts-devices` 约定 Vulkan 的构建、能力与运行选择。

## Impact

涉及 Candle 依赖、三个模型、设备枚举、性能校准与宿主构建。保留 v7 命令、现有模型格式和独立 CUDA 引擎的职责。
