# Proposal

## Why

桌面应用将独立推理限制在单个模型，绕过了引擎已有的模型发现与合成语义。播放协议 v7 也无法返回制作所需的 PCM。

## What Changes

- 在 Rust 库内提供独立推理所需的协议与执行入口，调用同一 Registry 和 Engine。
- 保留播放协议 v7 和现有 CLI。提供常用 CUDA 模型组合，隔离可选的 cuDNN 依赖。

## Capabilities

### New Capabilities

- `isolated-inference` 独立进程内按实际设备能力执行通用合成。

### Modified Capabilities

无。

## Impact

影响 Rust 库的可选功能和测试。调用方负责随应用打包入口，保留任务归属。
