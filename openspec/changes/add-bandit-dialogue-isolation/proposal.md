# Proposal

## Why

游戏、影视和网页的对白常与配乐及音效混合，影响后续识别和参考合成。为宿主提供一个可单独启用、离线可验证的对白提取能力，避免多个应用各自维护模型和频谱算法。

## What Changes

- 新增可选 Rust SDK 能力，首期仅运行 Bandit v2 Speech ONNX，CPU 推理，输出与原片段时间对齐的单声道对白。
- 提供固定模型清单、可复用会话、有界分块、取消和明确失败结果。下载沿用已有资源计划。
- 只处理调用方交付的有限音频。设备采集、语音起止判断、转写、试听和保存由宿主编排。
- 不增加 CLI、JSON Lines、GPU 子进程命令、TTS 路由或兼容分支，不内置权重。

## Capabilities

### New Capabilities

- `dialogue-isolation`：固定资源、离线会话、分块推理及时间对齐的对白输出。

### Modified Capabilities

无。沿用固定资源与共享 ORT 环境的现有约束。

## Impact

影响 `talechime` 可选 feature、工作区依赖、SDK 文档和测试。消费方为 [TaleTwill 听声克隆](../../../../castglean/openspec/changes/add-listen-and-clone/proposal.md)。先交付本仓契约与独立验证，再联调宿主。SDK 发版与权重再分发另行处理。
