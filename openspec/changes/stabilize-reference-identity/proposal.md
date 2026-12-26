## Why

Qwen Base 当前将排序首条参考设为默认，且同 ID 的参考变更可能命中旧提示。VoxCPM 自然生成没有固定说话人。

## What Changes

- Qwen Base 不默认选择个人参考，缓存绑定录音与转写。
- 允许宿主为默认旁白显式安装一次独立生成的固定参考，保持底层自然生成入口。

## Capabilities

### New Capabilities
- `reference-synthesis`: 固定参考身份校验。

## Impact

Qwen Base 默认音色为空，调用方需显式选择。旧缓存保留。协议与资源下载不变。
