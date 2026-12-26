## Why

跨模块重复解析缓存并维护同一份转写清单，音色设计准备与语音准备的确认语义不同。

## What Changes

引擎提供公共固定资源清单的安全离线盘点、验证路径、按确认子集下载，以及单独的 Qwen 转写会话和设计引擎资源盘点。宿主保留应用任务与业务决策。

## Capabilities

### New Capabilities

- `model-resource-ownership`：资源与会话职责

## Impact

直接更新调用方，不保留旧接口兼容层。共享缓存、用户资产与工程保持原位。
