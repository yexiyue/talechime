## Why

固定清单和缓存布局在引擎内，宿主自行遍历删除无法可靠识别共享文件。

## What Changes

公开基于固定清单的只读删除计划和复核执行接口，覆盖五类资源。

## Capabilities

### New Capabilities
- `model-removal` 单模型手动回收

### Modified Capabilities
无

## Impact

Rust SDK 负责归属与文件操作，宿主负责排队、使用中保护和用户确认。
