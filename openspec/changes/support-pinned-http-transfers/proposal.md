# Proposal

## Why

固定清单已有不可变版本、大小和摘要，当前共享缓存下载仍依赖 Hub 响应头。缓存乱序流也没有传递网络活动，宿主无法区分传输、重建和本地校验。

## What Changes

- 先定义锁定 hf-hub fork 的固定文件传输契约。复用现有写入、锁和断点，支持缺少 Hub 头的约定路径，清单校验前禁止发布。
- 给 SDK 固定资源计划提供可选的匿名兼容策略和分阶段观察接口。保留原有默认调用、协议及离线盘点。
- 分离网络活动、有效覆盖、持久化前缀和校验量。Xet 流没有可靠网络信号时显式报告未知，区分片段等待和网络空闲超时。
- 不增加商业分发服务、平台目录或跨源调度。来源选择和任务确认由宿主负责。

## Capabilities

### New Capabilities

- `pinned-file-transfer`：底层固定文件解析、传输、断点、完整性校验和共享缓存发布。
- `model-transfer-observation`：SDK 资源计划的阶段、计数、错误和取消契约。

### Modified Capabilities

无。

## Impact

影响 fork 依赖交付、TaleChime 的 downloads、resources、公开 Rust 接口、锁文件和回环测试。先验证依赖契约再接 SDK，宿主另行消费。既有模型清单、JSON Lines v7 和用户目录不迁移。
