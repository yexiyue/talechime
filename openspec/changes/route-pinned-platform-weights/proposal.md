# Proposal

## Why

公开平台能提供相同权重，但各自的提交、路径和下载协议不同。固定清单可以让文件在平台间共享验证和已保存的进度。

## What Changes

为匿名 ResourcePlan 增加逐文件自动选源。固定 hf-hub fork 提供受限的魔搭、GitCode LFS、魔乐下载及断点切换。

## Capabilities

### New Capabilities

- `platform-weight-transport` 逐文件自动选源与断点恢复。

### Modified Capabilities

无。既有主源限流规则仅作用于主源。

## Impact

影响 fork、talechime-backends 和 Rust 资源计划。保持 CLI 和 JSON Lines v7 不变。
