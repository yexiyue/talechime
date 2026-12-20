# 编辑说明后重新打开音色

2026-12-19，macOS arm64，TaleChime `0812961` 加本轮修改，`talechime-core` 0.6.0、`talechime-backends` 0.4.0。见[音色库规格](../../../openspec/changes/voice-studio/specs/voice-library/spec.md)。

## 触发条件

把单声包按新 ID 导入，编辑说明，再读取录音或对账。旧实现按说明、转写和 WAV 计算指纹。编辑仅更新元数据，重新打开时会出现 `ContentMismatch`。只检查编辑的返回值或目录清单会漏掉这个错误。保留初始说明补偿旧指纹的试验已撤销，避免保存用户已删改的文字。

## 处理

- [参考身份](../../../crates/talechime-core/src/voices/asset.rs)使用同一版本域、带长度的精确转写和原始 WAV。资产摘要覆盖参考指纹及当前元数据。本机导入时间与重试来源独立于可移交资产。
- [本机读写](../../../crates/talechime-core/src/voices/store.rs)在编辑前验证录音，按实际写出的 JSON 字节检查 128 KiB 上限，包含转义和末尾换行。拒绝写入时原记录保持不变。重导原包或新导出包均保留原库已编辑说明。
- [冻结参考](../../../crates/talechime-core/src/voices/candidate.rs)验证调用方指定的指纹，用同一份录音构造候选。[模型安装](../../../crates/talechime-backends/src/registry/reference.rs)共用录音校验。展示字段变化后已确认参考仍可用，录音或逐字稿变化必须重新确认。

## 验证和边界

[搬运回归](../../../crates/talechime-core/tests/voice_transfer.rs)覆盖编辑、清空、重开、在新旧两个 v3 库中重导、同声异说明、转写变化、损坏和超限。CastGlean 隔离测试使用两组共八个本机试样，从原始录音重制 v3 包，核对导入、重试、参考原始字节与模型物化。仅使用临时库和已准备的模型。

本轮只支持 `voices-v3`、`talechime/voice/3` 与 `talechime/voice-bundle/3`。旧库原样保留，旧包明确拒绝。没有对用户目录做迁移、扫描或修复。Windows 和 CUDA 尚未实测。
