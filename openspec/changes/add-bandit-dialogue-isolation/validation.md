# 联编与离线实测

2026-12-30。TaleChime 基线 `c29745a`，TaleTwill 基线 `5f27bcb9`，双方均叠加当前工作区改动，未发布。宿主通过路径依赖启用 `dialogue-isolation`，使用 [SDK 公开入口](../../../docs/dialogue.md)和同一份 [manifest](../../../crates/talechime/src/dialogue/model.rs)。模型为 Rostrum ONNX Speech，固定修订 `45ebc82c605dd67b730a357ff0917cf1add6e2a6`，80,780,627 字节，SHA-256 `33a0c717281c33d582a6d958da12c7e50aa2a91281f0e8e525784b236bf509fb`。

## 数值与时间

macOS 26.6.2 arm64，M4 Pro，24 GB，未优化 Rust 测试二进制、4 个 CPU 推理线程。离线模式使用临时 Hub 快照和四组 8 秒、48 kHz 夹具。TaleTwill 官方合成中文参考与原创器乐等 RMS 混合，参考实现使用 Python ORT 1.31.0、同一权重、3 秒窗、0.5 秒重叠。指标为同位置全长最大绝对误差（含起止点和所有接缝）及相对干净目标的 SI-SDR。每段输出均为 384,000 点。

| 夹具 | 最大绝对误差 | SI-SDR | 第二轮处理耗时 |
| --- | ---: | ---: | ---: |
| 0 | 9.82e-7 | 18.76 dB | 5.24 s |
| 1 | 1.80e-6 | 14.05 dB | 3.40 s |
| 2 | 7.14e-7 | 18.04 dB | 4.03 s |
| 3 | 8.95e-7 | 16.92 dB | 3.55 s |

两轮独立执行显式测试，首次每段 3.23–3.60 秒，第二轮第一段明显更慢。新建会话分别约 7.95、5.55 秒，进程峰值 RSS 约 553、604 MiB。60 秒输入在第一窗后取消，含首窗计算约 1.25、1.08 秒，不返回半成品。这不是最坏延迟承诺。单位频谱与脉冲夹具覆盖首尾和跨窗边界，误差门限 2e-6，非原生采样率往返峰位偏差不超过一点。曾发现 96 kHz 峰位提前三点，修复见[对齐记录](../../../docs/knowledge/decisions/dialogue-isolation.md)。

[消费方记录](../../../../castglean/openspec/changes/add-listen-and-clone/validation.md)单列实际设备和克隆听评。此处未验证 Windows、Linux、真实用户录制或克隆听感。

## 自动检查

- 同一锁文件，`cargo fmt -p talechime --check`、关闭默认 feature 的 `cargo check`、独立分离与分离加 `transcription` 两种组合的 Clippy（含测试，警告视为错误）通过。关闭 feature 的普通依赖树不含 `talechime-ort`。未更改合成路由、CLI 或 JSON Lines 协议。
- 独立单测 16 项、组合单测 18 项、文档示例 2 项通过。组合 feature 的 rustdoc 在警告视为错误时通过。显式离线模型测试 2 项通过，补测了临时副本同大小损坏、移除、重建及两个会话中的一个释放后另一个继续使用。
- `talechime-backends` 关闭默认 feature 的库测试 47 项通过，覆盖固定资源同大小篡改、越界链接、重新盘点、准备范围、取消与受限删除。未下载或重新发布权重。

## TaleTwill 消费方联验

同一工作区与两仓锁文件联编。宿主 `offline_warm_reuses_one_session_and_rejects_replaced_weights` 使用临时 Hub 快照运行，冷加载 7.85 秒；两段非静音输入 48 kHz / 48,001 点、44.1 kHz / 44,101 点，分别约 0.83、0.46 秒。切换空根后失效，恢复缓存后可重载，删除临时副本后拒用旧会话。原快照保持只读。宿主通过 SDK 公开 API 使用清单与推理能力，测试不下载资源。真实设备与克隆听评见[宿主记录](../../../../castglean/openspec/changes/add-listen-and-clone/validation.md)。
