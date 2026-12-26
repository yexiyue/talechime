# 模型资源与推理会话的归属

2026-12-26，macOS，TaleChime 0.6.1 工作区。宿主曾复制 Qwen 文件清单、拼接缓存路径并直接加载特征编码器。文件版本与摘要可能随发布发生偏差，设计准备期间重新推导缺失项还可能超出此前批准范围。

引擎通过 [PinnedManifest](../../../crates/talechime-backends/src/resources/pinned.rs) 提供固定清单操作。宿主可以声明自己的分类器文件，但应通过引擎解析缓存。[下载计划](../../../crates/talechime-backends/src/resources/plan.rs)统一持有合成、设计或自定义资源盘点时缺失的文件。不同清单分批准备，避免同名文件跨仓库互相覆盖。Registry 声明完全复用合成资源的设计引擎，部分重叠仍用单独计划。任务身份、用户确认、持久化与恢复策略由宿主决定。

[单模型转写](../../../crates/talechime/src/transcription.rs)与回读共用 Qwen 清单。会话按缓存位置、文件目标和元数据决定复用，首次加载校验文件。宿主选择释放时机。[声线编码](../../../crates/talechime/src/speaker.rs)提供向量，匹配库、相似度策略与角色关联留给调用方。

后端与独立功能测试、Clippy、rustdoc 通过。真实缓存测试使用合成 PCM 在 CPU 上连续转写并切换空缓存，未评估识别质量、跨平台性能或公网传输。
