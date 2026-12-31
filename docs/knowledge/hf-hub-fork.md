# hf-hub-multi 与上游下载能力

## 2026-12-31 独立包

当前开发版与桌面宿主固定 [hf-hub-multi 0.1.1](https://crates.io/crates/hf-hub-multi/0.1.1)，保留 `hf_hub` 导入和 `rustls-tls` 特性。两个锁文件都解析 hf-xet 和 xet-data 1.8.2。[源码](https://github.com/yexiyue/hf-hub-multi/tree/v0.1.0)合并官方 90ecc8b 与原补丁 578450c。新版本由独立仓库的 [标签 CI](https://github.com/yexiyue/hf-hub-multi/actions/runs/52916010674) 发布。旧 Git 版本和发布约束见下方历史记录。

2026-12-31，桌面原生回环限流验收发现重试日志打印完整请求地址。0.1.1 的下载重试、断点和 Xet 会话替换日志去除 URL、路径与原始错误。SDK 同时在 [下载错误映射](../../crates/talechime-backends/src/downloads.rs) 保留分类、HTTP 状态或 I/O 类型，避免把响应正文及地址转交宿主。用 [502 回环测试](../../crates/talechime-backends/tests/downloads_hf_local.rs) 检查错误链。

通用库负责匿名来源解析、样本竞速、恢复和最终校验。SDK 持有平台与 Git 对象映射，宿主控制开关。带凭据的调用不参与候选竞争。直链接口留给明确提供地址的应用，SDK 内置清单仍只包含三家平台。校验本地 blob 时不再请求主源。此变更不发布 SDK 或桌面应用。

在 macOS ARM64 上，注册表包的 `talechime-backends` 禁用默认特性后通过 51 项库测试和 17 项回环及并发测试，单独运行的公网测试 `live_platform_plan_uses_anonymous_route_and_reuses_snapshot` 自动选择 GitCode，下载并复用 87,922,568 字节快照。该结果仅覆盖 Nano 编码器。Clippy、文档和下载探针示例编译通过。

### 快照副本和 blob 同时损坏的测试边界

2026-12-31，[Windows 性能检查](https://github.com/yexiyue/talechime/actions/runs/52917233696) 暴露了不同缓存布局的差异。`hf-hub-multi 0.1.0` 在 Unix 发布相对符号链接，在 Windows 发布文件副本。仅覆盖快照时，Windows 仍可从通过摘要校验的 blob 离线重建快照。测试应先独立构造损坏的副本，确认无需网络就能恢复，再同时破坏快照和 blob，确认离线失败且联网重新下载。见[缓存恢复单测](../../crates/talechime-backends/src/downloads.rs)和[回环测试](../../crates/talechime-backends/tests/downloads_hf_local.rs)。

## 2026-12-31 权重自动选择与跨平台续传

切换独立包前，开发版和宿主锁定 [578450c](https://github.com/yexiyue/hf-hub/commit/578450c65e185e6ba28216d02a7a4072ead993c7)。同日早期的 87048ee 记录保留为历史基线。见[规格](../../openspec/changes/route-pinned-platform-weights/design.md)和[映射](../../crates/talechime-backends/src/downloads/platforms.json)。17 份资源清单中，29 条路径满足原仓库、提交、文件名、字节数和 SHA-256 的精确匹配。魔搭 27、GitCode 24、魔乐 14 条有交集。更改清单时重新核对平台版本、LFS 对象和偏移 8 MiB 处的 64 KiB 样本摘要。归档成员不参加。

fork 在原缓存锁内用独立匿名客户端请求固定 HTTPS 入口，不自动跟随跳转。魔搭需要显式 User-Agent，GitCode 按摘要和大小解析 LFS batch。三家只接受各自允许的 CDN。首个范围、长度和样本摘要均正确的候选开始下载。网络或响应异常时重新比较剩余候选，再回原源。换源沿用 v2 断点，忽略范围的候选不能清空旧前缀。检查点、磁盘或最终摘要失败立即停止。

macOS ARM64 已运行 fork 的 `live_three_platform_resume`，主源不可用时，Nano 音频编码器三次独立客户端依次从 0、4 MiB、8 MiB 写到 87,922,568 字节，最终完整 SHA-256 通过。SDK 的 `live_platform_plan_uses_anonymous_route_and_reuses_snapshot` 自动选中魔搭并在重新盘点时确认零缺失。这两个联网测试默认忽略。结果只代表本次线路，不能外推全部权重及操作系统。

## 2026-12-31 固定文件传输初版

消费者从 `91915bf` 切到 [codex/pinned-file-transfers 的 87048ee](https://github.com/yexiyue/hf-hub/commit/87048ee4299f7c300f9a737d28f33f97d1c8667f)，完整 revision 为 `87048ee4299f7c300f9a737d28f33f97d1c8667f`。远端分支已核对，两个消费者均以 Cargo.lock 解析。TaleChime 本地工作区基于 `bef8c01`，SDK 启用 rustls-tls，hf-xet / xet-data 为 1.8.2，桌面宿主锁定 1.8.0。包名及版本仍为 talechime-hf-hub 1.0.1，本次只交付 Git 依赖，已发布的同名版本不含新接口。

[固定入口](https://github.com/yexiyue/hf-hub/blob/87048ee4299f7c300f9a737d28f33f97d1c8667f/hf-hub/src/repository/pinned.rs)复用缓存锁与分片。SDK 的 [Git 对象表](../../crates/talechime-backends/src/downloads/git-blobs.json)按仓库、提交和文件名索引。用官方固定提交的 `/api/models/{repo}/revision/{commit}?blobs=true` 核对引擎 JSON、MOSS、宿主辅助资源与 Bandit，共 29 组提交、263 个去重文件。92 个 Git 文件记录 blobId，其余 LFS 使用清单内容 SHA-256。更新清单时同步核对 siblings 的 rfilename、lfs.sha256 或 blobId，运行时不查询此 API。Git 在发布前另验 Git 对象摘要。自定义宿主新增的未知文件缺少 Hub 元数据时默认以清单 SHA-256 存储，若实际是 Git 文件须先补表才能复用上游 Git 名称。

| 场景 | 处理及验证 |
| --- | --- |
| 现有快照、并发等锁 | SDK 先离线核验快照。fork 取得锁后复验 blob。回环覆盖两写者、同大小损坏、共享引用和 Git 移除 |
| 断点 v1 → v2 | 旧摘要、大小、分片布局及文件边界一致才复用。新记录增加固定身份范围，异常记录隔离。无记录的稀疏长度不算进度 |
| 进程取消 | macOS 与 Linux ARM64 回环子进程收到 5 字节后取消，父进程仅请求 5–12，校验全部 13 字节，重新盘点无请求。覆盖断点保存失败。异常退出与 Windows 副本见下文，未测试断电 |
| Xet 与 HTTP | 初始化 15 秒，开流和首片段共 30 秒，后续输出 90 秒。OutputDeadline 仅表明未产出重建片段。HTTP 连接与读取超时分别为 15、90 秒，临时范围错误最多加试两次。排队和本地校验独立 |

### 87048ee 的传输计数与故障验收

hf-xet 1.8 的单条乱序流公开文件进度，底层 [FileDownloadSession](https://github.com/yexiyue/hf-hub/blob/87048ee4299f7c300f9a737d28f33f97d1c8667f/hf-hub/src/xet.rs) 还可读取 `report().total_transfer_bytes_completed`。客户端共享运行时和并发预算，每文件每次尝试独立建会话，多个范围共享一次累计读数。关闭块缓存，避免命中被折为接收量。该路径关闭会话遥测。等待输出期间每 100 毫秒采样，结束前再读一次，取消随流释放。统计由数据层分批更新，可能压缩或按重试高水位计算，不包含所有协议开销，不能用于流量计费或判断单连接空闲。SDK 在切换尝试时重置，旧协议只推送逻辑进度变化。

- macOS，独立 SDK 使用 hf-xet 1.8.2，官方 MOSS 固定权重在 2.94 秒首次观察到 174,899 字节载荷，覆盖为零。4.77 秒首次观察到 67,093,117 字节覆盖，载荷 145,308,722 字节。按 8 MiB 逻辑门槛轮询停止，整批重建会超出门槛。未完成 MOSS 全文件。
- CAS 建连上限 10 秒，每次读取空闲上限 20 秒，关闭内部自动重试。回环服务接受真实重建请求后不回包，约 20 秒触发一次 Auto 同源 HTTP 回退，最终验证完整，未标记输出超时。受控时钟单独验证持续采样时 30 秒输出期限不延长。初始化、输出和排队各自独立。
- macOS 本地与 Linux ARM64 容器各 215 项 fork 单测，macOS 另有 2 项 future size、22 项文档测试。[Windows 与 Ubuntu CI](https://github.com/yexiyue/hf-hub/actions/runs/52898069736) 各 17 项传输检查。子进程同步 1 MiB 后直接退出，未执行析构，父进程只续最后 3 字节，核验完整内容。第二个 revision 复用同一 blob，删除首个快照后副本与共享 blob 完好。Unix 校验相对链接，Windows 校验普通文件。
- SDK 在 macOS 与 Linux ARM64 容器各通过 49 项单测、11 项回环集成、6 项并行传输测试，分别覆盖暂停恢复、离线复用和 SDK 移除。Linux Rust 1.99 构建依赖 gemm-f16 在该 ARM64 环境需要 `RUSTFLAGS="-C target-feature=+fp16"`。Windows 仅核验 fork，未用 SDK 运行真实移除流程。

### 早期真实权重限额抽样（c11c21b）

macOS，运行 [download_progress_probe](../../crates/talechime-backends/examples/download_progress_probe.rs)。MOSS Realtime `75682787d8e2fcc73faca37ba2931453ca9c4022/model.safetensors` 共 4,663,931,664 字节。各组独立 HF_HOME、HF_XET_CACHE 和 Hub 缓存，2 路、40 秒或逻辑量 8 MiB 后停止。下表为首个正逻辑进度，整块到达会超过预算。未观察到协议切换或输出超时。

| 来源 | Auto 实选 Xet | 强制 HTTP | 强制 Xet |
| --- | --- | --- | --- |
| 官方 | 7.69 秒 | 1.64 秒 | 5.14 秒 |
| HF Mirror | 7.31 秒 | 1.79 秒 | 8.05 秒 |

HTTP 首次观察载荷分别为 14,453 和 14,447 字节。Xet 乱序流只提供重建输出，网络量未知。官方强制 Xet 组由旧桥接器先触发预算停止。首输出前空窗足以使旧界面误报，无法据此评价完整权重速度、复原每个网络包或认定断网。目录/文件组的 AggregateProgress 证据不能移用到此路径。

普通回归使用本地回环，代理环境给 localhost、127.0.0.1、::1 设置 NO_PROXY。fork 全特性 212 单测、2 项 future size、22 文档测试。SDK 无默认特性 49 单测、11 本地端到端、6 并行传输，另跑 MOSS 多批次计划测试及协议 v7 的 23 项测试。相关格式、Clippy 和 rustdoc 通过。[未完成验收](../../openspec/changes/support-pinned-http-transfers/tasks.md)单列，不代表发布或三平台实机验收。

## 历史基线

2026-11-05 核对。当时维护仓库为 [yexiyue/hf-hub](https://github.com/yexiyue/hf-hub)，传输补丁分支 `codex/resumable-http-downloads`，消费者以工作区 `Cargo.toml` 中的完整 Git `rev` 固定版本。TaleChime 不再保留 hf-hub vendor 副本；共享缓存、锁、blob 与快照仍由 hf-hub 管理。

## 源码与边界

HTTP 补丁基于官方 1.0.0 对应提交 `dcf865adacf7cbb750038d6521deb16c670ffd42`；本次迁移不升级上游基线。完整历史、Apache-2.0 许可证及补丁清单保存在 fork 的 `FORK.md` 与 crate 内 `SOURCE.md`。不依赖宿主的 workspace patch，不把下载实现复制回应用。

- 单文件支持 Xet / HTTP：SDK 默认 Auto，优先使用元数据声明的 Xet，端点不支持或网络失败时回退 HTTP；可显式指定传输策略。
- 元数据缺失的绝对 HEAD 跳转、凭据隔离、禁止 HTTPS 降级及跳转上限。
- 保留官方缓存发布路径和文件锁；Range 续传、状态/范围/长度和可用 SHA-256 校验。
- 每文件最多四个缺失范围、全局四个执行槽；Xet 使用官方乱序流与内部自适应并发。两种传输共用持久化断点，签名 URL 刷新时验证内容身份。
- 应用任务、暂停状态、重启恢复和速率/ETA 由宿主负责；不向宿主协议暴露 HF/Xet 内部类型。

Git 依赖解决维护与构建复现，不等于 SDK 可以发布到 crates.io。Cargo 发布会移除 Git 来源；发布前须采用提供这些 API 的上游正式版本，或独立命名的补丁 crate，并更新发布流程。2026-12-26 起采用独立包 `talechime-hf-hub =1.0.1`，库名保持 `hf_hub`。发布脚本按固定 revision 校验 fork 的包名、版本和发布来源，再按依赖次序发布 SDK。

## 上游已有需求

| 需求 | 当前证据 | 处理建议 |
| --- | --- | --- |
| Rust HTTP 中断续传 | [Issue #196](https://github.com/huggingface/hf-hub/issues/196)、[PR #170](https://github.com/huggingface/hf-hub/pull/170) 均为 open | 补充 HTTP 分片断点与验证证据；不重复开续传 issue |
| 镜像缺失 ETag | [Issue #163](https://github.com/huggingface/hf-hub/issues/163) 为 open；维护者要求复测 main/1.0.0 | 补充无 ETag 的绝对 308 复现，与已处理的相对跳转区分 |
| 中途 body 失败 | [PR #227](https://github.com/huggingface/hf-hub/pull/227) 为 open；[Issue #229](https://github.com/huggingface/hf-hub/issues/229) 针对 stream | 整次重试与断点续传是不同需求，分开评审 |
| Xet future 取消后 poller 存活 | [PR #205](https://github.com/huggingface/hf-hub/pull/205) 为 open | 不重复提交同一生命周期修复 |
| 下载时网络有流量、文件仍为零 | Rust main `473de9430b0fbc544fb1d91102180eb713f8dc87` 的 poller 只转发逻辑重建字段，上传已转发网络字段 | 单独提交下载网络统计 PR，与 HTTP 续传补丁分开 |

PR #170 的维护者指出 Xet 文件可能乱序写入、有空洞，因此不能按文件长度追加续传。当前 fork 使用 hf-xet 1.8 的乱序流获得真实偏移，单独计算覆盖范围，仅将各片连续有效前缀持久化；新客户端或 HTTP 回退都读取这些有效前缀。没有断点标记的旧临时文件不视为连续数据。

## Python 对照

以已发布 [huggingface_hub v2.4.0](https://github.com/huggingface/huggingface_hub/releases/tag/v2.4.0) 为准核对源码：

- [PR #4400](https://github.com/huggingface/huggingface_hub/pull/4400) 已合并网络传输/文件重建双进度。[实现](https://github.com/huggingface/huggingface_hub/blob/v2.4.0/src/huggingface_hub/utils/_xet_progress_reporting.py) 分别消费 `total_transfer_bytes_completed` 与 `total_bytes_completed`，不能把前者冒充文件完成百分比。
- 早期 [Issue #4058](https://github.com/huggingface/huggingface_hub/issues/4058) 与 PR #4059 仍显示 open，不表示当前仍没有修复；Xet 侧旧 [PR #791](https://github.com/huggingface/xet-core/pull/791) 已关闭且未合并，后续方案是 #4400。
- [`snapshot_download(max_workers=8)`](https://github.com/huggingface/huggingface_hub/blob/v2.4.0/src/huggingface_hub/_snapshot_download.py) 控制并行文件数，不等于一个 HTTP 文件有八路分片。Xet 自行调度范围请求。
- [`http_get`](https://github.com/huggingface/huggingface_hub/blob/v2.4.0/src/huggingface_hub/file_download.py) 能在同一次调用的网络异常后，按已收到字节发 Range 重试，并处理服务端忽略 Range 的情况。但 `_download_to_tmp_and_move` 使用唯一临时文件，失败/中断后在 `finally` 中清理，不能据此宣称支持应用重启后继续未完成文件。
- Python 高层下载函数不提供桌面应用持久化的“Paused 任务列表”。应用任务层仍有独立职责。

## 2026-12-31 改造前的共享缓存路径复核

固定版本 `91915bf8fc5b394352411ef6d839759d369e3f41`，hf-xet 1.8.0。下节聚合事件适用于 XetFileDownloadGroup 的文件轮询器。SDK 的 [download_file](../../crates/talechime-backends/src/downloads.rs) 没有 local_dir，走 [缓存传输](https://github.com/yexiyue/hf-hub/blob/91915bf8fc5b394352411ef6d839759d369e3f41/hf-hub/src/repository/download.rs#L555-L586) 和 XetDownloadStreamGroup。Journal 在初始断点和有效写入时发 Progress，此路径没有网络 AggregateProgress。只改桥接器不能取得网络活动。初始化 15 秒后，首片段 30 秒及下一片段 90 秒限制的是流输出，不能证明网络已停。HTTP 选择仍依赖 Hub 专有元数据。

[固定资源传输提案](../../openspec/changes/support-pinned-http-transfers/proposal.md)覆盖 fork 与 SDK 的交付边界，共用断点、先验清单验证、普通 HTTP 兼容和进度观测。新路径实测见本文开头。旧记录中的协议、速度和回退只适用于当时的样本。

## Xet 修复范围

上游 [PR #240](https://github.com/huggingface/hf-hub/pull/240) 已提交：新增下载聚合事件中的网络字节、当前已发现的网络总量与网络速率，保持现有文件重建统计含义；私有 Xet 适配函数负责映射，CLI 和示例负责展示。成功结束前停止并等待 poller，再发送最终聚合快照，覆盖低于轮询间隔的短下载。网络传输完成不代替文件重建成功。修复已包含在当前 fork 中。

同一固定 MOSS Realtime 权重、独立临时缓存、90 秒 / 8 MiB 网络字节预算的真实探针，在 9.251 秒观察到 10,139,690 网络字节、重建字节仍为零；首次观察到网络进度约 7.501 秒。这验证新增事件可报告真实传输，不是完整文件验收。预算轮询会有少量超额。

上游 PR 解决网络进度不可见，独立于 fork 的 Auto/续传实现；PR 最终不包含 README 改动，额外评论已删除，说明与验证合并在描述中。当前 SDK 默认 Auto，两种传输都保留有效断点。实际速度、恢复与 MOSS 有界验证见[新记录](../records/downloads/xet-auto-fallback-2026-11-05.md)；完整生产模型、推理和 Windows 实机不由这些样本证明。
