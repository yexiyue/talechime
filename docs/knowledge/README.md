# 项目知识库

2027-01-02，宿主在子进程检查 GPU 时，先通过 [set_host_gpu_probes](../../crates/talechime-backends/src/devices.rs) 禁止进程内探测，通过后再开放对应设备。单纯过滤目录结果过晚，模型加载也会枚举驱动。见[回归测试](../../crates/talechime-backends/tests/host_probes.rs)。

[VoxCPM2 Vulkan 首次参考编码](../records/tts-core/voxcpm-vulkan-reference-2027-01-01.md)记录单次卷积超过批预算时的因果分块、缓存一致性与验证边界。后续[参考编码合批](../records/tts-core/voxcpm-vulkan-batching-2027-01-01.md)补充双卡验证与首段延迟。

[统一 GPU 分支与 Windows HIP 构建](../records/tts-core/gpu-inference-windows-2027-01-01.md)记录分支来源、SDK 布局、设备拒绝和待验项。
[Windows 可移植 Vulkan 验收](../records/tts-core/portable-vulkan-windows-2027-01-01.md)保留 RTX 性能、AMD 超时及 OmniVoice 注意力修复证据。

[Windows Radeon 独显与 ROCm](decisions/candle-rocm.md)记录独立构建、设备选择、回滚及三模型真机验收边界。另见 [RX 9060 XT 设备实测与精度修复](../records/tts-core/radeon-gfx1200-2027-01-01.md)和[三模型同卡基准、复用与回退定位](../records/tts-core/radeon-gfx1200-abba-2027-01-02.md)。录图地址复用问题见[HIP Graph 回放验收](../records/tts-core/radeon-hip-graph-2027-01-02.md)。最新 [Radeon 残差融合与 Metal 对照](../records/tts-core/radeon-residual-2027-01-02.md)记录规约顺序、回放生命周期和音频回归。

[可移植 Vulkan 运行时复测](../records/tts-core/portable-vulkan-macos-2027-01-01.md)区分固定基线、独立校准、输出差异和待验证的 Windows 设备。
[三模型融合算子和 Vulkan](decisions/candle-vulkan.md)记录设备选择、运行时缓存、固定来源与 2027-01-01 跨平台接续注意事项。

[RTX 5070 Vulkan 正式构建复测](../records/tts-core/rtx5070-vulkan-release-2026-12-31.md)记录本地 Candle 候选的矩阵与卷积分派、三模型性能和音质边界。默认依赖未切换。

[RTX 5070 矩阵计算与同步复测](../records/tts-core/rtx5070-vulkan-sync-2026-12-31.md)补充第二轮正式对照、分块回写和音质差异。

[RTX 5070 协作矩阵与显存常驻复测](../records/tts-core/rtx5070-vulkan-coop-2026-12-31.md)记录三组矩阵基准、量化管线回退和三款模型的实时性与音质。

[RTX 5070 Qwen 解码与 CUDA 对照](../records/tts-core/rtx5070-vulkan-qwen-2026-12-31.md)记录 BF16 投影、KV 复用、声码器分层缓存和三模型长句的实时性边界。

[RTX 5070 Vulkan 音频卷积与 Q8 重放](../records/tts-core/rtx5070-vulkan-audio-q8-2027-01-01.md)记录着色器寻址回归、两版正式构建、重放取舍、CUDA 差距与音频变化。

[对白提取的对齐与内存](decisions/dialogue-isolation.md)记录 Bandit v2 分块、输出轴顺序和真实验证边界。


[独立推理进程](decisions/native-runtime-upgrade.md#独立推理与可选依赖)记录独立引擎构建、候选暂存、协议 v4 管道交付、cuDNN 依赖隔离和 IndexTTS 卷积自检的边界。

[模型资源与推理会话的归属](decisions/model-resource-ownership.md)记录固定清单、单模型回收、设计计划、转写复用与声线编码边界。2026-12-30 补充 SenseVoiceSmall 转写与回读的参数隔离验证。

保存和迭代开发中的规划、技术决策与可复用经验。开始任务先查相关条目，再核对当前源码、锁定依赖和所属规格；日期、平台或版本不同的历史结论不是当前行为的证明。维护流程见 [AGENTS.md](../../AGENTS.md#开发与知识积累工作流)。

[固定参考身份](../reference-synthesis.md#参考身份与默认音色)记录 Qwen 同 ID 重新安装后的提示失效与 VoxCPM 自然旁白的使用边界。

[只读回读](../readback.md)记录默认完整复核、显式启用 SenseVoice 增删初筛、复核范围和超时。

[共享事务锁与临时目录并发回收](lessons/windows-voice-scratch-leases.md#2026-12-29-共享事务锁与临时目录并发回收)记录 Linux 检查点锁忙与音色租约回归。

## 内容索引

| 记录 | 内容与适用边界 |
| --- | --- |
| [推理环境和音频依赖](decisions/native-runtime-upgrade.md) | 2026-12-26，ORT 单环境、Candle 0.11.1、文本身份、重采样与 macOS CoreML 发布链接 |
| [工具链与工程](toolchain.md) | 原生依赖、feature、构建与平台经验；带日期条目保留当时环境，版本和来源以当前 manifest/lock 为准 |
| [Kokoro 中英混读](../kokoro.md#中英混排开发中2026-11-11) | 英文词典及神经未知词后备、历史官方音素对照和验证边界；人工听感待完成 |
| [TTS 后端官方能力差异初审](plans/tts-backend-parity-audit-2026-11-11.md) | 七类后端的多语言、文本处理、公开能力与验收缺口；静态初审和后续验证顺序 |
| [原生文本资源经验](lessons/native-text-resources-2026-11-11.md) | FST 严格代价比较、跨卷输入物化；官方文本 fixtures 与离线准备验证边界 |
| [固定后端能力验收](../records/tts-core/official-backend-parity-2026-11-11.md) | 本轮本机 285 项官方输入/真实矩阵已交付，CUDA 延期；合成条件、产品策略及历史数值/听验失败单列 |
| [hf-hub-multi 与下载能力](hf-hub-fork.md) | 注册表 0.1.1、固定权重三平台选源和续传、历史 Git 来源、HTTP/Xet 传输、断点语义、2026-12-31 固定文件传输、Git 对象表、独立传输载荷、跨进程回环续传、三平台 fork 验收与真实权重抽样、SDK 发布限制；上游状态需在再次使用时核验 |
| [Hub 资源完整性摘要](lessons/hub-resource-integrity-2026-11-12.md) | 固定 revision 的 LFS 和 Git 文件摘要来源，保留 11 月引入校验时的范围 |
| [直接读取 Hub 缓存的阶段验证](../records/resources/hf-cache-direct-2026-11-12.md) | 11 月 Qwen、MOSS Nano、Kokoro 的 macOS CPU 离线合成与分离加载验证 |
| [公开模型仓库整理](../records/resources/hf-reorganization-2026-12-19.md) | 12 月 19 日按后端和共享组件调整目录，核验 62 个文件及三个清单。Kokoro、CosyVoice3 在 macOS CPU 合成，IndexTTS 仅验资源 |
| [TTS 性能优化方法](tts-performance.md) | 跨后端测量、准确性门禁、模块边界与候选取舍；不能把一个模型或设备的收益推广到其他路径 |
| [OmniVoice 推理与验证](../omnivoice.md) | 自动语言、设计标签、参考音色及本轮结构/真实生成与待听验边界 |
| [OmniVoice 性能现状](omnivoice-performance.md) | 当前执行路径、官方对照口径、受限优化和撤回项，实测结论仍按设备和版本区分 |
| [会话与宿主集成背景](booksource.md) | 历史所有权和计划入口演进，含 TRNovel 与旧协议背景；不能用于恢复已删除的书源模块或 wire 命令 |
| [Windows 音色临时文件与独立租约](lessons/windows-voice-scratch-leases.md) | Windows 已验证：内容重开、目录发布与回收的 lease 边界；其他平台本轮未验证 |
| [编辑后重新打开音色](lessons/voice-description-integrity.md) | 2026-12-19，v3 参考指纹与资产摘要分工，编辑后读取、缓存物化和重导回归 |
| [Fish Audio Drama 3 集成调研](plans/fish-drama-3-2026-12-19.md) | 候选，云端多人请求缺口、S3 Pro 对照与本地内存约束，未试听 |
| [Fish Audio Windows 代理](lessons/fish-audio-windows-proxy.md) | 2026-11-11 单机云合成代理排查，真实试听与克隆仍未验收 |
| [HeyGen provider 实施验收](../records/tts-core/heygen-cloud-provider-2026-11-11.md) | 2026-11-11 Windows mock 与真实 MP3 合成/解码通过，PCM、人工听感和其他平台未验收 |

既有专题指南继续使用原路径，不为整理知识库而搬迁文件。新增规划、决策和踩坑记录时，在此表补充入口、状态及适用边界。

## 新内容放在哪里

| 位置 | 职责 |
| --- | --- |
| `knowledge/plans/` | 持续迭代的阶段规划、依赖和待验证问题，明确候选/已决定/已实现/已验证；不代替已批准的实施任务 |
| `knowledge/decisions/` | 有背景、备选方案、取舍依据、影响和重新评估条件的技术决策 |
| `knowledge/lessons/` | 故障触发条件、根因、处理方式、验证与预防；有实际条目时再创建目录与文件 |
| [OpenSpec](../../openspec/changes/) | 功能要求、设计和执行任务；知识笔记不自动扩展范围或授权实现 |
| [历史台账](../records/README.md) | 特定日期、版本、设备的验收、实验及阶段规划快照，保留原始结论与失败边界 |
| [开发规范](../development.md)、[架构](../architecture.md)及后端指南 | 当前可执行的工程要求、公开行为与使用方式 |
| [AGENTS.md](../../AGENTS.md) | 简短且长期必须遵守的约束，以及开发工作流 |

同一事实只维护一个来源，通过链接连接知识、规格和证据。可复用经验经验证后提炼进领域指南或开发规范；只有长期稳定的约束提升到 AGENTS，案例和原始依据保留在原处。

## 一条记录需要什么

记录日期与状态、适用版本/平台、问题或目标、触发条件、原因与备选取舍、处理方式、验证证据、相关链接和未解决项。简单结论不必机械地拆出全部章节，也不为每次会话生成流水账。

原生依赖写清源码 revision 和 feature 组合；真模型证据写清权重/转换来源、输入、精度、实际设备与执行路径。数值对照、有效 PCM、人工听感、性能测量、宿主集成和发行分别说明，普通测试不能下载模型或冒充真模型验收。具体门禁复用已有指南，不在此维护第二套限额或命令。

新证据推翻旧结论时，更新现行知识与领域指南，并链接新证据；历史台账不覆盖旧数据，可添加注明日期的更正或新记录。不得抹去未通过项、撤回实验或未执行的人工试听。密钥、私人音频/正文、模型权重和运行产物不进入知识库。

- [Kokoro 数字全角百分号支持](decisions/kokoro-numeric-percent.md)：text-v5 数字规则、孤立符号拒绝、旧任务身份边界与真实 CPU PCM 验证。

2026-12-26 [宿主已规划的合成单元](../architecture.md#宿主已规划的合成单元)记录 Qwen 180 字节再次切分问题、八种模型的显式校验、回读重试与流完成约束。核心单测验证跳过自动分段和拒绝超限，未验收所有设备。

[RTX 5070 整批重放与 KV 缓存](../records/tts-core/rtx5070-vulkan-graph-kv-2027-01-01.md)记录 VoxCPM2 投影合并、设备缓存增量更新、实际重放命中率和三轮 CUDA 对照。

[RTX 5070 跨帧重放与随机采样](../records/tts-core/rtx5070-vulkan-frame-sampling-2027-01-01.md)记录固定地址重放的声学码差异、FP16 融合和去噪对照，包含三轮 CUDA 配对数据。

[Windows Vulkan 显存与 CPU 回退](../records/tts-core/rtx5070-vulkan-placement-2027-01-01.md)记录独显 BAR 与共享内存的区别、AMD 半精度舍入问题、三模型常驻交替测试和独立进程 CUDA 对照。

[Windows Vulkan 采样、解码器投影与局部复制](../records/tts-core/rtx5070-vulkan-decoder-2027-01-01.md)记录 Qwen 并列值处理、VoxCPM2 长句回退及实验开关、同卡 CUDA 三轮复测与音质检查。
