# Hugging Face 运行资源整理

2026-12-19 在 [yexiyue/talechime-resources](https://huggingface.co/yexiyue/talechime-resources/tree/main) 完成目录切换。受影响的三个后端按不可变提交取文件。此次只整理公开模型资源，未向模型仓库加入参考音色、私人素材或工程数据。TaleChime 和 CastGlean 源码配套更新尚未随应用发版。

- 原提交为 [aec04d67](https://huggingface.co/yexiyue/talechime-resources/tree/aec04d67e67f8e309ec8996f161d134b43e4ecd7)。使用该父提交作为写入条件，单次切换到 [acb7cf42](https://huggingface.co/yexiyue/talechime-resources/commit/acb7cf4233eb29d6288e1d6d76d5bc5ddf82284b)。
- 移动 44 个文件，其中 20 个大文件在仓库内复用原对象。删除旧版元数据及重复许可 5 份，更新根目录说明与 Git 属性。文件数从 67 降至 62，当前快照由 5,763,271,676 字节减至 5,763,171,498 字节。仍在使用的权重均保留，未改写历史。净减 100,178 字节只表示两个快照的大小差。

## 新目录

| 原路径 | 新路径 | 文件数 |
| --- | --- | ---: |
| `native/kokoro-zh-v3` 的共用文件和 `native/kokoro-g2pw-v3` | [kokoro/runtime-v3](https://huggingface.co/yexiyue/talechime-resources/tree/main/kokoro/runtime-v3) | 9 |
| `kokoro/misaki-zh-v1` | [kokoro/misaki-zh-v1](https://huggingface.co/yexiyue/talechime-resources/tree/main/kokoro/misaki-zh-v1) | 10 |
| `kokoro/g2pw-context-v1` | [kokoro/g2pw-context-v1](https://huggingface.co/yexiyue/talechime-resources/tree/main/kokoro/g2pw-context-v1) | 6 |
| `native/cosyvoice3-v3` | [cosyvoice3/runtime-v3](https://huggingface.co/yexiyue/talechime-resources/tree/main/cosyvoice3/runtime-v3) | 7 |
| `native/indextts-v3` | [indextts/runtime-v3](https://huggingface.co/yexiyue/talechime-resources/tree/main/indextts/runtime-v3) | 13 |
| `frontend/indextts-v6` | [indextts/frontend-v6](https://huggingface.co/yexiyue/talechime-resources/tree/main/indextts/frontend-v6) | 10 |
| `frontend/wetext-0.1.0` | [shared/wetext-0.1.0](https://huggingface.co/yexiyue/talechime-resources/tree/main/shared/wetext-0.1.0) | 5 |

退役的是不带 g2pW 的 Kokoro 组合。原清单的 113 条文件记录全部包含在带 g2pW 的 120 条记录中，100 个预置音色相同，来源记录覆盖旧版输入。两份 README 仅组合名称不同。删除旧目录的 `manifest.json`、`PROVENANCE.json`、`README.md` 及两份字节完全相同的 `LICENSE-APACHE-2.0` 和 `LICENSE-PYTORCH` 副本。有效版本的[来源](https://huggingface.co/yexiyue/talechime-resources/blob/main/kokoro/runtime-v3/PROVENANCE.json)、许可、模型、配置和导出记录均可公开读取。

## 核验方法

1. 从未登录的连接核对固定提交、整棵文件树、文件名和字节数。41 个普通 Git 文件完整读回并核对内容。21 个大文件核对远端 SHA-256、大小和匿名范围读取。完整内容复核分别用了 11 个本机已验证对象、7 个匿名流式读取的 IndexTTS 字典及图和 3 个下载到隔离缓存的 WeText 大文件。62 项全部匹配，没有重复下载整库。
2. [Kokoro](../../../crates/talechime-backends/src/kokoro/distribution-context-inputs.json)、[CosyVoice3](../../../crates/talechime-backends/src/cosyvoice3/resources.json) 和 [IndexTTS](../../../crates/talechime-backends/src/indextts/resources.json) 分别固定 20、8 和 22 条本仓引用，去重为 44 个运行文件，共 5,763,005,435 字节。50 条 revision 和 35 条 filename 更新。逐条核对逻辑路径、长度、摘要及推理身份不变，其余 116 条上游记录未动。
3. 当前机器的 29 个已有文件共 5,440,886,759 字节。先通过 Hub 客户端预查无需下载，再为新提交解析到相同缓存对象，保留所有旧快照。其他机器首次使用新清单可能需要联网准备。运行时只按清单定位文件，缺少新快照时不回查旧路径。
4. CastGlean 在默认缓存盘点 11 个朗读模型，仍有 6 个就绪。另用音色工具的匿名读取函数核对主分支提交、文件列表，读回根说明、Kokoro 清单和 WeText 中文 tagger 图。音色 Dataset 的发行与整库复验仍是独立工作。

[评测登记](../../../tools/tts/backend-variants.json)的三个变体此前还指向早期分发清单或转换配方，已改用上述运行清单。14 个变体都按登记的清单逐项复核资源修订。[回归测试](../../../tools/tts/test_text_matrix.py)修改前定位到这三处差异，更新登记后评测工具 31 项测试通过。保留历史来源及旧测试结果。这次核对没有重新生成整个文本矩阵。

## 实测范围

macOS 26.6.2，Apple M4 Pro，CPU。启用 `kokoro,cosyvoice3,indextts` 的后端库测试 67 项通过，2 项默认忽略。格式、Clippy 和 rustdoc 通过。另显式运行 [cache_direct_real](../../../crates/talechime-backends/tests/cache_direct_real.rs) 中的三个用例。

| 路径 | 结果 |
| --- | --- |
| Kokoro 离线加载及生成 | 端点不可用。24 kHz，58,200 个样本，峰值 0.4172，测试共 8.80 秒 |
| CosyVoice3 预备 | 隔离缓存保留已核验的 7 个输入，通过实际下载流程补齐 5 个共享 WeText 文件，共 7,954,361 字节，27.72 秒。12 个输入均通过长度和 SHA-256 核验 |
| CosyVoice3 离线加载及生成 | 端点不可用。正弦测试参考，24 kHz，5,760 个样本，峰值 0.0882，测试共 86.42 秒 |

IndexTTS 检查了此仓的全部引用。上游 `IndexTeam/IndexTTS-2.5` 的 `qwen0.6bemo4-merge/model.safetensors` 本机缺少 1,192,135,096 字节，未补下该权重或做真实合成。用例耗时包括校验与加载，不用于推理速度排序。没有进行物理断网、Windows、CUDA 或人工听感验收。
