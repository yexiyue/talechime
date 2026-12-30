# 本地对白提取

`talechime` 的可选 `dialogue-isolation` feature 提供 [DialogueIsolator](../crates/talechime/src/dialogue.rs)。可单独启用，不需要 CLI、转写、TTS、Python 或 GPU。调用方选择录音并确认其用途，持有可变会话，安排阻塞工作，决定是否使用输出。它不区分具体说话人，也不能保证消除配乐或保留每次呼吸。

## 调用

1. `DialogueIsolator::manifest()` 返回 [固定清单](../crates/talechime/src/dialogue/model.rs)。使用现有 Hub 缓存盘点和准备计划，只有调用方显式准备时才下载。
2. `DialogueIsolator::load(cache)` 验证实际载入的字节并建立 CPU 会话。多个模型共用进程内 ORT 环境，推理会话各自持有。
3. `isolate(cache, mono, hz, cancelled)` 接收 8–192 kHz、归一化单声道 f32，最长 60 秒，返回同采样率、同样本数的浮点对白。保留原声供比较。输出不做响度标准化，写入整数格式前检查峰值。
4. 每次传入相同缓存根。遇到 `ResourceChanged` 释放旧会话，重新盘点并验证后建立新会话。调用方在原生调用间协作取消，取消或错误均无部分结果。释放会话即可回收持有的权重。

## 模型与许可

Bandit v2 由 Karn N. Watcharasupat、Chih-Wei Wu 和 Iroro Orife 发布。[原始权重](https://zenodo.org/records/12701995)与 [Rostrum Studios ONNX 转换版本](https://huggingface.co/rostrumstudios/bandit-v2/tree/45ebc82c605dd67b730a357ff0917cf1add6e2a6)标注为 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。Rostrum 从 multi 检查点保留对白掩码头，复数表示为实虚部数对，频谱和逆变换在模型外执行。SDK 读取该 ONNX 文件，不修改、内嵌或重新发布权重。代码许可与权重许可独立，分发方须核对署名、变更说明及许可义务。

## 验证

普通测试不下载权重。真实验证只读取调用者提供的缓存。

```sh
cargo test -p talechime --no-default-features --features dialogue-isolation --lib dialogue
cargo test -p talechime --no-default-features --features dialogue-isolation --lib offline_bandit_reuses -- --ignored --nocapture
```

第二条需设置 `TALECHIME_TEST_HUB`。数值对照另设 `TALECHIME_DIALOGUE_FIXTURES`，运行同一命令的 `offline_bandit_matches_reference` 过滤器。输入为 0 到 3 四组小端单声道 f32 文件，每组 `.mix`、`.clean`、`.reference` 分别为混音、干净目标和同分块参考实现输出，均为 48 kHz、8 秒。只使用有权处理的语料，不将其放入版本库。
