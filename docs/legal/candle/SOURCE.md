# Candle 第三方来源声明

工作区的 `candle-core` / `candle-nn` / `candle-transformers` / `candle-metal-kernels` 通过根
`Cargo.toml` 的 `[patch.crates-io]` 指向 Talechime 的 Candle fork。

| 来源 | 固定版本 | 许可 | 使用方式 |
| --- | --- | --- | --- |
| huggingface/candle | `59f8e903ca80a32ea7f8514b39748fc979e69e82`（上游 tag `0.11.1`，"Bump candle version to 0.11.1 (#4081)"） | Apache-2.0 OR MIT | 全工作区统一的 Candle 计算运行时 |
| yexiyue/candle（fork） | 分支 `feat/gpu-inference`，基线同上 | 既有上游代码维持双许可，移植的 Vulkan 部分采用 Apache-2.0 | GPU 推理、融合算子与 Vulkan 后端 |

工作区固定 fork revision 为 `66a38f2dcc3561f1133691a1918b1364ea468476`。
`candle-metal-kernels` 也必须 patch：否则平台探测使用 registry 包，而 fork 的
core/nn 使用 git 子 crate，形成同版本双来源。CUDA kernels 与 candle-ug 已由
fork 内部路径依赖解析到同一 revision，不另写重复 patch。

许可全文见本目录 `LICENSE-APACHE` 与 `LICENSE-MIT`，副本同时随
`crates/voxcpm` 分发（`LICENSE.candle-APACHE` / `LICENSE.candle-MIT`），
以便 cargo-dist 的 `prepare-notices.py` 自动收集。

## 2026-12-31 · GPU 推理来源与发布边界

Vulkan 代码来自 [Qntology 固定提交](https://github.com/Qntology/candle-rocm-vulkan/tree/70bb8747e3404e008b69a6dad8bfa931f2778d11)，保留 rexlunae 等原作者归属。
随分发物保留 [NOTICE](NOTICE) 和 Apache-2.0 许可。CLI 和 GPU 引擎的许可收集脚本显式复制本目录，覆盖 Cargo 仅从子 crate 开始收集时遗漏的仓库根 NOTICE。
[固定源码](https://github.com/yexiyue/candle/tree/66a38f2dcc3561f1133691a1918b1364ea468476) 中的 FORK.md 和 VULKAN.md 记录补丁与适用范围。

Cargo 打包会忽略工作区补丁，外层宿主也不会继承它。三个模型使用 fork 特有的
`candle_nn::fused` 与 Vulkan API。按原有策略将 qwen3-tts、voxcpm、omnivoice
及转发其特性的 talechime-backends、talechime 标为 `publish = false`，从
[库发布列表](../../../.github/scripts/publish-libraries.py) 排除。保留 CLI 二进制的独立 dist 选择。
2026-10-18 的 registry 干跑结论只适用于当时的行为级补丁。恢复库发布前需让
registry 的依赖和特性可独立解析，并逐个验证打包后的 CPU、Metal、CUDA、Vulkan 构建。

## 原有 Metal 行为补丁

此前固定的 rev `02188fcc002560363e4cd549eb734ac95790dff4` 相对上游包含四项行为补丁，登记在 fork 的 `FORK.md`。已移除停用的 dense conv1d 实验。下表数值为旧基线的历史测量，尚未在 0.11.1 上复测。

| 补丁 | 位置 | 性质 | 实测 |
| --- | --- | --- | --- |
| skinny-M GEMM 用 32 行 tile | `candle-metal-kernels::mlx_gemm::select_tile_config` | 行为级，不改公开 API | VoxCPM LocDiT `m=22`：21.71 → 18.99 ms/帧（-12.5%），WAV 逐字节一致 |
| 单通道共享 FIR 直卷 | Metal conv1d 的连续 F32 / 单输入输出通道分支 | 行为级，不改 core 公开 API | IndexTTS 固定输入误差 ≤9.5e-7；其余布局回退 |
| rank-4 transpose(1,2) 连续化 | Metal copy 的精确 stride 签名分支 | 纯复制，不改 core 公开 API | CosyVoice3 / IndexTTS 转置，位级门；见下方记录 |
| 二元广播快路径 | Metal binary 的 F32 rank-3 广播分支 | 行为级，不改 core 公开 API | 广播与窄视图位级门；其余布局回退 |

其中 skinny-M 补丁来自上游 #3313 引入的 `if m < 16 { return TILE_32_32_16_2_2 }` 守卫：
`16 <= m <= 32` 时 `ceil(m/32) == ceil(m/64) == 1`，即用 32 行 tile 不增加 M-tile
数量，却被送进 64 行 tile 多算 32–42 行 padding。修正为 `m <= 32`。

宿主融合内核使用 Candle 0.11.1 的公开 custom-op / Metal API，与上述 fork 内部
launcher 分开维护。详细实现登记见固定 revision 的 `FORK.md`；验证边界见
[转置记录](../../records/cosyvoice3/cosyvoice3-metal-transpose-copy-2026-10-24.md)、
[广播记录](../../records/cosyvoice3/cosyvoice3-metal-broadcast-binary-2026-10-24.md) 与
[宿主融合记录](../../records/indextts/indextts-metal-hosted-kernels-2026-10-24.md)。

## 退出条件

当 `FORK.md` 中登记的补丁全部被上游合并或放弃后，删除 `[patch.crates-io]`、
刷新 `Cargo.lock`，并归档或删除 fork 仓库。

## ROCm 实验后端

本分支按模型启用 ROCm，移植来源与适用范围见 [Candle ROCm 清单](https://github.com/yexiyue/candle/tree/66a38f2dcc3561f1133691a1918b1364ea468476/rocm)。沿用 Qntology 的 Apache-2.0 声明，保留 Nu11ified / Manas 的 MIT 文本。AMD SDK、驱动、数学库与架构数据库不随本分支分发。
