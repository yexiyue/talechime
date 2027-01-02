# TaleChime · 叙铃

用 Rust 在本地合成语音。传入文本和音色，按块读取 PCM，或交给内置播放器连续朗读。适用于阅读器、有声书工具和离线语音应用。

[Rust API](docs/library.md) · [模型与性能对照](docs/tts-backends.md) · [CLI](docs/cli.md) · [JSON Lines v7](crates/talechime-protocol/README.md) · [下载](https://github.com/yexiyue/talechime/releases) · [更新日志](CHANGELOG.md)

## 快速开始

只想先看数据流？在仓库根目录运行 `cargo run --locked -p talechime --example synthesize`。这个示例使用模拟后端，无需模型或音频设备。

要合成真实语音，使用 Rust 1.99+，将应用和本仓库放在同一父目录。以下示例只启用 MOSS Nano，默认使用 CPU。

```toml
[dependencies]
talechime = { path = "../talechime/crates/talechime", default-features = false, features = ["moss-nano-candle"] }
tokio = { version = "1", features = ["macros", "rt", "time"] }
```

在应用的工作区根 `Cargo.toml` 中复制[本仓库的 `[patch.crates-io]` 配置](Cargo.toml)。Cargo 不会继承依赖仓库的补丁，四个 Candle 包需要使用同一提交。

```rust
use talechime::{Engine, ModelOptions, run_local};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_local(async {
        let options = ModelOptions::new("moss", "./models");
        let mut engine = Engine::prepare(options, |_| {}).await?;
        let voice = engine.capabilities()?.default_voice;
        let pcm = engine.synthesize_pcm("你好，世界。", &voice, None, 4 * 1024 * 1024).await?;
        println!("{} Hz, {} samples", pcm.sample_rate, pcm.samples.len());
        engine.close().await?;
        Ok::<_, Box<dyn std::error::Error>>(())
    }).await
}
```

首次准备可能下载数 GB 权重。重复合成时复用同一个 `Engine`。`synthesize_pcm` 的最后一个参数是字节上限，超限会返回错误。长文本可改用 [`synthesize` 按块读取](docs/library.md#准备和直接合成)，或启用 `playback`，按实际播放进度暂停和恢复。

## 模型

| 模型 | 适合的用法 | Cargo feature |
| --- | --- | --- |
| MOSS Nano / Realtime | 内置音色朗读、连续播放（Realtime 需 GPU） | `moss-nano-candle` / `moss-candle` |
| Kokoro 1.1 | 中文预置音色、中英混读 | `kokoro` |
| Qwen3-TTS | CustomVoice 预置音色、Base 参考克隆 | `qwen` |
| VoxCPM2 | 固定参考克隆、流式生成 | `voxcpm` |
| OmniVoice | 多语言音色设计、按语义段输出 | `omnivoice` |
| CosyVoice3 / IndexTTS 2.5 | 风格指令、情绪控制等实验能力 | `cosyvoice3` / `indextts` |

通过 `model_catalog` 查询当前构建和设备支持的模型。权重需单独准备，音色、风格和流式能力详见[后端清单](docs/tts-backends.md)。

## GPU 与实测范围

以下三台机器均测试了 **Qwen3-TTS 0.6B CustomVoice、VoxCPM2 2B Q8_0（固定参考音色）和 OmniVoice 0.6B** 的长短句。表中列的是实测设备，其他型号需在本机探测。

| 平台 | 实测设备 | 原生后端 | Vulkan |
| --- | --- | --- | --- |
| macOS | Apple M4 Pro | Metal | MoltenVK |
| Windows | NVIDIA GeForce RTX 5070 | CUDA | NVIDIA 驱动 |
| Windows | AMD Radeon RX 9060 XT 16 GB | ROCm / HIP，gfx1200 | AMD 驱动 |

按模型启用后端，例如 `qwen-metal`、`voxcpm-cuda`、`omnivoice-vulkan` 或 `qwen-rocm`。普通 `Auto` 不会自动选择 ROCm 或 Vulkan。开启校准后，Vulkan 还需匹配已验收的本机记录。AMD 核显曾出现[驱动超时](docs/records/tts-core/portable-vulkan-windows-2027-01-01.md)，不能从独显结果推断核显兼容性。

[三平台实测](docs/records/tts-core/radeon-gfx1200-abba-2027-01-02.md) · [Radeon 后续优化](docs/records/tts-core/radeon-residual-2027-01-02.md) · [Vulkan 校准](docs/knowledge/decisions/candle-vulkan.md) · [ROCm 构建](docs/knowledge/decisions/candle-rocm.md)

## 其他接入方式

- **命令行**　[安装发行包](docs/cli.md#安装)后执行 `talechime chapter.txt`。在源码仓库中可用 `cargo run --locked --release -- chapter.txt`。
- **跨语言播放**　启动 `talechime --protocol`，通过 [JSON Lines v7](crates/talechime-protocol/README.md) 发送朗读计划、接收播放事件。该协议不传 PCM。
- **独立推理**　Rust 宿主需要隔离 GPU 依赖并接收音频时，使用 [`isolated` 客户端和独立引擎](docs/architecture.md#独立推理)。组件单独构建。

以上接口对应当前源码，发行包功能以版本说明为准。[文档索引](docs/README.md) · [开发指南](docs/development.md) · [Agent 技能](skills/) · [MIT 与第三方许可](docs/licenses.md)
