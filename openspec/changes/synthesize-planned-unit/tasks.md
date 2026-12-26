## 1. SDK
- [x] 1.1 增加单元入口和三种后端校验，覆盖回归测试

2026-12-26，核心库 70 项及 fixed_reference_synthesis 8 项通过。CastGlean Apple Silicon Metal 实机覆盖 Qwen3 1.7B CustomVoice、VoxCPM 2B Q8 和 Nano Candle，均完成三段长文。普通播放保留原生分段。未覆盖 CUDA 和全部克隆音色。
- [x] 1.2 覆盖其余五种后端的单元与参考身份

2026-12-26，五后端组合测试通过 125 项。IndexTTS、CosyVoice3、OmniVoice 底层库分别通过 118、43、43 项。CastGlean 使用 Metal 和 94 字双单元样本实测 Kokoro、IndexTTS、CosyVoice3，后两者显式使用同一合成参考。MOSS Realtime 和 OmniVoice 缓存缺权重，未实测音色和音频。
