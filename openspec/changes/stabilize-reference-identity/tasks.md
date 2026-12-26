## 1. 固定参考
- [x] 1.1 校验 Qwen 参考身份及默认音色。
- [x] 1.2 验证预置与克隆分流和缓存失效。
- [x] 1.3 真实设备多段听感复核。

2026-12-26，Apple Silicon。CastGlean 宿主 Metal 三段试听中，VoxCPM 2B Q8 固定旁白未听到换人或样句混入，Qwen 1.7B CustomVoice Vivian 固定种子仍有语气波动。Qwen 0.6B Base 做了 CPU 合成验证，未覆盖所有克隆录音的跨段试听。
