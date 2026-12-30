## Why
为短参考录音提供下载量小、速度快的本地逐字稿草案。
## What Changes
复用已固定的 SenseVoiceSmall INT8 资源，增加独立转写入口，保留原回读行为。
## Impact
涉及 SDK 和后端的特性边界及测试。命令行与 JSON Lines 不变。
