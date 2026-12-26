## Why
发布后的依赖图包含不同代的音频、文本和推理接口，直接换版本会破坏播放器和分词器。
## What Changes
- **BREAKING** 提升 Rust 基线，迁移到最新直接依赖，移除旧接口。
- 统一工作区依赖来源，隔离平台、推理与音频适配。
## Capabilities
### New Capabilities
- `native-dependencies`: 原生依赖和适配边界
### Modified Capabilities
## Impact
影响工作区 Cargo 清单、后端、播放器及嵌入宿主构建。
