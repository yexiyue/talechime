## Why
宿主已规划的自然句会被引擎二次切开，造成语气重置。

## What Changes
增加显式单元合成入口，独立于普通文本合成和播放。

## Capabilities
### New Capabilities
- planned-synthesis: 已规划文本单元的合成

## Impact
Rust SDK、核心会话和支持整段生成的后端，协议不变。
