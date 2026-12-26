## ADDED Requirements

### Requirement: 固定参考身份

系统 MUST 只用已选参考的录音与逐字稿建立 Qwen Base 完整提示，不隐式选择私人参考。宿主 MAY 为无参考默认旁白使用固定公开样句单独生成一次参考，禁止使用书中片段或覆盖显式音色。

#### Scenario: 同 ID 参考改变
- **WHEN** 同一模型同一音色的录音或转写改变
- **THEN** 内存及磁盘旧提示均不得复用

#### Scenario: 预置与自然生成
- **WHEN** 调用 Qwen CustomVoice 或底层 VoxCPM narrator
- **THEN** 保留指定 speaker 或原生自然生成，禁止自动查找个人参考
