## ADDED Requirements

### Requirement: 离线轻量转写
SDK SHALL 支持用独立的 SenseVoiceTranscriber 会话读取固定的 SenseVoiceSmall INT8 清单，在本机对单声道 16 kHz 音频执行自动语种识别与文本归一化，不影响既有回读。

#### Scenario: 无缓存时输入静音
- **WHEN** 输入全静音
- **THEN** 返回空文本且不下载资源

#### Scenario: 转写短句
- **WHEN** 缓存完整且输入有效语音
- **THEN** 返回去除控制标记的转写，保留模型标点
