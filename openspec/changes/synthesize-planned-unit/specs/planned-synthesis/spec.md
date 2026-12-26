## ADDED Requirements

### Requirement: 已规划单元
引擎 MUST 校验单元预算，支持的后端每次尝试只接收一个完整单元，保留验证、取消和流结束检查。
#### Scenario: 合法单元
- **WHEN** 显式提交支持的已规划单元
- **THEN** 避开普通分段，传递同一声音、文本和参数
#### Scenario: 不可接受的单元
- **WHEN** 后端不支持或预算超限
- **THEN** 返回错误，不切分或交付部分结果作为成功

#### Scenario: 其他引擎的内部预算
- **WHEN** 提交 Kokoro、MOSS Realtime、OmniVoice、IndexTTS 或 CosyVoice3 已规划单元
- **THEN** 保持规范化和模型硬限制，禁止再次分段，无法完整接收时明确报错，不能静默截断

#### Scenario: 克隆身份
- **WHEN** 没有显式克隆音色或同 ID 参考录音发生替换
- **THEN** 克隆专用模型不得采用音色库首条作为默认参考，OmniVoice 不得沿用旧录音提示
