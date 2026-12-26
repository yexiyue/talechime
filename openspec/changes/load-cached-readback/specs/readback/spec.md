## ADDED Requirements

### Requirement: 只读加载回读模型组
SDK SHALL 提供不触发下载的已缓存模型组加载入口，以 SenseVoice 快速初筛，Qwen3-ASR 复核差异。
#### Scenario: 本地不可用
- **WHEN** 任一固定清单校验或模型加载失败
- **THEN** 返回错误，不下载或改动缓存

#### Scenario: 仅替换字
- **WHEN** 宿主启用只复核增删的快速路径且初筛只有替换字
- **THEN** 直接标疑，不作为通过或漏读，默认完整复核路径不变
