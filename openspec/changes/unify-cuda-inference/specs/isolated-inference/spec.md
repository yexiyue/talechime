# 独立推理

## Purpose

向需要在独立进程中运行本地语音模型的宿主提供设备探测与有界音频合成能力，允许调用方在同一套引擎接口上应用自己的音色策略。

## ADDED Requirements

### Requirement: 按模型报告与加载设备

引擎 MUST 从注册表查询每个模型的实际可用设备，显式选择 CUDA 时禁止静默降级。

#### Scenario: 模型设备受限

- **WHEN** 已编译模型在指定设备不可用
- **THEN** 探测不声明该组合可用，指定加载失败，其他模型仍可探测

### Requirement: 有界推理会话

引擎 MUST 拒绝错误版本、乱序与超长帧，并按当前会话的模型输出有界原始音频。

#### Scenario: 交付不同采样率

- **WHEN** 已加载模型输出合法 24 kHz 或 48 kHz 音频
- **THEN** 调用方能以原采样率获取对应请求的音频，错误请求不能消费其他响应

#### Scenario: 终止会话

- **WHEN** 调用方关闭会话
- **THEN** 释放引擎，后续请求不再使用同一会话

### Requirement: IndexTTS CUDA 卷积自检

编入 indextts-cuda-cudnn 时，IndexTTS MUST 在声明 CUDA 可用前验证真实卷积可执行，不依赖模型权重。

#### Scenario: cuDNN 组件不可用

- **WHEN** CUDA 设备可打开但 cuDNN 卷积报错或返回错误结果
- **THEN** IndexTTS 不声明 CUDA 就绪，CPU 仍可用

### Requirement: 独立交付推理程序

TaleChime MUST 自行构建可执行程序，定义版本化的设备探测、模型加载、参考安装、合成和关闭命令，不依赖调用方的业务类型或渲染回调。普通 CUDA 与可选 cuDNN 独立交付。

#### Scenario: 参考音频传递

- **WHEN** 宿主选定一份参考音频
- **THEN** 引擎只安装私有暂存区内摘要一致的候选，不从可变工程标识重新查找，不在协议帧中携带音频

#### Scenario: 独立升级

- **WHEN** 引擎和调用端的协议版本不匹配
- **THEN** 拒绝使用该会话，不协商旧协议，不降级至其他设备

#### Scenario: 资源身份与会话隔离

- **WHEN** 宿主加载模型并请求合成
- **THEN** 加载前比对资源和文本处理修订，进程只使用原生音色或本会话已验证安装的音色，不接收宿主音色库路径

#### Scenario: CLI 发行隔离

- **WHEN** 使用 cargo-dist 生成常规 CLI 交付计划
- **THEN** 可执行文件仅包含 talechime，GPU 进程由独立的非发布 crate 和专用工作流交付
