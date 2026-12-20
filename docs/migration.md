# 数据目录与历史格式退役

Talechime 只使用当前数据目录与格式，不再扫描、复制或转换旧 `novel-tts` 数据。旧目录及其中的文件保留原位，不会自动删除；旧程序的数据不能通过改名或复制配置转换成当前格式。

| 内容 | 默认位置 |
| --- | --- |
| 配置 | `~/.talechime/config.json` |
| 实际播放检查点 | `~/.talechime/checkpoints/` |
| 持久数据和音色库 | `~/.talechime/data/` |
| 引擎校准缓存 | `~/.talechime/cache/` |
| 固定 Hub 模型文件 | `~/.cache/huggingface/hub/` |

`--config`、`--checkpoint-dir`、`--model-dir` 可指定显式路径；引擎数据根须为绝对路径。当前音色库为 `~/.talechime/data/voices-v3/`。旧 `~/.talechime/resources/`、`~/.talechime/voices-v2/` 和 `~/.talechime/data/voices-v2/` 保留原位，不自动读取、迁移或删除。路径解析不创建文件，不支持的版本、损坏数据或不匹配的模型/音色身份明确报错，不覆盖为默认值。

旧音色需要用当前程序重新导入。模型文件只有符合当前固定资源清单的内容才能使用；模型准备继续校验大小与摘要，不将路径存在视为有效。旧格式配置和检查点不提供转换器，也不自动恢复历史播放位置。

JSON Lines 仍为 v7，宿主继续提交朗读计划。历史迁移的实现与验收结论见 Git 历史和 `docs/records/`，不代表当前程序能力。
