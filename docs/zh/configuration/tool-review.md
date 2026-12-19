# 本地工具审核

[English](../../configuration/tool-review.md)

此实验性选项允许本地客户端通过 Anthropic Messages 请求工具安全审核。
当前加载的模型对每个符合条件的调用单独判断。这里使用 QwAda 自己的策略。
Anthropic 的[服务器审核](https://code.claude.com/docs/en/auto-mode-classifier-billing#sessions-without-the-servers-checks)不支持非 Claude 模型。

## 试用

在可信的本地项目中试用，客户端和服务器应在同一台机器上。
启动服务器时添加 `--local-tool-review`，或在[配置](index.md)中已有的
`server` 对象内设置 `"local-tool-review": true`。默认关闭。启动新的 Auto 模式会话，
在调用工具前后检查 `/status` 的 Auto mode server 一行。被阻止的调用应显示 QwAda 给出的原因。
删除该选项或设置并重启即可关闭审核。

## 策略与限制

- 客户端须发送一个 `dangerous_tool_use` 保护项，分类上下文版本为 1，并带有
  2026 年 9 月 3 日或 10 月 15 日的对应 beta 标头。最后一个流式增量或完整消息
  通过 `safeguard_results` 按原始工具 ID 返回结果。没有识别到该组合时，响应保持原样。
  其他 API 格式不请求审核。
- 可审核的操作包括读取部分本地源码和文档、单处编辑、新建文件，以及完全匹配的
  Bash 或 PowerShell 命令，如 `pwd`、`Get-Location`、`dotnet build` 和 `dotnet test`。
  详见[策略列表](../../../serve/api/safeguards.py)。复合命令、受保护路径、不支持的工具及主工作区之外的调用均被标记。
  对匹配询问或拒绝规则的工具类别及自定义硬性或软性拒绝规则采取保守处理。被标记的操作可能直接遭拒。
- 每个符合条件的调用单独生成一次判断，关闭工具和思考。审核输入为最近一条不含工具结果的用户文本、
  工作目录和拟用参数。审核不会检查文件内容、构建脚本或全部历史。构建和测试可以运行项目代码。
  同一个模型可能重复原来的错误。不可信任务应保留手动审核。
- 每次最多八个调用，任务和序列化输入分别最多 16,000 字符，共用 20 秒取消期限。
  缺少上下文、审核输出无效或超时时不会给出通过判断。审核与普通请求共用推理队列和会话缓存。
  原始回答报告的令牌用量不含内部审核。
