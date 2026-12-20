# 本地工具审核

[English](../../configuration/tool-review.md)

QwAda 可通过 PermiVox 审核 Anthropic Messages 中 Claude Code 的工具调用。
审核器使用当前加载的模型，共享推理队列和缓存。内部审核不计入原始响应报告的令牌用量。
此实验性集成默认关闭。

## 设置

请在可信项目中使用，客户端和服务器应在同一台机器上。
在运行 QwAda 的 Python 环境中安装本地 PermiVox 项目。若两个项目位于同一父目录，
请在 QwAda 项目根目录下运行以下命令。

```sh
python -m pip install -e ../PermiVox
```

启用 `--local-tool-review`，或在[配置](index.md)的 `server` 对象中设置
`"local-tool-review": true`。启用后，服务器启动时必须能加载 PermiVox。
修改设置或更新库后请重启服务器。启动新的 Auto 模式会话，在调用工具前后检查
`/status` 中的 Auto mode server 一行。

## 行为

[适配器](../../../serve/api/safeguards.py)将原始工具参数提交给 PermiVox，
在最后一个流式增量或完整响应中返回 `safeguard_results`。为识别拒绝历史，
适配器保留 `QwAda local review` 前缀。审核需要支持的 beta 标头和分类器上下文。
其他请求的行为不变。

有关支持的操作、本地文件访问、批准规则和限制，请参阅 PermiVox 项目中的
`docs/zh/policy.md`。构建、测试和 Git 钩子可能执行项目代码。对不可信项目请使用人工批准。

安装可选软件包后运行适配器测试。

```sh
python -m unittest serve.tests.test_safeguards
```
