# 本地工具审核

[English](../../configuration/tool-review.md)

QwAda 可通过 PermiVox 审核 Anthropic Messages 中 Claude Code 的工具调用。
审核器使用当前加载的模型，共享推理队列和缓存。内部审核不计入原始响应报告的令牌用量。
此实验性集成默认关闭。

PermiVox 尚未公开发布，因此目前只有其开发者能使用此功能。待其可供获取时，本页会说明获取方式。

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

## 桌面控制面板

将以下字段合并到现有服务器配置中并重启 QwAda。

```json
{
  "server": {
    "local-tool-review": true,
    "permivox-backend": "embedded",
    "permivox-dashboard": true
  }
}
```

`embedded` 忽略 `PERMIVOX_EMBEDDED` 和 `PERMIVOX_URL`。审核器和控制面板共用
PermiVox 数据目录（如已设置，则使用 `PERMIVOX_DATA`）。QwAda 启动或复用本地控制面板。
退出 QwAda 后，控制面板继续运行。使用 `--no-permivox-dashboard` 跳过启动，
或使用 `permivox stop-dashboard` 停止现有桌面实例。

本地 QwAda 网页界面每 2 秒检查一次待处理数量。页面顶部的 **PermiVox** 和
**Settings** 中的 **Open the dashboard** 会在新窗口中打开[建议](http://127.0.0.1:8765/#suggestions)。
两者仅在控制面板已启用时显示，前者还要求它正在运行。在使用默认数据目录的 Windows 上，
请在私有 PowerShell 会话中复制管理员密钥并粘贴到控制面板。

```powershell
Get-Content -Raw "$env:LOCALAPPDATA\PermiVox\admin.key" | Set-Clipboard
```

在 **Settings** 中调整执行模式、学习、Windows 通知和每日摘要（默认当地时间 09:00）。
这些更改无需重启即可生效。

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
