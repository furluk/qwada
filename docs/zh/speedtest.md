# 速度测试

[English](../speedtest.md)

速度测试测量配置文件中的模型在你的机器上读取提示词和写出回复的速度，既测单个请求，也测多个并发请求。它通过服务器的 API 进行，
因此数字就是客户端看到的速度。

## 在网页界面中

打开[统计页面](running.md#统计页面)上的 **Speed test** 按钮。服务器需要以 `--config` 启动。

1. **Models：** 从运行中的配置选择一个或多个模型，并各自设定最长提示词。测试从 1K token 开始，每一步长度为上一步的四倍。
2. **Parallel requests：** 1 到 8 中的任意几个。每个数字单独测量，并使用同样多的槽位。
3. **Text：** 提示词的内容，见下文。
4. **What will run：** 针对每个模型和请求数说明 RAM 是否足够，以及全部测试大约需要多久。以前的测试会让这个时间更准确。

已加载的模型会为测试而退出，测试结束后以原有设置重新启动。正在运行的请求先完成。测试结束之前，新请求会收到 503。
在此期间，页面显示模型的加载、预热、每个槽位正在读取或写出的内容，以及所有槽位合计的速度。
**Stop** 保留已测得的结果，**Continue** 可在以后从该处继续。

结果保存在本机的 `~/.cache/qwada/speedtests`。每次测试都保存完整的配置及其文件名、QwAda 版本、GPU 及其功耗上限、驱动程序和
负载时的频率、CPU、RAM 以及测量值。在 Linux 上，只有 root 才能读取 RAM 的速度。页面以图表和表格显示结果，可比较两次测试，并可导出 CSV 和 JSON。

最佳设置取决于电脑。**Tuned for this PC?** 显示[配置调优工具](probe.md#调优服务配置)的命令，它把最快的设置写入一个新文件。用两个文件分别测试速度，
即可看到提升。

## 在终端中

请先停止服务器。

```sh
bin/qwada speedtest --config example_tuned_qwada_config.json --slots 1,4,8 --to 64K
bin/qwada speedtest --config example_tuned_qwada_config.json --model qwen4-35b-a3b=1M --text code,json --repeat 1
```

`--dry-run` 打印计划及其所需 RAM 后结束。Ctrl+C 停止测试，`--continue ID` 继续该测试。`--list` 列出本机的测试，`--show ID` 打印其中
一个。网页界面也会显示它们。`bin/qwada speedtest --help` 列出所有选项。

## RAM

测试可以使用空闲的 RAM，但为系统保留 4 GiB；也可以指定一个固定数量。在网页界面中，已加载模型占用的部分也算作空闲，因为它会先退出。
每个模型启动之前都会重新读取空闲 RAM。

只有在测试需要时才改动配置，计划会列出每一处改动。多个请求的长提示词需要更大的 `kv-ram-mib` 或 `max-context`。RAM 不足时，
先取消会话缓存，然后把 n-gram 表移到 SSD，这会让长提示词变慢。即便如此仍放不下的提示词会被略过，并注明所需数量。磁盘上的会话、
空闲睡眠和空闲卸载始终关闭。

在 Windows 上，**Free up** 把其他程序的内存移到页面文件。[腾出 RAM](running.md#腾出-ram)

## 文本

| 文本 | 提示词 | 要求 |
| --- | --- | --- |
| Prose | 维基百科条目 | 写一篇相关文章，然后再写一篇 |
| Code | Python 标准库的文件 | 写一个新模块，然后写单元测试 |
| JSON | 含标题、作者、标签和摘要的记录 | 写其他主题的新记录 |
| JSON, fixed pattern | 同样的记录 | 写每个值都遵循规则的对象 |
| Your own | 一个文本文件，最大 32 MiB | 写一篇相关文字 |

维基百科文本是 WikiText-2（Merity 等人，2016，CC BY-SA）。它不属于 QwAda：从 Hugging Face 下载之前（4.7 MB），页面和终端都会先询问。
文本决定有多少草稿 token 是正确的，因此代码和 JSON 往往写得更快。

## 数字

- **Tokens per request：** 每个单独请求的提示词和回复。散文的回复最多 512 个 token，其他文本最多 1,200 个。
- **Read：** 所有请求的提示词 token 总数，除以到最后一个请求的首个 token 的时间。
- **Write：** 所有后续消息的回复同时写出期间，每秒的 token 总数。对代码和 JSON 只计算答案，不计之前的思考。
- **Time from sending until：** 所有请求在同一时刻发出。**All first tokens** 和 **All replies done** 以最后一个请求为准。
- **Follow-up：** 同一会话中约 40 个 token 的第二条消息；它之前的提示词和回复不会重新读取。它的时间同样从发送时算起。

CSV 中的所有时间都以秒为单位。

每个提示词都从文本的另一处开始，因此引擎不认识其中任何一个。数字是三次测量的中位数，256K 为两次，1M 为一次。测量之前 GPU 预热
40 秒。达到模型最大上下文的提示词会略短一些，以便容纳回复。
