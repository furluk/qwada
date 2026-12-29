# 设置向导

[English](../setup.md)

`qwada setup` 会写出适合你这台机器的配置文件。它显示各项设置占用多少 RAM 和 VRAM，下载模型，还可以针对你的硬件调优引擎。
使用前需要[构建好的引擎](installation.md)和 [Python 依赖](../../README.zh-CN.md#安装-python-依赖)。

```sh
bin/qwada setup
```

浏览器会打开一个页面。它只在本机运行，在终端中按 Ctrl+C 即可结束。

1. **模型：**选择一个或多个。服务器同一时间只加载一个。
2. **槽位与 token：**同时运行多少个请求，每个请求最长能容纳多长的会话（Flash-Next 最多 256K token，其他模型最多 1M），以及一张图像最多占用多少 token。
3. **占用：**模型加载后按用途列出的 RAM 和 VRAM。放不下的设置会被标出，并注明还差多少。
4. **完成：**写入文件，下载缺少的内容，并显示启动服务的命令。

保持 **Automatic** 的设置取决于空闲 RAM。如果 RAM 能同时容纳 n-gram 表和 8 GiB 的会话缓存，并且还余下 4 GiB，
表就放在 RAM 中；否则表留在 SSD 上，会话缓存从剩余部分中最多取 8 GiB。
**Advanced** 中有会话缓存、空闲睡眠、端口、地址和主机名。

## 已有的文件

用 **Browse** 选择已有的配置文件，或输入它的路径，即可修改它。页面上没有显示的设置保持不变，旧文件以 `.bak` 保存在新文件旁边。默认文件是 QwAda 文件夹中的 `qwada_local.json`。

## 下载

| 模型 | 下载 | 之后 |
| --- | --- | --- |
| Qwen3.8-Flash-Next | 91 GiB | 可直接使用 |
| Qwen4-35B-A3B | 33 GiB，DFlash2 草稿模型另需 0.7 GiB | 构建 32 GiB 的模型包 |
| Mistral 5 Nano | 55 GiB | 可直接使用 |

中断的下载会从停下的地方继续。除非选择其他文件夹，否则文件放在 `models/`。

## 调优

**Tune for this machine** 对每个 Qwen 模型运行[配置调优工具](probe.md#调优服务配置)，并把选出的值写入文件。每个模型约需 10 分钟，
期间需要独占 GPU。Mistral 5 Nano 没有调优命令，会被跳过。

## Windows 上的独占 CUDA

当另一个程序在已满的显卡上分配内存时，Windows 会把引擎的一部分内存从显卡移到系统 RAM。这些内存会留在那里，在引擎重启之前回复会慢很多。
**Exclusive CUDA** 让引擎运行期间启动的 CUDA 程序看不到这张卡，因此它们不会造成这种情况。游戏、浏览器、WSL2 和容器仍能看到这张卡。
请关闭它们，或把显示器接到另一张显卡上。[工作方式和撤销方法](running.md#gpu-上的其他程序--exclusive-cuda)

## 在终端中使用

在命令行上给出任意设置后，向导不打开页面，直接在终端中运行：

```sh
bin/qwada setup --model qwen4-35b-a3b --slots 2 --context 262144 --download --tune
bin/qwada setup --config example_tuned_qwada_config.json --idle-sleep 600 --dry-run
```

`--dry-run` 只打印计划和配置，不做任何更改。`bin/qwada setup --help` 列出全部选项。

要在服务器运行时更改设置，请使用它的[网页界面](running.md#网页界面中的设置)。
