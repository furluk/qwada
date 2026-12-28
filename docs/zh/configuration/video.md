# 视频

[English](../../configuration/video.md)

Flash-Next 和 Qwen4-35B-A3B 在能读取图像的地方都能读取视频：任意 [`--vision`](../running.md#视觉--vision) 模式，用户消息和工具结果均可。
Mistral 5 Nano 不读取视频。模型只看画面，听不到声音。

**需要**服务器的 PATH 中有 `ffmpeg` 和 `ffprobe` 命令。两者都在时，`/v1/models` 的输入模态会列出 `video`。它们在 CPU 上解码，
优先级低于引擎，从不使用显卡。

## 在请求中

```json
{"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}}
{"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "..."}}
```

第一种形式用于 Chat Completions 和 Responses，第二种用于 Messages（也可使用 `url` 和 `path` 来源）。来源是 `data:` URL、
`http(s)` URL 或路径，遵循[图像的规则](image-sources.md)。

| 限制 | |
|---|---|
| 服务器本机的路径 | 任意大小；就地读取 |
| URL，或其他机器指定的 `--image-dir` 路径 | `--video-max-mib`（默认 8192），10 分钟内读完 |
| `data:` URL | 约 190 MiB：请求体上限 [`max-payload-mib`](index.md#服务器) 减去 base64 占用的四分之一 |
| 单帧 | 64 百万像素 |
| 解码 | 10 分钟，同时两个视频 |
| 容器 | MP4/MOV、Matroska/WebM、AVI、MPEG、FLV、Ogg、ASF、GIF；不支持播放列表 |

URL 的视频在解码期间保存到临时文件夹，随后删除；该磁盘始终保留 2 GiB 空闲空间。后续提问会再次询问网站，如果 `ETag`（或日期和大小）
相同，就不再下载。两者都没有时，每次都会重新下载。

## 视频的一部分

与 `type` 并列的设置，所有 API 通用，名称与 OpenAI 的 `video_read_call` 相同。全部可选：

```json
{"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"},
 "start_seconds": 60, "end_seconds": 75, "modalities": ["frames"],
 "frames": {"fps": 4, "size": {"width": 768, "height": 432}, "crop": {"x": 0, "y": 0, "width": 960, "height": 540}}}
```

| 设置 | |
|---|---|
| `start_seconds`、`end_seconds` | 要看的片段，不含结束时刻本身。提示词中的时间仍是整个视频的时间。 |
| `frames.fps` | 每秒帧数，最多为视频自身的帧率；默认 2。 |
| `frames.crop` | 按显示方向的画面中的矩形，以视频像素计，在缩放之前裁出。 |
| `frames.size` | 一帧的尺寸，取整到 32 的倍数；如果会超过每对 768 个 token 或 `--video-max-tokens`，则更小。 |
| `modalities` | 只能是 `["frames"]`。`audio` 以 400 拒绝：模型听不到声音。 |

短片段得到一整分钟的 token，因此它的帧比完整视频中的更大：需要看清小字或确定准确时间时，请针对片段提问。查看 URL 视频的另一个片段会重新下载该视频。

## 由模型挑选片段：`video_read`

`/v1/responses` 接受 OpenAI 的 [`video_read`](https://developers.openai.com/api/docs/guides/tools-video-understanding) 工具，需设
`"execution": "client"`。视频留在客户端，只发送一个引用：

```json
{"tools": [{"type": "video_read", "execution": "client"}],
 "input": [{"role": "user", "content": [
   {"type": "input_video_reference", "execution": "client", "video_id": "checkout"},
   {"type": "input_text", "text": "When does the sign change?"}]}]}
```

模型以 `video_metadata_call` 或 `video_read_call` 回应。客户端附上对应的 `..._output` 条目，把整个对话发回，直到模型以文本作答。
它需要 `--vision`，但不需要 ffmpeg，并且适用于所有能读取图片的模型，包括 Mistral 5 Nano：帧以图片形式到达模型，每张图片前是它的时间。

**模型如何知道这个工具。**只能从请求中得知；服务器从不主动提供它。服务器把它写进提示词的两处：

- 在工具列表中，作为两个函数：`video_metadata`（时长、尺寸、帧率）和 `video_read`（片段、`fps`、尺寸、裁剪）。它们的描述告诉模型先获取
  元数据，用较低的 `fps` 浏览长视频，再以更高的 `fps` 或裁剪后的画面读取关键部分。描述文本在 `serve/api/video_read.py` 中。
- 在消息中，替换引用的位置：`[video with video_id "checkout": see it with video_metadata and video_read]`。

模型像调用其他函数一样调用它们，服务器把调用转换成 OpenAI 的条目。[`grammar`](index.md#服务器)（默认开启）保证字段和类型正确。
您自己的要求（例如要看得多仔细）写在消息里。

- 有引用但没有该工具的请求以 400 拒绝。
- 以 `video_url` 发送的视频不会带来该工具：模型只看到请求所选的帧，不能要求更多。
- `"execution": "server"` 以 400 拒绝：本服务器不保存文件。
- 模型从不请求 `audio`。包含音频的调用和结果以 400 拒绝。
- `compression` 会被接受但忽略；模型发出的调用中为 `null`。
- 如果模型没有指定尺寸，且视频的元数据尚未发送，则没有 `frames.size`。

## 模型看到什么

遵循发布者视频处理器的规则，但超过一分钟的视频会得到更多 token：

- **帧：**每秒两帧，均匀分布在整个视频中，最少 4 帧，最多 768 帧（上限高于 78,000 个 token 时更多）。
- **帧对：**相邻两帧编码为一张图。提示词在每对之前给出两帧之间的时间（`<2.3 seconds>`）。
- **尺寸：**每对最多 768 个 token。视频每分钟得到发布者规定的 12,288 个 token，至少按一分钟计，最多到 `--video-max-tokens`
  （默认 64,000）；更高的 `fps` 按更长的视频计算。时间和标记另计，每对约 10 个 token。
- **超过上限**（略多于 5 分钟）后，帧会变小；超过 384 秒后，帧间隔也会变大。

| 视频，16:9 | 帧对 | 帧尺寸 | Token |
|---|---|---|---|
| 12 秒 | 12 | 1152 x 640 | 8,640 |
| 60 秒 | 60 | 608 x 320 | 11,400 |
| 5 分钟 | 300 | 608 x 320 | 57,000 |
| 10 分钟 | 384 | 544 x 288 | 58,752 |

一个视频最多占用上下文的四分之三。使用 `--vision cpu` 时编码器较慢，默认上限为 12,288。

提高上限可以更细致地读取长视频，但首次回答更慢，会话占用更多 VRAM。最先丢失的是小字：请截取相关片段，或发送静态图像。
编码后的视频与图像一样会被缓存，后续提问不会再次解码或编码。
