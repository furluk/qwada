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
| 文件 | 512 MiB；从服务器本机指定的路径没有限制 |
| 单帧 | 64 百万像素 |
| 解码 | 300 秒，同时两个视频 |
| 容器 | MP4/MOV、Matroska/WebM、AVI、MPEG、FLV、Ogg、ASF、GIF；不支持播放列表 |

## 模型看到什么

遵循发布者视频处理器的规则：

- **帧：**每秒两帧，均匀分布在整个视频中，最少 4 帧，最多 768 帧。超过 384 秒后帧间隔变大。
- **帧对：**相邻两帧编码为一张图。提示词在每对之前给出两帧之间的时间（`<2.3 seconds>`）。
- **尺寸：**每对最多 768 个 token，每个视频约 12,300 个，不含时间和标记。帧越多，每帧越小。

| 视频，16:9 | 帧对 | 帧尺寸 | Token |
|---|---|---|---|
| 12 秒 | 12 | 1152 x 640 | 8,640 |
| 60 秒 | 60 | 608 x 320 | 11,400 |
| 384 秒及以上 | 384 | 224 x 128 | 10,752 |

长视频中的小字会丢失：请截取相关片段，或发送静态图像。编码后的视频与图像一样会被缓存，后续提问不会再次解码或编码。
