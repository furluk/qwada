# Video

[简体中文](../zh/configuration/video.md)

Flash-Next and Qwen4-35B-A3B read videos wherever they read images: any [`--vision`](../running.md#vision---vision) mode, in user
messages and tool results. Mistral 5 Nano reads none. The models see the frames; they do not hear the sound.

**Needs** the `ffmpeg` and `ffprobe` commands on the server's PATH. `/v1/models` lists `video` among the input modalities when they
are there. They decode on the CPU, below the engine's priority, and never on a graphics card.

## In a request

```json
{"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}}
{"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "..."}}
```

The first form is for Chat Completions and Responses, the second for Messages (`url` and `path` sources work there too). A source is
a `data:` URL, an `http(s)` URL or a path, under the [rules for images](image-sources.md).

| Limit | |
|---|---|
| File | 512 MiB; none for a path named from the server's machine |
| Frame | 64 megapixels |
| Decoding | 300 s, two videos at a time |
| Containers | MP4/MOV, Matroska/WebM, AVI, MPEG, FLV, Ogg, ASF, GIF; no playlists |

## What the model sees

The rules of the publisher's video processor:

- **Frames:** two a second, spread evenly over the video, at least 4 and at most 768. Past 384 s they are further apart.
- **Pairs:** two neighbouring frames are encoded as one picture. The prompt gives the time between them (`<2.3 seconds>`) before each.
- **Size:** up to 768 tokens a pair and about 12,300 a video, times and markers not counted. More frames mean smaller ones.

| Video, 16:9 | Pairs | Frame | Tokens |
|---|---|---|---|
| 12 s | 12 | 1152 x 640 | 8,640 |
| 60 s | 60 | 608 x 320 | 11,400 |
| 384 s and longer | 384 | 224 x 128 | 10,752 |

Small text is lost in long videos: cut out the part in question, or send stills. The encoded video is cached like an image, so a
follow-up question neither decodes nor encodes it again.
