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
| Path from the server's machine | any size; read where it lies |
| URL, or `--image-dir` path from another machine | `--video-max-mib` (default 8192), read within 10 min |
| `data:` URL | about 190 MiB: the request body's limit, [`max-payload-mib`](index.md#server), less a quarter for base64 |
| Frame | 64 megapixels |
| Decoding | 10 min, two videos at a time |
| Containers | MP4/MOV, Matroska/WebM, AVI, MPEG, FLV, Ogg, ASF, GIF; no playlists |

A URL's video is saved to the temporary folder while it is decoded, then deleted; 2 GiB of that disk stay free. A follow-up asks the
site again and downloads nothing if the `ETag` (or date and size) is the same. Without either, it is downloaded each time.

## A part of a video

Settings beside `type`, in every API, named as in OpenAI's `video_read_call`. All are optional:

```json
{"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"},
 "start_seconds": 60, "end_seconds": 75, "modalities": ["frames"],
 "frames": {"fps": 4, "size": {"width": 768, "height": 432}, "crop": {"x": 0, "y": 0, "width": 960, "height": 540}}}
```

| Setting | |
|---|---|
| `start_seconds`, `end_seconds` | The section, without the end itself. Times in the prompt stay those of the whole video. |
| `frames.fps` | Frames a second, at most the video's own; default 2. |
| `frames.crop` | A rectangle of the frame as shown, in the video's pixels, cut out before scaling. |
| `frames.size` | Size of a frame, rounded to multiples of 32; smaller if it would pass 768 tokens a pair or `--video-max-tokens`. |
| `modalities` | Only `["frames"]`. `audio` is refused with a 400: the models do not hear. |

A short section gets the tokens of a whole minute, so its frames are larger than in the full video: ask about a section when small
text or an exact time matters. Another section of a URL's video
downloads the video again.

## The model picks the parts: `video_read`

`/v1/responses` takes OpenAI's [`video_read`](https://developers.openai.com/api/docs/guides/tools-video-understanding) tool with
`"execution": "client"`. The client keeps the video and sends only a reference:

```json
{"tools": [{"type": "video_read", "execution": "client"}],
 "input": [{"role": "user", "content": [
   {"type": "input_video_reference", "execution": "client", "video_id": "checkout"},
   {"type": "input_text", "text": "When does the sign change?"}]}]}
```

The model answers with a `video_metadata_call` or `video_read_call`. The client sends the whole conversation back with the matching
`..._output` item, until the model answers in text. It needs `--vision` but no ffmpeg, and works on every model that reads images,
Mistral 5 Nano included: the frames reach the model as images, each after its time.

**How the model knows.** Only from the request; the tool is never offered by itself. The server writes it into the prompt twice:

- In the tool list, as two functions: `video_metadata` (duration, size, frame rate) and `video_read` (section, `fps`, size, crop). Their
  descriptions tell the model to get the metadata first, to skim a long video at a low `fps`, then to read the part that matters at a
  higher one or cropped. The texts are in `serve/api/video_read.py`.
- In the message, in place of the reference: `[video with video_id "checkout": see it with video_metadata and video_read]`.

The model calls them like any other function, and the server turns the calls into OpenAI's items. [`grammar`](index.md#server) (on by
default) holds them to the right fields and types. Instructions of your own, such as how closely to look, go into the message.

- A reference without the tool is refused with a 400.
- A video sent as `video_url` does not bring the tool: the model sees the frames the request chose and cannot ask for more.
- `"execution": "server"` is refused with a 400: this server keeps no files.
- The model never asks for `audio`. Calls and results that contain it are refused with a 400.
- `compression` is accepted and ignored; calls carry `null`.
- `frames.size` is missing when the model named none and the video's metadata was not sent.

## What the model sees

The rules of the publisher's video processor, except that a video over a minute gets more tokens:

- **Frames:** two a second, spread evenly over the video, at least 4 and at most 768 (more with a limit above 78,000 tokens).
- **Pairs:** two neighbouring frames are encoded as one picture. The prompt gives the time between them (`<2.3 seconds>`) before each.
- **Size:** up to 768 tokens a pair. A video gets the publisher's 12,288 tokens for each minute, one minute at least, up to
  `--video-max-tokens` (default 64,000); a higher `fps` counts like a longer video. Times and markers, about 10 tokens a pair, come on top.
- **Past the limit** (a little over 5 minutes) frames get smaller, and past 384 s they are also further apart.

| Video, 16:9 | Pairs | Frame | Tokens |
|---|---|---|---|
| 12 s | 12 | 1152 x 640 | 8,640 |
| 60 s | 60 | 608 x 320 | 11,400 |
| 5 min | 300 | 608 x 320 | 57,000 |
| 10 min | 384 | 544 x 288 | 58,752 |

A video never takes more than three quarters of the context. With `--vision cpu` the default limit is 12,288, as the encoder is slow there.

A higher limit reads long videos in more detail; the first answer takes longer, and the conversation takes more VRAM. Small text is
lost first: cut out the part in question, or send stills. The encoded video is cached like an image, so a follow-up question
neither decodes nor encodes it again.
