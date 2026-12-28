"""OpenAI's `video_read` tool (Responses API) with `execution: "client"`: the client holds the videos, the model asks for a
section of one, and the client answers with its frames.

The model sees two functions and calls them like any other; their calls leave as `video_metadata_call` and
`video_read_call` items. The frames a client returns reach the prompt as pictures, each after its time.
"""
from __future__ import annotations

import json
import math

from serve.engine.video import NO_AUDIO, check_modalities

READ, METADATA = "video_read", "video_metadata"
CALLS = {"video_read_call": READ, "video_metadata_call": METADATA}
OUTPUTS = ("video_read_call_output", "video_metadata_call_output")
SIDE = 768                                      # the longer side of a frame whose size the model leaves open
HOSTED = 'this server keeps no files: use execution "client" and a video_id, or send the video itself as a video_url part'

_VIDEO_ID = {"type": "string", "description": "the video's video_id, as given in the user's message"}
_PIXELS = {"type": "integer", "minimum": 1}
TOOLS = [
    {"name": METADATA, "description": "Returns a video's duration in seconds, its width and height in pixels and its frame "
                                      "rate. Call it alone, before the first video_read of a video.",
     "parameters": {"type": "object", "properties": {"video_id": _VIDEO_ID}, "required": ["video_id"]}},
    {"name": READ, "description": "Shows frames of a section of a video, each with its time in seconds. There is no sound. "
                                  "Wait for the result of video_metadata before you call it. A "
                                  "frame costs about width * height / 1000 tokens. Look over a long video at a low fps "
                                  "first, then read the section that matters at a higher fps, or crop it to see detail.",
     "parameters": {"type": "object", "properties": {
         "video_id": _VIDEO_ID,
         "start_seconds": {"type": "number", "minimum": 0},
         "end_seconds": {"type": "number", "minimum": 0, "description": "greater than start_seconds; not included itself"},
         "fps": {"type": "number", "description": "frames per second to show, such as 0.2, 1 or 4"},
         "width": {**_PIXELS, "description": f"width of the frames shown; by default the longer side has {SIDE}"},
         "height": {**_PIXELS, "description": "height of the frames shown"},
         "crop": {"type": "object", "description": "show only this rectangle, in pixels of the original video",
                  "properties": {"x": {"type": "integer", "minimum": 0}, "y": {"type": "integer", "minimum": 0},
                                 "width": _PIXELS, "height": _PIXELS}, "required": ["x", "y", "width", "height"]}},
         "required": ["video_id", "start_seconds", "end_seconds", "fps"]}},
]


def check_execution(item: dict) -> None:
    if item.get("execution") != "client":
        raise ValueError(HOSTED)


def video_id(item: dict) -> str:
    value = item.get("video_id")
    if not isinstance(value, str) or not 1 <= len(value.encode("utf-8", "replace")) <= 64:
        raise ValueError("a video needs a video_id of 1 to 64 bytes")
    return value


def reference_text(part: dict) -> str:
    """What an input_video_reference part says in the prompt."""
    check_execution(part)
    return f"[video with video_id {json.dumps(video_id(part), ensure_ascii=False)}: see it with {METADATA} and {READ}]\n"


def is_reference(part) -> bool:
    return isinstance(part, dict) and part.get("type") == "input_video_reference"


def has_reference(req: dict) -> bool:
    items = req.get("input")
    return isinstance(items, list) and any(
        isinstance(item, dict) and isinstance(item.get("content"), list) and any(map(is_reference, item["content"]))
        for item in items)


def arguments_of(item: dict) -> dict:
    """The function arguments behind a call item that the client sent back."""
    check_execution(item)
    args = {"video_id": video_id(item)}
    if item["type"] == "video_metadata_call":
        return args
    check_modalities(item.get("modalities"))
    frames = item.get("frames") if isinstance(item.get("frames"), dict) else {}
    size = frames.get("size") if isinstance(frames.get("size"), dict) else {}
    args.update(start_seconds=item.get("start_seconds"), end_seconds=item.get("end_seconds"), fps=frames.get("fps"),
                width=size.get("width"), height=size.get("height"), crop=frames.get("crop"))
    return {k: v for k, v in args.items() if v is not None}


def _time(seconds: float) -> str:
    text = f"{seconds:.2f}"
    return f"<{text[:-1] if text.endswith('0') else text} seconds>"


def output_parts(item: dict) -> str | list[dict]:
    """A result item as text, or as content parts: every frame after its time."""
    out = item.get("output")
    if isinstance(out, str):
        return out
    if not isinstance(out, dict):
        raise ValueError("output must be an object, or a string that says why there is none")
    if item["type"] == "video_metadata_call_output":
        return json.dumps(out, ensure_ascii=False)
    if out.get("audio") is not None:
        raise ValueError(NO_AUDIO)
    parts, last = [], -math.inf
    for frame in out.get("frames") or []:
        at, url = (frame.get("timestamp_seconds"), frame.get("image_url")) if isinstance(frame, dict) else (None, None)
        if isinstance(at, bool) or not isinstance(at, (int, float)) or not last < at < math.inf:
            raise ValueError("frames need a timestamp_seconds each, in increasing order")
        if not isinstance(url, str) or not url:
            raise ValueError("frames need an image_url each")
        last = at
        parts += [{"type": "text", "text": _time(at)}, {"type": "input_image", "image_url": url}]
    return parts or "no frames in this section"


def shapes(req: dict) -> dict[str, tuple[int, int]]:
    """The (width, height) of the videos whose metadata the client has sent."""
    calls, found = {}, {}
    for item in req["input"] if isinstance(req.get("input"), list) else []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "video_metadata_call":
            calls[str(item.get("call_id"))] = item.get("video_id")
        elif item.get("type") == "video_metadata_call_output" and isinstance(item.get("output"), dict):
            shape = item["output"].get("width"), item["output"].get("height")
            if all(isinstance(x, int) and x > 0 for x in shape):
                found[calls.get(str(item.get("call_id")))] = shape
    return found


def read_request(args: dict, known: dict[str, tuple[int, int]]) -> dict:
    """The fields of a video_read_call from the model's arguments. A size it leaves open is filled in once the video's is
    known, so that a client does not send frames larger than they need to be."""
    frames = {"fps": args.get("fps") or 2}
    crop = args.get("crop") if isinstance(args.get("crop"), dict) else None
    if crop:
        frames["crop"] = crop
    size = args.get("width"), args.get("height")
    if not all(size):
        size = (crop.get("width"), crop.get("height")) if crop else known.get(args.get("video_id"), (None, None))
        if all(size):
            scale = min(1.0, SIDE / max(size))
            size = tuple(max(1, round(x * scale)) for x in size)
    if all(size):
        frames["size"] = {"width": size[0], "height": size[1]}
    return {"video_id": args.get("video_id"), "start_seconds": args.get("start_seconds"),
            "end_seconds": args.get("end_seconds"), "modalities": ["frames"], "frames": frames}
