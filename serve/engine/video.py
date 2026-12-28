"""A request's videos: which frames the model sees, at what size, and their pixels, cut out by the `ffmpeg` command.

The rules are the model publisher's (Qwen3VLVideoProcessor): two frames a second, evenly spread over the video, encoded
in pairs; each pair is announced in the prompt by the time between its two frames. The publisher's token budget is for a
whole video; here a longer one gets it for every minute, up to a limit, so that its frames stay as sharp. ffmpeg decodes on the CPU: a decoder on
the engine's card would take VRAM the engine has already planned for.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path

from serve.engine import lifeline

VIDEO_READ_S = 600.0                            # probing and decoding one video, together
VIDEO_MAX_PIXELS = 64 << 20                     # one source frame
FPS, MIN_FRAMES, MAX_FRAMES = 2, 4, 768
CELL = 32                                       # pixels a side of one merged token
MIN_PIXELS = 4096                               # of a whole video
TOKENS, TOKENS_S = 12288, 60.0                  # the publisher's budget, and the seconds of video it is given for
MAX_TOKENS = 64000                              # --video-max-tokens
FRAME_PIXELS = 768 * CELL * CELL
MAGIC = 0x31465651                              # 'QVF1': the engine's file of frames (vision::read_canvas)
HEADER = struct.Struct("<4i")                   # MAGIC, pairs, width, height
NEEDS_FFMPEG = "video input needs the ffmpeg and ffprobe commands on the server's PATH"
UNREADABLE = "the video could not be read"
NO_AUDIO = 'this model does not hear a video: leave "audio" out of modalities'
# containers that hold their own streams: a playlist or a script could name other files and URLs
SEEKABLE = ("mov", "matroska", "avi")           # those in which ffmpeg finds a time without reading from the start
CONTAINERS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,flv,ogg,asf,gif"
THREADS = min(16, os.cpu_count() or 1)
_decodes = threading.Semaphore(2)               # videos decoded at a time: it is CPU work beside a running engine


def available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@dataclass(frozen=True)
class Section:
    """What a request asks of a video: from `start` up to `end` seconds, `fps` frames a second, the rectangle `crop` (x, y,
    width, height) of a frame as shown, scaled to `size` (width, height). None: the whole, or this module's choice."""
    start: float = 0.0
    end: float | None = None
    fps: float | None = None
    size: tuple[int, int] | None = None
    crop: tuple[int, int, int, int] | None = None

    def key(self) -> str:
        """Tells the section's embeddings from those of the same video's others; "" for the whole."""
        return "" if self == WHOLE else "-" + hashlib.sha256(repr(self).encode()).hexdigest()[:16]

    def frames(self, total: int, fps: float) -> tuple[int, int]:
        """The first of the source's frames in the section, and their number."""
        def at(seconds: float) -> int:                  # the first frame not before it; times are not exact in binary
            return math.ceil(seconds * fps - 1e-6)

        first = at(self.start)
        if first >= total:
            raise ValueError(f"start_seconds is {self.start:g}, but the video is {total / fps:.1f} s long")
        return first, max(1, min(total, total if self.end is None else at(self.end)) - first)

    def shape(self, width: int, height: int) -> tuple[int, int]:
        """The (width, height) asked for, of a source frame of width x height."""
        if self.crop is not None:
            x, y, w, h = self.crop
            if x + w > width or y + h > height:
                raise ValueError(f"frames.crop reaches past the video's frame of {width}x{height} pixels")
            width, height = w, h
        return self.size or (width, height)


WHOLE = Section()


def section_of(part: dict) -> Section:
    """The settings of a video part, under the names of OpenAI's video_read_call. ValueError names a bad one."""
    def number(value, name: str, least: float, above: bool = False) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                or value < least or (above and value == least):
            raise ValueError(f"{name} must be a number {'above' if above else 'of at least'} {least:g}")
        return float(value)

    def box(value, name: str, fields: dict[str, int]) -> tuple | None:
        if value is None:
            return None
        if not isinstance(value, dict) or set(value) != set(fields) or any(
                isinstance(value[f], bool) or not isinstance(value[f], int) or not least <= value[f] <= 1 << 16
                for f, least in fields.items()):
            raise ValueError(f"{name} must hold {', '.join(fields)} as whole numbers of pixels")
        return tuple(value[f] for f in fields)

    check_modalities(part.get("modalities"))
    start = number(part["start_seconds"], "start_seconds", 0) if part.get("start_seconds") is not None else 0.0
    end = part.get("end_seconds")
    if end is not None and number(end, "end_seconds", 0) <= start:
        raise ValueError("end_seconds must be greater than start_seconds")
    frames = part.get("frames")
    if frames is None:
        frames = {}
    if not isinstance(frames, dict) or set(frames) - {"fps", "size", "crop"}:
        raise ValueError("frames takes fps, size and crop")
    fps = frames.get("fps")
    return Section(start, None if end is None else float(end), None if fps is None else number(fps, "frames.fps", 0, True),
                   box(frames.get("size"), "frames.size", {"width": 1, "height": 1}),
                   box(frames.get("crop"), "frames.crop", {"x": 0, "y": 0, "width": 1, "height": 1}))


def check_modalities(value) -> None:
    if value is None:
        return
    if isinstance(value, list) and "audio" in value:
        raise ValueError(NO_AUDIO)
    if value != ["frames"]:
        raise ValueError('modalities must be ["frames"]')


def token_budget(seconds: float, limit: int = MAX_TOKENS) -> int:
    return min(limit, int(TOKENS * max(1.0, seconds / TOKENS_S)))


def frame_indices(total: int, fps: float, tokens: int = TOKENS, wanted: float | None = None) -> list[int]:
    """The frames of a video of `total` frames that the model sees (numpy's linspace, rounded half to even), `wanted` a
    second. A budget past the publisher's allows more frames than its maximum once each has the size of a one-minute
    video's."""
    most = max(MAX_FRAMES, int(tokens / TOKENS * TOKENS_S * FPS))
    count = max(1, int(total / fps * wanted + 1e-6)) if wanted else max(MIN_FRAMES, int(total / fps * FPS))
    count = min(count, most, total)
    if count < 2:
        return [0] * count
    step = (total - 1) / (count - 1)
    return [round(i * step) for i in range(count - 1)] + [total - 1]


def pair_times(indices: list[int], fps: float) -> list[float]:
    """The time each pair of frames is announced with; an odd last frame pairs with itself."""
    times = [i / fps for i in indices + indices[-1:] * (len(indices) % 2)]
    return [(a + b) / 2 for a, b in zip(times[::2], times[1::2])]


def frame_size(count: int, width: int, height: int, frame_pixels: int = FRAME_PIXELS,
               tokens: int = TOKENS) -> tuple[int, int]:
    """The (width, height) at which the model sees each of `count` frames; two of them share a token."""
    if height < CELL or width < CELL:
        scale = max(CELL / height, CELL / width)
        height, width = int(height * scale), int(width * scale)
    if max(height, width) / min(height, width) > 200:
        raise ValueError("the video's frames are more than 200 times as long as they are wide")
    most = max(min(frame_pixels, 2 * tokens * CELL * CELL // count), int(MIN_PIXELS * 1.05)) * count
    frames = math.ceil(count / 2) * 2
    h, w = round(height / CELL) * CELL, round(width / CELL) * CELL
    if frames * h * w > most:
        beta = math.sqrt(frames * height * width / most)
        h = max(CELL, math.floor(height / beta / CELL) * CELL)
        w = max(CELL, math.floor(width / beta / CELL) * CELL)
    elif frames * h * w < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (frames * height * width))
        h, w = math.ceil(height * beta / CELL) * CELL, math.ceil(width * beta / CELL) * CELL
    return w, h


def select_filter(total: int, count: int) -> str:
    """ffmpeg's select filter for `frame_indices`, as a formula: a list of hundreds of frames is slow to test."""
    if count >= total:
        return f"select='lt(n,{total})'"
    last = total - 1
    if count < 2:
        return "select='eq(n,0)'"
    step = repr(last / (count - 1))

    def even(x: str) -> str:                    # round half to even; ffmpeg's round() goes away from zero
        return f"(floor({x}+0.5)-eq({x}+0.5,floor({x}+0.5))*mod(floor({x}+0.5),2))"

    at = f"floor(n/{step})"
    near = f"eq({even(f'{at}*{step}')},n)+eq({even(f'({at}+1)*{step}')},n)"
    return f"select='lt(n,{last})*({near})+eq(n,{last})'"


class Clip:
    """One video of a request. `times` has one entry per pair of frames, `tokens` counts their rows, `key` names the video at
    this size. Its frames lie in a file (vision::read_canvas) that goes with the clip. A clip whose embeddings are cached
    has none; should they be gone by its turn, it is decoded then."""

    def __init__(self, key: str, times: list[float], tokens: int, frames: Path | None, load):
        self.key, self.times, self.tokens, self._load = key, times, tokens, load
        self._own(frames)

    def _own(self, frames: Path | None) -> None:
        self._frames = frames
        if frames is not None:
            weakref.finalize(self, frames.unlink, missing_ok=True)

    def frames(self) -> Path:
        if self._frames is None:
            self.times, self.tokens, frames = self._load()
            self._own(frames)
        return self._frames


def _limits(command: str) -> list[str]:
    exe = shutil.which(command)
    if exe is None:
        raise ValueError(NEEDS_FFMPEG)
    return [exe, "-v", "error", "-protocol_whitelist", "file,pipe", "-format_whitelist", CONTAINERS]


def _run(args: list[str], out, most: int, seconds: float) -> int | None:
    """At most `most` bytes of the command's output into `out`, and its exit code (None: ended for the size). It gets less of
    the CPU than the engine does, and no graphics card."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    quieter = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS} if lifeline.WINDOWS else {}
    if not lifeline.WINDOWS and shutil.which("nice"):
        args = [shutil.which("nice"), "-n", "5", *args]
    try:
        proc = lifeline.popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                              **quieter)
    except OSError:
        raise ValueError(NEEDS_FFMPEG) from None
    late = threading.Event()

    def end():
        late.set()
        proc.kill()

    timer = threading.Timer(seconds, end)
    timer.daemon = True
    timer.start()
    try:
        with proc.stdout:
            while most > 0 and (piece := proc.stdout.read(min(most, 1 << 20))):
                out.write(piece)
                most -= len(piece)
            whole = not proc.stdout.read(1)
        if not whole:
            proc.kill()
        code = proc.wait()
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if late.is_set():
        raise ValueError(f"the video took longer than {VIDEO_READ_S:.0f} s to decode")
    return code if whole else None


def _ratio(text) -> float:
    try:
        a, _, b = str(text).partition("/")
        return float(a) / float(b or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe(path: str) -> tuple[int, float, int, int, bool]:
    """(frames, frames per second, width, height as shown) of the file's first video stream, and whether its container is
    one of SEEKABLE."""
    args = _limits("ffprobe") + ["-select_streams", "V:0", "-count_packets", "-of", "json", "-show_entries",
                                 "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_packets:"
                                 "stream_side_data=rotation:format=format_name", f"file:{path}"]
    out = io.BytesIO()
    code = _run(args, out, 1 << 20, VIDEO_READ_S)
    try:
        found = json.loads(out.getvalue())
        stream = found["streams"][0]
        seekable = found["format"]["format_name"].split(",")[0] in SEEKABLE
        width, height, total = int(stream["width"]), int(stream["height"]), int(stream["nb_read_packets"])
    except (ValueError, KeyError, IndexError, TypeError):
        raise ValueError(f"{UNREADABLE}: not a format this server decodes") from None
    fps = _ratio(stream.get("avg_frame_rate")) or _ratio(stream.get("r_frame_rate"))
    if code != 0 or total < 1 or width < 1 or height < 1 or not 0 < fps < 1e6:
        raise ValueError(f"{UNREADABLE}: it has no frames to show")
    if width * height > VIDEO_MAX_PIXELS:
        raise ValueError(f"the video is {width}x{height} pixels; the limit is {VIDEO_MAX_PIXELS >> 20} megapixels")
    turned = any(round(_ratio(d.get("rotation", 0))) % 180 == 90 for d in stream.get("side_data_list") or [])
    return total, fps, *((height, width) if turned else (width, height)), seekable


def decode(path: str, frames: Path, frame_pixels: int = FRAME_PIXELS, limit: int = MAX_TOKENS,
           section: Section = WHOLE) -> tuple[list[float], int]:
    """Writes the engine's file of the section's frames; its pair times, in seconds of the whole video, and its tokens."""
    with _decodes:
        total, fps, width, height, seekable = probe(path)
        first, total = section.frames(total, fps)
        width, height = section.shape(width, height)
        # a budget is for a number of frames: a higher rate counts like a longer video, and a size asked for is met
        tokens = limit if section.size else token_budget(total / fps * max(1.0, (section.fps or FPS) / FPS), limit)
        indices = frame_indices(total, fps, tokens, section.fps)
        w, h = frame_size(len(indices), width, height, frame_pixels, tokens)
        size = w * h * 3
        # the seek goes a second further back: with reordered frames it may land a little late
        early = (first - 0.5) / fps - 1
        far = seekable and early > 0
        seek = ["-ss", f"{early:.6f}"] if far else []
        skip = "trim=start=1," if far else f"trim=start_frame={first}," if first else ""
        crop = "crop={2}:{3}:{0}:{1}:exact=1,".format(*section.crop) if section.crop else ""
        scale = f"scale={w}:{h}:flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp:param0=0:param1=0.5"
        args = _limits("ffmpeg") + ["-nostdin", "-hwaccel", "none", "-threads", str(THREADS), *seek,
                                    "-i", f"file:{path}",
                                    "-map", "0:V:0", "-an", "-sn", "-dn",
                                    "-vf", f"{skip}{select_filter(total, len(indices))},{crop}{scale},format=rgb24",
                                    "-fps_mode", "passthrough", "-frames:v", str(len(indices)), "-f", "rawvideo", "pipe:1"]
        with open(frames, "w+b") as f:
            f.write(bytes(HEADER.size))
            _run(args, f, size * len(indices), VIDEO_READ_S)
            got = (f.tell() - HEADER.size) // size      # fewer than the file promised: it is cut short or damaged
            if got == 0:
                raise ValueError(f"{UNREADABLE}: it has no frames to show")
            f.truncate(HEADER.size + got * size)
            if got % 2:                                 # the odd last frame pairs with itself
                f.seek(HEADER.size + (got - 1) * size)
                last = f.read(size)
                f.write(last)
            times = pair_times([first + i for i in indices[:got]], fps)
            f.seek(0)
            f.write(HEADER.pack(MAGIC, len(times), w, h))
    return times, len(times) * (w * h // CELL ** 2)


def file_key(path: str) -> str:
    """Names a local file's content without reading it: another size or time of change is another video."""
    info = os.stat(path)
    return hashlib.sha256(f"{os.path.realpath(path)}\0{info.st_size}\0{info.st_mtime_ns}".encode()).hexdigest()[:32]
