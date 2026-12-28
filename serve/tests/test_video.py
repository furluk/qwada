"""Videos in requests: the frames, sizes and times the model's publisher prescribes, the prompt they make in each dialect,
where they may come from, and the ffmpeg commands behind them."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import http.server
import io
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.api import responses
from serve.engine import image_source, video
from serve.engine.image_source import ImageRefused, ImageSources
from serve.engine.video import WHOLE, Section, section_of
from serve.engine.vision import Vision
from serve.engine.workdir import WorkDir
from serve.frontend import VideoSource, anthropic_to_messages, images_of, openai_to_messages
from serve.models import Dialect
from serve.models.mistral5 import Mistral5
from serve.models.qwen4 import Qwen4
from serve.models.qwen4exp import Qwen4Exp
from serve.service import Service

LOCAL = ImageSources(local=True)


class Rules(unittest.TestCase):
    def test_two_frames_a_second_evenly_spread(self):
        self.assertEqual(video.frame_indices(90, 30.0), [0, 18, 36, 53, 71, 89])
        self.assertEqual(video.frame_indices(10, 30.0), [0, 3, 6, 9])             # never fewer than four
        self.assertEqual(video.frame_indices(6, 30.0), [0, 2, 3, 5])              # 1.67 and 3.33
        self.assertEqual(video.frame_indices(3, 30.0), [0, 1, 2])                 # unless there are fewer
        self.assertEqual(video.frame_indices(1, 25.0), [0])
        long = video.frame_indices(100000, 25.0)
        self.assertEqual((len(long), long[0], long[-1]), (768, 0, 99999))

    def test_halves_round_to_even(self):
        self.assertEqual(video.frame_indices(8, 1.0 + 1 / 3), [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(video.frame_indices(16, 6.4), [0, 4, 8, 11, 15])
        self.assertEqual(video.frame_indices(11, 4.4), [0, 2, 5, 8, 10])          # 2.5 and 7.5
        self.assertEqual(video.frame_indices(6, 3.0), [0, 2, 3, 5])

    def test_a_pair_is_announced_by_the_time_between_its_frames(self):
        self.assertEqual(video.pair_times([0, 30, 60, 90], 30.0), [0.5, 2.5])
        self.assertEqual(video.pair_times([0, 30, 60], 30.0), [0.5, 2.0])         # the odd last frame counts twice

    def test_frame_sizes(self):
        self.assertEqual(video.frame_size(24, 1280, 720), (1152, 640))
        self.assertEqual(video.frame_size(8, 720, 1280), (640, 1152))
        self.assertEqual(video.frame_size(120, 1920, 1080), (608, 320))
        self.assertEqual(video.frame_size(4, 320, 240), (320, 256))
        self.assertEqual(video.frame_size(4, 20, 30), (32, 64))
        w, h = video.frame_size(24, 1280, 720, 256 * 1024)                       # an encoder with less room
        self.assertLessEqual(w * h, 256 * 1024)
        with self.assertRaises(ValueError):
            video.frame_size(4, 8000, 32)

    def test_no_video_has_more_tokens_than_its_budget(self):
        for tokens in (2048, video.TOKENS, 64000, 200000):
            for count in (4, 33, 34, 200, 767, 768):
                for shape in ((1920, 1080), (640, 480), (3840, 2160)):
                    w, h = video.frame_size(count, *shape, tokens=tokens)
                    self.assertLessEqual(w * h * count, tokens * 2 * 1024 * 1.06)

    def test_a_longer_video_keeps_the_frames_of_a_minute(self):
        self.assertEqual([video.token_budget(s) for s in (0.5, 60, 90, 300, 3600)], [12288, 12288, 18432, 61440, 64000])
        self.assertEqual(video.token_budget(20, 8000), 8000)
        size = video.frame_size(120, 1920, 1080)
        for minutes in (2, 5):
            seconds = 60 * minutes
            count = len(video.frame_indices(seconds * 30, 30.0, video.token_budget(seconds)))
            self.assertEqual(count, 2 * seconds)
            self.assertEqual(video.frame_size(count, 1920, 1080, tokens=video.token_budget(seconds)), size)

    def test_past_the_limit_frames_get_smaller_then_rarer(self):
        budget = video.token_budget(360)
        self.assertEqual(len(video.frame_indices(360 * 30, 30.0, budget)), 720)
        self.assertLess(video.frame_size(720, 1920, 1080, tokens=budget)[0], 608)
        self.assertEqual(len(video.frame_indices(3600 * 30, 30.0, budget)), 768)
        wide = video.token_budget(1200, 245760)                                  # a higher limit: two a second for longer
        self.assertEqual(len(video.frame_indices(1200 * 30, 30.0, wide)), 2400)


class Parts(unittest.TestCase):
    def test_openai_and_anthropic_shapes(self):
        messages = openai_to_messages({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "a.png"}}, {"type": "video_url", "video_url": {"url": "b.mp4"}},
            {"type": "text", "text": "what happens?"}]}]})[0]
        found = images_of(messages)
        self.assertEqual(found, ["a.png", "b.mp4"])
        self.assertEqual([isinstance(x, VideoSource) for x in found], [False, True])
        messages = anthropic_to_messages({"messages": [{"role": "user", "content": [
            {"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "AAAA"}},
            {"type": "video", "source": {"type": "url", "url": "http://h/c.webm"}}]}]})[0]
        self.assertEqual(images_of(messages), ["data:video/mp4;base64,AAAA", "http://h/c.webm"])
        self.assertTrue(all(isinstance(x, VideoSource) for x in images_of(messages)))

    def test_a_section_goes_with_its_video_in_every_api(self):
        settings = {"start_seconds": 1, "end_seconds": 3, "modalities": ["frames"],
                    "frames": {"fps": 4, "size": {"width": 768, "height": 432}}}
        want = Section(1.0, 3.0, 4.0, (768, 432))
        openai = [{"type": "video_url", "video_url": {"url": "b.mp4"}, **settings}]
        for messages in (openai_to_messages({"messages": [{"role": "user", "content": openai}]})[0],
                         responses.input_messages({"input": [{"role": "user", "content": openai}]}),
                         anthropic_to_messages({"messages": [{"role": "user", "content": [
                             {"type": "video", "source": {"type": "url", "url": "b.mp4"}, **settings}]}]})[0]):
            self.assertEqual([(x, x.section) for x in images_of(messages)], [("b.mp4", want)])

    def test_the_settings_of_a_section(self):
        self.assertEqual(section_of({}), WHOLE)
        self.assertEqual(section_of({"start_seconds": None, "frames": None, "modalities": None}), WHOLE)
        self.assertEqual(section_of({"frames": {"crop": {"y": 2, "x": 1, "width": 30, "height": 40}, "size": None}}),
                         Section(crop=(1, 2, 30, 40)))
        size = {"width": 64, "height": 64}
        for part, message in (
                ({"modalities": ["frames", "audio"]}, "does not hear"), ({"modalities": ["audio"]}, "does not hear"),
                ({"modalities": []}, "modalities must be"), ({"modalities": "frames"}, "modalities must be"),
                ({"start_seconds": -1}, "start_seconds must be a number of at least 0"),
                ({"start_seconds": "1"}, "start_seconds must"), ({"start_seconds": True}, "start_seconds must"),
                ({"end_seconds": float("nan")}, "end_seconds must"), ({"end_seconds": 0}, "greater than start_seconds"),
                ({"start_seconds": 3, "end_seconds": 3}, "greater than start_seconds"),
                ({"frames": []}, "frames takes"), ({"frames": {"rate": 2}}, "frames takes"),
                ({"frames": {"fps": 0}}, "frames.fps must be a number above 0"),
                ({"frames": {"size": {"width": 64}}}, "frames.size must hold width, height"),
                ({"frames": {"size": {**size, "height": 0}}}, "frames.size"),
                ({"frames": {"size": {**size, "height": 64.0}}}, "frames.size"),
                ({"frames": {"crop": {**size, "x": -1, "y": 0}}}, "frames.crop")):
            with self.assertRaisesRegex(ValueError, message, msg=part):
                section_of(part)

    def test_audio_is_a_400_in_the_responses_format(self):
        with self.assertRaisesRegex(responses.ResponsesError, "does not hear") as e:
            responses.input_messages({"input": [{"role": "user", "content": [
                {"type": "video_url", "video_url": "b.mp4", "modalities": ["frames", "audio"]}]}]})
        self.assertEqual(e.exception.status, 400)


class Prompt(unittest.TestCase):
    """The pads of a prompt, with `<` standing for vision_start, `>` for vision_end, `I` and `V` for the pads."""

    def expand(self, dialect, prompt, images, counts):
        special = {"<|vision_start|>": 1, "<|vision_end|>": 2, "<|image_pad|>": 3, "<|video_pad|>": 4}
        tok = SimpleNamespace(encode=lambda t, parse_special: [special[t]] if parse_special else list(t.encode()))
        ids = [{"<": 1, ">": 2, "I": 3, "V": 4}.get(c, ord(c)) for c in prompt]
        out = Service._expand_pads(SimpleNamespace(tok=tok, dialect=dialect), ids, images, counts)
        return "".join({1: "{", 2: "}", 3: "I", 4: "V"}.get(t, chr(t)) for t in out)

    def clip(self, *times):
        return video.Clip("k", list(times), 0, None, None)

    def test_flash_next_replaces_the_template_markers(self):
        self.assertEqual(self.expand(Qwen4Exp(), "a<V>b", [self.clip(0.25, 1.34)], [4]),
                         "a<0.2 seconds>{VV}<1.3 seconds>{VV}b")

    def test_qwen4_keeps_them_around_the_video(self):
        self.assertEqual(self.expand(Qwen4(), "a<V>b", [self.clip(0.25, 1.34)], [4]),
                         "a{<0.2 seconds>{VV}<1.3 seconds>{VV}}b")

    def test_pictures_beside_a_video(self):
        self.assertEqual(self.expand(Qwen4Exp(), "<I>x<V><I>", [b"p", self.clip(0.5), b"q"], [2, 3, 1]),
                         "{II}x<0.5 seconds>{VVV}{I}")

    def test_a_video_may_not_take_an_images_marker(self):
        with contextlib.redirect_stdout(io.StringIO()):
            for images in ([self.clip(0.5)], [self.clip(0.5), b"p"]):
                with self.assertRaisesRegex(ValueError, "do not match"):
                    self.expand(Qwen4Exp(), "<I>", images, [1] * len(images))

    def test_a_model_without_video_refuses(self):
        for dialect, refused in ((Mistral5(), True), (Dialect(), False)):
            svc = SimpleNamespace(vision=object(), dialect=dialect)
            messages = [{"role": "user", "content": [{"type": "video", "source": "x.mp4", "section": WHOLE}]}]
            with contextlib.redirect_stdout(io.StringIO()):
                if refused:
                    with self.assertRaisesRegex(ValueError, "reads no video"):
                        Service._check_images(svc, messages, images_of(messages))
                else:
                    Service._check_images(svc, messages, images_of(messages))


class FakeEncoder(Vision):
    """The real read path and cache; the encoder answers with one row per frame pair."""

    def __init__(self, directory):
        super().__init__({"vision_bin": "none", "model": "none"}, start=False)
        self.sent = []

    def _enc(self, img, out):
        data = Path(img).read_bytes()
        self.sent.append(struct.unpack("<4i", data[:16]))
        Path(out).write_bytes(b"rows")
        return f"OK {self.sent[-1][1]} 1 1 1"


class Sources(unittest.TestCase):
    def test_without_ffmpeg_the_error_says_what_is_missing(self):
        vision = FakeEncoder(None)
        self.addCleanup(vision.close)
        with mock.patch.object(video.shutil, "which", return_value=None):
            with self.assertRaisesRegex(ValueError, "needs the ffmpeg and ffprobe commands"):
                vision.read([VideoSource("x.mp4")], LOCAL)

    def test_the_same_policy_as_pictures(self):
        vision = FakeEncoder(None)
        self.addCleanup(vision.close)
        with mock.patch.object(video, "available", return_value=True):
            for source in ("C:/clip.mp4" if video.lifeline.WINDOWS else "/clip.mp4", "http://127.0.0.1/clip.mp4"):
                with self.assertRaisesRegex(ImageRefused, "refused by server policy"):
                    vision.read([VideoSource(source)], ImageSources())
            with self.assertRaisesRegex(ImageRefused, "the video file does not exist"):
                vision.read([VideoSource("no-such-clip.mp4")], LOCAL)
            with self.assertRaisesRegex(ValueError, "the video is larger than"):
                vision.read([VideoSource("data:video/mp4;base64," + "A" * 64)], replace(LOCAL, video_bytes=8))
            self.assertEqual(list(vision.dir.iterdir()), [])


@unittest.skipUnless(video.available(), "needs the ffmpeg and ffprobe commands")
class Ffmpeg(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.clip = cls.dir / "it's 100% [a], clip.mkv"                          # nothing in a name is ffmpeg syntax
        # frame n is gray level n, so a frame says which one it is
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "nullsrc=s=64x64:r=10:d=9",
                        "-vf", "format=gray,geq=lum='16+2*N',format=gray", "-c:v", "ffv1", f"file:{cls.clip}"], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def decode(self, path, section=WHOLE, **limits):
        """The video's times and the engine's file."""
        out = self.dir / "out.frames"
        times, tokens = video.decode(str(path), out, section=section, **limits)
        data = out.read_bytes()
        _, pairs, w, h = struct.unpack("<4i", data[:16])
        self.assertEqual((tokens, len(data)), (pairs * w * h // 1024, 16 + pairs * 2 * w * h * 3))
        return times, data

    def levels(self, data):
        _, pairs, w, h = struct.unpack("<4i", data[:16])
        size = w * h * 3
        self.assertEqual(len(data), 16 + pairs * 2 * size)
        return [(data[16 + i * size + size // 2] - 16) / 2 for i in range(pairs * 2)]

    def test_the_chosen_frames_come_out(self):
        self.assertEqual(video.probe(str(self.clip)), (90, 10.0, 64, 64, True))
        times, data = self.decode(self.clip)
        want = video.frame_indices(90, 10.0)
        self.assertEqual(len(want), 18)
        for got, index in zip(self.levels(data), want):
            self.assertAlmostEqual(got, index, delta=0.6)
        self.assertEqual(times, video.pair_times(want, 10.0))

    def test_the_filter_picks_exactly_the_chosen_frames(self):
        for total, count in ((7, 4), (10, 4), (11, 5), (11, 6), (16, 5), (90, 18), (89, 34), (90, 90)):
            step = (total - 1) / (count - 1)
            want = [round(i * step) for i in range(count)]
            run = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", f"file:{self.clip}", "-vf",
                                  video.select_filter(total, count), "-fps_mode", "passthrough", "-f", "rawvideo",
                                  "-pix_fmt", "gray", "pipe:1"], capture_output=True, check=True)
            got = [(run.stdout[i] - 16) // 2 for i in range(0, len(run.stdout), 64 * 64)]
            self.assertEqual(got, want, (total, count))

    def test_a_section_has_its_own_frames_and_the_videos_times(self):
        for section, want in ((Section(2.0, 4.0), [20, 26, 33, 39]), (Section(2.0, 4.0, 1.0), [20, 39]),
                              (Section(0.0, 1.0, 10.0), list(range(10))), (Section(8.5, 60.0, 10.0), list(range(85, 90))),
                              (Section(0.3, 0.6, 100.0), [3, 4, 5]), (Section(4.01, 4.02), [41]), (Section(8.9), [89])):
            times, data = self.decode(self.clip, section)
            self.assertEqual(times, video.pair_times(want, 10.0), section)
            for got, index in zip(self.levels(data), want + want[-1:] * (len(want) % 2), strict=True):
                self.assertAlmostEqual(got, index, delta=0.6, msg=section)
        for start in (9.0, 60.0):
            with self.assertRaisesRegex(ValueError, "the video is 9.0 s long"):
                self.decode(self.clip, Section(start))

    def test_a_section_starts_at_its_frame_between_keyframes(self):
        x264 = ["libx264", "-bf", "3", "-g", "60"]
        for name, codec in (("b.mp4", x264), ("b.ts", x264), ("b.mkv", x264), ("b.flv", x264), ("b.webm", ["libvpx", "-g", "60"]),
                            ("b.avi", ["mpeg4", "-bf", "2", "-g", "60"]),
                            ("parts.mp4", [*x264, "-movflags", "frag_keyframe+empty_moov"]),
                            ("live.mkv", [*x264, "-live", "1"])):
            path = self.dir / name
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", f"file:{self.clip}", "-c:v", *codec, "-b:v", "2M",
                            "-pix_fmt", "yuv420p", str(path)], check=True)
            for start in (0.3, 1.7, 5.9, 6.1):
                times, data = self.decode(path, Section(start, start + 0.4, 10.0))
                first = round(start * 10)
                self.assertEqual(times, video.pair_times(list(range(first, first + 4)), 10.0), name)
                for got, index in zip(self.levels(data), range(first, first + 4)):
                    self.assertAlmostEqual(got, index, delta=1, msg=(name, start))

    def test_crop_and_size(self):
        path = self.dir / "sides.mkv"                                           # white from x = 100 on
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=black:s=200x100:r=10:d=1,"
                        "drawbox=x=100:w=100:h=100:color=white:t=fill", "-c:v", "ffv1", str(path)], check=True)
        for x, size, shape in ((0, None, (96, 96)), (100, (128, 64), (128, 64)), (100, (100, 50), (96, 64))):
            _, data = self.decode(path, Section(size=size, crop=(x, 0, 100, 100)))
            self.assertEqual(struct.unpack("<4i", data[:16])[2:], shape)
            self.assertEqual(set(data[16:]) <= set(range(0, 5)), x == 0)
            self.assertEqual(set(data[16:]) <= set(range(250, 256)), x == 100)
        with self.assertRaisesRegex(ValueError, "past the video's frame of 200x100"):
            self.decode(path, Section(crop=(101, 0, 100, 100)))

    def test_a_size_is_met_up_to_the_limit(self):
        def shape(**limits):
            return struct.unpack("<4i", self.decode(self.clip, Section(size=(640, 640)), **limits)[1][:16])[2:]
        self.assertEqual(shape(), (640, 640))
        w, h = shape(limit=2048)
        self.assertLessEqual(9 * w * h, 2048 * 1024)

    def test_sections_are_cached_apart(self):
        vision = FakeEncoder(None)
        self.addCleanup(vision.close)
        sources = [VideoSource(str(self.clip), s) for s in (WHOLE, Section(1.0, 3.0), Section(1.0, 3.0, crop=(0, 0, 32, 32)))]
        for _ in range(2):
            self.assertEqual(vision.encode(vision.read([*sources, sources[1]], LOCAL))[1], [9, 2, 2, 2])
        self.assertEqual(len(vision.sent), 3)

    def test_a_video_is_decoded_once(self):
        vision = FakeEncoder(None)
        self.addCleanup(vision.close)
        source = VideoSource(str(self.clip))
        clips = vision.read([source, source], LOCAL)
        self.assertIs(clips[0], clips[1])
        path, counts = vision.encode(clips)
        self.assertEqual((counts, len(vision.sent), path.read_bytes()), ([9, 9], 1, b"rowsrows"))
        with mock.patch.object(video, "decode", side_effect=AssertionError("decoded again")):
            again = vision.read([source], LOCAL)
            self.assertEqual((again[0].times, again[0].tokens), (clips[0].times, 9))
            self.assertEqual(vision.encode(again)[1], [9])
        vision.cache.clear()                                                    # gone between the read and the encode
        self.assertEqual(vision.encode(again)[1], [9])
        self.assertEqual(len(vision.sent), 2)
        self.assertTrue(list(vision.dir.glob("*.frames")))
        del clips, again
        self.assertEqual(list(vision.dir.glob("*.frames")), [])                 # they go with the request

    def test_a_failed_decode_leaves_no_file(self):
        vision = FakeEncoder(None)
        self.addCleanup(vision.close)
        with self.assertRaisesRegex(ValueError, "the video could not be read"):
            vision.read([VideoSource("data:video/mp4;base64,AAAA")], LOCAL)
        self.assertEqual(list(vision.dir.iterdir()), [])

    def test_the_context_bounds_a_video_and_a_requests_videos(self):
        vision = FakeEncoder(None)
        self.addCleanup(vision.close)
        vision.video_tokens = 6
        [small] = vision.read([VideoSource(str(self.clip))], LOCAL)
        self.assertLessEqual(small.tokens, 9 * 4)
        vision.video_tokens = video.MAX_TOKENS
        with mock.patch.object(video, "decode", side_effect=lambda p, out, px, limit, section: ([0.5], limit)):
            self.assertEqual(vision.read([VideoSource(str(self.clip))], LOCAL, 1000)[0].tokens, 750)
            copy = self.dir / "copy.mkv"
            copy.write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "more than the context's 1000 tokens"):
                vision.read([VideoSource(str(self.clip)), VideoSource(str(copy))], LOCAL, 1000)

    def test_a_data_url_needs_no_file_of_its_name(self):
        vision = FakeEncoder(None)
        self.addCleanup(vision.close)
        source = "data:video/x-matroska;base64," + base64.b64encode(self.clip.read_bytes()).decode()
        self.assertEqual(vision.encode(vision.read([VideoSource(source)], ImageSources()))[1], [9])

    def test_a_file_that_names_other_files_is_refused(self):
        for name, text in (("list.ffconcat", f"ffconcat version 1.0\nfile '{self.clip.as_posix()}'\n"),
                           ("list.m3u8", f"#EXTM3U\n#EXTINF:9,\n{self.clip.as_uri()}\n#EXT-X-ENDLIST\n"),
                           ("clip.mp4", "not a video")):
            (self.dir / name).write_text(text)
            with self.assertRaisesRegex(ValueError, "the video could not be read"):
                self.decode(self.dir / name)

    def test_a_video_cut_short_keeps_the_frames_it_has(self):
        whole = self.clip.read_bytes()
        cut = self.dir / "cut.mkv"
        cut.write_bytes(whole[:len(whole) * 6 // 10])
        times, data = self.decode(cut)
        self.assertLess(len(times), 9)
        self.assertGreater(len(times), 2)
        self.assertEqual(len(self.levels(data)), 2 * len(times))

    def test_a_turned_video_is_seen_upright(self):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=s=128x64:r=10:d=1", "-c:v",
                        "mpeg4", str(self.dir / "flat.mp4")], check=True)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-display_rotation", "90", "-i", str(self.dir / "flat.mp4"),
                        "-c", "copy", str(self.dir / "turned.mp4")], check=True)
        self.assertEqual(video.probe(str(self.dir / "turned.mp4"))[2:4], (64, 128))
        self.assertEqual(struct.unpack("<4i", self.decode(self.dir / "turned.mp4")[1][:16])[2:], (64, 128))

    def test_a_slow_decode_ends(self):
        with mock.patch.object(video, "VIDEO_READ_S", 0.0):
            with self.assertRaisesRegex(ValueError, "took longer than"):
                self.decode(self.clip)


class Clips(http.server.BaseHTTPRequestHandler):
    """Serves the class's `body` with its `headers`; `sent` counts the bytes that went out, `asked` the requests."""
    body, headers_, sent, asked, cut = b"", {}, 0, 0, None

    def do_GET(self):
        cls = type(self)
        cls.asked += 1
        self.send_response(200)
        for k, v in {"Content-Length": str(len(self.body)), **self.headers_}.items():
            if v is not None:
                self.send_header(k, v)
        self.end_headers()
        with contextlib.suppress(OSError):
            for i in range(0, len(self.body) if self.cut is None else self.cut, 1 << 16):
                self.wfile.write(self.body[i:i + (1 << 16)])
                cls.sent += 1 << 16

    def log_message(self, *a):
        pass


class Downloads(unittest.TestCase):
    """Videos from a URL or an allowed directory: through a file, once per version of the source."""

    def setUp(self):
        self.handler = type("Handler", (Clips,), {"body": bytes(range(256)) * (3 << 12), "headers_": {"ETag": '"one"'}})
        web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self.handler)
        threading.Thread(target=web.serve_forever, daemon=True).start()
        self.addCleanup(web.server_close)
        self.addCleanup(web.shutdown)
        self.url = VideoSource(f"http://127.0.0.1:{web.server_port}/clip.mp4")
        self.vision = FakeEncoder(None)
        self.addCleanup(self.vision.close)
        self.decoded = []

        def decode(path, frames, frame_pixels, limit, section):
            self.decoded.append(hashlib.sha256(Path(path).read_bytes()).hexdigest())
            Path(frames).write_bytes(struct.pack("<4i", video.MAGIC, 1, 32, 32) + bytes(6144))
            return [0.5], 1

        for patch in (mock.patch.object(video, "decode", decode), mock.patch.object(video, "available", return_value=True)):
            patch.start()
            self.addCleanup(patch.stop)

    def turn(self, source=None, allowed=LOCAL):
        """One request with the video; what is left in the folder afterwards is the cache."""
        with contextlib.redirect_stdout(io.StringIO()):
            clips = self.vision.read([source or self.url], allowed)
            path, counts = self.vision.encode(clips)
        path.unlink()
        del clips
        self.assertEqual({p.suffix for p in self.vision.dir.iterdir()}, {".sve"})
        return counts

    def test_the_bytes_reach_ffmpeg_whole_and_the_file_goes(self):
        self.assertEqual(self.turn(), [1])
        self.assertEqual(self.decoded, [hashlib.sha256(self.handler.body).hexdigest()])

    def test_an_unchanged_video_is_not_downloaded_again(self):
        self.handler.body *= 8                                                  # more than fits the socket's buffers
        for headers in ({"ETag": '"one"'}, {"Last-Modified": "Mon, 28 Dec 2026 10:00:00 GMT"}):
            self.handler.headers_, self.handler.sent = headers, 0
            self.turn()
            first, self.handler.sent, decoded = self.handler.sent, 0, len(self.decoded)
            self.assertEqual(self.turn(), [1])
            self.assertLess(self.handler.sent, first)
            self.assertEqual(len(self.decoded), decoded)
        self.assertEqual((self.handler.asked, len(self.decoded)), (4, 1))       # the site was asked every time

    def test_a_changed_video_is(self):
        self.turn()
        self.handler.body, self.handler.headers_ = b"another", {"ETag": '"two"'}
        self.turn()
        self.assertEqual(len(self.decoded), 2)

    def test_without_validators_the_bytes_decide(self):
        self.handler.headers_ = {}
        self.turn()
        self.turn()
        self.assertEqual(len(self.decoded), 1)
        self.handler.body = self.handler.body[::-1]                             # the same size
        self.turn()
        self.assertEqual(len(self.decoded), 2)

    def test_embeddings_gone_by_the_encode_are_made_again(self):
        self.turn()
        clips = self.vision.read([self.url], LOCAL)
        self.vision.cache.clear()
        self.assertEqual(self.vision.encode(clips)[1], [1])
        self.vision.cache.clear()
        clips = self.vision.read([self.url], LOCAL)
        self.assertEqual(len(self.decoded), 3)
        self.vision.cache.clear()

    def refused(self, why, allowed=LOCAL):
        with self.assertRaisesRegex(ValueError, why):
            self.vision.read([self.url], allowed)
        self.assertEqual(list(self.vision.dir.iterdir()), [])

    def test_too_large_is_refused_by_the_header_or_on_the_way(self):
        self.refused("the video is larger than", replace(LOCAL, video_bytes=1 << 20))
        self.handler.headers_ = {"Content-Length": None}
        self.refused("the video is larger than", replace(LOCAL, video_bytes=1 << 20))

    def test_a_download_cut_short_is_refused(self):
        self.handler.cut = 1 << 17
        self.handler.protocol_version = "HTTP/1.0"
        self.refused("the video URL could not be read")

    def test_a_full_disk_is_refused(self):
        with mock.patch.object(image_source.shutil, "disk_usage", return_value=SimpleNamespace(free=image_source.DISK_FREE)):
            self.refused("no room for the video")

    def test_a_download_past_its_time_leaves_nothing(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        begin = image_source.SavedVideo.begin

        def late(save, *a):
            gate.wait(5)
            return begin(save, *a)

        with mock.patch.object(image_source, "VIDEO_READ_S", 0.2), mock.patch.object(image_source.SavedVideo, "begin", late):
            self.refused("the video source did not answer within")
            gate.set()
            for t in threading.enumerate():
                if t.name == "image-read":
                    t.join(5)
        self.assertEqual(list(self.vision.dir.iterdir()), [])

    def test_a_remote_clients_file_is_saved_once(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d).resolve() / "clip.mp4"
            path.write_bytes(b"video one")
            allowed = image_source.image_sources_of(dirs=(d,))
            source = VideoSource(str(path))
            self.turn(source, allowed)
            with mock.patch.object(image_source.SavedVideo, "write", side_effect=AssertionError("read again")):
                self.turn(source, allowed)
            path.write_bytes(b"video number two")
            self.turn(source, allowed)
            self.assertEqual(self.decoded, [hashlib.sha256(x).hexdigest() for x in (b"video one", b"video number two")])


class Folders(unittest.TestCase):
    def test_a_killed_servers_folder_goes_and_a_running_ones_stays(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(tempfile, "tempdir", tmp):
            code = ("import os, sys, tempfile; sys.path.insert(0, sys.argv[1]); tempfile.tempdir = sys.argv[2];"
                    "from serve.engine.workdir import WorkDir; w = WorkDir('qwada-test-');"
                    "(w.path / 'x').write_text('x'); print(w.path, flush=True); sys.stdin.read(); os._exit(1)")
            root = str(Path(__file__).resolve().parents[2])
            with subprocess.Popen([sys.executable, "-c", code, root, tmp], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True) as other:
                theirs = Path(other.stdout.readline().strip())
                unknown = Path(tmp, "qwada-test-unknown")
                unknown.mkdir()
                mine = WorkDir("qwada-test-")
                self.assertTrue((theirs / "x").exists())
                other.stdin.close()                             # it ends without a word to its folder
                other.wait()
            again = WorkDir("qwada-test-")
            self.assertFalse(theirs.exists())
            self.assertTrue(mine.path.exists() and unknown.exists())
            mine.close()
            again.close()
            self.assertEqual([p.name for p in Path(tmp).iterdir()], [unknown.name])


if __name__ == "__main__":
    unittest.main()
