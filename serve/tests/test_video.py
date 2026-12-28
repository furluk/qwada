"""Videos in requests: the frames, sizes and times the model's publisher prescribes, the prompt they make in each dialect,
where they may come from, and the ffmpeg commands behind them."""
from __future__ import annotations

import base64
import contextlib
import io
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.engine import video
from serve.engine.image_source import ImageRefused, ImageSources
from serve.engine.vision import Vision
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

    def test_no_video_has_more_tokens_than_the_model_reads(self):
        for count in (4, 33, 34, 200, 767, 768):
            for shape in ((1920, 1080), (640, 480), (3840, 2160)):
                w, h = video.frame_size(count, *shape)
                self.assertLessEqual(w * h * count, video.MAX_PIXELS * 1.06)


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


class Prompt(unittest.TestCase):
    """The pads of a prompt, with `<` standing for vision_start, `>` for vision_end, `I` and `V` for the pads."""

    def expand(self, dialect, prompt, images, counts):
        special = {"<|vision_start|>": 1, "<|vision_end|>": 2, "<|image_pad|>": 3, "<|video_pad|>": 4}
        tok = SimpleNamespace(encode=lambda t, parse_special: [special[t]] if parse_special else list(t.encode()))
        ids = [{"<": 1, ">": 2, "I": 3, "V": 4}.get(c, ord(c)) for c in prompt]
        out = Service._expand_pads(SimpleNamespace(tok=tok, dialect=dialect), ids, images, counts)
        return "".join({1: "{", 2: "}", 3: "I", 4: "V"}.get(t, chr(t)) for t in out)

    def clip(self, *times):
        return video.Clip("k", list(times), b"", None)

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
            messages = [{"role": "user", "content": [{"type": "video", "source": "x.mp4"}]}]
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
            with mock.patch.object(video, "VIDEO_MAX_BYTES", 8):
                with self.assertRaisesRegex(ValueError, "the video is larger than"):
                    vision.read([VideoSource("data:video/mp4;base64," + "A" * 64)], LOCAL)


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

    def levels(self, data):
        _, pairs, w, h = struct.unpack("<4i", data[:16])
        size = w * h * 3
        self.assertEqual(len(data), 16 + pairs * 2 * size)
        return [(data[16 + i * size + size // 2] - 16) / 2 for i in range(pairs * 2)]

    def test_the_chosen_frames_come_out(self):
        self.assertEqual(video.probe(str(self.clip)), (90, 10.0, 64, 64))
        times, data = video.decode(str(self.clip))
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
            self.assertEqual((again[0].times, len(again[0])), (clips[0].times, 0))
            self.assertEqual(vision.encode(again)[1], [9])
        vision.cache.clear()                                                    # gone between the read and the encode
        self.assertEqual(vision.encode(again)[1], [9])
        self.assertEqual(len(vision.sent), 2)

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
                video.decode(str(self.dir / name))

    def test_a_video_cut_short_keeps_the_frames_it_has(self):
        whole = self.clip.read_bytes()
        times, data = video.decode_bytes(whole[:len(whole) * 6 // 10])
        self.assertLess(len(times), 9)
        self.assertGreater(len(times), 2)
        self.assertEqual(len(self.levels(data)), 2 * len(times))

    def test_a_turned_video_is_seen_upright(self):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=s=128x64:r=10:d=1", "-c:v",
                        "mpeg4", str(self.dir / "flat.mp4")], check=True)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-display_rotation", "90", "-i", str(self.dir / "flat.mp4"),
                        "-c", "copy", str(self.dir / "turned.mp4")], check=True)
        self.assertEqual(video.probe(str(self.dir / "turned.mp4"))[2:], (64, 128))
        self.assertEqual(struct.unpack("<4i", video.decode(str(self.dir / "turned.mp4"))[1][:16])[2:], (64, 128))

    def test_a_slow_decode_ends(self):
        with mock.patch.object(video, "VIDEO_READ_S", 0.0):
            with self.assertRaisesRegex(ValueError, "took longer than"):
                video.decode(str(self.clip))


if __name__ == "__main__":
    unittest.main()
