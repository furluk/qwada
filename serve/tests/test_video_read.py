"""OpenAI's client-side video_read tool on /v1/responses, against the mock engine (no GPU, no pack)."""
from __future__ import annotations

import base64
import json
import unittest

from serve.api import video_read
from serve.api.responses import ResponsesError, input_messages, request_tools
from serve.frontend import images_of
from serve.tests.test_responses import Server as ResponsesServer

TOOL = {"type": "video_read", "execution": "client"}
REFERENCE = {"type": "input_video_reference", "execution": "client", "video_id": "checkout"}
USER = {"role": "user", "content": [REFERENCE, {"type": "input_text", "text": "What does the sign say?"}]}
META_CALL = {"type": "video_metadata_call", "id": "vmc_1", "call_id": "m1", "execution": "client", "video_id": "checkout"}
META = {"type": "video_metadata_call_output", "call_id": "m1", "execution": "client",
        "output": {"duration_seconds": 12, "width": 1920, "height": 1080, "source_fps": 30, "has_audio": True}}
READ_CALL = {"type": "video_read_call", "id": "vrc_1", "call_id": "r1", "execution": "client", "status": "completed",
             "video_id": "checkout", "start_seconds": 1, "end_seconds": 3, "modalities": ["frames"],
             "frames": {"fps": 2, "size": {"width": 768, "height": 432}}, "compression": 0.05}
PNG = "data:image/png;base64," + base64.b64encode(b"png").decode()


def result(output, **more):
    return {"type": "video_read_call_output", "call_id": "r1", "execution": "client", "status": "completed",
            "output": output, **more}


def frames(*times):
    return {"frames": [{"timestamp_seconds": t, "image_url": PNG} for t in times]}


def call(name, **args):
    body = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in args.items())
    return f"</think>\n\n<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class Items(unittest.TestCase):
    def test_a_conversation_becomes_calls_and_timed_pictures(self):
        user, meta_call, meta, read_call, read = input_messages(
            {"input": [USER, META_CALL, META, READ_CALL, result(frames(1, 1.5, 2.25))]})
        self.assertIn('video_id "checkout"', user["content"])
        self.assertTrue(user["content"].endswith("What does the sign say?"))
        self.assertEqual(meta_call["tool_calls"], [{"function": {"name": "video_metadata", "arguments": {"video_id": "checkout"}}}])
        self.assertEqual(json.loads(meta["content"]), META["output"])
        self.assertEqual(read_call["tool_calls"][0]["function"], {"name": "video_read", "arguments": {
            "video_id": "checkout", "start_seconds": 1, "end_seconds": 3, "fps": 2, "width": 768, "height": 432}})
        self.assertEqual([p.get("text", "picture") for p in read["content"]],
                         ["<1.0 seconds>", "picture", "<1.5 seconds>", "picture", "<2.25 seconds>", "picture"])
        self.assertEqual(images_of([read]), [PNG] * 3)

    def test_a_read_that_failed_is_text(self):
        for output, text in (("too large: ask for less", "too large: ask for less"), ({}, "no frames in this section")):
            self.assertEqual(input_messages({"input": [USER, READ_CALL, result(output)]})[-1]["content"], text)

    def test_what_is_refused(self):
        audio = {"start_seconds": 1, "audio_url": "data:audio/wav;base64,AAAA"}
        for item, message in (
                ({**READ_CALL, "modalities": ["frames", "audio"]}, "does not hear"),
                (result({**frames(1), "audio": audio}), "does not hear"),
                ({**READ_CALL, "execution": "server", "file_id": "f"}, "keeps no files"),
                ({**META_CALL, "video_id": ""}, "video_id of 1 to 64 bytes"),
                (result(frames(2, 1)), "increasing order"), (result({"frames": [{"timestamp_seconds": 1}]}), "image_url"),
                (result(None), "output must be"),
                ({"role": "user", "content": [{**REFERENCE, "execution": "server"}]}, "keeps no files"),
                ({"role": "user", "content": [{**REFERENCE, "video_id": "x" * 65}]}, "1 to 64 bytes")):
            with self.assertRaisesRegex(ResponsesError, message):
                input_messages({"input": [USER, item]})

    def test_the_tool(self):
        tools, names, skipped = request_tools({"tools": [TOOL], "input": [USER]})
        self.assertEqual(([t["name"] for t in tools], skipped), (["video_metadata", "video_read"], []))
        self.assertEqual(names["video_read"], (None, "video_read", "video_read"))
        with self.assertRaisesRegex(ResponsesError, "keeps no files"):
            request_tools({"tools": [{"type": "video_read", "execution": "server"}]})
        with self.assertRaisesRegex(ResponsesError, "needs the video_read tool"):
            request_tools({"input": [USER]})
        with self.assertRaisesRegex(ResponsesError, "rename the function"):
            request_tools({"tools": [TOOL, {"type": "function", "name": "video_read"}]})

    def test_a_size_left_open_is_filled_in(self):
        known = video_read.shapes({"input": [USER, META_CALL, META]})
        self.assertEqual(known, {"checkout": (1920, 1080)})
        args = {"video_id": "checkout", "start_seconds": 1, "end_seconds": 3, "fps": 1}
        crop = {"x": 0, "y": 0, "width": 300, "height": 600}
        for more, videos, want in (({}, known, (768, 432)), ({}, {"checkout": (320, 240)}, (320, 240)), ({}, {}, None),
                                   ({"width": 100}, known, (768, 432)), ({"width": 100, "height": 50}, known, (100, 50)),
                                   ({"crop": crop}, known, (300, 600)), ({"crop": {**crop, "height": 1536}}, {}, (150, 768))):
            got = video_read.read_request({**args, **more}, videos)["frames"]
            self.assertEqual(got.get("size"), want and {"width": want[0], "height": want[1]}, more)
            self.assertEqual(got.get("crop"), more.get("crop"))


class Vision:
    """Every picture is one token."""

    def read(self, sources, allowed=None, context=0):
        return [s.encode() for s in sources]

    def encode(self, images):
        return None, [1] * len(images)

    def alive(self):
        return True


class Loop(ResponsesServer):
    script = [call("video_metadata", video_id="checkout"),
              call("video_read", video_id="checkout", start_seconds=1, end_seconds=2.5, fps=2), "</think>\n\nIt says open."]

    def ask(self, items, **more):
        return self.post({"model": "qwada", "tools": [TOOL], "store": False, "input": items, **more})

    def test_the_model_asks_and_the_client_answers(self):
        self.svc.vision = Vision()
        items = [USER]
        code, events = self.ask(items, stream=True)
        self.assertEqual(code, 200, events)
        self.assertEqual([e["type"] for e in events][2:], ["response.output_item.added", "response.output_item.done",
                                                           "response.completed"])
        [meta] = events[-1]["response"]["output"]
        self.assertEqual(meta, {"id": meta["id"], "type": "video_metadata_call", "call_id": meta["call_id"],
                                "execution": "client", "video_id": "checkout"})
        items += [meta, {**META, "call_id": meta["call_id"]}]
        code, events = self.ask(items, stream=True)
        self.assertEqual(events[2]["item"]["status"], "in_progress")
        [read] = events[-1]["response"]["output"]
        self.assertEqual(events[-2]["item"], read)
        self.assertEqual(read, {
            "id": read["id"], "type": "video_read_call", "status": "completed", "call_id": read["call_id"],
            "execution": "client", "video_id": "checkout", "start_seconds": 1, "end_seconds": 2.5, "modalities": ["frames"],
            "frames": {"fps": 2, "size": {"width": 768, "height": 432}}, "compression": None})
        items += [read, {**result(frames(1, 1.5, 2)), "call_id": read["call_id"]}]
        code, r = self.ask(items)
        self.assertEqual(code, 200, r)
        self.assertEqual(r["output"][-1]["content"][0]["text"], "It says open.")
        prompt = self.tok.decode(self.engine.last_prompt)
        self.assertLess(prompt.index("<1.0 seconds>"), prompt.index("<1.5 seconds>"))

    def test_without_image_input_the_tool_is_refused(self):
        code, r = self.ask([USER])
        self.assertEqual((code, r["error"]["param"]), (400, "tools"))
        self.assertIn("--vision", r["error"]["message"])


del ResponsesServer                             # its own tests run in test_responses

if __name__ == "__main__":
    unittest.main()
