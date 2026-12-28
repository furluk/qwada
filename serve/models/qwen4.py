"""The Qwen4 dialect: prompts from the model's own chat encoder (serve/models/qwen4_encoding.py), and a reply of compact
thinking (`<think>` reasoning `</think>` answer, nothing between), then `<tool_call>` calls.

A pack is Qwen4's when the Jinja template it carries writes thinking off as Qwen4's does (`is_qwen4_template`); the
template only tells the model apart, the encoder renders the prompt.
"""
from __future__ import annotations

from serve import frontend
from serve.models.qwen4_encoding import Qwen4ChatEncoder
from serve.models.qwen4exp import Qwen4Exp


class Qwen4Template:
    """Renders messages with Qwen4's encoder, taking the keyword arguments of its Jinja template: `enable_thinking`,
    `reasoning_effort` (xhigh, high, low, off) and `preserve_thinking`. A request the encoder refuses is a 400."""

    source = "qwen4 encoder (serve/models/qwen4_encoding.py)"

    def __init__(self):
        self.encoder = Qwen4ChatEncoder()

    def render(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None, reasoning_effort=None,
               preserve_thinking=True, **_):
        try:
            return self.encoder.render_string(messages, tools, add_generation_prompt=add_generation_prompt,
                                              enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
                                              preserve_thinking=preserve_thinking)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            raise frontend.TemplateRequestError(str(e)) from None


class Qwen4Parser(frontend.OutputParser):
    """The reply as the model's reference parser reads it: the answer and the text before a call are taken as written."""
    trim_newlines = False


class Qwen4(Qwen4Exp):
    """Qwen4 (`Qwen4-35B-A3B`): the same tool calls as Flash-Next, thinking written compactly, the effort in the system
    turn (xhigh, high, low or off) and the tool results in their own role."""
    name = "qwen4"
    video_wrapped = True
    reasoning_close = "</think>"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.</think>"
    effort_turn = ""
    strict_literals = True      # the encoder reads all message text as data: it never becomes a control token

    def template(self, source):
        return Qwen4Template()

    def parser(self, thinking, tools, stream_tools=True):
        return Qwen4Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def effort_level(self, level):
        """The frontend's level as the encoder takes it: it knows xhigh, high and low, so medium is high, its default."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return {"max": "xhigh", "xhigh": "xhigh", "high": "high", "medium": "high", "low": "low"}.get(level, level)


def is_qwen4_template(source: str) -> bool:
    """A template that writes thinking off as `<think></think>` (Flash-Next's writes it with newlines): Qwen4's."""
    try:
        prompt = frontend.ChatTemplate(source).render([{"role": "user", "content": "x"}], enable_thinking=False)
    except Exception:       # a template that cannot render this is not Qwen4's
        return False
    return prompt.endswith("<think></think>")
