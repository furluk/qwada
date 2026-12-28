"""Per-model chat dialects: how a model's prompt is rendered, its output parsed and its turn ended.

The server picks one from the model file's architecture; a file of an unknown architecture is refused.
"""
from __future__ import annotations


class Dialect:
    name = ""
    stop_texts: tuple[str, ...] = ()        # texts that end the model's turn
    reasoning_close = ""                    # closes thinking the model left open, or that repeats one token
    reasoning_wrap_up = ""                  # closes thinking that reached its budget: a short wrap-up, then the close
    forced_call_ends_reply = False          # a named tool_choice ends the reply after its one call
    nothink_lead = ""                       # text between a no-thinking prompt and a forced call's opening
    image_pad = "<|image_pad|>"             # the prompt token that stands for one row of an image's embeddings
    image_start = "<|vision_start|>"        # the token an image's pad run follows ("" : every pad is an image row)
    video_pad = "<|video_pad|>"             # the same for a video's rows ("" : the model reads no video)
    video_wrapped = False                   # the template's vision markers stay around a video's own frame pairs
    in_engine_vision = False                # the image encoder always lives in the engine (only --vision dynamic)
    strict_literals = False                 # message text never keeps a control tag (an encoder that reads it all as data)
    call_newlines = 2                       # newlines the template puts between the thinking's end and a call
    always_thinks = False                   # thinking off only turns it down: a reply, a forced call too, may open with a block
    effort_turn = ""                        # a trailing turn that states the reasoning effort ("{}" for its text)

    def effort_level(self, level):
        """The frontend's reasoning level (low, medium, high, max or a number) as this model's template takes it."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return "xhigh" if level in ("high", "max") else level

    def format_kwargs(self, response_format) -> dict:
        """Template kwargs that state a request's JSON response format in the prompt; {} for a prompt that has none."""
        return {}

    def template(self, source: str):
        """The prompt renderer: an object with `render(messages, tools=, add_generation_prompt=, **kwargs)` and
        `source`. `source` is the model's exported template text, which a dialect may ignore. With `render_spans` (the
        same arguments) it also returns the (start, end) spans of the prompt that are message text."""
        raise NotImplementedError

    def parser(self, thinking: bool, tools: list[dict] | None, stream_tools: bool = True):
        """An incremental output parser: `feed(text)` and `finish()` return events; `state` and `buf` tell the
        server where it is."""
        raise NotImplementedError

    def literal_tags(self, controls) -> dict[str, str]:
        """Texts that stay plain text inside a message, with the private-use mark standing for each while the
        prompt is rendered."""
        raise NotImplementedError

    def forced_opening(self, name: str | None) -> str:
        """The text that opens a call to tool `name` (None: any tool), for a forced tool choice."""
        raise NotImplementedError


def dialect_for(arch: str | None, template: str | None = None) -> Dialect:
    """The dialect of a model file's architecture; None (no file: the mock engine) is the plain chat-template one.
    Flash-Next and Qwen4 are both architecture qwen4exp: the model's own chat `template` tells them apart."""
    if arch in ("qwen4exp", None):
        from serve.models.qwen4 import Qwen4, is_qwen4_template
        from serve.models.qwen4exp import Qwen4Exp
        return Qwen4() if template is not None and is_qwen4_template(template) else Qwen4Exp()
    if arch == "mistral5":
        from serve.models.mistral5 import Mistral5
        return Mistral5()
    raise ValueError(f"no dialect for architecture {arch!r}")
