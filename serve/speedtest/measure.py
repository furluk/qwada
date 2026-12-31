"""Requests to a server under test, and the speeds a client sees."""
from __future__ import annotations

import http.client
import json
import queue
import socket
import threading
import time

TIMEOUT_S = 14000                           # the longest wait for a token: several prompts of a million tokens
OVERLAP_S = 0.3                             # the least time all replies must run together for a speed


class Stopped(Exception):
    """The test was stopped."""


class Client:
    """One server, asked for one model."""

    def __init__(self, port: int, model: str):
        self.port, self.model = port, model
        self.lock, self.open, self.stopped = threading.Lock(), set(), False
        self.rates: dict[str, float] = {}               # kind of text -> characters a token takes

    def stop(self) -> None:
        """Ends the requests under way; they and later ones raise Stopped."""
        with self.lock:
            self.stopped = True
            for conn in self.open:
                if conn.sock is not None:
                    try:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

    def _post(self, path: str, body: dict, read):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=TIMEOUT_S)
        with self.lock:
            self.open.add(conn)
        try:
            if self.stopped:
                raise Stopped
            conn.request("POST", path, json.dumps({"model": self.model, **body}), {"Content-Type": "application/json"})
            answer = conn.getresponse()
            if answer.status != 200:
                raise RuntimeError(_message(answer.read(4096)))
            return read(answer)
        except (OSError, http.client.HTTPException, ValueError) as e:
            if self.stopped:
                raise Stopped from None
            raise RuntimeError(f"the server did not answer: {e or type(e).__name__}") from None
        finally:
            with self.lock:
                self.open.discard(conn)
            conn.close()

    def count(self, text: str) -> int:
        return self._post("/v1/messages/count_tokens", {"messages": [{"role": "user", "content": text}]},
                          lambda a: json.loads(a.read()))["input_tokens"]

    def ask(self, messages: list[dict], tokens: int, t0: float, begun=lambda at: None) -> dict:
        """One streamed reply; times are seconds after `t0`. `begun` hears the time of its first token."""
        body = {"messages": messages, "max_tokens": tokens, "temperature": 0, "stream": True,
                "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
        start, parts, usage = time.perf_counter(), [], {}   # parts: (time, text, whether it is the answer)

        def read(answer):
            nonlocal usage
            for line in answer:
                if not line.startswith(b"data: {"):
                    continue
                now, got = time.perf_counter() - t0, json.loads(line[6:])
                if "error" in got:
                    raise RuntimeError(got["error"].get("message", "the reply failed"))
                usage = got.get("usage") or usage
                for choice in got.get("choices") or []:
                    delta = choice.get("delta") or {}
                    for key in ("reasoning_content", "content"):
                        if delta.get(key):
                            if not parts:
                                begun(now)
                            parts.append((now, delta[key], key == "content"))
        self._post("/v1/chat/completions", body, read)
        if self.stopped:
            raise Stopped
        if not parts or not usage:
            raise RuntimeError("an empty reply")
        return {"start": start - t0, "parts": parts, "n": usage["completion_tokens"], "prompt": usage["prompt_tokens"],
                "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)}

    def together(self, chats: list[list[dict]], tokens: int, all_read=None) -> list[dict]:
        """All chats' next replies, asked for at the same moment. `all_read` hears when the last of them began."""
        out: list = [None] * len(chats)
        firsts: queue.SimpleQueue = queue.SimpleQueue()
        t0 = time.perf_counter()

        def one(i):
            heard = []

            def begun(at):
                heard.append(at)
                firsts.put(at)
            try:
                out[i] = self.ask(chats[i], tokens, t0, begun)
            except Exception as e:  # noqa: BLE001 - raised below, in the caller's thread
                out[i] = e
            finally:
                if not heard:
                    firsts.put(None)                    # a reply without a token ends the wait too
        threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(len(chats))]
        for t in threads:
            t.start()
        if all_read:
            began = [firsts.get() for _ in chats]
            if None not in began:
                all_read(max(began))
        for t in threads:
            t.join()
        failed = [r for r in out if isinstance(r, Exception)]
        if failed:
            raise next((e for e in failed if isinstance(e, Stopped)), failed[0])
        return out

    def prompt(self, texts, kind: str, tokens: int, ending: str) -> tuple[str, int]:
        """A prompt of `tokens` tokens or a few less, a new piece of the text each time, and its length."""
        ending = "\n\n" + ending
        rate = self.rates.get(kind, 4.0)
        text = texts.piece(kind, int(tokens * 9))
        size, best, length = min(len(text), int(tokens * rate)), None, 0
        for _ in range(8):
            n = self.count(text[:size] + ending)
            if n <= tokens and (best is None or size > best):
                best, length = size, n
            if 0 <= tokens - n <= max(8, tokens // 500):
                break
            size = max(1, min(len(text), int(size * (tokens - tokens // 2000 - 2) / n)))
        if best is None:
            raise RuntimeError(f"no {kind} prompt of {tokens:,} tokens")
        self.rates[kind] = best / tokens
        return text[:best] + ending, length

    def warm_up(self, texts, kind: str, ending: str, slots: int, seconds: float) -> None:
        """Load for a while: the clocks rise and the experts in use move to the card."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.together([[{"role": "user", "content": texts.piece(kind, 16000) + "\n\n" + ending}] for _ in range(slots)], 256)

    def speed(self, replies: list[dict], answer_only: bool) -> float | None:
        """Tokens a second of all replies, while every one of them is being written."""
        runs = [[p for p in r["parts"] if p[2] or not answer_only] for r in replies]
        if not all(runs):
            return None
        a, b = max(r[0][0] for r in runs), min(r[-1][0] for r in runs)
        if b - a < OVERLAP_S:
            return None
        inside = ["".join(text for t, text, _ in r if a < t <= b) for r in runs]
        if answer_only:
            empty = self.count("a") - 1
            tokens = sum(max(self.count(x) - empty, 0) for x in inside if x)
        else:
            tokens = sum(len(x) * r["n"] / sum(len(p[1]) for p in r["parts"]) for x, r in zip(inside, replies))
        return tokens / (b - a)


def _message(body: bytes) -> str:
    try:
        return str(json.loads(body)["error"]["message"])
    except (ValueError, KeyError, TypeError):
        return body[:300].decode("utf-8", "replace") or "the server refused the request"


def measure(client: Client, texts, kind: str, spec, slots: int, tokens: int, tell=lambda part, **known: None) -> dict:
    """A new chat for each request, then their next message: what the results keep of it. `tell` hears which part begins,
    and the reading speed once it is known."""
    began = time.monotonic()
    prompts = [client.prompt(texts, kind, tokens, spec.first) for _ in range(slots)]
    chats = [[{"role": "user", "content": text}] for text, _ in prompts]
    tell("first")
    one = client.together(chats, spec.reply, lambda last: tell("first", read=sum(n for _, n in prompts) / last))
    for chat, r in zip(chats, one):
        reply = "".join(text for _, text, answer in r["parts"] if answer) or "".join(text for _, text, _ in r["parts"])
        chat += [{"role": "assistant", "content": reply}, {"role": "user", "content": spec.second}]
    read = sum(r["prompt"] - r["cached"] for r in one) / max(r["parts"][0][0] for r in one)
    tell("next", read=read)
    two = client.together(chats, spec.reply)
    tell("next", wrote=[r["n"] for r in two])
    first = [r["parts"][0][0] for r in one]
    return {"prompt": round(sum(r["prompt"] for r in one) / slots),
            "prefill": read, "decode": client.speed(two, spec.answer_only),
            "first": max(first), "first_of_all": min(first), "last": max(r["parts"][-1][0] for r in one), "reply": round(sum(r["n"] for r in one) / slots),
            "next": max(r["parts"][0][0] for r in two), "cached": min(r["cached"] for r in two), "took": time.monotonic() - began}
