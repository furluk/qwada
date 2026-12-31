"""The HTTP server and its request handler: routes, authentication, CORS and streaming."""
from __future__ import annotations

import json
import os
import select
import socket
import sys
import threading
import time
import traceback
from contextlib import closing
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from serve.api import responses as responses_api
from serve.api import video_read
from serve.api.responses import error_body as responses_error_body
from serve import ROOT, saved_chats
from serve.api.anthropic import anthropic_collect, anthropic_events
from serve.engine.errors import ClientGone, EngineDied, EngineError, EngineStarting, EngineStuck, GpuBusy, ModelBusy
from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY, checked as checked_bias
from serve.config import checked_sampling
from serve.frontend import anthropic_to_messages, forced_call, openai_to_messages
from serve.api.openai import checked_stream_options, openai_chunks, openai_collect
from serve.api.responses import ResponsesError
from serve.prompt import ContextOverflow, primed
from serve.restart import command as restart_command
from serve.security import host_allowed, host_names_for, key_matches, origin_allowed, peer_of, remote_reason
from serve.security import LOOPBACK_NAMES, host_name, loopback_peer
from serve.router import Router
from serve.service import LOG_FIRST_LINES, LOG_MAX_LINES, QUEUE_BEAT_S, Service, _debug_req
from serve.api.structured import anthropic_format, check_format
from serve.api.safeguards import require_permivox, review_events
from serve.util.text import stop_strings


CONTROL_BODY_MAX = 64 << 10                 # the unused body of /load and /unload
STREAM_WRITE_TIMEOUT_S = 60.0               # a stream write stuck with no progress this long is OSError: the client
                                            # stopped reading; the request is cancelled (0: wait forever)
PAGES = {"": "index.html", "/speedtest": "speedtest.html", "/settings": "settings.html"}
RESTART_S = 10                              # when a request refused by a restart is told to come back
TURN_POLL_S = 0.5                           # how soon a request waiting for its turn notices its client left
# Anthropic clients add /v1/messages to their base URL themselves, so a base URL that already ends in /v1 makes them
# post /v1/v1/messages. These two paths mean the same as the real ones; nothing else is aliased.
V1_V1_ALIASES = {"/v1/v1/messages": "/v1/messages", "/v1/v1/messages/count_tokens": "/v1/messages/count_tokens"}
# The longest a connection may stay silent on one read: a client gone without a close (a sleeping laptop, a dropped
# link) gives its handler thread back. A header read past it ends the request; a body read past it is a 408. A slow
# client that keeps sending is never cut off.
HTTP_BODY_S = 60.0


class BadBody(Exception):
    """A request body that cannot be read (malformed or oversized): the status and the sentence."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def request_path(target: str) -> str:
    """The route of a request target: no query, no trailing slash, and a doubled /v1 of the two Anthropic paths undone."""
    path = target.split("?")[0].rstrip("/")
    return V1_V1_ALIASES.get(path, path)


def _size_text(n: int) -> str:
    return f"{n >> 20} MiB" if n >= 1 << 20 else f"{n >> 10} KiB"


def make_handler(target: Service | Router):
    router = target if isinstance(target, Router) else Router([target])
    svc = router.front                                      # the settings every model shares

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection
        timeout = HTTP_BODY_S                               # StreamRequestHandler.setup puts it on the connection:
        # every header, body read and write carries the deadline, so no half-open client holds a thread forever
        disable_nagle_algorithm = True                      # streamed events go at once: no waiting for a coalesced segment

        watch_done = None                                   # stops this request's disconnect watcher
        cancel = None                                       # set when the client left
        turn = None                                         # this request's router turn
        named = True                                        # it says which model it wants
        sse_open = False                                    # the stream's headers went out

        def log_message(self, fmt, *args):
            pass

        def end_headers(self):
            # HTTP/1.0 already means this connection ends, but say it: a pooling client that has put its next
            # request on the socket before the close arrives reads a truncated reply instead of opening a new one.
            self.send_header("Connection", "close")
            super().end_headers()

        def parse_request(self):
            """Without an API key, check the Host header (DNS-rebinding protection); a key makes the check moot."""
            if not super().parse_request():
                return False
            host = self.headers.get("Host")
            if svc.api_key or host_allowed(host, svc.host_names, "*" in svc.allowed_hosts):
                return True
            print(f"[server] error: refused Host {host!r} from {self.client_address[0]} "
                  f"(--api-key KEY, or --allowed-host)",
                  flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"Host {host!r} is not allowed (DNS rebinding protection). Reaching the server under this "
                             f"name on purpose? Start the server with --allowed-host NAME, "
                             f"or with --api-key KEY, which turns this check off"}})
            return False

        def _chunked(self) -> bool:
            """The body is sent as Transfer-Encoding: chunked (it wins over a Content-Length, RFC 9112)."""
            te = self.headers.get("Transfer-Encoding", "") or ""
            return te.split(",")[-1].strip().lower() == "chunked"

        def _read(self, n: int) -> bytes:
            """rfile.read with the stalled client named: the handler's timeout (HTTP_BODY_S) turns a connection that
            stopped arriving into a 408 and gives the thread back, instead of holding it for the life of the server."""
            try:
                return self.rfile.read(n)
            except (TimeoutError, OSError) as e:
                self.close_connection = True
                raise BadBody(408, "the request body stopped arriving") from e

        def _readline(self, n: int) -> bytes:
            """rfile.readline under the same deadline."""
            try:
                return self.rfile.readline(n)
            except (TimeoutError, OSError) as e:
                self.close_connection = True
                raise BadBody(408, "the request body stopped arriving") from e

        def _read_chunked(self, limit: int, keep: bool = True) -> bytes:
            """Decode a chunked body: at most `limit` bytes (413 beyond it; the size is checked before a chunk is
            read, so a huge announced chunk is never allocated), 400 for a malformed one. keep=False drops it."""
            parts, total = [], 0
            while True:
                line = self._readline(1025)
                if not line.endswith(b"\n"):
                    raise BadBody(400, "malformed chunked request body")
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise BadBody(400, "malformed chunk size in the request body") from None
                if size < 0:
                    raise BadBody(400, "malformed chunk size in the request body")
                if size == 0:
                    for _ in range(64):                       # the trailers, up to the blank line
                        if self._readline(8193).strip() == b"":
                            break
                    return b"".join(parts)
                total += size
                if total > limit:
                    self.close_connection = True
                    raise BadBody(413, f"the request body is larger than {_size_text(limit)}")
                left = size
                while left > 0:
                    piece = self._read(min(left, 1 << 20))
                    if not piece:
                        raise BadBody(400, "the chunked request body ended early")
                    left -= len(piece)
                    if keep:
                        parts.append(piece)
                if self._read(2) != b"\r\n":
                    raise BadBody(400, "malformed chunked request body")

        def _body(self) -> bytes:
            """The request body, chunked or by Content-Length, at most svc.max_payload bytes."""
            limit = svc.max_payload
            if self._chunked():
                return self._read_chunked(limit)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True
                raise BadBody(413, f"the request body is larger than {_size_text(limit)}")
            return self._read(length)

        def _foreign_page(self) -> bool:
            """Without an API key, refuse a /v1 POST from another site's page: its Origin must be allowed (no Origin
            is fine) and, with one, the body must be JSON."""
            origin = self.headers.get("Origin")
            if svc.api_key or not origin:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), svc.host_names,
                                  [*svc.trusted_origins, *svc.cors_origins]):
                print(f"[server] error: refused a request from web page {origin!r} "
                      f"(--api-key KEY, --allowed-host, --cors-origin)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; start the server with --api-key KEY, "
                                 f"or add the page's host with --allowed-host (or its origin with --cors-origin)"}})
                return True
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def _image_access(self):
            """What this request may name as an image, from its own connection."""
            why = "remote-only" if svc.image_sources.remote_only else remote_reason(self.client_address, self.headers)
            return replace(svc.image_sources, local=not why, why=why, peer=peer_of(self.client_address))

        def _client_cancel(self, stream: bool = False) -> threading.Event:
            """The event set when this request's client hangs up, watched from the first call."""
            if self.cancel is None:
                self.cancel = threading.Event()
                self._watch_client(self.cancel, stream)
            return self.cancel

        def _take_turn(self, stream: bool = False) -> None:
            """Wait for this request's model to be loaded and its turn to come, which may take a swap. A stream gets
            its headers and keep-alives while it waits; a client that leaves gives its place up (ClientGone)."""
            if self.turn is not None:
                return
            self.turn = router.join(self.svc, self.named)
            if not router.wait(self.turn, 0):
                self._wait_turn(stream)
            if self.turn.svc is not self.svc:                # a switch to another config file replaced it
                self.svc = self.turn.svc
                self.svc.request_ctx.path, self.svc.request_ctx.model = request_path(self.path), self.svc.model

        def _wait_turn(self, stream: bool) -> None:
            cancel, beat = self._client_cancel(stream), time.monotonic()
            while not router.wait(self.turn, TURN_POLL_S):
                if cancel.is_set():
                    raise ClientGone
                if stream and time.monotonic() - beat >= QUEUE_BEAT_S:
                    beat = time.monotonic()
                    try:
                        self._sse()
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                    except OSError:
                        raise ClientGone from None

        def _watch_client(self, cancel: threading.Event, stream: bool) -> None:
            """Cancel the request as soon as its client hangs up: a readable socket with nothing to read is EOF (the
            request is fully read, so data is not a hang-up). A client may end only its own side and still read the
            answer, so without a stream the first look comes after 0.5 s."""
            done = self.watch_done = threading.Event()
            sock = self.connection

            def watch():
                if not stream:
                    done.wait(0.5)
                while not done.is_set() and not cancel.is_set():
                    try:
                        readable, _, _ = select.select([sock], [], [], 0.5)
                        if done.is_set():                    # what is there belongs to the connection's next request
                            return
                        gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError):            # socket closed: the request has ended
                        return
                    if gone:
                        cancel.set()
                        return
                    if readable:                             # data stays readable: look again later
                        done.wait(0.5)

            threading.Thread(target=watch, daemon=True, name="client-watch").start()

        def _cors(self):
            """CORS headers, only for /v1/* and a listed origin."""
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in svc.cors_origins:
                allow = "*"
            elif origin and origin in svc.cors_origins:
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            # echo the requested headers: "*" does not cover Authorization
            asked = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers",
                             asked or "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta")
            self.send_header("Access-Control-Max-Age", "600")

        def do_OPTIONS(self):
            # preflights carry no credentials, so no API key check
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _stream_error(self, obj) -> None:
            """An error after the stream's headers went out (a request that waited for a swap), in the API's own form."""
            path = request_path(self.path)
            err = obj.get("error") if isinstance(obj.get("error"), dict) else {"message": str(obj)}
            if path == "/v1/messages":
                data = b"event: error\ndata: " + json.dumps({"type": "error", "error": err}, ensure_ascii=False).encode() + b"\n\n"
            elif path == "/v1/responses":
                data = b"event: error\ndata: " + json.dumps({"type": "error", "code": err.get("code"), "message": err.get("message")},
                                                            ensure_ascii=False).encode() + b"\n\n"
            else:
                data = b"data: " + json.dumps({"error": err}, ensure_ascii=False).encode() + b"\n\ndata: [DONE]\n\n"
            self.wfile.write(data)

        # The error `type` an answer means when it names none; both dialects use these names for these statuses.
        STATUS_TYPE = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_denied_error",
                       404: "not_found_error", 409: "invalid_request_error", 413: "request_too_large",
                       415: "invalid_request_error"}

        def _envelope(self, code: int, obj: dict) -> dict:
            """An error answer in the envelope its own API documents.

            Anthropic's wraps the object in `{"type": "error", ...}` — `_stream_error` has always sent that shape on a
            stream, so a client that reads both got two different bodies for the same failure — and its error object
            carries `param` and `code` beside `type` and `message`, which OpenAI's chat error object documents too.
            A name-less answer (the 404s, the 415) gets the type its status means. Fields are only ever added: a body
            that already carries its envelope, or names its own type, comes back untouched."""
            err = obj.get("error")
            if "type" in obj or not isinstance(err, dict) or "message" not in err:
                return obj                                        # not an error answer, or already in its envelope
            filled = {"type": err.get("type") or self.STATUS_TYPE.get(code, "api_error"), "param": None, "code": None}
            filled.update(err)                                    # what the answer chose wins, a deliberate null too
            shaped = {"error": filled}
            return {"type": "error", **shaped} if request_path(self.path).startswith("/v1/messages") else shaped

        def _json(self, code, obj):
            if code >= 400:
                obj = self._envelope(code, obj)                   # the same envelope whether or not the stream started
            if self.sse_open:
                return self._stream_error(obj)
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self._cors()
            if code == 503 and router.stopper is not None and router.stopper.again:
                self.send_header("Retry-After", str(RESTART_S))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _died(self, e) -> str:
            """An engine error's message; the restart hint applies while the server runs."""
            return str(e) if router.refusing else f"{e}; the next request restarts it"

        def _authorized(self) -> bool:
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if key_matches(given, svc.api_key):
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def do_GET(self):
            path = request_path(self.path)
            if path.startswith("/fonts/"):
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/web/"):
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/permivox":
                if not self._authorized():
                    return
                local = (self._nearby()
                         and self.headers.get("Sec-Fetch-Site", "same-origin") == "same-origin"
                         and not self.headers.get("Origin"))
                if not local or svc.review_dashboard is None or router.settings and router.settings.dashboard_off():
                    self._json(200, {})
                    return
                try:
                    status = svc.review_dashboard.status()
                except Exception:
                    status = {"online": False}
                self._json(200, status)
            elif path == "/metrics":
                if self._authorized():
                    name = parse_qs(urlsplit(self.path).query).get("model", [None])[0]
                    shown = router.shown() if name is None else router.service_for(name)
                    if shown is None:
                        self._json(404, {"error": {"message": "model not found"}})
                    else:
                        self._json(200, router.metrics(shown))
            elif path == "/api/logs":
                if self._authorized():
                    self._logs()
            elif path in PAGES:
                body = (ROOT / "serve" / "web" / PAGES[path]).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/health", "/api/health"):
                shown = router.shown()
                load = shown.load_progress()
                self._json(200, {"status": "ok", "max_context": shown.engine.max_context, "model": shown.model,
                                 "images": shown.vision is not None, "api_key": bool(svc.api_key),
                                 "loaded": shown.loaded(), "loading": shown.loading, "service": "qwada",
                                 "percent": load.get("percent") if load else None, "swap": router.swap_status()})
            elif path == "/status":
                if not self._authorized():                  # it shows the last answer's tail
                    return
                shown = router.shown()
                with shown.status_lock:
                    s = dict(shown.status)
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if s.get("first_token"):
                        s["tokens_per_s"] = round(shown._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(shown._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                self._json(200, s)
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    self._json(200, {"object": "list", "data": router.models()})
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/v1/ram":
                if self._authorized():
                    self._json(200, router.free_ram.view(self._nearby()))
            elif path == "/v1/saved-chats":
                if self._authorized():
                    self._json(200, saved_chats.view(router.services))
            elif path in ("/v1/speedtest", "/v1/speedtest/run", "/v1/speedtest/live"):
                if self._authorized():
                    self._speedtest(path, {"id": parse_qs(urlsplit(self.path).query).get("id", [None])[0]})
            elif path == "/v1/settings":
                if self._authorized():
                    self._settings(parse_qs(urlsplit(self.path).query).get("model", [None])[0])
            elif path == "/slots":
                if self._authorized():
                    shown = router.shown()
                    loaded = not hasattr(shown.engine, "alive") or shown.engine.alive()
                    self._json(200, shown.slot_table()[0] if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, {**router.shown().v1_status(), "models": router.models(), "swap": router.swap_status()})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if not self._authorized():
                return
            path = request_path(self.path)   # clients post /v1/messages?beta=true
            if path.startswith("/v1/") and self._foreign_page():
                return
            if path in ("/unload", "/load") and not self._control_body():
                return
            # own page and JSON only: a form POST from any site must not control the model
            if path in ("/unload", "/load") and not self._own_page("the model can be loaded or unloaded"):
                return
            if path in ("/unload", "/load") and router.refusing:
                self._json(503, {"error": {"type": "server_error", "message": router.refusal}})
                return
            if path == "/unload":                            # unload between requests
                try:
                    r = router.shown().unload()
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/load":                              # load ahead of a request
                self.svc = router.shown()
                try:
                    self._take_turn()
                    self.svc.load()
                    self._json(200, {"status": "loaded"})
                except (GpuBusy, EngineDied) as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                except ClientGone:
                    pass
                finally:
                    self._end_request()
                return
            try:
                req = json.loads(self._body() or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                if path in ("/v1/stop", "/v1/restart"):
                    self._stop(req, path == "/v1/restart")
                    return
                if path.startswith("/v1/speedtest/"):        # its stop too, while other requests are refused
                    if self._own_page("a speed test can be started"):
                        self._speedtest(path, req)
                    return
                if router.refusing:
                    raise EngineDied(router.refusal)
                if path.startswith("/v1/responses/"):        # nothing is stored
                    self._json(404, responses_error_body("this server keeps no responses (stateless); send the "
                                                         "whole conversation to POST /v1/responses", code="not_found"))
                    return
                if path in ("/v1/load", "/v1/unload"):
                    if not self._own_page("the model can be loaded or unloaded"):
                        return
                    target = router.shown() if req.get("model") is None else router.service_for(req["model"])
                    if target is None:
                        self._json(404, {"error": {"message": "model not found"}})
                        return
                    self.svc = target
                    if path == "/v1/unload":
                        result = target.unload()
                        if result == "busy":
                            raise ModelBusy("a request is running or queued")
                    elif target.loading:                 # a load in progress: wait for it like any request
                        self._take_turn()
                        self.svc.load()
                        result = "loaded"
                    else:
                        self._take_turn()                # another model's turn: this load waits for it
                        target = self.svc
                        if not target.fifo.acquire(blocking=False):
                            raise ModelBusy("a request is running or queued")
                        try:
                            with target.status_lock:
                                if target.status.get("busy") or target.status.get("queued"):
                                    raise ModelBusy("a request is running or queued")
                            target.ensure_loaded()
                            target.last_request_at = time.time()
                        finally:
                            target.fifo.release()
                        result = "loaded"
                    self._json(200, {"status": result, **target.v1_status()})
                    return
                if path == "/v1/sleep":                      # now, or the idle time that does it
                    if not self._own_page("the model can be put to sleep"):
                        return
                    if "idle_seconds" in req:
                        seconds = req["idle_seconds"]
                        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 <= seconds < 1e9:
                            raise ValueError("idle_seconds: a number of seconds, 0 for no idle sleep")
                        router.idle_sleep(seconds)
                        if router.settings is not None:
                            router.settings.note("idle-sleep", seconds)
                        print(f"[server] idle sleep {f'after {seconds:g} s' if seconds else 'off'}", flush=True)
                        self._json(200, {"idle_seconds": seconds})
                        return
                    result = router.shown().sleep()
                    if result == "busy":
                        raise ModelBusy("a request is running or queued")
                    self._json(200, {"status": result})
                    return
                if path == "/v1/gpu":                        # reserve the cards against other CUDA programs, or not
                    if not self._own_page("the GPU can be reserved"):
                        return
                    if not isinstance(req.get("reserve"), bool):
                        raise ValueError("reserve: true or false")
                    try:
                        status = router.shown().hide_gpu(req["reserve"])
                        if router.settings is not None:
                            router.settings.note("exclusive-cuda", req["reserve"])
                        self._json(200, {"status": status})
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path == "/v1/settings" or path.startswith("/v1/settings/"):
                    self._change_settings(path, req)
                    return
                if path in ("/v1/ram/free", "/v1/ram/download"):
                    if self._own_page("the RAM can be freed"):
                        do = router.free_ram.free if path == "/v1/ram/free" else router.free_ram.download
                        try:
                            done = do(self._nearby())
                        except OSError as e:
                            raise ValueError(f"RAMMap: {e.strerror or e}") from None
                        self._json(200, done)
                    return
                if path == "/v1/saved-chats/clear":
                    if self._own_page("the saved chats can be deleted"):
                        self._json(200, saved_chats.clear(router.services))
                    return
                if path == "/v1/vram":                       # resize the VRAM reserve
                    if not self._own_page("the VRAM reserve can be changed"):
                        return
                    r = req.get("reserve_mib")
                    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 0):
                        raise ValueError("reserve_mib: a whole number of MiB (0 or more), or null for the start's")
                    try:
                        self._json(200, router.vram(r))
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path == "/v1/chat/completions/loaded":
                    if "model" in req:
                        raise ValueError("the loaded vision route does not accept a model")
                    self.turn = router.join_loaded_vision()
                    if self.turn is None:
                        self._json(503, {"error": {"message": "no ready vision model"}})
                        return
                    self.svc = self.turn.svc
                    self.svc.request_ctx.path = path
                    self.svc.request_ctx.model = self.svc.model
                    try:
                        return self._openai(req)
                    finally:
                        self.svc.request_ctx.path = None
                requested = req.get("model")
                self.named = requested not in (None, "")
                self.svc = router.service_for(requested)
                if self.svc is None:
                    self._unknown_model(path, requested)
                    return
                self.svc.request_ctx.path = path
                self.svc.request_ctx.model = self.svc.model  # always the served name, never the requested one
                if path == "/v1/responses":
                    self._responses(req)
                elif path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                elif path == "/v1/messages/count_tokens":
                    self._count_tokens(req)
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except EngineError as e:                         # the engine failed: not the request's fault
                if path == "/v1/responses":
                    self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                else:
                    self._json(500, {"error": {"type": "server_error", "message": str(e)}})
            except BadBody as e:
                if path == "/v1/responses":
                    self._json(e.status, responses_error_body(str(e)))
                else:
                    self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ValueError as e:
                if path == "/v1/responses":
                    self._json(400, responses_error_body(str(e)))
                elif isinstance(e, ContextOverflow) and path.startswith("/v1/messages"):
                    # Anthropic's own wording first: clients that compact or shorten on it (Claude Code) act
                    self._json(400, {"error": {"type": "invalid_request_error", "message": e.anthropic_text()}})
                else:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ModelBusy as e:
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except (GpuBusy, EngineStarting) as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            except EngineDied as e:                          # before the answer started
                self._json(503, {"error": {"type": "server_error", "message": self._died(e)}})
            except EngineStuck as e:                         # the engine could not be ended
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            except ClientGone:                               # it left while queued
                pass
            except (TypeError, KeyError, IndexError, AttributeError, UnicodeError) as e:
                # a body shape no reader listed: the client is told and the trace stays here. A socket closed
                # without an answer reads as a crash to every SDK and leaves the user nothing to quote.
                traceback.print_exc()
                if not self.sse_open:                        # mid-answer there is no header left to send
                    self._json(400, {"error": {"type": "invalid_request_error",
                                               "message": f"the request body could not be read ({type(e).__name__})"}})
            finally:
                self._end_request()

        def _end_request(self) -> None:
            if self.turn is not None:
                router.leave(self.turn)
                self.turn = None
            if self.watch_done is not None:
                self.watch_done.set()

        def _props(self):
            name = parse_qs(urlsplit(self.path).query).get("model", [None])[0]
            svc = router.shown() if name is None else router.service_for(name)
            if svc is None:
                self._json(404, {"error": {"message": "model not found"}})
                return
            try:
                if not router.multi:
                    svc.wait_load()                          # a load in progress is waited for, not refused
            except (GpuBusy, EngineDied) as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return
            if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in svc.sampling_defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.default_max_tokens or -1
            props = {"default_generation_settings": {"n_ctx": svc.engine.max_context, "params": params},
                     "total_slots": svc.slot_stats()["total"], "model_alias": svc.model, "chat_template": svc.template.source,
                     "modalities": {"vision": svc.vision is not None}, "models_autoload": hasattr(svc.engine, "restart"),
                     "is_sleeping": not svc.loaded()}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "qwada " + str(version)
            self._json(200, props)

        def _control_body(self) -> bool:
            """Read the unused body before replying so the client sees no TCP reset."""
            chunked = self._chunked()
            length = 0
            if not chunked:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._json(400, {"error": {"message": "invalid Content-Length"}})
                    return False
                if not 0 <= length <= CONTROL_BODY_MAX:
                    self._json(413, {"error": {"message": "control request body is limited to 64 KiB"}})
                    return False
            timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(2.0)
                if chunked:
                    self._read_chunked(CONTROL_BODY_MAX, keep=False)
                    complete = True
                else:
                    complete = len(self.rfile.read(length)) == length
            except BadBody as e:
                self._json(e.status, {"error": {"message": f"control request: {e}"}})
                return False
            except OSError:
                complete = False
            finally:
                self.connection.settimeout(timeout)
            if not complete:
                self._json(400, {"error": {"message": "incomplete control request body"}})
            return complete

        def _settings(self, name):
            """GET /v1/settings: the page's draft of a config, seen from a model."""
            try:
                if router.settings is None:
                    raise ValueError("start the server with --config FILE to change settings")
                self._json(200, router.settings.view(name))
            except (ValueError, OSError) as e:
                self._json(400, {"error": {"message": str(e)}})

        def _speedtest(self, path, req):
            """The Speed test page's requests."""
            if router.speedtests is None:
                self._json(400, {"error": {"message": "start the server with --config FILE to test its models"}})
                return
            try:
                self._json(200, router.speedtests.answer(path.removeprefix("/v1/speedtest").strip("/"), req))
            except ModelBusy as e:
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except (ValueError, OSError) as e:
                self._json(400, {"error": {"message": str(e)}})

        def _change_settings(self, path, req):
            """POST /v1/settings: the page's draft of a config, and what is done with it."""
            if not self._own_page("the settings can be changed"):
                return
            if router.settings is None:
                raise ValueError("start the server with --config FILE to change settings")
            do = {"/v1/settings": "edit", **{f"/v1/settings/{x}": x for x in ("preview", "load", "apply", "save")}}.get(path)
            if do is None:
                self._json(404, {"error": {"message": "not found"}})
                return
            try:
                self._json(200, getattr(router.settings, do)(req))
            except OSError as e:
                raise ValueError(f"the config file: {e.strerror or e}") from None

        def _nearby(self) -> bool:
            """Whether the request comes from this machine, and not through a proxy on it."""
            return (loopback_peer(peer_of(self.client_address)) and host_name(self.headers.get("Host")) in LOOPBACK_NAMES
                    and not any(self.headers.get(h) for h in ("Forwarded", "X-Forwarded-For", "X-Real-IP")))

        def _own_page(self, what) -> bool:
            """Require a JSON body and no foreign Origin, so another site's page cannot control the model."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            # Origin must be this server's address or a trusted origin; proxy-added headers prove nothing
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if origin and origin.split("://", 1)[-1] != self.headers.get("Host", "") and \
                    origin not in svc.trusted_origins:
                self._json(403, {"error": {"message": f"{what} only from the server's own page"}})
                return False
            return True

        def _stop(self, req, again: bool):
            """POST /v1/stop, /v1/restart {"now": bool}: refuse new requests and end the server, by default after the running
            ones; then start it again, with its config file as it is now."""
            if not self._own_page(f"the server can be {'restarted' if again else 'stopped'}"):
                return
            now, out = req.get("now", False), {}
            if not isinstance(now, bool):
                raise ValueError("now: true or false")
            if router.stopper is None:
                raise ValueError("this server cannot be stopped over HTTP")
            if again:
                options, out["port"] = router.settings.next_start() if router.settings else ({}, self.server.server_address[1])
                if out["port"] != self.server.server_address[1]:
                    try:
                        socket.create_server(("127.0.0.1", out["port"])).close()
                    except OSError:
                        raise ValueError(f"port {out['port']} is in use") from None
                router.stopper.restart(restart_command(options), now)
            else:
                router.stopper.ask(now)
            router.refuse()
            self._json(200, {"status": "restarting" if again else "stopping", **out, **router.stopper.status()})

        def _logs(self):
            """GET /api/logs?after=<id>&limit=<n>: the newest lines after that id, and the newest id."""
            query = parse_qs(urlsplit(self.path).query)

            def number(name, default):
                try:
                    return max(0, int(query.get(name, [default])[0]))
                except ValueError:
                    return default
            after = number("after", None) if "after" in query else None
            limit = min(number("limit", LOG_FIRST_LINES), LOG_MAX_LINES) if after is None else \
                min(number("limit", LOG_MAX_LINES), LOG_MAX_LINES)
            lines, last = svc.logs.since(after or 0, limit)
            self._json(200, {"lines": lines, "last": last})

        def _sse(self):
            if self.sse_open:
                return
            self.sse_open = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")   # proxies pass each event at once
            self._cors()
            self.end_headers()
            if STREAM_WRITE_TIMEOUT_S > 0:
                try:
                    self.connection.settimeout(STREAM_WRITE_TIMEOUT_S)
                except OSError:
                    pass

        def _unknown_model(self, path, name):
            """404 for a name that serves nothing, in the shape of the API called."""
            anthropic = path.startswith("/v1/messages")
            text = f"model: {name}" if anthropic else f"The model '{name}' does not exist"
            if anthropic:
                self._json(404, {"type": "error", "error": {"type": "not_found_error", "message": text}})
            else:
                self._json(404, responses_error_body(text, "invalid_request_error", "model", "model_not_found"))

        def _openai(self, req):
            messages, tools, kw = openai_to_messages(req)
            tools, force = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)   # a bad choice is a 400 before streaming
            check_format(req.get("response_format"))
            kw.update(self.svc.dialect.format_kwargs(req.get("response_format")))
            self.svc.require_grammar(req.get("response_format"))
            checked_sampling(req)                             # a sampling value out of range is a 400 likewise
            include_usage = checked_stream_options(req)       # and a stream_options that is not an object
            self._take_turn(bool(req.get("stream")))
            self.svc.load()
            req[BIAS_KEY] = checked_bias(req, self.svc.engine)     # a bad logit_bias is a 400 before streaming
            req[GRAMMAR_KEY] = self.svc.grammar_for(tools, req.get("tool_choice"), req.get("tools"),
                                               req.get("response_format"))
            max_new = self.svc.output_limit(req, "max_completion_tokens", "max_tokens")
            self.svc.reasoning_budget(req)                         # a bad value is a 400 before streaming
            stop_strings(req)                                 # likewise a bad stop
            ids, thinking, max_new = self.svc.prepare(messages, tools, kw, max_new, force=force,
                                                 image_access=self._image_access())
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            cancel = self._client_cancel(bool(req.get("stream")))
            chunks = primed(openai_chunks(self.svc, req, ids, thinking, tools, max_new, cancel, force=force,
                                          include_usage=include_usage), ids)
            if not req.get("stream"):
                return self._json(200, openai_collect(chunks))
            self._sse()
            try:
                for c in chunks:
                    if c is None:
                        self.wfile.write(b": keep-alive\n\n")      # SSE comment
                    else:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                cancel.set()                                 # client left: stop the engine
                chunks.close()
            except EngineDied as e:                          # mid-stream
                err = {"error": {"type": "server_error", "message": self._died(e)}}
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except ValueError as e:                          # engine ERR after the stream started: no 400 now
                err = {"error": {"type": "server_error", "message": str(e)}}
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")

        def _responses(self, req):
            """POST /v1/responses (serve/api/responses.py); after the stream starts, errors are response.failed."""
            try:
                ids, thinking, tools, max_new, asm, req, force = self._responses_prepare(req)
            except ResponsesError as e:
                return self._json(e.status, e.body())
            except ModelBusy as e:
                return self._json(409, responses_error_body(str(e), "server_error", code="model_busy"))
            except (GpuBusy, EngineStarting, EngineStuck, EngineDied) as e:
                return self._json(503, responses_error_body(str(e), "server_error", code="server_error"))
            cancel = self._client_cancel(bool(req.get("stream")))

            def events():
                yield from asm.start()
                done = None
                with closing(self.svc.run(ids, thinking, tools, max_new, req, cancel, force=force)) as inference:
                    for kind, x in inference:
                        if kind == "ping":
                            yield None
                        elif kind == "event":
                            yield from asm.feed(x)
                        elif kind == "done":
                            done = x
                if done is not None and done["finish"] != "cancel" and not cancel.is_set():
                    yield from asm.finish(done)

            generation = events()
            try:
                items = primed(generation, ids)
            except EngineError:
                raise
            except ValueError as e:                          # too long for the context: found when the engine counted
                err = ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None)
                return self._json(err.status, err.body())
            if not req.get("stream"):
                try:
                    result = responses_api.collect(items)
                except EngineDied as e:
                    return self._json(503, responses_error_body(self._died(e), "server_error",
                                                                code="server_error"))
                except EngineError as e:                     # the engine failed
                    return self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                except ValueError as e:                      # the engine refused the request
                    err = ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None)
                    return self._json(err.status, err.body())
                return self._json(200, result)
            last = time.monotonic()

            def send(e):
                self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                 json.dumps(e, ensure_ascii=False).encode() + b"\n\n")

            try:
                self._sse()
                for e in items:
                    if e is None:
                        # clients' idle timers count events, not SSE comments: send in_progress every 15 s
                        if time.monotonic() - last >= 15:
                            send(asm.in_progress())
                            last = time.monotonic()
                        else:
                            self.wfile.write(b": keep-alive\n\n")
                    else:
                        send(e)
                        last = time.monotonic()
                    self.wfile.flush()
            except OSError:
                cancel.set()                                 # client left: stop the engine
            except EngineDied as e:                          # mid-stream: response.failed
                self._responses_failed(asm, self._died(e), "server_error", send)
            except ValueError as e:                          # engine ERR after the stream started
                self._responses_failed(asm, str(e), "server_error", send)
            finally:
                try:
                    items.close()
                finally:
                    # A primed replay may never have started if writing the headers failed.
                    generation.close()

        def _responses_failed(self, asm, message, code, send):
            e = asm.failed(message, code)
            try:
                send(e)
                self.wfile.flush()
            except OSError:
                pass

        def _responses_prepare(self, req):
            responses_api.check_request(req)
            messages = responses_api.input_messages(req)
            tools, names, skipped = responses_api.request_tools(req)
            if self.svc.vision is None and any(kind == video_read.READ for *_, kind in names.values()):
                raise ResponsesError("the video_read tool needs image input, and this server was started without --vision",
                                     "tools")
            try:
                tools, force = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)
            except ValueError as e:
                raise ResponsesError(str(e), "tool_choice") from None
            kw = responses_api.template_kwargs(req)
            try:
                check_format(responses_api.text_format(req))
            except ValueError as e:
                raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
            try:
                self.svc.require_grammar(responses_api.text_format(req))
            except ValueError as e:
                raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
            kw.update(self.svc.dialect.format_kwargs(responses_api.text_format(req)))
            req[GRAMMAR_KEY] = self.svc.grammar_for(tools, req.get("tool_choice"), req.get("tools"),
                                               responses_api.text_format(req))
            noted = self.svc.__dict__.setdefault("hosted_tools_noted", set())   # once per tool
            if set(skipped) - noted:
                print(f"[server] warning: /v1/responses ignores hosted tools {', '.join(sorted(set(skipped) - noted))}", flush=True)
                noted.update(skipped)
            try:
                self.svc.reasoning_budget(req)                    # a bad value is a 400 before streaming
            except ValueError as e:
                raise ResponsesError(str(e), "reasoning_budget_tokens") from None
            try:
                checked_sampling(req)
            except ValueError as e:
                raise ResponsesError(str(e), str(e).split(":")[0]) from None
            try:
                stop_strings(req)
            except ValueError as e:
                raise ResponsesError(str(e), "stop") from None
            self._take_turn(bool(req.get("stream")))
            self.svc.load()
            try:
                ids, thinking, max_new = self.svc.prepare(messages, tools, kw,
                                                     self.svc.output_limit(req, "max_output_tokens"), force=force,
                                                     image_access=self._image_access())
            except ResponsesError:
                raise
            except ValueError as e:                          # too long for the context, or an image without vision
                raise ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None) \
                    from None
            _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))
            include = req.get("include") if isinstance(req.get("include"), list) else []
            asm = responses_api.Assembler(req, self.svc.model, len(ids), names,
                                          "reasoning.encrypted_content" in include)
            return ids, thinking, tools, max_new, asm, req, force

        def _count_tokens(self, req):
            """Anthropic's token count: the rendered, tokenized prompt, without running the model."""
            messages, tools, kw = anthropic_to_messages(req, self.svc.anthropic_think_unasked)
            tools, _ = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)   # same 400 as the request itself ("none": no tools)
            stop_strings(req)                                 # same 400 as the request itself
            kw.update(self.svc.dialect.format_kwargs(anthropic_format(req)))
            self._json(200, {"input_tokens": len(self.svc.encode_prompt(messages, tools, kw))})

        def _anthropic(self, req):
            review = None
            if self.svc.local_tool_review:
                review = require_permivox().review_context(req, self.headers.get_all("anthropic-beta", []),
                                                           self.headers.get("X-Claude-Code-Session-Id"))
            messages, tools, kw = anthropic_to_messages(req, self.svc.anthropic_think_unasked)
            tools, force = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)   # "any" / {"type": "tool", "name": N}
            max_new = self.svc.output_limit(req, "max_tokens")
            response_format = anthropic_format(req)            # structured outputs
            kw.update(self.svc.dialect.format_kwargs(response_format))
            try:
                self.svc.require_grammar(response_format)
            except ValueError as e:
                raise ValueError(str(e).replace("response_format json_schema and json_object", "output_config.format json_schema")) from None
            req[GRAMMAR_KEY] = self.svc.grammar_for(tools, req.get("tool_choice"), req.get("tools"), response_format)
            self.svc.reasoning_budget(req)                         # a bad value is a 400 before streaming
            checked_sampling(req)                             # likewise a sampling value out of range
            stop_strings(req)                                 # likewise a bad stop
            self._take_turn(bool(req.get("stream")))
            self.svc.load()
            ids, thinking, max_new = self.svc.prepare(messages, tools, kw, max_new, force=force,
                                                 image_access=self._image_access())
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            cancel = self._client_cancel(bool(req.get("stream")))
            events = primed(anthropic_events(self.svc, req, ids, thinking, tools, max_new, cancel, force=force), ids)
            if review is not None:
                events = review_events(events, self.svc, req, review, cancel)
            if not req.get("stream"):
                return self._json(200, anthropic_collect(events))
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                cancel.set()
                events.close()
            except EngineDied as e:                          # mid-stream: an Anthropic error event
                err = {"type": "error", "error": {"type": "api_error", "message": self._died(e)}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:                          # engine ERR after the stream started
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")

    return Handler


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    request_queue_size = 256      # socketserver's backlog of 5 resets some clients of a burst of simultaneous connections

    router: Router | None = None

    def server_close(self):
        super().server_close()
        if self.router is not None:
            self.router.stop_telemetry()           # serve() started the sampler, so closing the server ends it

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a hang-up needs no stack trace
            super().handle_error(request, client_address)


def serve(target: Service | Router, host="127.0.0.1", port=8080) -> ThreadingHTTPServer:
    router = target if isinstance(target, Router) else Router([target])
    svc = router.front
    svc.host_names = host_names_for(host, svc.allowed_hosts, svc.trusted_origins)
    router.start_telemetry()
    httpd = Server((host, port), make_handler(router))
    httpd.router = router
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
