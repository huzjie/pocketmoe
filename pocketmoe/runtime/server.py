"""OpenAI-compatible HTTP server on the standard library.

Endpoints:

    GET  /health                     liveness + estimated throughput
    GET  /metrics                    counters (text, Prometheus-ish)
    GET  /v1/models                  one model, the configured spec
    GET  /v1/plan?ctx=&kv_bits=      the memory plan as JSON
    POST /v1/chat/completions        chat completion, stream=true for SSE

The point of shipping this: an on-device agent harness (Codex, Claude Code,
opencode, ...) speaks this protocol. If your local runtime does not, nothing else
you built matters, because the harness cannot talk to it.

Security posture: binds to 127.0.0.1 by default, no auth, no filesystem access,
body size cap. That is appropriate for a loopback dev server and *not*
appropriate for anything else - which is why the default is loopback.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .. import __version__
from ..core.memory import plan
from .engine import Engine
from .metrics import Metrics
from .stream import chat_chunk, chat_final, done

MAX_BODY = 256 * 1024


def make_handler(engine):
    class Handler(BaseHTTPRequestHandler):
        server_version = "pocketmoe/" + __version__

        def log_message(self, fmt, *args):   # keep the test output quiet
            if getattr(self.server, "verbose", False):
                BaseHTTPRequestHandler.log_message(self, fmt, *args)

        # ---- helpers ----------------------------------------------------
        def _send(self, code, body, ctype="application/json"):
            data = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False, indent=2))

        def _error(self, code, message, kind="invalid_request_error"):
            self._json({"error": {"message": message, "type": kind}}, code)

        # ---- routes -----------------------------------------------------
        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            if path == "/health":
                return self._json({
                    "status": "ok",
                    "version": __version__,
                    "model": engine.cfg.spec.name,
                    "tok_per_s_estimate": round(engine.tok_per_s_estimate(), 3),
                    "device": getattr(engine.cfg.device, "name", None),
                })
            if path == "/metrics":
                return self._send(200, engine.metrics.prometheus(), "text/plain; charset=utf-8")
            if path == "/v1/models":
                return self._json({"object": "list", "data": [{
                    "id": engine.cfg.spec.name, "object": "model",
                    "owned_by": "local",
                    "meta": {"total_params": engine.cfg.spec.reconstructed_total(),
                             "active_params": engine.cfg.spec.active_params_per_token(),
                             "ctx": engine.cfg.spec.max_ctx}}]})
            if path == "/v1/plan":
                qs = parse_qs(parsed.query)
                ctx = int(qs.get("ctx", [engine.cfg.ctx])[0])
                kv_bits = int(qs.get("kv_bits", [engine.cfg.kv_bits])[0])
                p = plan(engine.cfg.spec, engine.cfg.quant, engine.cfg.device,
                         ctx=ctx, kv_bits=kv_bits)
                return self._json(p.describe())
            return self._error(404, "unknown path %s" % path, "not_found")

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path.rstrip("/") != "/v1/chat/completions":
                return self._error(404, "unknown path", "not_found")
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return self._error(400, "empty body")
            if length > MAX_BODY:
                return self._error(413, "body too large")
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except ValueError as exc:
                return self._error(400, "invalid JSON: %s" % exc)
            try:
                return self._chat(body)
            except Exception as exc:                            # noqa: BLE001
                engine.metrics.incr("errors")
                return self._error(500, "%s: %s" % (type(exc).__name__, exc), "server_error")

        def _chat(self, body):
            messages = body.get("messages") or []
            if not isinstance(messages, list) or not messages:
                return self._error(400, "messages must be a non-empty array")
            max_tokens = int(body.get("max_tokens") or 32)
            stream = bool(body.get("stream"))
            prompt = _prompt_tokens(messages)

            if not stream:
                gen = engine.generate(prompt, max_tokens=max_tokens)
                usage = {"prompt_tokens": len(prompt), "completion_tokens": len(gen.tokens),
                         "total_tokens": len(prompt) + len(gen.tokens)}
                return self._json(chat_final(engine.cfg.spec.name, gen.text, usage))

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            def cb(tok):
                try:
                    self.wfile.write(chat_chunk(engine.cfg.spec.name,
                                                {"content": "w%d " % tok}).encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
            gen = engine.generate(prompt, max_tokens=max_tokens, stream_cb=cb)
            self.wfile.write(chat_chunk(engine.cfg.spec.name, {}, "stop").encode("utf-8"))
            self.wfile.write(done().encode("utf-8"))
            self.wfile.flush()
            # No Content-Length on an SSE body: the client learns the stream is
            # over from [DONE], but the socket must still be closed or a client
            # that reads to EOF blocks forever.
            self.close_connection = True

    return Handler


def _prompt_tokens(messages):
    """Hash the prompt into the mock vocabulary - deterministic, no tokenizer."""
    from ..core.rng import fnv1a_32
    text = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
    toks = [fnv1a_32("prompt", i, ch) % 64 for i, ch in enumerate(text[:256])]
    return toks or [0, 1]


def serve(engine=None, host="127.0.0.1", port=8080, verbose=False, block=True):
    engine = engine or Engine()
    server = ThreadingHTTPServer((host, int(port)), make_handler(engine))
    server.verbose = verbose
    server.daemon_threads = True
    if block:
        print("pocketmoe serving %s on http://%s:%d" % (engine.cfg.spec.name, host, port))
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return None
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def serve_background(engine=None, port=0):
    """Bind an ephemeral port and return (server, port). Used by tests."""
    engine = engine or Engine()
    server = ThreadingHTTPServer(("127.0.0.1", int(port)), make_handler(engine))
    server.verbose = False
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]
