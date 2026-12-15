"""The checkpoint as an OpenAI-compatible chat endpoint on localhost, for Harbor's terminus-2 to call through its own
LiteLLM, as it calls any provider. Every request goes through the family client's submit and poll, so the
fast judge's engine per GPU, the template's rendering and the checkpoint's own sampling apply exactly as in every
other judge of the family:

- each request is a Request with the episode's item id (`harness_item` in the body, which terminus-2 sends through its
  llm_call_kwargs), so its seed is the client's (sample_seed over the run's seed, the item and the call's index);
- the sampling is the checkpoint's own (generation_config.json, as the client reads it); a temperature in the request
  is recorded and not applied;
- the context rule is the TerminalWorld runner's: a request whose prompt leaves less than the protocol's
  max_new_tokens in the context is refused with OpenAI's context-length error, which LiteLLM reads as a context-window
  error, so terminus-2 summarizes as it does against any provider;
- a reply cut at its length comes back with finish_reason "length", which terminus-2 handles as its own;
- every engine access is in one thread (submit, then poll, in a loop), so requests decode together as they arrive;
- once the engine fails, every waiting and later call gets a server error, and `failed` holds the error: the pass is
  then not the checkpoint's, and the benchmark raises instead of scoring it.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from evaluation.contracts import Request


class Endpoint:
    """One engine thread and one HTTP server; start() returns the base URL, stop() ends both."""

    def __init__(self, model: Any, protocol: Any) -> None:
        self.model, self.protocol = model, protocol
        self.inbox: queue.Queue = queue.Queue()
        self.stopping = threading.Event()
        self.failed: str | None = None
        self.server: ThreadingHTTPServer | None = None
        self.lock = threading.Lock()
        self.stats: Counter = Counter()
        self.temperatures: Counter = Counter()  # what the harness asked for, recorded, never applied
        self.per_item: dict[str, dict[str, int]] = {}

    # ---- the engine thread -------------------------------------------------------------------
    def _loop(self) -> None:
        waiting: dict[str, tuple[threading.Event, dict]] = {}
        try:
            while not self.stopping.is_set():
                moved = False
                while True:
                    try:
                        request, done, box = self.inbox.get_nowait()
                    except queue.Empty:
                        break
                    moved = True
                    effective = self.model.effective(self.protocol)
                    prompt_tokens = len(self.model.render(request, effective))
                    room = min(self.protocol.max_new_tokens, effective.max_new_tokens)
                    box["prompt_tokens"] = prompt_tokens
                    if prompt_tokens + room > self.model.max_model_len:
                        box["refused"] = (f"This model's maximum context length is {self.model.max_model_len} "
                                          f"tokens. However, your messages resulted in {prompt_tokens} tokens and "
                                          f"{room} are kept for the reply. Please reduce the length of the messages.")
                        done.set()
                        continue
                    waiting[self.model.submit(request, self.protocol)] = (done, box)
                if self.model.pending():
                    for engine_id, output in self.model.poll():
                        done, box = waiting.pop(engine_id)
                        box["output"] = output
                        done.set()
                    moved = True
                if not moved:
                    time.sleep(0.005)
        except BaseException as error:  # noqa: BLE001  the engine failing ends the pass: every waiting call learns it
            self.failed = f"{type(error).__name__}: {error}"[:1000]
            for done, box in waiting.values():
                box["error"] = self.failed
                done.set()
            while True:  # and so does anything already queued
                try:
                    _, done, box = self.inbox.get_nowait()
                except queue.Empty:
                    break
                box["error"] = self.failed
                done.set()

    # ---- one chat completion -----------------------------------------------------------------
    def complete(self, body: dict) -> tuple[int, dict]:
        """(HTTP status, response body) for one /chat/completions request."""
        if self.failed:
            return 500, {"error": {"message": f"the engine failed: {self.failed}", "type": "server_error"}}
        item = str(body.get("harness_item") or "")
        if not item:
            return 400, {"error": {"message": "harness_item is required: the episode's item id, which seeds the request",
                                   "type": "invalid_request_error"}}
        messages = tuple({"role": m["role"], "content": m.get("content") or ""} for m in body.get("messages") or ())
        if "temperature" in body:
            with self.lock:
                self.temperatures[str(body["temperature"])] += 1
        done, box = threading.Event(), {}
        self.inbox.put((Request(id=item, messages=messages), done, box))
        done.wait()
        if "error" in box:
            return 500, {"error": {"message": f"the engine failed: {box['error']}", "type": "server_error"}}
        if "refused" in box:
            with self.lock:
                self.stats["refused_for_context"] += 1
            return 400, {"error": {"message": box["refused"], "type": "invalid_request_error",
                                   "code": "context_length_exceeded"}}
        output = box["output"]
        finish = "length" if output.finish == "length" else "stop"
        with self.lock:
            self.stats["calls"] += 1
            self.stats["decoded_tokens"] += output.n_tokens
            self.stats[f"finish_{finish}"] += 1
            mine = self.per_item.setdefault(item, Counter())
            mine["calls"] += 1
            mine["decoded_tokens"] += output.n_tokens
        message: dict[str, Any] = {"role": "assistant", "content": output.text}
        if output.reasoning:
            message["reasoning_content"] = output.reasoning
        return 200, {
            "id": f"judge-{self.stats['calls']}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "checkpoint"),
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": box["prompt_tokens"], "completion_tokens": output.n_tokens,
                      "total_tokens": box["prompt_tokens"] + output.n_tokens},
        }

    # ---- lifecycle ---------------------------------------------------------------------------
    def start(self) -> str:
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802  the http.server name
                length = int(self.headers.get("Content-Length", "0"))
                try:
                    status, reply = endpoint.complete(json.loads(self.rfile.read(length)))
                except Exception as error:  # noqa: BLE001  a malformed request is the caller's error
                    status, reply = 400, {"error": {"message": f"{type(error).__name__}: {error}"[:500],
                                                    "type": "invalid_request_error"}}
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        threading.Thread(target=self._loop, name="engine", daemon=True).start()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, name="endpoint", daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def stop(self) -> None:
        self.stopping.set()
        if self.server is not None:
            self.server.shutdown()

    def describe(self) -> dict[str, Any]:
        return {**dict(self.stats), "requested_temperatures": dict(self.temperatures), "failed": self.failed}
