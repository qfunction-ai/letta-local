"""Key sink for scripts/smoke/endpoint_key_witness.sh (reviewer-authored, v0.16.42 K-8).

Listens on two ports and records every request it receives. In the witness, the first port is the
server's configured OpenAI base (OPENAI_BASE_URL) and the second stands in for an endpoint the server
did not configure. Each request is appended to the log as one JSON line: port, method, path, all
headers, and a bounded request body (the first K8_SINK_BODY_MAX bytes, default 2048 — content left
for an endpoint is observable even without an Authorization header). Only the witness's own canary
values ever reach it.

Answers: GET .../models -> one model; POST .../embeddings -> zero vectors (1536 dims); else 400.

Environment: K8_SINK_PORTS (default "8080,8081"), K8_SINK_LOG (default /tmp/key_sink.jsonl).
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG = os.environ.get("K8_SINK_LOG", "/tmp/key_sink.jsonl")
PORTS = [int(p) for p in os.environ.get("K8_SINK_PORTS", "8080,8081").split(",")]
BODY_MAX = int(os.environ.get("K8_SINK_BODY_MAX", "2048"))
LOCK = threading.Lock()


class Sink(BaseHTTPRequestHandler):
    def _record(self):
        chunked = "chunked" in (self.headers.get("Transfer-Encoding") or "").lower()
        length = 0 if chunked else int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        line = {
            "port": self.server.server_address[1],
            "method": self.command,
            "path": self.path,
            "headers": {k.lower(): v for k, v in self.headers.items()},
        }
        if chunked:
            # a chunked request has no readable Content-Length: mark it so the
            # body check still sees that content-shaped data arrived
            line["body"] = "<chunked>"
        elif body:
            # bounded body: content left for an endpoint must be observable
            # even when the request carries no Authorization header (adv L-2)
            line["body"] = body[:BODY_MAX].decode("utf-8", errors="replace")
        with LOCK, open(LOG, "a") as f:
            f.write(json.dumps(line) + "\n")
        return body

    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._record()
        if self.path.split("?")[0].rstrip("/").endswith("/models"):
            self._send(
                200,
                {"object": "list", "data": [{"id": "k8-model", "object": "model", "created": 0, "owned_by": "k8", "context_length": 8192}]},
            )
        else:
            self._send(404, {"error": {"message": "k8 sink: not found"}})

    def do_POST(self):
        body = self._record()
        if self.path.split("?")[0].rstrip("/").endswith("/embeddings"):
            try:
                inputs = json.loads(body or b"{}").get("input") or []
            except ValueError:
                inputs = []
            if isinstance(inputs, str):
                inputs = [inputs]
            data = [{"object": "embedding", "index": i, "embedding": [0.0] * 1536} for i in range(len(inputs))]
            self._send(200, {"object": "list", "data": data, "model": "k8", "usage": {"prompt_tokens": 0, "total_tokens": 0}})
        else:
            self._send(400, {"error": {"message": "k8 sink", "type": "invalid_request_error"}})

    def log_message(self, *args):
        pass


def main():
    for port in PORTS:
        server = ThreadingHTTPServer(("0.0.0.0", port), Sink)
        threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"key sink listening on {PORTS}, log {LOG}", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main()
