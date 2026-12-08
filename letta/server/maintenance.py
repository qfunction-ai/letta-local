"""v0.16.44: the maintenance responder for encryption-key failures.

When startup.sh's deployment preflight stops with the key-mismatch or the
ambiguous-secrets code, the container must stay UP (so `docker exec …
letta …` works for recovery) without starting the collector or the server.
This module serves that state in the foreground on $HOST:$PORT.

STDLIB ONLY — it must not import the letta package: it runs in a
container whose Python environment is healthy but whose configuration is
not.

Every path answers 503 with the same JSON body:

    {"status": "maintenance", "reason": "key_mismatch"|"ambiguous_secrets"}

No secrets, no row data, no other endpoints. The startup log line (and the
log line emitted here) carries the recovery order:

    1. run `letta secrets reencrypt --apply --yes` with the current key
       (rows that decrypt are marked);
    2. only rows that still fail are treated as plaintext:
       `letta secrets reencrypt --apply --treat-ambiguous-as-plaintext --yes`;
    3. restart — the preflight then writes the key check row.
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REASON_KEY_MISMATCH = "key_mismatch"
REASON_AMBIGUOUS_SECRETS = "ambiguous_secrets"

RECOVERY_ORDER = (
    "Recovery: (1) run `letta secrets reencrypt --apply --yes` with the current key — rows that "
    "decrypt are marked; (2) only rows that still fail are treated as plaintext: "
    "`letta secrets reencrypt --apply --treat-ambiguous-as-plaintext --yes`; (3) restart, so the "
    "deployment preflight writes the key check row."
)


def _build_handler(reason: str) -> type:
    body = json.dumps({"status": "maintenance", "reason": reason}).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        server_version = "LettaMaintenance/1.0"

        def _respond(self) -> None:
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = _respond
        do_POST = _respond
        do_PUT = _respond
        do_PATCH = _respond
        do_DELETE = _respond
        do_HEAD = _respond
        do_OPTIONS = _respond

        def log_message(self, fmt: str, *args) -> None:
            pass  # quiet: the responder logs one startup line, not per-request noise

    return Handler


def run_maintenance_server(host: str, port: int, reason: str) -> None:
    """Serve the maintenance state in the foreground. Never returns."""
    import logging

    logger = logging.getLogger("letta.server.maintenance")
    server = ThreadingHTTPServer((host, port), _build_handler(reason))
    logger.info("maintenance mode active (reason: %s); serving 503 on http://%s:%d", reason, host, port)
    logger.info(RECOVERY_ORDER)
    server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the maintenance 503 state in the foreground (stdlib only).")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8283)
    parser.add_argument("--reason", required=True, choices=[REASON_KEY_MISMATCH, REASON_AMBIGUOUS_SECRETS])
    args = parser.parse_args()
    run_maintenance_server(args.host, args.port, args.reason)


if __name__ == "__main__":
    main()
