"""A REAL uvicorn, with Letta's OWN logging configuration, and an ASGI
application that raises.

The point: uvicorn's own handler must not be installed (the server
passes log_config=None), and the exception's MESSAGE must not reach
the log - only its type and its frames.

This runs INSIDE the image, so it is the shipped code and the shipped
configuration. It makes the request ITSELF (in a thread), so the
exception is really raised and really logged.
"""

import logging
import logging.config
import os
import threading
import time
import urllib.request

import uvicorn

# Letta's configuration, applied exactly as the server applies it
from letta.log import DEVELOPMENT_LOGGING, apply_the_exception_rule_everywhere  # noqa: E402

logging.config.dictConfig(DEVELOPMENT_LOGGING)
apply_the_exception_rule_everywhere()

MARKER = "MARKER-THE-EXCEPTION-MESSAGE-MUST-NOT-REACH-THE-LOG"
PORT = int(os.environ.get("PROBE_PORT", "8298"))


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    if scope["type"] == "http" and scope["path"] == "/the-boom-route":
        # the exception's MESSAGE carries the marker
        raise RuntimeError(MARKER)
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
    await send({"type": "http.response.body", b"body": b"ok"})


def _make_the_request():
    """The request that raises, from another thread."""
    time.sleep(2)
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/the-boom-route", timeout=10)
    except Exception:
        pass
    # and the check, on the log
    time.sleep(1)
    print("=== the marker in the log ===", flush=True)
    root = logging.getLogger()
    handlers = root.handlers
    print("the handlers on the root:", [type(h).__name__ for h in handlers], flush=True)
    for handler in handlers:
        print("the filters on it:", [type(f).__name__ for f in handler.filters], flush=True)
    os._exit(0)


if __name__ == "__main__":
    threading.Thread(target=_make_the_request, daemon=True).start()
    # the SAME call the server makes: log_config=None, so uvicorn does
    # not install a handler of its own
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=PORT,
        log_config=None,
        access_log=False,
    )
