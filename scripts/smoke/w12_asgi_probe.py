"""A REAL uvicorn, with Letta's OWN logging configuration, and an
ASGI application that raises.

The point: uvicorn's own handler must not be installed (the server
passes log_config=None), and the exception's MESSAGE must not reach
the log - only its type and its frames.

This runs INSIDE the image, so it is the shipped code and the shipped
configuration.
"""

import logging
import os
import sys

import uvicorn

# Letta's configuration, applied exactly as the server applies it
from letta.log import DEVELOPMENT_LOGGING, apply_the_exception_rule_everywhere  # noqa: E402

logging.config.dictConfig(DEVELOPMENT_LOGGING)
apply_the_exception_rule_everywhere()

MARKER = "MARKER-THE-EXCEPTION-MESSAGE-MUST-NOT-REACH-THE-LOG"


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
    await send({"type": "http.response.body", "body": b"ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PROBE_PORT", "8298"))
    # the SAME call the server makes: log_config=None, so uvicorn does
    # not install a handler of its own
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=port,
        log_config=None,
        access_log=False,
    )
