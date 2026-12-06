"""Run/job completion callback dispatch — the ONE place that POSTs to a
user-supplied callback URL.

The URL is chosen by the user, so it goes through the shared egress
guard (guarded_mcp_http_client): scheme/name/literal-IP validation,
resolution, per-address checks, connection pinning, same-origin-only
redirects, ENT-1 proxy rules. The result stored on the run/job carries
NO oracle about internal addresses:

- the guard refusing (MCPRequestBlocked / ValueError) stores only
  "callback not sent: destination not allowed by the egress policy",
  with no status code — a blocked destination and an unanswered one
  are indistinguishable to the caller;
- a NAME-RESOLUTION failure (socket.gaierror, or the resolver's other
  OSErrors — raised directly or wrapped by httpx) reads exactly the
  same: which internal names exist must not be probeable from outside
  (a resolvable internal name and a refused one are indistinguishable);
- any other failure stores only "callback failed: <ExceptionClassName>"
  — no URL, no exception message (a ConnectError's text can carry the
  URL, userinfo and query);
- a status code is stored only when the request was actually sent to
  an allowed destination.

Logs carry the owner id and the display form of the URL
(_url_for_span: scheme://host[:port]/path — never userinfo or query).
"""

import socket

import httpx

from letta.helpers.datetime_helpers import get_utc_time
from letta.log import get_logger
from letta.otel.tracing import _url_for_span, log_event
from letta.services.mcp import http_guard
from letta.services.mcp.http_guard import MCPRequestBlocked

logger = get_logger(__name__)

_NOT_ALLOWED = "callback not sent: destination not allowed by the egress policy"


def _is_resolution_failure(exc: BaseException) -> bool:
    """True when the exception chain (raised directly or wrapped by
    httpx's ConnectError etc.) bottoms out in a name-resolution
    failure: socket.gaierror, or the resolver's other OSErrors."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, socket.gaierror):
            return True
        if isinstance(exc, OSError) and not isinstance(exc, (ConnectionError, TimeoutError)):
            # gaierror IS an OSError; the resolver's other failures
            # (e.g. a refusal from the resolver transport) surface as
            # bare OSErrors with no errno-driven subclass
            if type(exc) is OSError:
                return True
        exc = exc.__cause__ or exc.__context__
    return False


async def dispatch_callback(url: str, payload: dict, *, owner: str) -> dict:
    """POST payload to the user-supplied url through the egress guard.

    Returns {"callback_sent_at"} plus at most one of
    {"callback_status_code"} (the request reached an allowed destination)
    or {"callback_error"} ("not allowed" with no status code, or
    "callback failed: <ExceptionClassName>" with no URL and no message).
    """
    callback_sent_at = get_utc_time().replace(tzinfo=None)
    result: dict = {"callback_sent_at": callback_sent_at}

    logger.info(f"Dispatching callback for {owner} to {_url_for_span(url)}")
    try:
        # through the module attribute (not a from-import binding): tests
        # patch guard.guarded_mcp_http_client, and this must see the patch
        async with http_guard.guarded_mcp_http_client(timeout=httpx.Timeout(5.0)) as client:
            log_event("POST callback dispatched")
            resp = await client.post(url, json=payload)
            log_event("POST callback finished")
            result["callback_status_code"] = resp.status_code
    except MCPRequestBlocked:
        logger.info(f"Callback for {owner} refused by the egress policy")
        result["callback_error"] = _NOT_ALLOWED
    except ValueError:
        # the guard's validation helpers raise plain ValueError subclasses
        # for disallowed destinations too
        logger.info(f"Callback for {owner} refused by the egress policy")
        result["callback_error"] = _NOT_ALLOWED
    except Exception as e:
        if _is_resolution_failure(e):
            # a name that does not resolve reads exactly like a refused
            # destination: no DNS-existence oracle
            logger.info(f"Callback for {owner} not sent: destination did not resolve")
            result["callback_error"] = _NOT_ALLOWED
        else:
            # no URL, no exception message — only the class name
            logger.warning(f"Callback for {owner} failed: {type(e).__name__}")
            result["callback_error"] = f"callback failed: {type(e).__name__}"

    return result
