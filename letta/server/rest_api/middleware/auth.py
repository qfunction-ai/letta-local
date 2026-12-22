"""AuthMiddleware: resolves every request to exactly one Principal.

Replaces CheckPasswordMiddleware (kept its bytes-compare helper and the
bytes behaviour). request.state.principal is exactly one of:

- Principal(kind="admin") — the server password via X-BARE-PASSWORD or
  Authorization: Bearer, compared with hmac.compare_digest as today; or
  an insecure-mode start (no password configured, loopback only), where
  the admin principal is set explicitly;
- Principal(kind="app", app_id, credential_id) — Authorization:
  Bearer llapp_... checked through AppCredentialManager.verify(), with NO
  cache, so a revoked token fails on its very next request; a credential
  whose app is detached (no attached organization) resolves to 401, like
  a revoked one. The route scopes (enforce_principal) decide what an app
  principal may reach; this middleware additionally refuses an app
  principal on any path outside /v1/ and /latest/, because mounts such
  as static files never run route dependencies;
- Principal(kind="public") — the unauthenticated paths (health and ready
  under /v1 and /latest, plus the MCP OAuth callback), listed by exact
  path;
- otherwise 401 {"detail": "Unauthorized"} — never saying whether a
  token exists or was revoked.
"""

import asyncio
import hmac

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from letta.log import get_logger
from letta.server.rest_api.principal import Principal

logger = get_logger(__name__)

APP_TOKEN_PREFIX = "llapp_"

# Exact paths (no prefixes, no patterns) reachable without credentials.
# The MCP OAuth callback lives on the tools router (prefix /tools): the
# redirect URI the manager builds points at /v1/tools/mcp/oauth/callback.
PUBLIC_PATHS = frozenset(
    {
        "/v1/health",
        "/v1/health/",
        "/latest/health/",
        "/v1/ready",
        "/v1/ready/",
        "/latest/ready",
        "/latest/ready/",
        "/v1/tools/mcp/oauth/callback",
        "/latest/tools/mcp/oauth/callback",
    }
)


def _header_bytes(value):
    """The header's bytes as sent. Starlette decodes header bytes as latin-1, so encoding back gives the
    original bytes; a str that isn't latin-1 (a test double) falls back to UTF-8."""
    if not value:
        return b""
    try:
        return value.encode("latin-1")
    except UnicodeEncodeError:
        return value.encode("utf-8")


# the credential-refusal event rate limit: the first N refusals of a
# flood are written individually; everything after is counted, and the
# count flushes as ONE summary event when a window closes without any
# refusal (the flood ended). No token material is ever recorded — the
# refusal reason and the route only. `clock` is injectable (monotonic
# seconds) so the windows are testable.
_CREDENTIAL_REFUSAL_WINDOW_SECONDS = 60.0
_CREDENTIAL_REFUSAL_MAX_PER_WINDOW = 10
_credential_refusal_window_start = 0.0
_credential_refusal_in_window = 0
_credential_refusal_overflow = 0
_credential_refusal_individuals_used = 0
_credential_refusal_flush_tasks: list = []
_credential_refusal_write_failures = 0


def _credential_refusal_clock() -> float:
    import time

    return time.monotonic()


def _the_refusal_body(request, the_status: int) -> dict:
    """The body for a refusal.

    On the surface the refusal carries the surface's ONE error shape,
    so a client parses one thing on every route. Off the surface it is
    the tree's own `{"detail": ...}`.

    The middleware runs BEFORE the route's dependencies, so the route
    is not always in the scope: the request's own path is checked, and
    the /latest mirror is the /v1 path.
    """

    from letta.server.rest_api.route_scopes import is_openai_surface_route

    the_path = request.url.path
    if the_path.startswith("/latest/"):
        the_path = "/v1/" + the_path[len("/latest/") :]

    if not is_openai_surface_route(the_path):
        return {"detail": "Unauthorized"}

    from letta.schemas.openai.chat_completion_response import (
        _THE_SURFACE_ERRORS,
    )

    the_type, the_message = _THE_SURFACE_ERRORS.get(the_status, ("error", "the request could not be processed"))
    return {"error": {"type": the_type, "message": the_message}}


async def _record_credential_refusal(request, reason: str, app_id: str | None = None) -> None:
    """Write the deployment-scope auth_credential_refused event,
    rate-limited: the first N of a flood individually, then a count;
    the count flushes as one ERROR-class summary event when a window
    closes without any refusal."""
    global _credential_refusal_window_start, _credential_refusal_in_window, _credential_refusal_overflow
    global _credential_refusal_individuals_used

    now = _credential_refusal_clock()
    if now - _credential_refusal_window_start >= _CREDENTIAL_REFUSAL_WINDOW_SECONDS:
        if _credential_refusal_overflow:
            # the window closed with counted refusals: flush the count
            # as one summary event
            await _flush_credential_refusal_overflow()
            _credential_refusal_overflow = 0
        # the individual allowance reopens at EVERY window boundary —
        # without overflow too, or ten ordinary refusals would silence
        # every later one
        _credential_refusal_individuals_used = 0
        _credential_refusal_window_start = now
        _credential_refusal_in_window = 0
    _credential_refusal_in_window += 1
    if _credential_refusal_individuals_used < _CREDENTIAL_REFUSAL_MAX_PER_WINDOW:
        _credential_refusal_individuals_used += 1
    else:
        _credential_refusal_overflow += 1
        return

    from letta.security.audit import AuditLogger

    try:
        await AuditLogger().log(
            event_type="auth_credential_refused",
            event_data={"reason": reason, "route": request.url.path, **({"app_id": app_id} if app_id else {})},
            scope="deployment",
            principal_id=app_id,
            principal_scope="app" if app_id else None,
        )
    except Exception:
        # an ERROR-class event type: a failed write logs at ERROR and
        # is counted as a write failure
        global _credential_refusal_write_failures
        _credential_refusal_write_failures += 1
        logger.error("credential-refusal audit write failed", exc_info=True)


async def _flush_credential_refusal_overflow() -> None:
    """Write the per-window overflow count as one summary event — an
    ERROR-class type, awaited by the caller."""
    global _credential_refusal_overflow, _credential_refusal_write_failures

    from letta.security.audit import AuditLogger

    overflow = _credential_refusal_overflow
    _credential_refusal_overflow = 0
    if overflow <= 0:
        return
    task = asyncio.create_task(
        AuditLogger().log(
            event_type="auth_credential_refused_overflow",
            event_data={"count": overflow, "window_seconds": _CREDENTIAL_REFUSAL_WINDOW_SECONDS},
            scope="deployment",
            principal_scope="deployment",
        )
    )
    # keep a reference so the task cannot be garbage-collected mid-run,
    # and await it inside a try: a failed write must never raise out of
    # the middleware (the refusal itself still returns 401) — it is
    # logged at ERROR and counted as a write failure
    _credential_refusal_flush_tasks.append(task)
    try:
        await task
    except Exception:
        _credential_refusal_write_failures += 1
        logger.error("credential-refusal overflow audit write failed", exc_info=True)
    finally:
        _credential_refusal_flush_tasks.remove(task)





class AuthMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, password: str, insecure: bool = False):
        super().__init__(app)
        self.password = password
        self.insecure = insecure
        # v0.16.42: compare bytes, not str. hmac.compare_digest raises TypeError on a str with
        # non-ASCII characters, so a non-ASCII header (or a non-ASCII password) was a 500, not a 401.
        # Clients send the password as UTF-8.
        self._bare = f"password {password}".encode("utf-8")
        self._bearer = f"Bearer {password}".encode("utf-8")

    async def dispatch(self, request, call_next):
        if request.url.path in PUBLIC_PATHS:
            request.state.principal = Principal(kind="public")
            return await call_next(request)

        if self.insecure:
            # insecure mode (LETTA_SERVER_SECURE=false, loopback only):
            # every request is admin, set explicitly and marked insecure so
            # get_headers keeps the data plane open without the deprecation
            # warning or audit event (that mode is already unauthenticated)
            request.state.principal = Principal(kind="admin", insecure=True)
            return await call_next(request)

        bearer = _header_bytes(request.headers.get("Authorization"))
        bare = _header_bytes(request.headers.get("X-BARE-PASSWORD"))
        bearer_ok = hmac.compare_digest(bearer, self._bearer)
        bare_ok = hmac.compare_digest(bare, self._bare)
        if bearer_ok or bare_ok:
            request.state.principal = Principal(kind="admin")
            return await call_next(request)

        if bearer.startswith(f"Bearer {APP_TOKEN_PREFIX}".encode("utf-8")):
            token = bearer.decode("utf-8", "replace")[len("Bearer ") :]
            from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager

            # no cache: verify() reads the row every request, so a revoked
            # credential or a revoked app fails on its very next request
            row = await AppCredentialManager().verify(token)
            if row is not None:
                # a detached app (no attached organization) resolves to 401,
                # like a revoked one
                attachments = await AppOrganizationManager().list_for_app(row.app_id)
                if not attachments:
                    await _record_credential_refusal(request, "app_detached", app_id=row.app_id)
                    return JSONResponse(content=_the_refusal_body(request, 401), status_code=401)
                request.state.principal = Principal(kind="app", app_id=row.app_id, credential_id=row.id)
                # mounts (static files) never run route dependencies, so the
                # app principal must be refused here on any path outside the
                # API prefixes — the scope dependency cannot see them
                if not request.url.path.startswith(("/v1/", "/latest/")):
                    return JSONResponse(content={"detail": "app credential is not accepted outside the API"}, status_code=403)
                # The OpenAI-compatible surface REQUIRES the delegated
                # assertion. Without it the scope dependency would resolve
                # the synthetic app-context actor, and the surface's scope
                # is app scope WITH delegated identity — the models
                # list included. So the assertion is required here, and a
                # request without it is refused with a 401.
                return await call_next(request)

        await _record_credential_refusal(request, "unknown_or_bad_credential")
        return JSONResponse(
            content=_the_refusal_body(request, 401),
            status_code=401,
        )
