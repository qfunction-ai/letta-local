"""AuthMiddleware: resolves every request to exactly one Principal.

Replaces CheckPasswordMiddleware (kept its bytes-compare helper and the
A-9 bytes behaviour). request.state.principal is exactly one of:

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

import hmac

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from letta.server.rest_api.principal import Principal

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


class AuthMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, password: str, insecure: bool = False):
        super().__init__(app)
        self.password = password
        self.insecure = insecure
        # v0.16.42 A-9: compare bytes, not str. hmac.compare_digest raises TypeError on a str with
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
                    return JSONResponse(content={"detail": "Unauthorized"}, status_code=401)
                request.state.principal = Principal(kind="app", app_id=row.app_id, credential_id=row.id)
                # mounts (static files) never run route dependencies, so the
                # app principal must be refused here on any path outside the
                # API prefixes — the scope dependency cannot see them
                if not request.url.path.startswith(("/v1/", "/latest/")):
                    return JSONResponse(content={"detail": "app credential is not accepted outside the API"}, status_code=403)
                return await call_next(request)

        return JSONResponse(
            content={"detail": "Unauthorized"},
            status_code=401,
        )
