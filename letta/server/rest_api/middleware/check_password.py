import hmac

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


def _header_bytes(value):
    """The header's bytes as sent. Starlette decodes header bytes as latin-1, so encoding back gives the
    original bytes; a str that isn't latin-1 (a test double) falls back to UTF-8."""
    if not value:
        return b""
    try:
        return value.encode("latin-1")
    except UnicodeEncodeError:
        return value.encode("utf-8")


class CheckPasswordMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, password: str):
        super().__init__(app)
        self.password = password
        # v0.16.42 A-9: compare bytes, not str. hmac.compare_digest raises TypeError on a str with
        # non-ASCII characters, so a non-ASCII header (or a non-ASCII password) was a 500, not a 401.
        # Clients send the password as UTF-8.
        self._bare = f"password {password}".encode("utf-8")
        self._bearer = f"Bearer {password}".encode("utf-8")

    async def dispatch(self, request, call_next):
        # Exclude health/readiness probe endpoints from password protection
        if request.url.path in {
            "/v1/health",
            "/v1/health/",
            "/latest/health/",
            "/v1/ready",
            "/v1/ready/",
            "/latest/ready",
            "/latest/ready/",
        }:
            return await call_next(request)

        bare_ok = hmac.compare_digest(_header_bytes(request.headers.get("X-BARE-PASSWORD")), self._bare)
        bearer_ok = hmac.compare_digest(_header_bytes(request.headers.get("Authorization")), self._bearer)
        if bare_ok or bearer_ok:
            return await call_next(request)

        return JSONResponse(
            content={"detail": "Unauthorized"},
            status_code=401,
        )
