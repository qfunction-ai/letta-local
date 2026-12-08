"""The request principal and the app-level enforcement.

AuthMiddleware resolves every request to exactly one Principal and stores
it on request.state. This module owns the shape and the app-level check:
any request that reaches a route WITHOUT a principal gets 401, so a
future middleware-order change fails closed instead of letting routes run
unauthenticated. Routes receive the principal explicitly from
request.state — never through a contextvar.
"""

from typing import Literal, Optional

from fastapi import HTTPException, Request


class Principal:
    """Who the request is for. kind is exactly one of:

    - "admin": the server password (X-BARE-PASSWORD or Authorization:
      Bearer), or an insecure-mode start (no password, loopback only);
    - "app": a valid `llapp_` credential (app_id + credential_id). Apps get
      403 on every non-public route until the app-access rounds land;
    - "public": the unauthenticated paths (health, ready, the MCP OAuth
      callback), listed by exact path in the middleware.
    """

    __slots__ = ("kind", "app_id", "credential_id")

    def __init__(self, kind: Literal["admin", "app", "public"], app_id: Optional[str] = None, credential_id: Optional[str] = None):
        self.kind = kind
        self.app_id = app_id
        self.credential_id = credential_id

    def __repr__(self) -> str:
        if self.kind == "app":
            return f"Principal(kind='app', app_id={self.app_id!r}, credential_id={self.credential_id!r})"
        return f"Principal(kind={self.kind!r})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Principal) and (self.kind, self.app_id, self.credential_id) == (other.kind, other.app_id, other.credential_id)


def principal_of(request: Request) -> Optional[Principal]:
    return getattr(request.state, "principal", None)


async def enforce_principal(request: Request) -> Principal:
    """App-level guard (a global dependency): the route must not run
    without a principal. AuthMiddleware is what sets it; this check is
    deliberately independent of that middleware so a middleware-order
    change or removal fails closed."""
    principal = principal_of(request)
    if principal is None:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return principal
