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
    without a principal, and the matched route's scope decides who may
    pass. AuthMiddleware is what sets the principal; this check is
    deliberately independent of that middleware so a middleware-order
    change or removal fails closed.

    - public: any principal, including none was refused above (public
      routes always carry at least the public principal);
    - admin: the admin principal only — an app principal gets 403;
    - app and app_no_user: the admin principal passes this round; an app
      principal still gets 403 (app access is not enabled yet);
    - unclassified (no registry entry): 403 for everyone, admin included —
      fail closed so a new router cannot silently inherit an access level;
    - not an API route at all (a mount such as static files): admin only,
      as today.
    """
    principal = principal_of(request)
    if principal is None:
        raise HTTPException(status_code=401, detail="Unauthorized")

    from letta.server.rest_api.route_scopes import classify

    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if path is None:
        # a mount, not an API route: admin only, as today
        if principal.kind != "admin":
            raise HTTPException(status_code=403, detail="admin credential required")
        return principal

    scope_kind = classify(path)
    if scope_kind is None:
        raise HTTPException(status_code=403, detail="route has no access scope")
    if scope_kind == "public":
        return principal
    if scope_kind == "admin":
        if principal.kind != "admin":
            raise HTTPException(status_code=403, detail="admin credential required")
        return principal
    # app / app_no_user
    if principal.kind == "admin":
        return principal
    if principal.kind == "app":
        raise HTTPException(status_code=403, detail="app access is not enabled yet")
    raise HTTPException(status_code=401, detail="Unauthorized")
