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

from letta.log import get_logger

logger = get_logger(__name__)


class Principal:
    """Who the request is for. kind is exactly one of:

    - "admin": the server password (X-BARE-PASSWORD or Authorization:
      Bearer), or an insecure-mode start (no password, loopback only);
    - "app": a valid `llapp_` credential (app_id + credential_id). Apps get
      403 on every non-public route until the app-access rounds land;
    - "public": the unauthenticated paths (health, ready, the MCP OAuth
      callback), listed by exact path in the middleware.
    """

    __slots__ = ("app_id", "credential_id", "insecure", "kind")

    def __init__(
        self,
        kind: Literal["admin", "app", "public"],
        app_id: Optional[str] = None,
        credential_id: Optional[str] = None,
        insecure: bool = False,
    ):
        self.kind = kind
        self.app_id = app_id
        self.credential_id = credential_id
        # insecure mode (no password, loopback only): an admin principal
        # that get_headers treats as allowed on the data plane without the
        # deprecation warning or audit event
        self.insecure = insecure

    def __repr__(self) -> str:
        if self.kind == "app":
            return f"Principal(kind='app', app_id={self.app_id!r}, credential_id={self.credential_id!r})"
        if self.insecure:
            return f"Principal(kind={self.kind!r}, insecure=True)"
        return f"Principal(kind={self.kind!r})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Principal) and (self.kind, self.app_id, self.credential_id, self.insecure) == (
            other.kind,
            other.app_id,
            other.credential_id,
            other.insecure,
        )


def principal_of(request: Request) -> Optional[Principal]:
    return getattr(request.state, "principal", None)


def principal_storage_id(request: Request) -> Optional[str]:
    """The storage form recorded on background work at enqueue time:
    'admin', 'app:<app_id>', or None (public principal or no principal —
    treated as legacy/system and exempt from the resume checks). The value
    travels as an explicit argument into every task and resume job, never
    through a contextvar."""
    principal = principal_of(request)
    if principal is None:
        return None
    if principal.kind == "admin":
        return "admin"
    if principal.kind == "app":
        return f"app:{principal.app_id}"
    return None


async def _write_admin_scope_denied_event(principal, path: str) -> None:
    """Record an admin-scope refusal.

    The event reuses the per-app rate limit the other denials use (so a
    flood of refusals is capped and summarized), and it records NO
    subject: the route, the reason and the principal's kind only.
    """
    try:
        from letta.server.rest_api import dependencies as _deps

        app_id = getattr(principal, "app_id", None) or getattr(principal, "id", None)
        if app_id is None:
            return
        await _deps._write_auth_denial_event(
            str(app_id),
            "admin_scope_required",
            path,
            None,
            _deps._denial_windows,
        )
    except Exception:
        # the refusal must never be masked by an audit failure
        pass


async def write_admin_refused_event(reason: str, path: str) -> None:
    """Record that the admin credential was refused on an app's route. It
    has no app, so it has its own rate limit."""
    try:
        from letta.server.rest_api import dependencies as _deps

        await _deps._write_auth_denial_event(
            "admin",
            reason,
            path,
            None,
            _deps._denial_windows,
            principal_scope="deployment",
        )
    except Exception as e:
        # the refusal must never be masked by an audit failure
        logger.error(f"The refusal of the admin credential was not recorded: {type(e).__name__}")


async def enforce_principal(request: Request) -> Principal:
    """App-level guard (a global dependency): the route must not run
    without a principal, and the matched route's scope decides who may
    pass. AuthMiddleware is what sets the principal; this check is
    deliberately independent of that middleware so a middleware-order
    change or removal fails closed. This dependency runs only for API
    routes — mounts (static files) never run dependencies, so the
    middleware refuses non-admin principals there itself.

    - public: any principal (public routes always carry at least the
      public principal);
    - admin: the admin principal only — an app principal gets 403;
    - app and app_no_user: the admin and app principals pass (the actor
      is then resolved by get_headers: on the data plane the admin
      credential is governed by LETTA_ADMIN_DATA_PLANE, and an app
      principal needs its own user or the app-context actor);
    - unclassified (no registry entry): 403 for everyone, admin included —
      fail closed so a new router cannot silently inherit an access level.
    """
    principal = principal_of(request)
    if principal is None:
        raise HTTPException(status_code=401, detail="Unauthorized")

    # X-Letta-Organization is accepted only on an app request without a
    # user_id header, on a data-plane route (get_headers re-checks on the
    # routes that carry it; this gate also covers routes without it)
    if request.headers.get("x-letta-organization") is not None:
        from letta.server.rest_api.route_scopes import SCOPE_APP, SCOPE_APP_NO_USER, classify, request_route_template

        path = request_route_template(request)
        on_data_plane = classify(path) in (SCOPE_APP, SCOPE_APP_NO_USER)
        if principal.kind != "app" or request.headers.get("user_id") is not None or not on_data_plane:
            raise HTTPException(
                status_code=400,
                detail="X-Letta-Organization is only accepted on an app request without a user_id header, on a data-plane route",
            )

    from letta.server.rest_api.route_scopes import classify, is_openai_surface_route, request_route_template

    path = request_route_template(request)

    scope_kind = classify(path)
    if scope_kind is None:
        raise HTTPException(status_code=403, detail="route has no access scope")

    # The OpenAI-compatible surface refuses the ADMIN credential,
    # whatever LETTA_ADMIN_DATA_PLANE says (the decision is recorded on
    # the audit log). The surface is app scope with delegated
    # identity, so the deployment-wide admin credential is not one of
    # its principals: under LETTA_ADMIN_DATA_PLANE=allow the admin
    # would otherwise reach it as the default user.
    #
    # The decision is made from the route TEMPLATE - the identity map's
    # entry for the route the request matched - never from the raw
    # request path, which the caller controls.
    #
    # INSECURE loopback mode is exempt: it has no password at all and
    # is already unauthenticated by design, so the refusal would break
    # the local development mode without adding anything.
    if principal.kind == "admin" and is_openai_surface_route(path) and not getattr(principal, "insecure", False):
        await write_admin_refused_event("admin_credential_refused_on_openai_surface", path)
        raise HTTPException(
            status_code=403,
            detail="the admin credential is not accepted on the OpenAI-compatible surface; use an app credential with a delegated assertion",
        )

    if scope_kind == "public":
        return principal
    if scope_kind == "admin":
        if principal.kind != "admin":
            # The admin credential is deployment-wide, so an admin from
            # another organization is not a case here: the refusal is
            # "this principal is not the admin". The event records the
            # route, the reason and the principal's kind — NO subject
            # (no user id, no token, no headers).
            await _write_admin_scope_denied_event(principal, path)
            raise HTTPException(status_code=403, detail="admin credential required")
        return principal
    # app / app_no_user: admin and app principals pass; the data-plane
    # rules (admin refused by default, app needs a user or the
    # app-context actor) are applied by get_headers
    if principal.kind in ("admin", "app"):
        return principal
    raise HTTPException(status_code=401, detail="Unauthorized")
