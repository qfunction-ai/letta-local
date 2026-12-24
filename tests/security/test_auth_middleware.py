"""Principal resolution.

AuthMiddleware (replacing CheckPasswordMiddleware) resolves every request
to exactly one Principal on request.state: admin (the server password via
X-BARE-PASSWORD or Authorization: Bearer, hmac.compare_digest as today),
app (a verified llapp_ credential — no cache, so a revoked token fails on
its very next request; a detached app resolves to 401 like a revoked one;
apps get 403 on every non-public route this round), public (the exact
unauthenticated paths: health and ready under /v1 and /latest plus the
MCP OAuth callback), or 401 without saying whether a token existed or was
revoked. Any request that reaches a route without a principal gets 401
via an app-level guard independent of the middleware. Insecure mode
(no password, loopback only) resolves to admin explicitly. The legacy
/v1/auth router is gone. Logging takes the actor and principal kind from
the principal, never a token.
"""

import json
import logging
import uuid

import httpx
import pytest
from fastapi import Depends, FastAPI, Request

from letta.server.rest_api.principal import enforce_principal
from letta.server.rest_api.middleware.auth import AuthMiddleware, PUBLIC_PATHS
from letta.server.rest_api.middleware.logging import LoggingMiddleware

PASSWORD = "unit-test-password-" + uuid.uuid4().hex

logger = logging.getLogger("test_auth_middleware")


class _FakeRegistry:
    def __init__(self, engine):
        self._sm = None
        from sqlalchemy.ext.asyncio import async_sessionmaker

        self._factory = async_sessionmaker(engine, expire_on_commit=False)

    @staticmethod
    def async_session():
        import contextlib

        @contextlib.asynccontextmanager
        async def _ctx():
            async with _FakeRegistry._current._factory() as session:
                yield session
                await session.commit()

        return _ctx()


_FakeRegistry._current = None


@pytest.fixture()
def registry(monkeypatch):
    """An in-memory engine carrying the real metadata, bound into the
    database registry."""
    import asyncio

    from sqlalchemy.ext.asyncio import create_async_engine

    from letta.orm.base import Base
    import letta.server.db as dbmod

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(create())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    monkeypatch.setattr(dbmod, "db_registry", fake)
    yield fake
    import asyncio as _aio

    _aio.run(engine.dispose())


def _make_app(insecure: bool = False) -> FastAPI:
    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(LoggingMiddleware)
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=insecure)
    captured_contexts = {}

    @app.get("/v1/health")
    def health():
        from letta.log_context import get_log_context

        captured_contexts["health"] = dict(get_log_context())
        return {"status": "ok"}

    @app.get("/v1/health/")
    def health_slash():
        return {"status": "ok"}

    @app.get("/latest/health")
    def health_latest():
        return {"status": "ok"}

    @app.get("/latest/health/")
    def health_latest_slash():
        return {"status": "ok"}

    @app.get("/v1/ready")
    def ready():
        return {"ready": True}

    @app.get("/v1/ready/")
    def ready_slash():
        return {"ready": True}

    @app.get("/latest/ready")
    def ready_latest():
        return {"ready": True}

    @app.get("/latest/ready/")
    def ready_latest_slash():
        return {"ready": True}

    @app.get("/v1/tools/mcp/oauth/callback")
    def oauth_callback(state: str = None):
        return {"state": state}

    @app.get("/latest/tools/mcp/oauth/callback")
    def oauth_callback_latest(state: str = None):
        return {"state": state}

    @app.get("/v1/admin/apps")
    def admin_apps():
        return {"apps": []}

    @app.get("/v1/agents/{agent_id}")
    def agent_route(request: Request, agent_id: str):
        from letta.log_context import get_log_context

        principal = request.state.principal
        captured_contexts[agent_id] = dict(get_log_context())
        return {"kind": principal.kind, "app_id": principal.app_id, "credential_id": principal.credential_id}

    app.state.captured_contexts = captured_contexts
    return app


def _run(coroutine):
    import asyncio

    return asyncio.run(coroutine)


def _make_client(app):
    import contextlib

    @contextlib.asynccontextmanager
    async def _ctx():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            yield http

    return _ctx()


def _seed_app_credential(uri_unused=None):
    """An active app + its plaintext tokens (one later revoked)."""
    from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
    from letta.orm.organization import Organization

    async def body():
        from letta.server.db import db_registry

        principals = AppPrincipalManager()
        app_row = await principals.create("test app")
        async with db_registry.async_session() as session:
            session.add(Organization(id="org-principal", name="principal org", privileged_tools=False))
            await session.flush()
        await AppOrganizationManager().attach(app_row.id, "org-principal", acknowledged_shared_default=False)
        token1 = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        await AppCredentialManager().create(app_row.id, token1)
        token2 = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        row2, _ = await AppCredentialManager().create(app_row.id, token2)
        await AppCredentialManager().revoke(row2.id)
        return app_row.id, token1, token2

    return _run(body())


# ---- admin via each header form; app via a valid token; no or bad credentials 401 ----


def test_admin_via_each_header_form_app_via_a_valid_token_no_or_bad_credentials_401(registry):
    app = _make_app()

    async def body(http):
        codes = {}
        codes["bare"] = (await http.get("/v1/agents/a-1", headers={"X-BARE-PASSWORD": f"password {PASSWORD}"})).status_code
        codes["bearer"] = (await http.get("/v1/agents/a-1", headers={"Authorization": f"Bearer {PASSWORD}"})).status_code
        codes["no_credentials"] = (await http.get("/v1/agents/a-1")).status_code
        codes["wrong_password"] = (await http.get("/v1/agents/a-1", headers={"Authorization": f"Bearer not-{PASSWORD}"})).status_code
        codes["wrong_bare"] = (await http.get("/v1/agents/a-1", headers={"X-BARE-PASSWORD": f"password not-{PASSWORD}"})).status_code
        codes["no_app_yet_app_token"] = (await http.get("/v1/agents/a-1", headers={"Authorization": "Bearer llapp_zzz"})).status_code
        return codes

    codes = _run(_wrapped(app, body))
    assert codes["bare"] == 200, codes
    assert codes["bearer"] == 200, codes
    assert codes["no_credentials"] == 401, codes
    assert codes["wrong_password"] == 401, codes
    assert codes["wrong_bare"] == 401, codes
    # an llapp_ token that verifies to nothing is 401, without saying more
    assert codes["no_app_yet_app_token"] == 401, codes


async def _wrapped(app, body):
    async with _make_client(app) as http:
        return await body(http)


def test_an_app_principal_resolves_and_is_refused_on_admin_routes_public_paths_work(registry):
    app_row_id, token1, token2 = _seed_app_credential()
    app = _make_app()

    async def body(http):
        codes = {}
        codes["app_on_data_route"] = (await http.get("/v1/agents/a-1", headers={"Authorization": f"Bearer {token1}"})).status_code
        codes["app_on_admin_route"] = (await http.get("/v1/admin/apps", headers={"Authorization": f"Bearer {token1}"})).status_code
        detail = (await http.get("/v1/admin/apps", headers={"Authorization": f"Bearer {token1}"})).json()
        codes["detail"] = detail.get("detail")
        codes["public_health"] = (await http.get("/v1/health")).status_code
        codes["public_ready"] = (await http.get("/v1/ready")).status_code
        codes["public_callback"] = (await http.get("/v1/tools/mcp/oauth/callback", params={"state": "s-1"})).status_code
        return codes

    codes = _run(_wrapped(app, body))
    # since this round an app principal reaches app routes (the route runs);
    # admin routes still refuse it at the scope dependency
    assert codes["app_on_data_route"] == 200, codes
    assert codes["app_on_admin_route"] == 403, codes
    assert codes["detail"] == "admin credential required", codes
    assert codes["public_health"] == 200, codes
    assert codes["public_ready"] == 200, codes
    assert codes["public_callback"] == 200, codes


def test_the_exact_public_paths_are_listed(registry):
    app = _make_app()

    async def body(http):
        codes = {}
        for path in sorted(PUBLIC_PATHS):
            codes[path] = (await http.get(path)).status_code
        return codes

    codes = _run(_wrapped(app, body))
    for path, code in codes.items():
        assert code == 200, (path, code)


def test_every_public_path_is_a_real_route_and_the_callback_works_without_credentials(registry):
    """Every PUBLIC_PATHS entry must match a route the real app actually
    serves (trailing slashes ignored — the health entries cover both
    forms), and the real MCP OAuth callback must answer without
    credentials (any handler status but 401)."""
    from fastapi import FastAPI as _FastAPI

    from letta.server.rest_api.routers.v1 import ROUTERS as v1_routes

    # FastAPI 0.137+ nests included routers: app.routes holds
    # router-relative paths, so enumerate through the same derivation
    # every reader uses (route_scopes.route_templates)
    from letta.server.rest_api.route_scopes import route_templates

    real_paths = set()
    for prefix in ("/v1", "/latest"):
        probe = _FastAPI()
        for router in v1_routes:
            probe.include_router(router, prefix=prefix)
        for _route, _methods, path in route_templates(probe):
            if path:
                real_paths.add(path.rstrip("/") or path)
    # no vacuous pass: every PUBLIC_PATHS entry must have been matched
    assert len(real_paths) > 0, "the probe enumeration matched no routes"

    unmatched = []
    for path in PUBLIC_PATHS:
        normalized = path.rstrip("/") or path
        if normalized not in real_paths:
            unmatched.append(path)
    assert unmatched == [], unmatched

    app = _make_app()

    async def body(http):
        return (await http.get("/v1/tools/mcp/oauth/callback")).status_code, (
            await http.get("/latest/tools/mcp/oauth/callback")
        ).status_code

    v1_code, latest_code = _run(_wrapped(app, body))
    assert v1_code != 401, v1_code
    assert latest_code != 401, latest_code


# ---- revocation: 401 on the very next request; detached app 401 ----


def test_a_revoked_credential_and_a_revoked_app_each_give_401_on_the_very_next_request(registry):
    app_row_id, token1, token2 = _seed_app_credential()
    from letta.orm.app_security_managers import AppCredentialManager

    app = _make_app()

    async def body(http):
        codes = {}
        codes["revoked_credential"] = (await http.get("/v1/agents/a-1", headers={"Authorization": f"Bearer {token2}"})).status_code
        codes["good_before"] = (await http.get("/v1/agents/a-1", headers={"Authorization": f"Bearer {token1}"})).status_code
        await AppCredentialManager().revoke((await _find_credential(app_row_id)))
        codes["good_after_revoke"] = (await http.get("/v1/agents/a-1", headers={"Authorization": f"Bearer {token1}"})).status_code
        # detach the app (no detach helper on the manager: delete the row)
        from letta.orm.app_principals import AppOrganization
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = await session.get(AppOrganization, (app_row_id, "org-principal"))
            await session.delete(row)
            await session.flush()
        # re-verify would pass for the credential, but the app is detached now
        fresh = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        await AppCredentialManager().create(app_row_id, fresh)
        codes["detached_app"] = (await http.get("/v1/agents/a-1", headers={"Authorization": f"Bearer {fresh}"})).status_code
        return codes

    codes = _run(_wrapped(app, body))
    assert codes["revoked_credential"] == 401, codes
    assert codes["good_before"] == 200, codes  # a valid app principal reaches app routes this round
    assert codes["good_after_revoke"] == 401, codes
    assert codes["detached_app"] == 401, codes


async def _find_credential(app_id):
    from letta.orm.app_security_managers import AppCredentialManager

    rows = await AppCredentialManager().list_for_app(app_id)
    return [row.id for row in rows if row.revoked_at is None][0]


# ---- a request without a principal gets 401 (the app-level guard) ----


def test_a_request_without_a_principal_gets_401(registry):
    """AuthMiddleware bypassed in the test: the app-level guard must 401
    the route anyway."""
    app = FastAPI(dependencies=[Depends(enforce_principal)])

    @app.get("/v1/agents/a-1")
    def agent_route():
        return {"ok": True}

    async def body(http):
        return (await http.get("/v1/agents/a-1")).status_code

    code = _run(_wrapped(app, body))
    assert code == 401, code


# ---- insecure loopback resolves to admin ----


def test_insecure_loopback_resolves_to_admin(registry):
    app = _make_app(insecure=True)

    async def body(http):
        no_credentials = (await http.get("/v1/agents/a-1")).status_code
        payload = (await http.get("/v1/agents/a-1")).json()
        return no_credentials, payload

    no_credentials, payload = _run(_wrapped(app, body))
    assert no_credentials == 200, no_credentials
    assert payload["kind"] == "admin", payload


# ---- /v1/auth is gone ----


def test_the_legacy_auth_router_is_gone():
    import importlib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("letta.server.rest_api.auth.index")
    import pathlib

    source = (pathlib.Path(__file__).parents[2] / "letta/server/rest_api/app.py").read_text()
    assert "setup_auth_router" not in source, source
    assert "auth/index" not in source, source


# ---- the log context carries the principal kind, never a token ----


def test_the_log_line_carries_the_principal_kind_never_a_token(registry):
    from letta.log_context import get_log_context
    from letta.server.rest_api.principal import Principal

    app = _make_app()

    async def body(http):
        await http.get("/v1/agents/a-1", headers={"Authorization": f"Bearer {PASSWORD}"})
        await http.get("/v1/health")
        admin_ctx = app.state.captured_contexts.get("a-1", {})
        public_ctx = app.state.captured_contexts.get("health", {})
        return admin_ctx, public_ctx

    admin_ctx, public_ctx = _run(_wrapped(app, body))
    assert admin_ctx.get("principal_kind") == "admin", admin_ctx
    assert admin_ctx.get("actor_id") == "admin", admin_ctx
    assert public_ctx.get("principal_kind") == "public", public_ctx

    # the app-kind context: LoggingMiddleware reads request.state.principal
    # directly (an app principal is 403 at the middleware in this round, so
    # no route runs for it — the middleware's context write is what the log
    # filter would see)
    async def probe():
        from starlette.responses import JSONResponse
        from starlette.requests import Request

        middleware = LoggingMiddleware(app=None)
        scope = {"type": "http", "method": "GET", "path": "/v1/agents/a-9", "headers": [], "query_string": b"", "state": {}}
        request = Request(scope)
        request.state.principal = Principal(kind="app", app_id="app-log-1", credential_id="appcred-log-1")
        captured = {}

        async def call_next(req):
            captured.update(dict(get_log_context()))
            return JSONResponse({"detail": "app access is not enabled yet"}, status_code=403)

        await middleware.dispatch(request, call_next)
        return captured

    app_ctx = _run(probe())
    assert app_ctx.get("principal_kind") == "app", app_ctx
    assert app_ctx.get("actor_id") == "app-log-1", app_ctx
    dumped = json.dumps([admin_ctx, public_ctx, app_ctx], default=str)
    assert PASSWORD not in dumped, dumped
    assert "llapp_" not in dumped, dumped
