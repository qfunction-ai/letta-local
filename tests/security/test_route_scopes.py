"""Route scopes: every API route has exactly one scope.

The registry lives in letta/server/rest_api/route_scopes.py, keyed by the
route's /v1 path template (/latest mirrors inherit). Enforcement is the
app-level enforce_principal dependency, reading request.scope["route"]:

- public: any principal (exactly the middleware's PUBLIC_PATHS routes);
- admin: the admin principal only — an app principal gets 403;
- app and app_no_user: the admin principal passes this round; an app
  principal still gets 403 (app access is not enabled yet). app_no_user
  routes must be GET/HEAD only;
- unclassified: 403 for everyone, admin included;
- mounts that are not API routes (static files): admin only.
"""

import sys
import uuid

import httpx
import pytest
from fastapi import Depends, FastAPI

from letta.server.rest_api.middleware.auth import PUBLIC_PATHS, AuthMiddleware
from letta.server.rest_api.principal import enforce_principal
from letta.server.rest_api.route_scopes import ROUTE_SCOPES, classify

PASSWORD = "unit-test-password-" + uuid.uuid4().hex

SCOPES = {"public", "admin", "app", "app_no_user"}


class _FakeRegistry:
    def __init__(self, engine):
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
    """An in-memory engine carrying the real metadata. Every manager module
    binds `db_registry` at import time (module-level `from letta.server.db
    import db_registry`), so the patch lands on each module's own name."""
    import asyncio
    import importlib
    import pkgutil

    from sqlalchemy.ext.asyncio import create_async_engine

    import letta.server.db as dbmod
    from letta.orm.base import Base

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(create())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    monkeypatch.setattr(dbmod, "db_registry", fake)

    import letta.services

    patched = 0
    for info in pkgutil.iter_modules(letta.services.__path__):
        name = f"letta.services.{info.name}"
        module = sys.modules.get(name) or importlib.import_module(name)
        if hasattr(module, "db_registry"):
            monkeypatch.setattr(module, "db_registry", fake)
            patched += 1
    import letta.services.mcp as mcp_pkg

    for info in pkgutil.iter_modules(mcp_pkg.__path__):
        name = f"letta.services.mcp.{info.name}"
        module = sys.modules.get(name) or importlib.import_module(name)
        if hasattr(module, "db_registry"):
            monkeypatch.setattr(module, "db_registry", fake)
            patched += 1

    async def seed_default_org():
        from letta.services.organization_manager import OrganizationManager

        await OrganizationManager().create_default_organization_async()

    asyncio.run(seed_default_org())
    yield fake
    import asyncio as _aio

    _aio.run(engine.dispose())


def _real_routes():
    """(path, methods) for every API route the real app serves, built
    from letta.server.rest_api.app.app so the production mount
    prefixes (users/organizations live under /v1/admin) are what the
    completeness and no-dead-entry checks see. FastAPI 0.137+ nests
    included routers, so the enumeration goes through the same
    derivation every reader uses (route_scopes.route_templates)."""
    from letta.server.rest_api.app import app as production_app
    from letta.server.rest_api.route_scopes import route_templates

    for _route, methods, path in route_templates(production_app):
        if path and methods and not path.startswith("/latest"):
            yield path, set(methods)


def _real_app() -> FastAPI:
    """The routers that carry the sampled routes, with the principal
    enforcement and AuthMiddleware, at both prefixes."""
    from fastapi import FastAPI as _FastAPI

    from letta.server.rest_api.routers.v1 import ROUTERS as v1_routes
    from letta.server.rest_api.routers.v1.admin import router as admin_router
    from letta.server.rest_api.routers.v1.organizations import router as organizations_router
    from letta.server.rest_api.routers.v1.users import router as users_router

    app = _FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)
    for prefix in ("/v1", "/latest"):
        for router in v1_routes:
            app.include_router(router, prefix=prefix)
        app.include_router(admin_router, prefix=prefix)
    # the production mounts: users and organizations live under /v1/admin only
    app.include_router(users_router, prefix="/v1/admin")
    app.include_router(organizations_router, prefix="/v1/admin")
    return app


def _run(coroutine):
    import asyncio

    return asyncio.run(coroutine)


async def _wrapped(app, body):

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        return await body(http)


def _seed_app_credential():
    from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
    from letta.orm.organization import Organization

    async def body():
        from letta.server.db import db_registry

        app_row = await AppPrincipalManager().create("scope app")
        async with db_registry.async_session() as session:
            session.add(Organization(id="org-1a2b3c4d-0000-4000-8000-000000000001", name="scope org", privileged_tools=False))
            await session.flush()
        await AppOrganizationManager().attach(app_row.id, "org-scope", acknowledged_shared_default=False)
        token = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        await AppCredentialManager().create(app_row.id, token)
        return token

    return _run(body())


# ---- completeness: every route has exactly one scope; app_no_user is GET/HEAD ----


def test_every_route_has_exactly_one_scope_and_app_no_user_is_get_only():
    seen = set()
    for path, methods in _real_routes():
        scope_kind = ROUTE_SCOPES.get(path)
        assert scope_kind in SCOPES, (path, scope_kind, methods)
        seen.add(path)
        if scope_kind == "app_no_user":
            assert methods <= {"GET", "HEAD"}, (path, methods)
    # and nothing in the registry is dead: every entry names a real route
    real_paths = {path.rstrip("/") or path for path, _ in _real_routes()}
    dead = [key for key in ROUTE_SCOPES if (key.rstrip("/") or key) not in real_paths]
    assert dead == [], dead


def test_the_public_scope_set_equals_the_middleware_public_paths():
    registry_public = {path for path, scope_kind in ROUTE_SCOPES.items() if scope_kind == "public"}
    normalized_registry = {path.rstrip("/") or path for path in registry_public}

    def _to_v1(path):
        if path.startswith("/latest/"):
            path = "/v1/" + path[len("/latest/") :]
        return path.rstrip("/") or path

    normalized_middleware = {_to_v1(path) for path in PUBLIC_PATHS}
    assert normalized_registry == normalized_middleware, (normalized_registry, normalized_middleware)


def test_the_latest_mirror_shares_the_v1_scope(registry):
    for key, scope_kind in ROUTE_SCOPES.items():
        if key.startswith("/v1/"):
            assert classify("/latest/" + key[len("/v1/") :]) == scope_kind, key
    # integration: the mirror answers like its /v1 route
    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)

    @app.get("/v1/health/")
    def health():
        return {"ok": True}

    @app.get("/latest/health/")
    def health_latest():
        return {"ok": True}

    async def body(http):
        return (await http.get("/latest/health/")).status_code

    code = _run(_wrapped(app, body))
    assert code == 200, code


# ---- unclassified: 403 for everyone, admin included ----


def test_an_unclassified_route_gets_403_for_admin(registry):
    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)

    @app.get("/v1/not-in-the-registry")
    def unregistered():
        return {"ok": True}

    async def body(http):
        return (await http.get("/v1/not-in-the-registry", headers={"Authorization": f"Bearer {PASSWORD}"})).status_code

    code = _run(_wrapped(app, body))
    assert code == 403, code


# ---- app principals: 403 on a sample from each admin group and an app route ----


def test_an_app_principal_gets_403_on_admin_samples_and_reaches_an_app_sample(registry):
    token = _seed_app_credential()
    app = _real_app()

    async def body(http):
        headers = {"Authorization": f"Bearer {token}"}
        return {
            "sandbox_config": (await http.get("/v1/sandbox-config/", headers=headers)).status_code,
            "proxy_catchall": (await http.post("/v1/anthropic/v1/messages", headers=headers, json={})).status_code,
            "providers_check": (await http.post("/v1/providers/check", headers=headers, json={})).status_code,
            "admin_apps": (await http.get("/v1/admin/apps", headers=headers)).status_code,
            "app_route": (await http.get("/v1/agents/a-1", headers=headers)).status_code,
            "latest_mirror": (await http.get("/latest/admin/apps", headers=headers)).status_code,
        }

    codes = _run(_wrapped(app, body))
    # admin-scope samples refuse the app principal (the scope dependency);
    # since this round an app principal REACHES app routes — where
    # get_headers refuses it for having no user_id (the app-context actor
    # is only for app_no_user routes)
    assert codes["sandbox_config"] == 403, codes
    assert codes["proxy_catchall"] == 403, codes
    assert codes["providers_check"] == 403, codes
    assert codes["admin_apps"] == 403, codes
    assert codes["app_route"] == 401, codes
    assert codes["latest_mirror"] == 403, codes


# ---- admin still reaches app and admin routes; public needs no credential ----


def test_admin_reaches_app_and_admin_routes_and_public_needs_no_credential(registry, monkeypatch):
    import unittest.mock

    from letta.security import server_credentials
    from letta.settings import settings

    # this suite acts as admin on data routes: allow is set HERE, not as a
    # default (LETTA_ADMIN_DATA_PLANE defaults to deny)
    monkeypatch.setattr(settings, "admin_data_plane", "allow")
    app = _real_app()

    async def body(http):
        headers = {"Authorization": f"Bearer {PASSWORD}"}
        return {
            "admin_apps": (await http.get("/v1/admin/apps", headers=headers)).status_code,
            "app_route": (await http.get("/v1/tags/", headers=headers)).status_code,
            "public_health": (await http.get("/v1/health/")).status_code,
        }

    # the admin routes carry their own require_admin gate against the
    # registered password — register the test password so the request the
    # scope dependency already allowed is not refused by the route gate
    with unittest.mock.patch.object(server_credentials, "_server_password", PASSWORD):
        codes = _run(_wrapped(app, body))
    assert codes["admin_apps"] == 200, codes
    # the scope dependency let the admin through (anything but 401/403 is
    # the route's own outcome, which needs a configured server here)
    assert codes["app_route"] not in (401, 403), codes
    assert codes["public_health"] == 200, codes


# ---- the admin user/org routes live under /v1/admin and classify admin ----


def test_the_admin_org_and_user_routes_serve_the_admin_and_refuse_an_app(registry, monkeypatch):
    """The organizations and users routers are mounted under /v1/admin —
    the scope table must key the production paths, not /v1/orgs and
    /v1/users (which classify to nothing and 403 everyone, admin
    included)."""
    import unittest.mock

    from letta.security import server_credentials
    from letta.settings import settings

    monkeypatch.setattr(settings, "admin_data_plane", "allow")
    app = _real_app()

    app_token = _seed_app_credential()

    async def body(http):
        admin = {"Authorization": f"Bearer {PASSWORD}"}
        appcred = {"Authorization": f"Bearer {app_token}"}
        return {
            "admin_orgs": (await http.get("/v1/admin/orgs/", headers=admin)).status_code,
            "admin_users": (await http.get("/v1/admin/users/", headers=admin)).status_code,
            "root_docs_redirect": (await http.get("/", headers=admin)).status_code,
            "app_orgs": (await http.get("/v1/admin/orgs/", headers=appcred)).status_code,
            "app_users": (await http.get("/v1/admin/users/", headers=appcred)).status_code,
        }

    with unittest.mock.patch.object(server_credentials, "_server_password", PASSWORD):
        codes = _run(_wrapped(app, body))
    # the admin credential reaches both real routes
    assert codes["admin_orgs"] == 200, codes
    assert codes["admin_users"] == 200, codes
    # GET / classifies like /docs: the admin passes (its own outcome)
    assert codes["root_docs_redirect"] not in (401, 403), codes
    # an app credential is refused on both
    assert codes["app_orgs"] == 403, codes
    assert codes["app_users"] == 403, codes


def test_a_route_is_classified_by_the_route_that_runs_not_by_the_path():
    """The route is resolved the way Starlette DISPATCHES it.

    The path does not name the route: the FIRST route that matches
    does, and a FULL match checks the method too. "POST /v1/tools/run"
    runs the ADMIN handler, even though "DELETE /v1/tools/{tool_id}"
    is registered first and the path resembles it.

    So an app credential on those routes is refused - the scope is the
    admin route's, not the app route that merely resembles the path.
    """
    import asyncio

    # a FRESH app: the routers are mounted with their prefixes, and
    # the scope the request carries is the one the app dispatches on
    from letta.server.rest_api.app import create_application
    from letta.server.rest_api.route_scopes import build_route_identity_map, request_route_template

    # the real routers, in the real order

    app = create_application()

    build_route_identity_map(app)

    from starlette.requests import Request

    async def _template(method, path):
        scope = {"type": "http", "method": method, "path": path, "headers": [], "app": app, "root_path": ""}

        return request_route_template(Request(scope))

    # the admin routes are classified as the admin routes
    for method, path, expected in (
        ("POST", "/v1/tools/run", "/v1/tools/run"),
        ("POST", "/v1/providers/check", "/v1/providers/check"),
    ):
        template = asyncio.run(_template(method, path))
        assert template == expected, f"{method} {path} was classified as {template}, not {expected}"

    # and the app route that RESEMBLES them is not what they resolve to
    template = asyncio.run(_template("DELETE", "/v1/tools/some-tool-id"))
    assert template == "/v1/tools/{tool_id}", template


def test_a_path_that_matches_no_route_is_refused_even_when_a_lookalike_exists():
    """A template removed from the map is REFUSED, not classified by a
    lookalike template.

    The path is never the classifier: a path that no route serves has
    no template, and the closest template in the map is not it.
    """
    import asyncio

    from letta.server.rest_api import route_scopes

    # a FRESH app: the routers are mounted with their prefixes, and
    # the scope the request carries is the one the app dispatches on
    from letta.server.rest_api.app import create_application

    app = create_application()
    route_scopes.build_route_identity_map(app)

    from starlette.requests import Request

    async def _template(method, path):
        scope = {"type": "http", "method": method, "path": path, "headers": [], "app": app, "root_path": ""}
        return route_scopes.request_route_template(Request(scope))

    # the real route resolves
    template = asyncio.run(_template("GET", "/v1/agents/agent-00000000-0000-4000-8000-000000000000"))
    assert template == "/v1/agents/{agent_id}", template

    # a path that no route serves is refused - even though
    # "/v1/agents/{agent_id}" would match its shape
    assert asyncio.run(_template("GET", "/v1/agents/a/b")) is None, "a path no route serves was classified"

    # and a method no route serves is refused
    assert asyncio.run(_template("DELETE", "/v1/agents")) is None, "a method no route serves was classified"


class _TheRig:
    """The sqlite registry, as a context manager.

    The app's own routes read the registry, so the app runs on the rig
    for this test - and the credential is minted on the same one. It is
    a context manager (not a fixture) so the OTHER tests in this file
    keep the real registry.
    """

    def __enter__(self):
        from tests.security.test_openai_surface_routes import registry as _registry

        self._gen = _registry.__wrapped__()
        self.engine = next(self._gen)
        return self.engine

    def __exit__(self, *exc_info):
        try:
            next(self._gen)
        except StopIteration:
            pass
        return False


def _a_real_app_token():
    """A real app credential, minted on the sqlite rig.

    The auth middleware resolves the bearer to an app principal, so
    the request has to carry a credential that EXISTS. A made-up bearer
    is refused by the MIDDLEWARE (401) before the route's own scope
    runs, and the test would prove nothing.
    """
    import asyncio

    async def _mint():
        import uuid

        from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
        from letta.orm.organization import Organization
        from letta.server.db import db_registry

        app_row = await AppPrincipalManager().create("the route test app")
        async with db_registry.async_session() as session:
            session.add(Organization(id="org-route-test", name="the route test org", privileged_tools=False))
            await session.flush()
        await AppOrganizationManager().attach(app_row.id, "org-route-test", acknowledged_shared_default=False)
        token = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        await AppCredentialManager().create(app_row.id, token)
        return token

    return asyncio.run(_mint())


def test_an_app_credential_is_refused_on_the_admin_routes_through_the_real_app():
    """An APP credential is refused on the admin routes.

    The route is resolved by the dispatch, so the scope that answers
    the request is the ADMIN route's - and the admin route refuses an
    app's request. The request goes through the REAL app (the
    production one), so the whole chain runs: the route lookup, the
    scope, and the refusal.

    The path that merely RESEMBLES these routes ("/v1/tools/{tool_id}")
    is the app scope: the first route that matches decides, and a
    FULL match checks the method.
    """
    import asyncio

    import httpx
    from starlette.requests import Request

    from letta.server.rest_api.app import app as production_app
    from letta.server.rest_api.route_scopes import build_route_identity_map, request_route_template

    build_route_identity_map(production_app)

    async def _call(method, path, app_token):
        transport = httpx.ASGITransport(app=production_app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.request(method, path, headers={"Authorization": f"Bearer {app_token}"})

    with _TheRig():
        # a REAL app credential: the auth middleware resolves the
        # bearer to an app principal, so a made-up bearer would be
        # refused by the MIDDLEWARE (401) before the route's own scope
        # runs, and the test would prove nothing. The credential is
        # minted on the rig, which the app's own routes use here too.
        app_token = _a_real_app_token()

        failures = []
        for method, path in (
            ("POST", "/v1/tools/run"),
            ("POST", "/v1/providers/check"),
            ("POST", "/latest/tools/run"),
            ("POST", "/latest/providers/check"),
        ):
            response = asyncio.run(_call(method, path, app_token))
            if response.status_code != 403:
                failures.append(f"{method} {path}: {response.status_code} not 403: {response.text[:200]}")
            elif "admin credential" not in response.text.lower():
                failures.append(f"{method} {path}: the refusal is not the admin rule: {response.text[:200]}")
        assert not failures, "\n" + "\n".join(failures)

    # and the route lookup answers the ADMIN template for them
    for method, path, expected in (
        ("POST", "/v1/tools/run", "/v1/tools/run"),
        ("POST", "/v1/providers/check", "/v1/providers/check"),
        ("POST", "/latest/tools/run", "/latest/tools/run"),
        ("POST", "/latest/providers/check", "/latest/providers/check"),
    ):
        scope = {
            "type": "http",
            "method": method,
            "path": path,
            "headers": [],
            "app": production_app,
            "root_path": "",
        }
        template = request_route_template(Request(scope))
        assert template == expected, f"{method} {path}: the template was {template}, not {expected}"


def test_a_method_that_no_route_serves_is_refused_on_a_path_another_method_serves():
    """A METHOD that no route serves is refused, even though the PATH
    is served by other methods.

    "/v1/agents/" is served by GET and by POST: a DELETE on it
    matches no route, so the request is refused. The path's
    resemblance to a route says nothing - the method is part of the
    match, and only a FULL match counts.
    """
    from starlette.requests import Request

    from letta.server.rest_api.app import app as production_app
    from letta.server.rest_api.route_scopes import build_route_identity_map, request_route_template

    build_route_identity_map(production_app)

    def _template(method, path):
        scope = {
            "type": "http",
            "method": method,
            "path": path,
            "headers": [],
            "app": production_app,
            "root_path": "",
        }
        return request_route_template(Request(scope))

    # the path IS served - by GET and by POST
    assert _template("GET", "/v1/agents/") == "/v1/agents/", "the path is served by GET"
    assert _template("POST", "/v1/agents/") == "/v1/agents/", "the path is served by POST"

    # but the METHOD is not served
    assert _template("DELETE", "/v1/agents/") is None, "a method no route serves was classified"


def test_the_included_routers_match_shape_is_pinned():
    """The dispatch relies on the included router's match shape.

    FastAPI 0.137+ nests the included routers in an `_IncludedRouter`,
    and its `_match(scope)` returns a FOUR-tuple: the match, the child
    scope, the route and the effective context. If a FastAPI version
    changes that shape, the walk would read the wrong values and
    classify a request under a route that did not run.

    So the shape is pinned here, and the test FAILS LOUDLY if it
    changes - a silent change would be a silent misclassification.
    """
    from letta.server.rest_api.app import create_application

    app = create_application()
    included = [r for r in app.routes if type(r).__name__ == "_IncludedRouter"]
    assert included, "the included routers are not nested any more: the dispatch must be rewritten"

    assert all(hasattr(router, "_match") for router in included), "an included router has no _match: the dispatch must be rewritten"

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/v1/agents/",
        "headers": [],
        "app": app,
        "root_path": "",
    }

    # the router that serves the path: the shape is pinned on one that
    # really dispatches
    result = None
    for router in included:
        candidate = router._match(scope)
        if candidate[2] is not None:
            result = candidate
            break
    assert result is not None, "no included router serves the path"
    assert isinstance(result, tuple), f"the match is not a tuple any more: {type(result).__name__}"
    assert len(result) == 4, f"the match is not a FOUR-tuple any more: {len(result)} elements"

    # the ELEMENTS too: the walk reads the match, the child scope, the
    # route and the effective context - a change of any of them would
    # make the walk read the wrong value
    match, child_scope, route, context = result
    assert match is not None, "the match is None"
    assert hasattr(match, "name"), f"the match is not a match value any more: {type(match).__name__}"
    assert isinstance(child_scope, dict), f"the child scope is not a dict any more: {type(child_scope).__name__}"
    assert route is not None, "the route is None"
    assert hasattr(route, "path"), f"the route has no path any more: {type(route).__name__}"
    assert context is not None, "the effective context is None"
    assert hasattr(context, "path"), f"the effective context has no path any more: {type(context).__name__}"


def test_a_routeless_full_match_is_refused_and_not_classified_by_the_path():
    """A routeless FULL match is REFUSED, and not classified by the path.

    The walk refuses when a router matched fully but has no route
    object. That refusal used to fall through to the redirect
    classification, which classifies by the LITERAL path - so a
    request the walk could not name was answered with a route that did
    not run.

    The test drives the real classification with a router that
    matches fully and has no route: the answer must be a refusal, and
    not the route the literal path would name.
    """
    import asyncio

    from starlette.routing import Match

    from letta.server.rest_api import route_scopes

    class _TheRequest:
        def __init__(self, path, method="GET", app=None):
            # the app IS in the scope: without it the classification
            # returns before the walk, so the case proved nothing
            self.scope = {"type": "http", "method": method, "path": path, "app": app, "route": None}
            self.url = type("U", (), {"path": path})()
            self.method = method

    class _TheRouter:
        """A router that matches fully and has NO route object."""

        def matches(self, scope):
            return Match.NONE, {}

        def _match(self, scope):
            # a FULL match, and no route
            return Match.FULL, {}, None, type("C", (), {"path": "/v1/agents"})()

    class _TheApp:
        def __init__(self):
            self.routes = [_TheRouter()]

    # the map the walk would consult: it holds the route the LITERAL
    # path would name, so a fall-through would answer with it
    m = {
        id(_TheRouter()): [("route", "/v1/agents/")],
    }

    _real_map = route_scopes._ROUTE_IDENTITY_MAPS

    class _TheMaps(dict):
        def get(self, key, default=None):
            return m

    route_scopes._ROUTE_IDENTITY_MAPS = _TheMaps()
    try:
        the_app = _TheApp()
        answer = route_scopes.request_route_template(_TheRequest("/v1/agents/", app=the_app))
    finally:
        route_scopes._ROUTE_IDENTITY_MAPS = _real_map

    assert answer is None, f"the routeless match was classified: {answer}"

    # And the walk really REFUSED, rather than finding nothing: the
    # refusal is raised, so the classification cannot fall through to
    # the redirect (which classifies by the literal path and would
    # answer with a route that did not run).
    #
    # The test drives the walk itself and expects the refusal - so on a
    # tree where the walk returns None instead of refusing, this fails.
    with pytest.raises(route_scopes._TheWalkRefused):
        route_scopes._the_matched_template(_TheRequest("/v1/agents/", app=_TheApp()), _TheApp(), m)
