"""The get_headers choke point: apps reach the data plane.

get_headers reads request.state.principal and resolves the actor once:

- admin on app/app_no_user scopes: LETTA_ADMIN_DATA_PLANE=deny (default)
  refuses with 403 naming the fix; "allow" keeps today's behaviour
  (user_id header or default user) with a deprecation warning and a
  deployment-scope audit event at most once per hour per route;
- app with a user_id header: the user must live in one of the app's
  organizations, else 404 (the same response as a user that does not
  exist);
- app without a user: the synthetic never-persisted app-context actor
  (id `app-context-<app_id>`, the app's organization) on app_no_user
  routes; 401 on app routes. Never the default-user fallback;
- X-Letta-Organization is accepted only on an app request without a
  user, naming one of the app's organizations; anything else 400;
- the middleware refuses app principals on any path outside /v1/ and
  /latest/ (mounts never run dependencies);
- every app/app_no_user route carries get_headers (route-tree test), and
  no router resolves an actor from anything but headers.actor /
  headers.actor_id, or reads a user id from a body (AST lint;
  admin-scope users.py is exempt).
"""

import ast
import sys
import unittest.mock
import uuid
from pathlib import Path

import httpx
import pytest
from fastapi import Depends, FastAPI

from letta.server.rest_api.dependencies import HeaderParams, get_headers
from letta.server.rest_api.middleware.auth import AuthMiddleware
from letta.server.rest_api.principal import enforce_principal
from letta.settings import settings

PASSWORD = "unit-test-password-" + uuid.uuid4().hex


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
    import asyncio
    import importlib
    import pkgutil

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
    # every letta.services module must be imported BEFORE the registry name
    # is patched: a module first imported under the patch binds this fake as
    # its own db_registry, and monkeypatch's teardown then "restores" that
    # fake as the original — leaking this fixture's engine into every later
    # test in the process (an agent-creation route in another file read
    # provider_models through it and found no such table).
    import letta.services

    monkeypatch.setattr(dbmod, "db_registry", fake)

    for info in pkgutil.iter_modules(letta.services.__path__):
        name = f"letta.services.{info.name}"
        module = sys.modules.get(name) or importlib.import_module(name)
        if hasattr(module, "db_registry"):
            monkeypatch.setattr(module, "db_registry", fake)

    async def seed():
        from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
        from letta.orm.organization import Organization
        from letta.schemas.user import User as PydanticUser
        from letta.services.organization_manager import OrganizationManager
        from letta.services.user_manager import UserManager
        from letta.server.db import db_registry

        await OrganizationManager().create_default_organization_async()
        principals = AppPrincipalManager()
        for org_id, org_name in (("org-app-one", "app one org"), ("org-app-two", "app two org"), ("org-other", "other org")):
            async with db_registry.async_session() as session:
                session.add(Organization(id=org_id, name=org_name, privileged_tools=False))
                await session.flush()
        app_one = await principals.create("data-plane app one")
        await AppOrganizationManager().attach(app_one.id, "org-app-one", acknowledged_shared_default=False)
        token_one = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        await AppCredentialManager().create(app_one.id, token_one)
        app_two = await principals.create("data-plane app two")
        await AppOrganizationManager().attach(app_two.id, "org-app-two", acknowledged_shared_default=False)
        await AppOrganizationManager().attach(app_two.id, "org-other", acknowledged_shared_default=False)
        token_two = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        await AppCredentialManager().create(app_two.id, token_two)
        users = UserManager()
        user_one = await users.create_actor_async(PydanticUser(name="app one user", organization_id="org-app-one"))
        user_two = await users.create_actor_async(PydanticUser(name="app two user", organization_id="org-app-two"))
        return {
            "token_one": token_one,
            "token_two": token_two,
            "app_one_id": app_one.id,
            "app_two_id": app_two.id,
            "user_one": user_one.id,
            "user_two": user_two.id,
        }

    seeded = asyncio.run(seed())
    yield seeded
    _FakeRegistry._current = None
    import asyncio as _aio

    _aio.run(engine.dispose())


def _make_app(with_static: bool = False) -> FastAPI:
    from letta.server.rest_api.routers.v1.admin import router as admin_router

    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)
    app.include_router(admin_router, prefix="/v1")

    # the app_no_user sample: a route at a registered app_no_user template
    # that surfaces exactly what get_headers resolved
    @app.get("/v1/models/")
    def models_route(headers: HeaderParams = Depends(get_headers)):
        return {"actor_id": headers.actor_id, "org": headers.actor.organization_id if headers.actor else None}

    # the app-scope sample (a registered app template)
    @app.get("/v1/tags/")
    def tags_route(headers: HeaderParams = Depends(get_headers)):
        return {"actor_id": headers.actor_id, "org": headers.actor.organization_id if headers.actor else None}

    if with_static:
        import tempfile

        static_dir = tempfile.mkdtemp(prefix="dataplane-static-")
        from starlette.staticfiles import StaticFiles

        app.mount("/static", StaticFiles(directory=static_dir), name="static")
    return app


def _run(coroutine):
    import asyncio

    return asyncio.run(coroutine)


async def _wrapped(app, body):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        return await body(http)


def _register_admin_password():
    from letta.security import server_credentials

    return unittest.mock.patch.object(server_credentials, "_server_password", PASSWORD)


# ---- insecure loopback mode: the data plane stays open under the default ----


def test_insecure_loopback_mode_reaches_the_data_plane_under_the_default(registry):
    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=True)

    @app.get("/v1/tags/")
    def tags_route(headers: HeaderParams = Depends(get_headers)):
        return {"actor_id": headers.actor_id}

    async def body(http):
        return (await http.get("/v1/tags/")).status_code

    # no credential at all, insecure mode, default deny: 200
    code = _run(_wrapped(app, body))
    assert code == 200, code


# ---- deny: admin refused on data routes, admin routes still fine ----


def test_under_deny_admin_gets_403_on_a_data_route_and_200_on_an_admin_route(registry):
    assert settings.admin_data_plane == "deny"
    app = _make_app()

    async def body(http):
        headers = {"Authorization": f"Bearer {PASSWORD}"}
        return {
            "data_route": (await http.get("/v1/tags/", headers=headers)).status_code,
            "data_route_detail": (await http.get("/v1/tags/", headers=headers)).json().get("detail"),
            "admin_route": (await http.get("/v1/admin/apps", headers=headers)).status_code,
        }

    with _register_admin_password():
        codes = _run(_wrapped(app, body))
    assert codes["data_route"] == 403, codes
    assert codes["data_route_detail"] == (
        "the admin credential is not accepted on data routes; use an app credential, or set LETTA_ADMIN_DATA_PLANE=allow"
    ), codes
    assert codes["admin_route"] == 200, codes


# ---- allow: admin passes, the warning and the event are written once per hour ----


def test_under_allow_admin_gets_200_and_the_warning_and_event_are_written_once(registry, monkeypatch):
    monkeypatch.setattr(settings, "admin_data_plane", "allow")
    app = _make_app()

    import logging

    from sqlalchemy import text

    from letta.server.rest_api import dependencies as deps_module

    # the de-dup window lives at module level for the server's lifetime; the
    # test must not assume a fresh process — any earlier admin request to the
    # same route template in this process would have spent the hour
    monkeypatch.setattr(deps_module, "_admin_data_plane_audit", {})

    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = _Capture(level=logging.WARNING)
    deps_module.logger.addHandler(handler)
    original_level = deps_module.logger.level
    deps_module.logger.setLevel(logging.WARNING)
    try:

        async def body(http):
            first = (await http.get("/v1/tags/", headers={"Authorization": f"Bearer {PASSWORD}"})).status_code
            second = (await http.get("/v1/tags/", headers={"Authorization": f"Bearer {PASSWORD}"})).status_code
            return first, second, len([m for m in records if "deprecated" in m])

        with _register_admin_password():
            first, second, deprecation_count = _run(_wrapped(app, body))
    finally:
        deps_module.logger.removeHandler(handler)
        deps_module.logger.setLevel(original_level)
    assert first == 200, first
    assert second == 200, second
    assert deprecation_count == 1, deprecation_count
    # the second request sat inside the hour: the dict holds exactly the one
    # route template, written once
    assert set(deps_module._admin_data_plane_audit) == {"/v1/tags/"}, deps_module._admin_data_plane_audit

    # the audit event: exactly one, deployment scope, the route template
    from letta.server.db import db_registry

    async def count_events():
        async with db_registry.async_session() as session:
            rows = (
                await session.execute(
                    text("SELECT event_type, scope, principal_id, event_data FROM security_events WHERE event_type = 'admin_data_plane'")
                )
            ).all()
        return rows

    rows = _run(count_events())
    assert len(rows) == 1, rows
    event_type, scope, principal_id, event_data = rows[0]
    assert scope == "deployment", rows
    assert principal_id == "admin", rows
    if isinstance(event_data, str):
        import json

        event_data = json.loads(event_data)
    assert event_data["route"] == "/v1/tags/", rows


# ---- app with a user_id header: 401 under the default  ----


def test_a_user_id_header_on_an_app_request_is_401_under_the_default(registry):
    app = _make_app()
    token = registry["token_one"]
    user_one = registry["user_one"]
    user_two = registry["user_two"]

    async def body(http):
        def hdr(user):
            return {"Authorization": f"Bearer {token}", "user_id": user}

        return {
            "own_user": (await http.get("/v1/tags/", headers=hdr(user_one))).status_code,
            "own_user_actor": (await http.get("/v1/tags/", headers=hdr(user_one))).json().get("actor_id"),
            "other_org_user": (await http.get("/v1/tags/", headers=hdr(user_two))).status_code,
            "nonexistent_user": (await http.get("/v1/tags/", headers=hdr(f"user-{uuid.uuid4()}"))).status_code,
        }

    codes = _run(_wrapped(app, body))
    assert codes["own_user"] == 401, codes
    assert codes["other_org_user"] == 401, codes
    assert codes["nonexistent_user"] == 401, codes


def test_the_migration_switch_restores_the_attribution_header_for_unconfigured_apps(registry, monkeypatch):
    """The migration aid (default off): apps WITHOUT identity config get
    the attribution-only header behaviour back — own user passes,
    foreign/missing get 404."""
    from letta.settings import settings

    monkeypatch.setattr(settings, "app_allow_user_header", True, raising=False)
    app = _make_app()
    token = registry["token_one"]
    user_one = registry["user_one"]
    user_two = registry["user_two"]

    async def body(http):
        def hdr(user):
            return {"Authorization": f"Bearer {token}", "user_id": user}

        return {
            "own_user": (await http.get("/v1/tags/", headers=hdr(user_one))).status_code,
            "own_user_actor": (await http.get("/v1/tags/", headers=hdr(user_one))).json().get("actor_id"),
            "other_org_user": (await http.get("/v1/tags/", headers=hdr(user_two))).status_code,
            "nonexistent_user": (await http.get("/v1/tags/", headers=hdr(f"user-{uuid.uuid4()}"))).status_code,
        }

    codes = _run(_wrapped(app, body))
    assert codes["own_user"] == 200, codes
    assert codes["own_user_actor"] == user_one, codes
    assert codes["other_org_user"] == 404, codes
    assert codes["nonexistent_user"] == 404, codes


# ---- app without a user: the app-context actor on app_no_user, 401 on app routes ----


def test_app_without_a_user_gets_the_app_context_actor_on_model_listing_and_401_on_app_routes(registry):
    app = _make_app()
    token = registry["token_one"]
    app_one_id = registry["app_one_id"]

    async def body(http):
        headers = {"Authorization": f"Bearer {token}"}
        payload = (await http.get("/v1/models/", headers=headers)).json()
        return {
            "model_listing": (await http.get("/v1/models/", headers=headers)).status_code,
            "actor_id": payload.get("actor_id"),
            "org": payload.get("org"),
            "app_route": (await http.get("/v1/tags/", headers=headers)).status_code,
        }

    codes = _run(_wrapped(app, body))
    assert codes["model_listing"] == 200, codes
    assert codes["actor_id"] == f"app-context-{app_one_id}", codes
    assert codes["org"] == "org-app-one", codes
    assert codes["app_route"] == 401, codes


# ---- X-Letta-Organization: only on an app request without a user, only the app's orgs ----


def test_every_x_letta_organization_misuse_gets_400(registry):
    app = _make_app()
    token_one = registry["token_one"]
    token_two = registry["token_two"]

    async def body(http):
        return {
            "on_admin": (
                await http.get(
                    "/v1/admin/apps",
                    headers={"Authorization": f"Bearer {PASSWORD}", "X-Letta-Organization": "org-app-one"},
                )
            ).status_code,
            "on_app_with_user": (
                await http.get(
                    "/v1/tags/",
                    headers={"Authorization": f"Bearer {token_one}", "user_id": registry["user_one"], "X-Letta-Organization": "org-app-one"},
                )
            ).status_code,
            "unknown_org": (
                await http.get(
                    "/v1/models/",
                    headers={"Authorization": f"Bearer {token_one}", "X-Letta-Organization": "org-not-attached"},
                )
            ).status_code,
            "valid_second_org": (
                await http.get(
                    "/v1/models/",
                    headers={"Authorization": f"Bearer {token_two}", "X-Letta-Organization": "org-other"},
                )
            ).json(),
        }

    with _register_admin_password():
        codes = _run(_wrapped(app, body))
    assert codes["on_admin"] == 400, codes
    assert codes["on_app_with_user"] == 400, codes
    assert codes["unknown_org"] == 400, codes
    assert codes["valid_second_org"]["org"] == "org-other", codes


# ---- an app token on a static path (a mount) gets 403 ----


def test_an_app_token_on_a_static_path_gets_403(registry):
    app = _make_app(with_static=True)
    token = registry["token_one"]

    async def body(http):
        return (await http.get("/static/whatever.txt", headers={"Authorization": f"Bearer {token}"})).status_code

    code = _run(_wrapped(app, body))
    assert code == 403, code


# ---- static checks: the route tree and the AST lint ----


def _real_routes():
    from fastapi import FastAPI as _FastAPI

    from letta.server.rest_api.routers.v1 import ROUTERS as v1_routes
    from letta.server.rest_api.routers.v1.admin import router as admin_router
    from letta.server.rest_api.routers.v1.organizations import router as organizations_router
    from letta.server.rest_api.routers.v1.users import router as users_router

    probe = _FastAPI()
    for router in v1_routes:
        probe.include_router(router, prefix="/v1")
    probe.include_router(users_router, prefix="/v1")
    probe.include_router(organizations_router, prefix="/v1")
    probe.include_router(admin_router, prefix="/v1")
    # FastAPI 0.137+ nests included routers: app.routes holds
    # router-relative paths, so enumerate through the same derivation
    # every reader uses (route_scopes.route_templates) and yield
    # (route, template) pairs carrying the full /v1 path
    from letta.server.rest_api.route_scopes import route_templates

    return [
        (route, path)
        for route, _methods, path in route_templates(probe)
        if getattr(route, "methods", None) and path.startswith("/v1")
    ]


def _dependency_names(dependant, seen=None):
    seen = seen or set()
    names = set()
    for dependency in dependant.dependencies:
        if id(dependency) in seen:
            continue
        seen.add(id(dependency))
        names.add(getattr(dependency.call, "__name__", str(dependency.call)))
        names |= _dependency_names(dependency, seen)
    return names


def test_every_data_plane_route_carries_get_headers():
    from letta.server.rest_api.route_scopes import ROUTE_SCOPES

    # no vacuous pass: the routes inspected must be exactly the
    # registry's app/app_no_user entries under /v1 — if the enumeration
    # matched nothing, this fails instead of silently passing
    expected = {path for path, scope_kind in ROUTE_SCOPES.items() if scope_kind in ("app", "app_no_user")}
    inspected = set()
    missing = []
    for route, path in _real_routes():
        scope_kind = ROUTE_SCOPES.get(path)
        if scope_kind not in ("app", "app_no_user"):
            continue
        inspected.add(path)
        names = _dependency_names(route.dependant)
        if "get_headers" not in names:
            missing.append((path, sorted(route.methods), sorted(names)))
    assert inspected == expected, (
        f"the enumeration inspected {len(inspected)} of {len(expected)} app/app_no_user routes "
        f"(missing from inspection: {sorted(expected - inspected)[:8]})"
    )
    assert missing == [], missing


def _router_files():
    directory = Path(__file__).parents[2] / "letta/server/rest_api/routers/v1"
    return [p for p in sorted(directory.glob("*.py")) if p.name not in {"users.py", "__init__.py"}]


def _actor_violations(tree):
    violations = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr in {"get_actor_or_default_async", "get_actor_by_id_async"}):
            continue
        arg_exprs = [kw.value for kw in node.keywords if kw.arg in {"actor_id", "user_id"}]
        if not arg_exprs and node.args:
            arg_exprs = [node.args[0]]
        for expr in arg_exprs:
            ok = (
                isinstance(expr, ast.Constant) and expr.value is None
            ) or (
                isinstance(expr, ast.Attribute)
                and isinstance(expr.value, ast.Name)
                and expr.value.id == "headers"
                and expr.attr in {"actor", "actor_id"}
            )
            if not ok:
                violations.append((node.lineno, ast.dump(expr)[:80]))
    return violations


def _body_user_violations(tree):
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {"user", "user_id"}:
            base = node.value
            if isinstance(base, ast.Name) and base.id in {"request", "body", "payload", "data", "chat_request", "create_request", "update_request"}:
                violations.append((node.lineno, f"{base.id}.{node.attr}"))
    return violations


def test_the_ast_lint_catches_non_header_actor_resolution_and_body_users():
    violations = []
    for path in _router_files():
        tree = ast.parse(path.read_text())
        violations += [(path.name, *v) for v in _actor_violations(tree)]
        violations += [(path.name, *v) for v in _body_user_violations(tree)]
    assert violations == [], violations
    # and chat_completions specifically no longer reads a body user
    chat = (Path(__file__).parents[2] / "letta/server/rest_api/routers/v1/chat_completions.py").read_text()
    assert "request.user" not in chat, chat


# ---- the experimental params keep every field the async message path reads ----


def test_experimental_params_keep_the_v1_agent_message_async_field():
    from letta.server.rest_api.dependencies import ExperimentalParams

    params = ExperimentalParams(
        message_async=True,
        letta_v1_agent=True,
        letta_v1_agent_message_async=True,
    )
    # agents.py reads this field on the async message path; a v1 agent
    # request must not raise AttributeError
    assert params.letta_v1_agent_message_async is True
    assert params.letta_v1_agent is True

    # and get_headers still parses the header into it
    from letta.server.rest_api.dependencies import get_headers

    import inspect

    signature = inspect.signature(get_headers)
    assert "letta_v1_agent_message_async" in signature.parameters
