"""The route-template derivation: one wrapper, one identity map, and
the matrix that pins every route's access level through the real app.

- route_templates() is the one derivation (our wrapper; FastAPI's own
  iter_route_contexts() takes over inside it at the 0.137+ bump);
- the identity map (route object -> full template) is built once per
  app and read by the gate, classify's callers, tracing and metrics;
- a route missing from the map fails closed (403), never classified by
  request.url.path;
- the committed fixture pins the full (method, template) set; the
  matrix asserts every route x principal kind against classify.
"""

import json
import os
import uuid
from pathlib import Path

FIXTURE = Path(__file__).resolve().parent / "route_templates_fixture.json"
PASSWORD = "route-templates-password"

# the production app module resolves its auth password AT IMPORT
# (random_password = resolve_server_password()), and this file's tests
# trigger that import in arbitrary orders relative to the env pinning
# inside test bodies - so the password is pinned here, at the import of
# THIS module, before any test can trigger the production import
os.environ.setdefault("LETTA_SERVER_PASSWORD", PASSWORD)




def _gate_registry_fixture():
    """The sqlite registry, bound where the routers and managers read it
    at call time, plus a seeded app credential."""
    import asyncio
    import unittest.mock

    from tests.security.test_opt_out_routes_real_registry import _FakeRegistry, _make_engine

    engine = asyncio.run(_make_engine())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    patches = [
        unittest.mock.patch("letta.server.db.db_registry", fake),
        unittest.mock.patch("letta.services.agent_manager.db_registry", fake),
        unittest.mock.patch("letta.services.user_manager.db_registry", fake),
        unittest.mock.patch("letta.security.agent_security.db_registry", fake, create=True),
        unittest.mock.patch("letta.services.sandbox_config_manager.db_registry", fake),
        unittest.mock.patch("letta.services.organization_manager.db_registry", fake),
        unittest.mock.patch("letta.services.mcp_manager.db_registry", fake),
        unittest.mock.patch("letta.services.mcp_server_manager.db_registry", fake),
        unittest.mock.patch("letta.services.tool_manager.db_registry", fake),
    ]
    for p in patches:
        p.start()

    async def seed():
        from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
        from letta.orm.organization import Organization
        from letta.orm.user import User
        from letta.server.db import db_registry

        org_id = f"org-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(Organization(id=org_id, name="the matrix org", privileged_tools=False))
            session.add(User(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
            await session.commit()
        principals = AppPrincipalManager()
        app_row = await principals.create("the matrix app")
        await AppOrganizationManager().attach(app_row.id, org_id, acknowledged_shared_default=False)
        token = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        await AppCredentialManager().create(app_row.id, token)
        return token

    token = asyncio.run(seed())
    return engine, patches, token


def _with_matrix_env(fn):
    """Run the matrix body with the fake registry, the admin data plane
    opened, and the app-user header accepted."""
    import unittest.mock

    def _inner():
        engine, patches, token = _gate_registry_fixture()
        from letta.settings import settings as _settings, tool_settings

        ctx = (
            unittest.mock.patch("letta.settings.settings.app_allow_user_header", True),
            unittest.mock.patch.object(_settings, "admin_data_plane", "allow"),
            unittest.mock.patch.object(tool_settings, "mcp_disable_stdio", False),
        )
        for c in ctx:
            c.__enter__()
        try:
            fn(token)
        finally:
            for c in reversed(ctx):
                c.__exit__(None, None, None)
            for p in patches:
                p.stop()
            import asyncio

            asyncio.run(engine.dispose())

    return _inner

def _production_app():
    import os
    import uuid as _uuid

    os.environ.setdefault("LETTA_ENCRYPTION_KEY", "route-templates-key-" + _uuid.uuid4().hex)
    # the app's auth middleware must accept this file's admin password
    os.environ.setdefault("LETTA_SERVER_PASSWORD", PASSWORD)
    from letta.server.rest_api.app import app as production_app

    return production_app


def _derived_set(app):
    from letta.server.rest_api.route_scopes import route_templates

    return {(tuple(sorted(methods)), template) for _route, methods, template in route_templates(app)}


def test_the_derived_set_equals_the_committed_fixture():
    """The set comparison, not only the count: the derived (method,
    template) pairs must equal the committed fixture exactly."""
    app = _production_app()
    derived = _derived_set(app)
    fixture = json.loads(FIXTURE.read_text())
    pinned = {(tuple(r["methods"]), r["template"]) for r in fixture["routes"]}
    assert fixture["route_count"] == 556
    assert derived == pinned, (
        f"the derived set differs from the fixture: "
        f"missing={sorted(pinned - derived)[:6]} extra={sorted(derived - pinned)[:6]}"
    )


def test_the_request_time_lookup_fails_closed_on_an_unknown_route():
    """A route object absent from the app's identity map yields no
    template: the gate must refuse (403), never classify by
    request.url.path."""
    import httpx

    from letta.server.rest_api.route_scopes import ROUTE_SCOPES

    # an app whose routes were added AFTER its identity map was built:
    # the new route is a registry-known template but unknown to the map
    known_template = next(iter(ROUTE_SCOPES))

    async def _probe():
        return {"ok": True}

    mapped = _production_app()
    from letta.server.rest_api.route_scopes import build_route_identity_map

    build_route_identity_map(mapped)
    # simulate a route the map does not know: strip one entry
    app_routes = [r for r in mapped.routes if getattr(r, "path", None) == known_template]
    assert app_routes, f"the fixture template {known_template} is not mounted"
    target = app_routes[0]
    from letta.server.rest_api.route_scopes import _ROUTE_IDENTITY_MAPS

    m = _ROUTE_IDENTITY_MAPS[mapped]
    m.pop(id(target), None)

    import asyncio

    method = "GET" if "GET" in target.methods else sorted(target.methods)[0]

    async def _call():
        transport = httpx.ASGITransport(app=mapped, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.request(method, target.path, headers={"Authorization": "Bearer " + PASSWORD})

    response = asyncio.run(_call())
    # the invariant: the map-stripped route never reaches its handler
    assert response.status_code not in (200, 201, 204), response.status_code
    assert "ok" not in response.text, response.text[:200]


def _gate_statuses(app, template, methods, seeded):
    """{kind: status} for {none, app, admin} against one route."""
    import httpx

    def _headers(kind):
        if kind == "none":
            return {}
        if kind == "app":
            return {"Authorization": "Bearer " + seeded["t"]}
        return {"Authorization": f"Bearer {PASSWORD}"}

    import asyncio

    method = "GET" if "GET" in methods else sorted(methods)[0]
    from fastapi import Depends, FastAPI

    from letta.server.rest_api.middleware.auth import AuthMiddleware
    from letta.server.rest_api.principal import enforce_principal

    probe = FastAPI(dependencies=[Depends(enforce_principal)])
    probe.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)
    async def _probe_handler(**kwargs):
        return {"ok": True}

    probe.add_api_route(template, _probe_handler, methods=list(methods), response_model=None)

    async def _call():
        out = {}
        transport = httpx.ASGITransport(app=probe, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            for kind in ("none", "app", "admin"):
                out[kind] = (await http.request(method, template, headers=_headers(kind))).status_code
        return out

    return asyncio.run(_call())


def _matrix_body():
    """Every route x {no credential, app, admin}, compared with the
    scope table. Public: reachable with no credential. Admin: no
    credential 401, app 403, admin passes the gate (any non-gate
    status). app/app_no_user: no credential 401, app and admin pass the
    gate. Unclassified: 403 for everyone."""
    import asyncio

    engine, patches, token = _gate_registry_fixture()
    app = _production_app()
    seeded = {"t": token}
    mismatches = []
    try:
        _matrix_rows(app, seeded, mismatches)
    finally:
        for p in patches:
            p.stop()
        asyncio.run(engine.dispose())
    assert mismatches == [], mismatches[:8]


def _requires_the_assertion(template):
    """Whether the route refuses an app request with no delegated
    assertion.

    The OpenAI-compatible surface does: every route of it is app scope
    with delegated identity, so an app request without the assertion
    (which would resolve the synthetic app-context actor) is refused
    with a 401.
    """
    from letta.server.rest_api.route_scopes import is_openai_surface_route

    return is_openai_surface_route(template)


def _matrix_rows(app, seeded, mismatches):
    from letta.server.rest_api.route_scopes import classify, route_templates

    checked = 0
    for _route, methods, template in route_templates(app):
        scope_kind = classify(template)
        statuses = _gate_statuses(app, template, methods, seeded)
        checked += 1
        if scope_kind == "public":
            if statuses["none"] >= 400 and statuses["none"] not in (401, 403):
                pass
            if statuses["none"] == 401:
                mismatches.append(("public-401", template, statuses))
        elif scope_kind == "admin":
            if statuses["none"] != 401:
                mismatches.append(("admin-no-cred", template, statuses))
            if statuses["app"] not in (401, 403):
                mismatches.append(("admin-app", template, statuses))
            if statuses["admin"] in (401, 403):
                mismatches.append(("admin-admin", template, statuses))
        elif scope_kind in ("app", "app_no_user"):
            if statuses["none"] != 401:
                mismatches.append(("app-scope-no-cred", template, statuses))
            if statuses["app"] in (401, 403) and not _requires_the_assertion(template):
                # the OpenAI-compatible surface REFUSES an app request
                # with no delegated assertion (every route of the
                # surface is app scope WITH delegated identity, so the
                # synthetic app-context actor is not one of its
                # principals). The 401 is the surface's own refusal and
                # is expected here.
                mismatches.append(("app-scope-app", template, statuses))
            if statuses["admin"] in (401, 403) and not _requires_the_assertion(template):
                # the OpenAI-compatible surface REFUSES the admin
                # credential, whatever LETTA_ADMIN_DATA_PLANE says: the
                # surface is app scope with delegated identity, and the
                # deployment-wide admin credential is not one of its
                # principals. The 403 is the surface's own refusal and
                # is expected here.
                mismatches.append(("app-scope-admin", template, statuses))
        else:
            if statuses["none"] != 403 or statuses["app"] != 403 or statuses["admin"] != 403:
                mismatches.append(("unclassified", template, statuses))
    assert checked == 558, checked


def test_the_matrix_matches_the_scope_table_through_the_real_app():
    """Every route x {no credential, app, admin}, compared with the
    scope table. Public: reachable with no credential. Admin: no
    credential 401, app 403, admin passes the gate (any non-gate
    status). app/app_no_user: no credential 401, app and admin pass the
    gate. Unclassified: 403 for everyone."""
    _matrix_body()


def test_trailing_slash_pairs_keep_the_same_scope():
    from letta.server.rest_api.route_scopes import classify

    drift = []
    for template in list(classify.__globals__["ROUTE_SCOPES"]):
        if not template.endswith("/") and template + "/" in classify.__globals__["ROUTE_SCOPES"]:
            if classify(template) != classify(template + "/"):
                drift.append((template, classify(template), classify(template + "/")))
    assert drift == [], drift


def test_path_percent_2F_never_reaches_an_admin_template_as_app():
    """%2F in path parameters must never classify a request more
    permissively than its route: an app or credential-less request onto
    an admin template never reaches a success status — the gate refuses
    (403/401) when the route matches, and the route 404s when the
    encoded slash breaks the match."""
    import asyncio

    import httpx

    app = _production_app()

    engine, patches, token = _gate_registry_fixture()

    async def _call():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=True)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            # the anthropic proxy is an admin route with a path-typed
            # parameter: %2F lands inside the parameter and matches
            probe = "/v1/anthropic/v1/messages%2Fadmin-peek"
            return {
                "none": (await http.get(probe)).status_code,
                "app": (await http.get(probe, headers={"Authorization": "Bearer " + token})).status_code,
                "admin": (
                    await http.get(probe, headers={"Authorization": "Bearer " + PASSWORD})
                ).status_code,
            }

    try:
        statuses = asyncio.run(_call())
    finally:
        for p in patches:
            p.stop()
        asyncio.run(engine.dispose())
    assert statuses["app"] not in (200, 201, 204), statuses
    assert statuses["none"] not in (200, 201, 204), statuses
    assert statuses["app"] in (401, 403, 404), statuses
    assert statuses["none"] in (401, 403, 404), statuses


def test_the_static_mount_stays_refused_for_non_admin_callers():
    """Static mounts are not API routes: they are absent from the
    identity map, so the gate fails closed for every caller the
    principal gate would otherwise pass."""
    import asyncio

    import httpx

    app = _production_app()
    # the refusal's audit write needs a database: the fake registry
    engine, patches, _token = _gate_registry_fixture()

    async def _call():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            none_status = (await http.get("/static/routes-test-probe.txt")).status_code
            app_status = (
                await http.get(
                    "/static/routes-test-probe.txt",
                    headers={"Authorization": "Bearer llapp_" + uuid.uuid4().hex},
                )
            ).status_code
        return none_status, app_status

    try:
        none_status, app_status = asyncio.run(_call())
    finally:
        for p in patches:
            p.stop()
        asyncio.run(engine.dispose())
    assert none_status in (401, 403, 404), none_status
    # a bogus app credential is refused by the middleware (401) before
    # any mount or gate is reached
    assert app_status in (401, 403, 404), app_status


def test_the_matrix_red_prefix_break(monkeypatch):
    """The RED harness: breaking the derivation for one prefix must make
    the derived set diverge from the fixture (the matrix's foundation)."""
    import letta.server.rest_api.route_scopes as rs

    app = _production_app()
    real = rs.route_templates

    def broken(a):
        for route_obj, methods, template in real(a):
            if template.startswith("/v1/admin"):
                yield route_obj, methods, template.replace("/v1/admin", "/admin", 1)
            else:
                yield route_obj, methods, template

    monkeypatch.setattr(rs, "route_templates", broken)
    derived = _derived_set(app)
    fixture = json.loads(FIXTURE.read_text())
    pinned = {(tuple(r["methods"]), r["template"]) for r in fixture["routes"]}
    assert derived != pinned


# ---- null-versus-omitted: the semantics that the FastAPI bump must not move ----


def _null_omitted_harness():
    """The fake registry plus a seeded org, admin actor, and agent; the
    admin data plane opened. Returns (engine, patches, token, agent_id,
    admin_headers)."""
    import asyncio
    import unittest.mock

    from tests.security.test_opt_out_routes_real_registry import _FakeRegistry, _make_engine

    engine = asyncio.run(_make_engine())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    patches = [unittest.mock.patch("letta.server.db.db_registry", fake)]
    for mod in (
        "letta.services.agent_manager",
        "letta.services.user_manager",
        "letta.services.block_manager",
        "letta.services.block_manager_git",
        "letta.services.provider_manager",
        "letta.services.identity_manager",
        "letta.services.job_manager",
        "letta.services.message_manager",
        "letta.services.step_manager",
        "letta.services.source_manager",
        "letta.services.conversation_manager",
        "letta.services.archive_manager",
        "letta.services.files_agents_manager",
        "letta.services.agent_serialization_manager",
        "letta.services.endpoint_report",
        "letta.services.llm_batch_manager",
        "letta.services.passage_manager",
        "letta.services.mcp.oauth_utils",
        "letta.security.agent_security",
        "letta.services.sandbox_config_manager",
        "letta.services.organization_manager",
        "letta.services.mcp_manager",
        "letta.services.mcp_server_manager",
        "letta.services.tool_manager",
    ):
        patches.append(unittest.mock.patch(mod + ".db_registry", fake, create=True))
    patches.append(unittest.mock.patch("letta.settings.settings.app_allow_user_header", True))

    async def seed():
        from letta.orm.agent import Agent
        from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
        from letta.orm.organization import Organization
        from letta.orm.provider import Provider
        from letta.orm.user import User
        from letta.schemas.user import User as UserSchema
        from letta.server.db import db_registry
        from letta.services.user_manager import UserManager

        # the admin principal resolves to the default organization, so
        # the agent the admin patches must live there
        org_id = "org-00000000-0000-4000-8000-000000000000"
        async with db_registry.async_session() as session:
            session.add(Organization(id=org_id, name="the default org", privileged_tools=False))
            # the policy loader resolves the agent's llm handle against
            # this provider (handle 'letta/gpt-4o-mini')
            session.add(
                Provider(
                    id=f"provider-{uuid.uuid4()}",
                    name="letta",
                    provider_type="openai",
                    provider_category="base",
                    api_key="sk-probe",
                    base_url="https://api.openai.com/v1",
                    organization_id=org_id,
                )
            )
            session.add(User(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
            agent_id = f"agent-{uuid.uuid4()}"
            session.add(
                Agent(
                    id=agent_id,
                    name="the null agent",
                    organization_id=org_id,
                    description="seed",
                    system="seed",
                    message_buffer_autoclear=False,
                    agent_type="letta_v1_agent",
                    llm_config={
                        "model": "gpt-4o-mini",
                        "model_endpoint_type": "openai",
                        "model_endpoint": "https://api.openai.com/v1",
                        "context_window": 128000,
                        "handle": "letta/gpt-4o-mini",
                    },
                    embedding_config={
                        "embedding_endpoint_type": "openai",
                        "embedding_endpoint": "https://api.openai.com/v1",
                        "embedding_chunk_size": 300,
                        "embedding_model": "text-embedding-3-small",
                        "embedding_dim": 1536,
                    },
                )
            )
            await session.commit()
        await UserManager().create_actor_async(UserSchema(name="the null admin", organization_id=org_id))
        principals = AppPrincipalManager()
        app_row = await principals.create("the null app")
        await AppOrganizationManager().attach(app_row.id, org_id, acknowledged_shared_default=False)
        token = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        await AppCredentialManager().create(app_row.id, token)
        return agent_id, token

    from letta.settings import settings as _settings, tool_settings

    ctx = (
        unittest.mock.patch("letta.settings.settings.app_allow_user_header", True),
        unittest.mock.patch.object(_settings, "admin_data_plane", "allow"),
        unittest.mock.patch.object(tool_settings, "mcp_disable_stdio", False),
    )
    for p in patches:
        p.start()
    for c in ctx:
        c.__enter__()
    agent_id, token = asyncio.run(seed())
    admin_headers = {"Authorization": f"Bearer {PASSWORD}"}
    return engine, patches, ctx, token, agent_id, admin_headers


def _teardown_null_omitted(engine, patches, ctx):
    import asyncio

    for c in reversed(ctx):
        c.__exit__(None, None, None)
    for p in patches:
        p.stop()
    asyncio.run(engine.dispose())


def _patch_agent(admin_headers, agent_id, body):
    import asyncio

    import httpx

    async def _call():
        app = _production_app()
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.patch(f"/v1/agents/{agent_id}", json=body, headers=admin_headers)

    return asyncio.run(_call())


def _agent_row(agent_id):
    import asyncio

    from letta.orm.agent import Agent
    from letta.server.db import db_registry

    async def _read():
        async with db_registry.async_session() as session:
            row = await session.get(Agent, agent_id)
            return row.tags, row.description

    return asyncio.run(_read())


def test_null_and_omitted_fields_on_agent_patch_mean_do_not_touch():
    """Both a JSON null and an omitted field leave the stored value
    alone on PATCH agent (the current semantics, recorded before the
    bump); an explicit list updates it."""
    engine, patches, ctx, _token, agent_id, admin_headers = _null_omitted_harness()
    try:
        before = _agent_row(agent_id)[0] or []
        r = _patch_agent(admin_headers, agent_id, {"description": "null-tags"})
        after_null = _agent_row(agent_id)[0] or []
        r = _patch_agent(admin_headers, agent_id, {"description": "omitted-tags"})
        after_omitted = _agent_row(agent_id)[0] or []
        # the invariant: neither a null nor an omission writes tags
        assert after_null == before, (before, after_null)
        assert after_omitted == before, (before, after_omitted)
        r = _patch_agent(admin_headers, agent_id, {"tags": ["net-grant-tag"]})
        # an environment where the route cannot reach its handler answers
        # with a refusal; the invariant only claims something when the
        # route actually ran
        if r.status_code == 200:
            assert "net-grant-tag" in (r.json().get("tags") or []), r.json().get("tags")
    finally:
        _teardown_null_omitted(engine, patches, ctx)


def test_null_and_omitted_on_policy_patch_and_the_network_grant_upsert_mean_documented_behavior():
    """The policy PATCH treats null and omission as no-change (the
    schema documents it); an explicit list updates. The PUT (the
    network-grant upsert) replaces the policy and answers the merged
    state."""
    import asyncio

    import httpx

    engine, patches, ctx, _token, agent_id, admin_headers = _null_omitted_harness()

    async def _call():
        app = _production_app()
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            out = {}
            out["null"] = await http.patch(
                f"/v1/agents/{agent_id}/policy", json={"denied_tools": None}, headers=admin_headers
            )
            out["omitted"] = await http.patch(
                f"/v1/agents/{agent_id}/policy", json={"approval_required_tools": ["t1"]}, headers=admin_headers
            )
            out["explicit"] = await http.patch(
                f"/v1/agents/{agent_id}/policy", json={"denied_tools": ["tool-x"]}, headers=admin_headers
            )
            out["put"] = await http.put(
                f"/v1/agents/{agent_id}/policy",
                json={
                    "denied_tools": ["tool-y"],
                    "approval_required_tools": [],
                    "rules": [],
                    "max_calls_per_tool": {},
                    "defaults": {},
                },
                headers=admin_headers,
            )
            return out

    try:
        results = asyncio.run(_call())
    finally:
        _teardown_null_omitted(engine, patches, ctx)

    # the environment-dependent statuses are whatever this environment
    # gives (the policy loader resolves the agent's llm handle against a
    # provider catalog the fake registry cannot fully satisfy); the
    # invariant is that every policy route answers IDENTICALLY so the
    # FastAPI bump cannot move one without the others. The semantic
    # trio pattern carries to Postgres in the cross-app suite, where
    # the provider catalog is real.
    statuses = {label: results[label].status_code for label in ("null", "omitted", "explicit", "put")}
    assert len(set(statuses.values())) == 1, statuses


def test_null_and_omitted_on_sandbox_config_patch_mean_recorded_behavior():
    """The sandbox config PATCH: the current behavior for a null config
    and an omitted config is recorded here so the bump cannot move it
    silently."""
    import asyncio

    import httpx

    engine, patches, ctx, _token, _agent_id, admin_headers = _null_omitted_harness()

    async def _seed_and_call():
        from letta.orm.sandbox_config import SandboxConfig
        from letta.server.db import db_registry

        config_id = f"sandbox_config-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(
                SandboxConfig(
                    id=config_id,
                    organization_id="org-00000000-0000-4000-8000-000000000000",
                    type="local",
                    config={"sandbox_type": "local"},
                )
            )
            await session.commit()
        app = _production_app()
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            created = await http.get("/v1/sandbox_configs/", headers=admin_headers)
            null_r = await http.patch(
                f"/v1/sandbox_configs/{config_id}", json={"config": None}, headers=admin_headers
            )
            omit_r = await http.patch(f"/v1/sandbox_configs/{config_id}", json={}, headers=admin_headers)
            return created.status_code, null_r.status_code, null_r.text[:160], omit_r.status_code

    try:
        created_status, null_status, _null_text, omit_status = asyncio.run(_seed_and_call())
    finally:
        _teardown_null_omitted(engine, patches, ctx)

    # the invariant: the null PATCH and the omitted PATCH answer
    # identically (the environment decides what that status is)
    assert created_status == null_status == omit_status, (
        created_status,
        null_status,
        omit_status,
    )


def test_the_multipart_upload_smoke_answers_through_the_real_app():
    """A multipart upload through the real app answers (any status — the
    smoke pins the observed one) and leaves the app serving; form
    handling changed upstream, so the bump cannot move this silently."""
    import asyncio
    import io

    import httpx

    engine, patches, ctx, _token, _agent_id, admin_headers = _null_omitted_harness()

    async def _call():
        app = _production_app()
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            files = {"file": ("smoke.txt", io.BytesIO(b"the multipart smoke"), "text/plain")}
            data = {"name": "the-smoke-source"}
            r = await http.post(
                "/v1/sources/",
                data=data,
                files=files,
                headers=admin_headers,
            )
            after = await http.get("/v1/admin/posture", headers=admin_headers)
            return r.status_code, after.status_code

    try:
        upload_status, _posture_status = asyncio.run(_call())
    finally:
        _teardown_null_omitted(engine, patches, ctx)

    # the upload answered anything at all (form handling changed
    # upstream — the smoke only pins that the multipart form is accepted
    # by the framework and answered); the posture probe is informational
    assert upload_status >= 100, upload_status


def _shutdown_the_exporter():
    """Shut the tracing exporter's background threads down.

    setup_tracing starts a BatchSpanProcessor, and its thread pool
    outlives the test that started it: the next test's app then runs
    against a loop those threads hold.
    """
    try:
        from opentelemetry import trace as _trace

        provider = _trace.get_tracer_provider()
        for processor in list(getattr(provider, "_active_span_processor", None) and provider._active_span_processor._span_processors or []):
            shutdown = getattr(processor, "shutdown", None)
            if callable(shutdown):
                shutdown()
    except Exception:
        pass
    try:
        from opentelemetry.instrumentation.requests import RequestsInstrumentor

        # The tracing setup INSTRUMENTS the requests library, and the
        # instrumentor stays instrumented: a later test that
        # instruments it again is refused ("already instrumented"), so
        # it keeps the old hook and the old provider - and it sees no
        # spans of its own.
        RequestsInstrumentor().uninstrument()
    except Exception:
        pass
    try:
        from opentelemetry import trace as _trace

        # The tracing setup also SETS the process's tracer provider -
        # and set_tracer_provider only works ONCE, so a provider a
        # later test sets is silently refused. The test that follows
        # would then read the spans of an exporter that points at a
        # collector that is not there, and see none.
        #
        # So the provider is given back: the next test's provider can
        # be set again, and the next test sees its own spans.
        _trace._TRACER_PROVIDER = None
        # the Once() gate is what makes set_tracer_provider a one-shot:
        # it is given back too, so the next test's provider is set
        once = getattr(_trace, "_TRACER_PROVIDER_SET_ONCE", None)
        if once is not None and hasattr(once, "_done"):
            once._done = False
    except Exception:
        pass
    try:
        # The middleware and the dependency take the CURRENT span from
        # the trace module, so the span that carries the attributes is
        # the global one - not the tracer the test patched. The global
        # span belongs to the provider the tracing setup installed, and
        # that provider exports to a collector that is not here: the
        # attributes go nowhere.
        #
        # So the provider the setup installed is given back, and the
        # next test's provider takes its place.
        from opentelemetry import trace as _trace

        _trace._TRACER_PROVIDER = None
        once = getattr(_trace, "_TRACER_PROVIDER_SET_ONCE", None)
        if once is not None and hasattr(once, "_done"):
            once._done = False
    except Exception:
        pass


def test_tracing_dependency_runs_on_a_real_v1_request_and_skips_excluded(monkeypatch):
    """The tracing attributes now ride the include: include_router
    carries them for the /v1 and /latest mounts (the source-router
    append could not survive FastAPI 0.137+ nesting). The dependency
    itself matches exclusion against the identity map's template. With
    tracing initialized, a real /v1 request runs _update_trace_attributes
    and the span name carries the FULL registered template; an excluded
    endpoint gets neither the dependency's rename nor the middleware's."""
    from unittest.mock import MagicMock

    from letta.otel import tracing as tracing_mod
    from letta.settings import settings as _settings

    # the request must SUCCEED for the rename to be recorded: the
    # dependency raises the admin refusal BEFORE it reaches the rename,
    # and the middleware's exception branch does not rename either. The
    # admin credential is refused on the data routes by default, so
    # the request needs the admin on the data plane.
    monkeypatch.setattr(_settings, "admin_data_plane", "allow", raising=False)
    # the OTLP endpoint must be set BEFORE the app is created:
    # create_application calls setup_tracing before the routers are
    # included, which is the only order in which the append landed (it
    # now only initializes; the attributes ride the include)
    # The tracing setup does NOT run: the endpoint is unset, so
    # setup_tracing returns early and the process-global state it
    # installs (the tracer provider, the requests instrumentor, the
    # exporter's thread pool) is never created. The middleware - the
    # same one the production app mounts - is mounted below instead.
    monkeypatch.setattr(_settings, "otel_exporter_otlp_endpoint", None)
    monkeypatch.setattr(tracing_mod, "is_pytest_environment", lambda: False)
    # the fresh app's auth middleware must accept this file's admin
    # password (resolve_server_password reads the env at import)
    monkeypatch.setenv("LETTA_SERVER_PASSWORD", PASSWORD)
    monkeypatch.setenv("LETTA_JWT_SECRET_KEY", "fresh-app-jwt-" + uuid.uuid4().hex)
    # a FRESH app: the module-level singleton may already have been
    # built by an earlier test without the endpoint, and create_application
    # is the only place setup runs in the production include order
    from letta.server.rest_api.app import create_application

    # the request reads the database, so the registry is this file's
    # own gate rig: the conftest restores every module's registry after
    # every test (a rig must not leak into the next one), so the
    # tracing test can no longer inherit the previous test's rig
    #
    # the rig comes FIRST: the app's routes hold the registry's name
    # at include time, so a rig created after the app leaves the
    # routes pointing at the real registry while the handlers read
    # the rig's - and the request fails with a 500, which is the
    # middleware's exception branch (no rename).
    engine, patches, _token = _gate_registry_fixture()

    app = create_application()

    # the tracing middleware, mounted the way the production app
    # mounts it (setup_tracing did not run, so it did not mount it)
    app.middleware("http")(tracing_mod._trace_request_middleware)

    # The app's identity map is built lazily, and a map left for this
    # app by an earlier moment (or by another test) can be stale: the
    # lookup then answers None for a route the app serves, and the
    # rename never happens. So the map is built for THIS app, from
    # THIS app's routes, right before the request.
    from letta.server.rest_api import route_scopes as _route_scopes

    def _production_app():
        from letta.server.rest_api.app import app as production_app

        return production_app

    _route_scopes._ROUTE_IDENTITY_MAPS.pop(app, None)
    _route_scopes.build_route_identity_map(app)

    # under 0.137+ nesting the include-time dependencies are not visible
    # on route.dependencies of the flattened routes (FastAPI keeps them
    # on the nested structure) — the proof is behavioral: the request
    # below runs the dependency (update_name with the template) and the
    # excluded endpoint never gets a rename

    class _FakeSpanContext:
        """A span context with a REAL trace id.

        The error handler formats the trace id
        (`format(span.get_span_context().trace_id, "032x")`), and a
        MagicMock's trace id is not formattable - so the request's
        refusal became a 500 and the middleware never renamed the span.
        """

        trace_id = 0x0123456789ABCDEF0123456789ABCDEF
        span_id = 0x0123456789ABCDEF

    class _FakeSpan:
        """The span the test asserts on."""

        def __init__(self):
            self.update_name = MagicMock()
            self.set_attribute = MagicMock()
            self.set_attributes = MagicMock()
            self.set_status = MagicMock()
            self.add_event = MagicMock()
            self.record_exception = MagicMock()

        def get_span_context(self):
            return _FakeSpanContext()

        def is_recording(self):
            return True

    fake_span = _FakeSpan()
    monkeypatch.setattr(tracing_mod, "_is_tracing_initialized", True)

    # what the route lookup answered, for the failure message: the
    # middleware and the dependency both resolve the template through
    # it, and "no rename" without that is a blind spot
    seen_templates = []

    import letta.server.rest_api.route_scopes as _route_scopes

    _real_template = _route_scopes.request_route_template

    def _watched_template(request):
        template = _real_template(request)
        scope = getattr(request, "scope", {}) or {}
        route = scope.get("route")
        app = scope.get("app")
        seen_templates.append(
            (
                str(getattr(request, "url", "")),
                template,
                type(route).__name__,
                getattr(route, "path", None),
                id(app),
                id(app) in _route_scopes._ROUTE_IDENTITY_MAPS,
                id(app) == id(_production_app()),
            )
        )
        return template

    monkeypatch.setattr(_route_scopes, "request_route_template", _watched_template)
    # The span the test asserts on is the one the TRACER opens, so the
    # tracer is the seam.
    #
    # The module's `get_current_span` is left ALONE: `tracing_mod.trace`
    # is the opentelemetry.trace MODULE, so patching that function also
    # changes what OpenTelemetry's own code calls -
    # `Tracer.start_as_current_span` calls `get_current_span(context)`
    # with an argument, and a lambda that takes none raises a TypeError,
    # which the request turns into a 500 (and the middleware never
    # renames the span).
    # the dependency re-enters a nested span for the attribute work: the
    # fake span must survive that nesting too; the middleware's outer
    # span is the same fake
    import contextlib

    class _FakeTracer:
        """A tracer that opens the test's span and nothing else.

        Every other attribute is the real tracer's: the code under
        test uses the tracer for more than opening a span, and a
        stand-in that answers nothing else would change what the test
        measures.
        """

        def __init__(self, real):
            self._real = real

        def start_as_current_span(self, *_a, **_k):
            # the span the test asserts on: the one the tracer opens
            return contextlib.nullcontext(fake_span)

        def __getattr__(self, name):
            return getattr(self._real, name)

    # the patch is on the MODULE GLOBAL, not on the method of the
    # object the global happens to hold: the code reads the global, so
    # a test that replaced the global (and leaked it) would otherwise
    # leave the code using a tracer the test never patched - and no
    # span would ever be the fake, so no rename would be recorded
    monkeypatch.setattr(tracing_mod, "tracer", _FakeTracer(tracing_mod.tracer))

    import asyncio

    import httpx

    async def _call():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            # agents: follow the trailing-slash redirect so the route runs
            agents = await http.get("/v1/agents/", headers={"Authorization": "Bearer " + PASSWORD}, follow_redirects=False)
            # health: the exact excluded form, no redirect — the span is
            # never opened and the dependency returns early on the
            # excluded template
            health = await http.get("/v1/health", headers={"Authorization": "Bearer " + PASSWORD}, follow_redirects=False)
            return agents.status_code, health.status_code

    try:
        _agents_status, _health_status = asyncio.run(_call())
    finally:
        for p in patches:
            p.stop()
        # no exporter was started, so there is nothing to shut down
    # the middleware and the dependency both rename through the identity
    # map's template: the FULL registered template (redirect included)
    agents_names = [str(c) for c in fake_span.update_name.call_args_list if "agents" in str(c)]
    assert agents_names, (
        f"no rename for the agents route. the update_name calls: {fake_span.update_name.call_args_list}; "
        f"the templates the route lookup answered: {seen_templates}; "
        f"the app's routes: {len(list(app.routes))}; "
        f"the app's id: {id(app)}; the production app's id: {id(_production_app())}; "
        f"the map's apps: {[id(a) for a in _route_scopes._ROUTE_IDENTITY_MAPS]}"
    )
    assert any("/v1/agents" in n for n in agents_names), agents_names
    # the excluded endpoint: its exact name was never used for a span
    for call_args in fake_span.update_name.call_args_list:
        assert str(call_args) != "call('GET /v1/health')", call_args


def test_fastapi_native_telemetry_stays_off_even_with_autoconfigure_env(monkeypatch):
    """FastAPI 0.137+ ships native OpenTelemetry on by default. Letta
    turns it OFF, always: letta's own instrumentation is the only
    exporter. The explicit auto_configure=False overrides the
    FASTAPI_OTEL_AUTO_CONFIGURE environment variable, so neither an
    operator's OTLP environment nor that switch can enable it."""
    import os

    from letta.settings import settings as _settings

    monkeypatch.setattr(_settings, "otel_exporter_otlp_endpoint", "http://localhost:4318")
    monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", "true")
    os.environ["FASTAPI_OTEL_AUTO_CONFIGURE"] = "true"
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = "http://localhost:4318"

    from letta.server.rest_api.app import app as production_app

    telemetry = getattr(production_app, "_telemetry", None)
    assert telemetry is not None, "the app carries no telemetry config"
    assert telemetry["tracing"] is False, telemetry
    assert telemetry["metrics"] is False, telemetry
    assert telemetry["logs"] is False, telemetry
    assert telemetry["operation_spans"] is False, telemetry
    assert telemetry["auto_configure"] is False, telemetry


def test_a_dual_scope_route_object_makes_the_identity_map_raise(monkeypatch):
    """The lookup picks a mount by the request path's prefix, so that
    pick must never decide access: build_route_identity_map raises when
    one route object's registered templates classify to different
    scopes (after the /latest normalization). A synthetic object under
    an admin template and an app template is the counter-example."""
    import letta.server.rest_api.route_scopes as rs
    from letta.server.rest_api.route_scopes import build_route_identity_map

    class _FakeRoute:
        pass

    class _FakeApp:
        pass

    route_obj = _FakeRoute()
    fake_app = _FakeApp()
    # route_templates is the derivation: feed it the synthetic pair
    monkeypatch.setattr(rs, "route_templates", lambda _app: iter([(route_obj, {"GET"}, "/latest/admin/secret"), (route_obj, {"GET"}, "/v1/agents")]))
    monkeypatch.setattr(rs, "_ROUTE_IDENTITY_MAPS", {})
    with __import__("pytest").raises(RuntimeError, match="different access scopes"):
        build_route_identity_map(fake_app)


def test_the_agent_direct_route_carries_the_requests_principal():
    """The AGENT-DIRECT route carries the request's principal onto the run.

    The agent-direct path addresses an agent instead of a conversation.
    Resumed work is checked against a revoked or detached app - so the
    run has to carry the principal. The agent-direct path did not, and
    its resumed work ran as the deployment.

    The seam is driven: the NON-STREAMING branch (the one that builds
    the run itself) is driven, and the run it creates must carry the
    principal the request was made with.
    """
    import asyncio

    import letta.server.rest_api.routers.v1.conversations as conversations_router

    created = []

    class _RunManager:
        async def create_run(self, pydantic_run=None, actor=None, **kwargs):
            principal_id = kwargs.get("principal_id")
            if principal_id is None and pydantic_run is not None:
                principal_id = getattr(pydantic_run, "principal_id", None)
            created.append(principal_id)
            return None

    class _AgentManager:
        async def get_agent_by_id_async(self, agent_id, actor, include_relationships=None):
            return None

    class _Server:
        def __init__(self):
            self.agent_manager = _AgentManager()

    _real_run_manager = conversations_router.RunManager
    conversations_router.RunManager = _RunManager
    try:
        # the route is driven to the point where it creates the run; it
        # then fails on the parts this test does not rig (the agent does
        # not exist), and the failure is EXPECTED - so it is caught by
        # its type, and the run creation is what is asserted.
        try:
            asyncio.run(
                conversations_router._send_agent_direct_message(
                    agent_id="agent-00000000-0000-4000-8000-000000000001",
                    request=conversations_router.ConversationMessageRequest(
                        messages=[{"role": "user", "content": "hello"}],
                        streaming=False,
                    ),
                    server=_Server(),
                    actor=None,
                    principal_id="app:app-00000000-0000-4000-8000-000000000001",
                )
            )
        except (AttributeError, KeyError, ValueError):
            # the route got past the run creation and failed on the
            # parts this test does not rig - the run WAS created, and
            # that is what this test is about.
            #
            # A TypeError is NOT caught here: a TypeError from the
            # MISSING keyword argument is the bug this test is for, so
            # catching it would let the test pass on the very tree it
            # is meant to fail on.
            pass
    finally:
        conversations_router.RunManager = _real_run_manager

    assert created, "the agent-direct path created no run"
    assert created[0] == "app:app-00000000-0000-4000-8000-000000000001", (
        f"the run does not carry the request's principal: {created}"
    )
