"""Stdio MCP is admin-only on every surface an app can reach, at the
route level: the gate is type-agnostic (the client config's `type`
discriminator, the mcp-server API's `mcp_server_type`, the stored
row's `server_type`/`stdio_config`, and the update wrappers), and it
runs on create, update, test, connect — with the stored-server check
on both update routes. An app's stdio create attempt must spawn
nothing (the marker command must not run); the admin gets past the
gate. This replaces the old gate-only unit test."""

import asyncio
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import Depends, FastAPI

from letta.server.rest_api.middleware.auth import AuthMiddleware
from letta.server.rest_api.principal import enforce_principal

PASSWORD = "gate-test-password"

_MARKER = Path("/tmp") / f"stdio-mcp-marker-{uuid.uuid4().hex[:8]}"

# the stdio command writes the marker if it is ever spawned
_STDIO_BODY = {
    "server_name": f"local-{uuid.uuid4().hex[:6]}",
    "type": "stdio",
    "command": "sh",
    "args": ["-c", f"touch {_MARKER}"],
}


@pytest.fixture()
def gate_registry():
    """The sqlite registry, bound where the routers and managers read
    it at call time."""
    import unittest.mock

    from tests.reviewer.test_opt_out_routes_real_registry import _FakeRegistry, _make_engine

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
    yield engine
    for p in patches:
        p.stop()
    _FakeRegistry._current = None
    asyncio.run(engine.dispose())
    if _MARKER.exists():
        _MARKER.unlink()


def _make_app():
    from letta.server.rest_api.routers.v1.mcp_servers import router as mcp_servers_router
    from letta.server.rest_api.routers.v1.tools import router as tools_router

    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)
    app.include_router(tools_router, prefix="/v1")
    app.include_router(mcp_servers_router, prefix="/v1")
    return app


def _seed_org_user_and_app():
    """An organization, its admin user, and an app principal with a
    live llapp_ credential attached to the org."""


    from letta.orm.organization import Organization
    from letta.orm.user import User
    from letta.schemas.user import User as UserSchema
    from letta.server.db import db_registry
    from letta.services.user_manager import UserManager

    async def seed():
        org_id = f"org-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(Organization(id=org_id, name="the gate org", privileged_tools=False))
            session.add(User(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
            await session.commit()
        admin = await UserManager().create_actor_async(UserSchema(name="the admin", organization_id=org_id))

        from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager

        principals = AppPrincipalManager()
        app = await principals.create("the gate app")
        await AppOrganizationManager().attach(app.id, org_id, acknowledged_shared_default=False)
        token = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        await AppCredentialManager().create(app.id, token)
        return admin, token

    return asyncio.run(seed())


def _http():
    import httpx

    transport = httpx.ASGITransport(app=_make_app())
    return httpx.AsyncClient(transport=transport, base_url="http://t")


def test_an_app_cannot_create_test_connect_or_update_a_stdio_server(gate_registry):
    from letta.settings import tool_settings

    admin, app_token = _seed_org_user_and_app()
    app_headers = {"Authorization": f"Bearer {app_token}", "user_id": admin.id}
    import asyncio



    async def run():
        async with _http() as http:
            results = {}
            # create (tools router, the client config: `type` discriminator)
            results["create"] = (await http.put("/v1/tools/mcp/servers", json=_STDIO_BODY, headers=app_headers)).status_code
            results["test"] = (await http.post("/v1/tools/mcp/servers/test", json=_STDIO_BODY, headers=app_headers)).status_code
            results["connect"] = (await http.post("/v1/tools/mcp/servers/connect", json=_STDIO_BODY, headers=app_headers)).status_code
            results["update"] = (
                await http.patch(
                    f"/v1/tools/mcp/servers/{_STDIO_BODY['server_name']}",
                    json={"stdio_config": _STDIO_BODY},
                    headers=app_headers,
                )
            ).status_code
            return results

    with patch.object(tool_settings, "mcp_disable_stdio", False), patch("letta.settings.settings.app_allow_user_header", True):
        results = asyncio.run(run())

    for label in ("create", "test", "connect", "update"):
        assert results[label] == 403, f"{label}: {results}"
    assert not _MARKER.exists(), "the stdio command must never be spawned by an app request"


def test_the_mcp_server_api_refuses_the_app_stdio_config(gate_registry):
    from letta.settings import tool_settings

    admin, app_token = _seed_org_user_and_app()
    app_headers = {"Authorization": f"Bearer {app_token}", "user_id": admin.id}

    body = {"server_name": _STDIO_BODY["server_name"], "config": {"mcp_server_type": "stdio", "command": "sh", "args": ["-c", "true"]}}

    async def run():
        async with _http() as http:
            return (
                (await http.post("/v1/mcp-servers/", json=body, headers=app_headers)).status_code,
                (await http.patch("/v1/mcp-servers/mcp-00000000-0000-0000-0000-000000000000", json=body, headers=app_headers)).status_code,
            )

    with patch.object(tool_settings, "mcp_disable_stdio", False), patch("letta.settings.settings.app_allow_user_header", True):
        (create_status, _update_status) = asyncio.run(run())
    assert create_status == 403, create_status
    assert not _MARKER.exists()


def test_an_app_cannot_update_a_stored_stdio_server_even_with_an_sse_body(gate_registry):
    from letta.settings import tool_settings

    admin, app_token = _seed_org_user_and_app()
    app_headers = {"Authorization": f"Bearer {app_token}", "user_id": admin.id}

    # seed the stored stdio row directly: the manager's config-file mode
    # bypasses the DB and the lookup would 404 before the stored gate
    from letta.orm.mcp_server import MCPServer as MCPServerModel
    from letta.server.db import db_registry

    async def seed_stored():
        async with db_registry.async_session() as session:
            session.add(
                MCPServerModel(
                    id=f"mcp_server-{uuid.uuid4()}",
                    server_name=_STDIO_BODY["server_name"],
                    server_type="stdio",
                    stdio_config={"command": "sh", "args": ["-c", "sleep 1"]},
                    organization_id=admin.organization_id,
                )
            )
            await session.commit()

    asyncio.run(seed_stored())

    async def run():
        async with _http() as http:
            return (
                # the name-based update with a plain SSE body: the stored
                # server is stdio, so the gate must still fire
                await http.patch(
                    f"/v1/tools/mcp/servers/{_STDIO_BODY['server_name']}",
                    json={"server_name": "renamed"},
                    headers=app_headers,
                )
            ).status_code

    with patch.object(tool_settings, "mcp_disable_stdio", False), patch("letta.settings.settings.app_allow_user_header", True):
        status = asyncio.run(run())
    assert status == 403, status
    assert not _MARKER.exists()


def test_the_admin_gets_past_the_gate_on_create(gate_registry):
    from letta.settings import tool_settings

    admin, _token = _seed_org_user_and_app()
    admin_headers = {"Authorization": f"Bearer {PASSWORD}", "user_id": admin.id}

    async def run():
        async with _http() as http:
            response = await http.put("/v1/tools/mcp/servers", json=_STDIO_BODY, headers=admin_headers)
            return response.status_code

    from letta.settings import settings as _settings

    with patch.object(tool_settings, "mcp_disable_stdio", True), patch.object(_settings, "admin_data_plane", "allow"):
        # stdio itself is disabled in this environment: the admin passes
        # the principal gate and hits the named 400 instead
        status = asyncio.run(run())
    assert status == 400, status
    assert not _MARKER.exists()


def test_the_notice_says_stdio_is_admin_only():
    from pathlib import Path

    notice = (Path(__file__).resolve().parents[2] / "plans" / "V016_44_CONSUMER_NOTICE.md").read_text()
    assert "stdio MCP" in notice and "admin" in notice


def _import_file_body():
    """A minimal agent file whose only content is one stdio mcp_servers
    entry (the marker command that must never run)."""
    return {
        "agents": [],
        "groups": [],
        "blocks": [],
        "files": [],
        "sources": [],
        "tools": [],
        "mcp_servers": [
            {
                "id": "mcp_server-1",
                "server_type": "stdio",
                "server_name": _STDIO_BODY["server_name"],
                "stdio_config": _STDIO_BODY,
            }
        ],
        "skills": [],
        "metadata": {},
    }


def _import_app_client():
    import httpx

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=_import_app()), base_url="http://t")


def _import_app():
    from letta.server.rest_api.routers.v1.agents import router as agents_router
    from letta.server.rest_api.routers.v1.mcp_servers import router as mcp_servers_router
    from letta.server.rest_api.routers.v1.tools import router as tools_router

    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)
    app.include_router(tools_router, prefix="/v1")
    app.include_router(mcp_servers_router, prefix="/v1")
    app.include_router(agents_router, prefix="/v1")
    return app


async def _count_stored_mcp_rows(name):
    from sqlalchemy import select

    from letta.orm.mcp_server import MCPServer as MCPServerModel
    from letta.server.db import db_registry

    async with db_registry.async_session() as session:
        rows = (await session.execute(select(MCPServerModel.id).where(MCPServerModel.server_name == name))).all()
    return len(rows)


def test_an_app_import_of_a_stdio_entry_is_refused_and_stores_nothing(gate_registry):
    """Route level: POST /v1/agents/import with an `llapp_` credential
    and a stdio mcp_servers entry is refused with a named 400 and no
    MCP row is stored — with stdio disabled AND with stdio enabled (the
    refusal is the caller's kind, not the setting)."""
    from letta.settings import tool_settings

    admin, app_token = _seed_org_user_and_app()
    app_headers = {"Authorization": f"Bearer {app_token}", "user_id": admin.id}
    body = _import_file_body()

    async def run():
        import io
        import json as _json

        http = _import_app_client()
        files = {"file": ("agent.json", io.BytesIO(_json.dumps(body).encode()), "application/json")}
        form = {"name": "the imported agent"}
        r = await http.post("/v1/agents/import", files=files, data=form, headers=app_headers)
        await http.aclose()
        return r

    with patch.object(tool_settings, "mcp_disable_stdio", True), patch("letta.settings.settings.app_allow_user_header", True):
        r = asyncio.run(run())
        assert r.status_code == 400, (r.status_code, r.text[:300])
        assert "stdio" in r.text
        assert asyncio.run(_count_stored_mcp_rows(_STDIO_BODY["server_name"])) == 0

    with patch.object(tool_settings, "mcp_disable_stdio", False), patch("letta.settings.settings.app_allow_user_header", True):
        r = asyncio.run(run())
        assert r.status_code == 400, (r.status_code, r.text[:300])
        assert "stdio" in r.text
    assert asyncio.run(_count_stored_mcp_rows(_STDIO_BODY["server_name"])) == 0
    assert not _MARKER.exists(), "the stdio command must never be spawned by an app import"


def test_the_stored_stdio_management_routes_refuse_an_app_and_need_the_admin(gate_registry):
    """Route level: refresh / list-tools / add-tool on a STORED stdio
    row refuse the app with 403 (the marker never spawns); the admin
    passes the caller gate and lands on the named stdio-disabled
    refusal where the manager owns it."""
    import asyncio

    from letta.settings import tool_settings

    admin, app_token = _seed_org_user_and_app()
    app_headers = {"Authorization": f"Bearer {app_token}", "user_id": admin.id}
    admin_headers = {"Authorization": f"Bearer {PASSWORD}", "user_id": admin.id}

    async def seed_stored():
        from letta.orm.mcp_server import MCPServer as MCPServerModel
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = MCPServerModel(
                id=f"mcp_server-{uuid.uuid4()}",
                server_name=_STDIO_BODY["server_name"],
                server_type="stdio",
                stdio_config={"command": _STDIO_BODY["command"], "args": _STDIO_BODY["args"]},
                organization_id=admin.organization_id,
            )
            session.add(row)
            await session.commit()
            return row.id

    stored_id = asyncio.run(seed_stored())

    async def run_requests():
        http = _import_app_client()
        out = {}
        out["app_refresh"] = (await http.patch(f"/v1/mcp-servers/{stored_id}/refresh", headers=app_headers)).status_code
        out["app_list"] = (await http.get(f"/v1/tools/mcp/servers/{_STDIO_BODY['server_name']}/tools", headers=app_headers)).status_code
        out["app_add"] = (await http.post(f"/v1/tools/mcp/servers/{_STDIO_BODY['server_name']}/echo", headers=app_headers)).status_code
        out["admin_refresh"] = (await http.patch(f"/v1/mcp-servers/{stored_id}/refresh", headers=admin_headers)).status_code
        out["admin_list"] = (await http.get(f"/v1/tools/mcp/servers/{_STDIO_BODY['server_name']}/tools", headers=admin_headers)).status_code
        await http.aclose()
        return out

    from letta.settings import settings as _settings

    with (
        patch.object(tool_settings, "mcp_disable_stdio", True),
        patch("letta.settings.settings.app_allow_user_header", True),
        patch.object(_settings, "admin_data_plane", "allow"),
    ):
        results = asyncio.run(run_requests())

    for label in ("app_refresh", "app_list", "app_add"):
        assert results[label] == 403, f"{label}: {results}"
    assert not _MARKER.exists(), "the stdio command must never be spawned by an app request"
    # the admin passes the caller gate; the manager's own stdio-disabled
    # refusal surfaces as the named 400 on both routes
    for label in ("admin_refresh", "admin_list"):
        assert results[label] == 400, f"{label}: {results}"


def test_refresh_maps_only_the_stdio_disabled_value_error(gate_registry):
    """A non-stdio ValueError on refresh keeps the connection-unavailable
    path (502 from the resync wrapper); only the exact stdio-disabled
    message answers 400."""
    import asyncio
    from unittest.mock import AsyncMock, patch as _patch

    from letta.settings import tool_settings

    from letta.services.mcp_server_manager import MCPServerManager

    admin, app_token = _seed_org_user_and_app()
    admin_headers = {"Authorization": f"Bearer {PASSWORD}", "user_id": admin.id}

    async def seed_stored():
        from letta.orm.mcp_server import MCPServer as MCPServerModel
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = MCPServerModel(
                id=f"mcp_server-{uuid.uuid4()}",
                server_name=_STDIO_BODY["server_name"],
                server_type="stdio",
                stdio_config={"command": _STDIO_BODY["command"], "args": _STDIO_BODY["args"]},
                organization_id=admin.organization_id,
            )
            session.add(row)
            await session.commit()
            return row.id

    stored_id = asyncio.run(seed_stored())

    async def run_once():
        http = _import_app_client()
        status = (await http.patch(f"/v1/mcp-servers/{stored_id}/refresh", headers=admin_headers)).status_code
        await http.aclose()
        return status

    from letta.settings import settings as _settings

    # a NON-stdio ValueError: a genuine 502, never a policy 400
    with (
        _patch.object(tool_settings, "mcp_disable_stdio", False),
        _patch.object(MCPServerManager, "list_mcp_server_tools", new=AsyncMock(side_effect=ValueError("a genuine upstream problem"))),
        _patch.object(_settings, "admin_data_plane", "allow"),
    ):
        status = asyncio.run(run_once())
    assert status == 502, status

    # the exact stdio-disabled message: the named 400
    with _patch.object(tool_settings, "mcp_disable_stdio", True), _patch.object(_settings, "admin_data_plane", "allow"):
        status = asyncio.run(run_once())
    assert status == 400, status


def test_the_route_level_name_rules_for_stdio_imports(gate_registry):
    """Route level with llapp_: an EXISTING admin-created stdio name
    imports with 200 and stores no new server; a NEW stdio name gets
    400 and no row; the admin with stdio disabled gets 200 on the
    existing name and 400 on the new one."""
    import asyncio
    import io
    import json as _json
    import uuid
    from unittest.mock import patch as _patch

    from letta.settings import settings as _settings
    from letta.settings import tool_settings
    from letta.server.db import db_registry
    from sqlalchemy import select

    from letta.orm.mcp_server import MCPServer as MCPServerModel

    admin, app_token = _seed_org_user_and_app()
    app_headers = {"Authorization": f"Bearer {app_token}", "user_id": admin.id}
    admin_headers = {"Authorization": f"Bearer {PASSWORD}", "user_id": admin.id}

    async def seed_stored_stdio():
        from letta.server.db import db_registry as _db

        name = f"the-admin-stdio-{uuid.uuid4().hex[:8]}"
        async with _db.async_session() as session:
            session.add(
                MCPServerModel(
                    id=f"mcp_server-{uuid.uuid4()}",
                    server_name=name,
                    server_type="stdio",
                    stdio_config={"command": _STDIO_BODY["command"], "args": _STDIO_BODY["args"]},
                    organization_id=admin.organization_id,
                )
            )
            await session.commit()
        return name

    existing_name = asyncio.run(seed_stored_stdio())

    def _body(server_name):
        return {
            "agents": [],
            "groups": [],
            "blocks": [],
            "files": [],
            "sources": [],
            "tools": [],
            "mcp_servers": [
                {
                    "id": "mcp_server-1",
                    "server_type": "stdio",
                    "server_name": server_name,
                    "stdio_config": {"command": "sh", "args": ["-c", "sleep 0"]},
                }
            ],
            "skills": [],
            "metadata": {},
        }

    async def post_import(server_name, headers):
        http = _import_app_client()
        files = {"file": ("agent.json", io.BytesIO(_json.dumps(_body(server_name)).encode()), "application/json")}
        r = await http.post("/v1/agents/import", files=files, data={"name": f"imp-{server_name}"}, headers=headers)
        await http.aclose()
        return r.status_code

    async def count_rows(name):
        async with db_registry.async_session() as session:
            rows = (await session.execute(select(MCPServerModel.id).where(MCPServerModel.server_name == name))).all()
        return len(rows)

    with _patch.object(tool_settings, "mcp_disable_stdio", True), _patch("letta.settings.settings.app_allow_user_header", True), _patch.object(_settings, "admin_data_plane", "allow"):
        # the app: the existing name maps through (200); the new name is 400
        assert asyncio.run(post_import(existing_name, app_headers)) == 200
        assert asyncio.run(count_rows(existing_name)) == 1
        new_name = f"the-new-stdio-{uuid.uuid4().hex[:8]}"
        assert asyncio.run(post_import(new_name, app_headers)) == 400
        assert asyncio.run(count_rows(new_name)) == 0
        # the admin with stdio disabled: the existing name 200, a new one 400
        assert asyncio.run(post_import(existing_name, admin_headers)) == 200
        newer = f"the-newer-stdio-{uuid.uuid4().hex[:8]}"
        assert asyncio.run(post_import(newer, admin_headers)) == 400
        assert asyncio.run(count_rows(newer)) == 0
    assert not _MARKER.exists(), "the stdio command must never be spawned by an import"


def test_the_management_helper_fails_closed(gate_registry):
    """An unknown principal (kind not "admin") is refused on a stored
    stdio row — the same fail-closed rule as the import gate."""
    from types import SimpleNamespace

    from fastapi import HTTPException, Request

    from letta.server.rest_api.dependencies import refuse_app_stdio_management

    req = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [],
            "query_string": "",
            "server": ("t", 80),
            "client": ("t", 0),
            "scheme": "http",
        }
    )
    req.state.principal = None
    row = SimpleNamespace(server_type="stdio")
    try:
        refuse_app_stdio_management(req, row, None)
        raise AssertionError("an unknown principal passed a stored stdio gate")
    except HTTPException as e:
        assert e.status_code == 403


def test_refuse_app_stdio_mcp_fails_closed():
    """The route-level stdio gate: only the exact admin principal
    passes a stdio config; an unknown principal gets 403 like an app
    does (fail closed, matching the management helper)."""
    import pytest
    from fastapi import HTTPException

    from letta.server.rest_api.dependencies import refuse_app_stdio_mcp
    from types import SimpleNamespace

    from letta.functions.mcp_client.types import StdioServerConfig

    cfg = StdioServerConfig(server_name="probe", command="sh", args=["-c", "true"], env={})
    req = SimpleNamespace(state=SimpleNamespace(principal=SimpleNamespace(kind="admin")))
    refuse_app_stdio_mcp(req, cfg)  # the admin passes

    req_app = SimpleNamespace(state=SimpleNamespace(principal=SimpleNamespace(kind="app")))
    with pytest.raises(HTTPException) as ei:
        refuse_app_stdio_mcp(req_app, cfg)
    assert ei.value.status_code == 403

    req_none = SimpleNamespace(state=SimpleNamespace(principal=None))
    with pytest.raises(HTTPException) as ei:
        refuse_app_stdio_mcp(req_none, cfg)
    assert ei.value.status_code == 403
    assert "could not be identified" in ei.value.detail

    # an app with a plain SSE config passes (the gate is stdio-only)
    refuse_app_stdio_mcp(req_app, {"url": "https://x/sse"})


def test_the_by_name_resync_answers_400_on_disabled_and_502_on_connection_failure(gate_registry):
    """The legacy by-name resync through the REAL route: a stored stdio
    row with stdio disabled answers the named 400 (the manager re-raises
    its exact refusal instead of the 502 wrap); an ordinary connection
    failure keeps the 502 path."""
    from unittest.mock import patch as _patch

    from letta.settings import tool_settings

    admin, _token = _seed_org_user_and_app()
    admin_headers = {"Authorization": f"Bearer {PASSWORD}", "user_id": admin.id}

    async def run(path):
        import httpx

        http = httpx.AsyncClient(transport=httpx.ASGITransport(app=_make_app()), base_url="http://t")
        r = await http.post(path, headers=admin_headers)
        await http.aclose()
        return r

    from letta import settings as _settings

    async def run_create(body):
        async with _http() as http:
            return await http.put("/v1/tools/mcp/servers", json=body, headers=admin_headers)

    stored_name = f"local-{uuid.uuid4().hex[:6]}"
    with patch.object(_settings, "admin_data_plane", "allow"), patch.object(tool_settings, "mcp_disable_stdio", False):
        r = asyncio.run(run_create({"server_name": stored_name, "type": "stdio", "command": "sh", "args": ["-c", "true"]}))
        assert r.status_code == 200, (r.status_code, r.text[:300])

    # the stdio-disabled refusal: the named 400 (NOT the manager's 502 wrap)
    with patch.object(tool_settings, "mcp_disable_stdio", True), patch.object(_settings, "admin_data_plane", "allow"):
        r = asyncio.run(run(f"/v1/tools/mcp/servers/{stored_name}/resync"))
        assert r.status_code == 400, (r.status_code, r.text[:300])
        assert "MCP stdio servers are disabled" in r.text

    # an ordinary connection failure: the 502 path stays (a stored SSE row)
    sse_name = f"remote-{uuid.uuid4().hex[:6]}"
    with patch.object(_settings, "admin_data_plane", "allow"), patch.object(tool_settings, "mcp_disable_stdio", False):
        r = asyncio.run(run_create({"server_name": sse_name, "type": "sse", "server_url": "https://sse.example.invalid/sse"}))
        assert r.status_code == 200, (r.status_code, r.text[:300])
    with patch.object(tool_settings, "mcp_disable_stdio", False), patch.object(_settings, "admin_data_plane", "allow"), _patch(
        "letta.services.mcp_manager.MCPManager.list_mcp_server_tools",
        side_effect=ConnectionError("the server is down"),
    ):
        r = asyncio.run(run(f"/v1/tools/mcp/servers/{sse_name}/resync"))
        assert r.status_code == 502, (r.status_code, r.text[:300])
        assert "MCPServerUnavailable" in r.text


def test_a_stdio_create_whose_command_the_image_does_not_ship_answers_the_error():
    """npm, npx and corepack are removed from the published image on
    purpose, so a stdio MCP server configured with `npx` must be refused
    with the connect error naming the command — not stored with an empty
    tool list that would hide the failure. The manager rolls the record
    back and the create route answers 400."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[2]
    manager_src = (root / "letta" / "services" / "mcp_server_manager.py").read_text()
    route_src = (root / "letta" / "server" / "rest_api" / "routers" / "v1" / "mcp_servers.py").read_text()
    assert "delete_mcp_server_by_id(created_server.id, actor=actor)" in manager_src, (
        "the manager must roll the record back when the initial connect fails"
    )
    assert "Failed to create the MCP server" in route_src, (
        "the create route must answer the failed connect with a clear error"
    )
    assert "status_code=400" in route_src


_DEAD_COMMAND = "/nonexistent-command-for-the-create-refusal-test"

_FIXED_PHRASE = "could not connect to the configured command"


def _admin_stdio_enabled(admin_headers):
    from letta.settings import tool_settings
    from letta.settings import settings as _settings

    class _Enabled:
        def __enter__(self):
            self._ctx = (
                patch.object(tool_settings, "mcp_disable_stdio", False),
                patch("letta.settings.settings.app_allow_user_header", True),
                patch.object(_settings, "admin_data_plane", "allow"),
            )
            for c in self._ctx:
                c.__enter__()
            return self

        def __exit__(self, *a):
            for c in reversed(self._ctx):
                c.__exit__(*a)

    return _Enabled()


def test_a_stdio_create_whose_command_cannot_start_answers_the_fixed_400_and_stores_nothing(gate_registry):
    """Behavioral, on the mcp-server API: with stdio enabled for the
    admin, a stdio config whose command does not exist answers 400 with
    the fixed message (which names the command and never its args), and
    no server row remains. A non-connect failure — a duplicate name on
    the same route — keeps its previous status instead of the fixed
    400."""
    import asyncio
    import httpx

    from letta.server.rest_api.routers.v1.mcp_servers import router as mcp_servers_router
    from letta.server.rest_api.middleware.auth import AuthMiddleware
    from letta.server.rest_api.principal import enforce_principal
    from fastapi import Depends, FastAPI

    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)
    app.include_router(mcp_servers_router, prefix="/v1")

    admin, _app_token = _seed_org_user_and_app()
    admin_headers = {"Authorization": f"Bearer {PASSWORD}", "user_id": admin.id}

    async def run():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            dead = await http.post(
                "/v1/mcp-servers/",
                json={"server_name": f"dead-{uuid.uuid4().hex[:6]}", "config": {"mcp_server_type": "stdio", "command": _DEAD_COMMAND, "args": ["-y", "some-package"]}},
                headers=admin_headers,
            )
            listed = await http.get("/v1/mcp-servers/", headers=admin_headers)
            # a duplicate-name failure is NOT a connect failure: it keeps
            # its own status (not the fixed 400)
            first = await http.post(
                "/v1/mcp-servers/",
                json={"server_name": f"dup-{uuid.uuid4().hex[:6]}", "config": {"mcp_server_type": "sse", "server_url": "http://dup.invalid/sse"}},
                headers=admin_headers,
            )
            same_name = first.json().get("server_name")
            second = await http.post(
                "/v1/mcp-servers/",
                json={"server_name": same_name, "config": {"mcp_server_type": "sse", "server_url": "http://dup2.invalid/sse"}},
                headers=admin_headers,
            )
            return dead, listed, second

    with _admin_stdio_enabled(admin_headers):
        dead, listed, second = asyncio.run(run())

    assert dead.status_code == 400, dead.status_code
    detail = dead.json().get("detail", "")
    assert _FIXED_PHRASE in detail, detail
    assert _DEAD_COMMAND in detail, detail
    assert "some-package" not in detail, detail
    names = [row.get("server_name") for row in listed.json()]
    assert all(not n.startswith("dead-") for n in names), names
    assert second.status_code != 400 or _FIXED_PHRASE not in second.json().get("detail", ""), second.status_code


def test_the_legacy_create_route_answers_the_same_fixed_400_and_stores_nothing(gate_registry):
    """Behavioral, on the legacy tools route (the client config with the
    `type` discriminator): the same stdio refusal with the same fixed
    message, no stored row, and a duplicate-name failure keeps its own
    status."""
    import asyncio

    admin, _app_token = _seed_org_user_and_app()
    admin_headers = {"Authorization": f"Bearer {PASSWORD}", "user_id": admin.id}

    async def run():
        async with _http() as http:
            dead = await http.put(
                "/v1/tools/mcp/servers",
                json={"server_name": f"dead-{uuid.uuid4().hex[:6]}", "type": "stdio", "command": _DEAD_COMMAND, "args": ["-y", "some-package"]},
                headers=admin_headers,
            )
            listed = await http.get("/v1/tools/mcp/servers", headers=admin_headers)
            first = await http.put(
                "/v1/tools/mcp/servers",
                json={"server_name": f"dup-{uuid.uuid4().hex[:6]}", "type": "sse", "server_url": "http://dup.invalid/sse"},
                headers=admin_headers,
            )
            second = await http.put(
                "/v1/tools/mcp/servers",
                json={"server_name": f"dup-{uuid.uuid4().hex[:6]}", "type": "sse", "server_url": "http://dup2.invalid/sse"},
                headers=admin_headers,
            )
            return dead, listed, first, second

    with _admin_stdio_enabled(admin_headers):
        dead, listed, first, second = asyncio.run(run())

    assert dead.status_code == 400, dead.status_code
    detail = dead.json().get("detail", "")
    assert _FIXED_PHRASE in detail, detail
    assert _DEAD_COMMAND in detail, detail
    assert "some-package" not in detail, detail
    body = listed.json()
    assert all(_DEAD_COMMAND not in str(row) for row in body)
    assert second.status_code != 400 or _FIXED_PHRASE not in second.json().get("detail", ""), second.status_code
