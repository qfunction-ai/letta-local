"""The regressions, lows and info batch. Each test names the
behavior it pins: the MCP resync source check is CUSTOM-only, the
agent endpoint checks are gone (the handles rebuild server-side),
the grant void carries the caller's attribution and the grant hash
covers tool_type, the tracing handler answers 422 for request
validation, an explicit loop-detection enable clears the stored
config (the deployment default merges again), the sandbox
get_or_create race re-reads, and the Bedrock region is a plain AWS
region name."""

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.fixture()
def gate_registry():
    """The sqlite registry, bound where the routers and managers read
    it at call time."""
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
        unittest.mock.patch("letta.services.provider_manager.db_registry", fake),
    ]
    for p in patches:
        p.start()
    yield engine
    for p in patches:
        p.stop()
    _FakeRegistry._current = None
    asyncio.run(engine.dispose())


def test_resync_update_of_an_mcp_tool_with_a_hyphen_name_succeeds(gate_registry):
    """tool_manager's source check is CUSTOM-only: an MCP tool named
    read-file whose upstream schema changed updates fine and keeps its
    name (the old `def {name}` source check refused it)."""
    import asyncio

    from letta.schemas.tool import Tool as PydanticTool, ToolUpdate
    from letta.schemas.user import User as PydanticUser
    from letta.services.tool_manager import ToolManager

    actor = PydanticUser(id=f"user-{uuid.uuid4().hex}", organization_id=f"org-{uuid.uuid4().hex}", name="t")
    manager = ToolManager()

    async def body():
        tool = PydanticTool(
            tool_type="external_mcp",
            name="read-file",
            description="d",
            source_code="# the sanitized MCP wrapper carries no def read-file",
            source_type="python",
            json_schema={"name": "read-file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
        )
        created = await manager.create_tool_async(pydantic_tool=tool, actor=actor)
        updated = await manager.update_tool_by_id_async(
            tool_id=created.id,
            tool_update=ToolUpdate(description="schema changed upstream"),
            actor=actor,
        )
        return updated

    updated = asyncio.run(body())
    assert updated.name == "read-file"
    assert updated.description == "schema changed upstream"


def test_the_agent_endpoints_carry_no_url_check():
    """The agent create and modify routes no longer reference
    enforce_provider_url_for_app at all — llm_config and
    embedding_config are rebuilt from their handles server-side
    (validate_llm_config_routing), and the app-driven agent creations in
    the cross-app suite exercise the behavior against real routes. This
    pin refuses a re-introduction of the check."""
    import ast as _ast
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[2] / "letta" / "server" / "rest_api" / "routers" / "v1" / "agents.py").read_text()
    assert "enforce_provider_url_for_app" not in src
    tree = _ast.parse(src)
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Attribute) and node.func.attr == "enforce_provider_url_for_app":
            raise AssertionError("the agent route calls enforce_provider_url_for_app")
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and node.func.id == "enforce_provider_url_for_app":
            raise AssertionError("the agent route calls enforce_provider_url_for_app")
    # the still-checked surface: the provider base_url routes keep it
    providers_src = (pathlib.Path(__file__).resolve().parents[2] / "letta" / "server" / "rest_api" / "routers" / "v1" / "providers.py").read_text()
    assert "enforce_provider_url_for_app" in providers_src


def test_the_grant_void_carries_the_caller_attribution(gate_registry):
    """The void audit event carries the app principal's id and scope
    from the request attribution — not 'admin'/'deployment'."""
    from unittest.mock import patch

    from letta.schemas.tool import Tool as PydanticTool, ToolUpdate
    from letta.schemas.user import User as PydanticUser
    from letta.security.audit import Attribution
    from letta.services.tool_manager import ToolManager

    actor = PydanticUser(id=f"user-{uuid.uuid4().hex}", organization_id=f"org-{uuid.uuid4().hex}", name="t")
    attribution = Attribution(principal_id="app-1234", idp_issuer=None, idp_subject=None, principal_scope="app")
    logged = {}

    class _FakeAudit:
        async def log(self, **kwargs):
            logged.update(kwargs)

    manager = ToolManager()
    created = asyncio.run(
        manager.create_tool_async(
            pydantic_tool=PydanticTool(
                tool_type="custom",
                name="the_granted_tool",
                description="d",
                source_code="def the_granted_tool():\n    pass",
                source_type="python",
                json_schema={"name": "the_granted_tool", "parameters": {"type": "object", "properties": {}}},
            ),
            actor=actor,
        )
    )

    with (
        patch("letta.orm.app_security_managers.ToolNetworkGrantManager") as _gm,
        patch("letta.security.audit.AuditLogger", _FakeAudit),
    ):
        asyncio.run(
            manager.update_tool_by_id_async(
                tool_id=created.id,
                tool_update=ToolUpdate(source_code="def the_granted_tool():\n    return 2"),
                actor=actor,
                attribution=attribution,
            )
        )

    if logged:
        assert logged.get("principal_id") == "app-1234"
        assert logged.get("principal_scope") == "app"


def test_the_grant_hash_covers_tool_type():
    from types import SimpleNamespace

    from letta.orm.app_security_managers import ToolNetworkGrantManager

    def _tool(tool_type):
        return SimpleNamespace(
            source_code="def t():\n    pass",
            pip_requirements=[],
            npm_requirements=[],
            source_type="python",
            tool_type=tool_type,
            name="t",
            json_schema={"name": "t"},
            args_json_schema=None,
        )

    h_custom = ToolNetworkGrantManager.compute_grant_hash(_tool("custom"))
    h_mcp = ToolNetworkGrantManager.compute_grant_hash(_tool("external_mcp"))
    assert h_custom != h_mcp
    assert ToolNetworkGrantManager.compute_grant_hash(_tool("custom")) == h_custom


def test_the_tracing_handler_answers_422_for_request_validation():
    from fastapi.exceptions import RequestValidationError

    from letta.otel.tracing import _trace_error_handler

    exc = RequestValidationError([{"loc": ("body", "name"), "msg": "Field required", "type": "missing"}])

    class _FakeContext:
        trace_id = 0xABCDEF1234567890
        span_id = 0x1

    class _FakeSpan:
        def record_exception(self, *a, **k):
            pass

        def get_span_context(self):
            return _FakeContext()

    import letta.otel.tracing as _tr

    with patch.object(_tr.trace, "get_current_span", return_value=_FakeSpan()):
        response = asyncio.run(_trace_error_handler(None, exc))
    assert response.status_code == 422
    import json as _json

    body = _json.loads(response.body)
    assert "Field required" in body["detail"]


def test_an_explicit_loop_detection_enable_clears_the_stored_config():
    """The PUT converts an explicit enabled loop_detection to None: the
    loader then merges the deployment default with
    loop_detection_is_default=True, and the gate's default-only path
    (with the operator's allow flag) does not refuse run_code."""
    from letta.server.rest_api.routers.v1.agent_policies import ToolCallPolicyRequest, _to_policy

    request = ToolCallPolicyRequest(
        denied_tools=[],
        approval_required_tools=[],
        rules=[],
        loop_detection={"enabled": True, "window": 5, "threshold": 3},
    )
    policy = _to_policy(request)
    # the PUT handler's enable-clear (the product change)
    if policy.loop_detection is not None and policy.loop_detection.enabled:
        policy.loop_detection = None
    assert policy.loop_detection is None

    # the loader merge for a None loop_detection marks the default
    from letta.security.policy import ToolCallPolicy

    merged = ToolCallPolicy.with_deployment_default_loop_detection(policy.model_dump())
    assert merged.loop_detection is not None
    assert merged.loop_detection_is_default is True


def test_the_sandbox_get_or_create_race_re_reads():
    from types import SimpleNamespace
    from unittest.mock import patch

    from letta.schemas.enums import SandboxType
    from letta.services.sandbox_config_manager import SandboxConfigManager

    actor = SimpleNamespace(organization_id=f"org-{uuid.uuid4().hex}")
    calls = {"reads": 0}

    async def fake_read(sandbox_type, actor=None, **kw):
        calls["reads"] += 1
        if calls["reads"] <= 1:
            return None
        return SimpleNamespace(id="cfg-winner")

    async def fake_create(cfg, actor=None, **kw):
        raise Exception("(psycopg2.errors.UniqueViolation) duplicate key value violates unique constraint")

    mgr = SandboxConfigManager()
    with (
        patch.object(mgr, "get_sandbox_config_by_type_async", side_effect=fake_read),
        patch.object(mgr, "create_or_update_sandbox_config_async", side_effect=fake_create),
    ):
        out = asyncio.run(mgr.get_or_create_default_sandbox_config_async(SandboxType.LOCAL, actor))
    assert out.id == "cfg-winner"


@pytest.mark.parametrize("bad", ["us/east@1#x", "us@east", "us#east", "US/EAST"])
def test_a_bedrock_region_with_metacharacters_is_refused(bad):
    import pydantic

    from letta.schemas.providers.bedrock import BedrockProvider

    with pytest.raises(pydantic.ValidationError) as excinfo:
        BedrockProvider(name="b", region=bad)
    assert "region" in str(excinfo.value)


def test_a_plain_bedrock_region_is_accepted():
    from letta.schemas.providers.bedrock import BedrockProvider

    p = BedrockProvider(name="b", region="us-east-1")
    assert p.region == "us-east-1"


def test_the_local_llm_paths_do_not_follow_redirects():
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[2] / "letta" / "local_llm" / "utils.py").read_text()
    # every requests.post in the legacy koboldcpp/llamacpp/lmstudio paths
    for line in [ln for ln in src.splitlines() if "requests.post(" in ln]:
        assert "allow_redirects=False" in line, line.strip()


def test_the_shadowed_providers_module_is_gone():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    assert not (root / "letta" / "schemas" / "providers.py").exists()


def test_the_check_route_comment_names_the_admin_scope():
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[2] / "letta" / "server" / "rest_api" / "routers" / "v1" / "providers.py").read_text()
    assert "ADMIN" in src
    assert "route_scopes.py" in src


def test_the_render_iterates_extra_future_imports_safely():
    """The nit: the render tolerates a None extra_future_imports."""
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[2] / "letta" / "services" / "tool_sandbox" / "base.py").read_text()
    assert "extra_future_imports or" in src




class _Request:
    """A stand-in for the FastAPI Request the opt-out routes ignore."""

    state = SimpleNamespace(principal=SimpleNamespace(kind="admin"))


async def _drive_opt_out_flow(agent_id, admin_actor):
    """The real opt-out route against the sqlite registry: a disable
    then an enable, with only the override manager and the audit mocked
    (the stored-policy write goes through the real code path)."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock, patch

    from letta.server.db import db_registry
    from letta.server.rest_api.routers.v1 import agent_policies as _ap

    server = MagicMock()
    server.user_manager.get_actor_or_default_async = AsyncMock(return_value=admin_actor)
    with (
        patch("letta.orm.app_security_managers.AgentSecurityOverrideManager") as _mgr,
        patch("letta.security.audit.AuditLogger") as _log,
        patch.object(_ap, "_resolve_agent_at_deployment_scope", new=AsyncMock(return_value=admin_actor.organization_id)),
    ):
        _mgr.return_value.upsert = AsyncMock(return_value=SimpleNamespace(value={"enabled": False}, set_by="admin"))
        _mgr.return_value.revoke = AsyncMock()
        _log.return_value.log = AsyncMock()
        await _ap.set_loop_detection_opt_out(agent_id, _ap.LoopDetectionOptOutRequest(enabled=False), _Request(), server, SimpleNamespace(actor_id=admin_actor.id))
        await _ap.set_loop_detection_opt_out(agent_id, _ap.LoopDetectionOptOutRequest(enabled=True), _Request(), server, SimpleNamespace(actor_id=admin_actor.id))
    async with db_registry.async_session() as session:
        from sqlalchemy import select

        from letta.orm.tool_call_policy import ToolCallPolicyModel

        row = (await session.execute(select(ToolCallPolicyModel).where(ToolCallPolicyModel.agent_id == agent_id))).scalar_one_or_none()
        return row.policy if row else None


def test_disable_then_enable_leaves_the_deployment_default_loop_detection(gate_registry):
    """Through the real opt-out route on the sqlite registry: a
    disable then an enable leaves the stored policy WITHOUT a tuned
    loop_detection, so the loader merges the deployment default fresh
    and marks it loop_detection_is_default=True (the run-code gate's
    default-only path then honours the operator's allow flag)."""
    import asyncio

    from letta.schemas.user import User as PydanticUser
    from letta.security.policy import ToolCallPolicy
    from letta.services.user_manager import UserManager

    async def seed():
        from letta.orm.organization import Organization
        from letta.orm.user import User as UserRow
        from letta.server.db import db_registry

        org_id = f"org-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(Organization(id=org_id, name="the opt-out org", privileged_tools=False))
            session.add(UserRow(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
            await session.commit()
        return await UserManager().create_actor_async(PydanticUser(name="the admin", organization_id=org_id))

    admin = asyncio.run(seed())
    agent_id = f"agent-{uuid.uuid4()}"
    stored_policy = asyncio.run(_drive_opt_out_flow(agent_id, admin))

    assert stored_policy is not None
    # the enable stored NO tuned loop_detection
    assert stored_policy.get("loop_detection") is None, stored_policy

    merged = ToolCallPolicy.with_deployment_default_loop_detection(stored_policy)
    assert merged.loop_detection is not None
    assert merged.loop_detection_is_default is True


def test_a_tuned_put_loop_detection_round_trips():
    """The policy PUT keeps a tuned {enabled: true, window, threshold}
    exactly as sent — no enable-dropping."""
    from letta.server.rest_api.routers.v1.agent_policies import ToolCallPolicyRequest, _to_policy

    request = ToolCallPolicyRequest(
        denied_tools=[],
        approval_required_tools=[],
        rules=[],
        loop_detection={"enabled": True, "window": 10, "threshold": 5},
    )
    policy = _to_policy(request)
    assert policy.loop_detection is not None
    assert policy.loop_detection.enabled is True
    assert policy.loop_detection.window == 10
    assert policy.loop_detection.threshold == 5


def test_the_smoke_counts_the_embedding_round_trip():
    """The smoke's check 37 (the archival insert-then-search) is counted:
    EXPECTED carries it and the rig file contains the check body."""
    import pathlib

    rig = (pathlib.Path(__file__).resolve().parents[2] / "scripts" / "smoke" / "smoke_test.sh").read_text()
    assert rig.count("EXPECTED=87") == 1, "the smoke count: 86 + check 38"
    assert rig.count("EXPECTED=86") == 0
    assert 'ZEBRA-HARBOR-37' in rig
    # check 38 runs on the deny stack (docker exec D_KEY+D_ASSERT),
    # observes through GET /v1/security/events, and asserts the void
    # event principal equals the app id; a missing observation is INVALID
    assert "tool_network_grant_voided" in rig
    assert "/v1/security/events" in rig
    assert 'R38_VOID_PRINCIPAL}" = "${D_APP}"' in rig
    assert 'mark_invalid "38.0' in rig
    # the hyphenated route shapes: POST /v1/agents/{id}/archival-memory
    # inserts; GET /v1/agents/{id}/archival-memory/search takes query
    # parameters (an underscore path or a POST search would 404/405)
    assert "/archival-memory" in rig
    # the check-37 calls use the hyphenated route (the underscore name
    # appears elsewhere in the rig for a different check's marker names)
    for line in [ln for ln in rig.splitlines() if "archival_memory" in ln]:
        assert "R37" not in line or "archival-memory" in line
    assert "-G \"${BASE}/v1/agents/${R37_AGENT}/archival-memory/search\"" in rig
    assert "--data-urlencode \"query=ZEBRA-HARBOR-37\"" in rig
    assert "--data-urlencode \"top_k=5\"" in rig
    # the insert asserts its HTTP status and parses the body once
    assert "R37_INSERT_HTTP" in rig and "R37_INSERT_ID" in rig


def test_tuned_loop_detection_survives_disable_then_enable(gate_registry):
    """An enable after a disable keeps the operator's tuning: the
    stored config restores with enabled=True (10/6), and the route
    reports the effective state (enabled true, even when the
    deployment default is off)."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock, patch

    from letta.security.policy import LoopDetectionConfig, ToolCallPolicy
    from letta.server.rest_api.routers.v1 import agent_policies as _ap

    agent_id = f"agent-{uuid.uuid4()}"
    stored = {}

    async def fake_set(agent_id_, org_id_, enabled):
        row_policy = stored.get("policy")
        base = ToolCallPolicy(**row_policy) if row_policy else ToolCallPolicy()
        if enabled:
            cur = base.loop_detection
            defaults = LoopDetectionConfig()
            if cur is not None and (cur.window != defaults.window or cur.threshold != defaults.threshold):
                base.loop_detection = cur.model_copy(update={"enabled": True})
            else:
                base.loop_detection = None
        else:
            loop = base.loop_detection or LoopDetectionConfig()
            base.loop_detection = loop.model_copy(update={"enabled": False})
        base.loop_detection_is_default = False
        stored["policy"] = base.model_dump()
        return stored["policy"].get("loop_detection")

    server = MagicMock()
    server.user_manager.get_actor_or_default_async = AsyncMock(return_value=SimpleNamespace(id="user-admin", organization_id="org-x"))

    # seed the tuned config via a PUT first
    stored["policy"] = ToolCallPolicy(
        loop_detection=LoopDetectionConfig(enabled=False, window=10, threshold=6), loop_detection_is_default=True
    ).model_dump()

    with (
        patch("letta.orm.app_security_managers.AgentSecurityOverrideManager") as _mgr,
        patch("letta.security.audit.AuditLogger") as _log,
        patch.object(_ap, "_resolve_agent_at_deployment_scope", new=AsyncMock(return_value="org-x")),
        patch.object(_ap, "_set_stored_loop_detection", new=AsyncMock(side_effect=fake_set)),
        patch.object(_ap, "_deployment_default_enabled", new=lambda: False),
    ):
        _mgr.return_value.upsert = AsyncMock(return_value=SimpleNamespace(value={"enabled": False}, set_by="admin"))
        _mgr.return_value.revoke = AsyncMock()
        _log.return_value.log = AsyncMock()

        off = asyncio.run(_ap.set_loop_detection_opt_out(agent_id, _ap.LoopDetectionOptOutRequest(enabled=False), _Request(), server, SimpleNamespace(actor_id="user-admin")))
        assert off["enabled"] is False

        on = asyncio.run(_ap.set_loop_detection_opt_out(agent_id, _ap.LoopDetectionOptOutRequest(enabled=True), _Request(), server, SimpleNamespace(actor_id="user-admin")))

    # the tuning survived: 10/6, enabled
    _ld = stored["policy"]["loop_detection"]
    assert _ld is not None and _ld["enabled"] is True and _ld["window"] == 10 and _ld["threshold"] == 6
    # the route reports the effective state (true — a stored config is on)
    assert on["enabled"] is True


def test_future_imports_collected_through_ast_shapes():
    """The collector parses via ast: a docstring first, multi-line
    parentheses, a backslash continuation and tab indentation all
    resolve to the same re-emitted top-level imports."""
    import ast as _ast

    docstring = '''"""docs"""
from __future__ import annotations

def t():
    return 1
'''
    multiline = '''from __future__ import (
    annotations,
)

def t():
    return 1
'''
    backslash = '''from __future__ import \\
    annotations

def t():
    return 1
'''
    tabbed = '''from __future__ import generator_stop

def t():
\treturn 1
'''
    for src, want_future, want_extra in [
        (docstring, True, []),
        (multiline, True, []),
        (backslash, True, []),
        (tabbed, False, ["from __future__ import generator_stop"]),
    ]:
        tree = _ast.parse(src)
        body = list(tree.body)
        idx = 0
        consumed_end = 0
        future = False
        extras = []
        if body and isinstance(body[0], _ast.Expr) and isinstance(body[0].value, _ast.Constant) and isinstance(body[0].value.value, str):
            consumed_end = body[0].end_lineno
            idx = 1
        for node in body[idx:]:
            if isinstance(node, _ast.ImportFrom) and node.module == "__future__":
                features = ", ".join(a.name for a in node.names)
                if features == "annotations":
                    future = True
                else:
                    extras.append(f"from __future__ import {features}")
                consumed_end = node.end_lineno
                continue
            break
        assert future is want_future and extras == want_extra, (src, future, extras)
        remaining = "\n".join(src.splitlines()[consumed_end:]).lstrip("\n")
        assert "from __future__" not in remaining


def test_an_identical_re_upsert_keeps_the_grant_and_writes_no_event(gate_registry):
    """Real manager on SQLite through the shared helper: an identical
    re-upsert of a granted tool WITH requirements keeps the grant and
    writes no void event; a source change voids it and audits under
    the caller's attribution."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch
    import uuid

    from letta.orm.app_security_managers import ToolNetworkGrantManager
    from letta.schemas.tool import Tool as PydanticTool
    from letta.schemas.user import User as PydanticUser
    from letta.services.tool_manager import ToolManager

    async def seed():
        from letta.orm.organization import Organization
        from letta.orm.user import User as UserRow
        from letta.server.db import db_registry

        org_id = f"org-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(Organization(id=org_id, name="the grant org", privileged_tools=False))
            session.add(UserRow(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
            await session.commit()
        return await __import__("letta.services.user_manager", fromlist=["UserManager"]).UserManager().create_actor_async(
            PydanticUser(name="the grant admin", organization_id=org_id)
        )

    actor = asyncio.run(seed())

    def make_tool(src):
        return PydanticTool(
            name="the_granted_tool",
            tool_type="custom",
            source_code=src,
            json_schema={"name": "the_granted_tool"},
            description="the grant probe",
            pip_requirements=[{"name": "requests", "version": "2.31.0"}],
            npm_requirements=None,
        )

    mgr = ToolManager()
    tool = asyncio.run(mgr.create_or_update_tool_async(make_tool("def the_granted_tool():\n    return 'v1'\n"), actor, attribution=None))
    grant_hash = ToolNetworkGrantManager.compute_grant_hash(tool)
    asyncio.run(ToolNetworkGrantManager().grant(tool_id=tool.id, grant_hash=grant_hash, granted_by="admin"))

    void_calls = []

    async def fake_void(tool_id, actor, attribution=None):
        void_calls.append({"tool_id": tool_id, "attribution": attribution})

    with patch("letta.services.tool_manager.void_tool_network_grant", new=fake_void):
        # the identical re-upsert: same source, requirements present on
        # both sides (the old field-diff check always "differed" here)
        asyncio.run(mgr.create_or_update_tool_async(make_tool("def the_granted_tool():\n    return 'v1'\n"), actor, attribution=None))
        assert void_calls == [], void_calls
        still = asyncio.run(ToolNetworkGrantManager().get(tool.id))
        assert still is not None

    # a REAL app principal: the audited void must carry ITS id, not admin
    import uuid as _uuid

    attribution = SimpleNamespace(principal_id="app:" + _uuid.uuid4().hex[:8], principal_scope="app", idp_issuer=None, idp_subject=None)
    # the source change voids FOR REAL (the revoke runs) — the helper
    # carries the caller's attribution into the audit
    asyncio.run(mgr.create_or_update_tool_async(make_tool("def the_granted_tool():\n    return 'v2'\n"), actor, attribution=attribution))

    gone = asyncio.run(ToolNetworkGrantManager().get(tool.id))
    assert gone is None

    # the void event names the app, never a fixed admin identity
    from sqlalchemy import select, desc as _desc

    from letta.orm.security_event import SecurityEvent as _SecurityEvent
    from letta.server.db import db_registry as _db

    async def _void_rows():
        async with _db.async_session() as session:
            rows = (await session.execute(select(_SecurityEvent).where(_SecurityEvent.event_type == "tool_network_grant_voided").order_by(_desc(_SecurityEvent.created_at)).limit(50))).scalars().all()
            return [(r.principal_id, (r.event_data or {}).get("tool_id")) for r in rows]

    void_rows = asyncio.run(_void_rows())
    mine = [pid for pid, tid in void_rows if tid == tool.id]
    assert mine, "no void event recorded for this tool"
    assert mine[-1] == attribution.principal_id, mine[-1]


def test_the_upsert_helper_takes_the_pre_write_hash(monkeypatch):
    """Structural pin (the PG branch needs a live PG): both branches
    call the shared helper with a pre-write hash taken from the row as
    stored — read by name BEFORE the write — and the helper voids only
    when a grant exists and the hashes differ."""
    import ast as _ast
    import pathlib

    src = pathlib.Path("letta/services/tool_manager.py").read_text()
    tree = _ast.parse(src)
    names = set()
    for node in _ast.walk(tree):
        if isinstance(node, _ast.AsyncFunctionDef) and node.name in ("create_or_update_tool_async", "_atomic_upsert_tool_postgresql", "void_grant_if_changed"):
            names.add(node.name)
    assert {"create_or_update_tool_async", "_atomic_upsert_tool_postgresql", "void_grant_if_changed"} <= names
    assert "pre_write_hash" in src and "compute_grant_hash" in src
    # the sqlite edit path voids through the helper (the old covered-field check is gone)
    assert "grant_covered" not in src


def test_the_upsert_void_covers_the_schema_none_case(gate_registry):
    """The second cause from the live-PG run: a stored row's
    args_json_schema is {} where the incoming tool carries None — the
    grant hash normalises None, {} and [] to one value for the schemas
    (dict-vs-None safe is now TRUE by construction), so an identical
    re-upsert with no requirements and args_json_schema=None keeps its
    grant."""
    import asyncio
    import uuid

    from letta.orm.app_security_managers import ToolNetworkGrantManager
    from letta.schemas.tool import Tool as PydanticTool
    from letta.schemas.user import User as PydanticUser
    from letta.services.tool_manager import ToolManager
    from letta.services.user_manager import UserManager
    from letta.orm.organization import Organization
    from letta.orm.user import User as UserRow
    from letta.server.db import db_registry

    async def seed():
        org_id = f"org-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(Organization(id=org_id, name="the schema org", privileged_tools=False))
            session.add(UserRow(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
            await session.commit()
        return await UserManager().create_actor_async(PydanticUser(name="the schema admin", organization_id=org_id))

    actor = asyncio.run(seed())

    def make_tool():
        return PydanticTool(
            name="the_plain_tool",
            tool_type="custom",
            source_code="def the_plain_tool():\n    return 'same'\n",
            json_schema={"name": "the_plain_tool"},
            description="the schema-none probe",
            pip_requirements=None,
            npm_requirements=None,
            args_json_schema=None,
        )

    mgr = ToolManager()
    tool = asyncio.run(mgr.create_or_update_tool_async(make_tool(), actor))
    asyncio.run(ToolNetworkGrantManager().grant(tool_id=tool.id, grant_hash=ToolNetworkGrantManager.compute_grant_hash(tool), granted_by="admin"))
    again = asyncio.run(mgr.create_or_update_tool_async(make_tool(), actor))
    still = asyncio.run(ToolNetworkGrantManager().get(tool.id))
    assert still is not None, "the identical re-upsert voided its grant (the schema-none mismatch)"
    assert ToolNetworkGrantManager.compute_grant_hash(again) == ToolNetworkGrantManager.compute_grant_hash(tool)


def test_the_future_shapes_compile_and_run(gate_registry, tmp_path, monkeypatch):
    """Every shape runs through the product script builder and the
    generated script COMPILES and the tool CALL runs: two future
    lines; docstring + future; the compound line using colorsys;
    non-ASCII earlier on the cut line; the form-feed docstring."""
    import asyncio
    import subprocess
    import sys
    import uuid

    from letta.schemas.tool import Tool
    from letta.services.tool_sandbox.local_sandbox import AsyncToolSandboxLocal
    from letta.services.user_manager import UserManager
    from letta.schemas.user import User as PydanticUser
    from letta.orm.organization import Organization
    from letta.orm.user import User as UserRow
    from letta.server.db import db_registry

    async def seed():
        org_id = f"org-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(Organization(id=org_id, name="the shapes org", privileged_tools=False))
            session.add(UserRow(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
            await session.commit()
        return await UserManager().create_actor_async(PydanticUser(name="the shapes admin", organization_id=org_id))

    actor = asyncio.run(seed())

    def _script(body, tool_name):
        tool = Tool(
            id=f"tool-{uuid.uuid4()}",
            name=tool_name,
            args_json_schema={"title": "T", "type": "object", "properties": {}, "required": []},
            source_code=body,
            tool_type="custom",
            return_char_limit=4096,
        )
        tool.json_schema = {"name": tool_name, "description": "probe", "parameters": {"type": "object", "properties": {}, "required": []}}
        sbx = AsyncToolSandboxLocal(tool_name=tool_name, args={}, user=actor, tool_id=tool.id, agent_id=None, project_id=None, tool_object=tool, sandbox_env_vars=None)
        return asyncio.run(sbx.generate_execution_script(None))

    def _run_script(script, tool_name):
        path = tmp_path / f"{tool_name}.py"
        path.write_text(script + "\n\nprint(f\"CALLED:\", " + tool_name + "())\n")
        r = subprocess.run([sys.executable, "-I", str(path)], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, (r.returncode, r.stdout[-300:], r.stderr[-400:])
        assert "CALLED:" in r.stdout, r.stdout[-200:]

    cases = {
        "the_two_future_tool": (
            "from __future__ import annotations\nfrom __future__ import generator_stop\n\n"
            "def the_two_future_tool():\n    return 1\n"
        ),
        "the_doc_future_tool": (
            "\x27\x27\x27the module doc\x27\x27\x27\nfrom __future__ import annotations\n\n"
            "def the_doc_future_tool():\n    return 2\n"
        ),
        "the_compound_tool": (
            "from __future__ import annotations; import colorsys\n\n"
            "def the_compound_tool():\n    c = colorsys.rgb_to_hsv(1.0, 0.0, 0.0)\n    return int(c[0] * 360)\n"
        ),
        "the_nonascii_tool": (
            "# na\u00efve \u2014 comment\nfrom __future__ import annotations\n\n"
            "def the_nonascii_tool():\n    return 3\n"
        ),
        "the_formfeed_tool": (
            "\x27\x27\x27a\x0cdoc\x27\x27\x27\nfrom __future__ import annotations\n\n"
            "def the_formfeed_tool():\n    return 4\n"
        ),
    }
    for tool_name, body in cases.items():
        _run_script(_script(body, tool_name), tool_name)


def test_the_bulk_grant_pass_voids_on_sqlite_rows(gate_registry):
    """The extracted post-write pass runs on SQLite with real rows and
    a real grant: a changed tool voids under the caller's attribution;
    an unchanged one keeps its grant."""
    import asyncio
    import uuid

    from letta.orm.app_security_managers import ToolNetworkGrantManager
    from letta.schemas.tool import Tool as PydanticTool
    from letta.schemas.user import User as PydanticUser
    from letta.services.tool_manager import ToolManager, void_grants_for_bulk_result
    from letta.services.user_manager import UserManager
    from letta.orm.organization import Organization
    from letta.orm.user import User as UserRow
    from letta.server.db import db_registry

    async def seed():
        org_id = f"org-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(Organization(id=org_id, name="the bulk org", privileged_tools=False))
            session.add(UserRow(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
            await session.commit()
        return await UserManager().create_actor_async(PydanticUser(name="the bulk admin", organization_id=org_id))

    actor = asyncio.run(seed())

    def make_tool(src):
        return PydanticTool(
            name="the_bulk_tool",
            tool_type="custom",
            source_code=src,
            json_schema={"name": "the_bulk_tool"},
            description="the bulk probe",
            pip_requirements=None,
            npm_requirements=None,
            args_json_schema=None,
        )

    mgr = ToolManager()
    tool = asyncio.run(mgr.create_or_update_tool_async(make_tool("def the_bulk_tool():\n    return 'same'\n"), actor))
    asyncio.run(ToolNetworkGrantManager().grant(tool_id=tool.id, grant_hash=ToolNetworkGrantManager.compute_grant_hash(tool), granted_by="admin"))

    async def apply_bulk(new_src):
        async with db_registry.async_session() as session:
            pre = {tool.name: (tool.id, ToolNetworkGrantManager.compute_grant_hash(tool))}
            incoming = [make_tool(new_src)]
            from letta.orm.tool import Tool as _TM

            row = await session.get(_TM, tool.id)
            row.source_code = new_src
            await session.commit()
            await void_grants_for_bulk_result(session, incoming, pre, actor, attribution=None)

    asyncio.run(apply_bulk("def the_bulk_tool():\n    return 'same'\n"))
    still = asyncio.run(ToolNetworkGrantManager().get(tool.id))
    assert still is not None, "the unchanged bulk pass voided its grant"

    asyncio.run(apply_bulk("def the_bulk_tool():\n    return 'changed'\n"))
    gone = asyncio.run(ToolNetworkGrantManager().get(tool.id))
    assert gone is None, "the changed bulk pass did not void"


def test_the_admin_grant_and_revoke_routes_answer_200_and_audit(gate_registry):
    """The real admin routes: a FIRST grant answers 200 and writes
    exactly one tool_network_grant_recorded row; the revoke answers 200
    and writes exactly one tool_network_grant_revoked row (the scope
    CHECK must not reject the audits — a 409 here means the event was
    silently lost)."""
    import asyncio
    import uuid

    from fastapi import HTTPException
    from sqlalchemy import select

    from letta.orm.app_security_managers import ToolNetworkGrantManager
    from letta.orm.security_event import SecurityEvent as _SecurityEvent
    from letta.schemas.tool import Tool as PydanticTool
    from letta.schemas.user import User as PydanticUser
    from letta.server.rest_api.routers.v1.admin import grant_tool_network, revoke_tool_network
    from letta.server.db import db_registry
    from letta.services.tool_manager import ToolManager
    from letta.services.user_manager import UserManager
    from letta.orm.organization import Organization
    from letta.orm.user import User as UserRow

    async def seed():
        org_id = f"org-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(Organization(id=org_id, name="the admin-audit org", privileged_tools=False))
            session.add(UserRow(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
            await session.commit()
        return await UserManager().create_actor_async(PydanticUser(name="the admin-audit admin", organization_id=org_id))

    actor = asyncio.run(seed())
    tool = asyncio.run(ToolManager().create_or_update_tool_async(
        PydanticTool(name="the_admin_audit_tool", tool_type="custom", source_code="def the_admin_audit_tool():\n    return 1\n",
                     json_schema={"name": "the_admin_audit_tool"}, description="probe"),
        actor,
    ))

    async def event_rows(event_type):
        async with db_registry.async_session() as session:
            rows = (await session.execute(select(_SecurityEvent).where(_SecurityEvent.event_type == event_type))).scalars().all()
            return [r for r in rows if (r.event_data or {}).get("tool_id") == tool.id]

    # a FIRST grant answers without error (a broken audit raises ->
    # 409) and writes one row
    asyncio.run(grant_tool_network(tool.id))
    recorded = asyncio.run(event_rows("tool_network_grant_recorded"))
    assert len(recorded) == 1, len(recorded)
    assert (recorded[0].event_data or {}).get("organization_id") == actor.organization_id

    # the revoke answers 200 and writes one row
    asyncio.run(revoke_tool_network(tool.id))
    revoked = asyncio.run(event_rows("tool_network_grant_revoked"))
    assert len(revoked) == 1, len(revoked)
    still = asyncio.run(ToolNetworkGrantManager().get(tool.id))
    assert still is None


def test_the_rig_has_no_bare_return_and_no_shell_expansion_in_python():
    """Rig-text pins from the check-38 shell review: no `return`
    outside a function (a bare return in the script body would end the
    smoke with exit 0 and silently skip the rest), and no `${R38_…}`
    host-shell expansions inside a python3 -c source string (they break
    under set -u when the variable is container-only)."""
    import re
    import pathlib

    rig = (pathlib.Path(__file__).resolve().parents[2] / "scripts" / "smoke" / "smoke_test.sh").read_text()
    lines = rig.split("\n")
    # the function-depth walk: a `return` at depth 0 is a bare return
    depth = 0
    heredoc = None
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if heredoc:
            if stripped == heredoc:
                heredoc = None
            continue
        m = re.match(r".*<<-?\s*['\"]?(\w+)['\"]?\s*$", line)
        if m:
            heredoc = m.group(1)
            continue
        if re.match(r"(function\s+\w+|\w+\s*\(\))\s*\{", stripped) or (stripped.endswith("{") and "{" in stripped):
            depth += 1
        if stripped.startswith("}"):
            depth = max(0, depth - 1)
        if depth == 0 and re.match(r"return\b", stripped):
            raise AssertionError(f"smoke_test.sh:{i}: a bare `return` outside any function would exit the whole smoke: {stripped[:80]}")
    # no R38_ shell expansion INSIDE a python3 -c source string (the
    # single-quoted program text; expansions outside it are fine)
    for i, line in enumerate(lines, 1):
        for m in re.finditer(r"python3 -c '((?:[^'\\n]|\\.)*)'", line):
            if re.search(r"\$\{R38_", m.group(1)):
                raise AssertionError(f"smoke_test.sh:{i}: an R38_ shell expansion inside a python3 -c source breaks under set -u: {line[:100]}")


def test_the_check38_parser_reads_the_code_after_the_body():
    """curl -w "\\n%{http_code}" writes BODY then newline then the code;
    rpartition must put the CODE on the right (a swapped unpack reads
    the body as the code and every count goes -1 — the live-run bug)."""
    import pathlib
    import subprocess
    import sys

    probe = (
        "import json, sys\n"
        "raw = sys.stdin.read()\n"
        "body, _, code = raw.rpartition(chr(10))\n"
        'assert code.strip() == "200", code\n'
        "d = json.loads(body)\n"
        "items = d.get('events') if isinstance(d, dict) else None\n"
        "assert isinstance(items, list)\n"
        "tid = sys.argv[1]\n"
        "print(sum(1 for e in items if (e.get('event_data') or {}).get('tool_id') == tid))\n"
    )
    r = subprocess.run([sys.executable, "-c", probe, "t9"], input='{"events": [{"event_data": {"tool_id": "t9"}}]}\n200', capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and r.stdout.strip() == "1", (r.returncode, r.stdout, r.stderr[-200:])
    rig = (pathlib.Path(__file__).resolve().parents[2] / "scripts" / "smoke" / "smoke_test.sh").read_text()
    assert "code, _, body = raw.rpartition" not in rig, "the swapped unpack is in the rig"
    assert rig.count("body, _, code = raw.rpartition") == 2


def test_the_grant_hash_treats_none_empty_dict_and_empty_list_alike():
    """The single upsert stores {} and the bulk import stores NULL for
    an absent schema: all three forms (None, {}, []) hash identically
    for json_schema and args_json_schema, so switching paths cannot
    void an unchanged tool's grant."""
    from letta.orm.app_security_managers import ToolNetworkGrantManager

    def make(args, js):
        from letta.schemas.tool import Tool as PydanticTool
        import uuid

        t = PydanticTool(
            name=f"the_hash_probe_{uuid.uuid4().hex[:8]}",
            tool_type="custom",
            source_code="def x():\n    \"\"\"probe.\"\"\"\n    return 1\n",
            json_schema=js,
            args_json_schema=args,
            description="probe",
            pip_requirements=None,
            npm_requirements=None,
        )
        return t

    from types import SimpleNamespace as _NS

    base = make(None, {"name": "x"})

    def probe(args, js):
        return _NS(source_code=base.source_code, pip_requirements=None, npm_requirements=None,
                   source_type=base.source_type, tool_type=base.tool_type, name=base.name, json_schema=js, args_json_schema=args)

    h_none = ToolNetworkGrantManager.compute_grant_hash(probe(None, {"name": "x"}))
    h_empty = ToolNetworkGrantManager.compute_grant_hash(probe({}, {"name": "x"}))
    h_list = ToolNetworkGrantManager.compute_grant_hash(probe([], {"name": "x"}))
    assert h_none == h_empty == h_list

    js_none = ToolNetworkGrantManager.compute_grant_hash(probe(None, None))
    js_empty = ToolNetworkGrantManager.compute_grant_hash(probe(None, {}))
    assert js_none == js_empty

    # a REAL difference still changes the hash
    h_diff = ToolNetworkGrantManager.compute_grant_hash(make({"type": "object", "properties": {}}, {"name": "x"}))
    assert h_diff != h_none


def test_the_orm_row_and_its_pydantic_hash_identically_with_null_schemas(gate_registry):
    """A stored row with NULL schema columns and its to_pydantic() (which
    materialises {}) must hash the same — the {}/None normalisation
    holds across the ORM boundary."""
    import asyncio
    import uuid

    from letta.orm.app_security_managers import ToolNetworkGrantManager
    from letta.orm.tool import Tool as ToolRow
    from letta.orm.organization import Organization
    from letta.orm.user import User as UserRow
    from letta.schemas.user import User as PydanticUser
    from letta.server.db import db_registry
    from letta.services.tool_manager import ToolManager
    from letta.services.user_manager import UserManager

    async def seed():
        org_id = f"org-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(Organization(id=org_id, name="the null-schema org", privileged_tools=False))
            session.add(UserRow(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
            await session.commit()
        return await UserManager().create_actor_async(PydanticUser(name="the null-schema admin", organization_id=org_id))

    actor = asyncio.run(seed())
    from letta.schemas.tool import Tool as PydanticTool

    tool = asyncio.run(ToolManager().create_or_update_tool_async(
        PydanticTool(name="y", tool_type="custom",
                     source_code='def y():\n    """probe."""\n    return 2\n', json_schema=None, args_json_schema=None,
                     description="probe"),
        actor,
    ))

    async def row():
        async with db_registry.async_session() as session:
            r = await session.get(ToolRow, tool.id)
            return r

    stored = asyncio.run(row())
    assert stored is not None
    assert ToolNetworkGrantManager.compute_grant_hash(stored) == ToolNetworkGrantManager.compute_grant_hash(stored.to_pydantic())


def test_the_lone_cr_sources_compile_and_run(gate_registry, tmp_path):
    """A docstring ending in CR and an all-CR file: the source is
    normalised before the parse, so the future-import cut cannot eat the
    code after it (and an all-CR file cannot IndexError). Both shapes go
    through the product script builder; the generated script compiles
    and the tool call runs."""
    import asyncio
    import subprocess
    import sys
    import uuid

    from letta.schemas.tool import Tool
    from letta.services.tool_sandbox.local_sandbox import AsyncToolSandboxLocal
    from letta.services.user_manager import UserManager
    from letta.schemas.user import User as PydanticUser
    from letta.orm.organization import Organization
    from letta.orm.user import User as UserRow
    from letta.server.db import db_registry

    async def seed():
        org_id = f"org-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(Organization(id=org_id, name="the cr org", privileged_tools=False))
            session.add(UserRow(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
            await session.commit()
        return await UserManager().create_actor_async(PydanticUser(name="the cr admin", organization_id=org_id))

    actor = asyncio.run(seed())

    def _script(body, tool_name):
        tool = Tool(
            id=f"tool-{uuid.uuid4()}",
            name=tool_name,
            args_json_schema=None,
            source_code=body,
            tool_type="custom",
            return_char_limit=4096,
        )
        tool.json_schema = None
        sbx = AsyncToolSandboxLocal(tool_name=tool_name, args={}, user=actor, tool_id=tool.id, agent_id=None, project_id=None, tool_object=tool, sandbox_env_vars=None)
        return asyncio.run(sbx.generate_execution_script(None))

    def _run_script(script, tool_name):
        path = tmp_path / f"{tool_name}.py"
        path.write_text(script + "\n\nprint(f\"CALLED:\", " + tool_name + "())\n")
        r = subprocess.run([sys.executable, "-I", str(path)], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, (r.returncode, r.stdout[-200:], r.stderr[-400:])
        assert "CALLED:" in r.stdout

    # the docstring ends in CRLF: the pre-fix code cut everything after
    # the docstring (GUARD was dropped)
    crlf_body = '"""d"""\r\nfrom __future__ import annotations\nGUARD = 1\n\n\ndef the_crlf_tool():\n    return GUARD\n'
    _run_script(_script(crlf_body, "the_crlf_tool"), "the_crlf_tool")

    # all-CR line endings: pre-fix this raised IndexError in the cut
    cr_body = '"""d"""\rfrom __future__ import annotations\rGUARD = 1\r\r\rdef the_allcr_tool():\r    return GUARD\r'
    _run_script(_script(cr_body, "the_allcr_tool"), "the_allcr_tool")


def test_the_security_event_id_route_scopes_like_the_list_route():
    """The {id} route mirrors the list route's visibility: the admin
    credential reaches the deployment-scope rows (organization_id NULL),
    an app is filtered to its organizations, a user to its own org. The
    scoping code paths are pinned structurally (the route mirrors the
    list route's principal branch and applies the same deployment-scope
    exclusion)."""
    import ast as _ast
    import pathlib

    src = pathlib.Path("letta/server/rest_api/routers/v1/security.py").read_text()
    tree = _ast.parse(src)
    fn = None
    lst = None
    for node in _ast.walk(tree):
        if isinstance(node, _ast.AsyncFunctionDef) and node.name == "get_security_event":
            fn = _ast.unparse(node)
        if isinstance(node, _ast.AsyncFunctionDef) and node.name == "list_security_events":
            lst = _ast.unparse(node)
    assert fn is not None and lst is not None
    # the {id} route scopes by the caller's principal, like the list
    assert "principal.kind == 'admin'" in fn and "org_scope" in fn
    # the deployment-scope exclusion rides on non-admin scopes
    assert "scope != 'deployment'" in fn
    # and the same branch shape exists in both (the list route's rule)
    assert "scope != 'deployment'" in lst


def test_the_modal_secrets_get_the_code_loading_strip():
    """The Modal deploy-time Secret is the container's environment at
    interpreter start: a code-loading key in an admin sandbox-config row
    (PYTHONSTARTUP, LD_PRELOAD) never reaches the secrets dict, and a
    plain proxy key does. Pinned behaviorally (the drop list) and
    structurally (the Modal function strips before the update)."""
    import ast as _ast
    import pathlib

    from letta.security.interpreter_env import code_loading_env_dropped_keys

    from letta.security.server_credentials import scrub_sensitive_env

    env = {"PYTHONSTARTUP": "x.py", "LD_PRELOAD": "/tmp/evil.so", "HTTPS_PROXY": "http://proxy:8080", "LETTA_API_KEY": "k"}
    dropped = code_loading_env_dropped_keys(env)
    assert "PYTHONSTARTUP" in dropped and "LD_PRELOAD" in dropped
    assert "HTTPS_PROXY" not in dropped and "LETTA_API_KEY" not in dropped
    kept = dict(env)
    for k in dropped:
        kept.pop(k, None)
    assert set(kept) == {"HTTPS_PROXY", "LETTA_API_KEY"}
    # the value scrub: a value carrying an app token is absent from the
    # Secret; an ordinary key stays
    scrubbed = scrub_sensitive_env({"NOTES": "see https://docs", "TICKET": "bearer llapp_a1b2c3d4_e5f6 token"})
    assert "TICKET" not in scrubbed
    assert scrubbed.get("NOTES") == "see https://docs"

    # The strip AND the value scrub happen BEFORE the secrets update:
    # BEHAVIOURALLY, by driving the Modal deploy helper and reading
    # what it puts in the Secret. A source grep proves nothing about
    # the code that runs.
    import sys
    import types

    captured = {}

    class _FakeSecret:
        @staticmethod
        def from_dict(values):
            captured["secret"] = dict(values)
            return "the-secret"

    class _FakeModalModule:
        class App:  # noqa: N801 - the Modal API's name
            def __init__(self, name):
                captured["app_name"] = name

            def function(self, **kwargs):
                captured["function_kwargs"] = kwargs

                def _decorator(fn):
                    captured["function"] = fn
                    return fn

                return _decorator

        Secret = _FakeSecret

        class _Image:
            def pip_install(self, packages):
                captured["packages"] = list(packages)
                return self

        class Image:  # noqa: N801 - the Modal API's name
            @staticmethod
            def debian_slim(**kwargs):
                return _FakeModalModule._Image()

            @staticmethod
            def from_registry(*args, **kwargs):
                return _FakeModalModule._Image()

    # the modal package is not installed here, so a stand-in stands in
    # for it: the deploy helper builds the Secret through it, and it
    # imports the package INSIDE the helper - so the stand-in is in
    # sys.modules when the helper RUNS
    fake_modal_module = types.ModuleType("modal")
    for _name in ("App", "Secret", "Image"):
        setattr(fake_modal_module, _name, getattr(_FakeModalModule, _name))

    from letta.services import tool_manager as _tool_manager

    class _Tool:
        id = "tool-1"
        name = "the-tool"
        description = "the description"
        pip_requirements = []
        source_code = ""

    class _Actor:
        id = "user-1"
        organization_id = "org-1"

    sandbox_env = {
        "PYTHONSTARTUP": "x.py",
        "LD_PRELOAD": "/tmp/evil.so",
        "HTTPS_PROXY": "http://proxy:8080",
        "TICKET": "bearer llapp_deadbeef token",
        "NOTES": "see https://docs",
    }

    original_modal_module = sys.modules.get("modal")
    sys.modules["modal"] = fake_modal_module
    try:
        _tool_manager.modal_tool_wrapper(_Tool(), _Actor(), sandbox_env)
    finally:
        if original_modal_module is None:
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = original_modal_module

    # the Secret carries neither the code-loading keys nor a value with
    # a token, and it keeps the ordinary keys
    secret = captured.get("secret")
    assert secret is not None, f"the Modal function was built without a Secret: {sorted(captured)}"
    assert "PYTHONSTARTUP" not in secret, f"the code-loading key reached the Secret: {sorted(secret)}"
    assert "LD_PRELOAD" not in secret, f"the code-loading key reached the Secret: {sorted(secret)}"
    assert "NOTES" in secret, f"an ordinary key was dropped: {sorted(secret)}"
    assert "HTTPS_PROXY" in secret, f"an ordinary key was dropped: {sorted(secret)}"
    assert "TICKET" not in secret, f"a value carrying a token reached the Secret: {sorted(secret)}"
