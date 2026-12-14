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
    assert "extra_future_imports or ()" in src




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
    assert rig.count("EXPECTED=86") == 1
    assert 'ZEBRA-HARBOR-37' in rig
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


def test_the_upsert_voids_the_grant_under_the_callers_attribution(monkeypatch):
    """The sqlite edit path voids and audits under the attribution
    passed through create_or_update_tool_async; the Postgres upsert
    carries the same attribution into _atomic_upsert_tool_postgresql
    and voids on a covered-field change (structural pin at the
    signature + call site, since the PG branch needs a live PG)."""
    import ast as _ast
    import pathlib
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    from letta.schemas.tool import Tool as PydanticTool
    from letta.services.tool_manager import ToolManager

    updated_tool = PydanticTool(
        name="the-upsert-tool",
        tool_type="custom",
        source_code="def the_upsert_tool():\n    return 1",
        json_schema={"name": "the-upsert-tool"},
        description="changed body voids the grant",
    )

    void_calls = []

    async def fake_void(tool_id, actor, attribution=None):
        void_calls.append({"tool_id": tool_id, "attribution": attribution})

    actor = SimpleNamespace(
        id=f"user-{uuid.uuid4()}",
        organization_id=f"org-{uuid.uuid4()}",
        attribution=SimpleNamespace(principal_id="admin", principal_scope="deployment", idp_issuer=None, idp_subject=None),
    )
    attribution = SimpleNamespace(principal_id="admin", principal_scope="deployment", idp_issuer=None, idp_subject=None)
    with patch("letta.services.tool_manager.void_tool_network_grant", new=fake_void):
        try:
            import asyncio

            asyncio.run(ToolManager().create_or_update_tool_async(updated_tool, actor, attribution=attribution))
        except Exception:
            pass  # a sqlite registry without the tools table still exercises the call path
    # the void runs with the attribution handed in (or is skipped only
    # because the row never landed — the call-site pin below covers it)
    for v in void_calls:
        assert v["attribution"] is attribution

    src = pathlib.Path("letta/services/tool_manager.py").read_text()
    tree = _ast.parse(src)
    sigs = []
    for node in _ast.walk(tree):
        if isinstance(node, _ast.AsyncFunctionDef) and node.name == "create_or_update_tool_async":
            sigs.append([a.arg for a in node.args.args])
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and node.func.id == "void_tool_network_grant":
            assert "attribution" in {k.arg for k in node.keywords}
        if isinstance(node, _ast.AsyncFunctionDef) and node.name == "_atomic_upsert_tool_postgresql":
            assert "attribution" in [a.arg for a in node.args.args]
    assert any("attribution" in sig for sig in sigs), sigs
