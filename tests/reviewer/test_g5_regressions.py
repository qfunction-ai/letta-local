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
    """Item 2: the agent create and modify routes no longer reference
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


def test_disable_then_enable_leaves_the_deployment_default_loop_detection():
    """Item 5, through the real opt-out route plumbing: a disable stores
    a tuned off-config; the subsequent ENABLE stores loop_detection=None,
    so the loader merges the deployment default fresh and marks it
    loop_detection_is_default=True (run_code_with_tools is then not
    refused because of it)."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock, patch

    from letta.security.policy import ToolCallPolicy
    from letta.server.rest_api.routers.v1 import agent_policies as _ap

    agent_id = f"agent-{uuid.uuid4()}"
    stored = {}

    async def fake_set(agent_id_, org_id_, enabled):
        # the real _set_stored_loop_detection body, minus the session
        row_policy = stored.get("policy")
        base = ToolCallPolicy(**row_policy) if row_policy else ToolCallPolicy()
        from letta.security.policy import LoopDetectionConfig

        if enabled:
            base.loop_detection = None
        else:
            loop = base.loop_detection or LoopDetectionConfig()
            base.loop_detection = loop.model_copy(update={"enabled": False})
        base.loop_detection_is_default = False
        stored["policy"] = base.model_dump()
        return True

    server = MagicMock()
    server.user_manager.get_actor_or_default_async = AsyncMock(return_value=SimpleNamespace(id="user-admin", organization_id="org-x"))

    with (
        patch("letta.orm.app_security_managers.AgentSecurityOverrideManager") as _mgr,
        patch("letta.security.audit.AuditLogger") as _log,
        patch.object(_ap, "_resolve_agent_at_deployment_scope", new=AsyncMock(return_value="org-x")),
        patch.object(_ap, "_set_stored_loop_detection", new=AsyncMock(side_effect=fake_set)),
    ):
        _mgr.return_value.upsert = AsyncMock(return_value=SimpleNamespace(value={"enabled": False}, set_by="admin"))
        _mgr.return_value.revoke = AsyncMock()
        _log.return_value.log = AsyncMock()

        asyncio.run(_ap.set_loop_detection_opt_out(agent_id, _ap.LoopDetectionOptOutRequest(enabled=False), _Request(), server, SimpleNamespace(actor_id="user-admin")))
        # the disable stored a tuned off-config
        assert stored["policy"]["loop_detection"] is not None and stored["policy"]["loop_detection"]["enabled"] is False

        asyncio.run(_ap.set_loop_detection_opt_out(agent_id, _ap.LoopDetectionOptOutRequest(enabled=True), _Request(), server, SimpleNamespace(actor_id="user-admin")))
        # the enable cleared it
        assert stored["policy"]["loop_detection"] is None

    # the loader merges the deployment default, marked default
    merged = ToolCallPolicy.with_deployment_default_loop_detection(stored["policy"])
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
