"""One bad batch call must not abort the batch; direct-path failures
are neutral; and the git proxy forwards only git smart-HTTP headers.

Covers:
  - a malformed memory update, a read-only block, and an unknown block
    label each become per-call error results while the valid call's
    write still lands;
  - a tool-execution failure returns a fixed message with no exception
    text;
  - an unattached tool is refused on the per-agent run endpoint path
    and in the batch worker, and a batch memory write on an unattached
    tool writes nothing;
  - the canary match records its audit event;
  - run_code with an unloadable policy injects no tool source;
  - the git proxy forwards only the git smart-HTTP headers, resolves
    the actor on every path, and always sets the organization header
    from the actor;
  - the real policy loader's fail-closed branch: a policy read failure
    returns a deny-all checker.
"""

import asyncio
from unittest.mock import MagicMock

from fastapi import HTTPException

import letta.security.agent_security as _sec_module
from letta.schemas.llm_config import LLMConfig
from letta.security.policy import LoopDetectionConfig, PolicyChecker, ToolCallPolicy
from letta.security.policy_gate import policy_is_restrictive
from letta.settings import tool_settings

RESTRICTIVE_MESSAGE = "run_code_with_tools is disabled for this agent because its tool policy restricts tool calls."


def _tool(name: str):
    from uuid import uuid4

    from letta.schemas.tool import Tool

    return Tool(id=f"tool-{uuid4().hex[:8]}", name=name)


def _real_agent_state(tools=None, memory_blocks=None):
    from datetime import datetime, timezone
    from uuid import uuid4

    from letta.schemas.agent import AgentState, AgentType
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.memory import Memory

    blocks = memory_blocks or [Block(label="system/persona", value="test persona", limit=500)]
    state = AgentState(
        id=f"agent-{uuid4()}",
        name="final-batch-agent",
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig.default_config("gpt-4o-mini"),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=Memory(agent_type=AgentType.letta_v1_agent, blocks=blocks),
        system="You are a helpful assistant.",
        tools=[],
        sources=[],
        blocks=[],
        message_ids=[f"message-{uuid4()}"],
        created_at=datetime.now(timezone.utc),
    )
    if tools:
        state.tools = list(tools)
    return state


def _patch_loader(monkeypatch, policy=None):
    async def _fake_load(shim):
        shim.policy_checker = PolicyChecker(policy if policy is not None else ToolCallPolicy())

    monkeypatch.setattr(_sec_module, "load_tool_call_policy", _fake_load)


def _patch_loader_with_spy(monkeypatch, audit_spy, policy=None):
    """Install the loader and an audit logger that records events instead
    of persisting them."""

    class _SpyAuditLogger:
        def __init__(self, events):
            self.events = events

        async def log(self, **kwargs):
            self.events.append(kwargs)

    async def _fake_load(shim):
        shim.policy_checker = PolicyChecker(policy if policy is not None else ToolCallPolicy())
        shim.audit_logger = _SpyAuditLogger(audit_spy.events)

    monkeypatch.setattr(_sec_module, "load_tool_call_policy", _fake_load)


# --- one bad batch call must not abort the batch ----------------------------


class _RecordingBlockManager:
    def __init__(self):
        self.updates = None

    async def bulk_update_block_values_async(self, updates=None, actor=None):
        self.updates = updates


def _make_batch_agent(block_manager):
    from letta.agents.letta_agent_batch import LettaAgentBatch

    agent = LettaAgentBatch.__new__(LettaAgentBatch)
    agent.actor = MagicMock()
    agent.sandbox_config_manager = MagicMock()

    async def _fake_build():
        return MagicMock(), {}

    agent._build_sandbox = _fake_build
    agent.block_manager = block_manager
    return agent


def _run_mixed_batch(monkeypatch, state, calls):
    """calls: list of (agent_id_suffix, tool_name, args) on one shared
    state; runs the batch memory writer through _execute_tools."""
    from letta.agents.letta_agent_batch import _ResumeContext

    _patch_loader(monkeypatch)
    block_manager = _RecordingBlockManager()
    agent = _make_batch_agent(block_manager)

    agent_ids = []
    name_map = {}
    args_map = {}
    state_map = {}
    for suffix, tool_name, args in calls:
        aid = f"{state.id}-{suffix}"
        agent_ids.append(aid)
        name_map[aid] = tool_name
        args_map[aid] = args
        state_map[aid] = state

    ctx = _ResumeContext(
        batch_items=[],
        agent_ids=agent_ids,
        agent_state_map=state_map,
        provider_results={},
        tool_call_name_map=name_map,
        tool_call_args_map=args_map,
        should_continue_map={},
        request_status_updates=[],
    )
    results = asyncio.run(agent._execute_tools(ctx))
    by_suffix = {aid.rsplit("-", 1)[-1]: res for aid, res in results}
    return by_suffix, block_manager


def test_batch_one_bad_call_does_not_abort_the_rest(monkeypatch):
    """A malformed call, a read-only block, and an unknown label each
    yield an error result; the valid call's write still lands."""
    from letta.schemas.block import Block

    state = _real_agent_state(
        tools=[_tool("rethink_memory")],
        memory_blocks=[
            Block(label="system/persona", value="test persona", limit=500),
            Block(label="system/locked", value="locked", limit=500, read_only=True),
        ],
    )

    calls = [
        ("malformed", "rethink_memory", {"target_block_label": "system/persona"}),
        ("readonly", "rethink_memory", {"new_memory": "x", "target_block_label": "system/locked"}),
        ("unknownlabel", "rethink_memory", {"new_memory": "x", "target_block_label": "system/does-not-exist"}),
        ("valid", "rethink_memory", {"new_memory": "updated persona", "target_block_label": "system/persona"}),
    ]
    by_suffix, block_manager = _run_mixed_batch(monkeypatch, state, calls)

    assert len(by_suffix) == 4, f"every call must get a result, got {len(by_suffix)}: {by_suffix}"
    assert by_suffix["malformed"].status == "error", f"the malformed call must be an error: {by_suffix['malformed']}"
    assert by_suffix["readonly"].status == "error", f"the read-only call must be an error: {by_suffix['readonly']}"
    assert by_suffix["unknownlabel"].status == "error", f"the unknown-label call must be an error: {by_suffix['unknownlabel']}"
    assert by_suffix["valid"].status == "success", f"the valid call must succeed: {by_suffix['valid']}"
    assert block_manager.updates is not None and len(block_manager.updates) == 1, (
        f"exactly the valid write must land: {block_manager.updates}"
    )


# --- batch execution errors are neutral --------------------------------------


def test_batch_execution_failure_is_neutral(monkeypatch):
    """A raising executor produces a fixed message with no exception
    text."""
    from letta.agents.letta_agent_batch import ToolExecutionParams, execute_tool_wrapper

    state = _real_agent_state(tools=[_tool("web_search")])

    async def _fake_load(shim):
        shim.policy_checker = PolicyChecker(ToolCallPolicy())

    monkeypatch.setattr(_sec_module, "load_tool_call_policy", _fake_load)

    from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

    monkeypatch.setattr(ToolExecutionManager, "__init__", lambda self, *a, **k: None)

    async def _boom(self, function_name, function_args, tool, actor=None, agent_step_span=None, **kwargs):
        raise RuntimeError("classified internals boom zebra")

    monkeypatch.setattr(ToolExecutionManager, "execute_tool_async", _boom)

    params = ToolExecutionParams(
        agent_id=state.id,
        tool_call_name="web_search",
        tool_args={"query": "x"},
        agent_state=state,
        actor=MagicMock(),
        sbx_config=MagicMock(),
        sbx_env_vars={},
    )
    _, result = asyncio.run(execute_tool_wrapper(params))
    assert result.status == "error", f"a failed execution must be an error result: {result}"
    assert "zebra" not in str(result.func_return), f"the exception text must not reach the model: {result.func_return}"
    assert result.func_return == "Tool 'web_search' failed to execute.", f"the message must be the fixed one: {result.func_return}"


# --- unattached tools are refused on the direct paths ------------------------


def test_unattached_tool_refused_in_batch_worker(monkeypatch):
    from letta.agents.letta_agent_batch import ToolExecutionParams, execute_tool_wrapper

    state = _real_agent_state(tools=[])  # web_search NOT attached
    _patch_loader(monkeypatch)

    from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

    called = {"count": 0}

    async def _fake_execute(self, function_name, function_args, tool, actor=None, agent_step_span=None, **kwargs):
        called["count"] += 1
        from letta.schemas.tool_execution_result import ToolExecutionResult

        return ToolExecutionResult(status="success", func_return="ok")

    monkeypatch.setattr(ToolExecutionManager, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(ToolExecutionManager, "execute_tool_async", _fake_execute)

    params = ToolExecutionParams(
        agent_id=state.id,
        tool_call_name="web_search",
        tool_args={"query": "x"},
        agent_state=state,
        actor=MagicMock(),
        sbx_config=MagicMock(),
        sbx_env_vars={},
    )
    _, result = asyncio.run(execute_tool_wrapper(params))
    assert result.status == "error", f"an unattached tool must be refused: {result}"
    assert called["count"] == 0, f"the executor must not run for an unattached tool, ran {called['count']}"


def test_unattached_tool_refused_on_run_endpoint(monkeypatch):
    """Driving the real per-agent run handler: an unattached tool raises
    the route's 404 before the policy helper runs and before the
    executor is constructed or called."""
    import pytest

    import letta.security.agent_security as _run_sec
    import letta.server.rest_api.routers.v1.agents as agents_router
    from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

    actor = MagicMock()
    agent = MagicMock()
    agent.tools = []  # web_search NOT attached
    agent.tool_exec_environment_variables = []

    policy_calls = {"count": 0}
    execute_calls = {"count": 0}
    constructor_calls = {"count": 0}

    async def _get_actor(actor_id=None):
        return actor

    async def _get_agent(agent_id=None, actor=None, include_relationships=None):
        return agent

    async def _spy_load(shim):
        policy_calls["count"] += 1
        from letta.security.policy import PolicyChecker, ToolCallPolicy

        shim.policy_checker = PolicyChecker(ToolCallPolicy())

    async def _fake_execute(self, function_name, function_args, tool, actor=None, agent_step_span=None, **kwargs):
        execute_calls["count"] += 1
        from letta.schemas.tool_execution_result import ToolExecutionResult

        return ToolExecutionResult(status="success", func_return="ok")

    def _spy_init(self, *args, **kwargs):
        constructor_calls["count"] += 1

    monkeypatch.setattr(_run_sec, "load_tool_call_policy", _spy_load)
    monkeypatch.setattr(ToolExecutionManager, "__init__", _spy_init)
    monkeypatch.setattr(ToolExecutionManager, "execute_tool_async", _fake_execute)

    server = MagicMock()
    server.user_manager.get_actor_or_default_async = _get_actor
    server.agent_manager.get_agent_by_id_async = _get_agent

    request = MagicMock()
    request.args = {"query": "hello"}

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(
            agents_router.run_tool_for_agent(
                agent_id="agent-22222222-2222-2222-2222-222222222222",
                tool_name="web_search",
                request=request,
                server=server,
                headers=MagicMock(actor_id=actor.id),
            )
        )
    assert excinfo.value.status_code == 404, f"an unattached tool must 404, got {excinfo.value.status_code}"
    assert "not found or not attached" in str(excinfo.value.detail), f"the 404 must say not attached: {excinfo.value.detail}"
    assert policy_calls["count"] == 0, f"the policy helper must not run for an unattached tool, ran {policy_calls['count']}"
    assert constructor_calls["count"] == 0, (
        f"the executor must not be constructed for an unattached tool, constructed {constructor_calls['count']}"
    )
    assert execute_calls["count"] == 0, f"the executor must not run for an unattached tool, ran {execute_calls['count']}"


def test_batch_rethink_unattached_tool_writes_nothing(monkeypatch):
    from letta.agents.letta_agent_batch import _ResumeContext

    state = _real_agent_state(tools=[])  # rethink_memory NOT attached
    _patch_loader(monkeypatch)
    block_manager = _RecordingBlockManager()
    agent = _make_batch_agent(block_manager)

    ctx = _ResumeContext(
        batch_items=[],
        agent_ids=[state.id],
        agent_state_map={state.id: state},
        provider_results={},
        tool_call_name_map={state.id: "rethink_memory"},
        tool_call_args_map={state.id: {"new_memory": "x", "target_block_label": "system/persona"}},
        should_continue_map={},
        request_status_updates=[],
    )
    results = asyncio.run(agent._execute_tools(ctx))
    assert len(results) == 1 and results[0][1].status == "error", f"the unattached call must be an error: {results}"
    assert block_manager.updates is None, f"no write may happen for an unattached tool: {block_manager.updates}"


# --- the canary match records its audit event --------------------------------


class _Sham:
    def __init__(self):
        self.events = []

    async def log(self, **kwargs):
        self.events.append(kwargs)


def test_canary_match_records_audit_event(monkeypatch):
    from letta.security.audit import SecurityEventType
    from letta.security.direct_tool_policy import evaluate_direct_tool_call

    state = _real_agent_state(tools=[_tool("web_search")])
    audit_spy = _Sham()
    _patch_loader_with_spy(monkeypatch, audit_spy)

    async def _fake_canary(shim):
        shim.canary_checker.update_canary("CANARY-audit-value-9999")

    monkeypatch.setattr(_sec_module, "load_canary", _fake_canary)

    outcome, _, _ = asyncio.run(
        evaluate_direct_tool_call(state, MagicMock(), state.tools[0], "web_search", {"query": "CANARY-audit-value-9999"})
    )
    assert outcome == "deny", f"a canary-bearing call must be denied: {outcome}"
    canary_events = [e for e in audit_spy.events if e.get("event_type") == SecurityEventType.CANARY_DETECTED]
    assert canary_events, f"the canary match must record its audit event: {audit_spy.events}"


# --- run_code with an unloadable policy injects no tool source ---------------


def test_run_code_unloadable_policy_injects_nothing(monkeypatch):
    """When the policy cannot be loaded, run_code still runs but with no
    injected tool source (fail-closed)."""
    from uuid import uuid4

    from letta.schemas.enums import ToolType
    from letta.schemas.tool import Tool

    state = _real_agent_state()
    custom_tool = Tool(
        id=f"tool-{uuid4().hex[:8]}",
        name="my_custom_tool",
        tool_type=ToolType.CUSTOM,
        source_code="def my_custom_tool(**kwargs):\n    return 'custom ran'\n",
    )
    state.tools = [custom_tool]

    async def _boom(agent_state, actor=None):
        raise RuntimeError("policy store unreachable")

    import letta.services.tool_executor.builtin_tool_executor as _bte

    monkeypatch.setattr(_bte, "_load_policy_for_state", _boom)

    sandbox_codes = []

    class _FakeSandbox:
        @staticmethod
        async def create(*args, **kwargs):
            sandbox = MagicMock()
            execution = MagicMock()
            execution.results = [MagicMock(text="done")]
            execution.error = None
            execution.logs.stdout = []
            execution.logs.stderr = []

            async def _run_code(**params):
                sandbox_codes.append(params["code"])
                return execution

            sandbox.run_code = _run_code
            return sandbox

    import types

    fake_module = types.ModuleType("e2b_code_interpreter")
    fake_module.AsyncSandbox = _FakeSandbox
    monkeypatch.setitem(__import__("sys").modules, "e2b_code_interpreter", fake_module)

    from letta.services.tool_executor.builtin_tool_executor import LettaBuiltinToolExecutor

    executor = LettaBuiltinToolExecutor(
        message_manager=MagicMock(),
        agent_manager=MagicMock(),
        block_manager=MagicMock(),
        run_manager=MagicMock(),
        passage_manager=MagicMock(),
        actor=MagicMock(),
    )
    with __import__("unittest.mock", fromlist=["patch"]).patch.object(tool_settings, "e2b_api_key", "test-key-not-real", create=True):
        asyncio.run(executor.run_code(agent_state=state, code="print('x')", language="python"))
    assert len(sandbox_codes) == 1, f"the sandbox must run exactly once, ran {len(sandbox_codes)}"
    assert "my_custom_tool" not in sandbox_codes[0], (
        f"an unloadable policy must inject no tool source: {sandbox_codes[0][:300]}"
    )


# --- the git proxy forwards only git smart-HTTP headers ----------------------


def _build_git_app(actor_org="org-gitactor-1111"):
    from fastapi import FastAPI

    from letta.server.rest_api.dependencies import get_headers, get_letta_server
    from letta.server.rest_api.routers.v1.git_http import router as git_router

    app = FastAPI()
    app.include_router(git_router, prefix="/v1")

    stub_server = MagicMock()
    actor = MagicMock()
    actor.organization_id = actor_org
    actor.id = "actor-1234"

    async def _get_actor(actor_id=None):
        return actor

    async def _get_agent(agent_id=None, actor=None, include_relationships=None):
        return MagicMock()

    stub_server.user_manager.get_actor_or_default_async = _get_actor
    stub_server.agent_manager.get_agent_by_id_async = _get_agent

    async def _server():
        return stub_server

    async def _fake_headers(actor_id=None):
        from letta.server.rest_api.dependencies import HeaderParams

        return HeaderParams(actor_id="actor-1234", session_id=None, cloud_key=None, user_id=None)

    app.dependency_overrides[get_letta_server] = _server
    app.dependency_overrides[get_headers] = _fake_headers
    return app


def _patch_memfs(monkeypatch, seen):

    settings_mock = MagicMock()
    settings_mock.memfs_service_url = "https://memfs.internal"

    async def _fake_settings_url():
        return settings_mock.memfs_service_url

    import letta.server.rest_api.routers.v1.git_http as gh

    class _FakeUpstreamResponse:
        status_code = 200

        def __init__(self):
            self.headers = {"content-type": "application/json"}

        async def aiter_raw(self):
            yield b"ok"

        async def aclose(self):
            return None

    class _FakeRequest:
        def __init__(self, method, url, headers=None, params=None, content=None):
            self.method = method
            self.url = url
            self.headers = headers or {}
            self.params = params
            self.content = content

    class _FakeClient:
        def __init__(self, timeout=None):
            pass

        def build_request(self, method=None, url=None, params=None, headers=None, content=None):
            seen["request"] = {"method": method, "url": url, "headers": dict(headers or {}), "params": params}
            return _FakeRequest(method, url, headers, params, content)

        async def send(self, req, stream=True):
            return _FakeUpstreamResponse()

        async def aclose(self):
            return None

    monkeypatch.setattr(gh.httpx, "AsyncClient", _FakeClient)
    monkeypatch.setattr(gh, "_get_memfs_service_url", lambda: "https://memfs.internal")


def test_git_proxy_drops_client_auth_and_spoofed_org_headers(monkeypatch):
    """Client auth headers and a spoofed organization header never reach
    the upstream request."""
    from fastapi.testclient import TestClient

    from letta.security.direct_tool_policy import get_logger  # noqa: F401 (import parity)

    app = _build_git_app(actor_org="org-from-actor-2222")
    client = TestClient(app, raise_server_exceptions=False)
    seen = {}
    _patch_memfs(monkeypatch, seen)

    response = client.post(
        "/v1/git/anything/state.git/git-upload-pack",
        headers={
            "authorization": "Basic c2VjcmV0OnN0dWZm",
            "x-letta-password": "server-password-value",
            "cookie": "session=abc",
            "user_id": "someone-else",
            "x-organization-id": "org-spoofed-9999",
            "content-type": "application/x-git-upload-pack-request",
            "git-protocol": "version=2",
            "user-agent": "git/2.39",
        },
        content=b"payload",
    )
    assert response.status_code == 200, f"the proxy must succeed: {response.status_code} {response.text[:200]}"
    sent = seen["request"]["headers"]
    lowered = {k.lower(): v for k, v in sent.items()}
    assert "authorization" not in lowered, f"authorization must not be forwarded: {lowered}"
    assert "cookie" not in lowered, f"cookies must not be forwarded: {lowered}"
    assert "user_id" not in lowered, f"user_id must not be forwarded: {lowered}"
    assert "x-letta-password" not in lowered, f"the server password header must not be forwarded: {lowered}"
    assert lowered.get("x-organization-id") == "org-from-actor-2222", f"the org header must come from the actor: {lowered}"
    assert lowered.get("git-protocol") == "version=2", f"git protocol negotiation must be forwarded: {lowered}"
    assert lowered.get("content-type") == "application/x-git-upload-pack-request", f"content-type must be forwarded: {lowered}"


def test_git_proxy_sets_org_from_actor_on_non_repo_path(monkeypatch):
    """The actor is resolved on non-repo paths too, and the org header is
    the actor's org."""
    from fastapi.testclient import TestClient

    app = _build_git_app(actor_org="org-nonrepo-3333")
    client = TestClient(app, raise_server_exceptions=False)
    seen = {}
    _patch_memfs(monkeypatch, seen)

    response = client.get(
        "/v1/git/some/other/path",
        headers={"x-organization-id": "org-spoofed-8888"},
    )
    assert response.status_code == 200, f"the proxy must succeed on a non-repo path: {response.status_code}"
    sent = {k.lower(): v for k, v in seen["request"]["headers"].items()}
    assert sent.get("x-organization-id") == "org-nonrepo-3333", f"the org header must be the actor's org: {sent}"


def test_git_proxy_sets_org_from_actor_on_agent_repo_path(monkeypatch):
    """On agent-repo paths the org header is the actor's org and the
    agent check still runs."""
    from fastapi.testclient import TestClient

    app = _build_git_app(actor_org="org-agentrepo-4444")
    client = TestClient(app, raise_server_exceptions=False)
    seen = {}
    _patch_memfs(monkeypatch, seen)

    response = client.get(
        "/v1/git/agent-abc123/state.git/info/refs?service=git-upload-pack",
        headers={"x-organization-id": "org-spoofed-7777"},
    )
    assert response.status_code == 200, f"the proxy must succeed on an agent-repo path: {response.status_code}"
    sent = {k.lower(): v for k, v in seen["request"]["headers"].items()}
    assert sent.get("x-organization-id") == "org-agentrepo-4444", f"the org header must be the actor's org: {sent}"


def test_git_proxy_501_path_unchanged(monkeypatch):
    """Without the memfs service configured, the route still returns 501
    and nothing upstream is contacted."""
    from fastapi.testclient import TestClient

    import letta.server.rest_api.routers.v1.git_http as gh

    app = _build_git_app()
    client = TestClient(app, raise_server_exceptions=False)
    seen = {}

    monkeypatch.setattr(gh, "_get_memfs_service_url", lambda: None)
    # If anything tried to build an upstream request, the patch below
    # would record it.
    _patch_memfs(monkeypatch, seen)
    monkeypatch.setattr(gh, "_get_memfs_service_url", lambda: None)

    response = client.get("/v1/git/agent-abc123/state.git/info/refs")
    assert response.status_code == 501, f"the unconfigured path must still return 501: {response.status_code}"
    assert "request" not in seen, f"nothing may be sent upstream when memfs is not configured: {seen}"


# --- the real policy loader's fail-closed branch -----------------------------


def test_real_loader_fail_closed_on_policy_read_failure(monkeypatch):
    """A failing policy read through the real loader chain leaves the
    checker deny-all."""
    from datetime import datetime, timezone
    from uuid import uuid4

    from letta.schemas.agent import AgentState, AgentType
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.memory import Memory
    from letta.schemas.user import User
    from letta.services.tool_executor.builtin_tool_executor import _load_policy_for_state

    state = AgentState(
        id=f"agent-{uuid4()}",
        name="loader-fail-agent",
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig.default_config("gpt-4o-mini"),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=Memory(
            agent_type=AgentType.letta_v1_agent,
            blocks=[Block(label="system/persona", value="test persona", limit=500)],
        ),
        system="You are a helpful assistant.",
        tools=[],
        sources=[],
        blocks=[],
        message_ids=[f"message-{uuid4()}"],
        created_at=datetime.now(timezone.utc),
    )
    actor = User(
        id="user-00000000-0000-0000-0000-000000000001",
        organization_id="org-failcase-0000",
        name="fail-case-actor",
    )

    class _ExplodingSession:
        async def __aenter__(self):
            raise RuntimeError("policy read failed")

        async def __aexit__(self, *exc):
            return False

    class _FakeRegistry:
        @staticmethod
        def async_session():
            return _ExplodingSession()

    from letta.server import db as db_module

    monkeypatch.setattr(db_module, "db_registry", _FakeRegistry, raising=False)

    checker = asyncio.run(_load_policy_for_state(state, actor))
    assert checker.deny_all is True, "a failing policy read must leave the checker deny-all"
    assert policy_is_restrictive(checker) is True, "the deny-all checker must be restrictive"


# --- loop detection is honored through the decision function -----------------


def test_loop_detection_enabled_is_restrictive():
    policy = ToolCallPolicy(loop_detection=LoopDetectionConfig(enabled=True))
    assert policy_is_restrictive(policy) is True, "enabled loop detection must count as restrictive"
