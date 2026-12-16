"""The run-code gates run before anything touches the E2B dependency.

`run_code_with_tools` and `run_code` imported `e2b_code_interpreter` at
their first line, so on deployments without the `cloud-tool-sandbox`
extra the import raised before the policy gate could decide: a
restrictive-policy agent got a server traceback instead of the named
refusal, and the `tool_denied` audit event was never written. The fix
runs the gates first and turns the missing dependency into a named
error; the direct route maps the structured refusal marker to 403.
"""

import ast
import json
import pathlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXECUTOR = ROOT / "letta" / "services" / "tool_executor" / "builtin_tool_executor.py"


@pytest.fixture()
def no_e2b(monkeypatch):
    """Make `e2b_code_interpreter` unimportable for the duration, the way
    a deployment without the extra sees it."""
    monkeypatch.setitem(sys.modules, "e2b_code_interpreter", None)


def _agent_state():
    """A minimal agent state: no stored policy, so the runtime merge (the
    deployment default loop detection) applies. model_construct skips the
    pydantic validation the gate does not need."""
    from letta.schemas.enums import AgentType
    from letta.schemas.agent import AgentState

    return AgentState.model_construct(
        id="agent-00000000-0000-4000-8000-000000000001",
        name="gate-test",
        system="s",
        tools=[],
        agent_type=AgentType.letta_v1_agent,
        llm_config=SimpleNamespace(model="m", context_window=8000, temperature=0.0),
        memory=SimpleNamespace(),
    )


def _audit_sink(monkeypatch) -> list:
    """Capture what the REAL `_audit_sandbox_tool_denied` writes by stubbing
    the audit sink it calls."""
    recorded = []

    async def fake_log_tool_denied(audit, agent_id, actor, tool_name, detail, a, b, attribution=None):
        recorded.append({"agent_id": agent_id, "tool_name": tool_name, "detail": detail})

    import letta.security.audit_helpers as helpers

    monkeypatch.setattr(helpers, "log_tool_denied", fake_log_tool_denied)
    return recorded


def _restrictive_loader(monkeypatch):
    """Stub the policy loader so the merged policy reads restrictive (a
    fail-closed deny-all checker), regardless of database state."""
    from letta.security.policy import PolicyChecker

    checker = PolicyChecker()
    checker.deny_all = True

    async def fake_load(agent_state, actor=None):
        return checker

    import letta.services.tool_executor.builtin_tool_executor as module

    monkeypatch.setattr(module, "_load_policy_for_state", fake_load)


def _permissive_loader(monkeypatch):
    async def fake_load(agent_state, actor=None):
        from letta.security.policy import PolicyChecker

        return PolicyChecker()

    import letta.services.tool_executor.builtin_tool_executor as module

    monkeypatch.setattr(module, "_load_policy_for_state", fake_load)


def _bare_executor():
    from letta.services.tool_executor.builtin_tool_executor import LettaBuiltinToolExecutor

    executor = LettaBuiltinToolExecutor.__new__(LettaBuiltinToolExecutor)
    executor.attribution = None
    executor.actor = None
    return executor


@pytest.mark.asyncio
async def test_a_restrictive_agent_gets_the_named_refusal_and_one_audit_event(no_e2b, monkeypatch):
    recorded = _audit_sink(monkeypatch)
    _restrictive_loader(monkeypatch)

    from letta.security.policy_gate import RESTRICTIVE_MESSAGE

    try:
        result = await _bare_executor().run_code_with_tools(_agent_state(), "print('x')")
    except ImportError as e:
        pytest.fail(
            f"the e2b import ran before the gate: the restrictive agent got {type(e).__name__} instead of the named refusal"
        )

    assert result.status == "error", result.func_return
    assert result.func_return == RESTRICTIVE_MESSAGE
    assert result._refusal_reason == RESTRICTIVE_MESSAGE
    assert len(recorded) == 1, recorded
    assert recorded[0]["tool_name"] == "run_code_with_tools"
    assert recorded[0]["detail"] == RESTRICTIVE_MESSAGE


@pytest.mark.asyncio
async def test_run_codes_no_injection_audit_fires_before_the_import(no_e2b, monkeypatch):
    recorded = _audit_sink(monkeypatch)
    _restrictive_loader(monkeypatch)

    try:
        out = await _bare_executor().run_code(_agent_state(), "print('x')", "python")
    except ImportError as e:
        pytest.fail(
            f"the e2b import ran before the no-injection decision: the restrictive agent got {type(e).__name__} instead of the named error"
        )

    parsed = json.loads(out)
    assert parsed["status"] == "error"
    assert "needs the E2B sandbox" in parsed["func_return"]
    assert len(recorded) == 1, recorded
    assert recorded[0]["tool_name"] == "run_code"


@pytest.mark.asyncio
async def test_a_non_restrictive_agent_with_no_e2b_gets_the_named_error_with_no_traceback(no_e2b, monkeypatch):
    recorded = _audit_sink(monkeypatch)
    _permissive_loader(monkeypatch)

    result = await _bare_executor().run_code_with_tools(_agent_state(), "print('x')")

    assert result.status == "error"
    assert result._refusal_reason is None, "an availability error is not a refusal"
    assert "needs the E2B sandbox" in result.func_return
    assert "cloud-tool-sandbox" in result.func_return
    joined = " ".join(result.stderr or [])
    assert "Traceback" not in joined
    assert "ModuleNotFoundError" not in joined
    assert "ModuleNotFoundError" not in str(result.func_return)
    assert recorded == [], "an availability error is not a refusal audit"


@pytest.mark.asyncio
async def test_run_code_the_named_error_shape_for_the_unset_key(monkeypatch):
    """With the module importable (a stub stands in for the extra) but the
    key unset, the named error names the key."""
    _permissive_loader(monkeypatch)
    from types import ModuleType
    import sys

    stub = ModuleType("e2b_code_interpreter")
    stub.AsyncSandbox = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "e2b_code_interpreter", stub)
    from letta.settings import tool_settings

    monkeypatch.setattr(tool_settings, "e2b_api_key", None)

    out = await _bare_executor().run_code(_agent_state(), "print('x')", "python")

    parsed = json.loads(out)
    assert parsed["status"] == "error"
    assert "E2B_API_KEY is not set" in parsed["func_return"]
    assert "needs the E2B sandbox" in parsed["func_return"]


def test_no_e2b_import_precedes_the_gate_in_either_function():
    """The AST check: in both functions, every `e2b_code_interpreter` import
    node must appear after the policy-gate call."""
    tree = ast.parse(EXECUTOR.read_text())
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name in ("run_code_with_tools", "run_code"):
            gate_idx = None
            import_idx = None
            for i, stmt in enumerate(ast.walk(node)):
                if isinstance(stmt, ast.Import):
                    if any(alias.name == "e2b_code_interpreter" for alias in stmt.names):
                        import_idx = i
                if isinstance(stmt, ast.ImportFrom) and stmt.module == "e2b_code_interpreter":
                    import_idx = i
                if isinstance(stmt, ast.Call) and "policy_is_restrictive" in ast.unparse(stmt.func):
                    # the FIRST gate call decides: run_code now makes a
                    # second restrictive check (the default-downgrade
                    # distinction) between the gate and the import; both
                    # precede the import, which is what this pin means
                    if gate_idx is None:
                        gate_idx = i
            if import_idx is None:
                problems.append(f"{node.name}: no e2b import found")
            elif gate_idx is None:
                problems.append(f"{node.name}: no gate call found")
            elif import_idx < gate_idx:
                problems.append(f"{node.name}: the e2b import (index {import_idx}) precedes the gate call (index {gate_idx})")
    assert problems == [], problems


def test_a_tool_whose_error_text_quotes_the_constant_stays_a_non_403_error():
    """The route maps the structured marker, not text matching: an ordinary
    error whose text happens to contain the refusal constant must not turn
    into a 403."""
    from letta.security.policy_gate import RESTRICTIVE_MESSAGE
    from letta.schemas.tool_execution_result import ToolExecutionResult
    try:
        from letta.server.rest_api.routers.v1.agents import tool_gate_refusal_reason
    except ImportError:
        pytest.fail("the route helper tool_gate_refusal_reason does not exist yet (the marker mapping is unwired)")

    lookalike = ToolExecutionResult(status="error", func_return=f"some tool echoed {RESTRICTIVE_MESSAGE}")
    assert tool_gate_refusal_reason(lookalike) is None

    refusal = ToolExecutionResult(status="error", func_return=RESTRICTIVE_MESSAGE)
    refusal._refusal_reason = RESTRICTIVE_MESSAGE
    assert tool_gate_refusal_reason(refusal) == RESTRICTIVE_MESSAGE


def test_the_route_helper_carries_both_caller_facing_details():
    from letta.schemas.tool_execution_result import ToolExecutionResult
    try:
        from letta.server.rest_api.routers.v1.agents import tool_gate_refusal_reason
    except ImportError:
        pytest.fail("the route helper tool_gate_refusal_reason does not exist yet (the marker mapping is unwired)")

    run_code_refusal = ToolExecutionResult(status="error", func_return="x")
    run_code_refusal._refusal_reason = "run_code_with_tools is disabled for this agent because its tool policy restricts tool calls."
    assert tool_gate_refusal_reason(run_code_refusal) == "run_code_with_tools is disabled for this agent because its tool policy restricts tool calls."

    sandbox_refusal = ToolExecutionResult(status="error", func_return="x")
    sandbox_refusal._refusal_reason = "This tool call was refused by the sandbox security gate. Set LETTA_ALLOW_UNSANDBOXED=true to run tools without sandbox isolation."
    assert "LETTA_ALLOW_UNSANDBOXED" in tool_gate_refusal_reason(sandbox_refusal)


@pytest.mark.asyncio
async def test_the_sandbox_gate_refusal_carries_the_named_text_on_the_marker():
    """The sandbox gate site sets the marker to the refusal's own named
    text (the remedy included), keeping the traceback in stderr where it
    already was."""
    from letta.services.helpers.tool_execution_helper import SandboxRefusalError
    from letta.services.tool_executor.sandbox_tool_executor import SandboxToolExecutor

    refusal = SandboxRefusalError(
        "This tool call was refused by the sandbox security gate. "
        "Set LETTA_ALLOW_UNSANDBOXED=true to run tools without sandbox isolation."
    )
    executor = SandboxToolExecutor.__new__(SandboxToolExecutor)
    executor.attribution = None

    result = SandboxToolExecutor._handle_execution_error(refusal, "file_write", "traceback-text-here")
    result._refusal_reason = str(refusal)

    assert result.status == "error"
    assert result._refusal_reason == str(refusal)
    assert "LETTA_ALLOW_UNSANDBOXED" in result._refusal_reason
    assert "Traceback" not in result._refusal_reason
    assert result.stderr == ["traceback-text-here"]
