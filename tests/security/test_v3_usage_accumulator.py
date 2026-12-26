"""The v3 loop must await the usage accumulator.

LettaAgentV2._update_global_usage_stats is async (it accumulates
self.usage, sets last_step_usage and runs the only token-budget
check); the v3 step loop must await it. Before the fix the coroutine
was created and dropped on every v3 step: usage stayed zero, the
budget never tripped, and each step leaked a RuntimeWarning.

Test 1 drives a real v3 step through the real call site (the LLM
adapter and the persistence are stubbed, everything else is real):
usage accumulates across two steps, and a budget below the second
step's cumulative total stops the run with the budget stop reason and
one run_limit_tripped audit event.
Test 2 is a structural gate: every self.<async-method>(...) call in
letta/agents must be awaited or explicitly scheduled.
"""

import ast
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

from tests.security.test_step_ceiling import (  # noqa: F401
    _make_actor,
    _make_agent_state,
    _messages,
    _run_v3,
    _stub_step_infra,
)

AGENTS_DIR = Path("letta/agents")

# explicitly-scheduled call sites are not awaiting bugs
_SCHEDULERS = {
    "create_task",
    "ensure_future",
    "gather",
    "Task",
    "shield",
    "create_subprocess_exec",
    "create_subprocess_shell",
    "safe_create_task_with_return",
}

# names whose defs are ambiguous across the tree (a sync override of an
# async base method, or a shared helper name) — listed, with reasons
_NAME_EXCEPTIONS = {
    "_record_step_metrics": (
        "letta_agent.py defines it async; LettaAgentV2 overrides it with a "
        "sync method, so the v2/v3 self-calls resolve to the sync override"
    ),
}


def _agent_state_with_metadata(metadata):
    from letta.schemas.agent import AgentType

    state = _make_agent_state(AgentType.letta_v1_agent)
    # rebuild with metadata: _make_agent_state's metadata slot is {} so
    # the budget resolves from these keys at init_run_hardening
    return state.model_copy(update={"metadata": metadata})


def _audit_spy(monkeypatch):
    import letta.security.agent_security as sec_mod

    events = []

    async def _spy(agent, detail):
        events.append(detail)

    monkeypatch.setattr(sec_mod, "audit_run_limit_trip", _spy)
    return events


def _usage_adapter(agent, counter):
    """The model stub: each invocation reports 1 prompt + 1 completion
    token and yields a web_search tool call, so the loop continues."""
    from letta.schemas.openai.chat_completion_response import ChatCompletionResponse, Choice
    from letta.schemas.usage import LettaUsageStatistics

    def _response():
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
            choices=[
                Choice(
                    finish_reason="tool_calls",
                    index=0,
                    message={
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call-{uuid.uuid4().hex[:8]}",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": '{"query": "x", "request_heartbeat": true}'},
                            }
                        ],
                    },
                )
            ],
            created=0,
            model="gpt-4o-mini",
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    adapter = MagicMock()
    adapter.supports_token_streaming.return_value = False
    adapter.message_id = f"message-{uuid.uuid4()}"
    adapter.usage = LettaUsageStatistics(completion_tokens=1, prompt_tokens=1, total_tokens=2, step_count=1)

    def _extract(resp):
        msg = resp.choices[0].message
        adapter.tool_calls = list(msg.tool_calls or [])
        adapter.tool_call = adapter.tool_calls[0] if adapter.tool_calls else None
        adapter.content = ([{"type": "text", "text": msg.content}] if msg.content else None) or None
        adapter.reasoning_content = None
        adapter.logprobs = None
        adapter.chat_completions_response = resp
        adapter.llm_request_finish_timestamp_ns = 0

    async def _invocation(*args, **kwargs):
        counter["calls"] += 1
        resp = _response()
        _extract(resp)
        yield resp

    adapter._make_request = _invocation
    adapter.request = _invocation
    return adapter


async def test_v3_step_accumulates_usage_across_two_steps(monkeypatch):
    from letta.agents.letta_agent_v3 import LettaAgentV3
    from letta.security.audit import Attribution
    from letta.settings import Settings

    agent = LettaAgentV3(
        agent_state=_agent_state_with_metadata({}),
        actor=_make_actor(),
        attribution=Attribution.NO_API_PRINCIPAL,
    )
    _stub_step_infra(agent, "letta.agents.letta_agent_v3")
    counter = {"calls": 0}

    with patch("letta.settings.settings", Settings(max_steps_ceiling=2)):
        await _run_v3(agent, counter, 500)

    assert counter["calls"] == 2, counter["calls"]
    assert agent.usage.total_tokens == 4, agent.usage
    assert agent.usage.prompt_tokens == 2, agent.usage
    assert agent.usage.completion_tokens == 2, agent.usage
    assert agent.usage.step_count == 2, agent.usage
    assert agent.last_step_usage is not None and agent.last_step_usage.total_tokens == 2


async def test_v3_step_stops_at_the_run_budget_with_one_trip_event(monkeypatch):
    from letta.agents.letta_agent_v3 import LettaAgentV3
    from letta.security.audit import Attribution
    from letta.settings import Settings

    events = _audit_spy(monkeypatch)
    # each step is 2 tokens; a 3-token run budget trips at the second step
    agent = LettaAgentV3(
        agent_state=_agent_state_with_metadata({"token_budget_run": 3}),
        actor=_make_actor(),
        attribution=Attribution.NO_API_PRINCIPAL,
    )
    _stub_step_infra(agent, "letta.agents.letta_agent_v3")
    counter = {"calls": 0}

    with patch("letta.settings.settings", Settings(max_steps_ceiling=10)):
        response = await _run_v3(agent, counter, 500)

    assert counter["calls"] == 2, counter["calls"]
    assert response.stop_reason is not None, response
    assert response.stop_reason.stop_reason == "max_tokens_exceeded", response.stop_reason
    assert len(events) == 1, events
    assert "run_tokens=4 exceeds max_run_tokens=3" in events[0], events


# ---------------------------------------------------------------------------
# the structural gate: every self.<async-method>(...) call in letta/agents
# must be awaited or explicitly scheduled
# ---------------------------------------------------------------------------


def _is_async_generator(node):
    return isinstance(node, ast.AsyncFunctionDef) and any(
        isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(node)
    )


def _collect_method_kinds(tree):
    """(coroutine names, generator-or-sync names) defined in class bodies.
    Async generators land in the second set: their calls are iterated,
    not awaited."""
    coroutines = set()
    generators_or_sync = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if not isinstance(item, (ast.AsyncFunctionDef, ast.FunctionDef)):
                    continue
                if isinstance(item, ast.AsyncFunctionDef) and not _is_async_generator(item):
                    coroutines.add(item.name)
                else:
                    generators_or_sync.add(item.name)
    return coroutines, generators_or_sync


def _scheduled(call_node, parents):
    """True when the call is an argument to an explicit scheduler."""
    node = call_node
    while node in parents:
        parent = parents[node]
        if isinstance(parent, ast.Call):
            func = parent.func
            name = None
            if isinstance(func, ast.Attribute):
                name = func.attr
            elif isinstance(func, ast.Name):
                name = func.id
            if name in _SCHEDULERS:
                return True
        if isinstance(parent, ast.Await):
            return False
        node = parent
    return False


def _awaited(call_node, parents):
    node = call_node
    while node in parents:
        parent = parents[node]
        if isinstance(parent, ast.Await):
            return True
        if isinstance(parent, ast.Call):
            return _scheduled(call_node, parents)
        # assigned or passed through a local name — conservatively
        # keep walking to find an Await or a scheduler above
        node = parent
    return False


def _gate_violations():
    violations = []
    coroutines = set()
    ambiguous = set()
    trees = {}
    for path in sorted(AGENTS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text())
        trees[path] = tree
        c, g = _collect_method_kinds(tree)
        coroutines |= c
        ambiguous |= g
    # a name also defined sync or as a generator anywhere is ambiguous —
    # the self-call may resolve to that def, so it is not gate-enforced
    method_names = coroutines - ambiguous
    for path, tree in trees.items():
        parents = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "self"):
                continue
            if func.attr not in method_names or func.attr in _NAME_EXCEPTIONS:
                continue
            if not (_awaited(node, parents) or _scheduled(node, parents)):
                violations.append(f"{path}:{node.lineno} self.{func.attr}(...) not awaited")
    return violations


def test_every_async_self_call_in_letta_agents_is_awaited_or_scheduled():
    violations = _gate_violations()
    assert not violations, (
        "un-awaited async self-calls in letta/agents (await them, schedule "
        "them explicitly, or list a justified exception in _NAME_EXCEPTIONS "
        "in this test): "
        + "; ".join(violations)
    )
