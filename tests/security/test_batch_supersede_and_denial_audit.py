"""The batch supersession tracking and the sandbox-path denial audit:
a later memory-write call to the same block supersedes the earlier one
(either arrival order), and the sandbox refusal/downgrade sites record
the same tool_denied audit type the interactive loop records. The batch
worker also carries the call's attribution into the tool manager, and
the batch run-limit trip stays audited."""

import asyncio
from unittest.mock import MagicMock

import pytest

from letta.agents.letta_agent_batch import ToolExecutionParams, execute_tool_wrapper
from letta.schemas.sandbox_config import SandboxConfig, SandboxType
from letta.schemas.user import User
from letta.security.policy import PolicyChecker, ToolCallPolicy

TOOL_SCHEMA = {
    "name": "web_search",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    "description": "searches the web",
}


def _params(state, attribution=None):
    return ToolExecutionParams(
        agent_id=state.id,
        agent_state=state,
        actor=User.model_construct(id="user-00000000", organization_id="org-b"),
        tool_call_name="web_search",
        tool_args={"query": "x"},
        sbx_config=None,
        sbx_env_vars=None,
        attribution=attribution,
    )


# --- the batch worker carries the attribution into the tool manager


def test_worker_passes_attribution_to_the_tool_manager(monkeypatch):
    from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

    seen = {}
    captured_attribution = object()

    def _fake_init(self, *args, **kwargs):
        seen["attribution"] = kwargs.get("attribution")
        return None

    async def _fake_execute(self, function_name, function_args, tool, actor=None, agent_step_span=None, **kwargs):
        from letta.schemas.tool_execution_result import ToolExecutionResult

        return ToolExecutionResult(status="success", func_return="ok")

    monkeypatch.setattr(ToolExecutionManager, "__init__", _fake_init)
    monkeypatch.setattr(ToolExecutionManager, "execute_tool_async", _fake_execute)

    import letta.security.agent_security as _sec_module
    from letta.security.policy import PolicyChecker, ToolCallPolicy

    async def _fake_load(shim):
        shim.policy_checker = PolicyChecker(ToolCallPolicy())
        shim.audit_logger = MagicMock()

    monkeypatch.setattr(_sec_module, "load_tool_call_policy", _fake_load)

    async def _validation_on(agent_state):
        return False

    monkeypatch.setattr(_sec_module, "content_validation_enabled", _validation_on)

    from tests.security.test_batch_tool_policy import _agent_state

    state = _agent_state()
    result = asyncio.run(execute_tool_wrapper(_params(state, attribution=captured_attribution)))
    assert result[1].status == "success"
    assert seen["attribution"] is captured_attribution, "the call's attribution must reach the tool manager"


def test_the_budget_decision_trips_only_when_the_spent_seconds_exceed_the_limit():
    from letta.agents.letta_agent_batch import batch_wall_clock_decision

    # no limit configured: the run continues whatever the metadata says
    assert batch_wall_clock_decision({"run_compute_seconds": 99999.0}, None) is None
    # a non-positive limit is the same as none
    assert batch_wall_clock_decision({"run_compute_seconds": 99999.0}, 0) is None
    # under the limit: the run continues
    assert batch_wall_clock_decision({"run_compute_seconds": 90.0}, 600) is None
    assert batch_wall_clock_decision({}, 600) is None
    # over the limit: the reason names the limit and the spent seconds
    reason = batch_wall_clock_decision({"run_compute_seconds": 901.5}, 600)
    assert reason is not None
    assert "600" in reason
    assert "901.5" in reason


def test_the_run_limit_trip_is_audited_and_fails_the_job():
    # source-level pin: the tripped budget records the audit event and
    # marks the job failed before the batch returns
    source = open("letta/agents/letta_agent_batch.py").read()
    assert "audit_run_limit_trip" in source, "the run-limit trip must be audited"
    assert 'run_limit_tripped' in source, "the trip reason must be recorded in the job metadata"
    assert source.index("audit_run_limit_trip") < source.index("run_limit_tripped")


# --- the sandbox refusal and downgrade record tool_denied


@pytest.fixture(autouse=True)
def _fake_e2b(monkeypatch):
    import sys
    import types

    module = types.ModuleType("e2b_code_interpreter")

    class _AsyncSandbox:
        pass

    module.AsyncSandbox = _AsyncSandbox
    monkeypatch.setitem(sys.modules, "e2b_code_interpreter", module)


@pytest.fixture()
def denial_spy(monkeypatch):
    import letta.security.audit_helpers as helpers

    events = []

    async def _spy(audit_logger, agent_id, actor, tool_name, reason, step_id, run_id, matched_rule=None, **kwargs):
        events.append(
            {
                "tool_name": tool_name,
                "reason": reason,
                "agent_id": agent_id,
            }
        )

    monkeypatch.setattr(helpers, "log_tool_denied", _spy)
    return events


def _restrictive_policy():
    from letta.security.policy import PolicyAction, PolicyCondition, PolicyOperator, PolicyRule

    return ToolCallPolicy(
        rules=[
            PolicyRule(
                name="restrict-code",
                condition=PolicyCondition(field="tool_name", operator=PolicyOperator.EQ, value="run_code"),
                action=PolicyAction.DENY,
            )
        ]
    )


def _load_restrictive(monkeypatch):
    import letta.services.tool_executor.builtin_tool_executor as bte

    checker = PolicyChecker(_restrictive_policy())

    async def _fake_load(agent_state, actor):
        return checker

    monkeypatch.setattr(bte, "_load_policy_for_state", _fake_load)


def test_run_code_with_tools_refusal_records_tool_denied(monkeypatch, denial_spy):
    from tests.security.test_batch_tool_policy import _agent_state

    _load_restrictive(monkeypatch)
    from letta.services.tool_executor.builtin_tool_executor import LettaBuiltinToolExecutor

    state = _agent_state()
    executor = LettaBuiltinToolExecutor.__new__(LettaBuiltinToolExecutor)
    executor.attribution = None

    result = asyncio.run(executor.run_code_with_tools(agent_state=state, code="print('x')"))
    assert result.status == "error"
    assert len(denial_spy) == 1, f"exactly one tool_denied event expected, got {denial_spy}"
    assert denial_spy[0]["tool_name"] == "run_code_with_tools"
    assert denial_spy[0]["reason"], "the event must carry the refusal reason"


def test_run_code_downgrade_records_tool_denied(monkeypatch, denial_spy):
    from tests.security.test_batch_tool_policy import _agent_state

    _load_restrictive(monkeypatch)
    from letta.services.tool_executor.builtin_tool_executor import LettaBuiltinToolExecutor

    state = _agent_state()
    executor = LettaBuiltinToolExecutor.__new__(LettaBuiltinToolExecutor)
    executor.attribution = None

    out = asyncio.run(executor.run_code(agent_state=state, code="print('x')", language="python"))
    # the downgrade lets the call continue (tool injection off); the next
    # checkpoint is the missing e2b dependency, so the observable end is
    # the NAMED error (never a raise, never a traceback) — the audit event
    # is what this test pins
    import json

    parsed = json.loads(out)
    assert parsed["status"] == "error"
    assert "E2B_API_KEY is not set" in parsed["func_return"]
    assert "needs the E2B sandbox" in parsed["func_return"]
    assert "Traceback" not in json.dumps(parsed)
    assert len(denial_spy) == 1, f"exactly one tool_denied event expected, got {denial_spy}"
    assert denial_spy[0]["tool_name"] == "run_code"
    assert denial_spy[0]["reason"], "the event must carry the downgrade reason"


# --- a later call to the same block supersedes the earlier one


class _Block:
    def __init__(self, label, value="v", limit=None, read_only=False):
        self.id = f"block-{label}"
        self.label = label
        self.value = value
        self.limit = limit
        self.read_only = read_only


class _Memory:
    def __init__(self, blocks):
        self._blocks = {b.label: b for b in blocks}

    def get_block(self, label):
        return self._blocks[label]


class _Param:
    def __init__(self, agent_id, state, tool_args):
        self.agent_id = agent_id
        self.agent_state = state
        self.actor = User.model_construct(id="user-00000000", organization_id="org-b")
        self.tool_call_name = "memory_replace"
        self.tool_args = tool_args
        self.sbx_config = None
        self.sbx_env_vars = None
        self.attribution = None


def _rethink_state(block):
    """A minimal state whose memory holds the GIVEN block and whose
    tools include memory_replace, with a policy that allows it.

    The state's block IS the given block: the pre-check reads the
    block from the DATABASE, so the block the test reasons about has to
    be the one the state holds - otherwise the lookup finds nothing and
    the guard is never reached.
    """
    from datetime import datetime, timezone
    from uuid import uuid4

    from letta.schemas.agent import AgentState, AgentType
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.memory import Memory
    from letta.schemas.tool import Tool

    state = AgentState(
        id=f"agent-{uuid4()}",
        name="supersede-agent",
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig.default_config("gpt-4o-mini"),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=Memory(
            agent_type=AgentType.letta_v1_agent,
            blocks=[block],
        ),
        system="You are a helpful assistant.",
        tools=[],
        sources=[],
        blocks=[],
        message_ids=[f"message-{uuid4()}"],
        created_at=datetime.now(timezone.utc),
    )
    state.tools = [
        Tool(
            id=f"tool-{uuid4()}",
            name="memory_replace",
            json_schema={
                "name": "memory_replace",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "new_memory": {"type": "string"},
                        "target_block_label": {"type": "string"},
                    },
                    "required": ["new_memory", "target_block_label"],
                },
                "description": "replaces memory",
            },
        )
    ]
    state.tool_rules = None
    state.metadata = {}
    # the rethink path reads the block from agent_state.memory by label
    import types

    state.__dict__["memory"] = types.SimpleNamespace(get_block=lambda label: block)
    return state


def _bulk_capture(monkeypatch):
    captured = {}

    class _StubBlockManager:
        async def bulk_update_block_values_async(self, updates, actor, *, entry_writers=None, refused=None):
            # the calls are accumulated: an entry that goes to the guard
            # on its own must not hide the owner's queued write
            #
            # and the OWNERSHIP GUARD is consulted, the way the real
            # bulk update consults it: a write whose writer is not the
            # owner is REFUSED. Without this the stub records every
            # write, so the guard is never reached and the case would
            # pass without the guard being consulted at all.
            #
            # The ACCEPTED writes are recorded and the REFUSED ones are
            # not - the real bulk update applies the accepted entries
            # and skips the refused ones.
            accepted = {}
            for block_id, value in updates.items():
                writer = (entry_writers or {}).get(block_id)
                writer_id = getattr(writer, "agent_id", None)
                # the OWNER's write is entitled to it: the guard is
                # consulted for the OTHER writer - which is the one
                # the case is about
                # the guard is consulted for the writers the case
                # names as non-owners (the capture carries the list);
                # the other cases own their blocks and are not about
                # the guard
                non_owners = captured.get("the_non_owners")
                if writer_id is not None and non_owners is not None and writer_id in non_owners:
                    import letta.security.block_owner_guard as guard_module

                    async def _consult(session, db_block, writer, tool_name=None):
                        return await guard_module.check_tool_write_allowed(
                            session, db_block, writer, tool_name=tool_name
                        )

                    try:
                        await _consult(None, block_id, writer)
                    except Exception as refusal:
                        # The REAL bulk update SKIPS a refused entry and
                        # returns normally - it does not raise. The stub
                        # does the same, and reports the refusal in the
                        # `refused` dict, so the case exercises the
                        # production shape: a refusal that is not an
                        # exception.
                        if refused is not None:
                            refused[block_id] = str(refusal)
                        continue
                accepted[block_id] = value
            if accepted:
                captured.setdefault("calls", []).append(dict(accepted))
                captured["updates"] = dict(accepted)

    _bulk_capture.manager = _StubBlockManager()
    # the OWNER: its write is entitled to the block, so the guard is
    # not consulted for it
    captured["the_non_owners"] = None

    # the policy loader and the canary step reach the database; the same
    # allow seam the existing batch-policy harness patches keeps them off
    import letta.security.agent_security as _sec_module
    from letta.security.policy import PolicyChecker, ToolCallPolicy

    async def _fake_load(shim):
        shim.policy_checker = PolicyChecker(ToolCallPolicy())
        shim.audit_logger = MagicMock()

    monkeypatch.setattr(_sec_module, "load_tool_call_policy", _fake_load)

    async def _validation_on(agent_state):
        return False

    monkeypatch.setattr(_sec_module, "content_validation_enabled", _validation_on)

    async def _no_canary(shim):
        return None

    monkeypatch.setattr(_sec_module, "load_or_create_canary", _no_canary, raising=False)
    return captured
    async def _validation_on(agent_state):
        return False

    monkeypatch.setattr(_sec_module, "content_validation_enabled", _validation_on)

    async def _no_canary(shim):
        return None

    monkeypatch.setattr(_sec_module, "load_or_create_canary", _no_canary, raising=False)
    return captured


def _run_bulk(monkeypatch, params):
    """Drive _bulk_rethink_memory_async on a bare instance."""
    from letta.agents.letta_agent_batch import LettaAgentBatch

    batch = LettaAgentBatch.__new__(LettaAgentBatch)
    batch.actor = User.model_construct(id="user-00000000", organization_id="org-b")
    batch.block_manager = _bulk_capture.manager
    return asyncio.run(batch._bulk_rethink_memory_async(params))


def _the_pre_check_answers_yes(monkeypatch):
    """The pre-check answers YES for every writer.

    The pre-check reads the database; without one it cannot decide, and
    an unknown neither supersedes nor replaces the owner's queued
    write. So the tests that are about the SUPERSEDE need the
    pre-check to answer.
    """
    from letta.agents.letta_agent_batch import LettaAgentBatch

    async def _yes(self, target_block, agent_id):
        return True

    monkeypatch.setattr(LettaAgentBatch, "_batch_writer_may_write", _yes)


def test_the_later_call_supersedes_and_the_earlier_names_it(monkeypatch):
    from letta.schemas.block import Block
    from letta.schemas.user import User

    def _the_actor():
        return User(
            id="user-00000000-0000-4000-8000-000000000001",
            name="a user",
            organization_id="org-b",
        )

    block = Block(label="system/persona", value="v", limit=500)
    state = _rethink_state(block)
    captured = _bulk_capture(monkeypatch)
    _the_pre_check_answers_yes(monkeypatch)

    params = [
        _Param("agent-aaaa", state, {"new_memory": "first value", "target_block_label": "shared"}),
        _Param("agent-bbbb", state, {"new_memory": "second value", "target_block_label": "shared"}),
    ]
    results = _run_bulk(monkeypatch, params)
    by_agent = {agent_id: res for agent_id, res in results}
    assert by_agent["agent-bbbb"].status == "success", "the later call wins"
    assert by_agent["agent-aaaa"].status == "error", "the earlier call is refused"
    assert "agent-bbbb" in str(by_agent["agent-aaaa"].func_return), (
        f"the refusal must name the superseding call: {by_agent['agent-aaaa'].func_return}"
    )
    assert captured["updates"] == {block.id: "second value"}, "the last call's value is the one applied"


def test_an_unknown_pre_check_leaves_the_owners_queued_write_alone(monkeypatch):
    """An UNKNOWN pre-check does not overwrite the owner's queued write.

    The pre-check could not decide (it raised), so it answered None.
    The owner's queued update must survive: overwriting it with this
    caller's value would replace the owner's write, and then the bulk
    guard would refuse this caller's write - the owner's write would be
    lost and this caller would see "success".

    So the owner's value is the one applied, and this caller's entry
    goes to the bulk guard on its own.
    """
    from letta.schemas.block import Block

    block = Block(label="system/persona", value="v", limit=500)
    state = _rethink_state(block)
    captured = _bulk_capture(monkeypatch)

    OWNER = "agent-aaaa"
    OTHER = "agent-bbbb"
    captured["the_non_owners"] = {OTHER}

    # The non-owner's pre-check COULD NOT DECIDE, and the owner's
    # answers normally.
    #
    # The unknown is produced at the GUARD, not by replacing the
    # pre-check: the guard raises for the non-owner, and the pre-check
    # turns an unexpected failure into the unknown. So the test runs on
    # every tree - a tree without the pre-check at all would fail on
    # the missing attribute, which proves nothing about the behaviour.
    import letta.security.block_owner_guard as guard_module

    _real_guard = guard_module.check_tool_write_allowed

    # the block is PERSISTED: the guard reads the block it is about to
    # write from the DATABASE, so without a row the lookup finds
    # nothing and the guard is never reached - the case would pass
    # without the guard ever being consulted.
    from letta.orm.block import Block as BlockModel

    async def _persist(registry):
        async with registry.async_session() as session:
            session.add(
                BlockModel(
                    id=block.id,
                    label=block.label,
                    value=block.value,
                    limit=block.limit,
                    organization_id="org-b",
                    created_by_id="user-00000000",
                    # the OWNER owns the block: the owner's write is
                    # the one that must be entitled to it
                    owner_agent_id=OWNER,
                    description=None,
                    metadata_={},
                    project_id=None,
                    template_id=None,
                    base_template_id=None,
                    deployment_id=None,
                    read_only=False,
                    is_template=False,
                    hidden=False,
                    preserve_on_migration=False,
                    version=0,
                    tags=[],
                )
            )
            await session.commit()

    async def _guard(session, db_block, writer, tool_name=None):
        if getattr(writer, "agent_id", None) == OWNER:
            return await _real_guard(session, db_block, writer, tool_name=tool_name)
        # the non-owner's pre-check cannot decide: the guard raises
        # something that is not a refusal
        raise RuntimeError("the ownership check could not decide")

    monkeypatch.setattr(guard_module, "check_tool_write_allowed", _guard)

    params = [
        _Param(OWNER, state, {"new_memory": "the owner's value", "target_block_label": "shared"}),
        _Param(OTHER, state, {"new_memory": "the other call's value", "target_block_label": "shared"}),
    ]

    # the rig: a FILE-backed database, with the registry patched where
    # the modules bind it (the same pattern the owner test uses)
    import tempfile
    import unittest.mock

    from sqlalchemy.ext.asyncio import create_async_engine

    from tests.security.test_audit_attribution import _FakeRegistry

    _db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    _db.close()
    engine = create_async_engine(f"sqlite+aiosqlite:///{_db.name}", connect_args={"check_same_thread": False})

    async def _create():
        from letta.orm.base import Base

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_create())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    patches = [
        unittest.mock.patch("letta.server.db.db_registry", fake),
        unittest.mock.patch("letta.services.agent_manager.db_registry", fake),
        unittest.mock.patch("letta.services.user_manager.db_registry", fake),
        unittest.mock.patch("letta.services.block_manager.db_registry", fake),
        unittest.mock.patch("letta.services.block_manager_git.db_registry", fake),
        unittest.mock.patch("letta.security.agent_security.db_registry", fake, create=True),
        unittest.mock.patch("letta.services.run_manager.db_registry", fake, create=True),
        unittest.mock.patch("letta.services.message_manager.db_registry", fake, create=True),
        unittest.mock.patch("letta.services.passage_manager.db_registry", fake, create=True),
    ]
    for c in patches:
        c.start()
    try:
        asyncio.run(_persist(fake))
        results = _run_bulk(monkeypatch, params)
    finally:
        for c in patches:
            c.stop()
        _FakeRegistry._current = None
        asyncio.run(engine.dispose())

    # the owner's value is the one that was written: the owner's entry
    # goes to the bulk update, and the unknown entry goes to the guard
    # on its own - the guard re-checks the ownership, and the owner's
    # write is not replaced by it
    owner_writes = [call for call in captured["calls"] if call.get(block.id) == "the owner's value"]
    assert owner_writes, (
        f"the owner's queued write never reached the bulk update: {captured['calls']}"
    )
    # the owner's update carried the owner's value ALONE: the other
    # caller's value never went out with it
    assert len(owner_writes) == 1, (
        f"the owner's value went out more than once: {captured['calls']}"
    )
    assert all(call.get(block.id) != "the other call's value" for call in owner_writes), (
        f"the owner's update carried the other call's value: {captured['calls']}"
    )

    # and THIS caller's write was REFUSED: it went to the guard on its
    # own, the guard raised (it could not decide), and the guard's
    # refusal - not a success - is what this caller's entry reports.
    by_agent = {agent_id: res for agent_id, res in results}
    assert by_agent[OTHER].status == "error", (
        f"the other caller's write was not refused: {by_agent[OTHER]}"
    )
    assert "success" != by_agent[OTHER].status, "the other caller's write reported success"
    # and the other caller's value never reached the bulk update at
    # all
    other_writes = [call for call in captured["calls"] if call.get(block.id) == "the other call's value"]
    assert not other_writes, (
        f"the other caller's value was written: {captured['calls']}"
    )


def test_the_reverse_order_supersedes_the_same_way(monkeypatch):
    _the_pre_check_answers_yes(monkeypatch)
    from letta.schemas.block import Block

    block = Block(label="system/persona", value="v", limit=500)
    state = _rethink_state(block)
    captured = _bulk_capture(monkeypatch)

    params = [
        _Param("agent-bbbb", state, {"new_memory": "second value", "target_block_label": "shared"}),
        _Param("agent-aaaa", state, {"new_memory": "first value", "target_block_label": "shared"}),
    ]
    results = _run_bulk(monkeypatch, params)
    by_agent = {agent_id: res for agent_id, res in results}
    assert by_agent["agent-aaaa"].status == "success", "the later call wins regardless of identity"
    assert by_agent["agent-bbbb"].status == "error"
    assert "agent-aaaa" in str(by_agent["agent-bbbb"].func_return), (
        f"the refusal must name the superseding call: {by_agent['agent-bbbb'].func_return}"
    )
    assert captured["updates"] == {block.id: "first value"}


# --- the sandbox executor's refusal/downgrade wiring: each named site
# --- records tool_denied through the single wiring point


def _sandbox_tool(monkeypatch, metadata=None):
    """A custom tool executed through the sandbox executor, with the
    credentials service off the network."""
    from uuid import uuid4

    from letta.schemas.tool import Tool, ToolType

    tool = Tool(
        id=f"tool-{uuid4()}",
        name="run_report",
        tool_type=ToolType.CUSTOM,
        json_schema={
            "name": "run_report",
            "parameters": {"type": "object", "properties": {}, "required": []},
            "description": "runs a report",
        },
        metadata_=metadata if metadata is not None else {},
    )

    from letta.services.sandbox_credentials_service import SandboxCredentialsService

    async def _no_credentials(self, actor, tool_name, agent_id=None):
        return {}

    monkeypatch.setattr(SandboxCredentialsService, "fetch_credentials", _no_credentials)
    return tool


def _sandbox_executor(monkeypatch):
    from letta.security.audit import Attribution
    from letta.services.tool_executor.sandbox_tool_executor import SandboxToolExecutor

    return SandboxToolExecutor(
        message_manager=MagicMock(),
        agent_manager=MagicMock(),
        block_manager=MagicMock(),
        run_manager=MagicMock(),
        passage_manager=MagicMock(),
        actor=User.model_construct(id="user-00000000", organization_id="org-b"),
        attribution=Attribution.NO_API_PRINCIPAL,
    )


def _landlock_type(monkeypatch):
    # sandbox_type is a read-only property resolved from the credentials:
    # no e2b key, no modal, landlock available
    from letta.settings import tool_settings

    monkeypatch.setattr(tool_settings, "e2b_api_key", None)
    monkeypatch.setattr(tool_settings, "modal_token_id", None)
    monkeypatch.setattr(tool_settings, "modal_token_secret", None)
    monkeypatch.setattr(type(tool_settings), "landlock_available", property(lambda self: True))


def test_the_landlock_uid_refusal_records_tool_denied(monkeypatch, denial_spy):

    import letta.services.tool_sandbox.landlock_sandbox as landlock

    _landlock_type(monkeypatch)

    from letta.services.helpers.tool_execution_helper import SandboxRefusalError

    def _identity_refused():
        raise SandboxRefusalError(
            "Sandbox uid unavailable: the 'letta' user does not exist in this "
            "environment. Sandboxed tool execution requires the separate sandbox "
            "uid refusing to run tools as the server uid."
        )

    monkeypatch.setattr(landlock, "decide_server_identity", _identity_refused)

    executor = _sandbox_executor(monkeypatch)
    result = asyncio.run(
        executor.execute(
            "run_report",
            {},
            _sandbox_tool(monkeypatch),
            User.model_construct(id="user-00000000", organization_id="org-b"),
            sandbox_config=SandboxConfig(type=SandboxType.LANDLOCK, config={}),
        )
    )
    assert result.status == "error"
    # the caller keeps the named refusal (its remedy); the audit reason is
    # the fixed string
    assert "letta' user does not exist" in str(result.func_return), result.func_return
    assert len(denial_spy) == 1, f"exactly one tool_denied event expected, got {denial_spy}"
    assert denial_spy[0]["tool_name"] == "run_report"
    assert denial_spy[0]["reason"] == "This tool call was refused by the sandbox security gate."


def test_the_local_fail_closed_refusal_records_tool_denied(monkeypatch, denial_spy):
    from letta.settings import tool_settings


    monkeypatch.setattr(tool_settings, "e2b_api_key", None)
    monkeypatch.setattr(tool_settings, "modal_token_id", None)
    monkeypatch.setattr(tool_settings, "modal_token_secret", None)
    monkeypatch.setattr(type(tool_settings), "landlock_available", property(lambda self: False))
    monkeypatch.setenv("LETTA_ALLOW_UNSANDBOXED", "")

    def _light_init(self, tool_name, args, user, tool_id=None, agent_id=None, project_id=None, tool_object=None, sandbox_config=None, sandbox_env_vars=None, **kwargs):
        self.tool_name = tool_name
        self.provided_sandbox_config = sandbox_config
        self.user = user

    from letta.services.tool_sandbox import local_sandbox as local_mod

    monkeypatch.setattr(local_mod.AsyncToolSandboxLocal, "__init__", _light_init)

    executor = _sandbox_executor(monkeypatch)
    result = asyncio.run(
        executor.execute(
            "run_report",
            {},
            _sandbox_tool(monkeypatch),
            User.model_construct(id="user-00000000", organization_id="org-b"),
            None,
        )
    )
    assert result.status == "error"
    assert "LETTA_ALLOW_UNSANDBOXED" in str(result.func_return), result.func_return
    assert len(denial_spy) == 1, f"exactly one tool_denied event expected, got {denial_spy}"
    assert denial_spy[0]["tool_name"] == "run_report"
    assert denial_spy[0]["reason"] == "This tool call was refused by the sandbox security gate."


def test_the_tool_venv_refusal_records_tool_denied(monkeypatch, denial_spy):
    from letta.schemas.sandbox_config import SandboxConfig
    from letta.settings import tool_settings

    # the local path with the opt-in: the real run() then reaches the
    # real refuse_tool_venv call on the config
    monkeypatch.setattr(tool_settings, "e2b_api_key", None)
    monkeypatch.setattr(tool_settings, "modal_token_id", None)
    monkeypatch.setattr(tool_settings, "modal_token_secret", None)
    monkeypatch.setattr(type(tool_settings), "landlock_available", property(lambda self: False))
    monkeypatch.setenv("LETTA_ALLOW_UNSANDBOXED", "true")

    def _light_init(self, tool_name, args, user, tool_id=None, agent_id=None, project_id=None, tool_object=None, sandbox_config=None, sandbox_env_vars=None, **kwargs):
        self.tool_name = tool_name
        self.provided_sandbox_config = sandbox_config
        self.user = user

    from letta.services.tool_sandbox import local_sandbox as local_mod

    monkeypatch.setattr(local_mod.AsyncToolSandboxLocal, "__init__", _light_init)

    executor = _sandbox_executor(monkeypatch)
    result = asyncio.run(
        executor.execute(
            "run_report",
            {},
            _sandbox_tool(monkeypatch),
            User.model_construct(id="user-00000000", organization_id="org-b"),
            None,
            SandboxConfig(type="local", config={"use_venv": True}),
        )
    )
    assert result.status == "error", f"expected an error result: {result!r}"
    assert "use_venv is disabled" in str(result.func_return), result.func_return
    assert len(denial_spy) == 1, f"exactly one tool_denied event expected, got {denial_spy}"
    assert denial_spy[0]["tool_name"] == "run_report"
    assert denial_spy[0]["reason"] == "This tool call was refused by the sandbox security gate."


def test_the_missing_network_grant_downgrade_records_tool_denied(monkeypatch, denial_spy):
    from letta.services.tool_sandbox import landlock_sandbox as landlock

    _landlock_type(monkeypatch)

    constructed = {}

    class _StubSandbox:
        def __init__(self, *args, sandbox_config=None, **kwargs):
            if sandbox_config is None:
                constructed["allow_tcp_connect"] = None
            elif isinstance(sandbox_config, dict):
                constructed["allow_tcp_connect"] = sandbox_config.get("allow_tcp_connect")
            else:
                constructed["allow_tcp_connect"] = sandbox_config.config.get("allow_tcp_connect")

        async def run(self, agent_state=None):
            from letta.schemas.tool_execution_result import ToolExecutionResult

            return ToolExecutionResult(status="success", func_return="ok", stdout=[], stderr=[])

    monkeypatch.setattr(landlock, "AsyncToolSandboxLandlock", _StubSandbox)

    from letta.orm.app_security_managers import ToolNetworkGrantManager

    async def _no_grant(self, tool):
        return False

    monkeypatch.setattr(ToolNetworkGrantManager, "has_valid_grant", _no_grant)

    executor = _sandbox_executor(monkeypatch)
    result = asyncio.run(
        executor.execute(
            "run_report",
            {},
            _sandbox_tool(monkeypatch, metadata={"requires_network": True}),
            User.model_construct(id="user-00000000", organization_id="org-b"),
            sandbox_config=SandboxConfig(type=SandboxType.LANDLOCK, config={}),
        )
    )
    assert result.status == "success", "the downgrade lets the call run"
    assert constructed["allow_tcp_connect"] is not True, "networking stays blocked without a grant"
    assert len(denial_spy) == 1, f"exactly one tool_denied event expected, got {denial_spy}"
    assert denial_spy[0]["tool_name"] == "run_report"
    assert "network grant" in denial_spy[0]["reason"]


# --- the batch item through the resume path: allowed, denied,
# --- budget-limited (the real manager; only the executor is stubbed)


def _allow_loader(monkeypatch):
    import letta.security.agent_security as _sec_module
    from letta.security.policy import PolicyChecker, ToolCallPolicy

    async def _fake_load(shim):
        shim.policy_checker = PolicyChecker(ToolCallPolicy())
        shim.audit_logger = MagicMock()

    monkeypatch.setattr(_sec_module, "load_tool_call_policy", _fake_load)

    async def _validation_on(agent_state):
        return False

    monkeypatch.setattr(_sec_module, "content_validation_enabled", _validation_on)

    async def _no_canary(shim):
        return None

    monkeypatch.setattr(_sec_module, "load_or_create_canary", _no_canary, raising=False)


def _stub_executor(monkeypatch):
    from letta.schemas.tool_execution_result import ToolExecutionResult
    from letta.services.tool_executor import tool_execution_manager as tem
    from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

    calls = []

    class _StubExecutor:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        async def execute(self, function_name, function_args, tool, actor, agent_state, sandbox_config, sandbox_env_vars):
            return ToolExecutionResult(status="success", func_return="ok")

    monkeypatch.setattr(tem.ToolExecutorFactory, "get_executor", lambda tool_type, **kwargs: _StubExecutor(**kwargs))

    def _light_init(self, *args, **kwargs):
        self.message_manager = MagicMock()
        self.agent_manager = MagicMock()
        self.block_manager = MagicMock()
        self.run_manager = MagicMock()
        self.passage_manager = MagicMock()
        self.agent_state = kwargs.get("agent_state")
        self.attribution = kwargs.get("attribution")
        self.actor = kwargs.get("actor")
        self.sandbox_config = kwargs.get("sandbox_config")
        self.sandbox_env_vars = kwargs.get("sandbox_env_vars")

    monkeypatch.setattr(ToolExecutionManager, "__init__", _light_init)
    return calls


def test_batch_item_allowed_runs_the_executor_once(monkeypatch):
    from tests.security.test_batch_tool_policy import _agent_state

    _allow_loader(monkeypatch)
    calls = _stub_executor(monkeypatch)
    from letta.security.audit import Attribution

    state = _agent_state()
    result = asyncio.run(execute_tool_wrapper(_params(state, attribution=Attribution.NO_API_PRINCIPAL)))
    assert result[1].status == "success", f"allowed: {result[1]!r}"
    assert len(calls) == 1, f"the executor runs exactly once, got {len(calls)}"


def test_batch_item_denied_refuses_records_and_never_executes(monkeypatch, denial_spy):
    import letta.security.agent_security as _sec_module
    from letta.security.audit import Attribution
    from letta.security.policy import PolicyAction, PolicyChecker, PolicyCondition, PolicyOperator, PolicyRule, ToolCallPolicy
    from tests.security.test_batch_tool_policy import _agent_state

    async def _deny_load(shim):
        shim.policy_checker = PolicyChecker(
            ToolCallPolicy(
                rules=[
                    PolicyRule(
                        name="block-search",
                        condition=PolicyCondition(field="tool_name", operator=PolicyOperator.EQ, value="web_search"),
                        action=PolicyAction.DENY,
                    )
                ]
            )
        )
        shim.audit_logger = MagicMock()

    monkeypatch.setattr(_sec_module, "load_tool_call_policy", _deny_load)

    async def _validation_on(agent_state):
        return False

    monkeypatch.setattr(_sec_module, "content_validation_enabled", _validation_on)

    async def _no_canary(shim):
        return None

    monkeypatch.setattr(_sec_module, "load_or_create_canary", _no_canary, raising=False)

    calls = _stub_executor(monkeypatch)
    marker_attribution = Attribution.NO_API_PRINCIPAL
    state = _agent_state()
    result = asyncio.run(execute_tool_wrapper(_params(state, attribution=marker_attribution)))
    assert result[1].status == "error"
    assert calls == [], "the executor must not run on a denial"
    assert len(denial_spy) == 1, f"exactly one tool_denied event expected, got {denial_spy}"
    assert denial_spy[0]["tool_name"] == "web_search"


def test_batch_resume_with_an_exhausted_budget_fails_the_job_without_executing(monkeypatch):

    from letta.agents.letta_agent_batch import LettaAgentBatch
    from letta.schemas.enums import JobStatus
    from letta.settings import settings

    updates = []

    class _StubJob:
        def __init__(self):
            self.id = "job-batch-1"
            self.metadata = {"run_compute_seconds": 901.5}

    from datetime import datetime, timezone


    class _StubLLMBatchJob:
        letta_batch_job_id = "lbj-1"
        id = "llmbatch-1"
        status = JobStatus.created
        created_at = datetime.now(timezone.utc)

    class _StubJobManager:
        async def get_job_by_id_async(self, job_id, actor):
            return _StubJob()

        async def update_job_by_id_async(self, job_id, job_update, actor):
            updates.append(job_update)

    class _StubBatchManager:
        async def get_llm_batch_job_by_id_async(self, llm_batch_id, actor):
            return _StubLLMBatchJob()

    batch = LettaAgentBatch.__new__(LettaAgentBatch)
    batch.actor = User.model_construct(id="user-00000000", organization_id="org-b")
    batch.logger = MagicMock()
    batch.job_manager = _StubJobManager()
    batch.batch_manager = _StubBatchManager()

    monkeypatch.setattr(settings, "run_wall_clock_seconds", 600)

    audits = []

    import letta.security.agent_security as _sec

    async def _trip_spy(agent, detail):
        audits.append(detail)

    monkeypatch.setattr(_sec, "audit_run_limit_trip", _trip_spy)

    async def _must_not_run(*args, **kwargs):
        raise AssertionError("the resume must not proceed past a tripped budget")

    monkeypatch.setattr(LettaAgentBatch, "_resume_step_after_request_checked", _must_not_run)

    response = asyncio.run(batch.resume_step_after_request(letta_batch_id="job-batch-1", llm_batch_id="llmbatch-1"))
    assert response.agent_count == 0
    assert audits, "the trip must be audited"
    assert len(updates) == 1, f"the job is failed once, got {updates}"
    assert updates[0].status == JobStatus.failed
    assert updates[0].metadata.get("run_limit_tripped"), f"the trip reason must be recorded: {updates[0].metadata}"


def test_a_refused_write_is_reported_by_the_real_bulk_update():
    """The REAL bulk update reports the refusal, and the batch entry
    follows it.

    The stub in the other cases re-implements the bulk update. The
    real one SKIPS a refused entry and returns normally - it does not
    raise - so a caller whose write was refused could not tell it
    from one that was applied, and the batch entry reported
    "success".

    The test drives the REAL bulk_update_block_values_async (the real
    guard, the real session, the real transaction) and the real batch
    path on top of it: the refusal is reported, and the entry says
    "error".
    """
    import asyncio
    import tempfile
    import unittest.mock

    from sqlalchemy.ext.asyncio import create_async_engine

    import letta.security.block_owner_guard as guard_module
    from letta.orm.base import Base
    from letta.orm.block import Block as BlockModel
    from letta.schemas.block import Block
    from letta.schemas.user import User
    from letta.security.block_writer import AgentToolWriter
    from letta.services.block_manager import BlockManager
    from tests.security.test_audit_attribution import _FakeRegistry

    def _the_actor():
        return User(
            id="user-00000000-0000-4000-8000-000000000001",
            name="a user",
            organization_id="org-b",
        )

    # the guard REFUSES: the writer is not the owner
    async def _refusing_guard(session, db_block, writer, tool_name=None):
        raise ValueError("the writer does not own the block")

    _db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    _db.close()
    engine = create_async_engine(f"sqlite+aiosqlite:///{_db.name}", connect_args={"check_same_thread": False})

    async def _create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_create())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake

    block = Block(label="system/persona", value="v", limit=500)

    async def _persist():
        async with fake.async_session() as session:
            session.add(
                BlockModel(
                    id=block.id,
                    label=block.label,
                    value=block.value,
                    limit=block.limit,
                    organization_id="org-b",
                    created_by_id="user-00000000",
                    description=None,
                    metadata_={},
                    project_id=None,
                    template_id=None,
                    base_template_id=None,
                    deployment_id=None,
                    read_only=False,
                    is_template=False,
                    hidden=False,
                    preserve_on_migration=False,
                    version=0,
                    owner_agent_id="agent-the-owner",
                    tags=[],
                )
            )
            await session.commit()

    asyncio.run(_persist())

    refused = {}
    manager = BlockManager.__new__(BlockManager)

    patches = [
        unittest.mock.patch("letta.server.db.db_registry", fake),
        unittest.mock.patch("letta.services.block_manager.db_registry", fake),
        unittest.mock.patch.object(guard_module, "check_tool_write_allowed", _refusing_guard),
    ]
    for a_patch in patches:
        a_patch.start()
    try:
        asyncio.run(
            manager.bulk_update_block_values_async(
                updates={block.id: "the other call's value"},
                actor=_the_actor(),
                entry_writers={block.id: AgentToolWriter(agent_id="agent-not-the-owner")},
                refused=refused,
            )
        )
    finally:
        for a_patch in patches:
            a_patch.stop()

    assert block.id in refused, f"the real bulk update did not report the refusal: {refused}"
    assert refused[block.id], "the refusal carried no reason"

    # and the block was NOT written
    async def _the_value():
        async with fake.async_session() as session:
            from letta.orm.block import Block as B

            found = await session.get(B, block.id)
            return found.value if found else None

    assert asyncio.run(_the_value()) == "v", "the refused write was applied anyway"


def test_a_block_that_is_not_there_is_reported_as_not_written():
    """A block the bulk update cannot find is REPORTED, not silently
    skipped.

    The write was skipped and only LOGGED, so the caller reported
    success for a write that never happened.

    The case drives the REAL bulk_update_block_values_async (the real
    session, the real transaction) with a block id that is not in the
    database.
    """
    import asyncio
    import tempfile

    from sqlalchemy.ext.asyncio import create_async_engine

    from letta.orm.base import Base
    from letta.orm.block import Block as BlockModel
    from letta.schemas.user import User
    from letta.security.block_writer import AgentToolWriter
    from letta.services.block_manager import BlockManager
    from tests.security.test_audit_attribution import _FakeRegistry

    def _the_actor():
        return User(
            id="user-00000000-0000-4000-8000-000000000001",
            name="a user",
            organization_id="org-b",
        )

    _db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    _db.close()
    engine = create_async_engine(f"sqlite+aiosqlite:///{_db.name}", connect_args={"check_same_thread": False})

    async def _create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_create())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake

    manager = BlockManager.__new__(BlockManager)

    import unittest.mock

    patches = [
        unittest.mock.patch("letta.server.db.db_registry", fake),
        unittest.mock.patch("letta.services.block_manager.db_registry", fake),
    ]
    for a_patch in patches:
        a_patch.start()

    async def _run():
        # the block id is NOT in the database
        refused: dict = {}
        await manager.bulk_update_block_values_async(
            updates={"block-00000000-0000-4000-8000-0000000000ff": "the new value"},
            actor=_the_actor(),
            entry_writers={"block-00000000-0000-4000-8000-0000000000ff": AgentToolWriter(agent_id="agent-00000000-0000-4000-8000-000000000001")},
            refused=refused,
        )

        assert "block-00000000-0000-4000-8000-0000000000ff" in refused, f"the missing block was not reported: {refused}"
        assert "not found" in refused["block-00000000-0000-4000-8000-0000000000ff"], f"the reason is not said: {refused}"

    try:
        asyncio.run(_run())
    finally:
        for a_patch in patches:
            a_patch.stop()
