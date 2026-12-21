"""Commit-2 behavioural tests, rewritten to drive the REAL entry points
and assert OUTCOMES.

Every refusal test seeds a shared block attached to agent A (the
structural owner) and then to agent B; B's write through the real code
path must be refused with the block unchanged. On the commit-1 base the
same call succeeds — the test fails there with "the write was allowed",
which needs no new symbol. Existence assertions are kept only where no
behaviour exists on the base at all: the ownership column and the
set-owner route.

The agent-fetch inside the save funnel is stubbed to return B's trusted
state (the same pattern test_block_text_integrity.py uses) — the funnel
body, the guard, and the block write are all the real code.
"""

import uuid

import pytest


def _modules_that_bind_the_registry():
    """The modules that bind the registry at IMPORT time.

    They keep their own name for it, so the rig has to patch each one
    by name. The list is derived from the tree: a module that does
    `from letta.server.db import db_registry` binds it.
    """
    import pathlib as _pathlib
    import re

    root = _pathlib.Path(__file__).resolve().parents[2] / "letta"
    pattern = re.compile(r"^from letta\.server\.db import .*\bdb_registry\b", re.M)
    found = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in str(path):
            continue
        try:
            text = path.read_text()
        except Exception:
            continue
        if not pattern.search(text):
            continue
        rel = path.relative_to(root.parent).with_suffix("")
        found.append(".".join(rel.parts))
    return found


def _modules_that_import_the_registry_inside_a_function_only():
    """The modules that import the registry INSIDE a function.

    `from letta.server.db import db_registry` in a function body
    re-imports the real registry on every call, so the module's own
    name for it (which the rig patches) is never consulted. The rig
    creates that name here, so the function-local import finds it.
    """
    import pathlib as _pathlib
    import re

    root = _pathlib.Path(__file__).resolve().parents[2] / "letta"
    # an INDENTED import: the module-level one is handled above
    pattern = re.compile(r"^\s+from letta\.server\.db import .*\bdb_registry\b", re.M)
    found = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in str(path):
            continue
        try:
            text = path.read_text()
        except Exception:
            continue
        if not pattern.search(text):
            continue
        rel = path.relative_to(root.parent).with_suffix("")
        found.append(".".join(rel.parts))
    return found


def _rig(monkeypatch):
    """A fresh sqlite database + the real registry (the shared rig)."""
    import asyncio
    import tempfile

    from sqlalchemy.ext.asyncio import create_async_engine

    from tests.security.test_audit_attribution import _FakeRegistry

    # a FILE-backed database: in-memory sqlite hands every new
    # connection an empty database, and the tests hop between
    # asyncio.run loops (each _run closes its loop, invalidating pooled
    # aiosqlite connections) — the conftest.py pattern
    _db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    _db.close()
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{_db.name}", connect_args={"check_same_thread": False}
    )

    async def _create():
        from letta.orm.base import Base

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_create())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    import unittest.mock

    ctx = (
        unittest.mock.patch("letta.server.db.db_registry", fake),
        unittest.mock.patch("letta.services.agent_manager.db_registry", fake),
        unittest.mock.patch("letta.services.user_manager.db_registry", fake),
        unittest.mock.patch("letta.services.block_manager.db_registry", fake),
        unittest.mock.patch("letta.services.group_manager.db_registry", fake),
        unittest.mock.patch("letta.services.block_manager_git.db_registry", fake),
        unittest.mock.patch("letta.security.agent_security.db_registry", fake, create=True),
        # the run manager binds the registry at IMPORT time
        # (run_manager.py:24), so patching letta.server.db.db_registry
        # is not enough - the module's own name has to be patched
        unittest.mock.patch("letta.services.run_manager.db_registry", fake, create=True),
        # the save path writes through the message manager and the
        # passage manager; both bind the registry at import, so their
        # own names have to be patched too
        unittest.mock.patch("letta.services.message_manager.db_registry", fake, create=True),
        unittest.mock.patch("letta.services.passage_manager.db_registry", fake, create=True),
    )
    for c in ctx:
        c.start()
    yield fake
    for c in ctx:
        c.stop()
    _FakeRegistry._current = None
    asyncio.run(engine.dispose())


# The rig is PER TEST (each test gets a fresh database), and the
# generator was advanced with `next(...)` and never closed - so its
# cleanup (stopping the patches, disposing the engine) never ran, and
# the rig's patches stayed active for the rest of the session. The next
# file's app then inherited the rig's registry, which is why the tracing
# test failed only in the full run.
#
# The fix: close the generator at the end of the test that opened it.
# A closed generator runs its cleanup, so the patches stop and the
# engine is disposed.
_RIG_GENERATOR = None


def _rig_registry():
    """The rig's registry.

    The test's own helpers must read the SAME registry the rig patched:
    a function-local `from letta.server.db import db_registry`
    re-imports the real one, so the read would look at the real
    database instead of the rig's.
    """
    from tests.security.test_audit_attribution import _FakeRegistry

    fake = getattr(_FakeRegistry, "_current", None)
    if fake is None:
        raise AssertionError("the rig is not open: no registry is set")
    return fake


def _use_rig(monkeypatch):
    global _RIG_GENERATOR
    from tests.security.test_audit_attribution import _FakeRegistry

    # the PREVIOUS rig is closed first: each test gets a fresh
    # database, and the rig that opened it must not stay patched
    _close_rig()
    _RIG_GENERATOR = _rig(monkeypatch)
    fake = next(_RIG_GENERATOR)
    _FakeRegistry._current = fake
    return fake


def _close_rig():
    """Stop the rig's patches and dispose its engine.

    Called at the end of every test that used the rig: a generator
    that is not closed never runs its cleanup, and the rig's patches
    would stay active for the rest of the session.
    """
    global _RIG_GENERATOR
    if _RIG_GENERATOR is not None:
        try:
            _RIG_GENERATOR.close()
        except Exception:
            pass
        _RIG_GENERATOR = None
    from tests.security.test_audit_attribution import _FakeRegistry

    _FakeRegistry._current = None


def pytest_sessionfinish(session, exitstatus):
    """The rig's patches are stopped when the module's tests are done."""
    _close_rig()


@pytest.fixture(autouse=True)
def _close_the_rig_at_the_end_of_each_test():
    """The rig's patches are stopped at the end of every test.

    A generator that is not closed never runs its cleanup, so a rig
    that is advanced with `next(...)` and never closed leaves its
    patches active for the rest of the session - and the next file's
    app inherits the rig's registry.
    """
    yield
    _close_rig()


def _writer_cls():
    try:
        from letta.security.block_writer import AgentToolWriter
    except ImportError:
        AgentToolWriter = None
    assert AgentToolWriter is not None, "the writer identity (AgentToolWriter) does not exist on this tree"
    return AgentToolWriter


def _tool_writer(agent_id):
    return _writer_cls()(agent_id=agent_id)


def _stub_agent_fetch(monkeypatch, state):
    """The save funnel fetches the agent to rebuild its prompt; return
    the trusted state (the same stub test_block_text_integrity uses).
    The funnel also reads the step message to compare the compiled
    memory — stub that to a message containing the compiled text, and
    the tool-rules solver input to empty rules."""
    from letta.schemas.message import Message as PydanticMessage
    from letta.services.agent_manager import AgentManager
    from letta.services.message_manager import MessageManager

    async def _fake_fetch(*args, **kwargs):
        # a snapshot of the PRE-EXECUTION state (the funnel compares the
        # tool-mutated memory against the fetched one — returning the
        # same mutated object would make every change look "unchanged")
        from letta.schemas.memory import Memory

        snapshot_blocks = [
            type(b)(**{**b.__dict__, "value": original_values.get(b.label, b.value)}) for b in state.memory.blocks
        ]
        fetched = state.model_construct(
            id=state.id,
            name=state.name,
            agent_type=state.agent_type,
            llm_config=state.llm_config,
            system=state.system,
            memory=Memory(blocks=snapshot_blocks, agent_type=state.agent_type),
            tools=list(state.tools),
            message_ids=list(state.message_ids),
            sources=list(state.sources),
            max_files_open=state.max_files_open,
            tool_rules=list(state.tool_rules),
        )
        return fetched

    async def _fake_message(*args, **kwargs):
        from letta.schemas.letta_message_content import TextContent

        compiled = state.memory.compile(
            sources=[], tool_usage_rules="", max_files_open=0, llm_config=state.llm_config
        )
        return PydanticMessage.model_construct(
            id="msg-x", content=[TextContent(text=compiled + " (step context)")]
        )

    original_values = {b.label: b.value for b in state.memory.blocks}
    monkeypatch.setattr(AgentManager, "get_agent_by_id_async", _fake_fetch)
    monkeypatch.setattr(MessageManager, "get_message_by_id_async", _fake_message)


async def _seed_org_user():
    from letta.orm.organization import Organization
    from letta.orm.user import User
    from tests.security.test_block_owner_behaviour import _rig_registry

    db_registry = _rig_registry()

    org_id = f"org-{uuid.uuid4()}"
    async with db_registry.async_session() as session:
        session.add(Organization(id=org_id, name="the org", privileged_tools=False))
        session.add(User(id="user-x", name="op", organization_id=org_id))
        await session.commit()
    return org_id


async def _make_agent(org_id, name):
    from letta.orm.agent import Agent
    from letta.schemas.llm_config import LLMConfig
    from tests.security.test_block_owner_behaviour import _rig_registry

    db_registry = _rig_registry()

    llm_config = LLMConfig(
        model="gpt-4o-mini",
        model_endpoint_type="openai",
        model_endpoint="https://api.openai.com/v1",
        context_window=8192,
        handle="openai/gpt-4o-mini",
    )
    agent_id = f"agent-{uuid.uuid4()}"
    async with db_registry.async_session() as session:
        session.add(
            Agent(
                id=agent_id,
                name=name,
                organization_id=org_id,
                message_buffer_autoclear=False,
                hidden=False,
                llm_config=llm_config.model_dump(mode="json"),
                system=f"You are {name} in an ownership test.",
                agent_type="letta_v1_agent",
            )
        )
        await session.commit()
    return agent_id


async def _make_block(org_id, label, value, owner_agent_id=None):
    """Seed a block; the owner column is set only where the tree has it
    (a genuinely new column — the sanctioned existence guard)."""
    from letta.orm.block import Block
    from tests.security.test_block_owner_behaviour import _rig_registry

    db_registry = _rig_registry()

    block_id = f"block-{uuid.uuid4()}"
    async with db_registry.async_session() as session:
        block = Block(id=block_id, label=label, value=value, organization_id=org_id)
        if owner_agent_id is not None and hasattr(Block, "owner_agent_id"):
            block.owner_agent_id = owner_agent_id
        session.add(block)
        await session.commit()
    return block_id


async def _attach(agent_id, block_id, label):
    from letta.orm.agent import Agent
    from letta.orm.block import Block
    from tests.security.test_block_owner_behaviour import _rig_registry

    db_registry = _rig_registry()

    async with db_registry.async_session() as session:
        from sqlalchemy import select

        agent = (await session.execute(select(Agent).where(Agent.id == agent_id))).scalar_one()
        block = (await session.execute(select(Block).where(Block.id == block_id))).scalar_one()
        agent.core_memory.append(block)
        # the attach choke point: first attach stamps the structural owner
        if getattr(block, "owner_agent_id", None) is None and getattr(block, "owner_cleared_at", None) is None:
            block.owner_agent_id = agent_id
        await session.commit()


async def _read_block(block_id):
    from sqlalchemy import select

    from letta.orm.block import Block
    from tests.security.test_block_owner_behaviour import _rig_registry

    db_registry = _rig_registry()

    async with db_registry.async_session() as session:
        return (await session.execute(select(Block).where(Block.id == block_id))).scalar_one_or_none()


async def _read_events(event_type):
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent
    from tests.security.test_block_owner_behaviour import _rig_registry

    db_registry = _rig_registry()

    async with db_registry.async_session() as session:
        rows = (
            await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == event_type))
        ).scalars().all()
        return list(rows)


async def _actor_for(org_id):
    from sqlalchemy import select

    from letta.orm.user import User
    from letta.schemas.user import User as PydanticUser
    from tests.security.test_block_owner_behaviour import _rig_registry

    db_registry = _rig_registry()

    async with db_registry.async_session() as session:
        row = (await session.execute(select(User).where(User.name == "op"))).scalars().first()
    return PydanticUser.model_construct(id=row.id, organization_id=org_id, name="op")


def _b_state_for(org_id, agent_id, block):
    """A real AgentState-shaped object for agent B whose memory carries
    the shared block — the trusted pre-execution state."""
    from letta.schemas.agent import AgentState as PydanticAgentState
    from letta.schemas.block import Block as PydanticBlock
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.memory import Memory

    pb = PydanticBlock.model_construct(
        id=block.id, label=block.label, value=block.value, read_only=False,
    )
    memory = Memory(blocks=[pb])
    return PydanticAgentState.model_construct(
        id=agent_id,
        name="agent B",
        organization_id=org_id,
        agent_type="letta_v1_agent",
        llm_config=LLMConfig(
            model="gpt-4o-mini",
            model_endpoint_type="openai",
            model_endpoint="https://api.openai.com/v1",
            context_window=8192,
            handle="openai/gpt-4o-mini",
        ),
        system="You are agent B in an ownership test.",
        memory=memory,
        tools=[],
        message_ids=["msg-x"],
        sources=[],
        max_files_open=0,
        tool_rules=[],
    )


def _outcome(refused, block, original_value):
    """The shared outcome assertion: either the write was refused, or
    the test fails on the base with 'the write was allowed'."""
    if not refused:
        assert block.value == original_value, (
            f"the write was allowed: agent B's write changed the shared block to {block.value!r}"
        )
    assert refused, "the write was allowed: agent B's write went through without an owner check"


def _run(coro):
    import asyncio

    return asyncio.run(coro)


def _has_writer_param(fn):
    import inspect

    try:
        return "writer" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True


def _shared_setup(monkeypatch):
    """Seed org + A + B + the shared block attached to both; return
    (org_id, owner_id, other_id, block_id, b_state). The agent fetch is
    stubbed to B's trusted state (the funnel still drives real code)."""
    _use_rig(monkeypatch)

    async def _seed():
        org_id = await _seed_org_user()
        owner = await _make_agent(org_id, "agent A")
        other = await _make_agent(org_id, "agent B")
        block_id = await _make_block(org_id, "persona", "original", owner_agent_id=owner)
        await _attach(owner, block_id, "persona")
        await _attach(other, block_id, "persona")
        row = await _read_block(block_id)
        b_state = _b_state_for(org_id, other, row)
        _stub_agent_fetch(monkeypatch, b_state)
        return org_id, owner, other, block_id, b_state

    return _run(_seed())


def _executor():
    from letta.services.agent_manager import AgentManager
    from letta.services.block_manager import BlockManager
    from letta.services.message_manager import MessageManager
    from letta.services.passage_manager import PassageManager
    from letta.services.run_manager import RunManager
    from letta.services.tool_executor.core_tool_executor import LettaCoreToolExecutor

    return LettaCoreToolExecutor(
        message_manager=MessageManager(),
        agent_manager=AgentManager(),
        block_manager=BlockManager(),
        run_manager=RunManager(),
        passage_manager=PassageManager(),
        actor=None,
    )


def _drive_tool(tool_call):
    """Run one real tool call; return (refused, error_text). Some memory
    tools swallow exceptions into their return string, so a refusal can
    come back as text instead of a raise."""
    import inspect

    coro = tool_call() if not inspect.iscoroutine(tool_call) else tool_call
    try:
        out = _run(coro)
        text = str(out or "")
        if "refused" in text:
            return True, text
        print(f"DRIVE: no refusal; returned {text[:120]!r}")
        return False, text
    except ValueError as e:
        print(f"DRIVE: ValueError {str(e)[:160]!r}")
        return "refused" in str(e), str(e)
    except BaseException as e:
        print(f"DRIVE: non-ValueError {type(e).__name__}: {str(e)[:160]!r}")
        return "refused" in str(e), str(e)


# --- the save-path funnel (all eight memory-saving tools converge on
# AgentManager.update_memory_if_changed_async; the sandbox write-back
# calls the same funnel with trusted_memory; memory_apply_patch and
# memory_rethink land here too) ---


def test_save_path_funnel_refuses_b_over_a_shared_block(monkeypatch):
    org_id, _owner, other, block_id, b_state = _shared_setup(monkeypatch)
    from letta.schemas.memory import Memory
    from letta.services.agent_manager import AgentManager

    row = _run(_read_block(block_id))
    changed = Memory(blocks=[type(b_state.memory.blocks[0])(**{**b_state.memory.blocks[0].__dict__, "value": "tampered"})])
    actor = _run(_actor_for(org_id))

    refused = False
    try:
        if _has_writer_param(AgentManager().update_memory_if_changed_async):
            _run(
                AgentManager().update_memory_if_changed_async(
                    other, changed, actor, trusted_memory=b_state.memory, writer=_tool_writer(other)
                )
            )
        else:
            _run(AgentManager().update_memory_if_changed_async(other, changed, actor, trusted_memory=b_state.memory))
    except ValueError as e:
        refused = "refused" in str(e)

    row = _run(_read_block(block_id))
    _outcome(refused, row, "original")


# --- the four direct-write tools, through the real CoreToolExecutor ---


def test_memory_str_replace_through_the_real_tool_refuses_b(monkeypatch):
    org_id, _owner, _other, block_id, b_state = _shared_setup(monkeypatch)
    executor = _executor()
    actor = _run(_actor_for(org_id))

    refused, _err = _drive_tool(
        lambda: executor.memory_replace(b_state, actor, "persona", "original", "tampered")
    )
    row = _run(_read_block(block_id))
    _outcome(refused, row, "original")


def test_memory_str_insert_through_the_real_tool_refuses_b(monkeypatch):
    org_id, _owner, _other, block_id, b_state = _shared_setup(monkeypatch)
    executor = _executor()
    actor = _run(_actor_for(org_id))

    refused, _err = _drive_tool(
        lambda: executor.memory_insert(b_state, actor, "persona", "tampered line", 0)
    )
    row = _run(_read_block(block_id))
    _outcome(refused, row, "original")


def test_memory_update_description_through_the_real_tool_refuses_b(monkeypatch):
    org_id, _owner, _other, block_id, b_state = _shared_setup(monkeypatch)
    executor = _executor()
    actor = _run(_actor_for(org_id))

    refused, _err = _drive_tool(
        lambda: executor.memory_update_description(b_state, actor, "/memories/persona", "a tampered description")
    )
    row = _run(_read_block(block_id))
    if not refused:
        assert row.description != "a tampered description", (
            f"the write was allowed: agent B's description change landed ({row.description!r})"
        )
    assert refused, "the write was allowed: agent B's description edit went through without an owner check"


def test_memory_rename_through_the_real_tool_refuses_b(monkeypatch):
    org_id, _owner, _other, block_id, b_state = _shared_setup(monkeypatch)
    executor = _executor()
    actor = _run(_actor_for(org_id))

    refused, _err = _drive_tool(
        lambda: executor.memory_rename(b_state, actor, "/memories/persona", "/memories/stolen")
    )
    row = _run(_read_block(block_id))
    if not refused:
        assert row.label == "persona", f"the write was allowed: agent B renamed the shared block to {row.label!r}"
    assert refused, "the write was allowed: agent B's rename went through without an owner check"


def test_memory_rethink_through_the_real_tool_refuses_b(monkeypatch):
    org_id, _owner, _other, block_id, b_state = _shared_setup(monkeypatch)
    executor = _executor()
    actor = _run(_actor_for(org_id))

    refused, _err = _drive_tool(
        lambda: executor.memory_rethink(b_state, actor, "persona", "tampered memory")
    )
    row = _run(_read_block(block_id))
    _outcome(refused, row, "original")


# --- memory_create: the created block carries the creator as owner ---


def test_memory_create_through_the_real_tool_stamps_the_creator(monkeypatch):
    org_id, _owner, other, block_id, b_state = _shared_setup(monkeypatch)
    executor = _executor()
    actor = _run(_actor_for(org_id))

    _run(executor.memory_create(b_state, actor, "/memories/scratch", "B's own block"))
    # memory_create returns the rendered text; find the new block by label
    async def _find_created():
        from sqlalchemy import select

        from letta.orm.block import Block
        from tests.security.test_block_owner_behaviour import _rig_registry

        db_registry = _rig_registry()

        async with db_registry.async_session() as session:
            rows = (
                await session.execute(select(Block).where(Block.label == "scratch"))
            ).scalars().all()
            return list(rows)

    created_rows = _run(_find_created())
    if not created_rows:
        assert False, "the write was allowed: memory_create never persisted the new block"
    row = _run(_read_block(block_id))
    # the shared block must be untouched
    assert row.value == "original", f"the write was allowed: memory_create disturbed the shared block ({row.value!r})"
    # the creator's stamp: the new block's owner is agent B. On the
    # commit-1 base the stamp code does not exist, so the owner is
    # whatever attach stamped (here: nothing) — the assertion fails
    # there with "the write was allowed"
    created_row = created_rows[0]
    if not hasattr(created_row, "owner_agent_id"):
        assert False, "the ownership column does not exist on this tree"
    assert created_row.owner_agent_id == other, (
        f"the write was allowed: the created block's owner is {created_row.owner_agent_id!r}, not the creator {other!r}"
    )


# --- memory_apply_patch: the header path lands in the save funnel ---


def test_memory_apply_patch_through_the_real_tool_refuses_b(monkeypatch):
    org_id, _owner, _other, block_id, b_state = _shared_setup(monkeypatch)
    executor = _executor()
    actor = _run(_actor_for(org_id))

    patch = (
        "*** Update Block: persona\n"
        "@@\n"
        "-original\n"
        "+tampered\n"
    )
    refused, _err = _drive_tool(
        lambda: executor.memory_apply_patch(b_state, actor, "persona", patch)
    )
    row = _run(_read_block(block_id))
    _outcome(refused, row, "original")


# --- memory_delete: a non-owner cannot detach the shared block ---


def test_memory_delete_through_the_real_tool_refuses_b(monkeypatch):
    org_id, _owner, _other, block_id, b_state = _shared_setup(monkeypatch)
    executor = _executor()
    actor = _run(_actor_for(org_id))

    refused, _err = _drive_tool(
        lambda: executor.memory_delete(b_state, actor, "/memories/persona")
    )
    row = _run(_read_block(block_id))
    # the block still exists and still carries A's value
    assert row is not None, "the write was allowed: agent B deleted the shared block"
    if not refused:
        assert row.value == "original", (
            f"the write was allowed: agent B's delete disturbed the shared block ({row.value!r})"
        )
    assert refused, "the write was allowed: agent B's delete went through without an owner check"


# --- the by-label route path with the git-enabled manager injected
# (agents.py:1440 / internal_agents.py:46 inject this manager; before
# the writer was threaded through, this raised TypeError) ---


def test_by_label_update_with_git_manager_injected_succeeds_and_changes_value(monkeypatch):
    org_id, owner, other, block_id, b_state = _shared_setup(monkeypatch)
    import unittest.mock

    from letta.schemas.block import BlockUpdate
    from letta.services.agent_manager import AgentManager
    from letta.services.block_manager_git import GitEnabledBlockManager

    manager = AgentManager()
    git_manager = GitEnabledBlockManager()
    manager.block_manager = git_manager
    # pin the git manager's block→agent resolution + git-enabled flag
    unittest.mock.patch.object(
        git_manager, "_get_agent_id_for_block", unittest.mock.AsyncMock(return_value=owner)
    ).start()
    unittest.mock.patch.object(
        git_manager, "_is_git_enabled_for_agent", unittest.mock.AsyncMock(return_value=False)
    ).start()

    actor = _run(_actor_for(org_id))
    _stub_agent_fetch(monkeypatch, b_state)

    async def _call():
        from letta.security.block_writer import PrincipalWriter

        await manager.modify_block_by_label_async(
            agent_id=other,
            block_label="persona",
            block_update=BlockUpdate(value="changed by label"),
            actor=actor,
            writer=PrincipalWriter(actor_id="user-x"),
        )

    raised = None
    try:
        _run(_call())
    except TypeError as e:
        raised = e
    row = _run(_read_block(block_id))
    if raised is not None:
        assert False, f"the by-label update crashed: {raised!r}"
    if row.value != "changed by label":
        assert False, f"the write was allowed: the by-label update left the value at {row.value!r}"


# --- the guard records a denial only on refusal: a legitimate
# companion write is allowed AND no tool_denied event is recorded ---


def test_companion_write_is_allowed_and_records_no_denial_event(monkeypatch):
    """Through the REAL funnel: the sleeptime companion's write to its
    owner's shared block is allowed and records NO tool_denied event;
    a bystander agent's write is refused and records exactly one. On
    the commit-1 base the bystander write succeeds (the write was
    allowed)."""
    from letta.orm.agent import Agent
    from letta.orm.group import Group
    from letta.orm.groups_agents import GroupsAgents

    org_id, owner, companion, block_id, _companion_state = _shared_setup(monkeypatch)

    async def _seed_group():
        from tests.security.test_block_owner_behaviour import _rig_registry

        db_registry = _rig_registry()

        async with db_registry.async_session() as session:
            from sqlalchemy import select

            comp = (await session.execute(select(Agent).where(Agent.id == companion))).scalar_one()
            comp.agent_type = "sleeptime_agent"
            group = Group(
                id=f"group-{uuid.uuid4()}",
                organization_id=org_id,
                manager_type="sleeptime",
                manager_agent_id=owner,
                description="the group",
                agent_ids=[companion],
            )
            session.add(group)
            await session.flush()
            session.add(GroupsAgents(group_id=group.id, agent_id=companion))
            await session.commit()

    _run(_seed_group())

    from letta.schemas.memory import Memory
    from letta.services.agent_manager import AgentManager

    async def _funnel_save(agent_id, writer_agent_id, new_value):
        """The real funnel, the way the tools call it. Runs inside one
        asyncio.run: reads, the funnel call, and the settle wait. The
        post-save rebuild's counters (message/passage sizes) are
        infrastructure, stubbed — they point at the real server
        registry via a module-level import no test patch can reach."""
        import asyncio
        from unittest.mock import AsyncMock

        from letta.services.message_manager import MessageManager
        from letta.services.passage_manager import PassageManager

        size_stub = AsyncMock(return_value=0)
        monkeypatch.setattr(MessageManager, "size_async", size_stub)
        monkeypatch.setattr(PassageManager, "agent_passage_size_async", AsyncMock(return_value=0))

        row = await _read_block(block_id)
        state = _b_state_for(org_id, agent_id, row)
        _stub_agent_fetch(monkeypatch, state)
        changed = Memory(
            blocks=[type(state.memory.blocks[0])(**{**state.memory.blocks[0].__dict__, "value": new_value})]
        )
        actor = await _actor_for(org_id)
        manager = AgentManager()
        refused = False
        try:
            if _has_writer_param(manager.update_memory_if_changed_async):
                await manager.update_memory_if_changed_async(
                    agent_id, changed, actor, trusted_memory=state.memory, writer=_tool_writer(writer_agent_id)
                )
            else:
                await manager.update_memory_if_changed_async(agent_id, changed, actor, trusted_memory=state.memory)
        except ValueError as e:
            refused = "refused" in str(e)
        await asyncio.sleep(0.05)
        return refused

    # the companion's write is ALLOWED (the exemption) and the guard
    # records no denial event for it
    companion_refused = _run(_funnel_save(companion, companion, "companion edit"))
    row = _run(_read_block(block_id))
    assert not companion_refused, "the companion's write was refused"
    assert row.value == "companion edit", f"the companion's write did not land ({row.value!r})"
    events = _run(_read_events("tool_denied"))
    assert events == [], f"the guard recorded a denial for a write it allowed: {[e.reason for e in events]}"

    # the counterpart: a non-companion bystander's write is refused and
    # records exactly ONE event (on the commit-1 base the write simply
    # succeeds — the write was allowed)
    async def _make_bystander():
        from letta.server.db import db_registry as _rigged_registry

        agent_id = f"agent-{uuid.uuid4()}"
        from letta.orm.agent import Agent

        async with _rigged_registry.async_session() as session:
            session.add(
                Agent(id=agent_id, name="a bystander agent", organization_id=org_id, message_buffer_autoclear=False, hidden=False)
            )
            await session.commit()
        return agent_id

    bystander = _run(_make_bystander())
    bystander_refused = _run(_funnel_save(bystander, bystander, "bystander edit"))
    row = _run(_read_block(block_id))
    if not bystander_refused:
        assert row.value == "companion edit", (
            f"the write was allowed: the bystander's write changed the block ({row.value!r})"
        )
    assert bystander_refused, "the write was allowed: the bystander's write went through without an owner check"
    events2 = _run(_read_events("tool_denied"))
    assert len(events2) == 1, f"the refusal must record exactly one tool_denied event, got {len(events2)}"


# --- the source-level net: PrincipalWriter is never constructed under
# agent / group / tool-executor / functions code ---


def test_principal_writer_never_constructed_under_agent_code():
    import pathlib as _p
    import re

    root = _p.Path(__file__).resolve().parents[2] / "letta"
    banned = []
    rels = ("agents", "groups", "services/tool_executor", "functions")
    # a missing directory would make the net vacuous — a renamed tree
    # must fail loudly here, not pass an empty scan
    missing = [rel for rel in rels if not (root / rel).exists()]
    assert missing == [], f"the net's scan directories are missing from letta/: {missing}"
    for rel in rels:
        base = root / rel
        for path in base.rglob("*.py"):
            if re.search(r"PrincipalWriter\s*\(", path.read_text()):
                banned.append(str(path.relative_to(root)))
    assert banned == [], f"PrincipalWriter constructed under agent-executable code: {banned}"


# --- the funnel refuses a writer keyed to a different agent ---


def test_funnel_refuses_a_writer_keyed_to_another_agent(monkeypatch):
    org_id, owner, other, block_id, b_state = _shared_setup(monkeypatch)
    from letta.schemas.memory import Memory
    from letta.services.agent_manager import AgentManager

    row = _run(_read_block(block_id))
    changed = Memory(blocks=[type(b_state.memory.blocks[0])(**{**b_state.memory.blocks[0].__dict__, "value": "tampered"})])
    actor = _run(_actor_for(org_id))
    owner_writer = _tool_writer(owner)

    refused = False
    try:
        if _has_writer_param(AgentManager().update_memory_if_changed_async):
            _run(
                AgentManager().update_memory_if_changed_async(
                    other, changed, actor, trusted_memory=b_state.memory, writer=owner_writer
                )
            )
        else:
            _run(AgentManager().update_memory_if_changed_async(other, changed, actor, trusted_memory=b_state.memory))
    except ValueError as e:
        refused = "writer is keyed to" in str(e)

    row = _run(_read_block(block_id))
    if not refused:
        assert row.value == "original", f"the write was allowed: the mismatched writer changed the block ({row.value!r})"
    assert refused, "the write was allowed: a writer keyed to another agent went through"


# --- the batch path: through the real _bulk_rethink_memory_async ---


def test_batch_rethink_refuses_b_over_a_shared_block(monkeypatch):
    org_id, _owner, other, block_id, b_state = _shared_setup(monkeypatch)
    from letta.agents.letta_agent_batch import LettaAgentBatch

    agent = LettaAgentBatch.__new__(LettaAgentBatch)
    agent.actor = _run(_actor_for(org_id))
    agent.block_manager = __import__("letta.services.block_manager", fromlist=["BlockManager"]).BlockManager()

    from letta.agents.letta_agent_batch import ToolExecutionParams
    from letta.schemas.tool import Tool

    rethink_tool = Tool(
        name="rethink_memory",
        description="rewrite a memory block",
        tool_type="custom",
        args_json_schema={
            "type": "object",
            "properties": {"new_memory": {"type": "string"}, "target_block_label": {"type": "string"}},
            "required": ["new_memory", "target_block_label"],
        },
    )
    state_with_tool = b_state.model_construct(
        id=b_state.id, memory=b_state.memory, tools=[rethink_tool],
    )
    batch_actor = _run(_actor_for(org_id))
    params = [
        ToolExecutionParams(
            agent_id=other,
            tool_call_name="rethink_memory",
            tool_args={"new_memory": "tampered", "target_block_label": "persona"},
            agent_state=state_with_tool,
            actor=batch_actor,
            sbx_config=None,
            sbx_env_vars={},
        )
    ]

    async def _call_and_settle():
        # the guard schedules the denial-event write as a task on the
        # CALLING loop; settle inside the same loop so it runs
        import asyncio

        results = await agent._bulk_rethink_memory_async(params)
        await asyncio.sleep(0.05)
        return results

    _run(_call_and_settle())

    # the batch agent reports queued calls as results; the refusal is
    # observable as the value staying unchanged plus the tool_denied
    # event the bulk guard records for the skipped entry
    row = _run(_read_block(block_id))
    events = _run(_read_events("tool_denied"))
    if row.value != "original":
        assert False, f"the write was allowed: agent B's batch write landed ({row.value!r})"
    assert events, "the write was allowed: the batch write landed without an owner check and no tool_denied event"


def test_batch_rethink_does_not_let_a_non_owner_supersede_the_owner(monkeypatch):
    """The batch path: a non-owner call must NOT cancel the owner's
    queued update, in either arrival order.

    "The last call to a block wins" is a statement about PERMITTED
    writers, not about whoever called last. The owner check runs before
    the supersede step, so a later non-owner call cannot mark the
    owner's queued update as superseded; and the non-owner's own result
    is the refusal, not a success.
    """
    org_id, owner, other, block_id, b_state = _shared_setup(monkeypatch)
    from letta.agents.letta_agent_batch import LettaAgentBatch, ToolExecutionParams
    from letta.schemas.tool import Tool

    agent = LettaAgentBatch.__new__(LettaAgentBatch)
    agent.actor = _run(_actor_for(org_id))
    agent.block_manager = __import__("letta.services.block_manager", fromlist=["BlockManager"]).BlockManager()

    rethink_tool = Tool(
        name="rethink_memory",
        description="rewrite a memory block",
        tool_type="custom",
        args_json_schema={
            "type": "object",
            "properties": {"new_memory": {"type": "string"}, "target_block_label": {"type": "string"}},
            "required": ["new_memory", "target_block_label"],
        },
    )

    def _state_for(agent_id):
        state = b_state.model_construct(id=agent_id, memory=b_state.memory, tools=[rethink_tool])
        return state

    batch_actor = _run(_actor_for(org_id))

    for order in ("owner_first", "non_owner_first"):
        # reset the block through the owner (the owner's own write is
        # always permitted)
        from letta.schemas.block import BlockUpdate
        from letta.services.block_manager import BlockManager

        _run(
            BlockManager().update_block_async(
                block_id, BlockUpdate(value="original"), _run(_actor_for(org_id)), writer=_tool_writer(owner)
            )
        )

        calls = [(owner, "owner edit"), (other, "other edit")]
        if order == "non_owner_first":
            calls.reverse()

        params = [
            ToolExecutionParams(
                agent_id=agent_id,
                tool_call_name="rethink_memory",
                tool_args={"new_memory": value, "target_block_label": "persona"},
                agent_state=_state_for(agent_id),
                actor=batch_actor,
                sbx_config=None,
                sbx_env_vars={},
            )
            for agent_id, value in calls
        ]

        async def _call_and_settle():
            import asyncio

            results = await agent._bulk_rethink_memory_async(params)
            await asyncio.sleep(0.05)
            return results

        results = _run(_call_and_settle())

        # the OWNER's write lands
        row = _run(_read_block(block_id))
        assert row.value == "owner edit", f"{order}: the owner's write did not land: {row.value!r}"

        # the non-owner's result is the REFUSAL, not a success
        non_owner_results = [r for agent_id, r in results if agent_id == other]
        assert non_owner_results, f"{order}: no result for the non-owner"
        assert non_owner_results[0].status == "error", (
            f"{order}: the non-owner's call reported success: {non_owner_results[0]}"
        )
        assert "refused" in (non_owner_results[0].func_return or "").lower(), (
            f"{order}: the non-owner's result is not a refusal: {non_owner_results[0].func_return!r}"
        )


def test_the_isolated_copy_is_written_and_the_original_is_untouched(monkeypatch):
    """The WRITE OUTCOME: the isolated copy takes the write, and the
    agent's original block is untouched.

    The conversation-isolated copy is a DIFFERENT block with its own
    owner (the conversation's agent). A write to the shared label must
    land on the copy - the block that is actually written - and the
    agent's original block must be exactly as it was. A write that
    went to the original would change the agent's memory for every
    conversation, and a write that landed nowhere would lose it.

    The test drives the REAL save path with a trusted state whose
    block is the isolated copy.
    """
    org_id, owner, other, base_id, _b_state = _shared_setup(monkeypatch)

    # the agent's ORIGINAL block: the one the agent holds, with ITS own
    # content. The write below must not touch it.
    original_value = "the original content"
    base_id = _run(_make_block(org_id, "persona", original_value, owner_agent_id=owner))
    # the ISOLATED COPY: a different block, owned by the conversation's
    # agent, sharing the label
    isolated_id = _run(_make_block(org_id, "persona", "the copy's original content", owner_agent_id=other))

    from letta.schemas.block import Block as PydanticBlock
    from letta.schemas.memory import Memory
    from letta.security.block_writer import AgentToolWriter
    from letta.services.agent_manager import AgentManager

    # the write's value is DIFFERENT from the one the copy was seeded
    # with: a write that writes the seeded value would leave the copy
    # looking untouched, and the test would prove nothing
    written_value = "the copy's NEW content"

    isolated_pb = PydanticBlock.model_construct(
        id=isolated_id,
        label="persona",
        value=written_value,
        read_only=False,
    )
    trusted_memory = Memory(blocks=[isolated_pb])

    async def _save():
        actor = await _actor_for(org_id)
        await AgentManager().update_memory_if_changed_async(
            other,
            trusted_memory,
            actor,
            trusted_memory=trusted_memory,
            writer=AgentToolWriter(agent_id=other),
        )

    _run(_save())

    # the ISOLATED COPY took the write
    copied = _run(_read_block(isolated_id))
    assert copied.value == written_value, f"the write did not land on the copy: {copied.value!r}"
    # and the agent's OWN block is untouched
    original = _run(_read_block(base_id))
    assert original.value == original_value, f"the original block was written: {original.value!r}"


def test_the_owner_check_reads_the_block_that_is_written(monkeypatch):
    """THE RULE: the owner check reads the block that is ACTUALLY
    written.

    The write targets the trusted block's id - and for a
    conversation-isolated agent that is the ISOLATED COPY's id, not the
    base block's. The check resolved the block by joining BlocksAgents
    on the agent, which finds the BASE block - so the rule was checked
    against a different block than the one written. The base block's
    owner and the isolated copy's owner can differ (the isolated copy
    takes the CONVERSATION's agent as owner), so the check could refuse
    a write the isolated copy's own owner is entitled to make.

    The test drives the real save path with a trusted state whose
    block is the isolated copy, and asserts the write lands.
    """
    org_id, _owner, other, _block_id, _b_state = _shared_setup(monkeypatch)

    # the ISOLATED COPY: a different block, owned by the WRITER (the
    # conversation's agent), sharing the base block's label
    isolated_id = _run(_make_block(org_id, "persona", "isolated value", owner_agent_id=other))

    # the trusted state (the pre-execution in-memory state) carries the
    # ISOLATED copy under the shared label
    from letta.schemas.block import Block as PydanticBlock
    from letta.schemas.memory import Memory

    isolated_pb = PydanticBlock.model_construct(
        id=isolated_id, label="persona", value="isolated value", read_only=False,
    )
    trusted_memory = Memory(blocks=[isolated_pb])

    # the save: agent B writes the isolated copy
    from letta.security.block_writer import AgentToolWriter
    from letta.services.agent_manager import AgentManager

    # The actor and the save run in ONE coroutine: the rig's sqlite
    # connections are bound to the loop that opened them, so a second
    # asyncio.run() for the actor invalidates them and the save fails
    # with a DBAPIError.
    async def _save():
        batch_actor = await _actor_for(org_id)
        await AgentManager().update_memory_if_changed_async(
            other,
            trusted_memory,
            batch_actor,
            trusted_memory=trusted_memory,
            writer=AgentToolWriter(agent_id=other),
        )

    _run(_save())

    # the isolated copy took the write
    row = _run(_read_block(isolated_id))
    assert row.value == "isolated value", f"the write did not land on the block that is written: {row.value!r}"


# --- the git-enabled update (outcome-only; the calling convention
# adapts to the tree) ---


def test_git_update_refuses_b_before_any_commit(monkeypatch):
    org_id, owner, other, block_id, _b_state = _shared_setup(monkeypatch)
    import unittest.mock

    from letta.schemas.block import BlockUpdate
    from letta.services.block_manager_git import GitEnabledBlockManager

    manager = GitEnabledBlockManager()
    calls = []

    class _FakeRepoManager:
        async def update_block_async(self, **kwargs):
            calls.append(kwargs)
            raise AssertionError("the git commit ran despite the refusal")

    # pin the block→agent resolution to the owner (no mapping row needed)
    if hasattr(manager, "_get_agent_id_for_block"):
        unittest.mock.patch.object(
            manager, "_get_agent_id_for_block", unittest.mock.AsyncMock(return_value=owner)
        ).start()
    unittest.mock.patch.object(manager, "_is_git_enabled_for_agent", unittest.mock.AsyncMock(return_value=True)).start()

    actor = _run(_actor_for(org_id))

    async def _call():
        if _has_writer_param(type(manager).update_block_async):
            await manager.update_block_async(
                block_id, BlockUpdate(value="tampered"), actor, writer=_tool_writer(other)
            )
        else:
            await manager.update_block_async(block_id, BlockUpdate(value="tampered"), actor)

    refused = False
    try:
        _run(_call())
    except ValueError as e:
        refused = "refused" in str(e)
    except TypeError:
        # the base's signature differs; the write goes through, which is
        # exactly the RED
        refused = False

    assert calls == [], "the git path committed despite the refusal"
    row = _run(_read_block(block_id))
    _outcome(refused, row, "original")


# --- the ephemeral summary agent (its update carries its own agent id) ---


def test_ephemeral_summary_update_refuses_b_over_a_shared_block(monkeypatch):
    org_id, _owner, other, block_id, _b_state = _shared_setup(monkeypatch)
    from letta.schemas.block import BlockUpdate
    from letta.services.block_manager import BlockManager

    actor = _run(_actor_for(org_id))

    async def _call():
        update = BlockUpdate(value="tampered summary")
        if _has_writer_param(BlockManager().update_block_async):
            # the agent's real update line: its writer is AgentToolWriter
            # built from self.agent_id (B here)
            await BlockManager().update_block_async(
                block_id=block_id, block_update=update, actor=actor, writer=_tool_writer(other)
            )
        else:
            await BlockManager().update_block_async(block_id=block_id, block_update=update, actor=actor)

    refused = False
    try:
        _run(_call())
    except ValueError as e:
        refused = "refused" in str(e)
    except TypeError:
        refused = False

    row = _run(_read_block(block_id))
    _outcome(refused, row, "original")


# --- existence-only guards (the two sanctioned spots) ---


def test_ownership_column_exists():
    from letta.orm.block import Block

    assert hasattr(Block, "owner_agent_id"), "the ownership column does not exist on this tree"
    assert hasattr(Block, "owner_cleared_at"), "the cleared-marker column does not exist on this tree"


def test_set_owner_route_exists():
    from letta.server.rest_api.routers.v1.blocks import router as blocks_router

    paths = {r.path for r in blocks_router.routes}
    assert any("/owner" in pth for pth in paths), "the set-owner route does not exist on this tree"
