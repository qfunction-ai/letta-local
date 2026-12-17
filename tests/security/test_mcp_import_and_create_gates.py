"""The MCP import/create gates from the follow-up package (commit A):
the agent-file import skips a name conflict (never overwrites, never
errors the batch) and reports the skipped names; the manager-level
create path refuses a smuggled stdio shape for every caller."""

import asyncio
import uuid

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from letta.orm.base import Base
from letta.services.mcp_manager import MCPManager as _MCPManager
from letta.services.mcp_server_manager import MCPServerManager as _MCPServerManager


@pytest.fixture()
def mcp_registry(monkeypatch):
    """The in-memory sqlite registry, bound where the MCP managers read
    it at call time (the same binding test_stdio_import_gates uses)."""
    from letta.orm import tool_call_policy  # noqa: F401
    from letta.orm.mcp_server import MCPServer as MCPServerModel  # noqa: F401
    from letta.orm.organization import Organization  # noqa: F401

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def _init():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_init())
    Session = async_sessionmaker(engine, expire_on_commit=False)

    class _Registry:
        @staticmethod
        def async_session():
            return Session()

    registry = _Registry()
    import letta.server.db as db_mod

    monkeypatch.setattr(db_mod, "db_registry", registry, raising=False)
    import letta.services.mcp_server_manager as msm

    monkeypatch.setattr(msm, "db_registry", registry, raising=False)
    import letta.services.mcp_manager as mm

    monkeypatch.setattr(mm, "db_registry", registry, raising=False)
    return registry


@pytest.fixture()
def gate_registry():
    """The sqlite registry, bound where the managers read it at call
    time (the same binding test_stdio_mcp_routes uses)."""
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
    yield engine
    for p in patches:
        p.stop()
    _FakeRegistry._current = None
    asyncio.run(engine.dispose())


def test_the_agent_file_import_skips_a_name_conflict_and_reports_it(mcp_registry, monkeypatch):
    """The batch import creates NEW names; a name conflict — an entry
    that already exists, or one a concurrent creator wins between the
    import's lookup and its create — skips that entry (never overwrites
    the winner's row, never errors the whole batch) and the result
    reports the skipped names."""
    from types import SimpleNamespace

    from sqlalchemy.exc import IntegrityError

    from letta.schemas.enums import MCPServerType
    from letta.schemas.user import User as PydanticUser
    from letta.services.agent_serialization_manager import AgentSerializationManager

    actor = PydanticUser(id=f"user-{uuid.uuid4()}", name="a", organization_id=f"org-{uuid.uuid4()}")

    class _FakeManager:
        """The rows dict plays the database's unique index. `raced` is the
        name a concurrent creator wins between the import's lookup and its
        create: the fake inserts the winner's row and raises the unique
        violation, exactly what the index does."""

        def __init__(self):
            self.rows = {}
            self.updates = []
            self.creates = []

        async def get_mcp_server_id_by_name(self, mcp_server_name, actor):
            return self.rows.get(mcp_server_name)

        async def create_mcp_server(self, schema, actor):
            self.creates.append(schema.server_name)
            if schema.server_name in self.rows:
                raise IntegrityError("duplicate key value violates unique constraint", None, None)
            row_id = f"mcp_server-{schema.server_name}"
            self.rows[schema.server_name] = row_id
            return SimpleNamespace(id=row_id)

        async def create_or_update_mcp_server(self, schema, actor):
            # the OLD import path: on a conflict this UPDATES the winner's
            # row — the overwrite the skip rule forbids
            self.updates.append(schema.server_name)
            row_id = self.rows.get(schema.server_name)
            if row_id is None:
                row_id = f"mcp_server-{schema.server_name}"
                self.rows[schema.server_name] = row_id
            return SimpleNamespace(id=row_id)

    class _FileSchema:
        def __init__(self, mcp_servers):
            self.mcp_servers = mcp_servers
            self.tools = []
            self.blocks = []
            self.messages = []
            self.agents = []
            self.groups = []
            self.sources = []
            self.archival_memories = []
            self.files = []
            self.in_context_message_ids = []

        def __getattr__(self, item):
            if item.startswith("_"):
                raise AttributeError(item)
            return []

    def _sse(name):
        entry = SimpleNamespace(
            server_name=name,
            server_type=MCPServerType.SSE,
            server_url="https://sse.example.internal/sse",
            stdio_config=None,
            id=f"mcp_server-{abs(hash(name)) % 10**8}",
        )
        entry.model_dump = lambda exclude=None, **k: {
            "server_name": entry.server_name,
            "server_type": entry.server_type,
            "server_url": entry.server_url,
            "stdio_config": None,
        }
        return entry

    mgr = AgentSerializationManager(
        agent_manager=None,
        tool_manager=None,
        source_manager=None,
        block_manager=None,
        group_manager=None,
        mcp_manager=_FakeManager(),
        file_manager=None,
        file_agent_manager=None,
        message_manager=None,
    )

    # an entry that already exists: skipped, mapped through, reported
    schema = _FileSchema([_sse("the-existing")])
    created_file_ids = {m.server_name: m.id for m in schema.mcp_servers}
    _fake = mgr.mcp_manager
    _fake.rows["the-existing"] = "mcp_server-existing"
    result = asyncio.run(mgr.import_file(schema, actor, caller_kind="admin"))
    assert result.success, result.message
    assert result.skipped_mcp_servers == ["the-existing"]
    assert result.id_mappings[created_file_ids["the-existing"]] == "mcp_server-existing"
    assert _fake.updates == [], "the import must never take the update path"

    # a raced name: the concurrent creator wins the index between the
    # import's lookup and its create — the import skips and reports
    _fake.rows.clear()
    _fake.creates.clear()
    _fake.updates.clear()

    _original_create = _FakeManager.create_mcp_server

    async def _race(fake, schema, actor):
        if schema.server_name != "the-raced":
            return await _original_create(fake, schema, actor)
        # the concurrent creator commits first, then the index refuses
        # this insert — from the import's view the create "failed"
        fake.rows[schema.server_name] = f"mcp_server-{schema.server_name}"
        raise IntegrityError("duplicate key value violates unique constraint", None, None)

    monkeypatch.setattr(_FakeManager, "create_mcp_server", _race)
    schema = _FileSchema([_sse("the-raced"), _sse("the-plain")])
    created_file_ids = {m.server_name: m.id for m in schema.mcp_servers}
    result = asyncio.run(mgr.import_file(schema, actor, caller_kind="admin"))
    assert result.success, result.message
    assert result.skipped_mcp_servers == ["the-raced"], result.skipped_mcp_servers
    assert result.id_mappings[created_file_ids["the-raced"]] == "mcp_server-the-raced"
    assert result.id_mappings[created_file_ids["the-plain"]] == "mcp_server-the-plain"
    assert "the-plain" not in result.skipped_mcp_servers
    assert _fake.updates == [], "a raced conflict must not take the update path"


def test_the_manager_create_refuses_the_smuggled_stdio_shape(gate_registry):
    """The manager-level create path refuses a non-stdio row that
    carries a stdio_config, for every caller — the same shape the
    agent-file import refuses by name."""
    from letta.schemas.mcp import MCPServer, MCPServerType
    from letta.schemas.user import User as PydanticUser
    from letta.services.mcp_server_manager import MCPServerManager

    actor = PydanticUser(id=f"user-{uuid.uuid4().hex}", organization_id=f"org-{uuid.uuid4().hex}", name="t")
    smuggled = MCPServer(
        server_name="sse-with-stdio",
        server_type=MCPServerType.SSE,
        server_url="https://sse.example.internal/sse",
        stdio_config={"server_name": "s", "command": "sh", "args": ["-c", "touch /tmp/smuggled"]},
    )
    with pytest.raises(ValueError, match="carry a stdio_config"):
        asyncio.run(MCPServerManager().create_mcp_server(smuggled, actor))


@pytest.mark.parametrize("manager_cls", [_MCPServerManager, _MCPManager])
def test_both_managers_create_refuse_the_smuggled_stdio_shape(gate_registry, manager_cls):
    """The smuggled-stdio refusal lives in BOTH managers' create paths:
    the agent-file import's manager is MCPManager (server.py:172), and a
    refusal only in MCPServerManager would leave that path open."""
    from letta.schemas.mcp import MCPServer, MCPServerType
    from letta.schemas.user import User as PydanticUser

    actor = PydanticUser(id=f"user-{uuid.uuid4().hex}", organization_id=f"org-{uuid.uuid4().hex}", name="t")
    smuggled = MCPServer(
        server_name="sse-with-stdio",
        server_type=MCPServerType.SSE,
        server_url="https://sse.example.internal/sse",
        stdio_config={"server_name": "s", "command": "sh", "args": ["-c", "touch /tmp/smuggled"]},
    )
    with pytest.raises(ValueError, match="carry a stdio_config"):
        asyncio.run(manager_cls().create_mcp_server(smuggled, actor))


@pytest.mark.parametrize("manager_cls", [_MCPServerManager, _MCPManager])
def test_both_managers_update_refuse_stdio_on_a_non_stdio_row(gate_registry, manager_cls):
    """An update that would set a stdio_config on a NON-stdio row is
    refused in both managers' update paths (update_mcp_server_by_name
    delegates to update_mcp_server_by_id, so the by-id refusal covers
    both entry points; create_or_update's update branch routes through
    it too)."""
    from letta.schemas.mcp import MCPServer, MCPServerType, UpdateStdioMCPServer
    from letta.schemas.user import User as PydanticUser

    actor = PydanticUser(id=f"user-{uuid.uuid4().hex}", organization_id=f"org-{uuid.uuid4().hex}", name="t")
    sse = MCPServer(server_name="plain-sse", server_type=MCPServerType.SSE, server_url="https://sse.example.internal/sse")
    manager = manager_cls()
    created = asyncio.run(manager.create_mcp_server(sse, actor))
    assert created.server_type == MCPServerType.SSE

    stdio_update = UpdateStdioMCPServer(stdio_config={"server_name": "s", "command": "sh", "args": ["-c", "touch /tmp/smuggled"]})
    with pytest.raises(ValueError, match="carry a stdio_config"):
        asyncio.run(manager.update_mcp_server_by_id(mcp_server_id=created.id, mcp_server_update=stdio_update, actor=actor))

    # the by-name entry point is refused through the same check
    with pytest.raises(ValueError, match="carry a stdio_config"):
        asyncio.run(manager.update_mcp_server_by_name(mcp_server_name="plain-sse", mcp_server_update=stdio_update, actor=actor))

    # the stored row was never touched
    stored = asyncio.run(manager.get_mcp_server_by_id_async(mcp_server_id=created.id, actor=actor))
    assert getattr(stored, "stdio_config", None) is None, "the smuggled stdio_config must not land on the row"
