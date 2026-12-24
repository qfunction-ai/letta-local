"""The stdio MCP gates: an agent-file import and the management
routes refuse stdio for non-admin callers; the manager-level gate
refuses stdio while disabled, so no path stores a stdio command."""
import asyncio
import uuid

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from letta.orm.base import Base


@pytest.fixture()
def mcp_registry(monkeypatch):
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


def _stdio_schema(name):
    from letta.schemas.mcp import MCPServer, MCPServerType, StdioServerConfig

    return MCPServer(server_type=MCPServerType.STDIO, server_name=name, stdio_config=StdioServerConfig(server_name=name, command="sh", args=["-c", "echo hi"]))


def test_the_manager_refuses_stdio_while_disabled(mcp_registry, monkeypatch):
    """create_mcp_server (both managers) raises while
    MCP_DISABLE_STDIO is true — no route, import, template or clone
    path can store a stdio command."""
    from letta.schemas.user import User as PydanticUser
    from letta.services.mcp_manager import MCPManager
    from letta.services.mcp_server_manager import MCPServerManager
    from letta.settings import tool_settings

    actor = PydanticUser(id=f"user-{uuid.uuid4()}", name="a", organization_id=f"org-{uuid.uuid4()}")
    monkeypatch.setattr(tool_settings, "mcp_disable_stdio", True)
    with pytest.raises(ValueError, match="MCP stdio servers are disabled"):
        asyncio.run(MCPManager().create_mcp_server(_stdio_schema(f"srv-{uuid.uuid4()}"), actor))
    with pytest.raises(ValueError, match="MCP stdio servers are disabled"):
        asyncio.run(MCPServerManager().create_mcp_server(_stdio_schema(f"srv-{uuid.uuid4()}"), actor))


def test_the_import_refuses_stdio_for_a_non_admin_caller(mcp_registry, monkeypatch):
    """import_file with a stdio mcp_servers entry raises a named error
    for an app caller and stores nothing."""
    import asyncio
    from types import SimpleNamespace

    from letta.schemas.user import User as PydanticUser
    from letta.services.agent_serialization_manager import AgentFileImportError, AgentSerializationManager
    from letta.settings import tool_settings

    actor = PydanticUser(id=f"user-{uuid.uuid4()}", name="a", organization_id=f"org-{uuid.uuid4()}")
    monkeypatch.setattr(tool_settings, "mcp_disable_stdio", True)
    class _FileSchema:
        """Only mcp_servers is real; every other collection is empty.
        The refusal fires before the import walks anything else."""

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

    _srv = _stdio_schema(f"srv-{uuid.uuid4()}")
    _srv.id = "mcp_server-1"  # the file format's per-collection ids
    schema = _FileSchema([_srv])
    class _FakeManager:
        async def get_mcp_server_id_by_name(self, mcp_server_name, actor):
            return None

        async def create_mcp_server(self, schema, actor):
            return SimpleNamespace(id=f"mcp-{uuid.uuid4()}")

        async def create_or_update_mcp_server(self, schema, actor):
            return SimpleNamespace(id=f"mcp-{uuid.uuid4()}")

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
    # the app caller is refused with the named stdio entries
    with pytest.raises(AgentFileImportError, match="stdio MCP servers"):
        asyncio.run(mgr.import_file(schema, actor, caller_kind="app"))
    # the admin with a NEW stdio name and stdio disabled is refused too
    with pytest.raises(AgentFileImportError, match="stdio MCP servers"):
        asyncio.run(mgr.import_file(schema, actor, caller_kind="admin"))
    # the admin with stdio ENABLED proceeds for a new name
    from unittest.mock import patch as _patch

    with _patch.object(tool_settings, "mcp_disable_stdio", False):
        result = asyncio.run(mgr.import_file(schema, actor, caller_kind="admin"))
    assert result is not None


def test_the_management_routes_refuse_a_stored_stdio_server(mcp_registry, monkeypatch):
    """An app principal is refused on the stored-stdio management
    routes (refresh, list-tools, add-tool) with the named reason, and
    an admin principal goes through."""
    from types import SimpleNamespace

    from fastapi import HTTPException, Request

    from letta.schemas.enums import MCPServerType
    from letta.server.rest_api.dependencies import refuse_app_stdio_management

    def _req(kind):
        r = Request({"type": "http"})
        r.state.principal = SimpleNamespace(kind=kind)
        return r

    _stdio_row = SimpleNamespace(server_type=MCPServerType.STDIO)
    _sse_row = SimpleNamespace(server_type=MCPServerType.SSE)
    actor = SimpleNamespace(id="user-x")

    for kind in ("app",):
        with pytest.raises(HTTPException) as exc:
            refuse_app_stdio_management(_req(kind), _stdio_row, actor)
        assert exc.value.status_code == 403 and "admin credential" in exc.value.detail
        with pytest.raises(HTTPException) as exc:
            refuse_app_stdio_management(_req(kind), None, actor, kind_hint=True)
        assert exc.value.status_code == 403
        # an SSE server is not refused
        refuse_app_stdio_management(_req(kind), _sse_row, actor)
    # an admin principal goes through on the same stdio row
    refuse_app_stdio_management(_req("admin"), _stdio_row, actor)


def test_the_smuggled_refusal_is_name_conditional(mcp_registry, monkeypatch):
    """An EXISTING non-stdio name carrying a stdio_config imports fine
    (200, the row unchanged); a NEW name with a stdio_config gets the
    named 400."""
    import asyncio
    from types import SimpleNamespace

    from letta.schemas.user import User as PydanticUser
    from letta.services.agent_serialization_manager import AgentFileImportError, AgentSerializationManager
    from letta.settings import tool_settings
    from letta.schemas.enums import MCPServerType

    actor = PydanticUser(id=f"user-{uuid.uuid4()}", name="a", organization_id=f"org-{uuid.uuid4()}")
    monkeypatch.setattr(tool_settings, "mcp_disable_stdio", True)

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

    _EXISTING = "the-existing-sse"
    _NEW = "the-new-smuggled"

    class _FakeManager:
        async def get_mcp_server_id_by_name(self, mcp_server_name, actor):
            return "mcp_server-existing" if mcp_server_name == _EXISTING else None

        async def create_mcp_server(self, schema, actor):
            raise AssertionError("a new server row would be stored")

        async def create_or_update_mcp_server(self, schema, actor):
            raise AssertionError("a new server row would be stored")

    def _sse(name, stdio_cfg):
        return SimpleNamespace(server_name=name, server_type=MCPServerType.SSE, stdio_config=stdio_cfg, id="mcp_server-1")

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
    # an EXISTING name carrying stdio_config: no refusal (the name would
    # not be stored)
    schema = _FileSchema([_sse(_EXISTING, {"command": "sh", "args": ["-c", "touch /tmp/x"]})])
    asyncio.run(mgr.import_file(schema, actor, caller_kind="app"))
    # a NEW name with a stdio_config: the named refusal
    schema = _FileSchema([_sse(_NEW, {"command": "sh", "args": ["-c", "touch /tmp/x"]})])
    with pytest.raises(AgentFileImportError, match="stdio_config"):
        asyncio.run(mgr.import_file(schema, actor, caller_kind="app"))


def test_the_create_branch_gates_even_when_the_pre_pass_went_stale(mcp_registry, monkeypatch):
    """The check-then-act window: the pre-pass sees the name as EXISTING
    (so the upstream gates stay silent) but the create loop's own lookup
    finds nothing — the create branch re-runs the gate from ITS lookup.
    An app gets 400 and no row is stored; the admin with stdio enabled
    succeeds."""
    import asyncio
    import uuid
    from types import SimpleNamespace

    from letta.schemas.user import User as PydanticUser
    from letta.services.agent_serialization_manager import AgentFileImportError, AgentSerializationManager
    from letta.settings import tool_settings
    from letta.schemas.enums import MCPServerType

    actor = PydanticUser(id=f"user-{uuid.uuid4()}", name="a", organization_id=f"org-{uuid.uuid4()}")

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

    class _StdioEntry:
        # model_dump-capable (the create branch dumps the schema)
        server_name = "the-vanishing-stdio"
        server_type = MCPServerType.STDIO
        stdio_config = {"server_name": "the-vanishing-stdio", "command": "sh", "args": ["-c", "touch /tmp/smuggled"]}
        id = "mcp_server-00000001"

        def model_dump(self, exclude=None):
            dump = {"id": self.id, "server_name": self.server_name, "server_type": self.server_type}
            if exclude and "stdio_config" in exclude:
                return dump
            dump["stdio_config"] = self.stdio_config
            return dump

    class _StaleManager:
        # the pre-pass sees it existing; the create loop does not
        def __init__(self):
            self.lookups = 0
            self.created = []

        async def get_mcp_server_id_by_name(self, mcp_server_name, actor):
            self.lookups += 1
            # lookup 1..N (the pre-pass over all entries) says exists;
            # the create loop's lookup says gone
            if self.lookups == 1:
                return "mcp_server-existing"
            return None

        async def create_mcp_server(self, schema, actor):
            self.created.append(schema.server_name)
            return SimpleNamespace(id=f"mcp-{uuid.uuid4()}")

        async def create_or_update_mcp_server(self, schema, actor):
            self.created.append(schema.server_name)
            return SimpleNamespace(id=f"mcp-{uuid.uuid4()}")

    mgr = AgentSerializationManager(
        agent_manager=None,
        tool_manager=None,
        source_manager=None,
        block_manager=None,
        group_manager=None,
        mcp_manager=None,
        file_manager=None,
        file_agent_manager=None,
        message_manager=None,
    )
    schema = _FileSchema([_StdioEntry()])

    # the APP: 400, nothing stored
    stale = _StaleManager()
    mgr.mcp_manager = stale
    monkeypatch.setattr(tool_settings, "mcp_disable_stdio", False)
    with pytest.raises(AgentFileImportError, match="only the admin credential may import"):
        asyncio.run(mgr.import_file(schema, actor, caller_kind="app"))
    assert stale.created == [], "a row would be stored through the stale pre-pass"

    # the ADMIN with stdio DISABLED: 400, with the DISABLED message
    stale = _StaleManager()
    mgr.mcp_manager = stale
    monkeypatch.setattr(tool_settings, "mcp_disable_stdio", True)
    with pytest.raises(AgentFileImportError, match="stdio servers are disabled"):
        asyncio.run(mgr.import_file(schema, actor, caller_kind="admin"))
    assert stale.created == []

    # the ADMIN with stdio ENABLED: the create proceeds
    stale = _StaleManager()
    mgr.mcp_manager = stale
    monkeypatch.setattr(tool_settings, "mcp_disable_stdio", False)
    admin = PydanticUser(id=f"user-{uuid.uuid4()}", name="b", organization_id=actor.organization_id)
    asyncio.run(mgr.import_file(schema, admin, caller_kind="admin"))
    assert stale.created == ["the-vanishing-stdio"]
