import asyncio
import unittest.mock

import pytest

"""A tool name is a Python identifier, and the grant hash covers the
tool's identity.

The tool name is interpolated into the sandbox call line
(`tool.name(...)` in generated source), so a name that is not a Python
identifier is refused at every write path, and the generation layer
refuses to build the line. Renaming a tool or changing its schemas
voids its network grant, with the audit event.
"""


from letta.schemas.tool import ToolCreate, ToolUpdate


def test_mcp_style_names_accepted_on_create_models():
    """MCP and Composio tools never reach the sandbox call line, so
    hyphenated names pass the write models; the manager enforces the
    rule only for the sandbox tool types."""
    from letta.constants import MCP_TOOL_TAG_NAME_PREFIX

    t = ToolCreate(source_code="def x(): pass", source_type="python", json_schema={"name": "read-file"},
                   tags=[f"{MCP_TOOL_TAG_NAME_PREFIX}:docs"])
    assert t.json_schema["name"] == "read-file"


@pytest.fixture()
def registry():
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
    from sqlalchemy.orm import sessionmaker

    from letta.orm.base import Base

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def _make():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_make())
    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    class _FakeRegistry:
        _current = None

        def __init__(self, engine):
            self.engine = engine
            self.async_session_factory = factory

        @staticmethod
        def async_session():
            return factory()

    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    # bind EVERY module-level name the managers read at call time: a
    # combined-session run order otherwise routes some paths to the
    # real (Postgres) registry depending on which test ran first
    patches = [
        unittest.mock.patch("letta.server.db.db_registry", fake),
        unittest.mock.patch("letta.services.tool_manager.db_registry", fake),
        unittest.mock.patch("letta.services.user_manager.db_registry", fake),
        unittest.mock.patch("letta.security.agent_security.db_registry", fake, create=True),
        unittest.mock.patch("letta.services.organization_manager.db_registry", fake),
        unittest.mock.patch("letta.services.sandbox_config_manager.db_registry", fake),
    ]
    for _p in patches:
        _p.start()
    try:
        yield engine
    finally:
        for _p in patches:
            _p.stop()
    _FakeRegistry._current = None
    asyncio.run(engine.dispose())


def test_typescript_call_line_refuses_a_non_identifier():
    """The TypeScript generator interpolates the name into the generated
    script — the same refusal as the Python generator."""
    from letta.services.tool_sandbox.typescript_generator import generate_typescript_execution_script

    with pytest.raises(ValueError) as e:
        generate_typescript_execution_script(
            tool_name="read-file",
            tool_source_code="export function readFile(x: string): string { return x; }",
            args={"x": "v"},
            json_schema={"name": "read-file", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}},
        )
    assert "JavaScript identifier" in str(e.value)


def test_typescript_call_line_accepts_an_identifier():
    from letta.services.tool_sandbox.typescript_generator import generate_typescript_execution_script

    script = generate_typescript_execution_script(
        tool_name="read_file",
        tool_source_code="export function read_file(x: string): string { return x; }",
        args={"x": "v"},
        json_schema={"name": "read_file", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}},
    )
    assert "read_file(" in script


def test_mcp_wrapper_source_sanitizes_the_name():
    """The MCP wrapper's def line is sanitized to an identifier — the
    source is never executed, so no tool is refused."""
    from letta.functions.helpers import generate_mcp_tool_wrapper

    wrapper_name, source = generate_mcp_tool_wrapper("read-file")
    assert wrapper_name == "read_file"
    assert "def read_file(**kwargs):" in source


def test_manager_enforces_the_rule_for_custom_and_not_for_mcp(registry):
    """The manager is where tool_type is known: a CUSTOM tool named
    read-file is refused; the same MCP tool name creates fine (its
    wrapper source is sanitized, never executed)."""
    import asyncio

    # unique ids: a fixed id collides with rows another test in the
    # same session may have seeded (order dependence)
    import uuid as _uuid

    from letta.schemas.tool import Tool as PydanticTool, ToolCreate, ToolType
    from letta.schemas.user import User as PydanticUser
    from letta.services.tool_manager import ToolManager

    actor = PydanticUser(id=f"user-{_uuid.uuid4().hex}", organization_id=f"org-{_uuid.uuid4().hex}", name="t")
    manager = ToolManager()

    async def body():
        custom = PydanticTool(
            tool_type=ToolType.CUSTOM,
            description="x",
            source_code="def x(): pass",
            source_type="python",
            json_schema={"name": "read-file", "parameters": {"properties": {}}},
        )
        with pytest.raises(Exception) as e:
            await manager.create_tool_async(pydantic_tool=custom, actor=actor)
        assert "Python identifier" in str(e.value)

        mcp = ToolCreate.from_mcp("docs", type("MT", (), {"name": "read-file", "description": "d", "inputSchema": {"type": "object", "properties": {}}, "health": None})())
        # the MCP sync callers set the name from the schema (tool_manager
        # ~568) — mirror that here
        created = await manager.create_tool_async(
            pydantic_tool=PydanticTool(
                tool_type=ToolType.EXTERNAL_MCP,
                name=mcp.json_schema["name"],
                **mcp.model_dump(exclude_none=True),
            ),
            actor=actor,
        )
        return created

    created = asyncio.run(body())
    assert created.name == "read-file"


def test_good_names_accepted():
    ToolCreate(source_code="def fine_name(): pass", source_type="python")
    ToolUpdate(json_schema={"name": "fine_name2"})


def test_base_refuses_non_identifier_name_at_generation():
    """The call-line generator refuses a non-identifier name even when
    the object was built without the schema validation."""
    from letta.services.tool_sandbox.base import AsyncToolSandboxBase as SandboxToolExecutorBase

    tool = type("T", (), {})()
    tool.name = "not-an-identifier"
    tool.source_code = "def not_an_identifier(): pass"
    tool.args_json_schema = {"properties": {}}
    class _H(SandboxToolExecutorBase):
        async def run(self, *a, **k):
            raise NotImplementedError

    harness = _H.__new__(_H)
    harness.tool = tool
    harness.inject_agent_state = False
    harness.inject_agent_id = False
    harness.args = {}
    with pytest.raises(ValueError) as e:
        harness.invoke_function_call()
    assert "Python identifier" in str(e.value)


def test_grant_hash_covers_identity():
    """The ORM row and its to_pydantic() hash identically, and a rename
    or a schema change changes the hash."""
    from letta.orm.app_security_managers import ToolNetworkGrantManager
    from letta.orm.tool import Tool as ORMLTool

    def _orm(**over):
        row = ORMLTool(
            id="tool-00000000-0000-0000-0000-000000000001",
            name="probe_tool",
            tool_type="custom",
            source_code="def probe_tool(): pass",
            source_type="python",
            json_schema={"name": "probe_tool"},
            args_json_schema={"name": "probe_tool"},
            description="x",
            return_char_limit=8000,
            tags=[],
        )
        for k, v in over.items():
            setattr(row, k, v)
        return row

    base_row = _orm()
    base_hash = ToolNetworkGrantManager.compute_grant_hash(base_row)

    # the same data through to_pydantic hashes identically
    model = base_row.to_pydantic()
    assert ToolNetworkGrantManager.compute_grant_hash(model) == base_hash

    # a rename changes the hash
    assert ToolNetworkGrantManager.compute_grant_hash(_orm(name="renamed_tool")) != base_hash

    # a json_schema change changes the hash
    assert ToolNetworkGrantManager.compute_grant_hash(_orm(json_schema={"name": "probe_tool", "x": 1})) != base_hash

    # an args_json_schema change changes the hash
    assert ToolNetworkGrantManager.compute_grant_hash(_orm(args_json_schema={"name": "probe_tool", "y": 2})) != base_hash


