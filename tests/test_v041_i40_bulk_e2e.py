"""I40-1: end-to-end test of _bulk_upsert_postgresql with a session stub
that records execute(). Asserts:
- ON CONFLICT DO UPDATE when override is on
- ON CONFLICT DO NOTHING when override is off
- the statement executes on the OUTER session (I38-5 session shadowing)
This test would have caught the upsert_stmt deletion, the
pydantic_tools NameError, and the session-shadowing bug."""

import pytest
from unittest.mock import patch, MagicMock

from letta.services.tool_manager import ToolManager
from letta.schemas.tool import Tool as PydanticTool, ToolType


def _make_tool(name="t", tool_type=ToolType.EXTERNAL_MCP):
    import uuid
    return PydanticTool(
        id="tool-" + uuid.uuid4().hex[:8],
        name=name,
        description="t",
        source_code="def x(): pass",
        source_type="python",
        tool_type=tool_type,
        tags=[],
    )




class RecordingSession:
    """Records execute() calls; commit is a no-op."""

    def __init__(self):
        self.executed = []

    async def execute(self, stmt):
        self.executed.append(stmt)
        # minimal result stub for .scalar_one()/.scalars()
        m = MagicMock()
        m.scalar_one.return_value = "tool-fake"
        m.scalars.return_value = []
        return m

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class _FakeRegistry:
    """I41-2: hands out a SEPARATE recording session for the guard's
    db_registry.open, so session shadowing is DETECTABLE (if the upsert
    ran on the guard's session, outer.executed would miss the INSERT)."""

    def __init__(self, outer):
        self.outer = outer
        self.guard = RecordingSession()

    def async_session(self):
        guard = self.guard

        class _Ctx:
            async def __aenter__(self):
                return guard  # deliberately DIFFERENT from the outer session

            async def __aexit__(self, *a):
                return False

        return _Ctx()


class TestBulkUpsertEndToEnd:
    def _run(self, override, tool_types=(ToolType.EXTERNAL_MCP,)):
        import asyncio

        tools = [_make_tool(tool_type=t) for t in tool_types]
        tm = ToolManager()

        class FakeActor:
            id = "user-" + "0" * 8
            organization_id = "org-" + "0" * 8

        outer = RecordingSession()
        registry = _FakeRegistry(outer)

        with patch("letta.services.tool_manager.db_registry", registry):
            # also stub the post-fetch query (select(ToolModel) path)
            result = asyncio.run(tm._bulk_upsert_postgresql(outer, tools, FakeActor(), override_existing_tools=override))
        return outer, result

    def test_override_on_has_do_update(self):
        outer, _ = self._run(override=True)
        assert len(outer.executed) >= 2, "guard SELECT + upsert expected"
        # the UPSERT is the LAST statement (the first is the guard's SELECT)
        upserts = [e for e in outer.executed if "ON CONFLICT" in str(e.compile())]
        assert upserts, f"no upsert statement executed; executed={[str(e.compile())[:80] for e in outer.executed]}"
        assert "DO UPDATE" in str(upserts[0].compile())

    def test_override_off_has_do_nothing(self):
        outer, _ = self._run(override=False)
        ups = [e for e in outer.executed if "DO NOTHING" in str(e.compile())]
        assert ups, "no DO NOTHING upsert executed"
        assert "ON CONFLICT" in str(ups[0].compile())

    def test_executes_on_outer_session(self, monkeypatch=None):
        """I38-5 regression: the upsert must run on the session the method
        received, not a guard-opened session that's already closed."""
        outer, registry = self._run_with_registry(override=True)
        assert len(outer.executed) >= 1, "execute() must hit the OUTER session"
        # the ON CONFLICT INSERT must be on the OUTER session
        inserts_outer = [e for e in outer.executed if "INSERT INTO" in str(e.compile())]
        assert inserts_outer, "the INSERT must be on the outer session"
        # the guard's separate session must only have the SELECT
        inserts_guard = [e for e in registry.guard.executed if "INSERT INTO" in str(e.compile())]
        assert not inserts_guard, "the INSERT must NOT be on the guard session"
        assert any("SELECT" in str(e.compile()) for e in registry.guard.executed), (
            "the guard session should hold the hijack-check SELECT"
        )

    def _run_with_registry(self, override, tool_types=(ToolType.EXTERNAL_MCP,)):
        import asyncio

        tools = [_make_tool(tool_type=t) for t in tool_types]
        tm = ToolManager()

        class FakeActor:
            id = "user-" + "0" * 8
            organization_id = "org-" + "0" * 8

        outer = RecordingSession()
        registry = _FakeRegistry(outer)

        with patch("letta.services.tool_manager.db_registry", registry):
            result = asyncio.run(tm._bulk_upsert_postgresql(outer, tools, FakeActor(), override_existing_tools=override))
        return outer, registry
