"""I38-6 continuation: the bulk guard must NOT shadow the method's
session parameter. Regression test for the v31/v32 outage (tools table
silently empty because the upsert ran on the guard's closed session)."""

import inspect

from letta.services.tool_manager import ToolManager


class TestBulkGuardSession:
    def test_guard_uses_dedicated_session_var(self):
        """The guard block must use guard_session, not shadow `session`."""
        src = inspect.getsource(ToolManager._bulk_upsert_postgresql)
        assert "guard_session" in src, "the guard must use a dedicated session variable"
        # the guard must not open a session shadowing the parameter
        import re
        guard_block = src.split("if override_existing_tools:")[1].split("await session.execute")[0]
        assert "as session:" not in guard_block, (
            "the guard shadows the method's session parameter — the upsert "
            "would run on a closed session and silently insert nothing"
        )

    def test_upsert_uses_parameter_session(self):
        src = inspect.getsource(ToolManager._bulk_upsert_postgresql)
        assert "await session.execute(upsert_stmt)" in src, (
            "the upsert must execute on the method's session parameter"
        )
