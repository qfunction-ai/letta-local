"""I38-6 continuation: the bulk guard must NOT shadow the method's
session parameter. Regression test for the v31/v32 outage (tools table
silently empty because the upsert ran on the guard's closed session)."""

import inspect

from letta.services.tool_manager import ToolManager


class TestBulkGuardSession:
    def test_no_session_shadowing(self):
        """I38-5 regression: the bulk method must not open a db_registry
        session that shadows its `session` parameter (I46-2 removed the
        in-method guard, so any shadowing is a regression)."""
        src = inspect.getsource(ToolManager._bulk_upsert_postgresql)
        assert "db_registry.async_session()" not in src, (
            "the bulk method must not open its own session — shadowing the "
            "method's `session` parameter silently inserts nothing"
        )
        assert "await session.execute(upsert_stmt)" in src, (
            "the upsert must execute on the method's session parameter"
        )

    def test_import_policy_not_in_bulk(self):
        """I46-2: the import-overwrite policy must live in
        check_import_tool_overwrites, not in the bulk method."""
        src = inspect.getsource(ToolManager._bulk_upsert_postgresql)
        assert "Import refused" not in src, (
            "the bulk method must not carry the import-overwrite policy"
        )
        from letta.services.tool_manager import check_import_tool_overwrites
        assert callable(check_import_tool_overwrites)
