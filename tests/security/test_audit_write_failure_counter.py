"""The audit-write-failure counter increments even when the audit call
carries the now-required attribution — the fail-open path still counts."""

import asyncio
from unittest import mock


def test_audit_write_failure_counter_increments():
    import letta.security.audit as audit_mod
    from letta.security.audit import Attribution, get_audit_write_failures

    before = get_audit_write_failures()
    broken_logger = mock.MagicMock()
    broken_logger.log = mock.AsyncMock(side_effect=RuntimeError("db down"))

    async def _call():
        await audit_mod.audit_log(
            broken_logger, "agent-1", None, "tool_executed", {}, None, None, "test",
            attribution=Attribution.NO_API_PRINCIPAL,
        )

    asyncio.run(_call())  # must not raise (fail-open)
    assert get_audit_write_failures() == before + 1
