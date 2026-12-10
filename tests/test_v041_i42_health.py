"""I42-1 (rewritten for ): /v1/health/ returns the coarse set —
status, version, secure_mode, encryption, sandbox_enforced — and none of
the detail fields that moved to GET /v1/admin/posture. Calling the route
(not importing it) since the earlier AttributeError only fired at request
time."""

import asyncio


class TestHealthRoute:
    def test_check_health_direct(self):
        from letta.server.rest_api.routers.v1.health import check_health

        result = asyncio.run(check_health())
        data = result.model_dump()
        assert result.status == "ok"
        assert set(data.keys()) == {
            "version",
            "status",
            "secure_mode",
            "encryption",
            "sandbox_enforced",
        }
        assert isinstance(data["secure_mode"], bool)
        assert isinstance(data["encryption"], bool)
        assert isinstance(data["sandbox_enforced"], bool)
        for moved in (
            "sandbox_executor",
            "allow_unsandboxed",
            "landlock_abi",
            "landlock_net_rules_enforced",
            "audit_write_failures",
            "sandbox_reduced_isolation",
        ):
            assert moved not in data, f"{moved} moved to /v1/admin/posture"
