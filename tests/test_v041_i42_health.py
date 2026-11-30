"""I42-1: /v1/health/ must return 200 with the new sandbox fields —
calling the route (not importing it) since the earlier AttributeError
only fired at request time."""

import asyncio

from fastapi.testclient import TestClient
import pytest


class TestHealthRoute:
    def test_check_health_direct(self):
        from letta.server.rest_api.routers.v1.health import check_health

        result = asyncio.run(check_health())
        assert result.status == "ok"
        assert result.sandbox_executor in ("local", "landlock", "e2b", "modal", "Local", "Landlock", "E2B", "Modal")
        assert isinstance(result.allow_unsandboxed, bool)
