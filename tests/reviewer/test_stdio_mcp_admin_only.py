"""Stdio MCP is admin-only: creating, updating, testing or connecting
a stdio config needs the admin principal — apps get a named 403. SSE
and streamable-HTTP stay app-scoped."""

import uuid
from types import SimpleNamespace


class _AppRequest:
    def __init__(self, kind="app"):
        self.state = SimpleNamespace(principal=SimpleNamespace(kind=kind, app_id="app-x", credential_id="cred-x"))


def _stdio_config():
    from letta.services.mcp.types import StdioServerConfig

    return StdioServerConfig(server_name=f"local-{uuid.uuid4().hex[:6]}", command="uvx", args=["some-mcp"])


def _sse_config():
    from letta.services.mcp.types import SSEServerConfig

    return SSEServerConfig(server_name=f"remote-{uuid.uuid4().hex[:6]}", server_url="https://mcp.example.com/sse")


def test_an_app_cannot_create_or_test_a_stdio_server():
    """The gate refuses an app's stdio config with the named reason on
    every surface the helper guards."""
    import pytest
    from fastapi import HTTPException

    from letta.server.rest_api.dependencies import refuse_app_stdio_mcp

    request = _AppRequest()
    for label in ("create", "update", "test", "connect"):
        with pytest.raises(HTTPException) as excinfo:
            refuse_app_stdio_mcp(request, _stdio_config())
        assert excinfo.value.status_code == 403
        assert "admin" in excinfo.value.detail and "stdio" in excinfo.value.detail


def test_an_app_can_still_touch_sse_and_http_servers():
    """SSE and streamable-HTTP stay app-scoped: the gate passes them."""
    from letta.server.rest_api.dependencies import refuse_app_stdio_mcp

    request = _AppRequest()
    refuse_app_stdio_mcp(request, _sse_config())  # no raise


def test_the_admin_is_not_subject_to_the_gate():
    from letta.server.rest_api.dependencies import refuse_app_stdio_mcp

    refuse_app_stdio_mcp(_AppRequest(kind="admin"), _stdio_config())  # no raise


def test_the_wired_routes_carry_the_gate():
    """All four wired surfaces reference the gate in the committed
    source, and each has the http_request parameter the gate needs."""
    import inspect

    from letta.server.rest_api.routers.v1 import mcp_servers as _mcp
    from letta.server.rest_api.routers.v1 import tools as _tools

    for fn in (_mcp.create_mcp_server, _mcp.update_mcp_server, _tools.add_mcp_server_to_config, _tools.test_mcp_server):
        assert "refuse_app_stdio_mcp" in inspect.getsource(fn), fn.__name__
        assert "http_request" in inspect.signature(fn).parameters, fn.__name__


def test_the_notice_says_stdio_is_admin_only():
    from pathlib import Path

    notice = (Path(__file__).resolve().parents[2] / "plans" / "V016_44_CONSUMER_NOTICE.md").read_text()
    assert "stdio MCP" in notice and "admin" in notice
