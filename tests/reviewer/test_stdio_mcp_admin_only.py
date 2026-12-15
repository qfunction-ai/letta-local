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
    """The gate is type-agnostic: it fires on every stdio shape — the
    client config's `type` discriminator, the mcp-server API's
    `mcp_server_type`, the stored row's `server_type`/`stdio_config`,
    and the update wrappers — with the named 403 for an app."""
    import pytest
    from fastapi import HTTPException

    from letta.functions.mcp_client.types import StdioServerConfig as ClientStdio
    from letta.schemas.mcp import UpdateStdioMCPServer
    from letta.server.rest_api.dependencies import refuse_app_stdio_mcp
    from letta.services.mcp.types import StdioServerConfig as InternalStdio

    request = _AppRequest()
    shapes = (
        _stdio_config(),
        ClientStdio(server_name="x", command="uvx", args=["a"]),
        InternalStdio(server_name="x", command="uvx", args=["a"]),
        UpdateStdioMCPServer(stdio_config=ClientStdio(server_name="x", command="uvx", args=["a"])),
        SimpleNamespace(server_type="stdio", stdio_config=_stdio_config()),
    )
    for shape in shapes:
        with pytest.raises(HTTPException) as excinfo:
            refuse_app_stdio_mcp(request, shape)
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
    """Every wired surface references the gate in the committed source,
    and each has the http_request parameter the gate needs."""
    import inspect

    from letta.server.rest_api.routers.v1 import mcp_servers as _mcp, tools as _tools

    for fn in (
        _mcp.create_mcp_server,
        _mcp.update_mcp_server,
        _tools.add_mcp_server_to_config,
        _tools.test_mcp_server,
        _tools.connect_mcp_server,
        _tools.update_mcp_server,
    ):
        assert "refuse_app_stdio_mcp" in inspect.getsource(fn), fn.__name__
        assert "http_request" in inspect.signature(fn).parameters, fn.__name__


def test_the_notice_says_stdio_is_admin_only():
    from pathlib import Path

    notice = (Path(__file__).resolve().parents[2] / "plans" / "V016_44_CONSUMER_NOTICE.md").read_text()
    assert "stdio MCP" in notice and "admin" in notice
