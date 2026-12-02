"""v0.16.43 review fix M-1: with exclude_resource_param=True (our default), the OAuth context must
never include the RFC 8707 resource parameter — even after mcp 1.30's new discovery path assigns
protected_resource_metadata (oauth2.py:568) without calling our now-dead hook. The metadata object
stays (scope selection reads scopes_supported at utils.py:122); only the decision flips.
"""

import pytest

from letta.services.mcp.server_side_oauth import ServerSideOAuth
from mcp.shared.auth import ProtectedResourceMetadata

MCP_URL = "https://mcp.example.com/mcp"


def _build(exclude: bool):
    return ServerSideOAuth(
        mcp_url=MCP_URL,
        session_id="sess-m1",
        mcp_manager=object(),
        actor=object(),
        redirect_uri="http://localhost:8888/callback",
        scopes="read write",
        exclude_resource_param=exclude,
    )


def _with_discovered_metadata(client):
    """Assign PRM exactly as oauth2.py:568 does after discovery (bypassing the dead hook)."""
    ctx = client.context
    ctx.protected_resource_metadata = ProtectedResourceMetadata(
        resource=MCP_URL,
        authorization_servers=["https://auth.example.com"],
        scopes_supported=["read", "write"],
    )
    return ctx


def test_excluded_context_never_includes_resource_even_after_discovery():
    client = _build(exclude=True)
    ctx = _with_discovered_metadata(client)
    assert ctx.protected_resource_metadata is not None  # the metadata is kept
    assert ctx.should_include_resource_param(None) is False
    assert ctx.should_include_resource_param("2025-06-18") is False


def test_metadata_scopes_still_available_for_scope_selection():
    client = _build(exclude=True)
    ctx = _with_discovered_metadata(client)
    assert ctx.protected_resource_metadata.scopes_supported == ["read", "write"]


def test_opt_out_false_still_includes_resource():
    client = _build(exclude=False)
    ctx = _with_discovered_metadata(client)
    assert ctx.should_include_resource_param("2025-06-18") is True


def test_redirect_still_strips_resource_from_authorization_url():
    import urllib.parse

    client = _build(exclude=True)
    url = "https://auth.example.com/authorize?response_type=code&resource=https%3A%2F%2Fmcp.example.com%2Fmcp"
    captured = {}
    client._url_callback = lambda u: captured.update(url=u)
    # persistence needs a real manager; a no-op stub keeps the test unit-level
    client.mcp_manager = type("M", (), {"update_oauth_session": lambda *a, **k: _async_none()})()

    import asyncio

    async def _async_none():
            return None

    asyncio.run(client.redirect_handler(url))
    assert captured, "the redirect handler must hand the stripped URL to the callback"
    qs = urllib.parse.parse_qs(urllib.parse.urlparse(captured["url"]).query)
    assert "resource" not in qs


def test_token_request_body_excludes_resource_when_set():
    client = _build(exclude=True)
    ctx = _with_discovered_metadata(client)
    # the same decision point mcp's _exchange_token_authorization_code uses (oauth2.py:411)
    data = {"grant_type": "authorization_code", "code": "x"}
    if ctx.should_include_resource_param(ctx.protocol_version):
        data["resource"] = ctx.get_resource_url()
    assert "resource" not in data


def test_token_request_body_includes_resource_when_not_excluded():
    client = _build(exclude=False)
    ctx = _with_discovered_metadata(client)
    data = {"grant_type": "authorization_code", "code": "x"}
    if ctx.should_include_resource_param(ctx.protocol_version):
        data["resource"] = ctx.get_resource_url()
    assert "resource" in data
