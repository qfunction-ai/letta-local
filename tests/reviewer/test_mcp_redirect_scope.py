"""v0.16.42 R2S-6: MCP connections don't follow redirects, and every request URL is validated (reviewer-authored).

mcp 1.12.4 builds its HTTP client with follow_redirects=True and sends OAuth discovery, registration and token
requests through the same client (Interim-198 capture, 7304483287). A public MCP server or authorization server
could redirect the server's requests to an internal address. letta/services/mcp/http_guard.py provides the
client factory every MCP HTTP transport now uses: the SDK's client with redirects off and a request hook that
validates each request URL with the same rule as the configured server URL.

These tests drive the real factory with an httpx MockTransport (no network). IP-literal URLs avoid DNS.
"""

import asyncio
import pathlib

import httpx
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
PUBLIC = "http://93.184.215.14"  # a global IPv4 literal: no DNS lookup in validation


@pytest.fixture(autouse=True)
def _no_proxy_env(monkeypatch):
    # httpx mounts proxy transports from the environment; the tests replace the transport, so none may apply.
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)


def _guard():
    # imported here so that the RED run (before the module exists) reports failures, not a collection error
    from letta.services.mcp import http_guard

    return http_guard


def _client(handler, **kwargs):
    client = _guard().guarded_mcp_http_client(**kwargs)
    client._transport = httpx.MockTransport(handler)
    return client


def _run(coro):
    return asyncio.run(coro)


def test_internal_target_blocked_before_sending():
    seen = []

    async def go():
        async with _client(lambda r: seen.append(r) or httpx.Response(200)) as c:
            await c.get("http://169.254.169.254/latest/meta-data/")

    with pytest.raises(_guard().MCPRequestBlocked):
        _run(go())
    assert seen == []


@pytest.mark.parametrize("url", ["http://127.0.0.1:8283/v1/agents", "http://10.0.0.5/mcp", "http://[::1]/mcp"])
def test_private_targets_blocked(url):
    async def go():
        async with _client(lambda r: httpx.Response(200)) as c:
            await c.get(url)

    with pytest.raises(_guard().MCPRequestBlocked):
        _run(go())


def test_public_target_allowed():
    seen = []

    async def go():
        async with _client(lambda r: seen.append(str(r.url)) or httpx.Response(200, json={"ok": True})) as c:
            return await c.get(f"{PUBLIC}/mcp")

    assert _run(go()).status_code == 200
    assert seen == [f"{PUBLIC}/mcp"]


@pytest.mark.parametrize("location", ["http://169.254.169.254/latest/meta-data/", f"{PUBLIC}/elsewhere"])
def test_redirects_are_not_followed(location):
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(302, headers={"Location": location})

    async def go():
        async with _client(handler) as c:
            return await c.get(f"{PUBLIC}/mcp")

    response = _run(go())
    assert response.status_code == 302
    assert seen == [f"{PUBLIC}/mcp"], "only the original request may be sent"


def test_factory_keeps_headers_timeout_and_auth():
    auth = httpx.BasicAuth("u", "p")
    client = _guard().guarded_mcp_http_client(headers={"X-Test": "1"}, timeout=httpx.Timeout(7.0), auth=auth)
    try:
        assert client.follow_redirects is False
        assert client.headers["X-Test"] == "1"
        assert client.timeout.connect == 7.0
        assert client.auth is auth
    finally:
        _run(client.aclose())


def test_every_mcp_http_transport_uses_the_guarded_factory():
    fast = (ROOT / "letta/services/mcp/fastmcp_client.py").read_text()
    assert fast.count("httpx_client_factory=guarded_mcp_http_client") == 2  # SSE and Streamable HTTP
    for name in ("sse_client.py", "streamable_http_client.py"):
        src = (ROOT / "letta/services/mcp" / name).read_text()
        assert src.count("httpx_client_factory=guarded_mcp_http_client") == 2, name  # with and without OAuth
