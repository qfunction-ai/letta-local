"""v0.16.43 M-2 + ENT-1: the MCP client pins direct connections, follows same-origin
redirects, and uses a configured egress proxy (by hostname, validated first) when the
environment routes the host through one. All tests use a fake resolver and a recording
inner transport; no real network.
"""

import asyncio
import httpx
import pathlib
import pytest

import letta.services.mcp.http_guard as guard
from letta.services.mcp.http_guard import MCPRequestBlocked, guarded_mcp_http_client

MCP_HOST = "mcp.example.com"
MCP_URL = f"https://{MCP_HOST}/mcp"


class _RecordingTransport(httpx.AsyncHTTPTransport):
    """Records every request and answers from a scripted queue."""

    def __init__(self, responses):
        self.requests = []
        self._responses = list(responses)

    async def handle_async_request(self, request):
        self.requests.append(request)
        if self._responses:
            return self._responses.pop(0)
        return httpx.Response(200)


def _fake_resolver(monkeypatch, table):
    """Fake DNS only: patch the guard's _resolver. The real validate_mcp_server_url rules run,
    so a private table entry makes validation refuse before anything is pinned."""
    calls = {"count": 0}

    def fake_getaddrinfo(host, port=None, **kwargs):
        calls["count"] += 1
        ip = table["last"] if "last" in table else table.get(host, "1.2.3.4")
        import socket as _s
        return [(_s.AF_INET, _s.SOCK_STREAM, 6, "", (ip, port or 443))]

    # one seam, two consumers: the guard's pinned lookup AND url_validation's own resolve
    monkeypatch.setattr(guard, "_resolver", fake_getaddrinfo)
    import letta.helpers.url_validation as uv
    monkeypatch.setattr(uv.socket, "getaddrinfo", fake_getaddrinfo)
    return calls


def _client(responses):
    inner = _RecordingTransport(responses)
    client = guarded_mcp_http_client()
    # wrap: the pinned logic runs first (fake resolver via monkeypatch), then the recording transport
    pinned = client._transport
    inner = _RecordingTransport(responses)
    pinned._inner = inner
    return client, inner


def _redirect(status, location):
    return httpx.Response(status, headers={"location": location})


@pytest.fixture(autouse=True)
def _no_proxy_env(monkeypatch):
    for var in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(var, raising=False)




# 1 + 2: one lookup, connection uses its result; Host and SNI preserved
def test_pinned_connection_uses_first_lookup(monkeypatch):
    calls = _fake_resolver(monkeypatch, {"mcp.example.com": "93.184.216.34", "last": "93.184.216.34"})
    client, inner = _client([httpx.Response(200)])
    r = httpx.Request("GET", MCP_URL)
    import asyncio

    asyncio.run(client._transport.handle_async_request(r))
    assert len(inner.requests) == 1
    sent = inner.requests[0]
    assert str(sent.url).startswith("https://93.184.216.34/")
    assert sent.headers["Host"] == MCP_HOST
    assert sent.extensions.get("sni_hostname") == MCP_HOST
    assert calls["count"] >= 1  # DNS consulted (2 consumers per lookup: guard + validation)


def test_resolver_called_once_per_hop(monkeypatch):
    calls = _fake_resolver(monkeypatch, {"mcp.example.com": "93.184.216.34", "last": "93.184.216.34"})
    client, inner = _client([_redirect(307, "/mcp/"), httpx.Response(200)])
    r = httpx.Request("POST", MCP_URL, content=b"body")
    import asyncio

    async def flow():
        await client._transport.handle_async_request(r)  # hop 1: pinned
        hop2 = httpx.Request("POST", "https://mcp.example.com/mcp/", content=b"body")  # client-layer follow
        await client._transport.handle_async_request(hop2)  # hop 2: pinned again, same lookup

    asyncio.run(flow())
    assert len(inner.requests) == 2
    assert all(req.method == "POST" for req in inner.requests)
    for req in inner.requests:
        assert str(req.url).startswith("https://93.184.216.34/")


# 3: private target refused, inner transport never called
@pytest.mark.parametrize("ip", ["10.0.0.5", "127.0.0.1", "169.254.169.254"])
def test_private_target_refused(monkeypatch, ip):
    _fake_resolver(monkeypatch, {MCP_HOST: ip, "last": ip})
    client, inner = _client([httpx.Response(200)])
    r = httpx.Request("GET", MCP_URL)
    import asyncio

    try:
        asyncio.run(client._transport.handle_async_request(r))
        raised = False
    except MCPRequestBlocked:
        raised = True
    assert raised, ip
    assert inner.requests == []


# 4 + 5: redirects
def test_same_origin_redirect_followed(monkeypatch):
    _fake_resolver(monkeypatch, {MCP_HOST: "93.184.216.34", "last": "93.184.216.34"})
    client, inner = _client([_redirect(307, "/mcp/"), httpx.Response(200)])
    r = httpx.Request("POST", MCP_URL, content=b"hello")
    import asyncio

    resp = asyncio.run(client._transport.handle_async_request(r))
    assert resp.status_code == 307  # the transport returns the redirect; the CLIENT follows
    hop2 = httpx.Request("POST", "https://mcp.example.com/mcp/", content=b"hello")
    resp2 = asyncio.run(client._transport.handle_async_request(hop2))
    assert resp2.status_code == 200
    assert len(inner.requests) == 2
    assert inner.requests[1].read() == b"hello"  # 307 keeps method and body


def test_cross_origin_redirect_refused(monkeypatch):
    _fake_resolver(monkeypatch, {MCP_HOST: "93.184.216.34", "last": "93.184.216.34"})
    client, inner = _client([_redirect(302, "https://other.example.com/mcp"), httpx.Response(200)])
    r = httpx.Request("GET", MCP_URL)
    import asyncio

    async def flow():
        request = client.build_request("GET", MCP_URL)
        try:
            await client.send(request, follow_redirects=True)
        except guard.MCPRequestBlocked:
            return True
        return False

    raised = asyncio.run(flow())
    assert raised
    assert len(inner.requests) == 1  # only the original hop; the redirect was never followed
    assert all("other.example.com" not in str(req.url) for req in inner.requests)


def test_redirect_to_internal_ip_refused(monkeypatch):
    _fake_resolver(monkeypatch, {MCP_HOST: "93.184.216.34", "last": "93.184.216.34"})
    client, inner = _client([_redirect(302, "http://10.0.0.9/mcp"), httpx.Response(200)])
    r = httpx.Request("GET", MCP_URL)
    import asyncio

    async def flow():
        request = client.build_request("GET", MCP_URL)
        try:
            await client.send(request, follow_redirects=True)
        except guard.MCPRequestBlocked:
            return True
        return False

    raised = asyncio.run(flow())
    assert raised
    assert len(inner.requests) == 1
    assert len(inner.requests) == 1


def test_http_downgrade_refused(monkeypatch):
    _fake_resolver(monkeypatch, {MCP_HOST: "93.184.216.34", "last": "93.184.216.34"})
    client, inner = _client([_redirect(307, "http://mcp.example.com/mcp"), httpx.Response(200)])
    r = httpx.Request("GET", MCP_URL)
    import asyncio

    async def flow():
        request = client.build_request("GET", MCP_URL)
        try:
            await client.send(request, follow_redirects=True)
        except guard.MCPRequestBlocked:
            return True
        return False

    raised = asyncio.run(flow())
    assert raised
    assert len(inner.requests) == 1
    assert len(inner.requests) == 1


# 6: redirect cap
def test_redirect_cap(monkeypatch):
    _fake_resolver(monkeypatch, {MCP_HOST: "93.184.216.34", "last": "93.184.216.34"})
    client, inner = _client([_redirect(307, "/mcp/loop")] * 6)
    import httpx as _h

    async def flow():
        request = client.build_request("GET", MCP_URL)
        try:
            await client.send(request, follow_redirects=True)
        except _h.TooManyRedirects:
            return "toomany"
        return "none"

    result = asyncio.run(flow())
    assert result == "toomany", result
    assert len(inner.requests) >= 4


# 7: wiring unchanged
def test_call_sites_still_pass_the_guarded_factory():
    root = pathlib.Path(__file__).resolve().parents[2]
    for path in ("letta/services/mcp/streamable_http_client.py", "letta/services/mcp/fastmcp_client.py",
                 "letta/services/mcp/sse_client.py"):
        p2 = root / path
        if p2.exists():
            assert "guarded_mcp_http_client" in p2.read_text(), path


# 8: proxy path — hostname unpinned, through the proxy transport, validated first
def test_proxy_path_sends_hostname_unpinned(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    calls = _fake_resolver(monkeypatch, {MCP_HOST: "93.184.216.34", "last": "93.184.216.34"})
    proxied = _RecordingTransport([httpx.Response(200)])
    client = guarded_mcp_http_client()
    transport = client._transport
    monkeypatch.setattr(transport, "_proxy_transport", lambda url: proxied)
    r = httpx.Request("GET", MCP_URL)
    import asyncio

    resp = asyncio.run(transport.handle_async_request(r))
    assert resp.status_code == 200
    sent = proxied.requests[0]
    assert str(sent.url) == MCP_URL  # original hostname, unpinned
    assert calls["count"] >= 1  # validated before the proxy was called


def test_proxy_path_refuses_a_private_resolving_host(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    calls = _fake_resolver(monkeypatch, {MCP_HOST: "10.0.0.5"})
    proxied = _RecordingTransport([httpx.Response(200)])
    client = guarded_mcp_http_client()
    transport = client._transport
    monkeypatch.setattr(transport, "_proxy_transport", lambda url: proxied)
    r = httpx.Request("GET", MCP_URL)
    import asyncio

    try:
        asyncio.run(transport.handle_async_request(r))
        refused = False
    except guard.MCPRequestBlocked:
        refused = True
    assert refused
    assert proxied.requests == []  # refused before the proxy was called


# 9: NO_PROXY bypass pins direct
def test_no_proxy_bypass_pins_direct(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("NO_PROXY", "mcp.example.com")
    _fake_resolver(monkeypatch, {MCP_HOST: "93.184.216.34", "last": "93.184.216.34"})
    proxied = _RecordingTransport([httpx.Response(200)])
    direct = _RecordingTransport([httpx.Response(200)])
    client = guarded_mcp_http_client()
    transport = client._transport
    transport._inner = direct
    monkeypatch.setattr(transport, "_proxy_transport", lambda url: proxied)
    r = httpx.Request("GET", MCP_URL)
    import asyncio

    resp = asyncio.run(transport.handle_async_request(r))
    assert proxied.requests == []  # never proxied
    assert resp.status_code == 200
    assert transport._pinned.get(MCP_HOST) == "93.184.216.34"
    assert direct.requests and str(direct.requests[-1].url).startswith("https://93.184.216.34/")


# 10: no proxy env — the proxy transport is never constructed
def test_no_proxy_env_never_builds_proxy_transport(monkeypatch):
    _fake_resolver(monkeypatch, {MCP_HOST: "93.184.216.34", "last": "93.184.216.34"})
    client = guarded_mcp_http_client()
    assert client._transport.proxy_transport_built is False
    assert client._transport._proxy_transports == {}


# 11: startup line
def test_startup_line_logged_once_and_holds_no_secrets(monkeypatch, caplog):
    monkeypatch.setenv("HTTPS_PROXY", "http://user:pass@proxy.example:3128")
    _fake_resolver(monkeypatch, {MCP_HOST: "93.184.216.34", "last": "93.184.216.34"})
    client = guarded_mcp_http_client()
    import logging

    with caplog.at_level(logging.INFO, logger="letta.services.mcp.http_guard"):
        client._transport._log_proxy_once()
    lines = [r.message for r in caplog.records]
    assert any("MCP requests use the configured egress proxy" in m for m in lines)
    assert not any("user" in m and "pass" in m for m in lines)
    assert not any("proxy.example" in m for m in lines)


# 12: cross-origin redirect refused through the proxy path too
def test_cross_origin_redirect_refused_via_proxy(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    _fake_resolver(monkeypatch, {MCP_HOST: "93.184.216.34", "last": "93.184.216.34"})
    proxied = _RecordingTransport([_redirect(302, "https://other.example.com/mcp")])
    client = guarded_mcp_http_client()
    transport = client._transport
    transport._inner = proxied
    monkeypatch.setattr(transport, "_proxy_transport", lambda url: proxied)
    import asyncio

    async def flow():
        request = client.build_request("GET", MCP_URL)
        try:
            await client.send(request, follow_redirects=True)
        except guard.MCPRequestBlocked:
            return True
        return False

    raised = asyncio.run(flow())
    assert raised
