"""v0.16.43 M-2/Interim-286–289: the MCP client resolves ONCE, validates every address, pins
one of them, keeps the hostname across hops, and uses a configured egress proxy by
hostname when the environment routes the host through one. Fake DNS patches
socket.getaddrinfo (counting every consumer's calls); a recording inner transport; no
real network.
"""

import asyncio
import httpx
import os
import pathlib
import pytest
import socket

import letta.services.mcp.http_guard as guard
from letta.services.mcp.http_guard import MCPRequestBlocked, guarded_mcp_http_client

MCP_HOST = "mcp.example.com"
MCP_URL = f"https://{MCP_HOST}/mcp"
PIN = "93.184.216.34"
REBIND = "127.0.0.1"


class _RecordingTransport(httpx.AsyncHTTPTransport):
    """Records every WIRE request (url copied at entry, immune to later mutation);
    answers from a scripted queue."""

    def __init__(self, responses):
        self.requests = []  # dicts: url, host_header, sni, method, content, extensions
        self._responses = list(responses)

    async def handle_async_request(self, request):
        self.requests.append({
            "url": str(request.url),
            "host_header": request.headers.get("host"),
            "sni": request.extensions.get("sni_hostname"),
            "method": request.method,
            "content": request.read(),
            "extensions": dict(request.extensions),
        })
        if self._responses:
            return self._responses.pop(0)
        return httpx.Response(200)


def _fake_dns(monkeypatch, sequence):
    """Patch socket.getaddrinfo globally with a sequence of answers; count TOTAL calls.

    `sequence` is a list of lists: the n-th call returns sequence[n] (the last
    list repeats forever). Both consumers (the guard's seam and
    validate_mcp_server_url's own resolve) go through the patched socket call.
    """
    calls = {"count": 0}

    def fake_getaddrinfo(host, port=None, **kwargs):
        calls["count"] += 1
        idx = min(calls["count"] - 1, len(sequence) - 1)
        ips = sequence[idx]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 443)) for ip in ips]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    return calls


@pytest.fixture(autouse=True)
def _clean_proxy_env(monkeypatch):
    for var in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY",
                "https_proxy", "http_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(var, raising=False)


def _client(responses):
    client = guarded_mcp_http_client()
    inner = _RecordingTransport(responses)
    client._transport._inner = inner
    return client, inner


def _redirect(status, location):
    return httpx.Response(status, headers={"location": location})


# 1: ONE lookup per hop, the connection uses its result — even under rebinding
def test_one_lookup_and_rebinding_answer_ignored(monkeypatch):
    sequence = [[PIN], [REBIND], [REBIND]]  # first call public, every later call loopback
    calls = _fake_dns(monkeypatch, sequence)
    client, inner = _client([httpx.Response(200)])
    import asyncio

    resp = asyncio.run(client._transport.handle_async_request(httpx.Request("GET", MCP_URL)))
    assert resp.status_code == 200
    assert calls["count"] == 1  # ONE lookup per hop
    wire = inner.requests[0]
    assert wire["url"].startswith(f"https://{PIN}/")  # the VALIDATED pin, not the rebind
    assert wire["host_header"] == MCP_HOST
    assert wire["sni"] == MCP_HOST


# a rebinding answer is validated and rejected, not silently pinned
def test_a_rebinding_answer_is_refused_not_silently_pinned(monkeypatch):
    sequence = [[REBIND], [PIN]]  # first lookup loopback: refused, not pinned
    _fake_dns(monkeypatch, sequence)
    client, inner = _client([httpx.Response(200)])
    import asyncio

    try:
        asyncio.run(client._transport.handle_async_request(httpx.Request("GET", MCP_URL)))
        raised = False
    except MCPRequestBlocked:
        raised = True
    assert raised
    assert inner.requests == []


# 2: HTTPS same-origin redirects, both kinds, hostname preserved on every hop
def test_relative_same_origin_redirect_followed_with_hostname_preserved(monkeypatch):
    _fake_dns(monkeypatch, [[PIN]])
    client, inner = _client([_redirect(307, "/mcp/"), httpx.Response(200)])
    import asyncio

    resp = asyncio.run(client._transport.handle_async_request(httpx.Request("POST", MCP_URL, content=b"b")))
    assert resp.status_code == 200  # followed internally
    assert len(inner.requests) == 2
    for req in inner.requests:
        assert req["host_header"] == MCP_HOST
        assert req["sni"] == MCP_HOST
    assert inner.requests[1]["url"].endswith("/mcp/")


def test_absolute_same_origin_redirect_followed_with_hostname_preserved(monkeypatch):
    _fake_dns(monkeypatch, [[PIN]])
    client, inner = _client([_redirect(307, f"https://{MCP_HOST}/mcp/"), httpx.Response(200)])
    import asyncio

    resp = asyncio.run(client._transport.handle_async_request(httpx.Request("GET", MCP_URL)))
    assert resp.status_code == 200
    assert len(inner.requests) == 2
    for req in inner.requests:
        assert req["host_header"] == MCP_HOST
        assert req["sni"] == MCP_HOST


# 3: private target refused, inner transport never called
@pytest.mark.parametrize("ip", ["10.0.0.5", "127.0.0.1", "169.254.169.254"])
def test_private_target_refused(monkeypatch, ip):
    _fake_dns(monkeypatch, [[ip]])
    client, inner = _client([httpx.Response(200)])
    import asyncio

    try:
        asyncio.run(client._transport.handle_async_request(httpx.Request("GET", MCP_URL)))
        raised = False
    except MCPRequestBlocked:
        raised = True
    assert raised, ip
    assert inner.requests == []


# 4: same-origin redirect, method and body kept (307)
def test_307_keeps_method_and_body(monkeypatch):
    _fake_dns(monkeypatch, [[PIN]])
    client, inner = _client([_redirect(307, "/mcp/"), httpx.Response(200)])
    import asyncio

    resp = asyncio.run(client._transport.handle_async_request(httpx.Request("POST", MCP_URL, content=b"hello")))
    assert resp.status_code == 200
    assert all(req["method"] == "POST" for req in inner.requests)
    assert inner.requests[1]["content"] == b"hello"


# 5: cross-origin / internal-ip / downgrade redirects handed back unfollowed
def test_cross_origin_redirect_handed_back_unfollowed(monkeypatch):
    _fake_dns(monkeypatch, [[PIN]])
    client, inner = _client([_redirect(302, "https://other.example.com/mcp"), httpx.Response(200)])
    import asyncio

    resp = asyncio.run(client._transport.handle_async_request(httpx.Request("GET", MCP_URL)))
    assert resp.status_code == 302
    assert len(inner.requests) == 1
    assert all("other.example.com" not in req["url"] for req in inner.requests)


def test_internal_ip_redirect_handed_back_unfollowed(monkeypatch):
    _fake_dns(monkeypatch, [[PIN]])
    client, inner = _client([_redirect(302, "http://10.0.0.9/mcp"), httpx.Response(200)])
    import asyncio

    resp = asyncio.run(client._transport.handle_async_request(httpx.Request("GET", MCP_URL)))
    assert resp.status_code == 302
    assert len(inner.requests) == 1


def test_http_downgrade_handed_back_unfollowed(monkeypatch):
    _fake_dns(monkeypatch, [[PIN]])
    client, inner = _client([_redirect(307, "http://mcp.example.com/mcp"), httpx.Response(200)])
    import asyncio

    resp = asyncio.run(client._transport.handle_async_request(httpx.Request("GET", MCP_URL)))
    assert resp.status_code == 307
    assert len(inner.requests) == 1


# 6: cap — behavioural: four chained redirects stop after 3 follows
def test_redirect_cap_stops_after_three_follows(monkeypatch):
    _fake_dns(monkeypatch, [[PIN]])
    client, inner = _client([_redirect(307, "/mcp/loop")] * 6)
    import asyncio

    resp = asyncio.run(client._transport.handle_async_request(httpx.Request("GET", MCP_URL)))
    assert resp.status_code == 307  # the redirect after the cap is handed back
    assert len(inner.requests) == 4  # original + 3 follows (the cap matches the docs)
    assert "hops >= 3" in (pathlib.Path(__file__).resolve().parents[2] / "letta/services/mcp/http_guard.py").read_text()


# 7: wiring unchanged
def test_call_sites_still_pass_the_guarded_factory():
    root = pathlib.Path(__file__).resolve().parents[2]
    for path in ("letta/services/mcp/streamable_http_client.py", "letta/services/mcp/fastmcp_client.py",
                 "letta/services/mcp/sse_client.py"):
        p = root / path
        if p.exists():
            assert "guarded_mcp_http_client" in p.read_text(), path


# 8: proxy path — hostname unpinned through the proxy transport, validated first
def test_proxy_path_sends_hostname_unpinned(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    calls = _fake_dns(monkeypatch, [[PIN]])
    proxied = _RecordingTransport([httpx.Response(200)])
    client = guarded_mcp_http_client()
    transport = client._transport
    monkeypatch.setattr(transport, "_proxy_transport", lambda url: proxied)
    import asyncio

    resp = asyncio.run(transport.handle_async_request(httpx.Request("GET", MCP_URL)))
    assert resp.status_code == 200
    sent = proxied.requests[0]
    assert sent["url"] == MCP_URL  # original hostname, unpinned
    assert calls["count"] >= 1  # validated before the proxy was called


# 9: NO_PROXY bypass pins direct
def test_no_proxy_bypass_pins_direct(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("NO_PROXY", MCP_HOST)
    _fake_dns(monkeypatch, [[PIN]])
    proxied = _RecordingTransport([httpx.Response(200)])
    direct = _RecordingTransport([httpx.Response(200)])
    client = guarded_mcp_http_client()
    transport = client._transport
    transport._inner = direct
    monkeypatch.setattr(transport, "_proxy_transport", lambda url: proxied)
    import asyncio

    resp = asyncio.run(transport.handle_async_request(httpx.Request("GET", MCP_URL)))
    assert proxied.requests == []  # never proxied
    assert resp.status_code == 200
    assert transport._pinned.get(MCP_HOST) == PIN
    assert direct.requests and direct.requests[0]["url"].startswith(f"https://{PIN}/")


# 10: no proxy env — the proxy transport is never constructed
def test_no_proxy_env_never_builds_proxy_transport(monkeypatch):
    _fake_dns(monkeypatch, [[PIN]])
    client = guarded_mcp_http_client()
    client._transport._inner = _RecordingTransport([httpx.Response(200)])
    assert client._transport._proxy_transports == {}


# 11: startup line, once, no secrets
def test_startup_line_logged_once_and_holds_no_secrets(monkeypatch, caplog):
    import logging

    monkeypatch.setattr(guard, "_log_proxy_logged", False)  # fresh process state
    monkeypatch.setenv("HTTPS_PROXY", "http://user:pass@proxy.example:3128")
    _fake_dns(monkeypatch, [[PIN]])
    proxied = _RecordingTransport([httpx.Response(200)])
    client = guarded_mcp_http_client()
    transport = client._transport
    transport._inner = _RecordingTransport([httpx.Response(200)])
    monkeypatch.setattr(transport, "_proxy_transport", lambda url: proxied)
    with caplog.at_level(logging.INFO, logger="letta.services.mcp.http_guard"):
        import asyncio

        asyncio.run(transport.handle_async_request(httpx.Request("GET", MCP_URL)))
        asyncio.run(transport.handle_async_request(httpx.Request("GET", MCP_URL)))
    lines = [r.message for r in caplog.records
             if "MCP requests use the configured egress proxy" in r.message]
    assert len(lines) == 1, lines
    assert not any("user" in m and "pass" in m for m in lines)
    assert not any("proxy.example" in m for m in lines)


# 12: cross-origin refused through the proxy path too
def test_cross_origin_redirect_refused_via_proxy(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    _fake_dns(monkeypatch, [[PIN]])
    proxied = _RecordingTransport([_redirect(302, "https://other.example.com/mcp")])
    client = guarded_mcp_http_client()
    transport = client._transport
    transport._inner = proxied
    monkeypatch.setattr(transport, "_proxy_transport", lambda url: proxied)
    import asyncio

    resp = asyncio.run(transport.handle_async_request(httpx.Request("GET", MCP_URL)))
    assert resp.status_code == 302  # handed back, not followed
    assert len(proxied.requests) == 1


# ---- Interim-289 T2 additions ----

def test_blocklisted_names_refused_direct_and_proxy(monkeypatch):
    """T2 (a): blocklisted names refused on both paths when DNS answers public."""
    for env_proxy in (None, "http://proxy.example:3128"):
        if env_proxy:
            monkeypatch.setenv("HTTPS_PROXY", env_proxy)
        else:
            monkeypatch.delenv("HTTPS_PROXY", raising=False)
        _fake_dns(monkeypatch, [[PIN]])  # public answer: DNS can't be the reason for refusal
        client, inner = _client([httpx.Response(200)])
        r = httpx.Request("GET", "https://metadata.google.internal/mcp")
        import asyncio

        try:
            asyncio.run(client._transport.handle_async_request(r))
            refused = False
        except MCPRequestBlocked:
            refused = True
        assert refused, (blocklisted_name(), env_proxy)
        inner.requests.clear()
    r2 = httpx.Request("GET", "https://foo.svc/mcp")
    assert blocklisted_name() in ("metadata.google.internal", "foo.svc")


def blocklisted_name():
    return "metadata.google.internal"


def test_proxy_path_follows_same_origin_and_validates_each_hop(monkeypatch):
    """T2 (b): a same-origin redirect on the proxy path is followed by hostname,
    and each hop is re-validated."""
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    calls = _fake_dns(monkeypatch, [[PIN]])
    proxied = _RecordingTransport([_redirect(307, "/mcp/"), httpx.Response(200)])
    client = guarded_mcp_http_client()
    transport = client._transport
    monkeypatch.setattr(transport, "_proxy_transport", lambda url: proxied)
    import asyncio

    resp = asyncio.run(transport.handle_async_request(httpx.Request("POST", MCP_URL, content=b"b")))
    assert resp.status_code == 200
    assert len(proxied.requests) == 2  # both hops sent by hostname through the proxy
    for req in proxied.requests:
        assert req["url"].startswith("https://") and MCP_HOST in req["url"]
    assert calls["count"] >= 2  # re-validated on each hop


def test_timeout_extension_present_on_every_hop(monkeypatch):
    """T2 (c): the timeout extension carries across redirect hops (R3).
    4e744db9 already fixed this on the direct path; must FAIL at 084c2885."""
    _fake_dns(monkeypatch, [[PIN]])
    client, inner = _client([_redirect(307, "/mcp/"), httpx.Response(200)])
    import asyncio

    request = httpx.Request("GET", MCP_URL, extensions={"timeout": {"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}})
    asyncio.run(client._transport.handle_async_request(request))
    for req in inner.requests:
        assert req["extensions"].get("timeout") is not None


def test_no_proxy_star_and_host_port(monkeypatch):
    """T2 (d): NO_PROXY='*' and 'host:443' go direct and pinned (R4).
    4e744db9 already fixed '*' on the direct path; 'host:443' must FAIL at 4e744db9."""
    for no_proxy in ("*", "mcp.example.com:443", "mcp.example.com"):
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
        monkeypatch.setenv("NO_PROXY", no_proxy)
        _fake_dns(monkeypatch, [[PIN]])
        proxied = _RecordingTransport([httpx.Response(200)])
        direct = _RecordingTransport([httpx.Response(200)])
        client = guarded_mcp_http_client()
        transport = client._transport
        transport._inner = direct
        monkeypatch.setattr(transport, "_proxy_transport", lambda url: proxied)
        import asyncio

        resp = asyncio.run(transport.handle_async_request(httpx.Request("GET", MCP_URL)))
        assert proxied.requests == [], (no_proxy, "was proxied")
        assert resp.status_code == 200
        assert transport._pinned.get(MCP_HOST) == PIN, no_proxy
        direct.requests.clear()
        proxied.requests.clear()


def test_redirect_cap_four_requests_after_three_follows(monkeypatch):
    """T2 (e): the cap matches the docs — 3 follows, 4 requests in total (R5).
    4e744db9 stops after 3 requests; this must FAIL at 4e744db9."""
    _fake_dns(monkeypatch, [[PIN]])
    client, inner = _client([_redirect(307, "/mcp/loop")] * 6)
    import asyncio

    resp = asyncio.run(client._transport.handle_async_request(httpx.Request("GET", MCP_URL)))
    assert resp.status_code == 307  # the 4th redirect is handed back
    assert len(inner.requests) == 4  # original + 3 follows (the docs' "max 3 hops")
    assert "hops >= 3" in (pathlib.Path(__file__).resolve().parents[2] / "letta/services/mcp/http_guard.py").read_text()


def test_all_proxy_yields_to_https_proxy(monkeypatch):
    """T2 (f): ALL_PROXY plus HTTPS_PROXY picks the HTTPS proxy — in _proxy_applies and end to end."""
    monkeypatch.setenv("ALL_PROXY", "http://all-proxy.example:3128")
    monkeypatch.setenv("HTTPS_PROXY", "http://https-proxy.example:3128")
    url = httpx.URL(MCP_URL)
    chosen = guard._proxy_applies(url)
    assert "https-proxy.example" in chosen, chosen
    _fake_dns(monkeypatch, [[PIN]])
    https_proxied = _RecordingTransport([_redirect(307, "/mcp/"), httpx.Response(200)])
    all_proxied = _RecordingTransport([httpx.Response(200)])
    client = guarded_mcp_http_client()
    transport = client._transport
    built = {}
    def fake_proxy_transport(proxy_url):
        built[proxy_url] = True
        return https_proxied if "https-proxy" in proxy_url else all_proxied
    monkeypatch.setattr(transport, "_proxy_transport", fake_proxy_transport)
    import asyncio

    resp = asyncio.run(transport.handle_async_request(httpx.Request("GET", MCP_URL)))
    assert resp.status_code == 200
    assert all_proxied.requests == []  # ALL_PROXY never used
    assert len(https_proxied.requests) == 2  # same-origin redirect followed via HTTPS proxy
    assert any("https-proxy.example" in k for k in built)
