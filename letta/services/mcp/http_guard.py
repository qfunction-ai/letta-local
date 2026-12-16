"""HTTP client for MCP connections (v0.16.43, M-2 + ENT-1): one lookup, validated, pinned;
one transport, two paths (direct/pinned and proxied-by-hostname); same-origin redirects
followed internally, max 3 follows; cross-origin, downgrades and capped redirects handed
back to the caller unfollowed. Host and sni_hostname always come from the logical
(hostname-form) URL, tracked separately from the wire (IP-form) URL across hops.

Proxied path: validate the hostname first, then send THROUGH the configured egress proxy
by hostname — the proxy does the final name resolution (documented limit; corporate
proxies allow-list hostnames, so a CONNECT to a bare IP would break them). Proxy
precedence: scheme-specific wins over ALL_PROXY; NO_PROXY honours '*', 'host' and
'host:port' (checked against both the hostname and the hostname-with-default-port).

When a proxy applies to MCP traffic, one line is logged per process: "MCP requests use
the configured egress proxy; the proxy resolves server names." No proxy URL is printed
(proxy URLs can carry credentials).
"""

import asyncio
import os
import socket
import urllib.request

import httpx
from mcp.shared._httpx_utils import create_mcp_http_client

from letta.helpers.url_validation import (
    _is_blocked_hostname,
    check_resolved_addresses,
    validate_mcp_server_url,
)

_log_proxy_logged = False


def _log_proxy_line():
    """Once per process, when a proxy applies. No proxy URL (it can carry credentials)."""
    global _log_proxy_logged
    if _log_proxy_logged:
        return
    import logging

    logging.getLogger("letta.services.mcp.http_guard").info(
        "MCP requests use the configured egress proxy; the proxy resolves server names."
    )
    _log_proxy_logged = True


class MCPRequestBlocked(ValueError):
    """An MCP request URL failed validation (internal, private or malformed target)."""


# The resolver seam: reads socket.getaddrinfo at CALL time, so a test (or an
# environment) patching socket.getaddrinfo reaches every lookup. The REAL validation
# rules run regardless — check_resolved_addresses validates every returned address.
def _resolver(*args, **kwargs):
    return socket.getaddrinfo(*args, **kwargs)


def _env_proxies(env) -> dict:
    """getproxies_environment against an explicit env mapping (testable)."""
    proxies = {}
    for scheme in ("https", "http", "all"):
        for var in (f"{scheme.upper()}_PROXY", f"{scheme.lower()}_proxy"):
            value = env.get(var)
            if value:
                proxies[scheme] = value
                break
    return proxies


def _no_proxy_covers(host: str, env=None, port: int | None = None) -> bool:
    """NO_PROXY matching httpx's semantics: `*` bypasses everything; entries may be
    `host`, `.domain` or `host:port` (checked against the hostname and the
    hostname-with-default-port, since httpx normalises default ports to None)."""
    env = env if env is not None else os.environ
    no_proxy = env.get("NO_PROXY", env.get("no_proxy", ""))
    if not no_proxy:
        return False
    if no_proxy.strip() == "*":
        return True
    host = host.lower()
    host_with_port = f"{host}:{port}" if port else host
    for entry in no_proxy.split(","):
        entry = entry.strip().lower()
        if not entry:
            continue
        bare = entry.lstrip(".")
        if host == bare or host.endswith("." + bare):
            return True
        if entry == host_with_port:
            return True
    return False


def _proxy_applies(url: httpx.URL, env=None) -> str | None:
    """The proxy for this URL, honouring NO_PROXY. None = direct.

    Scheme-specific proxy wins over ALL_PROXY (httpx's own precedence). Uses
    urllib.request.getproxies() (httpx's semantics: env vars + system settings)
    via a module-level seam tests can drive with an explicit env — httpx 0.28
    doesn't expose its proxy helpers publicly.
    """
    if env is None:
        proxies = urllib.request.getproxies()
    else:
        proxies = _env_proxies(env)
    proxy = proxies.get(url.scheme) or proxies.get("all")
    if not proxy:
        return None
    if _no_proxy_covers(url.host, env, url.port or (443 if url.scheme == "https" else 80)):
        return None
    return proxy


async def _resolve_and_validate(host: str, port: int) -> tuple[str, list]:
    """One DNS lookup; validate EVERY returned address; return (pinned_ip, all_ips).

    Follows message_helper._validate_image_fetch_address's rationale: a second lookup
    before connect reopens the rebinding window (validation answers public, connect
    answers 127.0.0.1).
    """
    infos = await asyncio.to_thread(_resolver, host, port)
    ips = []
    for family, _, _, _, sockaddr in infos:
        ips.append(str(sockaddr[0]))
    try:
        check_resolved_addresses(host, ips)
    except ValueError as e:
        raise MCPRequestBlocked(f"MCP request blocked: {e}") from None
    ipv4 = [ip for ip in ips if ":" not in ip]
    pinned = ipv4[0] if ipv4 else ips[0]
    return pinned, ips


def _pinned_url(url: str, ip: str) -> str:
    """The URL with its hostname replaced by an ALREADY-VALIDATED IP (V-2)."""
    from urllib.parse import urlparse

    parsed = urlparse(url)
    ip_str = f"[{ip}]" if ":" in str(ip) else str(ip)
    port_part = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{ip_str}{port_part}{parsed.path}{'?' + parsed.query if parsed.query else ''}"


def _host_header(url: str) -> str:
    """host[:port] of the LOGICAL url, via httpx.URL (no user:pass@)."""
    return httpx.URL(url).netloc.decode()


def _same_origin(a: httpx.URL, b: httpx.URL) -> bool:
    return (a.scheme, a.host, a.port) == (b.scheme, b.host, b.port)


async def _validate_request(request: httpx.Request) -> None:
    """URL-level check: bare-IP literals (IPv4/IPv6) and blocked hostnames, without
    DNS (the r2s6 contract; the hook must also work when the transport is a
    MockTransport, which bypasses the transport-level checks)."""
    try:
        await asyncio.to_thread(validate_mcp_server_url, str(request.url))
    except ValueError as e:
        raise MCPRequestBlocked(f"MCP request blocked: {e}") from None


class _MCPTransport(httpx.AsyncHTTPTransport):
    """Pins direct connections to validated addresses; sends proxied connections by
    hostname through a per-proxy inner transport. Same-origin redirects are followed
    internally (max 3 follows; the 4th redirect response is handed back to the
    caller). Cross-origin redirects, http downgrades and capped redirects are handed
    back unfollowed. Host and sni_hostname always come from the logical URL."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._pinned: dict[str, str] = {}  # test hook: the validated pin per host
        self._proxy_transports: dict[str, httpx.AsyncHTTPTransport] = {}
        self.proxy_logged = False
        self._inner = None  # test sink: requests land here instead of the real pool

    def _proxy_transport(self, proxy_url: str) -> httpx.AsyncHTTPTransport:
        if proxy_url not in self._proxy_transports:
            self._proxy_transports[proxy_url] = httpx.AsyncHTTPTransport(proxy=proxy_url)
        return self._proxy_transports[proxy_url]

    def _log_proxy_once(self):
        if not self.proxy_logged:
            _log_proxy_line()
            self.proxy_logged = True

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        logical = str(request.url)  # the HOSTNAME form; kept across hops
        hops = 0
        while True:
            host = request.url.host or ""
            port = request.url.port or (443 if request.url.scheme == "https" else 80)
            if _is_blocked_hostname(host):
                raise MCPRequestBlocked(f"MCP request blocked: internal hostname {host}")
            proxy_url = _proxy_applies(httpx.URL(logical))
            inner = getattr(self, "_inner", None)
            if proxy_url:
                await _resolve_and_validate(host, port)
                if not self.proxy_logged:
                    self._log_proxy_once()
                response = await (inner.handle_async_request(request) if inner is not None
                                  else self._proxy_transport(proxy_url).handle_async_request(request))
            else:
                pinned_ip, _ = await _resolve_and_validate(host, port)
                self._pinned[host] = pinned_ip
                request.url = httpx.URL(_pinned_url(logical, pinned_ip))
                request.headers["Host"] = _host_header(logical)
                request.extensions["sni_hostname"] = httpx.URL(logical).host
                response = await (inner.handle_async_request(request) if inner is not None
                                  else super().handle_async_request(request))
            location = response.headers.get("location", "")
            if response.status_code in (301, 302, 307, 308) and location:
                logical_url = httpx.URL(logical)
                next_url = logical_url.join(location)  # join against the HOSTNAME form
                if not _same_origin(logical_url, next_url):
                    request.url = httpx.URL(logical)
                    return response  # cross-origin: handed back unfollowed
                if next_url.scheme != logical_url.scheme:
                    request.url = httpx.URL(logical)
                    return response  # downgrade: handed back unfollowed
                hops += 1
                if hops >= 4:  # 3 follows allowed (original + 3 = 4 requests); the 4th redirect hands back
                    request.url = httpx.URL(logical)
                    return response  # capped after 3 follows
                logical = str(next_url)  # keep the HOSTNAME form for the next hop
                request = httpx.Request(
                    request.method, logical,
                    content=request.read(),
                    headers=dict(request.headers),
                    extensions=dict(request.extensions),  # carry the timeout (R3)
                )
                request.extensions["sni_hostname"] = httpx.URL(logical).host
                await response.aclose()  # don't hold the connection across the hop
                continue  # both paths loop: re-validate and re-send per hop
            return response


def guarded_mcp_http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
    follow_redirects: bool | None = None,
) -> httpx.AsyncClient:
    """An McpHttpClientFactory: the SDK's client, pinned or proxied per ENT-1.

    The transports call the factory with whatever kwargs their SDK version
    uses (fastmcp 2.14.7 passes follow_redirects=True on the streamable
    path; 3.x requires the factory to accept follow_redirects). The guard
    ignores follow_redirects — redirects stay off: same-origin hops are
    followed inside _MCPTransport, cross-origin responses are handed back
    unfollowed. Any other keyword raises TypeError, so a future SDK change
    fails loudly instead of silently losing a setting."""
    client = create_mcp_http_client(headers=headers, timeout=timeout, auth=auth)
    client.follow_redirects = False  # same-origin redirects are followed by the transport
    transport = _MCPTransport()

    async def validate_request(request: httpx.Request) -> None:
        # scheme, blocklisted names and literal IPs WITHOUT DNS (r2s6 contract; the
        # only name-level guard on the proxy path, where the proxy does the final
        # lookup). The transport's per-hop resolve+check covers hostnames normally.
        try:
            await asyncio.to_thread(validate_mcp_server_url, str(request.url), resolve_hostname=False)
        except ValueError as e:
            raise MCPRequestBlocked(f"MCP request blocked: {e}") from None

    hooks = client.event_hooks
    client.event_hooks = {
        "request": [*hooks.get("request", []), validate_request],
        "response": list(hooks.get("response", [])),
    }
    client._transport = transport
    client._mounts = {}
    return client
