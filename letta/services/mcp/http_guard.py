"""HTTP client for MCP connections (v0.16.43, M-2): one lookup, validated, pinned.

Direct path (default, local-first, and NO_PROXY hosts): the hostname is resolved ONCE,
every returned address is validated (same rules as validate_mcp_server_url, via
check_resolved_addresses), and the connection is pinned to one of THOSE addresses
(IPv4 first) — a second lookup would reopen the rebinding window (see
message_helper._validate_image_fetch_address's docstring). Host and sni_hostname stay
on the original hostname across hops: the logical URL (hostname form) is tracked
separately from the wire URL (IP form).

Proxied path (HTTPS_PROXY / HTTP_PROXY / ALL_PROXY applies, scheme-specific first,
honouring NO_PROXY): validate by hostname, then send through the proxy by hostname —
the proxy does the final name resolution (documented limit; corporate proxies
allow-list hostnames, so a CONNECT to a bare IP would break them).

Same-origin redirects are followed in both paths, max 3 hops, each hop pinned;
cross-origin redirects and http downgrades are handed back to the caller unfollowed.
When a proxy applies, one line is logged per process: "MCP requests use the configured
egress proxy; the proxy resolves server names." No proxy URL is printed (proxy URLs can
carry credentials).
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
    global _log_proxy_logged
    if not _log_proxy_logged:
        import logging

        logging.getLogger("letta.services.mcp.http_guard").info(
            "MCP requests use the configured egress proxy; the proxy resolves server names."
        )
        _log_proxy_logged = True


class MCPRequestBlocked(ValueError):
    """An MCP request URL failed validation (internal, private or malformed target)."""


def _proxy_applies(url: httpx.URL, env=None) -> str | None:
    """The proxy for this URL, honouring NO_PROXY. None = direct.

    Uses urllib.request.getproxies() (httpx's own semantics: env vars + system
    settings) via a module-level seam tests can drive with an explicit env.
    httpx 0.28 doesn't expose its proxy helpers publicly, hence the stdlib.
    Scheme-specific proxy wins over ALL_PROXY.
    """
    if env is None:
        proxies = urllib.request.getproxies()
    else:
        proxies = {}
        for scheme in ("https", "http", "all"):
            for var in (f"{scheme.upper()}_PROXY", f"{scheme.lower()}_proxy"):
                value = env.get(var)
                if value:
                    proxies[scheme] = value
                    break
    proxy = proxies.get(url.scheme) or proxies.get("all")
    if not proxy:
        return None
    if _no_proxy_covers(url.host, env, url.port or (443 if url.scheme == "https" else 80)):
        return None
    return proxy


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
    """NO_PROXY handling matching httpx: `*` bypasses everything; entries may be
    `host`, `.domain`, or `host:port` (urllib.request.proxy_bypass_environment)."""
    env = env if env is not None else os.environ
    no_proxy = env.get("NO_PROXY", env.get("no_proxy", ""))
    if not no_proxy:
        return False
    if no_proxy.strip() == "*":
        return True
    host = host.lower()
    host_with_port = f"{host}:{port}" if port else host
    proxies = _env_proxies(env)
    import urllib.request as _ur

    if _ur.proxy_bypass_environment(host_with_port, proxies):
        return True
    if _ur.proxy_bypass_environment(host, proxies):
        return True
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


# The resolver seam: tests replace this to fake DNS. The REAL validation rules run
# regardless — check_resolved_addresses validates every returned address.
_resolver = socket.getaddrinfo


async def _resolve_and_validate(host: str, port: int) -> tuple[str, list]:
    """One DNS lookup; validate EVERY address; return (pinned_ip, all_ips).

    Follows message_helper._validate_image_fetch_address's rationale: a second
    lookup before connect reopens the rebinding window (validation answers
    public, connect answers 127.0.0.1).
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
    from urllib.parse import urlparse

    return urlparse(url).netloc


def _same_origin(a: httpx.URL, b: httpx.URL) -> bool:
    return (a.scheme, a.host, a.port) == (b.scheme, b.host, b.port)


class _MCPTransport(httpx.AsyncHTTPTransport):
    """One transport, two paths (direct/pinned and proxied), same-origin redirects
    followed internally, max 3 hops, every hop validated and pinned (direct) or
    validated and sent by hostname (proxied)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._pinned: dict[str, str] = {}
        self._proxy_transports: dict[str, httpx.AsyncHTTPTransport] = {}
        self.proxy_transport_built = False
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
        logical = str(request.url)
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
                    return response  # cross-origin: hand it back unfollowed
                if next_url.scheme != logical_url.scheme and next_url.host == logical_url.host:
                    request.url = httpx.URL(logical)
                    return response  # downgrade: handed back too
                hops += 1
                if hops >= 3:
                    request.url = httpx.URL(logical)
                    return response  # cap: handed back after 3 follows
                logical = str(next_url)  # keep the HOSTNAME form for the next hop
                request = httpx.Request(
                    request.method, logical,
                    content=request.read(),
                    headers=dict(request.headers),
                    extensions=dict(request.extensions),  # carry the timeout (R3)
                )
                request.extensions["sni_hostname"] = httpx.URL(logical).host
                continue  # both paths loop: re-validate and re-send per hop
            request.url = httpx.URL(logical)
            return response




async def _validate_request(request: httpx.Request) -> None:
    """URL-level check kept from r2s6: bare-IP literals and blocked hostnames."""
    try:
        await asyncio.to_thread(validate_mcp_server_url, str(request.url))
    except ValueError as e:
        raise MCPRequestBlocked(f"MCP request blocked: {e}") from None


def guarded_mcp_http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
    """An McpHttpClientFactory: the SDK's client, pinned or proxied per ENT-1."""
    client = create_mcp_http_client(headers=headers, timeout=timeout, auth=auth)
    client.follow_redirects = False  # same-origin redirects are followed by the transport
    transport = _MCPTransport()

    async def validate_request(request: httpx.Request) -> None:
        # bare-IP URLs (IPv4 or IPv6) and blocked hostnames without DNS (r2s6 contract);
        # hostname form: the transport's per-hop resolve+validate covers it
        import ipaddress as _ip

        host = request.url.host or ""
        try:
            parsed = _ip.ip_address(host)
        except ValueError:
            return  # a hostname: the transport validates it per hop
        if not parsed.is_global or not (host.count(".") == 4 - 1 or ":" in host):
            pass  # fall through to _validate_request for the r2s6 rules (non-public refused)
        await _validate_request(request)

    hooks = client.event_hooks
    client.event_hooks = {
        "request": [*hooks.get("request", []), validate_request],
        "response": list(hooks.get("response", [])),
    }
    client._transport = transport
    client._mounts = {}
    return client
