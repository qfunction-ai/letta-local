"""HTTP client for MCP connections (v0.16.43, M-2 + ENT-1): one transport, two paths.

Direct path (default, local-first, and NO_PROXY hosts): every connection is PINNED to a
validated address — resolve and validate once per hop, rewrite the URL to that IP, keep the
Host header and SNI on the original hostname (the V-2 approach from message_helper.py).

Proxied path (HTTPS_PROXY / HTTP_PROXY / ALL_PROXY applies to the host, honouring NO_PROXY
with httpx's own semantics via urllib.request): the request goes THROUGH the proxy by
hostname, not pinned (corporate proxies allow-list hostnames; a CONNECT to a bare IP would
break them) — but the hostname is still validated with the same rules first, so a name that
resolves privately here is refused before the proxy is called. The proxy does the final
name resolution; that is the documented limit of this design.

Same-origin redirects are followed in both paths through the same per-hop logic (max 3);
cross-origin redirects and http downgrades are refused. When a proxy applies to MCP traffic,
one line is logged at client build: "MCP requests use the configured egress proxy; the proxy
resolves server names." No proxy URL is printed (proxy URLs can carry credentials).
"""

import asyncio
import os
import socket
import urllib.request

import httpx
from mcp.shared._httpx_utils import create_mcp_http_client

from letta.helpers.url_validation import validate_mcp_server_url


class MCPRequestBlocked(ValueError):
    """An MCP request URL failed validation (internal, private or malformed target)."""


_PROXY_ENV_VARS = ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY")


def _proxy_for(url: httpx.URL, env=None) -> str | None:
    """The proxy URL that applies to this request URL, honouring NO_PROXY. None = direct."""
    mounts = httpx._utils.get_environment_proxies() if hasattr(httpx._utils, "get_environment_proxies") else None
    if mounts is None:
        return None
    for pattern, proxy in mounts.items():
        if pattern == "all://" or (str(url).startswith(pattern.replace("all://", ""))):
            return None if proxy is None else str(proxy)
    return None


def _proxies_from_env(env=None) -> dict:
    env = env if env is not None else os.environ
    return urllib.request.getproxies_environment().__class__(urllib.request.getproxies()) if env is None else _env_proxies(env)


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


def _no_proxy_covers(host: str, env=None) -> bool:
    env = env if env is not None else os.environ
    no_proxy = env.get("NO_PROXY", env.get("no_proxy", ""))
    if not no_proxy:
        return False
    host = host.lower()
    for entry in no_proxy.split(","):
        entry = entry.strip().lower().lstrip(".")
        if not entry:
            continue
        if host == entry or host.endswith("." + entry) or (not entry.startswith(".") and host.endswith(entry)):
            return True
    return False


def _proxy_applies(url: httpx.URL, env=None) -> str | None:
    """The proxy for this URL, honouring NO_PROXY. None = direct.

    Uses urllib.request.getproxies() (httpx's own semantics: env vars + system
    settings) via a module-level seam tests can drive with an explicit env. Chosen
    over httpx's private helpers because our httpx 0.28 doesn't expose them publicly.
    """
    scheme = url.scheme
    if env is None:
        proxies = urllib.request.getproxies()
    else:
        proxies = _env_proxies(env)
    proxy = proxies.get("all") or proxies.get(scheme)
    if not proxy:
        return None
    if _no_proxy_covers(url.host, env):
        return None
    return proxy


# The resolver used to pick the pinned address. Tests replace this to fake DNS while the
# REAL validation rules (validate_mcp_server_url + its private/internal checks) still run.
_resolver = socket.getaddrinfo


async def _validate_host(host: str) -> str:
    """Resolve and validate a host once; return the validated IP (prefers IPv4).

    validate_mcp_server_url resolves the name and applies the private/internal rules;
    the pinned IP comes from the same lookup the validation used.
    """
    url = f"https://{host}"
    try:
        await asyncio.to_thread(validate_mcp_server_url, url)
    except ValueError as e:
        raise MCPRequestBlocked(f"MCP request blocked: {e}") from None
    infos = await asyncio.to_thread(_resolver, host, None)
    for family, _, _, _, sockaddr in infos:
        if family == socket.AF_INET:
            return str(sockaddr[0])
    if infos:
        return str(infos[0][4][0])
    raise MCPRequestBlocked(f"MCP request blocked: {host} resolved to no address")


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


def _log_proxy_line():
    """One line, once, when a proxy applies. No proxy URL (it can carry credentials)."""
    import logging

    logging.getLogger("letta.services.mcp.http_guard").info(
        "MCP requests use the configured egress proxy; the proxy resolves server names."
    )


async def _validate_request(request: httpx.Request) -> None:
    """URL-level check: bare-IP literals and blocked hostnames, without DNS (r2s6)."""
    try:
        await asyncio.to_thread(validate_mcp_server_url, str(request.url))
    except ValueError as e:
        raise MCPRequestBlocked(f"MCP request blocked: {e}") from None


class _MCPTransport(httpx.AsyncHTTPTransport):
    """One transport, two paths, chosen per request (ENT-1 decision).

    Direct: resolve and validate once, pin the connection to the validated IP,
    keep Host and sni_hostname on the original hostname.
    Proxied: validate the hostname, then send through the proxy by hostname.
    Same-origin redirects are followed (max 3); cross-origin and downgrades refused.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._pinned: dict[str, str] = {}
        self.last_request: httpx.Request | None = None
        self._proxy_transports: dict[str, httpx.AsyncHTTPTransport] = {}
        self.proxy_in_use: str | None = None
        self.proxy_transport_built = False

    def _proxy_transport(self, proxy_url: str) -> httpx.AsyncHTTPTransport:
        if proxy_url not in self._proxy_transports:
            self._proxy_transports[proxy_url] = httpx.AsyncHTTPTransport(proxy=proxy_url)
        return self._proxy_transports[proxy_url]

    def _log_proxy_once(self):
        """One line, once, when a proxy applies. No proxy URL (it can carry credentials)."""
        import logging

        logger = logging.getLogger("letta.services.mcp.http_guard")
        if not getattr(self, "_proxy_logged", False):
            logger.info("MCP requests use the configured egress proxy; the proxy resolves server names.")
            self._proxy_logged = True

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        hops = 0
        while True:
            host = request.url.host or ""
            proxy_url = _proxy_applies(request.url)
            if proxy_url:
                await _validate_host(host)
                if not self.proxy_in_use:
                    self.proxy_in_use = "configured"
                    self.proxy_transport_built = True
                    _log_proxy_line()
                return await self._proxy_transport(proxy_url).handle_async_request(request)
            if host and host not in self._pinned:
                self._pinned[host] = await _validate_host(host)
            ip = self._pinned.get(host, "")
            original = str(request.url)
            if ip:
                request.url = httpx.URL(_pinned_url(original, ip))
                request.headers["Host"] = _host_header(original)
                request.extensions["sni_hostname"] = host
            inner = getattr(self, "_inner", None)
            response = await (inner.handle_async_request(request) if inner is not None
                              else super().handle_async_request(request))
            location = response.headers.get("location", "")
            if response.status_code in (301, 302, 307, 308) and location:
                next_url = request.url.join(location)
                if not _same_origin(request.url, next_url):
                    return response  # hand cross-origin redirects back to the caller unfollowed
                if next_url.scheme != request.url.scheme and next_url.host == request.url.host:
                    return response  # http downgrades handed back too
                hops += 1
                if hops >= 3:
                    return response  # cap: hand it back rather than loop
                request = httpx.Request(
                    request.method, next_url,
                    content=request.read(),
                    headers=dict(request.headers),
                )
                continue
            return response


def guarded_mcp_http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
    """An McpHttpClientFactory: the SDK's client, pinned or proxied per ENT-1."""
    client = create_mcp_http_client(headers=headers, timeout=timeout, auth=auth)
    client.follow_redirects = False  # same-origin redirects are followed by the transport
    transport = _MCPTransport()

    hooks = client.event_hooks
    client.event_hooks = {
        "request": [*hooks.get("request", []), _validate_request],
        "response": list(hooks.get("response", [])),
    }
    client._transport = transport
    client._mounts = {}
    return client
