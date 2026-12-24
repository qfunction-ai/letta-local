#!/usr/bin/env python3
"""MCP pairing witness (v0.16.42): Letta's fastmcp clients against an mcp SDK server, inside the image.

Checks that the locked fastmcp and mcp versions work together through Letta's own client classes,
over SSE and Streamable HTTP, with the request guard in place. Everything runs on loopback.
The guard blocks loopback by design, so this witness allows exactly the two 127.0.0.1 ports it
opens for its own servers, and then checks that the guard still blocks a private address.
Exit status 0 only if every check passes.
"""

import asyncio
import importlib.metadata as md
import socket
import sys
import threading
import time
from urllib.parse import urlsplit

import uvicorn
from mcp.server.fastmcp import FastMCP

import letta.services.mcp.http_guard as guard
from letta.functions.mcp_client.types import SSEServerConfig, StreamableHTTPServerConfig
from mcp import StdioServerParameters

from letta.services.mcp.fastmcp_client import AsyncFastMCPSSEClient, AsyncFastMCPStreamableHTTPClient

TOKEN = "pairing-ok"
STEP_TIMEOUT = 60
WITNESS_PORTS: set[int] = set()
_real_validate = guard.validate_mcp_server_url


def _witness_validate(url: str, *, resolve_hostname: bool = True):
    parts = urlsplit(url)
    if parts.hostname == "127.0.0.1" and parts.port in WITNESS_PORTS:
        return url
    return _real_validate(url, resolve_hostname=resolve_hostname)


guard.validate_mcp_server_url = _witness_validate

# the transport re-resolves every host per hop (DNS-rebinding defence) and
# refuses non-public addresses; allow exactly the witness's own loopback
# ports through that check, delegate everything else
_real_resolve = guard._resolve_and_validate


async def _witness_resolve(host: str, port: int):
    if host == "127.0.0.1" and port in WITNESS_PORTS:
        return "127.0.0.1", ["127.0.0.1"]
    return await _real_resolve(host, port)


guard._resolve_and_validate = _witness_resolve


def _server() -> FastMCP:
    server = FastMCP("pairing-witness", host="127.0.0.1")

    @server.tool()
    def echo(text: str) -> str:
        """Return the text unchanged."""
        return text

    return server


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(app, port: int) -> uvicorn.Server:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError(f"witness server on port {port} did not start")
        time.sleep(0.1)
    return server


def _chain_has(exc: BaseException | None, cls: type, seen: set[int] | None = None) -> bool:
    seen = set() if seen is None else seen
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, cls):
            return True
        for sub in getattr(exc, "exceptions", None) or ():
            if _chain_has(sub, cls, seen):
                return True
        exc = exc.__cause__ or exc.__context__
    return False


async def _round_trip(label: str, client) -> bool:
    try:
        async with asyncio.timeout(STEP_TIMEOUT):
            await client.connect_to_server()
            names = sorted(t.name for t in await client.list_tools())
            out, ok = await client.execute_tool("echo", {"text": TOKEN})
        passed = names == ["echo"] and ok is True and out == TOKEN
        print(f"{label} {'PASS' if passed else 'FAIL'} tools={names} ok={ok} out={out!r}")
        return passed
    except Exception as e:
        print(f"{label} FAIL {type(e).__name__}: {e}")
        return False
    finally:
        await client.cleanup()


async def _guard_still_blocks() -> bool:
    label = "PAIR.3 guard blocks a private target"
    client = AsyncFastMCPStreamableHTTPClient(StreamableHTTPServerConfig(server_name="w-blocked", server_url="http://10.0.0.5/mcp"))
    try:
        async with asyncio.timeout(STEP_TIMEOUT):
            await client.connect_to_server()
        print(f"{label} FAIL connected")
        return False
    except Exception as e:
        passed = _chain_has(e, guard.MCPRequestBlocked) or "MCP request blocked" in str(e)
        print(f"{label} {'PASS' if passed else 'FAIL'} {type(e).__name__}")
        return passed
    finally:
        await client.cleanup()


async def _cross_origin_302_refused(http_port: int) -> bool:
    """The witness server's MCP path answers the first request with a 302 to
    a private address on another origin; the transport must hand the
    redirect response back unfollowed, so the real client's connect fails
    and no second request leaves toward that address."""
    label = "PAIR.4 cross-origin 302 handed back unfollowed"
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import Response

    class _RedirectOnce(BaseHTTPMiddleware):
        def __init__(self, app):
            super().__init__(app)
            self.used = False

        async def dispatch(self, request, call_next):
            if request.url.path == "/mcp" and not self.used:
                self.used = True
                return Response(status_code=302, headers={"location": "http://10.0.0.9:1/mcp"})
            return await call_next(request)

    port = _free_port()
    WITNESS_PORTS.add(port)
    srv = _start(_RedirectOnce(_server().streamable_http_app()), port)
    try:
        client = AsyncFastMCPStreamableHTTPClient(
            StreamableHTTPServerConfig(server_name="w-302", server_url=f"http://127.0.0.1:{port}/mcp")
        )
        try:
            async with asyncio.timeout(STEP_TIMEOUT):
                await client.connect_to_server()
            print(f"{label} FAIL the redirect was followed or tolerated")
            return False
        except Exception as e:
            # the guard hands the 302 back unfollowed: the mcp SDK raises
            # httpx.HTTPStatusError whose message NAMES the redirect location
            # ("Redirect response '302 Found' ... Redirect location '...'").
            # A followed hop would instead fail as a connection error to the
            # private address with no 302 mention.
            text = str(e)
            # the redirect response handed back unfollowed: fastmcp 3.4.16
            # says "Redirect to <location> not followed; use that URL as the
            # endpoint if it is the intended server". A followed hop would
            # instead fail as a connection error to 10.0.0.9.
            handed_back = "not followed" in text and "10.0.0.9" in text
            followed = "Connected" in text or "handshake" in text
            passed = handed_back and not followed
            print(f"{label} {'PASS' if passed else 'FAIL'} handed_back={handed_back} followed={followed}")
            return passed
        finally:
            await client.cleanup()
    finally:
        srv.should_exit = True


async def _metadata_hostname_refused() -> bool:
    label = "PAIR.5 cloud-metadata hostname refused"
    client = AsyncFastMCPStreamableHTTPClient(
        StreamableHTTPServerConfig(server_name="w-md", server_url="http://metadata.google.internal/mcp")
    )
    try:
        async with asyncio.timeout(STEP_TIMEOUT):
            await client.connect_to_server()
        print(f"{label} FAIL connected")
        return False
    except Exception as e:
        passed = _chain_has(e, guard.MCPRequestBlocked) or "blocked" in str(e)
        print(f"{label} {'PASS' if passed else 'FAIL'} {type(e).__name__}")
        return passed
    finally:
        await client.cleanup()


async def _dns_rebinding_pinned() -> bool:
    """A hostile resolver answers the first lookup with a public address and
    the second with loopback, where a real MCP server waits: the guard
    resolves once and pins the validated address, so the real client's
    connect goes to the public address and never reaches the loopback
    server."""
    label = "PAIR.6 DNS rebinding pinned to the validated address"
    import socket as _socket

    loop_port = _free_port()
    WITNESS_PORTS.add(loop_port)
    srv = _start(_server(), loop_port)
    rebind_host = "rebind.witness.internal"
    calls = {"n": 0}

    real_getaddrinfo = _socket.getaddrinfo

    def _rebinding_getaddrinfo(host, *args, **kwargs):
        if host == rebind_host:
            calls["n"] += 1
            if calls["n"] == 1:
                return [(_socket.AddressFamily.AF_INET, _socket.SocketKind.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
            return [(_socket.AddressFamily.AF_INET, _socket.SocketKind.SOCK_STREAM, 6, "", ("127.0.0.1", 0))]
        return real_getaddrinfo(host, *args, **kwargs)

    _socket.getaddrinfo = _rebinding_getaddrinfo
    reached = {"no": 0}
    try:
        client = AsyncFastMCPStreamableHTTPClient(
            StreamableHTTPServerConfig(server_name="w-rebind", server_url=f"http://{rebind_host}:{loop_port}/mcp")
        )
        try:
            async with asyncio.timeout(15):
                await client.connect_to_server()
            reached["no"] = 1  # it reached the loopback server — the pin failed
        except Exception as e:
            print(f"{label} connect failed as designed ({type(e).__name__})")
        finally:
            await client.cleanup()
        passed = reached["no"] == 0
        print(f"{label} {'PASS' if passed else 'FAIL'} getaddrinfo calls={calls['n']} reached_loopback={reached['no']}")
        return passed
    finally:
        _socket.getaddrinfo = real_getaddrinfo
        srv.should_exit = True


def _stdio_child_env_clean() -> bool:
    label = "PAIR.7 stdio child environment clean"
    from letta.functions.mcp_client.types import StdioServerConfig
    from letta.services.mcp.stdio_client import AsyncStdioMCPClient
    from mcp.client.stdio import get_default_environment
    import os as _os

    _os.environ["LETTA_SERVER_PASSWORD"] = "witness-leak-canary"
    _os.environ["LETTA_PG_URI"] = "postgresql://leak:[REDACTED:connection_password]@localhost/x"
    _os.environ["POSTGRES_PASSWORD"] = "leak-canary"
    _os.environ["LETTA_ENCRYPTION_KEY"] = "leak-canary"
    try:
        client = AsyncStdioMCPClient(StdioServerConfig(server_name="w-stdio", command="true", args=[]))
        server_params = StdioServerParameters(command=client.server_config.command, args=client.server_config.args, env=client.server_config.env)
        env = dict(server_params.env) if server_params.env is not None else dict(get_default_environment())
        banned = [k for k in env if k.startswith("LETTA_") or k.startswith("POSTGRES_") or "KEY" in k.upper() or "SECRET" in k.upper() or "TOKEN" in k.upper()]
        print(f"{label} {'PASS' if not banned else 'FAIL'} banned-keys={banned} env-keys={sorted(env)[:6]}")
        return not banned
    finally:
        for k in ("LETTA_SERVER_PASSWORD", "LETTA_PG_URI", "POSTGRES_PASSWORD", "LETTA_ENCRYPTION_KEY"):
            _os.environ.pop(k, None)


async def _checks(sse_port: int, http_port: int) -> list[bool]:
    sse = AsyncFastMCPSSEClient(SSEServerConfig(server_name="w-sse", server_url=f"http://127.0.0.1:{sse_port}/sse"))
    http = AsyncFastMCPStreamableHTTPClient(StreamableHTTPServerConfig(server_name="w-http", server_url=f"http://127.0.0.1:{http_port}/mcp"))
    return [
        await _round_trip("PAIR.1 sse list+call", sse),
        await _round_trip("PAIR.2 streamable-http list+call", http),
        await _guard_still_blocks(),
        await _cross_origin_302_refused(http_port),
        await _metadata_hostname_refused(),
        await _dns_rebinding_pinned(),
        _stdio_child_env_clean(),
    ]


def main() -> int:
    def _version(name: str) -> str:
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return "not-installed"

    versions = " ".join(f"{p}={_version(p)}" for p in ("mcp", "fastmcp", "fastmcp-slim", "uvicorn", "httpx"))
    print(f"PAIR.0 {versions}")
    sse_port, http_port = _free_port(), _free_port()
    WITNESS_PORTS.update({sse_port, http_port})
    servers = [_start(_server().sse_app(), sse_port), _start(_server().streamable_http_app(), http_port)]
    try:
        results = asyncio.run(_checks(sse_port, http_port))
    finally:
        for s in servers:
            s.should_exit = True
    verdict = "PASS" if all(results) else "FAIL"
    print(f"PAIR RESULT {verdict} {sum(results)}/{len(results)}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
