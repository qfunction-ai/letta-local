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
from letta.services.mcp.fastmcp_client import AsyncFastMCPSSEClient, AsyncFastMCPStreamableHTTPClient

TOKEN = "pairing-ok"
STEP_TIMEOUT = 60
WITNESS_PORTS: set[int] = set()
_real_validate = guard.validate_mcp_server_url


def _witness_validate(url: str):
    parts = urlsplit(url)
    if parts.hostname == "127.0.0.1" and parts.port in WITNESS_PORTS:
        return url
    return _real_validate(url)


guard.validate_mcp_server_url = _witness_validate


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


async def _checks(sse_port: int, http_port: int) -> list[bool]:
    sse = AsyncFastMCPSSEClient(SSEServerConfig(server_name="w-sse", server_url=f"http://127.0.0.1:{sse_port}/sse"))
    http = AsyncFastMCPStreamableHTTPClient(StreamableHTTPServerConfig(server_name="w-http", server_url=f"http://127.0.0.1:{http_port}/mcp"))
    return [
        await _round_trip("PAIR.1 sse list+call", sse),
        await _round_trip("PAIR.2 streamable-http list+call", http),
        await _guard_still_blocks(),
    ]


def main() -> int:
    versions = " ".join(f"{p}={md.version(p)}" for p in ("mcp", "fastmcp", "uvicorn", "httpx"))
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
