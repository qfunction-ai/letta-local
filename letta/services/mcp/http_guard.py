"""HTTP client for MCP connections: no redirects, every request URL validated (v0.16.42 R2S-6).

mcp 1.12.4 builds its HTTP client with follow_redirects=True (mcp/shared/_httpx_utils.py), and its OAuth
provider sends discovery, registration and token requests through that same client. A public MCP server or
authorization server could redirect the server's requests to an internal address, which the URL check at
configuration time never sees (public advisory: mcp 1.8.0-1.29.1 follow redirects to any host; fixed in
1.30.0 by not following them). This factory keeps the SDK's defaults, turns redirects off, and validates
every request URL, redirects and OAuth discovery included, with the same rule as the configured server URL.
"""

import asyncio

import httpx
from mcp.shared._httpx_utils import create_mcp_http_client

from letta.helpers.url_validation import validate_mcp_server_url


class MCPRequestBlocked(ValueError):
    """An MCP request URL failed validation (internal, private or malformed target)."""


async def _validate_request(request: httpx.Request) -> None:
    url = str(request.url)
    try:
        # validate_mcp_server_url resolves the hostname; keep the blocking lookup off the event loop.
        await asyncio.to_thread(validate_mcp_server_url, url)
    except ValueError as e:
        raise MCPRequestBlocked(f"MCP request blocked: {e}") from None


def guarded_mcp_http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
    """An McpHttpClientFactory: the SDK's client, without redirects, validating every request."""
    client = create_mcp_http_client(headers=headers, timeout=timeout, auth=auth)
    client.follow_redirects = False
    hooks = client.event_hooks
    client.event_hooks = {"request": [*hooks.get("request", []), _validate_request], "response": list(hooks.get("response", []))}
    return client
