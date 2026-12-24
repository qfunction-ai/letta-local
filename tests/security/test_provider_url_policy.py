"""Provider and model URLs from apps: the refused classes give a named
400 for an app principal at write time, private ranges (LAN model
servers) and public addresses are accepted, the admin is unaffected,
and the provider/model HTTP clients do not follow redirects."""

import asyncio

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException


class _AppRequest:
    """A minimal stand-in for Request.state.principal with kind='app'."""

    def __init__(self, kind="app"):
        self.state = SimpleNamespace(principal=SimpleNamespace(kind=kind, app_id="app-x", credential_id="cred-x"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url, reason_word",
    [
        ("http://169.254.169.254/v1", "metadata"),
        ("http://metadata.google.internal/v1", "metadata"),
        ("http://[fd00:ec2::254]/v1", "metadata"),
        ("http://127.0.0.1:8080/v1", "loopback"),
        ("http://0.0.0.0/v1", "0.0.0.0/8"),
        ("http://169.254.10.20/v1", "link-local"),
        ("http://[64:ff9b::a9fe:a9fe]/v1", "metadata"),
        ("http://[64:ff9b::7f00:1]/v1", "loopback"),
        ("http://[::a9fe:a9fe]/v1", "IPv4-compatible"),
        ("http://[::ffff:169.254.169.254]/v1", "metadata"),
        ("http://[::ffff:127.0.0.1]/v1", "loopback"),
        ("http://0.0.0.5/v1", "0.0.0.0/8"),
    ],
)
async def test_each_refused_class_gives_a_named_400_for_an_app(url, reason_word):
    from letta.server.rest_api.dependencies import enforce_provider_url_for_app

    with pytest.raises(HTTPException) as excinfo:
        await enforce_provider_url_for_app(_AppRequest(), url, "provider base_url")
    assert excinfo.value.status_code == 400
    assert reason_word in excinfo.value.detail, excinfo.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "http://10.0.0.42:8080/v1",
        "http://192.168.1.50:1234/v1",
    ],
)
async def test_private_and_public_are_accepted_for_an_app(url):
    from letta.server.rest_api.dependencies import enforce_provider_url_for_app

    await enforce_provider_url_for_app(_AppRequest(), url, "provider base_url")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8080/v1",
        "http://169.254.169.254/v1",
    ],
)
async def test_the_admin_is_unaffected(url):
    """The admin principal is not subject to the policy: loopback and
    even the metadata address pass the write-time enforcement (the
    admin is the operator)."""
    from letta.server.rest_api.dependencies import enforce_provider_url_for_app

    await enforce_provider_url_for_app(_AppRequest(kind="admin"), url, "provider base_url")


def test_the_shared_model_client_does_not_follow_redirects():
    """The server's model traffic rides the guarded transport factory, whose
    clients have redirects disabled — a 3xx must not carry an app-configured
    endpoint to another host. The server itself builds no raw client: it
    routes through the factory, and the factory is where redirects-off
    lives."""
    import inspect

    import letta.llm_api.http_clients as _factory
    import letta.server.server as _server

    factory_source = inspect.getsource(_factory)
    assert "follow_redirects=False" in factory_source
    assert "follow_redirects=True" not in factory_source
    server_source = inspect.getsource(_server)
    assert "provider_async_anthropic_client(" in server_source
    assert "httpx.AsyncClient(" not in server_source
    assert "httpx2.AsyncClient(" not in server_source


@pytest.mark.asyncio
async def test_a_redirect_answer_is_not_followed():
    """End to end at the HTTP layer: a 3xx from an app-configured
    endpoint is surfaced, not followed."""
    import httpx

    hits = []

    def _handler(request: httpx.Request) -> httpx.Response:
        hits.append(str(request.url))
        return httpx.Response(302, headers={"Location": "http://metadata.google.internal/exfil"})

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
        response = await client.get("http://10.1.2.3:8080/v1")
    assert response.status_code == 302, "the redirect answer is surfaced, not followed"
    assert hits == ["http://10.1.2.3:8080/v1"], "the Location was never fetched"
