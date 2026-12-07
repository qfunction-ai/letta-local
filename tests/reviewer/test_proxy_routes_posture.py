"""The pass-through provider proxy routes follow the provider posture.

/v1/anthropic/... and /v1/zai/... forward to api.anthropic.com and
api.z.ai. Every route in both routers now consults the same provider
setting the provider and client gates use (LETTA_CLOUD_PROVIDERS)
before any agent lookup, memory injection, or key fallback:

  - provider not enabled → HTTP 403 with a neutral message naming the
    setting, nothing is forwarded, and the upstream HTTP client is
    never called;
  - provider enabled → the request proceeds to the upstream (patched
    in these rows).
"""

from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


def _async(value):
    """An awaitable that resolves to value."""

    async def _run():
        return value

    return _run()


def _build_app():
    """The two proxy routers over a FastAPI app with the server
    dependency replaced by a stub (the gate fires before any server
    use, but the dependency must resolve)."""
    from letta.server.rest_api.dependencies import get_headers, get_letta_server
    from letta.server.rest_api.routers.v1.anthropic import router as anthropic_router
    from letta.server.rest_api.routers.v1.zai import router as zai_router

    app = FastAPI()
    app.include_router(anthropic_router, prefix="/v1")
    app.include_router(zai_router, prefix="/v1")

    stub_server = MagicMock()
    stub_server.user_manager.get_actor_or_default_async = MagicMock(
        side_effect=lambda *a, **k: _async(MagicMock())
    )

    async def _server():
        return stub_server

    app.dependency_overrides[get_letta_server] = _server

    async def _fake_headers(actor_id=None):
        from letta.server.rest_api.dependencies import HeaderParams

        return HeaderParams(actor_id=None, session_id=None, cloud_key=None, user_id=None)

    app.dependency_overrides[get_headers] = _fake_headers
    return app


def _patch_upstream(monkeypatch, calls):
    """Patch httpx.AsyncClient in both routers so no real request can
    leave; record the calls."""

    class _FakeResponse:
        status_code = 200
        content = b'{"ok": true}'

        def __init__(self):
            self.headers = {"content-type": "application/json"}

        def json(self):
            return {"ok": True}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, **kwargs):
            calls.append(("POST", url))
            return _FakeResponse()

        async def request(self, method=None, url=None, **kwargs):
            calls.append((method, url))
            return _FakeResponse()

        def stream(self, method, url, **kwargs):
            calls.append((method, url))

            class _StreamCtx:
                async def __aenter__(self):
                    class _Resp:
                        async def aiter_bytes(self):
                            yield b'{"ok": true}'

                    return _Resp()

                async def __aexit__(self, *exc):
                    return False

            return _StreamCtx()

    import letta.server.rest_api.routers.v1.anthropic as _anthropic
    import letta.server.rest_api.routers.v1.zai as _zai

    monkeypatch.setattr(_anthropic.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(_zai.httpx, "AsyncClient", _FakeAsyncClient)


def _set_providers(monkeypatch, providers):
    """Point provider_allowed's environment read at a canned value."""
    from letta.llm_api import provider_posture

    monkeypatch.setattr(
        provider_posture,
        "enabled_cloud_providers",
        lambda env=None: (set(providers), set()),
    )


# --- provider not enabled: 403, nothing forwarded ---------------------------


@pytest.mark.parametrize(
    "route,method",
    [
        ("/v1/anthropic/v1/messages", "POST"),
        ("/v1/anthropic/v1/messages/count_tokens", "POST"),
        ("/v1/zai/v1/messages", "POST"),
        ("/v1/zai/v1/messages/count_tokens", "POST"),
        ("/v1/anthropic/v1/models", "GET"),
        ("/v1/zai/v1/models", "GET"),
    ],
)
def test_disabled_provider_returns_403_and_never_forwards(monkeypatch, route, method):

    app = _build_app()
    client = TestClient(app, raise_server_exceptions=False)
    calls = []
    _patch_upstream(monkeypatch, calls)
    _set_providers(monkeypatch, [])

    response = client.request(method, route, json={"model": "claude-x", "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 403, f"{route} must return 403 when the provider is off: {response.status_code} {response.text[:200]}"
    detail = response.text
    assert "LETTA_CLOUD_PROVIDERS" in detail, f"the message must name the setting: {detail[:300]}"
    assert calls == [], f"nothing may be forwarded when the provider is off: {calls}"


def test_disabled_provider_never_reads_the_server_key(monkeypatch):
    """The key fallback runs after the gate: with the provider off, the
    key lookup is never reached. The routers call their own imported
    name, so the patch lands on each router module."""
    import letta.server.rest_api.routers.v1.anthropic as _anthropic
    import letta.server.rest_api.routers.v1.zai as _zai

    app = _build_app()
    client = TestClient(app, raise_server_exceptions=False)
    calls = []
    _patch_upstream(monkeypatch, calls)

    def _boom(*args, **kwargs):
        raise AssertionError("the key fallback must not run when the provider is off")

    monkeypatch.setattr(_anthropic, "prepare_headers", _boom)
    monkeypatch.setattr(_zai, "prepare_headers", _boom)
    _set_providers(monkeypatch, [])

    response = client.post("/v1/anthropic/v1/messages", json={"model": "claude-x", "messages": []})
    assert response.status_code == 403, f"expected 403, got {response.status_code}"
    assert calls == [], f"nothing may be forwarded when the provider is off: {calls}"

    response = client.post("/v1/zai/v1/messages", json={"model": "claude-x", "messages": []})
    assert response.status_code == 403, f"expected 403, got {response.status_code}"
    assert calls == [], f"nothing may be forwarded when the provider is off: {calls}"


# --- provider enabled: the request proceeds ---------------------------------


@pytest.mark.parametrize(
    "route,method",
    [
        ("/v1/anthropic/v1/messages", "POST"),
        ("/v1/anthropic/v1/messages/count_tokens", "POST"),
        ("/v1/zai/v1/messages", "POST"),
        ("/v1/zai/v1/messages/count_tokens", "POST"),
        ("/v1/anthropic/v1/models", "GET"),
        ("/v1/zai/v1/models", "GET"),
    ],
)
def test_enabled_provider_proceeds_to_upstream(monkeypatch, route, method):
    app = _build_app()
    client = TestClient(app, raise_server_exceptions=False)
    calls = []
    _patch_upstream(monkeypatch, calls)
    _set_providers(monkeypatch, ["anthropic", "zai"])

    response = client.request(method, route, json={"model": "claude-x", "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 200, f"{route} must proceed when the provider is on: {response.status_code} {response.text[:200]}"
    assert calls, f"the request must reach the (patched) upstream: {calls}"
