"""Provider/model egress: the SDK and ad-hoc HTTP clients that carry
provider or model traffic never follow redirects, and the refresh
route re-checks a stored base_url for an app before any outbound
call. The Alibaba metadata address joins the refused list."""

import ast
import asyncio
import pathlib
import re
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import Depends, FastAPI

from letta.helpers.url_validation import provider_address_refuse_reason
from letta.llm_api.openai_client import OpenAIClient
from letta.schemas.enums import ProviderCategory
from letta.schemas.llm_config import LLMConfig

PASSWORD = "egress-test-password"

_ROOT = pathlib.Path(__file__).resolve().parents[2]

# the SDK constructors that carry provider/model traffic
_SDK_NAMES = {"OpenAI", "AsyncOpenAI", "AzureOpenAI", "AsyncAzureOpenAI", "Anthropic", "AsyncAnthropic", "AsyncAnthropicBedrock"}
# justified exceptions: none today — every SDK construction in these
# trees serves provider/model traffic and must pass http_client=
_EXCEPTION_CALLS: set[str] = set()

_GATE_TARGETS = sorted(
    list((_ROOT / "letta" / "llm_api").glob("*.py"))
    + list((_ROOT / "letta" / "schemas" / "providers").glob("*.py"))
    + list((_ROOT / "letta" / "local_llm").glob("*.py"))
)


def _call_name(func) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _gate_violations() -> list[str]:
    violations = []
    for path in _GATE_TARGETS:
        if path.name == "http_clients.py":
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node.func)
            line = f"{path.relative_to(_ROOT)}:{node.lineno}"
            if name in _SDK_NAMES and name not in _EXCEPTION_CALLS:
                keywords = {k.arg for k in node.keywords}
                if "http_client" not in keywords and "**" not in {
                    "seen" for k in node.keywords if k.arg is None for _ in [0]
                }:
                    # a bare **kwargs splat can still carry http_client;
                    # flag the splat sites whose enclosing source does not
                    src_lines = path.read_text().splitlines()
                    window = "\n".join(src_lines[max(0, node.lineno - 16) : node.lineno + 4])
                    splat_sources = (
                        "http_client" in window
                        or "_prepare_client_kwargs" in window
                        or "_bound_client_kwargs" in window
                        or "client_kwargs" in window
                    )
                    if not splat_sources:
                        violations.append(f"{line} {name}(...) without http_client=")
            if name in {"get", "post", "put", "delete", "head", "patch"} and isinstance(node.func, ast.Attribute):
                src_lines = path.read_text().splitlines()
                window = "\n".join(src_lines[max(0, node.lineno - 3) : node.lineno + 6])
                keywords = {k.arg for k in node.keywords}
                receiver = node.func.value
                receiver_name = receiver.id if isinstance(receiver, ast.Name) else None
                # aiohttp: the request goes out on a ClientSession variable
                if receiver_name == "session" and "allow_redirects" not in keywords:
                    violations.append(f"{line} aiohttp session.{name}(...) without allow_redirects=False")
                # requests: the module-prefixed calls
                if receiver_name == "requests" and "allow_redirects" not in keywords:
                    violations.append(f"{line} requests.{name}(...) without allow_redirects=False")
            # the pairing rule: an ASYNC SDK constructor must receive an
            # ASYNC http client (the defect: a sync preparer fed
            # AsyncOpenAI and the SDK raised TypeError at call time)
            if name in {"AsyncOpenAI", "AsyncAzureOpenAI", "AsyncAnthropic", "AsyncAnthropicBedrock"}:
                keywords = {k.arg for k in node.keywords}
                if "http_client" in keywords:
                    src_lines = path.read_text().splitlines()
                    window = "\n".join(src_lines[max(0, node.lineno - 14) : node.lineno + 4])
                    if re.search(r"provider_sync_http_client\(|\bsync_http_client\b|httpx\.Client\(", window):
                        violations.append(f"{line} {name}(...) fed a SYNC http client")
                else:
                    src_lines = path.read_text().splitlines()
                    window = "\n".join(src_lines[max(0, node.lineno - 16) : node.lineno + 4])
                    if "provider_sync_http_client" in window:
                        violations.append(f"{line} {name}(...) built from a sync-client kwargs preparer")
            if name in {"AsyncClient", "Client"}:
                src_lines = path.read_text().splitlines()
                window = "\n".join(src_lines[max(0, node.lineno - 3) : node.lineno + 6])
                if "httpx" in window and "follow_redirects" not in window:
                    violations.append(f"{line} httpx.{name}(...) without follow_redirects=False")
    return violations


def test_every_provider_sdk_call_passes_a_no_redirect_http_client():
    violations = _gate_violations()
    assert not violations, (
        "provider/model HTTP constructions must never follow redirects "
        "(pass http_client= from letta.llm_api.http_clients, allow_redirects=False, "
        "or follow_redirects=False; list a justified exception here): "
        + "; ".join(violations)
    )


def _client(byok_key=None):
    client = OpenAIClient()

    def _sync(_cfg):
        return byok_key, None, None

    async def _async(_cfg):
        return byok_key, None, None

    client.get_byok_overrides = _sync
    client.get_byok_overrides_async = _async
    return client


OLLAMA_BASE = "http://ollama:11434"


def _client_for_endpoint(monkeypatch, endpoint=OLLAMA_BASE + "/v1"):
    """A real OpenAIClient whose BYOK lookup is stubbed and whose server
    endpoint settings point at the local shapes the key binding allows."""
    from letta.llm_api.key_binding import KEYLESS_URL_SETTINGS
    from letta.settings import model_settings

    monkeypatch.setattr(model_settings, "openai_api_base", OLLAMA_BASE, raising=False)
    for name in KEYLESS_URL_SETTINGS:
        monkeypatch.setattr(model_settings, name, None, raising=False)
    monkeypatch.setattr(model_settings, "ollama_base_url", OLLAMA_BASE, raising=False)
    return _client()


def _cfg(endpoint=OLLAMA_BASE + "/v1", provider_name=None):
    return LLMConfig(
        model="gpt-4o-mini",
        model_endpoint=endpoint,
        model_endpoint_type="openai",
        provider_name=provider_name,
        context_window=8192,
    )


def test_the_real_openai_client_does_not_follow_redirects(monkeypatch):
    import openai as _openai

    client = _client_for_endpoint(monkeypatch)
    kwargs = client._prepare_client_kwargs(_cfg())
    real = _openai.OpenAI(**kwargs)
    assert real._client.follow_redirects is False
    real_async = _openai.AsyncOpenAI(**asyncio.run(client._prepare_client_kwargs_async(_cfg())))
    assert real_async._client.follow_redirects is False


def test_a_302_from_the_provider_client_never_moves_off_host(monkeypatch):
    """The exact httpx client an SDK call rides: a 302 must come back
    as-is (one request), never a second request to the redirect
    target."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if len(seen) == 1:
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})
        return httpx.Response(200, json={"ok": True})

    import openai as _openai

    kwargs = _client_for_endpoint(monkeypatch)._prepare_client_kwargs(_cfg())
    real = _openai.OpenAI(**kwargs)
    real._client._transport = httpx.MockTransport(handler)
    response = real._client.get("http://gateway.example.internal/v1/models")
    assert response.status_code == 302
    assert seen == ["http://gateway.example.internal/v1/models"], seen


async def _async_302_check(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})

    import openai as _openai

    kwargs = await _client_for_endpoint(monkeypatch)._prepare_client_kwargs_async(_cfg())

    real = _openai.AsyncOpenAI(**kwargs)
    real._client._transport = httpx.MockTransport(handler)
    response = await real._client.get("http://gateway.example.internal/v1/models")
    return response.status_code, seen


def test_the_async_provider_client_stops_at_a_302(monkeypatch):
    status, seen = asyncio.run(_async_302_check(monkeypatch))
    assert status == 302
    assert seen == ["http://gateway.example.internal/v1/models"], seen


def test_the_alibaba_metadata_address_is_refused():
    assert provider_address_refuse_reason("100.100.100.200") is not None
    assert "metadata" in provider_address_refuse_reason("100.100.100.200")
    # the known ones stay refused, a LAN server stays allowed
    assert provider_address_refuse_reason("169.254.169.254") is not None
    assert provider_address_refuse_reason("192.168.1.20") is None


def _make_app():
    from letta.server.rest_api.middleware.auth import AuthMiddleware
    from letta.server.rest_api.principal import enforce_principal
    from letta.server.rest_api.routers.v1.providers import router as providers_router

    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)
    app.include_router(providers_router, prefix="/v1")
    return app


def _seed_org_user_and_app():
    from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
    from letta.orm.organization import Organization
    from letta.orm.user import User
    from letta.schemas.user import User as UserSchema
    from letta.server.db import db_registry
    from letta.services.user_manager import UserManager

    async def seed():
        org_id = f"org-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(Organization(id=org_id, name="the egress org", privileged_tools=False))
            session.add(User(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
            await session.commit()
        admin = await UserManager().create_actor_async(UserSchema(name="the admin", organization_id=org_id))
        principals = AppPrincipalManager()
        app = await principals.create("the egress app")
        await AppOrganizationManager().attach(app.id, org_id, acknowledged_shared_default=False)
        token = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        await AppCredentialManager().create(app.id, token)
        return admin, token

    return asyncio.run(seed())


@pytest.fixture()
def egress_registry():
    import unittest.mock

    from tests.security.test_opt_out_routes_real_registry import _FakeRegistry, _make_engine

    engine = asyncio.run(_make_engine())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    patches = [
        unittest.mock.patch("letta.server.db.db_registry", fake),
        unittest.mock.patch("letta.services.agent_manager.db_registry", fake),
        unittest.mock.patch("letta.services.user_manager.db_registry", fake),
        unittest.mock.patch("letta.security.agent_security.db_registry", fake, create=True),
        unittest.mock.patch("letta.services.sandbox_config_manager.db_registry", fake),
        unittest.mock.patch("letta.services.organization_manager.db_registry", fake),
        unittest.mock.patch("letta.services.provider_manager.db_registry", fake),
        unittest.mock.patch("letta.orm.app_security_managers.db_registry", fake, create=True),
    ]
    for p in patches:
        p.start()
    yield engine
    for p in patches:
        p.stop()
    _FakeRegistry._current = None
    asyncio.run(engine.dispose())


def test_an_app_refresh_on_a_refused_stored_url_is_refused_with_no_outbound_call(egress_registry):
    from letta.settings import settings as app_settings

    admin, app_token = _seed_org_user_and_app()
    app_headers = {"Authorization": f"Bearer {app_token}", "user_id": admin.id}

    provider = MagicMock()
    provider.id = f"provider-{uuid.uuid4()}"
    provider.base_url = "http://169.254.169.254/v1"
    provider.provider_category = ProviderCategory.byok
    provider.provider_type = MagicMock()

    stub_server = MagicMock()
    stub_server.user_manager = MagicMock()
    stub_server.user_manager.get_actor_or_default_async = AsyncMock(return_value=admin)
    stub_server.provider_manager = MagicMock()
    stub_server.provider_manager.get_provider_async = AsyncMock(return_value=provider)
    stub_server.provider_manager._sync_default_models_for_provider = AsyncMock()

    from letta.server.rest_api.dependencies import get_letta_server

    app = _make_app()
    app.dependency_overrides[get_letta_server] = lambda: stub_server

    async def run():
        import httpx

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            response = await http.patch(f"/v1/providers/{provider.id}/refresh", headers=app_headers)
            return response.status_code, response.text[:200]

    with patch.object(app_settings, "app_allow_user_header", True):
        status, text = asyncio.run(run())

    assert status == 400, (status, text)
    assert stub_server.provider_manager._sync_default_models_for_provider.await_count == 0


def test_the_real_embedding_request_builds_an_async_client_and_answers(monkeypatch):
    """End to end: the kwargs returned for a server-configured
    ollama embedding config must build a REAL AsyncOpenAI (a sync client
    raises TypeError at construction), and request_embeddings must
    return vectors through a MockTransport — no network."""
    import asyncio

    import httpx
    from openai import AsyncOpenAI

    from letta.schemas.embedding_config import EmbeddingConfig

    client = _client_for_endpoint(monkeypatch)
    emb = EmbeddingConfig(
        embedding_model="embeddinggemma",
        embedding_endpoint_type="openai",
        embedding_endpoint=OLLAMA_BASE + "/v1",
        embedding_dim=768,
        batch_size=1,
    )

    async def run():
        kwargs = await client._prepare_client_kwargs_embedding_async(emb)
        return kwargs

    kwargs = asyncio.run(run())
    # construction itself is the assertion: a sync http_client raises TypeError here
    real = AsyncOpenAI(**kwargs)
    assert isinstance(real._client, httpx.AsyncClient)
    assert real._client.follow_redirects is False

    # request_embeddings builds its own client from the preparer: patch
    # the CLIENT FACTORY so the internal construction rides the
    # MockTransport too (proving the pairing end to end)
    captured = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(200, json={"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}], "model": "embeddinggemma", "usage": {"prompt_tokens": 1, "total_tokens": 1}})

    # openai_client binds the factory name at import time — patch THERE
    import letta.llm_api.openai_client as _oc

    def _mock_client(**kwargs):
        return httpx.AsyncClient(follow_redirects=False, transport=httpx.MockTransport(_handler))

    monkeypatch.setattr(_oc, "provider_async_http_client", _mock_client)
    vectors = asyncio.run(client.request_embeddings(["hello"], emb))
    assert vectors and vectors[0] == [0.1, 0.2, 0.3]
    assert captured["url"].startswith(OLLAMA_BASE)
