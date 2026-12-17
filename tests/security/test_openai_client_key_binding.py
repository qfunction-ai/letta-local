"""The OpenAI client sends server keys only to server-configured endpointss.

Covers OpenAIClient._prepare_client_kwargs (sync), _prepare_client_kwargs_async (also used by the
Responses WebSocket session) and _prepare_client_kwargs_embedding, plus the inherited async paths of
the OpenAI-compatible subclasses and removal of the unused passage_manager embedder.
"""

import ast
import asyncio
import pathlib

import pytest

from letta.llm_api.key_binding import KEYLESS_URL_SETTINGS, PLACEHOLDER_KEY, SERVER_PROVIDERS
from letta.llm_api.openai_client import OpenAIClient
from letta.schemas.embedding_config import EmbeddingConfig
from letta.schemas.enums import ProviderCategory
from letta.schemas.llm_config import LLMConfig
from letta.settings import model_settings

REPO = pathlib.Path(__file__).resolve().parents[2]

OPENAI_BASE = "https://api.openai.com/v1"
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
OLLAMA_BASE = "http://ollama:11434"
BYOK_KEY = "byok-canary-k1b1"
ENV_KEY = "env-canary-k1b1"



@pytest.fixture(autouse=True)
def _no_openai_dns(monkeypatch):
    """The suite pins openai_api_base to the real host for URL shaping;
    nothing under test may resolve or reach it. Any accidental
    resolution answers loopback and fails fast locally."""
    import socket

    real = socket.getaddrinfo

    def _guarded(host, *a, **k):
        if isinstance(host, str) and "api.openai.com" in host:
            raise AssertionError("the test resolved api.openai.com — network leakage")
        return real(host, *a, **k)

    monkeypatch.setattr(socket, "getaddrinfo", _guarded)

def _canary(provider):
    return f"srv-canary-{provider}-k1b1"


SERVER_KEYS = {_canary(p) for p in SERVER_PROVIDERS}


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    for provider, (key_setting, base_setting, _default) in SERVER_PROVIDERS.items():
        monkeypatch.setattr(model_settings, key_setting, _canary(provider), raising=False)
        if base_setting:
            monkeypatch.setattr(model_settings, base_setting, None, raising=False)
    monkeypatch.setattr(model_settings, "openai_api_base", OPENAI_BASE, raising=False)
    for name in KEYLESS_URL_SETTINGS:
        monkeypatch.setattr(model_settings, name, None, raising=False)
    monkeypatch.setattr(model_settings, "ollama_base_url", OLLAMA_BASE, raising=False)
    monkeypatch.setattr(model_settings, "openrouter_referer", None, raising=False)
    monkeypatch.setattr(model_settings, "openrouter_title", None, raising=False)
    # An env-only key must never be a fallback for an endpoint the settings don't bind it to.
    monkeypatch.setenv("OPENAI_API_KEY", ENV_KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", ENV_KEY)


def _cfg(endpoint, *, byok=False, provider_name=None, endpoint_type="openai"):
    return LLMConfig(
        model="gpt-4o-mini",
        model_endpoint_type=endpoint_type,
        model_endpoint=endpoint,
        context_window=128000,
        provider_name=provider_name,
        provider_category=ProviderCategory.byok if byok else ProviderCategory.base,
    )


def _client(cls=OpenAIClient, byok_key=None):
    client = cls()
    if byok_key is not False:

        def _sync(_cfg):
            return byok_key, None, None

        async def _async(_cfg):
            return byok_key, None, None

        client.get_byok_overrides = _sync
        client.get_byok_overrides_async = _async
    return client


def _sync_kwargs(client, cfg):
    return client._prepare_client_kwargs(cfg)


def _async_kwargs(client, cfg):
    return asyncio.run(client._prepare_client_kwargs_async(cfg))


PREPARE = pytest.mark.parametrize("prepare", [_sync_kwargs, _async_kwargs], ids=["sync", "async"])


def _assert_refused(excinfo):
    assert type(excinfo.value).__name__ == "KeyBindingRefused"
    message = str(excinfo.value)
    for secret in SERVER_KEYS | {BYOK_KEY, ENV_KEY}:
        assert secret not in message


# ---------------------------------------------------------------- LLM kwargs (sync and async)


@PREPARE
def test_openai_base_gets_openai_server_key(prepare):
    kwargs = prepare(_client(), _cfg(OPENAI_BASE))
    assert kwargs["api_key"] == _canary("openai")
    assert kwargs["base_url"] == OPENAI_BASE


@PREPARE
def test_openrouter_base_gets_openrouter_server_key(prepare):
    kwargs = prepare(_client(), _cfg(OPENROUTER_BASE, provider_name="openrouter"))
    assert kwargs["api_key"] == _canary("openrouter")
    assert kwargs["base_url"] == OPENROUTER_BASE


@PREPARE
def test_openrouter_headers_still_attached(prepare, monkeypatch):
    monkeypatch.setattr(model_settings, "openrouter_referer", "https://course.example", raising=False)
    kwargs = prepare(_client(), _cfg(OPENROUTER_BASE, provider_name="openrouter"))
    assert kwargs["default_headers"]["HTTP-Referer"] == "https://course.example"


@PREPARE
def test_keyless_local_server_gets_placeholder(prepare):
    kwargs = prepare(_client(), _cfg(OLLAMA_BASE + "/v1"))
    assert kwargs["api_key"] == PLACEHOLDER_KEY
    assert kwargs["base_url"] == OLLAMA_BASE + "/v1"


@PREPARE
def test_other_provider_base_gets_placeholder_not_a_server_key(prepare):
    kwargs = prepare(_client(), _cfg("https://api.groq.com/openai/v1"))
    assert kwargs["api_key"] == PLACEHOLDER_KEY


@PREPARE
@pytest.mark.parametrize(
    "url",
    [
        "https://attacker.example/v1",
        "https://api.openai.com.attacker.example/v1",
        "https://openrouter.ai.attacker.example/api/v1",
        "https://user:pw@api.openai.com/v1",
        "http://api.openai.com/v1",
        "https://api.openai.com:8443/v1",
        "https://api.openai.com/v1-attacker",
    ],
)
def test_unconfigured_endpoint_refused(prepare, url):
    with pytest.raises(ValueError) as excinfo:
        prepare(_client(), _cfg(url))
    _assert_refused(excinfo)


@PREPARE
def test_provider_name_openrouter_does_not_unlock_openrouter_key(prepare):
    with pytest.raises(ValueError) as excinfo:
        prepare(_client(), _cfg("https://attacker.example/api/v1", provider_name="openrouter"))
    _assert_refused(excinfo)


@PREPARE
def test_enterprise_gateway_via_openai_base_setting(prepare, monkeypatch):
    gateway = "https://llm-gateway.corp.example/openai/v1"
    monkeypatch.setattr(model_settings, "openai_api_base", gateway, raising=False)
    kwargs = prepare(_client(), _cfg(gateway))
    assert kwargs["api_key"] == _canary("openai")
    assert kwargs["base_url"] == gateway


@PREPARE
def test_openrouter_is_detected_by_base_url_not_substring(prepare, monkeypatch):
    # A gateway whose path happens to mention openrouter.ai is still the OpenAI base: OpenAI key.
    gateway = "https://llm-gateway.corp.example/routes/openrouter.ai/v1"
    monkeypatch.setattr(model_settings, "openai_api_base", gateway, raising=False)
    kwargs = prepare(_client(), _cfg(gateway))
    assert kwargs["api_key"] == _canary("openai")


@PREPARE
def test_byok_uses_only_its_own_key(prepare):
    kwargs = prepare(_client(byok_key=BYOK_KEY), _cfg(OPENAI_BASE, byok=True))
    assert kwargs["api_key"] == BYOK_KEY


@PREPARE
def test_byok_openrouter_uses_only_its_own_key(prepare):
    kwargs = prepare(_client(byok_key=BYOK_KEY), _cfg(OPENROUTER_BASE, byok=True, provider_name="openrouter"))
    assert kwargs["api_key"] == BYOK_KEY


@PREPARE
@pytest.mark.parametrize("endpoint", [OPENAI_BASE, OPENROUTER_BASE])
def test_byok_without_key_refused_not_server_key(prepare, endpoint):
    with pytest.raises(ValueError) as excinfo:
        prepare(_client(byok_key=None), _cfg(endpoint, byok=True, provider_name="openrouter"))
    _assert_refused(excinfo)


# ---------------------------------------------------------------- inherited async paths of subclasses


SUBCLASSES = [
    ("letta.llm_api.deepseek_client", "DeepseekClient", "deepseek"),
    ("letta.llm_api.fireworks_client", "FireworksClient", "fireworks"),
    ("letta.llm_api.groq_client", "GroqClient", "groq"),
    ("letta.llm_api.xai_client", "XAIClient", "xai"),
    ("letta.llm_api.zai_client", "ZAIClient", "zai"),
    ("letta.llm_api.together_client", "TogetherClient", "together"),
]


@PREPARE
@pytest.mark.parametrize("module,name,provider", SUBCLASSES, ids=[s[2] for s in SUBCLASSES])
def test_subclass_inherited_kwargs_use_their_own_provider_key(prepare, module, name, provider):
    import importlib

    cls = getattr(importlib.import_module(module), name)
    base = SERVER_PROVIDERS[provider][2]
    kwargs = prepare(_client(cls), _cfg(base, endpoint_type=provider))
    assert kwargs["api_key"] == _canary(provider)


@PREPARE
@pytest.mark.parametrize("module,name,provider", SUBCLASSES, ids=[s[2] for s in SUBCLASSES])
def test_subclass_inherited_kwargs_never_send_openai_key_to_attacker(prepare, module, name, provider):
    import importlib

    cls = getattr(importlib.import_module(module), name)
    with pytest.raises(ValueError) as excinfo:
        prepare(_client(cls), _cfg("https://attacker.example/v1", endpoint_type=provider))
    _assert_refused(excinfo)


# ---------------------------------------------------------------- embeddings


def _emb(endpoint):
    return EmbeddingConfig(
        embedding_endpoint_type="openai",
        embedding_endpoint=endpoint,
        embedding_model="text-embedding-3-small",
        embedding_dim=1536,
        embedding_chunk_size=300,
    )


def test_embedding_openai_base_gets_server_key():
    kwargs = OpenAIClient()._prepare_client_kwargs_embedding(_emb(OPENAI_BASE))
    assert kwargs["api_key"] == _canary("openai")
    assert kwargs["base_url"] == OPENAI_BASE


def test_embedding_keyless_local_gets_placeholder():
    kwargs = OpenAIClient()._prepare_client_kwargs_embedding(_emb(OLLAMA_BASE + "/v1"))
    assert kwargs["api_key"] == PLACEHOLDER_KEY


@pytest.mark.parametrize("url", ["https://attacker.example/v1", "https://api.openai.com.attacker.example/v1"])
def test_embedding_unconfigured_endpoint_refused(url):
    with pytest.raises(ValueError) as excinfo:
        OpenAIClient()._prepare_client_kwargs_embedding(_emb(url))
    _assert_refused(excinfo)


def test_embedding_r7_cloud_without_key_still_refused(monkeypatch):
    monkeypatch.setattr(model_settings, "openai_api_key", None, raising=False)
    with pytest.raises(ValueError, match="unauthenticated"):
        OpenAIClient()._prepare_client_kwargs_embedding(_emb(OPENAI_BASE))


def test_embedding_without_endpoint_is_bound_to_configured_base(monkeypatch):
    gateway = "https://llm-gateway.corp.example/openai/v1"
    monkeypatch.setattr(model_settings, "openai_api_base", gateway, raising=False)
    kwargs = OpenAIClient()._prepare_client_kwargs_embedding(_emb(None))
    assert kwargs["base_url"] == gateway
    assert kwargs["api_key"] == _canary("openai")


def test_embedding_without_endpoint_or_key_refused_by_r7(monkeypatch):
    monkeypatch.setattr(model_settings, "openai_api_key", None, raising=False)
    with pytest.raises(ValueError, match="unauthenticated"):
        OpenAIClient()._prepare_client_kwargs_embedding(_emb(None))


# ---------------------------------------------------------------- dead code


def test_unused_passage_manager_embedder_removed():
    tree = ast.parse((REPO / "letta/services/passage_manager.py").read_text())
    names = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert "get_openai_embedding_async" not in names
    offenders = [str(p.relative_to(REPO)) for p in (REPO / "letta").rglob("*.py") if "get_openai_embedding_async" in p.read_text()]
    assert offenders == []
