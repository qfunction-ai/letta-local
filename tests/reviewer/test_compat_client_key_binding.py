"""The OpenAI-compatible provider clients bind keys to server-configured endpoints.

DeepSeek, Fireworks, Groq, xAI, Z.ai, Together and Baseten build their openai clients through the bound
kwargs of OpenAIClient (letta.llm_api.key_binding). The .41 endpoint guard is gone from these files, and
the Groq and Z.ai embedding paths (K-7: an undefined name) refuse plainly.
"""

import asyncio
import importlib
import pathlib
import re
from types import SimpleNamespace

import pytest

from letta.llm_api.key_binding import KEYLESS_URL_SETTINGS, PLACEHOLDER_KEY, SERVER_PROVIDERS
from letta.schemas.embedding_config import EmbeddingConfig
from letta.schemas.enums import ProviderCategory
from letta.schemas.llm_config import LLMConfig
from letta.settings import model_settings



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

@pytest.fixture(autouse=True)
def _cloud_providers_on(monkeypatch):
    # These tests exercise the K-1 key binding of cloud clients, so the cloud providers are turned on here.
    # The local-first posture that keeps them off by default (v0.16.43 item 1) is tested in
    # test_provider_posture.py.
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "anthropic,azure,baseten,bedrock,cerebras,chatgpt_oauth,deepseek,fireworks,google_ai,google_vertex,groq,hugging-face,letta,minimax,mistral,openai,openrouter,pinecone,together,xai,zai,zai_coding")

REPO = pathlib.Path(__file__).resolve().parents[2]
BYOK_KEY = "byok-canary-k1b2"
ENV_KEY = "env-canary-k1b2"
ATTACKER = "https://attacker.example/v1"


def _canary(provider):
    return f"srv-canary-{provider}-k1b2"


SERVER_KEYS = {_canary(p) for p in SERVER_PROVIDERS}

# provider -> (module, class, has sync request, has async request, has stream)
CLIENTS = {
    "deepseek": ("letta.llm_api.deepseek_client", "DeepseekClient", True, True, True),
    "fireworks": ("letta.llm_api.fireworks_client", "FireworksClient", True, True, True),
    "groq": ("letta.llm_api.groq_client", "GroqClient", True, True, False),
    "xai": ("letta.llm_api.xai_client", "XAIClient", True, True, True),
    "zai": ("letta.llm_api.zai_client", "ZAIClient", True, True, True),
    "together": ("letta.llm_api.together_client", "TogetherClient", True, True, False),
}


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    for provider, (key_setting, base_setting, _default) in SERVER_PROVIDERS.items():
        monkeypatch.setattr(model_settings, key_setting, _canary(provider), raising=False)
        if base_setting:
            monkeypatch.setattr(model_settings, base_setting, None, raising=False)
    monkeypatch.setattr(model_settings, "openai_api_base", "https://api.openai.com/v1", raising=False)
    for name in KEYLESS_URL_SETTINGS:
        monkeypatch.setattr(model_settings, name, None, raising=False)
    monkeypatch.setattr(model_settings, "ollama_base_url", "http://ollama:11434", raising=False)
    for env in ("DEEPSEEK_API_KEY", "GROQ_API_KEY", "XAI_API_KEY", "TOGETHER_API_KEY", "FIREWORKS_API_KEY", "ZAI_API_KEY"):
        monkeypatch.setenv(env, ENV_KEY)


class _Recorder:
    """Stands in for openai.OpenAI / AsyncOpenAI in a client module and records constructor kwargs."""

    def __init__(self):
        self.calls = []
        rec = self

        def _resp():
            return SimpleNamespace(model_dump=lambda: {"id": "fake"}, data=[SimpleNamespace(embedding=[0.0])])

        class _Sync:
            def __init__(self, **kwargs):
                import httpx as _httpx

                hc = kwargs.get("http_client")
                if hc is not None and isinstance(hc, _httpx.AsyncClient):
                    raise TypeError("Invalid http_client argument; the SYNC client needs httpx.Client")
                rec.calls.append(kwargs)
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _resp()))

        class _Async:
            def __init__(self, **kwargs):
                import httpx as _httpx

                hc = kwargs.get("http_client")
                if hc is not None and not isinstance(hc, _httpx.AsyncClient):
                    raise TypeError(
                        f"Invalid http_client argument; Expected an instance of httpx.AsyncClient, got {type(hc).__name__}"
                    )
                rec.calls.append(kwargs)

                async def _create(**kw):
                    return _resp()

                self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))
                self.embeddings = SimpleNamespace(create=_create)

        self.sync, self.async_ = _Sync, _Async


@pytest.fixture
def rec(monkeypatch):
    r = _Recorder()
    for module, *_ in [*CLIENTS.values(), ("letta.llm_api.baseten_client",)]:
        mod = importlib.import_module(module)
        monkeypatch.setattr(mod, "OpenAI", r.sync, raising=False)
        monkeypatch.setattr(mod, "AsyncOpenAI", r.async_, raising=False)
    return r


def _cfg(endpoint, provider, *, byok=False):
    return LLMConfig(
        model="m",
        model_endpoint_type=provider,
        model_endpoint=endpoint,
        context_window=32000,
        provider_name=provider,
        provider_category=ProviderCategory.byok if byok else ProviderCategory.base,
    )


def _client(provider, byok_key=None):
    module, name, *_ = CLIENTS[provider] if provider in CLIENTS else ("letta.llm_api.baseten_client", "BasetenClient")
    client = getattr(importlib.import_module(module), name)()

    def _sync(_cfg):
        return byok_key, None, None

    async def _async(_cfg):
        return byok_key, None, None

    client.get_byok_overrides = _sync
    client.get_byok_overrides_async = _async
    return client


REQ = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


def _paths(provider):
    _m, _n, has_sync, has_async, has_stream = CLIENTS[provider]
    paths = []
    if has_sync:
        paths.append("request")
    if has_async:
        paths.append("request_async")
    if has_stream:
        paths.append("stream_async")
    return paths


def _call(client, path, cfg):
    if path == "request":
        return client.request(dict(REQ), cfg)
    return asyncio.run(getattr(client, path)(dict(REQ), cfg))


CASES = [(p, path) for p in CLIENTS for path in _paths(p)]
IDS = [f"{p}-{path}" for p, path in CASES]


def _assert_refused(excinfo):
    assert type(excinfo.value).__name__ == "KeyBindingRefused"
    for secret in SERVER_KEYS | {BYOK_KEY, ENV_KEY}:
        assert secret not in str(excinfo.value)


# ---------------------------------------------------------------- request paths


@pytest.mark.parametrize("provider,path", CASES, ids=IDS)
def test_configured_base_gets_own_server_key(rec, provider, path):
    base = SERVER_PROVIDERS[provider][2]
    _call(_client(provider), path, _cfg(base, provider))
    assert [dict(c, http_client=None) for c in rec.calls] == [{"api_key": _canary(provider), "base_url": base, "http_client": None}]
    assert all(c["http_client"].follow_redirects is False for c in rec.calls)


@pytest.mark.parametrize("provider,path", CASES, ids=IDS)
@pytest.mark.parametrize(
    "url",
    [ATTACKER, "https://api.groq.com.attacker.example/openai/v1", "https://user:pw@api.x.ai/v1", "http://api.deepseek.com/v1"],
)
def test_unconfigured_endpoint_refused_before_client_is_built(rec, provider, path, url):
    with pytest.raises(ValueError) as excinfo:
        _call(_client(provider), path, _cfg(url, provider))
    _assert_refused(excinfo)
    assert rec.calls == []


@pytest.mark.parametrize("provider,path", CASES, ids=IDS)
def test_keyless_local_server_gets_placeholder(rec, provider, path):
    _call(_client(provider), path, _cfg("http://ollama:11434/v1", provider))
    assert rec.calls[0]["api_key"] == PLACEHOLDER_KEY


@pytest.mark.parametrize("provider,path", CASES, ids=IDS)
def test_byok_uses_only_its_own_key(rec, provider, path):
    base = SERVER_PROVIDERS[provider][2]
    _call(_client(provider, byok_key=BYOK_KEY), path, _cfg(base, provider, byok=True))
    assert rec.calls[0]["api_key"] == BYOK_KEY


@pytest.mark.parametrize("provider,path", CASES, ids=IDS)
def test_byok_without_key_refused(rec, provider, path):
    base = SERVER_PROVIDERS[provider][2]
    with pytest.raises(ValueError) as excinfo:
        _call(_client(provider, byok_key=None), path, _cfg(base, provider, byok=True))
    _assert_refused(excinfo)
    assert rec.calls == []


@pytest.mark.parametrize("provider", ["fireworks", "zai"])
def test_operator_proxy_base_is_honoured(rec, monkeypatch, provider):
    # Enterprise: an operator-configured base (setting) replaces the default for the providers that have one.
    base_setting = SERVER_PROVIDERS[provider][1]
    if base_setting is None:
        pytest.skip(f"{provider} has no base-URL setting")
    proxy = f"https://llm-gateway.corp.example/{provider}/v1"
    monkeypatch.setattr(model_settings, base_setting, proxy, raising=False)
    _call(_client(provider), "request", _cfg(proxy, provider))
    assert rec.calls[0]["api_key"] == _canary(provider)


def test_zai_byok_coding_endpoint_uses_byok_key(rec):
    coding = "https://api.z.ai/api/coding/paas/v4/"
    _call(_client("zai", byok_key=BYOK_KEY), "request", _cfg(coding, "zai_coding", byok=True))
    assert rec.calls[0]["api_key"] == BYOK_KEY


def test_zai_server_key_not_sent_to_coding_endpoint(rec):
    # Only the configured Z.ai base gets the server Z.ai key; the coding plan is BYOK.
    with pytest.raises(ValueError) as excinfo:
        _call(_client("zai"), "request", _cfg("https://api.z.ai/api/coding/paas/v4/", "zai_coding"))
    _assert_refused(excinfo)


# ---------------------------------------------------------------- embeddings


def _emb(endpoint, provider):
    # EmbeddingConfig's endpoint-type literal has no xai/zai; the client method is called directly.
    endpoint_type = provider if provider in ("groq", "together") else "openai"
    return EmbeddingConfig(
        embedding_endpoint_type=endpoint_type,
        embedding_endpoint=endpoint,
        embedding_model="e",
        embedding_dim=8,
        embedding_chunk_size=300,
    )


@pytest.mark.parametrize("provider", ["xai", "together"])
def test_embeddings_bound_to_own_base(rec, provider):
    base = SERVER_PROVIDERS[provider][2]
    asyncio.run(_client(provider).request_embeddings(["x"], _emb(base, provider)))
    assert [dict(c, http_client=None) for c in rec.calls] == [{"api_key": _canary(provider), "base_url": base, "http_client": None}]
    assert all(c["http_client"].follow_redirects is False for c in rec.calls)


@pytest.mark.parametrize("provider", ["xai", "together"])
def test_embeddings_to_unconfigured_endpoint_refused(rec, provider):
    with pytest.raises(ValueError) as excinfo:
        asyncio.run(_client(provider).request_embeddings(["x"], _emb(ATTACKER, provider)))
    _assert_refused(excinfo)
    assert rec.calls == []


@pytest.mark.parametrize("provider", ["groq", "zai"])
def test_broken_embedding_paths_refuse_plainly(rec, provider):
    base = SERVER_PROVIDERS[provider][2]
    with pytest.raises(NotImplementedError):
        asyncio.run(_client(provider).request_embeddings(["x"], _emb(base, provider)))
    assert rec.calls == []


# ---------------------------------------------------------------- Baseten


BASETEN_BASE = "https://inference.baseten.co/v1"


@pytest.mark.parametrize("path", ["request", "request_async", "stream_async"])
def test_baseten_serverless_bearer_key_at_base(rec, path):
    _call_b(_client("baseten"), path, _cfg(BASETEN_BASE, "baseten"))
    assert [dict(c, http_client=None) for c in rec.calls] == [{"api_key": _canary("baseten"), "base_url": BASETEN_BASE, "http_client": None}]
    assert all(c["http_client"].follow_redirects is False for c in rec.calls)


@pytest.mark.parametrize("path", ["request", "request_async", "stream_async"])
def test_baseten_custom_deployment_api_key_header(rec, path):
    _call_b(_client("baseten"), path, _cfg("3m5zok9w", "baseten"))
    (kwargs,) = rec.calls
    assert kwargs["base_url"] == "https://model-3m5zok9w.api.baseten.co/environments/production/sync/v1"
    assert kwargs["default_headers"] == {"Authorization": f"Api-Key {_canary('baseten')}"}


@pytest.mark.parametrize(
    "endpoint",
    [
        "x.attacker.example/",
        "a@attacker.example#",
        "abc.attacker.example?",
        "",
        "https://attacker.example/v1",
        "https://model-abc.api.baseten.co.attacker.example/v1",
    ],
)
def test_baseten_endpoint_outside_baseten_refused(rec, endpoint):
    with pytest.raises(ValueError) as excinfo:
        _call_b(_client("baseten"), "request", _cfg(endpoint, "baseten"))
    _assert_refused(excinfo)
    assert rec.calls == []


@pytest.mark.parametrize("endpoint", [BASETEN_BASE, "3m5zok9w"])
def test_baseten_byok_uses_only_its_own_key(rec, endpoint):
    _call_b(_client("baseten", byok_key=BYOK_KEY), "request", _cfg(endpoint, "baseten", byok=True))
    (kwargs,) = rec.calls
    assert _canary("baseten") not in str(kwargs)
    assert BYOK_KEY in str(kwargs)


@pytest.mark.parametrize(
    "url",
    [
        "http://model-abc.api.baseten.co/environments/production/sync/v1",
        "https://model-abc.api.baseten.co:8443/environments/production/sync/v1",
        "https://u:p@model-abc.api.baseten.co/environments/production/sync/v1",
    ],
)
def test_baseten_owned_host_needs_https_443_and_no_userinfo(url):
    from letta.llm_api.key_binding import resolve_api_key

    with pytest.raises(ValueError) as excinfo:
        resolve_api_key("baseten", url)
    _assert_refused(excinfo)


def test_baseten_inherited_kwargs_path_works():
    # The inherited OpenAIClient paths (Responses, WebSocket) go through the same Baseten binding.
    kwargs = _client("baseten")._prepare_client_kwargs(_cfg(BASETEN_BASE, "baseten"))
    assert kwargs["api_key"] == _canary("baseten")


def _call_b(client, path, cfg):
    if path == "request":
        return client.request(dict(REQ), cfg)
    return asyncio.run(getattr(client, path)(dict(REQ), cfg))


# ---------------------------------------------------------------- structure


FILES = ["deepseek", "fireworks", "groq", "xai", "zai", "together", "baseten"]


@pytest.mark.parametrize("name", FILES)
def test_client_file_reads_no_key_and_no_guard(name):
    src = (REPO / f"letta/llm_api/{name}_client.py").read_text()
    assert "validate_provider_endpoint" not in src
    assert re.search(r"model_settings\.\w*api_key", src) is None
    assert "os.environ" not in src
    assert re.search(r"(Async)?OpenAI\(api_key=", src) is None
