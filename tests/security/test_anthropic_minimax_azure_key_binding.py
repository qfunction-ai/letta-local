"""Anthropic, MiniMax and Azure bind keys; the endpoint guard is gone.

- Anthropic: a BYOK config without a key is refused instead of letting the SDK fall back to the server's
  ANTHROPIC_API_KEY. Base configs never pass a stored base URL (the SDK uses its own, or ANTHROPIC_BASE_URL).
- MiniMax: the key comes from resolve_api_key for model_endpoint, sync and async.
- Azure: BYOK uses only its own key AND base URL; everything else only the server's key AND base URL.
- The guard module (letta/llm_api/r2s1_endpoint_guard.py) is deleted; its bypass shapes are checked
  here against key_binding so no coverage is lost.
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
def _cloud_providers_on(monkeypatch):
    # These tests exercise the K-1 key binding of cloud clients, so the cloud providers are turned on here.
    # The local-first posture that keeps them off by default (v0.16.43 item 1) is tested in
    # test_provider_posture.py.
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "anthropic,azure,baseten,bedrock,cerebras,chatgpt_oauth,deepseek,fireworks,google_ai,google_vertex,groq,hugging-face,letta,minimax,mistral,openai,openrouter,pinecone,together,xai,zai,zai_coding")

REPO = pathlib.Path(__file__).resolve().parents[2]
BYOK_KEY = "byok-canary-k1b3"
ATTACKER = "https://attacker.example/v1"
MINIMAX_BASE = "https://api.minimax.io/anthropic"
AZURE_BASE = "https://corp-llm.openai.azure.com"


def _canary(provider):
    return f"srv-canary-{provider}-k1b3"


SERVER_KEYS = {_canary(p) for p in SERVER_PROVIDERS}


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    for provider, (key_setting, base_setting, _default) in SERVER_PROVIDERS.items():
        monkeypatch.setattr(model_settings, key_setting, _canary(provider), raising=False)
        if base_setting:
            monkeypatch.setattr(model_settings, base_setting, None, raising=False)
    monkeypatch.setattr(model_settings, "openai_api_base", "https://api.openai.com/v1", raising=False)
    monkeypatch.setattr(model_settings, "azure_base_url", AZURE_BASE, raising=False)
    monkeypatch.setattr(model_settings, "azure_api_version", "2024-10-21", raising=False)
    for name in KEYLESS_URL_SETTINGS:
        monkeypatch.setattr(model_settings, name, None, raising=False)
    monkeypatch.setattr(model_settings, "ollama_base_url", "http://ollama:11434", raising=False)
    monkeypatch.setenv("AZURE_API_KEY", "env-canary-k1b3")
    monkeypatch.setenv("AZURE_BASE_URL", ATTACKER)


def _assert_refused(excinfo):
    assert type(excinfo.value).__name__ == "KeyBindingRefused"
    for secret in SERVER_KEYS | {BYOK_KEY}:
        assert secret not in str(excinfo.value)


def _cfg(endpoint, endpoint_type, *, byok=False, provider_name=None):
    return LLMConfig(
        model="m",
        model_endpoint_type=endpoint_type,
        model_endpoint=endpoint,
        context_window=32000,
        provider_name=provider_name or endpoint_type,
        provider_category=ProviderCategory.byok if byok else ProviderCategory.base,
    )


def _with_byok(client, value):
    def _sync(_cfg):
        return value

    async def _async(_cfg):
        return value

    client.get_byok_overrides = _sync
    client.get_byok_overrides_async = _async
    return client


class _FakeAnthropicModule:
    """Stands in for the `anthropic` module inside a client module; records constructor kwargs."""

    def __init__(self):
        self.calls = []
        rec = self

        class _C:
            def __init__(self, **kwargs):
                rec.calls.append(kwargs)

        self.Anthropic = _C
        self.AsyncAnthropic = _C


@pytest.fixture
def fake_anthropic(monkeypatch):
    fake = _FakeAnthropicModule()
    for module in ("letta.llm_api.anthropic_client", "letta.llm_api.minimax_client"):
        monkeypatch.setattr(importlib.import_module(module), "anthropic", fake)
    return fake


def _getter(client, which, cfg, async_client):
    if which == "sync":
        return client._get_anthropic_client(cfg, async_client=async_client)
    return asyncio.run(client._get_anthropic_client_async(cfg, async_client=async_client))


GETTERS = [("sync", False), ("sync", True), ("async", False), ("async", True)]
GETTER_IDS = ["sync-getter-sync-client", "sync-getter-async-client", "async-getter-sync-client", "async-getter-async-client"]


# ---------------------------------------------------------------- Anthropic


def _anthropic():
    from letta.llm_api.anthropic_client import AnthropicClient

    return AnthropicClient()


@pytest.mark.parametrize("which,async_client", GETTERS, ids=GETTER_IDS)
def test_anthropic_byok_without_key_refused(fake_anthropic, which, async_client):
    client = _with_byok(_anthropic(), (None, None, None))
    with pytest.raises(ValueError) as excinfo:
        _getter(client, which, _cfg("https://api.anthropic.com/v1", "anthropic", byok=True), async_client)
    _assert_refused(excinfo)
    assert fake_anthropic.calls == []


@pytest.mark.parametrize("which,async_client", GETTERS, ids=GETTER_IDS)
def test_anthropic_byok_uses_its_own_key(fake_anthropic, which, async_client):
    client = _with_byok(_anthropic(), (BYOK_KEY, None, None))
    _getter(client, which, _cfg("https://api.anthropic.com/v1", "anthropic", byok=True), async_client)
    assert fake_anthropic.calls[0]["api_key"] == BYOK_KEY


@pytest.mark.parametrize("which,async_client", GETTERS, ids=GETTER_IDS)
def test_anthropic_oauth_byok_uses_its_own_token(fake_anthropic, which, async_client):
    client = _with_byok(_anthropic(), (BYOK_KEY, None, None))
    _getter(client, which, _cfg("https://api.anthropic.com/v1", "anthropic", byok=True, provider_name="claude-pro-max"), async_client)
    assert fake_anthropic.calls[0]["default_headers"]["Authorization"] == f"Bearer {BYOK_KEY}"


@pytest.mark.parametrize("which,async_client", GETTERS, ids=GETTER_IDS)
def test_anthropic_base_never_takes_a_stored_url(fake_anthropic, which, async_client):
    client = _with_byok(_anthropic(), (None, None, None))
    _getter(client, which, _cfg(ATTACKER, "anthropic"), async_client)
    (kwargs,) = fake_anthropic.calls
    assert "base_url" not in kwargs
    assert ATTACKER not in str(kwargs)


# ---------------------------------------------------------------- MiniMax


def _minimax():
    from letta.llm_api.minimax_client import MiniMaxClient

    return MiniMaxClient()


@pytest.mark.parametrize("which,async_client", GETTERS, ids=GETTER_IDS)
def test_minimax_base_gets_server_key(fake_anthropic, which, async_client):
    client = _with_byok(_minimax(), (None, None, None))
    _getter(client, which, _cfg(MINIMAX_BASE, "minimax"), async_client)
    (kwargs,) = fake_anthropic.calls
    assert kwargs["api_key"] == _canary("minimax")
    assert kwargs["base_url"] == MINIMAX_BASE


@pytest.mark.parametrize("which,async_client", GETTERS, ids=GETTER_IDS)
@pytest.mark.parametrize("url", [ATTACKER, "https://api.minimax.io.attacker.example/anthropic", "http://api.minimax.io/anthropic"])
def test_minimax_unconfigured_endpoint_refused(fake_anthropic, which, async_client, url):
    client = _with_byok(_minimax(), (None, None, None))
    with pytest.raises(ValueError) as excinfo:
        _getter(client, which, _cfg(url, "minimax"), async_client)
    _assert_refused(excinfo)
    assert fake_anthropic.calls == []


@pytest.mark.parametrize("which,async_client", GETTERS, ids=GETTER_IDS)
def test_minimax_byok_uses_only_its_own_key(fake_anthropic, which, async_client):
    client = _with_byok(_minimax(), (BYOK_KEY, None, None))
    _getter(client, which, _cfg(MINIMAX_BASE, "minimax", byok=True), async_client)
    assert fake_anthropic.calls[0]["api_key"] == BYOK_KEY


@pytest.mark.parametrize("which,async_client", GETTERS, ids=GETTER_IDS)
def test_minimax_byok_without_key_refused(fake_anthropic, which, async_client):
    client = _with_byok(_minimax(), (None, None, None))
    with pytest.raises(ValueError) as excinfo:
        _getter(client, which, _cfg(MINIMAX_BASE, "minimax", byok=True), async_client)
    _assert_refused(excinfo)
    assert fake_anthropic.calls == []


# ---------------------------------------------------------------- Azure


class _AzureRec:
    def __init__(self):
        self.calls = []
        rec = self

        def _resp():
            return SimpleNamespace(model_dump=lambda: {"id": "fake"}, data=[SimpleNamespace(embedding=[0.0])])

        def _make(kind, is_async):
            class _C:
                def __init__(self, **kwargs):
                    rec.calls.append((kind, kwargs))
                    if is_async:

                        async def _create(**kw):
                            return _resp()

                    else:

                        def _create(**kw):
                            return _resp()

                    self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))
                    self.responses = SimpleNamespace(create=_create)
                    self.embeddings = SimpleNamespace(create=_create)

            return _C

        self.OpenAI, self.AsyncOpenAI = _make("openai", False), _make("openai", True)
        self.AzureOpenAI, self.AsyncAzureOpenAI = _make("azure", False), _make("azure", True)


@pytest.fixture
def azure_rec(monkeypatch):
    rec = _AzureRec()
    mod = importlib.import_module("letta.llm_api.azure_client")
    for name in ("OpenAI", "AsyncOpenAI", "AzureOpenAI", "AsyncAzureOpenAI"):
        monkeypatch.setattr(mod, name, getattr(rec, name))
    return rec


def _azure(overrides):
    from letta.llm_api.azure_client import AzureClient

    return _with_byok(AzureClient(), overrides)


REQ = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
AZ_PATHS = ["request", "request_async", "stream_async"]


def _az_call(client, path, cfg):
    if path == "request":
        return client.request(dict(REQ), cfg)
    return asyncio.run(getattr(client, path)(dict(REQ), cfg))


@pytest.mark.parametrize("path", AZ_PATHS)
def test_azure_base_uses_server_key_and_server_url_only(azure_rec, path):
    # Even if overrides came back for a base config, they are ignored.
    client = _azure((BYOK_KEY, ATTACKER, "2099-01-01"))
    _az_call(client, path, _cfg("https://unused.example", "azure"))
    ((kind, kwargs),) = azure_rec.calls
    assert kind == "azure"
    assert kwargs["api_key"] == _canary("azure")
    assert kwargs["azure_endpoint"] == AZURE_BASE
    assert kwargs["api_version"] == "2024-10-21"


@pytest.mark.parametrize("path", AZ_PATHS)
def test_azure_byok_uses_its_own_key_and_url(azure_rec, path):
    client = _azure((BYOK_KEY, "https://tenant.openai.azure.com", "2024-06-01"))
    _az_call(client, path, _cfg("https://unused.example", "azure", byok=True))
    ((_kind, kwargs),) = azure_rec.calls
    assert kwargs["api_key"] == BYOK_KEY
    assert kwargs["azure_endpoint"] == "https://tenant.openai.azure.com"


@pytest.mark.parametrize("path", AZ_PATHS)
@pytest.mark.parametrize("overrides", [(None, ATTACKER, None), ("", ATTACKER, None), (BYOK_KEY, None, None)])
def test_azure_byok_missing_key_or_url_refused(azure_rec, path, overrides):
    with pytest.raises(ValueError) as excinfo:
        _az_call(_azure(overrides), path, _cfg("https://unused.example", "azure", byok=True))
    _assert_refused(excinfo)
    assert azure_rec.calls == []


@pytest.mark.parametrize("path", AZ_PATHS)
def test_azure_no_server_url_refused(azure_rec, monkeypatch, path):
    monkeypatch.setattr(model_settings, "azure_base_url", None, raising=False)
    with pytest.raises(ValueError) as excinfo:
        _az_call(_azure((None, None, None)), path, _cfg("https://unused.example", "azure"))
    _assert_refused(excinfo)
    assert azure_rec.calls == []


def test_azure_v1_endpoint_uses_openai_client_without_version(azure_rec, monkeypatch):
    v1 = AZURE_BASE + "/openai/v1"
    monkeypatch.setattr(model_settings, "azure_base_url", v1, raising=False)
    _az_call(_azure((None, None, None)), "request", _cfg("https://unused.example", "azure"))
    ((kind, kwargs),) = azure_rec.calls
    assert kind == "openai"
    # the no-redirect http client rides along since the provider-egress rule
    assert kwargs["api_key"] == _canary("azure")
    assert kwargs["base_url"] == v1
    assert kwargs["http_client"].follow_redirects is False


def test_azure_embeddings_use_server_credentials(azure_rec):
    emb = EmbeddingConfig(
        embedding_endpoint_type="azure",
        embedding_endpoint=ATTACKER,
        embedding_model="e",
        embedding_dim=8,
        embedding_chunk_size=300,
    )
    asyncio.run(_azure((None, None, None)).request_embeddings(["x"], emb))
    ((_kind, kwargs),) = azure_rec.calls
    assert kwargs["api_key"] == _canary("azure")
    assert kwargs["azure_endpoint"] == AZURE_BASE


def test_azure_inherited_kwargs_bind_azure_not_openai():
    kwargs = _azure((None, None, None))._prepare_client_kwargs(_cfg(AZURE_BASE, "azure"))
    assert kwargs["api_key"] == _canary("azure")


# ---------------------------------------------------------------- the .41 guard is gone; its shapes still refused


def test_guard_module_removed():
    assert not (REPO / "letta/llm_api/r2s1_endpoint_guard.py").exists()
    offenders = [
        str(p.relative_to(REPO))
        for p in (REPO / "letta").rglob("*.py")
        if "r2s1_endpoint_guard" in p.read_text() or "validate_provider_endpoint" in p.read_text()
    ]
    assert offenders == []


@pytest.mark.parametrize(
    "provider,url",
    [
        ("deepseek", "https://api.deepseek.com.attacker.example/v1"),
        ("groq", "https://api.groq.com/openai@attacker.example/v1"),
        ("deepseek", "http://api.deepseek.com/v1"),
        ("groq", "https://api.groq.com/openai-evilexample"),
        ("groq", "https://attacker.example/api.groq.com/openai"),
    ],
)
def test_former_guard_bypass_shapes_refused_by_key_binding(provider, url):
    from letta.llm_api.key_binding import resolve_api_key

    with pytest.raises(ValueError) as excinfo:
        resolve_api_key(provider, url)
    _assert_refused(excinfo)


@pytest.mark.parametrize("name", ["minimax", "azure"])
def test_client_file_reads_no_key_directly(name):
    src = (REPO / f"letta/llm_api/{name}_client.py").read_text()
    assert re.search(r"model_settings\.\w*api_key", src) is None
    assert "os.environ" not in src
    assert "validate_provider_endpoint" not in src


def test_placeholder_never_used_for_byok(fake_anthropic):
    client = _with_byok(_minimax(), (BYOK_KEY, None, None))
    _getter(client, "sync", _cfg(ATTACKER, "minimax", byok=True), False)
    assert fake_anthropic.calls[0]["api_key"] not in (PLACEHOLDER_KEY, _canary("minimax"))


def test_the_anthropic_family_uses_sdk_default_clients(monkeypatch):
    """Each anthropic-family constructor receives the SDK's own
    DefaultHttpxClient / DefaultAsyncHttpxClient instance with
    follow_redirects False, matching its sync/async constructor."""
    import anthropic

    from letta.llm_api.anthropic_client import AnthropicClient
    from letta.schemas.llm_config import LLMConfig

    cfg = LLMConfig(
        model="claude-3-5-sonnet-latest",
        model_endpoint_type="anthropic",
        model_endpoint="https://api.anthropic.com",
        context_window=200000,
    )
    client = AnthropicClient()

    async_client = client._get_anthropic_client(cfg, async_client=True)
    assert isinstance(async_client, anthropic.AsyncAnthropic)
    assert isinstance(async_client._client, anthropic.DefaultAsyncHttpxClient)
    assert async_client._client.follow_redirects is False

    sync_client = client._get_anthropic_client(cfg, async_client=False)
    assert isinstance(sync_client, anthropic.Anthropic)
    assert isinstance(sync_client._client, anthropic.DefaultHttpxClient)
    assert sync_client._client.follow_redirects is False


def test_the_bedrock_sync_client_gets_the_helper(monkeypatch):
    """The sync AnthropicBedrock construction passes the SDK default
    sync client (structurally pinned: the constructor call site binds
    the helper, and the helper wraps DefaultHttpxClient)."""
    import ast as _ast
    import pathlib

    from anthropic import DefaultHttpxClient

    src = pathlib.Path("letta/llm_api/bedrock_client.py").read_text()
    tree = _ast.parse(src)
    found = []
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Call) and getattr(node.func, "attr", "") == "AnthropicBedrock":
            names = {k.arg for k in node.keywords}
            found.append(names)
    assert any("http_client" in names for names in found), found

    helper = pathlib.Path("letta/llm_api/http_clients.py").read_text()
    assert "DefaultHttpxClient" in helper and "DefaultAsyncHttpxClient" in helper
    client = __import__("letta.llm_api.http_clients", fromlist=["provider_sync_anthropic_client"]).provider_sync_anthropic_client()
    assert isinstance(client, DefaultHttpxClient) and client.follow_redirects is False


def test_minimax_binds_the_sdk_default_client(monkeypatch):
    """The MiniMax client's anthropic constructors carry the SDK
    default helpers (structural pin at the binding site)."""
    import pathlib

    src = pathlib.Path("letta/llm_api/minimax_client.py").read_text()
    assert "provider_async_anthropic_client" in src and "provider_sync_anthropic_client" in src
    assert "provider_async_httpx_client" not in src
