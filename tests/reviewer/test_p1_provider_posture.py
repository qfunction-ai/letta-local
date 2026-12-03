"""v0.16.43 item 1: local-first provider posture (reviewer-authored).

LettaLocal runs local models by default. Ollama, vLLM and the other local servers are always on. So is a generic
OpenAI-compatible endpoint: provider type `openai` with a base URL that isn't OpenAI's own host. Named cloud
providers stay in the code but are off unless the operator lists them in LETTA_CLOUD_PROVIDERS (comma-separated
provider types). "Off" means:
- an environment-configured cloud provider isn't registered;
- a BYOK provider of that type can't be created;
- its models aren't listed, and a handle on it is refused;
- any request to it is refused at the client (LLMClientBase wraps every subclass's request methods) and at the
  provider (Provider wraps check_api_key and the model listings), with ProviderDisabled.
The server logs one startup line naming what is on. Design: reviews/v043/Item1-Provider-Posture-Design.md.
"""

import ast
import asyncio
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
ENV = "LETTA_CLOUD_PROVIDERS"


@pytest.fixture(autouse=True)
def _no_setting(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _posture():
    from letta.llm_api import provider_posture

    return provider_posture


def _llm(endpoint_type, endpoint=None):
    from letta.schemas.llm_config import LLMConfig

    return LLMConfig(model="m", model_endpoint_type=endpoint_type, model_endpoint=endpoint, context_window=8192)


def _emb(endpoint_type, endpoint=None):
    from letta.schemas.embedding_config import EmbeddingConfig

    return EmbeddingConfig(embedding_endpoint_type=endpoint_type, embedding_endpoint=endpoint, embedding_model="e", embedding_dim=8)


# --- classification and the setting ---


@pytest.mark.parametrize(
    "ptype,url,expected",
    [
        ("ollama", "http://ollama:11434", None),
        ("vllm", "http://vllm-proxy:8080/v1", None),
        ("lmstudio_openai", None, None),
        ("openai_compatible", "http://gw/v1", None),
        ("openai", "https://gateway.example.internal/v1", None),
        ("openai", "https://api.openai.com/v1", "openai"),
        ("openai", "https://API.OPENAI.COM/v1/", "openai"),
        ("anthropic", None, "anthropic"),
        ("google_ai", None, "google_ai"),
        ("bedrock", None, "bedrock"),
        ("openrouter", "https://openrouter.ai/api/v1", "openrouter"),
        ("some_future_type", None, "some_future_type"),
    ],
)
def test_classification(ptype, url, expected):
    assert _posture().cloud_name(ptype, url) == expected


def test_openai_without_a_url_follows_the_server_base(monkeypatch):
    from letta.settings import model_settings

    monkeypatch.setattr(model_settings, "openai_api_base", "https://gateway.example.internal/v1")
    assert _posture().cloud_name("openai", None) is None
    monkeypatch.setattr(model_settings, "openai_api_base", "https://api.openai.com/v1")
    assert _posture().cloud_name("openai", None) == "openai"


def test_the_setting(monkeypatch):
    p = _posture()
    assert p.enabled_cloud_providers({}) == (frozenset(), [])
    assert p.enabled_cloud_providers({ENV: " Anthropic, openai ,,"}) == (frozenset({"anthropic", "openai"}), [])
    assert p.enabled_cloud_providers({ENV: "anthropic,antrhopic"}) == (frozenset({"anthropic"}), ["antrhopic"])


def test_allowed_follows_the_setting(monkeypatch):
    p = _posture()
    assert p.provider_allowed("ollama", "http://o:11434", {})
    assert p.provider_allowed("openai", "https://gw.internal/v1", {})
    assert not p.provider_allowed("anthropic", None, {})
    assert p.provider_allowed("anthropic", None, {ENV: "anthropic"})
    assert not p.provider_allowed("groq", None, {ENV: "anthropic"})
    with pytest.raises(p.ProviderDisabled, match=ENV):
        p.check_allowed("anthropic", None, {})


def test_configs_are_checked(monkeypatch):
    p = _posture()
    p.check_config(_llm("ollama", "http://o:11434/v1"), {})
    p.check_config(_emb("ollama", "http://o:11434"), {})
    p.check_config(_llm("openai", "https://gw.internal/v1"), {})
    with pytest.raises(p.ProviderDisabled):
        p.check_config(_llm("anthropic", "https://api.anthropic.com/v1"), {})
    with pytest.raises(p.ProviderDisabled):
        p.check_config(_emb("openai", "https://api.openai.com/v1"), {})
    p.check_config(_emb("openai", "https://api.openai.com/v1"), {ENV: "openai"})


# --- environment providers ---


class _P:
    def __init__(self, name, provider_type, base_url=None):
        self.name, self.provider_type, self.base_url = name, provider_type, base_url


def test_environment_providers_are_filtered():
    p = _posture()
    providers = [_P("ollama", "ollama"), _P("openai", "openai", "https://gw.internal/v1"), _P("anthropic", "anthropic")]
    on, off = p.filter_providers(providers, {})
    assert [x.name for x in on] == ["ollama", "openai"] and [x.name for x in off] == ["anthropic"]
    on, off = p.filter_providers(providers, {ENV: "anthropic"})
    assert [x.name for x in on] == ["ollama", "openai", "anthropic"] and off == []


def test_the_server_filters_its_environment_providers():
    src = (ROOT / "letta/server/server.py").read_text()
    assert "filter_providers(self._enabled_providers)" in src
    assert "provider_posture_line(" in src


# --- the startup line ---


def test_the_startup_line():
    p = _posture()
    on = [_P("ollama", "ollama"), _P("openai", "openai", "https://gw.internal/v1")]
    line = p.startup_line(on, [_P("anthropic", "anthropic")], {})
    assert line == (
        "Model providers: on: ollama, openai (generic endpoint). Cloud providers: off "
        "(LETTA_CLOUD_PROVIDERS unset); configured but off: anthropic."
    )
    line = p.startup_line(on + [_P("anthropic", "anthropic")], [], {ENV: "anthropic,antrhopic"})
    assert "Cloud providers: on: anthropic (LETTA_CLOUD_PROVIDERS)" in line
    assert "unknown names ignored: antrhopic" in line
    assert "https://" not in line


# --- the request gates ---


def test_a_client_subclass_is_gated():
    from letta.llm_api.llm_client_base import LLMClientBase

    p = _posture()

    class _Client(LLMClientBase):
        def build_request_data(self, *a, **k):
            return {}

        def request(self, request_data, llm_config):
            return {"ok": True}

        async def request_async(self, request_data, llm_config):
            return {"ok": True}

        async def request_embeddings(self, texts, embedding_config):
            return [[0.0]]

        async def convert_response_to_chat_completion(self, *a, **k):
            return None

    c = _Client()
    assert c.request({}, _llm("ollama", "http://o/v1")) == {"ok": True}
    assert asyncio.run(c.request_async({}, llm_config=_llm("vllm", "http://v/v1"))) == {"ok": True}
    with pytest.raises(p.ProviderDisabled):
        c.request({}, _llm("anthropic"))
    with pytest.raises(p.ProviderDisabled):
        asyncio.run(c.request_async({}, _llm("openai", "https://api.openai.com/v1")))
    with pytest.raises(p.ProviderDisabled):
        asyncio.run(c.request_embeddings(["x"], embedding_config=_emb("openai", "https://api.openai.com/v1")))


def test_real_clients_are_gated():
    from letta.llm_api.anthropic_client import AnthropicClient
    from letta.llm_api.openai_client import OpenAIClient

    for cls in (OpenAIClient, AnthropicClient):
        for name in ("request", "request_async", "stream_async"):
            fn = getattr(cls, name)
            assert getattr(fn, "_posture_gated", False), (cls.__name__, name)
    assert getattr(OpenAIClient.request_embeddings, "_posture_gated", False)


def test_providers_are_gated():
    from letta.schemas.enums import ProviderCategory, ProviderType
    from letta.schemas.providers import AnthropicProvider, OllamaProvider

    p = _posture()
    prov = AnthropicProvider(name="a", provider_type=ProviderType.anthropic, provider_category=ProviderCategory.byok)
    for name in ("check_api_key", "list_llm_models_async", "list_embedding_models_async"):
        assert getattr(getattr(AnthropicProvider, name), "_posture_gated", False), name
        assert getattr(getattr(OllamaProvider, name), "_posture_gated", False), name
    with pytest.raises(p.ProviderDisabled):
        asyncio.run(prov.check_api_key())
    with pytest.raises(p.ProviderDisabled):
        asyncio.run(prov.list_llm_models_async())


# --- BYOK create, listing, handles ---


def test_byok_create_of_an_off_cloud_provider_is_refused():
    from letta.schemas.providers import ProviderCreate
    from letta.services.provider_manager import ProviderManager

    p = _posture()
    from letta.schemas.user import User

    req = ProviderCreate(name="my-anthropic", provider_type="anthropic", api_key="k")
    actor = User(name="t", organization_id="org-00000000-0000-4000-8000-000000000000")
    with pytest.raises(p.ProviderDisabled, match=ENV):  # refused before any database work
        asyncio.run(ProviderManager().create_provider_async(req, actor=actor))


def _function_source(path, name):
    tree = ast.parse((ROOT / path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.unparse(node)
    raise AssertionError(name)


def test_listing_and_handles_apply_the_posture():
    for name in ("list_llm_models_async", "list_embedding_models_async"):
        assert "provider_allowed(" in _function_source("letta/server/server.py", name), name
    for name in ("get_llm_config_from_handle_async", "get_embedding_config_from_handle_async"):
        src = _function_source("letta/server/server.py", name)
        assert "check_config(" in src and "LettaInvalidArgumentError" in src, name
    assert "check_allowed(" in _function_source("letta/services/provider_manager.py", "create_provider_async")


def test_the_rig_checks_the_startup_line():
    rig = (ROOT / "scripts/smoke/smoke_test.sh").read_text()
    assert 'verdict_34 "$(docker compose -f "${COMPOSE_FILE}" logs --no-color letta 2>&1)"' in rig
    assert "\nEXPECTED=74\n" in rig  # check 34 is the 72nd


def test_the_k1_test_modules_turn_on_every_known_cloud_provider():
    # test_k1b2/test_k1b3 exercise cloud clients' key binding with every cloud provider on; keep their list complete.
    names = ",".join(sorted(_posture().KNOWN_CLOUD))
    for f in ("tests/reviewer/test_k1b2_compat_clients.py", "tests/reviewer/test_k1b3_anthropic_minimax_azure.py"):
        assert f'monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "{names}")' in (ROOT / f).read_text(), f
