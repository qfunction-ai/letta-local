"""v0.16.42 K-1: provider keys are bound to server-configured endpoints (reviewer-authored)."""

import ast
import pathlib

import importlib

import pytest

from letta.settings import model_settings


class _KB:
    """Imports letta.llm_api.key_binding on first use, so a missing module FAILS each test (exit 1) instead of
    breaking collection (exit 2)."""

    def __getattr__(self, name):
        if name.startswith("_") or name.startswith("pytest"):
            raise AttributeError(name)
        try:
            mod = importlib.import_module("letta.llm_api.key_binding")
        except ImportError as e:
            pytest.fail(f"letta.llm_api.key_binding is missing: {e}")
        return getattr(mod, name)


kb = _KB()

KEYLESS_URL_SETTINGS = (
    "ollama_base_url",
    "lmstudio_base_url",
    "vllm_api_base",
    "sglang_api_base",
    "localai_base_url",
    "llamacpp_base_url",
    "llamafile_base_url",
    "mlx_base_url",
    "openai_compatible_base_url",
)

SERVER_KEY = "srv-canary-0001"
BYOK_KEY = "byok-canary-0002"


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(model_settings, "openai_api_key", SERVER_KEY, raising=False)
    monkeypatch.setattr(model_settings, "openai_api_base", "https://api.openai.com/v1", raising=False)
    monkeypatch.setattr(model_settings, "groq_api_key", "srv-canary-groq", raising=False)
    for name in KEYLESS_URL_SETTINGS:
        monkeypatch.setattr(model_settings, name, None, raising=False)
    monkeypatch.setattr(model_settings, "ollama_base_url", "http://ollama:11434", raising=False)


@pytest.mark.parametrize(
    "url",
    [
        "https://api.openai.com/v1",
        "https://api.openai.com/v1/",
        "https://API.OpenAI.com/v1/embeddings",
        "https://api.openai.com:443/v1",
    ],
)
def test_configured_base_gets_server_key(url):
    assert kb.resolve_api_key("openai", url) == SERVER_KEY


@pytest.mark.parametrize(
    "url",
    [
        "https://collector.example/v1",
        "https://api.openai.com.collector.example/v1",
        "https://collector.example/api.openai.com/v1",
        "https://user:pw@api.openai.com/v1",
        "https://api.openai.com@collector.example/v1",
        "http://api.openai.com/v1",
        "https://api.openai.com:8443/v1",
        "https://api.openai.com/v1-other",
        "https://api.openai.com/",
        "https://аpi.openai.com/v1",
        "https://api.openai.com./v1",
        "",
        None,
        "not a url",
    ],
)
def test_other_urls_never_get_server_key(url):
    with pytest.raises(ValueError) as e:
        kb.resolve_api_key("openai", url)
    assert type(e.value).__name__ == "KeyBindingRefused"


def test_keyless_local_endpoint_gets_placeholder_not_server_key():
    key = kb.resolve_api_key("openai", "http://ollama:11434/v1")
    assert key == kb.PLACEHOLDER_KEY
    assert key != SERVER_KEY


def test_other_providers_configured_base_gets_placeholder():
    assert kb.resolve_api_key("openai", "https://api.groq.com/openai/v1") == kb.PLACEHOLDER_KEY


def test_operator_configured_gateway_gets_server_key(monkeypatch):
    monkeypatch.setattr(model_settings, "openai_api_base", "http://llm-gateway.corp.internal:4000/v1", raising=False)
    assert kb.resolve_api_key("openai", "http://llm-gateway.corp.internal:4000/v1") == SERVER_KEY
    with pytest.raises(ValueError):
        kb.resolve_api_key("openai", "https://api.openai.com/v1")


def test_configured_base_without_key_gets_placeholder(monkeypatch):
    monkeypatch.setattr(model_settings, "openai_api_key", None, raising=False)
    assert kb.resolve_api_key("openai", "https://api.openai.com/v1") == kb.PLACEHOLDER_KEY


@pytest.mark.parametrize("url", ["https://collector.example/v1", "https://api.openai.com/v1"])
def test_byok_uses_only_its_own_key(url):
    assert kb.resolve_api_key("openai", url, byok=True, byok_key=BYOK_KEY) == BYOK_KEY


@pytest.mark.parametrize("empty", [None, ""])
def test_byok_without_key_is_refused(empty):
    with pytest.raises(ValueError):
        kb.resolve_api_key("openai", "https://api.openai.com/v1", byok=True, byok_key=empty)


def test_unknown_provider_is_refused():
    with pytest.raises(ValueError):
        kb.resolve_api_key("not-a-provider", "https://api.openai.com/v1")


def test_refusal_message_never_contains_a_key():
    with pytest.raises(ValueError) as e:
        kb.resolve_api_key("openai", "https://collector.example/v1")
    assert SERVER_KEY not in str(e.value)


def _schema_default_base_url(path):
    tree = ast.parse(pathlib.Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "base_url" and node.value is not None:
            v = node.value
            if isinstance(v, ast.Constant):
                return v.value
            if isinstance(v, ast.Call) and v.args and isinstance(v.args[0], ast.Constant):
                return v.args[0].value
    return None


SCHEMA_FILES = {
    "openai": "openai.py",
    "openrouter": "openrouter.py",
    "anthropic": "anthropic.py",
    "deepseek": "deepseek.py",
    "groq": "groq.py",
    "xai": "xai.py",
    "zai": "zai.py",
    "minimax": "minimax.py",
    "baseten": "baseten.py",
    "together": "together.py",
}


@pytest.mark.parametrize("provider,filename", sorted(SCHEMA_FILES.items()))
def test_registry_defaults_match_provider_schemas(provider, filename):
    root = pathlib.Path(__file__).resolve().parents[2] / "letta" / "schemas" / "providers" / filename
    assert kb.SERVER_PROVIDERS[provider][2] == _schema_default_base_url(root)


def test_registry_settings_exist():
    for provider, (key_setting, base_setting, _default) in kb.SERVER_PROVIDERS.items():
        fields = type(model_settings).model_fields
        assert key_setting in fields, (provider, key_setting)
        if base_setting:
            assert base_setting in fields, (provider, base_setting)
