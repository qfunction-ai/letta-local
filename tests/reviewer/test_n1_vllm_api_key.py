"""Interim-297/300 (N-1): a vllm_api_key server setting, bound to vllm_api_base.

The key is a secret: never logged, redacted in settings output, and sent ONLY to the
bound base URL (Authorization: Bearer <key> on chat, completions and model-listing).
With no key set, today's keyless placeholder behaviour is preserved exactly.
The server's vLLM provider is built by build_server_vllm_provider(settings), which
carries the key into list_llm_models_async (vllm.py sends api_key=self.api_key).
"""

import asyncio
import importlib
import pathlib

import pytest

from letta.schemas.llm_config import LLMConfig
from letta.settings import model_settings

ROOT = pathlib.Path(__file__).resolve().parents[2]

VLLM_KEY = "vllm-canary-0003"
VLLM_BASE = "http://vllm.internal:8000/v1"


def _build_server_vllm_provider():
    """The product function (Interim-300): server.py's construction, moved into a
    testable unit. Imported at call time so the module layout stays flexible."""
    from letta.server.server import build_server_vllm_provider

    return build_server_vllm_provider(model_settings)


class _KB:
    """Imports letta.llm_api.key_binding on first use."""

    def __getattr__(self, name):
        if name.startswith("_") or name.startswith("pytest"):
            raise AttributeError(name)
        try:
            mod = importlib.import_module("letta.llm_api.key_binding")
        except ImportError as e:
            pytest.fail(f"letta.llm_api.key_binding is missing: {e}")
        return getattr(mod, name)


kb = _KB()


def _set_vllm_key(value):
    from pydantic import SecretStr

    object.__setattr__(model_settings, "vllm_api_key", SecretStr(value))


def _resolve_or_none(provider, url):
    try:
        key = kb.resolve_api_key(provider, url)
    except kb.KeyBindingRefused:
        return f"<refused:{provider}>"
    return key.get_secret_value() if hasattr(key, "get_secret_value") else key


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(model_settings, "openai_api_key", None, raising=False)
    monkeypatch.setattr(model_settings, "vllm_api_base", None, raising=False)
    if hasattr(model_settings, "vllm_api_key"):
        monkeypatch.setattr(model_settings, "vllm_api_key", None, raising=False)


# ---- the binding: bearer only to the bound base ----
def test_vllm_base_with_key_gets_the_bearer_key(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    _set_vllm_key(VLLM_KEY)
    assert _resolve_or_none("vllm", f"{VLLM_BASE}/chat/completions") == VLLM_KEY
    assert _resolve_or_none("vllm", f"{VLLM_BASE}/models") == VLLM_KEY


def test_vllm_base_below_the_path_also_gets_the_key(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    _set_vllm_key(VLLM_KEY)
    assert _resolve_or_none("vllm", f"{VLLM_BASE}/chat/completions") == VLLM_KEY


@pytest.mark.parametrize(
    "url",
    [
        "https://api.openai.com/v1/chat/completions",
        "https://api.openai.com/v1/models",
        "http://ollama:11434/v1/chat/completions",
        "https://api.groq.com/openai/v1/chat/completions",
        "https://elsewhere.example.com/v1/chat/completions",
    ],
)
def test_other_bases_never_get_the_vllm_key(monkeypatch, url):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    monkeypatch.setattr(model_settings, "ollama_base_url", "http://ollama:11434", raising=False)
    _set_vllm_key(VLLM_KEY)
    assert _resolve_or_none("vllm", url) != VLLM_KEY, url


def test_openai_config_with_vllm_key_set_still_gets_its_own_key_or_placeholder(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    _set_vllm_key(VLLM_KEY)
    key = kb.resolve_api_key("openai", "https://byok.example.com/v1/chat/completions", byok=True, byok_key="byok-k")
    assert key == "byok-k"  # BYOK uses only its own key; the vllm key never leaks


# ---- no key set: today's keyless placeholder behaviour ----
def test_vllm_base_without_key_gets_the_placeholder(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    assert _resolve_or_none("vllm", f"{VLLM_BASE}/chat/completions") == kb.PLACEHOLDER_KEY


# ---- the key is a secret: redacted in settings output ----
def test_settings_output_redacts_vllm_api_key():
    _set_vllm_key(VLLM_KEY)
    assert VLLM_KEY not in model_settings.model_dump_json()
    assert VLLM_KEY not in str(model_settings)
    assert VLLM_KEY not in repr(model_settings)


# ---- wire level: the chat request really carries the key ----
def test_chat_client_kwargs_carry_the_vllm_key(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    _set_vllm_key(VLLM_KEY)
    from letta.llm_api.openai_client import OpenAIClient

    cfg = LLMConfig(model="qwen3-30b", model_endpoint_type="vllm", model_endpoint=VLLM_BASE, context_window=8192, enable_reasoner=True)
    kwargs = OpenAIClient()._bound_client_kwargs(cfg, None)
    assert kwargs["api_key"] == VLLM_KEY  # the openai library sends this as Authorization: Bearer <key>
    assert kwargs["base_url"] == VLLM_BASE


def test_chat_client_kwargs_other_base_never_gets_it(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    _set_vllm_key(VLLM_KEY)
    from letta.llm_api.openai_client import OpenAIClient

    ollama_cfg = LLMConfig(model="gemma4:26b", model_endpoint_type="ollama", model_endpoint="http://ollama:11434/v1", context_window=8192, enable_reasoner=True)
    try:
        kwargs = OpenAIClient()._bound_client_kwargs(ollama_cfg, None)
        assert kwargs.get("api_key") != VLLM_KEY
    except Exception as e:
        assert "Refused" in str(e)  # refused outright: the key never leaves the bound base


def test_no_key_outgoing_header_is_today_placeholder(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    from letta.llm_api.openai_client import OpenAIClient

    cfg = LLMConfig(model="qwen3-30b", model_endpoint_type="vllm", model_endpoint=VLLM_BASE, context_window=8192, enable_reasoner=True)
    kwargs = OpenAIClient()._bound_client_kwargs(cfg, None)
    assert kwargs["api_key"] == kb.PLACEHOLDER_KEY  # exactly today's behaviour


# ---- BYOK: user-registered vLLM providers keep their own key ----
def test_byok_vllm_provider_keeps_its_own_key(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    _set_vllm_key(VLLM_KEY)
    from letta.llm_api.openai_client import OpenAIClient
    from letta.schemas.enums import ProviderCategory

    user_key = "user-vllm-key-0004"
    user_base = "http://my-own-vllm.lan:8000/v1"
    cfg = LLMConfig(
        model="my-finetune",
        model_endpoint_type="vllm",
        model_endpoint=user_base,
        context_window=8192,
        enable_reasoner=True,
        provider_category=ProviderCategory.byok,
    )
    kwargs = OpenAIClient()._bound_client_kwargs(cfg, byok_key=user_key)
    assert kwargs["api_key"] == user_key
    assert kwargs["base_url"] == user_base


# ---- model listing through the PRODUCT function ----
async def test_model_listing_carries_the_vllm_key(monkeypatch):
    """server.py's construction (build_server_vllm_provider) must put
    model_settings.vllm_api_key into the provider's api_key, so the listing
    request sends it (vllm.py passes api_key=self.api_key)."""
    import letta.llm_api.openai as openai_api

    captured = {}

    async def fake_get_model_list_async(base_url, api_key=None):
        captured["base_url"] = base_url
        captured["api_key"] = api_key
        return {"data": [{"id": "qwen3-30b", "max_model_len": 8192}]}

    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    _set_vllm_key(VLLM_KEY)
    monkeypatch.setattr(openai_api, "openai_get_model_list_async", fake_get_model_list_async)
    provider = _build_server_vllm_provider()
    assert captured == {}  # nothing sent yet
    result = await provider.list_llm_models_async()
    assert captured["api_key"] == VLLM_KEY  # the server setting reached the listing call
    assert captured["base_url"].startswith(VLLM_BASE)
    assert [m.model for m in result] == ["qwen3-30b"]


async def test_model_listing_without_key_sends_none(monkeypatch):
    """With no key set, api_key is None — exactly today's behaviour (Interim-300 (a))."""
    import letta.llm_api.openai as openai_api

    captured = {}

    async def fake_get_model_list_async(base_url, api_key=None):
        captured["api_key"] = api_key
        return {"data": []}

    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    monkeypatch.setattr(openai_api, "openai_get_model_list_async", fake_get_model_list_async)
    provider = _build_server_vllm_provider()
    await provider.list_llm_models_async()
    assert captured["api_key"] is None


# ---- the key value never appears in logs (caplog, through the product function) ----
async def test_vllm_key_never_logged_during_client_and_listing(monkeypatch, caplog):
    import logging

    from letta.llm_api.openai_client import OpenAIClient
    from letta.schemas.providers.vllm import VLLMProvider
    import letta.llm_api.openai as openai_api

    async def fake_get_model_list_async(base_url, api_key=None):
        return {"data": [{"id": "qwen3-30b", "max_model_len": 8192}]}

    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    monkeypatch.setattr(openai_api, "openai_get_model_list_async", fake_get_model_list_async)
    with caplog.at_level(logging.DEBUG):
        _set_vllm_key(VLLM_KEY)
        OpenAIClient()._bound_client_kwargs(
            LLMConfig(model="qwen3-30b", model_endpoint_type="vllm", model_endpoint=VLLM_BASE,
                      context_window=8192, enable_reasoner=True), None)
        provider = _build_server_vllm_provider()
        await provider.list_llm_models_async()
    hits = [r.message for r in caplog.records if VLLM_KEY in (r.message or "")]
    assert hits == [], hits


# ---- Interim-290 item 2: the scrub-set product change (behavioural tests) ----

def test_sensitive_env_values_contains_the_vllm_key():
    """(a) with model_settings.vllm_api_key set, get_sensitive_env_values() contains it."""
    from letta.security.server_credentials import get_sensitive_env_values
    _set_vllm_key(VLLM_KEY)
    assert VLLM_KEY in get_sensitive_env_values()


def test_scrub_drops_vllm_key_vars_and_keeps_unrelated():
    """(b) scrub_sensitive_env drops a VLLM_API_KEY var holding the test value AND a second
    var whose value merely contains it; an unrelated variable is kept."""
    from letta.security.server_credentials import scrub_sensitive_env
    _set_vllm_key(VLLM_KEY)
    env = {
        "PATH": "/usr/bin",
        "VLLM_API_KEY": VLLM_KEY,                                   # the key itself
        "OTHER_SECRET_STORE": "prefix-" + VLLM_KEY + "-suffix",     # a value merely containing it
        "UNRELATED": "no secret here",
    }
    scrubbed = scrub_sensitive_env(env)
    assert "VLLM_API_KEY" not in scrubbed
    assert "OTHER_SECRET_STORE" not in scrubbed
    assert scrubbed.get("UNRELATED") == "no secret here"
    assert scrubbed.get("PATH") == "/usr/bin"


def test_validate_env_var_value_raises_for_the_vllm_key():
    """(c) validate_env_var_value raises ValueError for a value carrying the vLLM key."""
    import pytest
    from letta.security.server_credentials import validate_env_var_value
    _set_vllm_key(VLLM_KEY)
    with pytest.raises(ValueError):
        validate_env_var_value("VLLM_N3_PLANT", VLLM_KEY)
    with pytest.raises(ValueError):
        validate_env_var_value("OTHER", "x" + VLLM_KEY + "y")
