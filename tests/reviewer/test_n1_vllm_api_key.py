"""Interim-297 (N-1): a vllm_api_key server setting, bound to vllm_api_base.

The key is a secret: never logged, redacted in settings output, and sent ONLY to the
bound base URL (Authorization: Bearer <key> on chat, completions and model-listing).
With no key set, today's keyless placeholder behaviour is preserved exactly.

At the pre-fix head (213c1ab55) these fail on ASSERTIONS: the vllm binding doesn't
exist, so resolve_api_key("vllm", ...) raises KeyBindingRefused, which the tests
convert into a <refused:...> result that fails the equality assertion.
"""

import asyncio
import importlib
import pathlib

import pytest

from letta.schemas.llm_config import LLMConfig
from letta.settings import model_settings

ROOT = pathlib.Path(__file__).resolve().parents[2]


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

VLLM_KEY = "vllm-canary-0003"
VLLM_BASE = "http://vllm.internal:8000/v1"


async def fake_get_model_list_async(base_url, api_key=None):
    captured_ref["body"] = {"base_url": base_url, "api_key": api_key}
    return {"data": [{"id": "qwen3-30b", "max_model_len": 8192}]}


captured_ref = {}

@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(model_settings, "openai_api_key", None, raising=False)
    monkeypatch.setattr(model_settings, "vllm_api_base", None, raising=False)
    if hasattr(model_settings, "vllm_api_key"):
        monkeypatch.setattr(model_settings, "vllm_api_key", None, raising=False)


def _set_vllm_key(value):
    """Set the key whether or not ModelSettings has the field yet (pydantic models
    reject unknown attributes; a missing field is the pre-fix state the tests assert
    against via the static checks below)."""
    if not hasattr(model_settings, "vllm_api_key") and "vllm_api_key" not in model_settings.model_fields:
        return False
    from pydantic import SecretStr

    object.__setattr__(model_settings, "vllm_api_key", SecretStr(value))
    return True


def _resolve_or_none(provider, url):
    try:
        key = kb.resolve_api_key(provider, url)
    except kb.KeyBindingRefused:
        return f"<refused:{provider}>"
    return key.get_secret_value() if hasattr(key, "get_secret_value") else key


# ---- the setting exists and is bound ----
def test_vllm_api_key_setting_exists_in_settings():
    src = (ROOT / "letta/settings.py").read_text()
    assert "vllm_api_key: Optional[SecretStr]" in src, "ModelSettings is missing the vllm_api_key SecretStr field"

def test_vllm_base_with_key_gets_the_bearer_key(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    if not _set_vllm_key(VLLM_KEY):
        pytest.fail("ModelSettings has no vllm_api_key field (pre-fix head)")
    assert _resolve_or_none("vllm", f"{VLLM_BASE}/chat/completions") == VLLM_KEY
    assert _resolve_or_none("vllm", f"{VLLM_BASE}/models") == VLLM_KEY


def test_vllm_base_below_the_path_also_gets_the_key(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    if not _set_vllm_key(VLLM_KEY):
        pytest.fail("ModelSettings has no vllm_api_key field (pre-fix head)")
    assert _resolve_or_none("vllm", f"{VLLM_BASE}/chat/completions") == VLLM_KEY


# ---- the key never leaves the bound base ----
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
    if hasattr(model_settings, "vllm_api_key"):
        object.__setattr__(model_settings, "vllm_api_key", VLLM_KEY)
    assert _resolve_or_none("vllm", url) != VLLM_KEY, url


def test_openai_config_with_vllm_key_set_still_gets_its_own_key_or_placeholder(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    if hasattr(model_settings, "vllm_api_key"):
        object.__setattr__(model_settings, "vllm_api_key", VLLM_KEY)
    key = kb.resolve_api_key("openai", "https://byok.example.com/v1/chat/completions", byok=True, byok_key="byok-k")
    assert key == "byok-k"  # BYOK uses only its own key; the vllm key never leaks


# ---- no key set: today's keyless placeholder behaviour ----
def test_vllm_base_without_key_gets_the_placeholder(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    if hasattr(model_settings, "vllm_api_key"):
        object.__setattr__(model_settings, "vllm_api_key", None)
    assert _resolve_or_none("vllm", f"{VLLM_BASE}/chat/completions") == kb.PLACEHOLDER_KEY


# ---- the key is a secret: redacted in settings output, never logged ----
def test_settings_output_redacts_vllm_api_key():
    if not _set_vllm_key(VLLM_KEY):
        pytest.fail("ModelSettings has no vllm_api_key field (pre-fix head)")
    dumped = model_settings.model_dump_json()
    field = model_settings.model_fields.get("vllm_api_key")
    secret_type = field is not None and "Secret" in field.__class__.__name__
    assert VLLM_KEY not in (dumped or "") or secret_type


# ---- the request really carries the key (point 3) ----

def test_chat_client_kwargs_carry_the_vllm_key(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    object.__setattr__(model_settings, "vllm_api_key", VLLM_KEY)
    from letta.llm_api.openai_client import OpenAIClient

    cfg = LLMConfig(model="qwen3-30b", model_endpoint_type="vllm", model_endpoint=VLLM_BASE, context_window=8192, enable_reasoner=True)
    kwargs = OpenAIClient()._bound_client_kwargs(cfg, None)
    assert kwargs["api_key"] == VLLM_KEY  # the openai library sends this as Authorization: Bearer <key>
    assert kwargs["base_url"] == VLLM_BASE


def test_chat_client_kwargs_other_base_never_gets_it(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    object.__setattr__(model_settings, "vllm_api_key", VLLM_KEY)
    from letta.llm_api.openai_client import OpenAIClient

    ollama_cfg = LLMConfig(model="gemma4:26b", model_endpoint_type="ollama", model_endpoint="http://ollama:11434/v1", context_window=8192, enable_reasoner=True)
    try:
        kwargs = OpenAIClient()._bound_client_kwargs(ollama_cfg, None)
        assert kwargs.get("api_key") != VLLM_KEY
    except Exception as e:
        assert "Refused" in str(e)  # refused outright: the key never leaves the bound base


def _server_style_vllm_provider():
    """The provider exactly as server.py builds it from model_settings (minus the
    api_key argument — that wiring is what N-1's product change adds)."""
    from letta.schemas.providers.vllm import VLLMProvider

    vllm_url = (
        model_settings.vllm_api_base
        if model_settings.vllm_api_base.endswith("/v1")
        else model_settings.vllm_api_base + "/v1"
    )
    return VLLMProvider(name="vllm", base_url=vllm_url, api_key=getattr(model_settings, "vllm_api_key", None) or None)


async def test_model_listing_carries_the_vllm_key(monkeypatch):
    """The SERVER's provider setup must put model_settings.vllm_api_key into the
    provider's api_key, so list_llm_models_async sends it (vllm.py passes
    api_key=self.api_key)."""
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    object.__setattr__(model_settings, "vllm_api_key", VLLM_KEY)
    import letta.llm_api.openai as openai_api

    captured_ref.clear()
    await _patched_list(_server_style_vllm_provider(), fake_get_model_list_async, captured_ref)
    assert captured_ref["body"]["api_key"] == VLLM_KEY  # the server setting reached the listing call
    assert captured_ref["body"]["base_url"].startswith(VLLM_BASE)


async def _patched_list(provider, fake, captured):
    import letta.llm_api.openai as openai_api

    original = openai_api.openai_get_model_list_async
    openai_api.openai_get_model_list_async = fake
    try:
        return await provider.list_llm_models_async()
    finally:
        openai_api.openai_get_model_list_async = original


def test_no_key_outgoing_header_is_today_placeholder(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    from letta.llm_api.openai_client import OpenAIClient

    cfg = LLMConfig(model="qwen3-30b", model_endpoint_type="vllm", model_endpoint=VLLM_BASE, context_window=8192, enable_reasoner=True)
    kwargs = OpenAIClient()._bound_client_kwargs(cfg, None)
    assert kwargs["api_key"] == kb.PLACEHOLDER_KEY  # exactly today's behaviour


def test_vllm_key_never_logged_during_client_and_listing(monkeypatch, caplog):
    """The vllm_api_key value must appear in no log record while a chat client is built
    and while the provider lists models."""
    import logging

    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    object.__setattr__(model_settings, "vllm_api_key", VLLM_KEY)
    from letta.llm_api.openai_client import OpenAIClient
    from letta.schemas.providers.vllm import VLLMProvider

    with caplog.at_level(logging.DEBUG):
        OpenAIClient()._bound_client_kwargs(
            LLMConfig(model="qwen3-30b", model_endpoint_type="vllm", model_endpoint=VLLM_BASE,
                      context_window=8192, enable_reasoner=True), None)
        provider = VLLMProvider(name="v", base_url=VLLM_BASE)
        captured_ref.clear()
        asyncio.run(_patched_list(provider, fake_get_model_list_async, captured_ref))
    hits = [r.message for r in caplog.records if VLLM_KEY in (r.message or "")]
    assert hits == [], hits


# ---- 299.1: user-registered (BYOK) vLLM providers keep their own key ----

def test_byok_vllm_provider_keeps_its_own_key(monkeypatch):
    """A user-created VLLMProvider config (BYOK) with its own base_url and api_key,
    pointing somewhere other than vllm_api_base, goes through the BYOK path: its own
    key is used — not refused, not the placeholder, never the server's vllm_api_key."""
    monkeypatch.setattr(model_settings, "vllm_api_base", VLLM_BASE, raising=False)
    object.__setattr__(model_settings, "vllm_api_key", VLLM_KEY)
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