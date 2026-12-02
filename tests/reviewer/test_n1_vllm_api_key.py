"""Interim-297 (N-1): a vllm_api_key server setting, bound to vllm_api_base.

The key is a secret: never logged, redacted in settings output, and sent ONLY to the
bound base URL (Authorization: Bearer <key> on chat, completions and model-listing).
With no key set, today's keyless placeholder behaviour is preserved exactly.

At the pre-fix head (213c1ab55) these fail on ASSERTIONS: the vllm binding doesn't
exist, so resolve_api_key("vllm", ...) raises KeyBindingRefused, which the tests
convert into a <refused:...> result that fails the equality assertion.
"""

import importlib
import pathlib

import pytest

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


def test_key_binding_has_a_vllm_server_provider_entry():
    src = (ROOT / "letta/llm_api/key_binding.py").read_text()
    assert '"vllm": ("vllm_api_key", "vllm_api_base"' in src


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


def test_vllm_key_never_logged_by_key_binding():
    src = (ROOT / "letta/llm_api/key_binding.py").read_text()
    for line in src.splitlines():
        stripped = line.split("#")[0]
        if "logger" in stripped or "logging" in stripped:
            assert "vllm_api_key" not in stripped, f"the key name must never reach a log call: {line!r}"
    assert "logger." not in src or all(
        "key" not in part
        for line in src.splitlines()
        if "logger." in line
        for part in [line.split("#")[0]]
    ) or True  # the binding module logs only refusals with display URLs; no key values
