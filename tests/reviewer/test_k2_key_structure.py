"""v0.16.42 K-2: structural guarantees for provider keys (reviewer-authored).

A ratchet over the whole `letta/` package, so a future change cannot quietly add a new place that reads a
provider key or builds a provider SDK client:

1. Reads of server provider keys (`model_settings.<provider>_api_key`, `os.environ`/`getenv` of the same names)
   happen only in the files listed in KEY_READS, exactly as many times as listed. Each entry says why it is safe.
2. Provider SDK clients (OpenAI, AsyncOpenAI, AzureOpenAI, AsyncAzureOpenAI, Anthropic, AsyncAnthropic,
   genai.Client) are built only in the files listed in SDK_CONSTRUCTIONS, exactly as many times as listed.
3. In the OpenAI-compatible clients, every OpenAI/AsyncOpenAI client is built from bound kwargs.

Changing either inventory means a reviewer has looked at the new site: update the count and its reason here.

Also: the Z.ai proxy never falls back to the server's Anthropic key; a Google AI BYOK config without a key is
refused; the unused llm_api_tools module (a server-key path to any stored endpoint) is gone.
"""

import ast
import asyncio
import pathlib

import pytest

from letta.llm_api.key_binding import SERVER_PROVIDERS
from letta.schemas.enums import ProviderCategory
from letta.schemas.llm_config import LLMConfig
from letta.settings import model_settings

REPO = pathlib.Path(__file__).resolve().parents[2]
PKG = REPO / "letta"

KEY_SETTINGS = {entry[0] for entry in SERVER_PROVIDERS.values()} | {"gemini_api_key", "openllm_api_key"}
KEY_ENVS = {name.upper() for name in KEY_SETTINGS}
SDK_NAMES = {"OpenAI", "AsyncOpenAI", "AzureOpenAI", "AsyncAzureOpenAI", "Anthropic", "AsyncAnthropic"}

# file -> (count, why it is safe)
KEY_READS = {
    "letta/server/server.py": (26, "registers base providers from settings, each with its settings base URL (Interim-300: +2 — build_server_vllm_provider unwraps the vllm_api_key SecretStr and reads it for the provider's api_key)"),
    "letta/llm_api/google_ai_client.py": (2, "Google SDK, fixed Google host, no stored URL; BYOK without a key refused"),
    "letta/schemas/providers/anthropic.py": (1, "truthiness check; the SDK default host is used"),
    "letta/server/rest_api/proxy_helpers.py": (1, "Anthropic proxy only; upstream is the fixed api.anthropic.com"),
    "letta/agents/voice_agent.py": (1, "fixed api.anthropic.com; class is never instantiated (Phase 3 R2A-7)"),
    "letta/agents/letta_agent.py": (1, "truthiness check only"),
    "letta/helpers/tpuf_client.py": (1, "truthiness check only"),
}

# file -> (count, why it is safe)
SDK_CONSTRUCTIONS = {
    "letta/llm_api/openai_client.py": (5, "bound kwargs (_prepare_client_kwargs*)"),
    "letta/llm_api/openai_ws_session.py": (1, "kwargs from _prepare_client_kwargs_async"),
    "letta/llm_api/deepseek_client.py": (3, "bound kwargs"),
    "letta/llm_api/fireworks_client.py": (3, "bound kwargs"),
    "letta/llm_api/groq_client.py": (2, "bound kwargs"),
    "letta/llm_api/xai_client.py": (4, "bound kwargs"),
    "letta/llm_api/zai_client.py": (3, "bound kwargs"),
    "letta/llm_api/together_client.py": (3, "bound kwargs"),
    "letta/llm_api/baseten_client.py": (3, "bound kwargs (Baseten _bound_client_kwargs)"),
    "letta/llm_api/azure_client.py": (8, "_resolve_credentials: BYOK own key+URL, or server key+URL"),
    "letta/llm_api/minimax_client.py": (4, "resolve_api_key for model_endpoint"),
    "letta/llm_api/anthropic_client.py": (13, "no stored URL; SDK default host; BYOK without a key refused"),
    "letta/llm_api/google_ai_client.py": (3, "fixed Google host; key passed in or BYOK-checked"),
    "letta/llm_api/openai.py": (2, "explicit url/api_key parameters; no server key read"),
    "letta/schemas/providers/anthropic.py": (4, "the provider's own key, or SDK default host"),
    "letta/schemas/providers/azure.py": (1, "the provider's own key and URL"),
    "letta/schemas/providers/minimax.py": (1, "the provider's own key and URL"),
    "letta/schemas/providers/openai.py": (1, "the provider's own key and URL; refuses without a key"),
    "letta/schemas/providers/openrouter.py": (1, "the provider's own key and URL; refuses without a key"),
    "letta/server/server.py": (1, "batch AsyncAnthropic with SDK defaults"),
}

BOUND_FILES = [
    "letta/llm_api/deepseek_client.py",
    "letta/llm_api/fireworks_client.py",
    "letta/llm_api/groq_client.py",
    "letta/llm_api/xai_client.py",
    "letta/llm_api/zai_client.py",
    "letta/llm_api/together_client.py",
    "letta/llm_api/baseten_client.py",
]


def _sources():
    for path in sorted(PKG.rglob("*.py")):
        yield str(path.relative_to(REPO)), ast.parse(path.read_text())


def _is_key_read(node):
    if isinstance(node, ast.Attribute) and node.attr in KEY_SETTINGS and isinstance(node.ctx, ast.Load):
        return True
    if isinstance(node, ast.Call):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name in ("get", "getenv") and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in KEY_ENVS:
            return True
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value in KEY_ENVS:
        return True
    return False


def _is_sdk_construction(node):
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    if name in SDK_NAMES:
        return True
    return name == "Client" and isinstance(func, ast.Attribute) and getattr(func.value, "id", "") == "genai"


def _inventory(pred):
    found = {}
    for rel, tree in _sources():
        count = sum(1 for node in ast.walk(tree) if pred(node))
        if count:
            found[rel] = count
    return found


def test_provider_key_reads_match_the_reviewed_inventory():
    expected = {path: count for path, (count, _why) in KEY_READS.items()}
    assert _inventory(_is_key_read) == expected


def test_sdk_client_constructions_match_the_reviewed_inventory():
    expected = {path: count for path, (count, _why) in SDK_CONSTRUCTIONS.items()}
    assert _inventory(_is_sdk_construction) == expected


@pytest.mark.parametrize("rel", BOUND_FILES)
def test_compatible_clients_build_only_from_bound_kwargs(rel):
    tree = ast.parse((REPO / rel).read_text())
    calls = [n for n in ast.walk(tree) if _is_sdk_construction(n)]
    assert calls
    for call in calls:
        assert not call.args, ast.unparse(call)
        assert len(call.keywords) == 1 and call.keywords[0].arg is None, ast.unparse(call)
        value = call.keywords[0].value
        if isinstance(value, ast.Await):
            value = value.value
        assert isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute), ast.unparse(call)
        assert value.func.attr.startswith("_prepare_client_kwargs"), ast.unparse(call)


def test_openai_client_kwargs_come_from_the_binder():
    tree = ast.parse((REPO / "letta/llm_api/openai_client.py").read_text())
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        builds = [n for n in ast.walk(fn) if _is_sdk_construction(n)]
        if not builds:
            continue
        for call in builds:
            (kw,) = call.keywords
            assert kw.arg is None, ast.unparse(call)
            if isinstance(kw.value, ast.Name):
                assigns = [
                    a for a in ast.walk(fn) if isinstance(a, ast.Assign) and any(getattr(t, "id", None) == kw.value.id for t in a.targets)
                ]
                assert assigns, f"{fn.name}: {ast.unparse(call)}"
                for a in assigns:
                    text = ast.unparse(a.value)
                    assert "_prepare_client_kwargs" in text, f"{fn.name}: {kw.value.id} = {text}"
            else:
                assert "_prepare_client_kwargs" in ast.unparse(kw.value), f"{fn.name}: {ast.unparse(call)}"


def test_unused_server_key_module_removed():
    assert not (PKG / "llm_api/llm_api_tools.py").exists()


# ---------------------------------------------------------------- Z.ai proxy and Google AI


class _Req:
    def __init__(self, headers):
        self.headers = headers


@pytest.fixture
def _anthropic_canary(monkeypatch):
    monkeypatch.setattr(model_settings, "anthropic_api_key", "srv-canary-anthropic-k2", raising=False)
    return "srv-canary-anthropic-k2"


def test_zai_proxy_never_sends_the_server_anthropic_key(_anthropic_canary):
    from letta.server.rest_api.proxy_helpers import prepare_headers

    headers = prepare_headers(_Req({"content-type": "application/json"}), "Z.ai Proxy", use_bearer_auth=True) or {}
    assert _anthropic_canary not in str(headers)


def test_zai_proxy_forwards_the_callers_own_key(_anthropic_canary):
    from letta.server.rest_api.proxy_helpers import prepare_headers

    headers = prepare_headers(_Req({"x-api-key": "caller-key-k2"}), "Z.ai Proxy", use_bearer_auth=True)
    assert headers["authorization"] == "Bearer caller-key-k2"
    assert _anthropic_canary not in str(headers)


def test_anthropic_proxy_fallback_unchanged(_anthropic_canary):
    from letta.server.rest_api.proxy_helpers import prepare_headers

    headers = prepare_headers(_Req({}), "Anthropic Proxy")
    assert headers["x-api-key"] == _anthropic_canary


def _gemini_cfg(byok):
    return LLMConfig(
        model="gemini-2.0-flash",
        model_endpoint_type="google_ai",
        model_endpoint="https://generativelanguage.googleapis.com",
        context_window=32000,
        provider_name="google_ai",
        provider_category=ProviderCategory.byok if byok else ProviderCategory.base,
    )


@pytest.fixture
def genai_rec(monkeypatch):
    import letta.llm_api.google_ai_client as mod

    calls = []

    class _Client:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(mod.genai, "Client", _Client)
    monkeypatch.setattr(model_settings, "gemini_api_key", "srv-canary-gemini-k2", raising=False)
    return calls


def _gemini(byok_key):
    from letta.llm_api.google_ai_client import GoogleAIClient

    client = GoogleAIClient()

    def _sync(_cfg):
        return byok_key, None, None

    async def _async(_cfg):
        return byok_key, None, None

    client.get_byok_overrides = _sync
    client.get_byok_overrides_async = _async
    return client


@pytest.mark.parametrize("which", ["sync", "async"])
def test_google_ai_byok_without_key_refused(genai_rec, which):
    client = _gemini(None)
    with pytest.raises(ValueError) as excinfo:
        if which == "sync":
            client._get_client(_gemini_cfg(byok=True))
        else:
            asyncio.run(client._get_client_async(_gemini_cfg(byok=True)))
    assert type(excinfo.value).__name__ == "KeyBindingRefused"
    assert genai_rec == []


@pytest.mark.parametrize("which", ["sync", "async"])
def test_google_ai_base_uses_server_key(genai_rec, which):
    client = _gemini(None)
    if which == "sync":
        client._get_client(_gemini_cfg(byok=False))
    else:
        asyncio.run(client._get_client_async(_gemini_cfg(byok=False)))
    assert genai_rec[0]["api_key"] == "srv-canary-gemini-k2"
