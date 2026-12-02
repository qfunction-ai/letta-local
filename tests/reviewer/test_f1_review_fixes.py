"""v0.16.42 independent-review fixes, round F1: credentials (reviewer-authored).

- Security review M-4: the Anthropic and Z.ai proxies forwarded every request header except a short denylist,
  so the server's own password (X-BARE-PASSWORD), cookies and Letta's user/org headers went to the provider.
  They now forward an allowlist.
- Adversarial review M-6: with OPENAI_BASE_URL set to OpenRouter's address and only OPENAI_API_KEY configured,
  the OpenAI client sent the placeholder key (it recognised OpenRouter before the operator's own OpenAI base).
- Adversarial review M-7: a BYOK Bedrock or Vertex config with no credentials used the server's AWS / Google
  Cloud credentials. A BYOK config now uses only its own.
- Security review L-5: the key-binding refusal message carried the refused URL, userinfo and query included.
"""

import asyncio
import importlib
import sys
import types

import pytest

from letta.llm_api.key_binding import KeyBindingRefused, resolve_api_key
from letta.schemas.enums import ProviderCategory
from letta.schemas.llm_config import LLMConfig
from letta.settings import model_settings

PW = "pw-canary-f1-server-password"


class _Req:
    def __init__(self, headers):
        self.headers = headers


def test_proxy_forwards_only_the_allowlist():
    from letta.server.rest_api.proxy_helpers import FORWARDED_HEADER_PREFIXES, FORWARDED_HEADERS, prepare_headers

    sent = {
        "X-BARE-PASSWORD": f"password {PW}",
        "Authorization": f"Bearer {PW}",
        "Cookie": f"session={PW}",
        "user_id": "user-f1",
        "X-Organization-Id": "org-f1",
        "X-Forwarded-For": "10.0.0.1",
        "x-api-key": "caller-key-f1",
        "anthropic-version": "2023-06-01",
        "anthropic-beta": "tools-2024",
        "x-stainless-lang": "python",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "sdk/1.0",
    }
    for name, kwargs in (("Anthropic Proxy", {}), ("Z.ai Proxy", {"use_bearer_auth": True})):
        out = prepare_headers(_Req(sent), name, **kwargs)
        assert PW not in str(out), (name, out)
        for k in out:
            assert k in FORWARDED_HEADERS or k.startswith(FORWARDED_HEADER_PREFIXES) or (k == "authorization" and kwargs), (name, k)
        for k in ("cookie", "user_id", "x-organization-id", "x-forwarded-for", "x-bare-password"):
            assert k not in {x.lower() for x in out}, (name, k)
        assert out["x-api-key"] == "caller-key-f1" and out["anthropic-version"] == "2023-06-01" and out["x-stainless-lang"] == "python"
    # Z.ai: the caller's own key becomes the Bearer token; the server's password never does
    assert prepare_headers(_Req(sent), "Z.ai Proxy", use_bearer_auth=True)["authorization"] == "Bearer caller-key-f1"


def _openai_cfg(endpoint):
    return LLMConfig(model="m", model_endpoint_type="openai", model_endpoint=endpoint, context_window=8000,
                     provider_name="openai", provider_category=ProviderCategory.base)


@pytest.fixture
def _keys(monkeypatch):
    monkeypatch.setattr(model_settings, "openai_api_key", "srv-canary-openai-f1", raising=False)
    monkeypatch.setattr(model_settings, "openrouter_api_key", None, raising=False)


def test_openai_base_set_to_openrouter_keeps_the_openai_key(_keys, monkeypatch):
    from letta.llm_api.openai_client import OpenAIClient

    monkeypatch.setattr(model_settings, "openai_api_base", "https://openrouter.ai/api/v1", raising=False)
    client = OpenAIClient.__new__(OpenAIClient)
    cfg = _openai_cfg("https://openrouter.ai/api/v1")
    assert client._key_provider(cfg) == "openai"
    assert client._bound_client_kwargs(cfg, None)["api_key"] == "srv-canary-openai-f1"


def test_openrouter_endpoint_without_that_base_still_binds_openrouter(_keys, monkeypatch):
    from letta.llm_api.openai_client import OpenAIClient

    monkeypatch.setattr(model_settings, "openai_api_base", "https://api.openai.com/v1", raising=False)
    monkeypatch.setattr(model_settings, "openrouter_api_key", "srv-canary-openrouter-f1", raising=False)
    client = OpenAIClient.__new__(OpenAIClient)
    cfg = _openai_cfg("https://openrouter.ai/api/v1")
    assert client._key_provider(cfg) == "openrouter"
    kwargs = client._bound_client_kwargs(cfg, None)
    assert kwargs["api_key"] == "srv-canary-openrouter-f1" and "srv-canary-openai-f1" not in str(kwargs)


def _bedrock_module(monkeypatch, calls):
    class Session:
        def client(self, *a, **k):
            calls.append(k)
            raise AssertionError("the server's AWS credentials were used")

    aioboto3 = types.ModuleType("aioboto3")
    session_mod = types.ModuleType("aioboto3.session")
    session_mod.Session = Session
    aioboto3.session = session_mod
    monkeypatch.setitem(sys.modules, "aioboto3", aioboto3)
    monkeypatch.setitem(sys.modules, "aioboto3.session", session_mod)
    monkeypatch.delitem(sys.modules, "letta.llm_api.bedrock_client", raising=False)
    return importlib.import_module("letta.llm_api.bedrock_client")


def test_bedrock_byok_without_credentials_is_refused(monkeypatch):
    calls = []
    mod = _bedrock_module(monkeypatch, calls)
    monkeypatch.setattr(model_settings, "aws_access_key_id", "srv-canary-aws-id", raising=False)
    monkeypatch.setattr(model_settings, "aws_secret_access_key", "srv-canary-aws-secret", raising=False)
    client = mod.BedrockClient.__new__(mod.BedrockClient)

    async def no_overrides(_cfg):
        return None, None, "us-east-1"

    client.get_byok_overrides_async = no_overrides
    cfg = LLMConfig(model="anthropic.claude", model_endpoint_type="bedrock", model_endpoint=None, context_window=8000,
                    provider_name="mybedrock", provider_category=ProviderCategory.byok)
    with pytest.raises(KeyBindingRefused):
        asyncio.run(client._get_anthropic_client_async(cfg, async_client=True))
    assert calls == []


@pytest.mark.parametrize("which", ["sync", "async"])
def test_vertex_byok_without_key_is_refused(monkeypatch, which):
    import letta.llm_api.google_vertex_client as mod

    built = []
    monkeypatch.setattr(mod, "Client", lambda *a, **k: built.append(k))
    client = mod.GoogleVertexClient.__new__(mod.GoogleVertexClient)
    client.get_byok_overrides = lambda _cfg: (None, None, None)

    async def none_async(_cfg):
        return None, None, None

    client.get_byok_overrides_async = none_async
    cfg = LLMConfig(model="gemini-2.0-flash", model_endpoint_type="google_vertex", model_endpoint=None, context_window=8000,
                    provider_name="myvertex", provider_category=ProviderCategory.byok)
    with pytest.raises(KeyBindingRefused):
        if which == "sync":
            client._get_client(cfg)
        else:
            asyncio.run(client._get_client_async(cfg))
    assert built == []


def test_vertex_base_still_uses_the_server_project(monkeypatch):
    import letta.llm_api.google_vertex_client as mod

    built = []
    monkeypatch.setattr(mod, "Client", lambda *a, **k: built.append(k))
    client = mod.GoogleVertexClient.__new__(mod.GoogleVertexClient)
    client.get_byok_overrides = lambda _cfg: (None, None, None)
    cfg = LLMConfig(model="gemini-2.0-flash", model_endpoint_type="google_vertex", model_endpoint=None, context_window=8000,
                    provider_name="google_vertex", provider_category=ProviderCategory.base)
    client._get_client(cfg)
    assert built and built[0].get("vertexai") is True


def test_refusal_message_carries_no_userinfo_or_query():
    with pytest.raises(KeyBindingRefused) as exc:
        resolve_api_key("openai", "https://user:secret-f1@evil.example:8443/v1?token=tok-f1")
    msg = str(exc.value)
    assert "secret-f1" not in msg and "tok-f1" not in msg and "user:" not in msg
    assert "evil.example" in msg
