"""v0.16.42 K-3: a model handle resolves to a configured endpoint, never a guessed `https://api.{type}.com/v1`
(reviewer-authored).

LLM and embedding handles go through one helper, `provider_endpoint`. For Ollama the embedding endpoint is now
the OpenAI-compatible `/v1` base, the same base Ollama's own embedding listing and the LLM path use, so it works
whether or not OLLAMA_BASE_URL ends in /v1.
"""

import ast
import asyncio
import pathlib
from types import SimpleNamespace

import pytest

from letta.schemas.enums import ProviderCategory, ProviderType
from letta.schemas.providers import Provider
from letta.settings import model_settings

REPO = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(model_settings, "openai_api_base", "https://llm-gateway.corp.example/v1", raising=False)
    # these tests assert ENDPOINT derivation per provider type, not the
    # provider posture: enable every cloud provider so the handle
    # resolution posture gate (added when token counting gained its
    # posture check) does not refuse the providers under test
    monkeypatch.setenv(
        "LETTA_CLOUD_PROVIDERS",
        "openai,anthropic,google_ai,google_vertex,bedrock,together,xai,openrouter,deepseek,mistral",
    )


def _actor():
    from letta.schemas.user import User

    return User(name="k3", organization_id="org-00000000-0000-4000-8000-000000000000")


def _bare(self):
    """A provider subtype with no base URL at all (SDK-based providers)."""
    return SimpleNamespace(base_url=None, get_default_max_output_tokens=lambda name: 4096)


def _provider(provider_type, base_url=None, name=None):
    return Provider(
        id="provider-00000000-0000-4000-8000-000000000001",
        name=name or provider_type.value,
        provider_type=provider_type,
        provider_category=ProviderCategory.base,
        base_url=base_url,
    )


def _manager(provider, model_type, endpoint_type):
    from letta.services.provider_manager import ProviderManager

    pm = ProviderManager()
    model = SimpleNamespace(
        name="m",
        handle=f"{provider.name}/m",
        model_endpoint_type=endpoint_type,
        embedding_dim=768,
        max_context_window=8192,
        provider_id=provider.id,
    )

    async def _model(handle, actor, model_type=None):
        return model

    async def _get_provider(provider_id, actor):
        return provider

    pm.get_model_by_handle_async = _model
    pm.get_provider_async = _get_provider
    return pm


def _embedding(provider, endpoint_type="ollama"):
    pm = _manager(provider, "embedding", endpoint_type)
    return asyncio.run(pm.get_embedding_config_from_handle(handle=f"{provider.name}/m", actor=_actor()))


def _llm(provider, endpoint_type):
    pm = _manager(provider, "llm", endpoint_type)
    return asyncio.run(pm.get_llm_config_from_handle(handle=f"{provider.name}/m", actor=_actor()))


@pytest.mark.parametrize("base", ["http://ollama:11434", "http://ollama:11434/"])
def test_ollama_embedding_endpoint_is_the_openai_compatible_base(base):
    cfg = _embedding(_provider(ProviderType.ollama, base))
    assert cfg.embedding_endpoint == "http://ollama:11434/v1"


def test_ollama_embedding_endpoint_with_v1_unchanged():
    cfg = _embedding(_provider(ProviderType.ollama, "http://host.docker.internal:11434/v1"))
    assert cfg.embedding_endpoint == "http://host.docker.internal:11434/v1"


def test_ollama_llm_and_embedding_agree():
    p = _provider(ProviderType.ollama, "http://ollama:11434")
    assert _llm(p, "ollama").model_endpoint == _embedding(p).embedding_endpoint


@pytest.mark.parametrize("provider_type,endpoint_type", [(ProviderType.bedrock, "bedrock"), (ProviderType.google_ai, "google_ai")])
def test_llm_endpoint_never_guessed_from_type(monkeypatch, provider_type, endpoint_type):
    p = _provider(provider_type)
    monkeypatch.setattr(type(p), "cast_to_subtype", _bare)
    assert _llm(p, endpoint_type).model_endpoint is None


def test_llm_endpoint_falls_back_to_the_configured_base(monkeypatch):
    p = _provider(ProviderType.openai)
    monkeypatch.setattr(type(p), "cast_to_subtype", _bare)
    assert _llm(p, "openai").model_endpoint == "https://llm-gateway.corp.example/v1"


@pytest.mark.parametrize("provider_type", [ProviderType.google_ai, ProviderType.bedrock])
def test_embedding_endpoint_never_guessed_from_type(monkeypatch, provider_type):
    p = _provider(provider_type)
    monkeypatch.setattr(type(p), "cast_to_subtype", _bare)
    assert _embedding(p, endpoint_type="openai").embedding_endpoint is None


def test_no_type_guessed_urls_left_in_the_package():
    offenders = []
    for path in (REPO / "letta").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.JoinedStr):
                text = ast.unparse(node)
                if "https://api.{" in text and ".com" in text:
                    offenders.append(f"{path.relative_to(REPO)}:{node.lineno}")
    assert offenders == []
