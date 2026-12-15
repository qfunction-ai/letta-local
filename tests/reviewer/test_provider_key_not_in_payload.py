"""P3: a provider key never enters what is sent to the model.

Uses a unique key string K. For the OpenAI-compatible client and the
Anthropic client: bind K the way tests/reviewer/test_provider_key_binding.py
binds it, build the request (a system message, a user message, one
tool), and assert K does not appear anywhere in json.dumps(request_data).
Each client also gets a
positive control: the same build with K appended to the system text
asserts K DOES appear in the payload — proving the system text is
serialized into the request body, so the absence check can actually see
a leak.
"""

import json
import uuid
from datetime import datetime, timezone
from unittest.mock import patch

from letta.llm_api.anthropic_client import AnthropicClient
from letta.llm_api.openai_client import OpenAIClient
from letta.schemas.enums import AgentType, ProviderCategory
from letta.schemas.llm_config import LLMConfig
from letta.schemas.message import Message as PydanticMessage, MessageRole, TextContent

K = "sk-proof-" + uuid.uuid4().hex

TOOL = [
    {
        "name": "web_search",
        "description": "Search the web",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }
]


def _messages(inject_key: bool):
    system_text = "You are a helpful assistant."
    if inject_key:
        system_text += f" {K}"
    return [
        PydanticMessage(
            id=f"message-{uuid.uuid4()}",
            role=MessageRole.system,
            content=[TextContent(text=system_text)],
            model="gpt-4o-mini",
            created_at=datetime.now(timezone.utc),
        ),
        PydanticMessage(
            id=f"message-{uuid.uuid4()}",
            role=MessageRole.user,
            content=[TextContent(text="hello")],
            model="gpt-4o-mini",
            created_at=datetime.now(timezone.utc),
        ),
    ]


def _openai_cfg() -> LLMConfig:
    return LLMConfig(
        model="gpt-4o-mini",
        model_endpoint_type="openai",
        model_endpoint="https://api.openai.com/v1",
        context_window=8192,
        provider_name="openai",
        provider_category=ProviderCategory.base,
    )


def _anthropic_cfg() -> LLMConfig:
    return LLMConfig(
        model="claude-sonnet-4-5",
        model_endpoint_type="anthropic",
        model_endpoint="https://api.anthropic.com",
        context_window=8192,
        provider_name="anthropic",
        provider_category=ProviderCategory.base,
    )


def _bound_openai_client(monkeypatch):
    """Bind K the way tests/reviewer/test_provider_key_binding.py binds it — the
    server key setting for the provider, so resolve_api_key hands K to the
    client constructor — and return the client. The binding assert below
    is the proof that K is what the resolver gives."""
    from letta.settings import model_settings

    monkeypatch.setattr(model_settings, "openai_api_key", K, raising=False)
    client = OpenAIClient()
    from letta.llm_api.key_binding import resolve_api_key

    assert client._key_provider(_openai_cfg()) == "openai"
    assert resolve_api_key("openai", "https://api.openai.com/v1") == K, "the bound key K must be what the resolver returns"
    return client


def _bound_anthropic_client(monkeypatch):
    """Bind K the way tests/reviewer/test_provider_key_binding.py binds it for
    Anthropic — get_byok_overrides returns K, which _get_anthropic_client
    hands to the SDK constructor — and return the client. The captured
    constructor kwargs asserted below are the proof that K is the auth
    value bound."""
    client = AnthropicClient()
    monkeypatch.setattr(client, "get_byok_overrides", lambda cfg: (K, None, None), raising=False)
    monkeypatch.setattr(client, "get_byok_overrides_async", None, raising=False)
    captured = {}

    class _FakeSDK:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        class beta:
            pass

    with patch("letta.llm_api.anthropic_client.anthropic.Anthropic", _FakeSDK):
        client._get_anthropic_client(_anthropic_cfg(), async_client=False)
    assert captured.get("api_key") == K, "the bound key K must be the client's auth value"
    return client


def test_openai_request_data_never_carries_key(monkeypatch):
    """The OpenAI-compatible request body never contains the provider key."""
    client = _bound_openai_client(monkeypatch)
    request_data = client.build_request_data(
        agent_type=AgentType.letta_v1_agent,
        messages=_messages(inject_key=False),
        llm_config=_openai_cfg(),
        tools=TOOL,
    )
    assert K not in json.dumps(request_data), "the provider key must not appear anywhere in the request payload"


def test_openai_injected_key_reaches_payload(monkeypatch):
    """Positive control: with K appended to the system text, the built
    request body DOES carry K — the absence check can see a leak."""
    client = _bound_openai_client(monkeypatch)
    request_data = client.build_request_data(
        agent_type=AgentType.letta_v1_agent,
        messages=_messages(inject_key=True),
        llm_config=_openai_cfg(),
        tools=TOOL,
    )
    assert K in json.dumps(request_data), "the system text must be serialized into the request body"


def test_anthropic_request_never_carries_key(monkeypatch):
    """The Anthropic request body never contains the provider key."""
    client = _bound_anthropic_client(monkeypatch)
    request_data = client.build_request_data(
        agent_type=AgentType.letta_v1_agent,
        messages=_messages(inject_key=False),
        llm_config=_anthropic_cfg(),
        tools=TOOL,
    )
    assert K not in json.dumps(request_data), "the provider key must not appear anywhere in the request payload"


def test_anthropic_injected_key_reaches_payload(monkeypatch):
    """Positive control: with K appended to the system text, the built
    request body DOES carry K — the absence check can see a leak."""
    client = _bound_anthropic_client(monkeypatch)
    request_data = client.build_request_data(
        agent_type=AgentType.letta_v1_agent,
        messages=_messages(inject_key=True),
        llm_config=_anthropic_cfg(),
        tools=TOOL,
    )
    assert K in json.dumps(request_data), "the system text must be serialized into the request body"
