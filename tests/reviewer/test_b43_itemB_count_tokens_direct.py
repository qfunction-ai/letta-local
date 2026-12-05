"""Direct tests on AnthropicClient.count_tokens: the posture gate uses the
class's posture name (LLM clients carry no provider_type attribute), and
when the provider is ON the counting endpoint is actually reachable — the
regression this pins is an AttributeError on a nonexistent attribute."""

from typing import ClassVar

import pytest


class _RecordingAnthropic:
    """Records construction + the count call; returns a fake response."""

    instances: ClassVar[list] = []
    calls: ClassVar[list] = []

    def __init__(self, *a, **k):
        _RecordingAnthropic.instances.append(self)

    @property
    def beta(self):
        outer = self

        class _Beta:
            @property
            def messages(self):
                outer.calls.append("count")

                class _Msg:
                    async def count_tokens(self, **kwargs):
                        return type("R", (), {"input_tokens": 42})()

                return _Msg()

        return _Beta()


@pytest.fixture()
def _rec(monkeypatch):
    _RecordingAnthropic.instances = []
    _RecordingAnthropic.calls = []
    import letta.llm_api.anthropic_client as ac

    monkeypatch.setattr(ac.anthropic, "AsyncAnthropic", _RecordingAnthropic)
    return ac


@pytest.mark.asyncio
async def test_count_tokens_off_provider_refuses_and_never_constructs(_rec, monkeypatch):
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "")
    from letta.llm_api.anthropic_client import AnthropicClient
    from letta.llm_api.provider_posture import ProviderDisabled

    client = AnthropicClient.__new__(AnthropicClient)
    with pytest.raises(ProviderDisabled):
        await client.count_tokens(messages=[{"role": "user", "content": "x"}])
    assert not _RecordingAnthropic.instances, "a client was constructed for an OFF provider"
    assert not _RecordingAnthropic.calls


@pytest.mark.asyncio
async def test_count_tokens_on_provider_actually_counts(_rec, monkeypatch):
    """THE regression case: with anthropic enabled, count_tokens must reach
    the counting endpoint (the bug raised AttributeError instead)."""
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "anthropic")
    from letta.llm_api.anthropic_client import AnthropicClient

    client = AnthropicClient.__new__(AnthropicClient)
    total = await client.count_tokens(messages=[{"role": "user", "content": "hello"}])
    assert total == 42
    assert _RecordingAnthropic.instances, "the counting endpoint was never reached"
    assert _RecordingAnthropic.calls == ["count"]


@pytest.mark.asyncio
async def test_bedrock_subclass_maps_to_its_own_posture_name(_rec, monkeypatch):
    """count_tokens goes where the text goes: a Bedrock-only server must
    NOT send message text to Anthropic's counting endpoint (bedrock alone
    -> ProviderDisabled, no client constructed; bedrock+anthropic ->
    counted through the stub)."""
    pytest.importorskip("aioboto3")
    from letta.llm_api.bedrock_client import BedrockClient
    from letta.llm_api.provider_posture import ProviderDisabled

    client = BedrockClient.__new__(BedrockClient)
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "bedrock")
    with pytest.raises(ProviderDisabled):
        await client.count_tokens(messages=[{"role": "user", "content": "x"}])
    assert not _RecordingAnthropic.instances, "bedrock-only text reached Anthropic's counting endpoint"
    assert not _RecordingAnthropic.calls
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "bedrock,anthropic")
    total = await client.count_tokens(messages=[{"role": "user", "content": "hello"}])
    assert total == 42
    assert _RecordingAnthropic.calls == ["count"]


@pytest.mark.asyncio
async def test_minimax_subclass_maps_to_its_own_posture_name(_rec, monkeypatch):
    """The same pair for MiniMax: minimax alone -> ProviderDisabled with
    no client constructed; minimax+anthropic -> counted."""
    from letta.llm_api.minimax_client import MiniMaxClient
    from letta.llm_api.provider_posture import ProviderDisabled

    client = MiniMaxClient.__new__(MiniMaxClient)
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "minimax")
    with pytest.raises(ProviderDisabled):
        await client.count_tokens(messages=[{"role": "user", "content": "x"}])
    assert not _RecordingAnthropic.instances, "minimax-only text reached Anthropic's counting endpoint"
    assert not _RecordingAnthropic.calls
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "minimax,anthropic")
    total = await client.count_tokens(messages=[{"role": "user", "content": "hello"}])
    assert total == 42
    assert _RecordingAnthropic.calls == ["count"]


def test_bedrock_and_minimax_declare_their_posture_names():
    """The subclass wiring pinned by attribute (no source grep): each
    subclass overrides the base's posture name."""
    pytest.importorskip("aioboto3")
    from letta.llm_api.bedrock_client import BedrockClient
    from letta.llm_api.minimax_client import MiniMaxClient

    assert MiniMaxClient._posture_provider == "minimax"
    assert BedrockClient._posture_provider == "bedrock"
