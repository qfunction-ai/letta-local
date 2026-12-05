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
    """The Bedrock subclass gates under 'bedrock': off -> refused; on ->
    counted (the gate must not fall back to the base's 'anthropic')."""
    pytest.importorskip("aioboto3")
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "")
    from letta.llm_api.bedrock_client import BedrockClient
    from letta.llm_api.provider_posture import ProviderDisabled

    client = BedrockClient.__new__(BedrockClient)
    with pytest.raises(ProviderDisabled):
        await client.count_tokens(messages=[{"role": "user", "content": "x"}])
    assert not _RecordingAnthropic.instances
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "bedrock")
    total = await client.count_tokens(messages=[{"role": "user", "content": "hello"}])
    assert total == 42
    assert _RecordingAnthropic.calls == ["count"]


def test_bedrock_and_minimax_declare_their_posture_names():
    """The subclass wiring pinned structurally (importable even without
    the boto3 stack): each subclass overrides the base's posture name."""
    import inspect

    import letta.llm_api.minimax_client as mm

    src = inspect.getsource(mm)
    assert '_posture_provider = "minimax"' in src
    import pathlib

    bedrock_src = (pathlib.Path(__file__).resolve().parents[2] / "letta/llm_api/bedrock_client.py").read_text()
    assert '_posture_provider = "bedrock"' in bedrock_src
