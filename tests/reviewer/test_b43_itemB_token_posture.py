"""Token counting must respect the provider posture: with a provider
off, message or memory text must not reach that provider's token-count
API. The local approximate tokenizer is the fallback."""

import pytest

from letta.schemas.llm_config import LLMConfig


@pytest.fixture()
def _anthropic_off(monkeypatch):
    """The anthropic cloud provider is off (the LettaLocal default)."""
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "")
    return None


def _actor():
    from letta.schemas.user import User as PydanticUser

    return PydanticUser(
        id="user-00000000-0000-0000-0000-000000000002",
        organization_id="org-1",
        name="handle-user",
    )


def _anthropic_config():
    return LLMConfig(
        model="claude-3-5-sonnet-20241022",
        model_endpoint_type="anthropic",
        model_endpoint="https://api.anthropic.com",
        context_window=200000,
    )


@pytest.mark.asyncio
async def test_create_token_counter_uses_local_tokenizer_when_provider_off(_anthropic_off):
    """With anthropic off, create_token_counter must NOT build the
    Anthropic client: it returns the local approximate counter."""
    from letta.services.context_window_calculator.token_counter import (
        AnthropicTokenCounter,
        ApproxTokenCounter,
        create_token_counter,
    )

    counter = create_token_counter(model_endpoint_type="anthropic", model="claude-3-5-sonnet-20241022")
    assert not isinstance(counter, AnthropicTokenCounter), (
        "a counter for an OFF provider was built — message text would reach its API"
    )
    assert isinstance(counter, ApproxTokenCounter)


@pytest.mark.asyncio
async def test_count_tokens_makes_no_client_call_when_provider_off(_anthropic_off, monkeypatch):
    """count_tokens on an off provider must not call the provider's client
    (the recording stub stays empty); it falls back to the local count."""
    from letta.services.context_window_calculator.token_counter import create_token_counter

    calls = []

    class _RecordingAnthropic:
        def __init__(self, *a, **k):
            calls.append("constructed")

        async def beta_messages_count_tokens(self, **kwargs):
            calls.append(("count", kwargs.get("messages")))

    import letta.llm_api.anthropic_client as ac

    monkeypatch.setattr(ac.anthropic, "AsyncAnthropic", _RecordingAnthropic)

    counter = create_token_counter(model_endpoint_type="anthropic", model="claude-3-5-sonnet-20241022")
    text = "SECRET-MEMORY-TEXT should not be counted remotely"
    total = await counter.count_text_tokens(text)
    assert not calls, f"the provider's client was used for token counting: calls={calls}"
    assert isinstance(total, int) and total > 0


@pytest.mark.asyncio
async def test_get_llm_config_from_handle_refuses_off_provider(_anthropic_off, monkeypatch):
    """get_llm_config_from_handle has the same posture check: an off
    provider's handle is refused, not resolved."""
    from letta.llm_api.provider_posture import ProviderDisabled
    from letta.services.provider_manager import ProviderManager

    pm = ProviderManager()

    class _FakeProviderRow:
        name = "anthropic"
        provider_category = "byok"
        provider_type = "anthropic"
        base_url = "https://api.anthropic.com"
        is_deleted = False
        organization_id = "org-1"

        def cast_to_subtype(self):
            return self

    async def _fake_get_model_by_handle_async(handle, actor, model_type):
        return None  # not in the DB -> the BYOK branch runs

    async def _fake_list_providers_async(actor=None, name=None, provider_category=None):
        return [_FakeProviderRow()]

    monkeypatch.setattr(pm, "get_model_by_handle_async", _fake_get_model_by_handle_async)
    monkeypatch.setattr(pm, "list_providers_async", _fake_list_providers_async)
    with pytest.raises(ProviderDisabled):
        await pm.get_llm_config_from_handle(handle="anthropic/claude-3-5-sonnet-20241022", actor=_actor())
