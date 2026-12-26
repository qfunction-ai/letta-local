"""The end of a request to the model, without a server: what may be sent again, the pauses, and cloud providers."""

import httpx
import openai
import pytest
from pydantic import SecretStr

from letta.errors import LLMTimeoutError
from letta.llm_api import openai_client, time_limit
from letta.llm_api.openai_client import OpenAIClient, _ask_async
from letta.schemas.llm_config import LLMConfig
from letta.settings import model_settings, settings

_A_REQUEST = httpx.Request("POST", "http://127.0.0.1:1/v1/chat/completions")


def _a_config(the_type="vllm", the_endpoint="http://127.0.0.1:1/v1"):
    return LLMConfig(model="a-model", model_endpoint_type=the_type, model_endpoint=the_endpoint, context_window=8000)


@pytest.fixture
def the_cloud(monkeypatch):
    """A cloud provider that answers every request with a 500, and the requests it got."""
    the_requests = []

    async def _send(_client, a_request, **_kwargs):
        the_requests.append(a_request)
        return httpx.Response(500, request=a_request, json={"error": {"message": "a failure"}})

    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "openai")
    monkeypatch.setattr(model_settings, "openai_api_key", SecretStr("a-key"))
    monkeypatch.setattr(model_settings, "openai_api_base", "https://api.openai.com/v1")
    monkeypatch.setattr(httpx.AsyncClient, "send", _send)
    return the_requests


@pytest.mark.asyncio
async def test_a_cloud_provider_keeps_its_own_limits_and_tries(the_cloud, monkeypatch):
    the_config = _a_config("openai", "https://api.openai.com/v1")
    monkeypatch.setattr(settings, "local_llm_request_timeout_seconds", 1)
    # nothing of ours counts there, not even a run that is over
    monkeypatch.setattr(time_limit, "THE_END_OF_THE_RUN", type("", (), {"get": staticmethod(lambda: 0.0)}))
    assert time_limit.TheEnd(the_config).left() is None
    assert {"max_retries", "timeout"}.isdisjoint(OpenAIClient()._bound_client_kwargs(the_config, None))
    with pytest.raises(openai.InternalServerError):
        await OpenAIClient().request_async({"model": "a-model", "messages": []}, the_config)
    assert len(the_cloud) == 3, "the library sends a 500 twice more, as before"


def test_a_longer_limit_is_not_cut_off_by_the_library(monkeypatch):
    monkeypatch.setattr(settings, "local_llm_request_timeout_seconds", 1800)
    monkeypatch.setattr(model_settings, "vllm_api_base", "http://127.0.0.1:1/v1")
    the_kwargs = OpenAIClient()._bound_client_kwargs(_a_config(), None)
    assert (the_kwargs["max_retries"], the_kwargs["timeout"].read) == (0, 1800)


@pytest.mark.parametrize(
    "the_cause, is_sent_again",
    [
        (httpx.ConnectError("refused"), True),
        (httpx.ConnectTimeout("no answer"), True),
        (httpx.ReadError("broken"), False),
        (httpx.RemoteProtocolError("closed without an answer"), False),
        (httpx.ReadTimeout("silent"), False),
    ],
)
def test_only_a_connection_that_never_opened_is_sent_again(the_cause, is_sent_again):
    the_type = openai.APITimeoutError if isinstance(the_cause, httpx.TimeoutException) else openai.APIConnectionError
    an_error = the_type(request=_A_REQUEST)
    an_error.__cause__ = the_cause
    assert time_limit.can_be_sent_again(an_error) == is_sent_again


@pytest.mark.parametrize(
    "the_retry_after, a_try, the_pause",
    [(None, 0, 0.5), (None, 1, 1.0), ("2", 0, 2.0), ("3600", 0, 8.0), ("-5", 0, 0.0), ("tomorrow", 0, 0.5), ("nan", 0, 0.0)],
)
def test_the_pause_before_the_next_try(the_retry_after, a_try, the_pause):
    the_headers = {} if the_retry_after is None else {"retry-after": the_retry_after}
    an_error = openai.RateLimitError("busy", response=httpx.Response(429, headers=the_headers, request=_A_REQUEST), body=None)
    assert time_limit.TheEnd(_a_config()).pause_before(an_error, a_try) == the_pause


@pytest.mark.asyncio
async def test_a_pause_never_outlives_the_request(monkeypatch):
    monkeypatch.setattr(settings, "local_llm_request_timeout_seconds", 1)
    the_answers = []

    class _Busy:
        class chat:
            class completions:
                @staticmethod
                async def create(**_kwargs):
                    the_answers.append(429)
                    the_response = httpx.Response(429, headers={"retry-after": "7"}, request=_A_REQUEST)
                    raise openai.RateLimitError("busy", response=the_response, body=None)

    the_end = time_limit.time.monotonic() + 2
    with pytest.raises(LLMTimeoutError):
        await _ask_async(_Busy, {"model": "a-model", "messages": []}, _a_config())
    assert time_limit.time.monotonic() < the_end


@pytest.mark.parametrize(
    "the_type, the_address, is_local",
    [
        ("vllm", "http://10.0.0.5:8000/v1", True),
        ("openai", "http://127.0.0.1:1234/v1", True),
        ("openai", "https://api.openai.com/v1", False),
        ("openai", "https://api.mistral.ai/v1", False),
        ("openai", "https://api.cerebras.ai/v1", False),
        ("openai", "https://api.mistral.ai.example.test/v1", True),
    ],
)
def test_cloud_providers_keep_their_own_limits(monkeypatch, the_type, the_address, is_local):
    the_config = LLMConfig(model="m", model_endpoint_type=the_type, model_endpoint=the_address, context_window=8192)
    assert time_limit.is_a_local_server(the_config) is is_local
    # and the library's own tries
    monkeypatch.setattr(openai_client, "resolve_api_key", lambda *_some, **_more: "a-key")
    assert ("max_retries" in OpenAIClient()._bound_client_kwargs(the_config, None)) is is_local
