"""The Anthropic SDK 2.22 recorder tests: every client construction path talks
to the provider through the guarded transport (the shared factory's client,
redirects off, only the configured base URL), with the sampling keys stripped
from every Anthropic-family request body and MiniMax's temperature still
riding in extra_body. The recorder is a local loopback HTTP server; the tests
make real SDK calls against it — no SDK mocks.

RED shape (shown in the review evidence): with the factory swapped for a
redirect-following client in a scratch copy, the redirect test fails (the
target receives the request) and the transport assertion fails.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx2
import pytest

# A pinned 0.75.0-shaped batch response fixture: the storage round-trip must
# preserve exactly this under 2.22.0.
PINNED_BATCH_JSON = {
    "id": "msgbatch_01ABC",
    "type": "message_batch",
    "processing_status": "in_progress",
    "request_counts": {"succeeded": 0, "errored": 0, "canceled": 0, "expired": 0, "processing": 2},
    "ended_at": None,
    "created_at": "2026-12-01T00:00:00Z",
    "expires_at": "2026-12-02T00:00:00Z",
    "cancel_initiated_at": None,
    "results_url": None,
    "archived_at": None,
    "cancel_requested_at": None,
}

# A recorded message-stream event sequence (SSE payloads as JSON), replayed
# through both streaming interfaces.
RECORDED_STREAM_EVENTS = [
    {"type": "message_start", "message": {"id": "msg_r", "type": "message", "role": "assistant", "content": [], "model": "claude-test", "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 2}},
    {"type": "message_stop"},
]

VALID_MESSAGE_RESPONSE = {
    "id": "msg_rec",
    "type": "message",
    "role": "assistant",
    "model": "claude-test",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


class _RecorderHandler(BaseHTTPRequestHandler):
    """Mode-driven recorder: 'ok' serves valid JSON; 'redirect' answers 307
    pointing at the target server; every request is logged."""

    def log_message(self, *a):  # silence the default stderr chatter
        return

    def do_POST(self):
        srv = self.server
        length = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(length)
        srv.requests.append(
            {"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": json.loads(body) if body else {}}
        )
        if srv.mode == "redirect" and not self.path.startswith("/target"):
            self.send_response(307)
            self.send_header("Location", f"http://127.0.0.1:{srv.target_port}{self.path}")
            self.send_header("content-length", "0")
            self.end_headers()
            return
        if self.path.endswith("count_tokens"):
            payload = {"input_tokens": 42}
        elif self.path.endswith("/ocr") or self.path.endswith("/ocr/"):
            payload = {"pages": [], "model": "mistral-ocr-latest", "usage_info": {"pages_processed": 1}}
        else:
            payload = VALID_MESSAGE_RESPONSE
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST


class _TargetHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        return

    def do_POST(self):
        self.server.requests.append(self.path)
        self.send_response(200)
        self.send_header("content-length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    do_GET = do_POST


@pytest.fixture()
def recorder():
    main = ThreadingHTTPServer(("127.0.0.1", 0), _RecorderHandler)
    target = ThreadingHTTPServer(("127.0.0.1", 0), _TargetHandler)
    main.requests, target.requests = [], []
    main.mode = "ok"
    main.target_port = target.server_address[1]
    threads = [
        threading.Thread(target=main.serve_forever, daemon=True),
        threading.Thread(target=target.serve_forever, daemon=True),
    ]
    for t in threads:
        t.start()
    main.target = target
    yield main
    main.shutdown()
    target.shutdown()
    for t in threads:
        t.join(timeout=5)
    main.server_close()
    target.server_close()


def _llm_config(**overrides):
    from letta.schemas.llm_config import LLMConfig

    fields = {
        "model": "claude-test-model",
        "model_endpoint": "http://placeholder",
        "model_endpoint_type": "anthropic",
        "context_window": 100000,
        "temperature": 0.7,
    }
    fields.update(overrides)
    return LLMConfig(**fields)


def _transport_of(client):
    """The SDK client's effective transport: the httpx2 client the SDK was
    built with."""
    return getattr(client, "_client", None)


def _assert_guarded_transport(client, expected_cls):
    transport = _transport_of(client)
    assert transport is not None, "the SDK client has no transport"
    follow = getattr(transport, "follow_redirects", None)
    assert follow is False, (
        f"redirects must be off on the guarded transport; got {follow!r} — this is a default SDK client, not the factory's"
    )
    return transport


def _request_params_for(llm_config):
    """The product's own request builder: the params every messages/stream
    call (and each batch request) carries."""
    from letta.llm_api.anthropic_client import AnthropicClient

    client = AnthropicClient.__new__(AnthropicClient)
    client.use_tool_naming = True

    class _Msg:
        def __init__(self, role, content):
            self.role = role
            self.content = content
            self.tool_calls = None

        def to_anthropic_dict(self, *a, **k):
            return {"role": self.role, "content": self.content}

    params = client.build_request_data(
        agent_type=None,
        messages=[_Msg("system", "You are a test assistant."), _Msg("user", "hello")],
        llm_config=llm_config,
        tools=[],
    )
    assert isinstance(params, dict)
    return params


def _strip_stream_flag(params):
    params = dict(params)
    params.pop("stream", None)
    return params


# --- the direct Anthropic path ---


def test_direct_path_redirect_is_not_followed(recorder, monkeypatch):
    import anthropic

    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{recorder.server_address[1]}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "recorder-key")
    recorder.mode = "redirect"

    from letta.llm_api.anthropic_client import AnthropicClient

    client = AnthropicClient.__new__(AnthropicClient)
    sdk_client = client._get_anthropic_client(_llm_config(), async_client=True)

    _assert_guarded_transport(sdk_client, anthropic.DefaultAsyncHttpxClient)

    params = _strip_stream_flag(_request_params_for(_llm_config()))
    with pytest.raises(Exception) as excinfo:
        asyncio.run(sdk_client.beta.messages.create(**params))

    assert not isinstance(excinfo.value, StopIteration)
    assert recorder.target.requests == [], "the redirect target received a request: redirects are being followed"
    assert all(r["path"] != "/target" for r in recorder.requests)


def test_direct_path_body_and_transport(recorder, monkeypatch):
    import anthropic

    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{recorder.server_address[1]}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "recorder-key")

    from letta.llm_api.anthropic_client import AnthropicClient

    client = AnthropicClient.__new__(AnthropicClient)
    sdk_client = client._get_anthropic_client(_llm_config(temperature=0.7), async_client=True)
    _assert_guarded_transport(sdk_client, anthropic.DefaultAsyncHttpxClient)

    params = _strip_stream_flag(_request_params_for(_llm_config(temperature=0.7)))
    response = asyncio.run(sdk_client.beta.messages.create(**params))
    assert response.id == "msg_rec"

    recorded = recorder.requests[-1]
    for key in ("temperature", "top_p", "top_k"):
        assert key not in recorded["body"], f"the removed sampling key {key!r} was sent in the request body"
    version = recorded["headers"].get("anthropic-version")
    assert version == "2026-10-21", f"the SDK must send the new API version header, sent {version!r}"
    assert recorded["headers"].get("host", "").startswith("127.0.0.1"), "the request left the configured base URL"
    # the 2026-10-21 SDK sends the key as Authorization Bearer, not X-Api-Key
    assert "authorization" in recorded["headers"] and recorded["headers"]["authorization"].startswith("Bearer "), (
        f"the direct request must carry an Authorization Bearer header, got {recorded['headers']!r}"
    )
    assert "x-api-key" not in recorded["headers"], f"the old X-Api-Key header is still sent: {recorded['headers']!r}"


# --- the batch-agent path (server.py's construction, through the factory) ---


def test_batch_agent_path_factory_transport_and_redirect(recorder, monkeypatch):
    import anthropic

    from letta.llm_api.http_clients import provider_async_anthropic_client

    timeout = httpx2.Timeout(connect=10.0, read=20.0, write=10.0, pool=10.0)
    limits = httpx2.Limits(max_connections=100, max_keepalive_connections=80, keepalive_expiry=300)
    # exactly the construction server.py performs for the batch agent
    sdk_client = anthropic.AsyncAnthropic(http_client=provider_async_anthropic_client(timeout=timeout, limits=limits))

    transport = _assert_guarded_transport(sdk_client, anthropic.DefaultAsyncHttpxClient)
    carried = getattr(transport, "timeout", None)
    assert carried is not None and getattr(carried, "read", None) == 20.0 and getattr(carried, "connect", None) == 10.0, (
        f"the batch agent's timeouts did not reach the guarded transport: {carried!r}"
    )
    # limits live on the transport's connection pool
    pool = getattr(getattr(transport, "_transport", None), "_pool", None)
    assert pool is not None and getattr(pool, "_max_connections", None) == 100, (
        f"the batch agent's connection limits did not reach the guarded transport: {pool!r}"
    )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "recorder-key")
    sdk_client = sdk_client.copy(base_url=f"http://127.0.0.1:{recorder.server_address[1]}")
    recorder.mode = "redirect"
    params = _strip_stream_flag(_request_params_for(_llm_config()))
    with pytest.raises(Exception):
        asyncio.run(sdk_client.beta.messages.create(**params))
    assert recorder.target.requests == [], "the batch agent's transport followed a redirect"


# --- the MiniMax path ---


def test_minimax_path_temperature_in_extra_body_and_headers(recorder, monkeypatch):
    import anthropic

    import letta.llm_api.minimax_client as mm

    monkeypatch.setattr(mm, "resolve_api_key", lambda *a, **k: "recorder-key")
    from letta.llm_api.minimax_client import MiniMaxClient

    client = MiniMaxClient.__new__(MiniMaxClient)
    sdk_client = asyncio.run(
        client._get_anthropic_client_async(
            _llm_config(model_endpoint=f"http://127.0.0.1:{recorder.server_address[1]}", temperature=1.7), async_client=True
        )
    )
    _assert_guarded_transport(sdk_client, anthropic.DefaultAsyncHttpxClient)

    mini = MiniMaxClient.__new__(MiniMaxClient)
    mini.use_tool_naming = True

    class _Msg:
        def __init__(self, role, content):
            self.role = role
            self.content = content
            self.tool_calls = None

        def to_anthropic_dict(self, *a, **k):
            return {"role": self.role, "content": self.content}

    params = mini.build_request_data(
        agent_type=None,
        messages=[_Msg("system", "You are a test assistant."), _Msg("user", "hello")],
        llm_config=_llm_config(model_endpoint=f"http://127.0.0.1:{recorder.server_address[1]}", temperature=1.7),
        tools=[],
    )
    params.pop("stream", None)
    response = asyncio.run(sdk_client.beta.messages.create(**params))
    assert response.id == "msg_rec"

    recorded = recorder.requests[-1]
    # clamped to the MiniMax maximum (1.7 -> 1.0) and riding in extra_body
    assert recorded["body"].get("temperature") == 1.0, f"MiniMax must still receive a clamped temperature, got {recorded['body'].get('temperature')!r}"
    # the SDK's headers against MiniMax's own API, recorded for the evidence
    assert recorded["headers"].get("anthropic-version") == "2026-10-21"
    assert recorded["headers"].get("host", "").startswith("127.0.0.1")

    # the low clamp too (<= 0 -> 0.01)
    recorder.requests.clear()
    params = mini.build_request_data(
        agent_type=None,
        messages=[_Msg("system", "You are a test assistant."), _Msg("user", "hello")],
        llm_config=_llm_config(model_endpoint=f"http://127.0.0.1:{recorder.server_address[1]}", temperature=-0.5),
        tools=[],
    )
    params.pop("stream", None)
    asyncio.run(sdk_client.beta.messages.create(**params))
    assert recorder.requests[-1]["body"].get("temperature") == 0.01

    # the MiniMax path must not follow a redirect either
    recorder.requests.clear()
    recorder.target.requests.clear()
    recorder.mode = "redirect"
    with pytest.raises(Exception):
        asyncio.run(sdk_client.beta.messages.create(**params))
    assert recorder.target.requests == [], "the MiniMax path followed a redirect to the target"
    recorder.mode = "ok"

    # the auth header the SDK sends on the MiniMax path: the 2026-10-21
    # SDK carries the key as Authorization Bearer, not X-Api-Key
    recorder.requests.clear()
    asyncio.run(sdk_client.beta.messages.create(**params))
    auth_headers = recorder.requests[-1]["headers"]
    assert "authorization" in auth_headers and auth_headers["authorization"].startswith("Bearer "), (
        f"the MiniMax request must carry an Authorization Bearer header, got {auth_headers!r}"
    )
    assert "x-api-key" not in auth_headers, f"the old X-Api-Key header is still sent: {auth_headers!r}"


# --- 5b. extra_body can never reach the batch path or token counting ---


def test_batch_params_strip_extra_body():
    from anthropic.types.beta.message_create_params import MessageCreateParamsNonStreaming

    from letta.llm_api.anthropic_client import _batch_request_params

    params = {
        "model": "m",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}],
        "extra_body": {"temperature": 1.0},
    }
    stripped = _batch_request_params(params)
    assert "extra_body" not in stripped
    # the typed batch params accept a dict value under extra_body — which is
    # exactly why it must be stripped: it would go out as a literal body key
    built = MessageCreateParamsNonStreaming(**params)
    assert dict(built)["extra_body"] == {"temperature": 1.0}
    built_stripped = MessageCreateParamsNonStreaming(**stripped)
    assert "extra_body" not in dict(built_stripped)


def test_minimax_count_tokens_body_carries_no_extra_body(recorder, monkeypatch):
    import letta.llm_api.minimax_client as mm

    # count_tokens checks the anthropic posture and the class's own
    # provider posture, so both must be on; its client is built with the
    # SDK's own env fallback for the key
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "minimax,anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "recorder-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{recorder.server_address[1]}")
    monkeypatch.setattr(mm, "resolve_api_key", lambda *a, **k: "recorder-key")
    from letta.settings import model_settings

    monkeypatch.setattr(model_settings, "minimax_api_key", "recorder-key")
    from letta.llm_api.minimax_client import MiniMaxClient

    client = MiniMaxClient.__new__(MiniMaxClient)
    total = asyncio.run(client.count_tokens(messages=[{"role": "user", "content": "hello"}]))
    assert total >= 1
    recorded = [r for r in recorder.requests if r["path"].endswith("count_tokens")]
    assert recorded, "the counting endpoint was never reached"
    assert "extra_body" not in recorded[-1]["body"], "extra_body leaked into the counting request"
    assert "temperature" not in recorded[-1]["body"], "temperature leaked into the counting request"


# --- the Mistral OCR path ---


def test_mistral_ocr_path_guarded_transport_and_redirect(recorder, monkeypatch):
    from mistralai.client import Mistral

    from letta.llm_api.http_clients import provider_async_mistral_client
    from letta.settings import settings

    monkeypatch.setattr(settings, "mistral_api_key", "recorder-key")

    async def _run(mode):
        recorder.mode = mode
        async with Mistral(
            api_key="recorder-key",
            server_url=f"http://127.0.0.1:{recorder.server_address[1]}",
            async_client=provider_async_mistral_client(),
        ) as mistral:
            return await mistral.ocr.process_async(
                model="mistral-ocr-latest",
                document={"type": "document_url", "document_url": "data:application/pdf;base64,AAAA"},
                include_image_base64=False,
            )

    # ok mode: the request reaches the recorder through the guarded client
    response = asyncio.run(_run("ok"))
    assert response is not None

    # the transport is the factory's: an httpx2.AsyncClient with redirects
    # off (the SDK's retry/error wrapping is written against httpx2)
    import httpx2 as _httpx2

    client = provider_async_mistral_client()
    follow = getattr(client, "follow_redirects", None)
    assert follow is False, f"the guarded Mistral transport must not follow redirects, got {follow!r}"
    assert isinstance(client, _httpx2.AsyncClient), (
        f"the Mistral transport must be an httpx2.AsyncClient, got {type(client).__module__}.{type(client).__name__}"
    )

    # base URL only: the host is the recorder's loopback address
    recorded = recorder.requests[-1]
    assert recorded["headers"].get("host", "").startswith("127.0.0.1"), "the request left the configured base URL"

    # auth header shown: what the SDK sends alongside the OCR call
    auth_headers = recorded["headers"]
    assert (
        "authorization" in auth_headers and auth_headers["authorization"].startswith("Bearer ")
    ) or "x-api-key" in auth_headers, f"no recognisable auth header on the Mistral request: {auth_headers!r}"

    # RED shape: with the recorder answering 307, the target gets nothing
    recorder.requests.clear()
    recorder.target.requests.clear()
    with pytest.raises(Exception):
        asyncio.run(_run("redirect"))
    assert recorder.target.requests == [], "the Mistral path followed a redirect to the target"
    recorder.mode = "ok"


# --- the token-counting path ---


def test_count_tokens_body_carries_no_sampling_keys(recorder, monkeypatch):
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "anthropic")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{recorder.server_address[1]}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "recorder-key")
    from letta.llm_api.anthropic_client import AnthropicClient

    client = AnthropicClient.__new__(AnthropicClient)
    total = asyncio.run(client.count_tokens(messages=[{"role": "user", "content": "hello"}]))
    assert total >= 1
    recorded = [r for r in recorder.requests if r["path"].endswith("count_tokens")]
    assert recorded, "the counting endpoint was never reached"
    for key in ("temperature", "top_p", "top_k"):
        assert key not in recorded[-1]["body"], f"the counting request carried the removed key {key!r}"


# --- the Bedrock path: the construction uses the guarded transport ---


def test_bedrock_construction_uses_the_factory_transport(monkeypatch):
    pytest.importorskip("aioboto3")
    import anthropic

    from letta.llm_api.bedrock_client import BedrockClient

    class _FakeSTS:
        async def get_session_token(self):
            return {"Credentials": {"AccessKeyId": "ak", "SecretAccessKey": "sk", "SessionToken": "st"}}

    class _FakeSession:
        def __init__(self, *a, **k):
            return

        def client(self, *a, **k):
            import contextlib

            @contextlib.asynccontextmanager
            async def _ctx():
                yield _FakeSTS()

            return _ctx()

    import letta.llm_api.bedrock_client as bc

    monkeypatch.setattr(bc, "Session", _FakeSession)

    client = BedrockClient.__new__(BedrockClient)
    sdk_client = asyncio.run(
        client._get_anthropic_client_async(_llm_config(), async_client=True)
    )
    _assert_guarded_transport(sdk_client, anthropic.DefaultAsyncHttpxClient)


# --- the error-mapping arms under the httpx2 transport ---


def test_anthropic_error_arms_classify_the_httpx2_cause():
    import anthropic

    from letta.llm_api.anthropic_client import AnthropicClient

    client = AnthropicClient.__new__(AnthropicClient)

    streaming_err = anthropic.APIConnectionError(request=object.__new__(httpx2.Request))
    streaming_err.__cause__ = httpx2.RemoteProtocolError("peer closed connection without sending complete message body")
    mapped = client.handle_llm_error(streaming_err)
    assert "Connection error during Anthropic streaming" in mapped.message

    network_err = anthropic.APIConnectionError(request=object.__new__(httpx2.Request))
    network_err.__cause__ = httpx2.ConnectError("connection refused")
    mapped = client.handle_llm_error(network_err)
    assert "Network error during Anthropic streaming" in mapped.message
    assert mapped.details.get("error_type") == "ConnectError"

    timeout_err = anthropic.APITimeoutError(request=object.__new__(httpx2.Request))
    mapped = client.handle_llm_error(timeout_err)
    assert "timed out" in mapped.message.lower()


def test_base_handler_httpx_arm_still_maps_for_the_openai_family():
    import httpx

    from letta.llm_api.llm_client_base import LLMClientBase

    err = httpx.RemoteProtocolError("peer closed connection without sending complete message body")
    mapped = LLMClientBase.handle_llm_error(object(), err)
    assert "Connection error during streaming" in mapped.message


# --- the type-only imports and the stored-batch-row round-trip ---


def test_type_only_imports_still_work():
    # every module that imports anthropic types imports cleanly and the
    # types themselves construct under 2.22.0
    import importlib

    for mod in (
        "letta.orm.llm_batch_job",
        "letta.orm.llm_batch_items",
        "letta.jobs.types",
        "letta.jobs.helpers",
        "letta.schemas.llm_batch_job",
        "letta.schemas.providers.anthropic",
        "letta.schemas.providers.minimax",
        "letta.helpers.converters",
        "letta.services.llm_batch_manager",
        "letta.agents.letta_agent_batch",
        "letta.llm_api.llm_client_base",
        "letta.interfaces.anthropic_streaming_interface",
        "letta.interfaces.anthropic_parallel_tool_call_streaming_interface",
    ):
        importlib.import_module(mod)

    from anthropic.types.beta.messages import BetaMessageBatch, BetaMessageBatchIndividualResponse

    batch = BetaMessageBatch(**PINNED_BATCH_JSON)
    assert batch.id == "msgbatch_01ABC"
    BetaMessageBatchIndividualResponse(**{"custom_id": "c1", "result": {"type": "succeeded", "message": VALID_MESSAGE_RESPONSE}})


def test_stored_batch_response_round_trip_preserves_the_pinned_fixture():
    from anthropic.types.beta.messages import BetaMessageBatch

    from letta.helpers.converters import deserialize_create_batch_response, serialize_create_batch_response

    batch = BetaMessageBatch(**PINNED_BATCH_JSON)
    stored = serialize_create_batch_response(batch)
    assert stored["type"] == "anthropic"
    restored = deserialize_create_batch_response(stored)
    assert isinstance(restored, BetaMessageBatch)
    assert restored.id == PINNED_BATCH_JSON["id"]
    assert restored.processing_status == PINNED_BATCH_JSON["processing_status"]
    assert restored.request_counts.succeeded == 0
    assert restored.request_counts.processing == 2


# --- the recorded-stream replay through both interfaces ---


def _fake_stream_from_recorded(events):
    from anthropic._models import construct_type
    from anthropic.types.beta import BetaRawMessageStreamEvent

    # the union type cannot be instantiated directly under 2.x; the SDK's own
    # coercion helper builds the concrete event from the recorded JSON
    built = [construct_type(value=e, type_=BetaRawMessageStreamEvent) for e in events]
    stream = type('S', (), {})()
    stream.consumed = 0

    class _Stream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return None

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not built:
                raise StopAsyncIteration
            stream.consumed += 1
            return built.pop(0)

    stream._iter = _Stream()
    return stream


def test_recorded_stream_replays_through_both_interfaces():
    from letta.interfaces.anthropic_parallel_tool_call_streaming_interface import (
        SimpleAnthropicStreamingInterface as ParallelInterface,
    )
    from letta.interfaces.anthropic_streaming_interface import AnthropicStreamingInterface as AnthropicInternalStreamingInterface

    async def _run():
        ifaces = [
            # the main interface: text deltas only surface when inner
            # thoughts are in kwargs; with the flag off it pipes plain text
            # to null
            AnthropicInternalStreamingInterface(put_inner_thoughts_in_kwarg=True),
            ParallelInterface(),
        ]
        for iface in ifaces:
            # The assertion is that the new SDK's event objects replay
            # cleanly through each interface: every recorded event is
            # consumed and the stream completes without error.
            stream = _fake_stream_from_recorded(RECORDED_STREAM_EVENTS)

            async for _ in iface.process(stream._iter):
                pass
            name = type(iface).__name__
            assert stream.consumed == len(RECORDED_STREAM_EVENTS), (
                f"{name} consumed {stream.consumed} of {len(RECORDED_STREAM_EVENTS)} recorded events"
            )

    asyncio.run(_run())
