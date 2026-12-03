"""Interim-293: vLLM reads chat_template_kwargs, not chat_template_args.

For a vLLM config (identified by model_endpoint_type == "vllm", never by the handle
string), the built request body must carry
chat_template_kwargs.enable_thinking == llm_config.enable_reasoner — in BOTH directions
(Qwen3-style models think by default, so false must be sent too) — and must not carry
chat_template_args. An Ollama config's body is byte-for-byte what it is today.
"""

import json
import pathlib

import pytest

from letta.llm_api.openai_client import OpenAIClient
from letta.schemas.llm_config import LLMConfig

ROOT = pathlib.Path(__file__).resolve().parents[2]
from letta.schemas.message import Message as PydanticMessage
from letta.schemas.letta_message_content import TextContent


def _llm_config(endpoint_type, enable_reasoner):
    return LLMConfig(
        model="qwen3-30b" if endpoint_type == "vllm" else "gemma4:26b",
        model_endpoint_type=endpoint_type,
        model_endpoint="http://localhost:8000" if endpoint_type == "vllm" else "http://localhost:11434",
        context_window=8192,
        enable_reasoner=enable_reasoner,
    )


def _build_body(llm_config):
    from letta.schemas.enums import AgentType

    client = OpenAIClient()
    return client.build_request_data(
        agent_type=AgentType.letta_v1_agent,
        messages=[PydanticMessage(role="user", content=[TextContent(text="ping")])],
        llm_config=llm_config,
    )


def test_vllm_enable_reasoner_true_sends_chat_template_kwargs():
    body = _build_body(_llm_config("vllm", True))
    extra = body.get("extra_body", {})
    assert extra.get("chat_template_kwargs", {}).get("enable_thinking") is True
    assert "chat_template_args" not in json.dumps(body)


def test_vllm_enable_reasoner_false_still_sends_chat_template_kwargs():
    body = _build_body(_llm_config("vllm", False))
    extra = body.get("extra_body", {})
    assert extra.get("chat_template_kwargs", {}).get("enable_thinking") is False
    assert "chat_template_args" not in json.dumps(body)


def test_ollama_body_unchanged():
    body = _build_body(_llm_config("ollama", True))
    assert body.get("extra_body") == {"chat_template_args": {"enable_thinking": True}}
    assert "chat_template_kwargs" not in json.dumps(body)


def test_ollama_without_reasoner_unchanged():
    body = _build_body(_llm_config("ollama", False))
    assert "extra_body" not in body
    assert "chat_template_args" not in json.dumps(body)


# ---- probe payloads: drive BOTH real probe methods with the HTTP call stubbed ----

class _CapturingResponse:
    status_code = 200
    text = '{"choices": [{"message": {"tool_calls": [{"id": "x", "type": "function", "function": {"name": "echo", "arguments": "{}"}}]}}]}'

    def json(self):
        return {"choices": [{"message": {"tool_calls": [{"id": "x", "type": "function", "function": {"name": "echo", "arguments": "{}"}}]}}]}


def _sync_probe_payload(monkeypatch, llm_config):
    """Run the SYNC generic probe with requests.post stubbed; return the JSON body sent."""
    import letta.llm_api.tool_capability_probe as probe

    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["body"] = json
        return _CapturingResponse()

    monkeypatch.setattr(probe.requests, "post", fake_post)
    cache = probe.ToolCapabilityCache()
    cache.reset()
    probe.ToolCapabilityCache.reset()
    probe.ToolCapabilityCache._instance = None
    probe.ToolCapabilityCache()._probe_generic_once(llm_config)
    return captured["body"]


def _async_probe_payload(monkeypatch, llm_config):
    """Run the ASYNC generic probe with httpx.AsyncClient.post stubbed; return the body."""
    import letta.llm_api.tool_capability_probe as probe

    captured = {}

    class _FakeAsyncClient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None, headers=None):
            captured["body"] = json
            return _CapturingResponse()

    monkeypatch.setattr(probe.httpx, "AsyncClient", _FakeAsyncClient)
    probe.ToolCapabilityCache.reset()
    probe.ToolCapabilityCache._instance = None
    import asyncio

    asyncio.run(probe.ToolCapabilityCache()._probe_generic_once_async(llm_config))
    return captured["body"]


def test_sync_probe_vllm_true_sends_chat_template_kwargs(monkeypatch):
    body = _sync_probe_payload(monkeypatch, _llm_config("vllm", True))
    assert body.get("chat_template_kwargs", {}).get("enable_thinking") is True
    assert "chat_template_args" not in body


def test_sync_probe_vllm_false_still_sends_chat_template_kwargs(monkeypatch):
    body = _sync_probe_payload(monkeypatch, _llm_config("vllm", False))
    assert body.get("chat_template_kwargs", {}).get("enable_thinking") is False
    assert "chat_template_args" not in body


def test_sync_probe_ollama_unchanged(monkeypatch):
    body = _sync_probe_payload(monkeypatch, _llm_config("ollama", True))
    assert body.get("chat_template_args") == {"enable_thinking": True}
    assert body.get("max_tokens") == 500
    assert "chat_template_kwargs" not in body


def test_async_probe_vllm_true_sends_chat_template_kwargs(monkeypatch):
    body = _async_probe_payload(monkeypatch, _llm_config("vllm", True))
    assert body.get("chat_template_kwargs", {}).get("enable_thinking") is True
    assert "chat_template_args" not in body


def test_async_probe_vllm_false_still_sends_chat_template_kwargs(monkeypatch):
    body = _async_probe_payload(monkeypatch, _llm_config("vllm", False))
    assert body.get("chat_template_kwargs", {}).get("enable_thinking") is False
    assert "chat_template_args" not in body


def test_async_probe_ollama_unchanged(monkeypatch):
    body = _async_probe_payload(monkeypatch, _llm_config("ollama", True))
    assert body.get("chat_template_args") == {"enable_thinking": True}
    assert body.get("max_tokens") == 500
    assert "chat_template_kwargs" not in body


# ---- Interim-311 (N-3): the reference stack + the isolation probe ----

def test_vllm_compose_uses_the_proxy_and_the_secret():
    """The reference compose sets VLLM_API_BASE (the proxy) and VLLM_API_KEY from the
    vllm_proxy_key secret; the BYOK-workaround comment is gone."""
    p = ROOT / "scripts/vllm-reference/docker-compose.vllm.yml"
    t = p.read_text()
    assert "VLLM_API_BASE=http://vllm-proxy:8000/v1" in t
    assert "VLLM_API_KEY=${VLLM_PROXY_KEY:" in t
    assert "Do NOT set VLLM_API_BASE" not in t
    assert "Register vLLM as" not in t


def test_check_vllm_isolation_uses_the_in_sandbox_probe():
    """check_vllm_isolation.sh's N-3 probe goes through the agent tool path (the
    tool-run API), not compose exec, and is documented GPU-session-only."""
    p = ROOT / "scripts/vllm-reference/check_vllm_isolation.sh"
    t = p.read_text()
    assert "v1/tools" in t and "run" in t  # the tool-run API, not compose exec
    assert "never CI" in t or "not CI" in t.lower() or "GPU-session" in t
