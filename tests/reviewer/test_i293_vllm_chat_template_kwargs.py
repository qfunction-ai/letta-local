"""Interim-293: vLLM reads chat_template_kwargs, not chat_template_args.

For a vLLM config (identified by model_endpoint_type == "vllm", never by the handle
string), the built request body must carry
chat_template_kwargs.enable_thinking == llm_config.enable_reasoner — in BOTH directions
(Qwen3-style models think by default, so false must be sent too) — and must not carry
chat_template_args. An Ollama config's body is byte-for-byte what it is today.
"""

import json

import pytest

from letta.llm_api.openai_client import OpenAIClient
from letta.schemas.llm_config import LLMConfig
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
    extra = body["extra_body"]
    assert extra["chat_template_kwargs"]["enable_thinking"] is True
    assert "chat_template_args" not in json.dumps(body)


def test_vllm_enable_reasoner_false_still_sends_chat_template_kwargs():
    body = _build_body(_llm_config("vllm", False))
    extra = body["extra_body"]
    assert extra["chat_template_kwargs"]["enable_thinking"] is False
    assert "chat_template_args" not in json.dumps(body)


def test_ollama_body_unchanged():
    body = _build_body(_llm_config("ollama", True))
    assert body["extra_body"] == {"chat_template_args": {"enable_thinking": True}}
    assert "chat_template_kwargs" not in json.dumps(body)


def test_ollama_without_reasoner_unchanged():
    body = _build_body(_llm_config("ollama", False))
    assert "extra_body" not in body
    assert "chat_template_args" not in json.dumps(body)


# ---- probe payloads (tool_capability_probe, both call sites) ----

def _probe_payload(llm_config, source):
    import letta.llm_api.tool_capability_probe as probe

    payload = {}
    # build the payload the same way the probe does, through its helper
    if source == 225:
        probe._apply_thinking_flags(llm_config, payload)
    else:
        probe._apply_thinking_flags(llm_config, payload)
    return payload


def test_probe_vllm_true_sends_chat_template_kwargs():
    payload = _probe_payload(_llm_config("vllm", True), 225)
    assert payload["chat_template_kwargs"]["enable_thinking"] is True
    assert "chat_template_args" not in payload


def test_probe_vllm_false_still_sends_chat_template_kwargs():
    payload = _probe_payload(_llm_config("vllm", False), 225)
    assert payload["chat_template_kwargs"]["enable_thinking"] is False
    assert "chat_template_args" not in payload


def test_probe_ollama_unchanged():
    payload = _probe_payload(_llm_config("ollama", True), 225)
    assert payload == {"chat_template_args": {"enable_thinking": True}}  # max_tokens is added by the probe caller
    assert "chat_template_kwargs" not in payload
