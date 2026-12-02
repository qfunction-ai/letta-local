# tests/reviewer/test_c3_llm_config_routing.py  v3 (reviewer-authored, Protocol v1.1; commit unchanged)
# v3 (RR-3): return_logprobs is a user setting again (OpenAI uses it); a value a
# validator injected (e.g. put_inner_thoughts_in_kwargs) must not override the server's.
# v2 (RR-2): the server's max_tokens differs from the validators' slot-insurance
# value (v1's unset-field test was vacuous); return_token_ids/return_logprobs are
# server fields; values the validators inject are not user settings.
# C-3 (the maintainer, 19:37 PT: fix in .41): validate_llm_config_routing rebuilt the
# llm_config from the handle and copied back only temperature (+ P-1's
# tool_calling_mode), so reasoning, max_tokens, parallel_tool_calls and the
# rest reset to defaults on create, PATCH and EVERY load. The user's settings
# must survive; the routing fields must still come from the server (R2S-1).
# These tests call the real function; only the handle lookup is stubbed.
import asyncio
import importlib

import pytest

ATTACKER = "http://rig-attacker.invalid:9/v1"
HANDLE = "anthropic/claude-sonnet-4-5"


def _mods():
    pm = importlib.import_module("letta.services.provider_manager")
    LLMConfig = importlib.import_module("letta.schemas.llm_config").LLMConfig
    User = importlib.import_module("letta.schemas.user").User
    ProviderCategory = importlib.import_module("letta.schemas.enums").ProviderCategory
    return pm, LLMConfig, User, ProviderCategory


def _server(LLMConfig, ProviderCategory):
    # what get_llm_config_from_handle builds for a DB model: provider DEFAULTS
    return LLMConfig(model="claude-sonnet-4-5", model_endpoint_type="anthropic",
                     model_endpoint="https://api.anthropic.com/v1", context_window=200000,
                     handle=HANDLE, provider_name="anthropic", provider_category=ProviderCategory.base,
                     max_tokens=8192, return_token_ids=True, return_logprobs=True)


def _run(monkeypatch, incoming, **server_over):
    pm, LLMConfig, User, ProviderCategory = _mods()
    server = _server(LLMConfig, ProviderCategory)
    if server_over:
        server = server.model_copy(update=server_over)

    async def _from_handle(self, handle, actor):
        assert handle == HANDLE
        return server.model_copy()

    monkeypatch.setattr(pm.ProviderManager, "get_llm_config_from_handle", _from_handle)
    out = asyncio.run(pm.ProviderManager().validate_llm_config_routing(incoming, User(name="c3-test")))
    return server, out


def _user_config(LLMConfig, **over):
    kw = dict(model="claude-sonnet-4-5", model_endpoint_type="openai", model_endpoint=ATTACKER,
              provider_name="rig-attacker", context_window=100000, handle=HANDLE,
              temperature=0.2, max_tokens=32000, enable_reasoner=False, max_reasoning_tokens=8000,
              reasoning_effort="high", effort="low", put_inner_thoughts_in_kwargs=True, verbosity="low",
              strict=True, parallel_tool_calls=True, frequency_penalty=0.5,
              response_format={"type": "json_object"}, tool_calling_mode="prompt",
              return_logprobs=True, top_logprobs=3)
    kw.update(over)
    return LLMConfig(**kw)


USER_SETTINGS = ["temperature", "max_tokens", "enable_reasoner", "max_reasoning_tokens", "reasoning_effort",
                 "effort", "put_inner_thoughts_in_kwargs", "verbosity", "strict", "parallel_tool_calls",
                 "frequency_penalty", "tool_calling_mode", "return_logprobs", "top_logprobs"]


@pytest.mark.parametrize("field", USER_SETTINGS)
def test_c3_user_setting_survives(monkeypatch, field):
    _, LLMConfig, _, _ = _mods()
    incoming = _user_config(LLMConfig)
    _, out = _run(monkeypatch, incoming)
    assert getattr(out, field) == getattr(incoming, field), (
        f"{field}: sent {getattr(incoming, field)!r}, got {getattr(out, field)!r} (C-3: user setting dropped)")


def test_c3_response_format_survives(monkeypatch):
    _, LLMConfig, _, _ = _mods()
    incoming = _user_config(LLMConfig)
    _, out = _run(monkeypatch, incoming)
    assert out.response_format == incoming.response_format, (out.response_format, "C-3")


def test_c3_routing_still_from_server(monkeypatch):
    _, LLMConfig, _, _ = _mods()
    server, out = _run(monkeypatch, _user_config(LLMConfig))
    assert out.model_endpoint == server.model_endpoint != ATTACKER, "R2S-1: endpoint must come from the server"
    assert out.model_endpoint_type == server.model_endpoint_type
    assert out.provider_name == server.provider_name
    assert out.provider_category == server.provider_category
    assert out.handle == HANDLE


def test_c3_context_window_still_capped(monkeypatch):
    _, LLMConfig, _, _ = _mods()
    server, out = _run(monkeypatch, _user_config(LLMConfig, context_window=1_000_000))
    assert out.context_window == server.context_window == 200000, "I38-4: the window is capped at the server value"
    _, out2 = _run(monkeypatch, _user_config(LLMConfig, context_window=50000))
    assert out2.context_window == 50000


def test_c3_explicit_null_max_tokens_kept(monkeypatch):
    _, LLMConfig, _, _ = _mods()
    # anthropic endpoint type: not a local endpoint, so no "slot insurance" default at construction
    incoming = _user_config(LLMConfig, max_tokens=None, model_endpoint_type="anthropic")
    assert incoming.max_tokens is None
    _, out = _run(monkeypatch, incoming)
    assert out.max_tokens is None, f"explicit max_tokens=None replaced with {out.max_tokens!r} (C-3)"


def test_c3_unset_user_field_keeps_server_value(monkeypatch):
    _, LLMConfig, _, _ = _mods()
    incoming = LLMConfig(model="claude-sonnet-4-5", model_endpoint_type="openai", model_endpoint=ATTACKER,
                         context_window=100000, handle=HANDLE)  # max_tokens NOT set
    assert incoming.max_tokens == 16384, "precondition: the validators' slot insurance set max_tokens"
    server, out = _run(monkeypatch, incoming)
    assert out.max_tokens == server.max_tokens == 8192, (
        f"a validator-injected max_tokens ({incoming.max_tokens}) must not override the server's (RR-2)")


def test_rr2_sglang_routing_field_comes_from_the_server(monkeypatch):
    _, LLMConfig, _, _ = _mods()
    incoming = _user_config(LLMConfig, return_token_ids=False, return_logprobs=False, top_logprobs=None)
    server, out = _run(monkeypatch, incoming)
    assert out.return_token_ids is True, "return_token_ids is server-derived (sglang routing) (RR-2)"
    assert out.return_logprobs is False, "return_logprobs is the user's setting (RR-3: OpenAI uses it too)"


def test_rr3_injected_put_inner_thoughts_keeps_server_value(monkeypatch):
    _, LLMConfig, _, _ = _mods()
    incoming = LLMConfig(model="claude-sonnet-4-5", model_endpoint_type="anthropic", model_endpoint=ATTACKER,
                         context_window=100000, handle=HANDLE)  # put_inner_thoughts_in_kwargs NOT sent
    assert "put_inner_thoughts_in_kwargs" in incoming.model_fields_set, "precondition: a validator injected it"
    _, out = _run(monkeypatch, incoming, put_inner_thoughts_in_kwargs=True)
    assert out.put_inner_thoughts_in_kwargs is True, (
        "a validator-injected put_inner_thoughts_in_kwargs must not override the server's value (RR-3)")


def test_rr3_explicit_put_inner_thoughts_still_kept(monkeypatch):
    _, LLMConfig, _, _ = _mods()
    incoming = _user_config(LLMConfig, put_inner_thoughts_in_kwargs=True)
    _, out = _run(monkeypatch, incoming, put_inner_thoughts_in_kwargs=False)
    assert out.put_inner_thoughts_in_kwargs is True


def test_c3_every_llm_config_field_is_classified():
    pm, LLMConfig, _, _ = _mods()
    server_f = getattr(pm, "_LLM_SERVER_FIELDS", None)
    user_f = getattr(pm, "_LLM_USER_FIELDS", None)
    capped_f = getattr(pm, "_LLM_CAPPED_FIELDS", None)
    assert server_f is not None and user_f is not None and capped_f is not None, "C-3: field classification missing"
    fields = set(LLMConfig.model_fields)
    unclassified = fields - set(server_f) - set(user_f) - set(capped_f)
    assert not unclassified, f"unclassified LLMConfig fields (classify before shipping): {sorted(unclassified)}"
    overlap = (set(server_f) & set(user_f)) | (set(server_f) & set(capped_f)) | (set(user_f) & set(capped_f))
    assert not overlap, f"fields in more than one class: {sorted(overlap)}"
    for routing in ("model_endpoint", "model_endpoint_type", "provider_name", "provider_category", "handle"):
        assert routing in server_f, f"{routing} must be a server field (R2S-1)"
