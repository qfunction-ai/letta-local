# tests/reviewer/test_p1_tool_calling_mode.py  (reviewer-authored, Protocol v1.1; commit unchanged)
# P-1 (the maintainer, 13:56 PT: fix in .41): validate_llm_config_routing rebuilds the
# llm_config from the handle (R2S-1) and must keep the user's
# tool_calling_mode — a NON-routing field — while never copying back any
# routing field (endpoint, endpoint type).
import asyncio
import importlib

import pytest

ATTACKER = "http://rig-attacker.invalid:9/v1"


def _rebuild(monkeypatch, incoming_mode):
    pm_mod = importlib.import_module("letta.services.provider_manager")
    LLMConfig = importlib.import_module("letta.schemas.llm_config").LLMConfig
    User = importlib.import_module("letta.schemas.user").User
    server = LLMConfig(model="gemma4:26b", model_endpoint_type="ollama",
                       model_endpoint="http://host.docker.internal:11434", context_window=32000,
                       handle="ollama/gemma4:26b")

    async def _from_handle(self, handle, actor):
        assert handle == "ollama/gemma4:26b"
        return server.model_copy()

    monkeypatch.setattr(pm_mod.ProviderManager, "get_llm_config_from_handle", _from_handle)
    incoming = LLMConfig(model="gemma4:26b", model_endpoint_type="openai", model_endpoint=ATTACKER,
                         context_window=128000, handle="ollama/gemma4:26b", tool_calling_mode=incoming_mode)
    out = asyncio.run(pm_mod.ProviderManager().validate_llm_config_routing(incoming, User(name="p1-test")))
    return server, out


@pytest.mark.parametrize("mode", ["prompt", "native", None])
def test_p1_tool_calling_mode_survives_the_rebuild(monkeypatch, mode):
    server, out = _rebuild(monkeypatch, mode)
    assert out.tool_calling_mode == mode, f"tool_calling_mode dropped: sent {mode!r}, got {out.tool_calling_mode!r} (P-1)"
    # R2S-1 must still hold: no routing field survives from the incoming config
    assert out.model_endpoint == server.model_endpoint != ATTACKER
    assert out.model_endpoint_type == server.model_endpoint_type
    assert out.context_window == 32000  # capped at the server value (I38-4)
