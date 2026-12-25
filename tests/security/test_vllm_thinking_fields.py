"""Which optional fields a vLLM request gets. What happens to them at the server is in test_openai_surface_live.py."""

import pytest

from letta.llm_api import vllm_fields
from letta.llm_api.tool_capability_probe import _apply_thinking_flags
from letta.schemas.llm_config import LLMConfig
from letta.settings import model_settings


def _the_config(thinks=True, the_level=None, the_model="a-model"):
    return LLMConfig(
        model=the_model,
        model_endpoint_type="vllm",
        model_endpoint="http://localhost:8000",
        context_window=8192,
        enable_reasoner=thinks,
        thinking_level=the_level,
    )


def _sent(the_config):
    the_fields = vllm_fields.the_fields_for(the_config)
    return (the_fields.get("chat_template_kwargs") or {}).get("enable_thinking"), the_fields.get("reasoning_effort")


@pytest.mark.parametrize(
    "the_setting, thinks, the_level, wanted",
    [
        (None, True, None, (True, None)),
        (None, False, None, (False, None)),
        (None, True, "medium", (True, "medium")),
        (None, False, "medium", (False, None)),
        ("vllm_models_without_thinking_switch", True, "high", (None, "high")),
        ("vllm_models_without_thinking_switch", False, "high", (None, None)),
        ("vllm_models_without_thinking_level", True, "high", (True, None)),
        # it can't stop, so off is the lowest level, also if a level is chosen
        ("vllm_models_that_always_think", False, None, (True, "low")),
        ("vllm_models_that_always_think", False, "high", (True, "low")),
        ("vllm_models_that_always_think", True, "high", (True, "high")),
        ("vllm_models_that_always_think", True, None, (True, None)),
    ],
)
def test_the_fields_of_a_request(monkeypatch, the_setting, thinks, the_level, wanted):
    if the_setting:
        monkeypatch.setattr(model_settings, the_setting, "another, a-model")
    assert _sent(_the_config(thinks, the_level)) == wanted
    # the check of the model gets the same ones
    the_payload = {}
    _apply_thinking_flags(_the_config(thinks, the_level), the_payload)
    assert the_payload == vllm_fields.the_fields_for(_the_config(thinks, the_level))
    # and a model that isn't listed gets what it always gets
    assert _sent(_the_config(thinks, the_level, "a-model-2")) == (thinks, the_level if thinks else None)


def test_the_old_field_is_never_sent_as_a_level():
    """Many agents have "high" there, and nobody chose it."""
    the_config = _the_config()
    the_config.reasoning_effort = "high"
    assert _sent(the_config) == (True, None)


def test_the_settings_come_from_the_environment(monkeypatch):
    from letta.settings import ModelSettings

    monkeypatch.setenv("VLLM_MODELS_THAT_ALWAYS_THINK", "gpt-oss-20b")
    assert ModelSettings().vllm_models_that_always_think == "gpt-oss-20b"


def test_a_refusal_counts_for_its_address_model_and_value_and_ends():
    the_time = [0]
    refusals = vllm_fields.Refusals(the_clock=lambda: the_time[0], the_size=2, the_seconds=600)
    the_config, another = _the_config(), _the_config(the_model="b-model")
    elsewhere = the_config.model_copy(update={"model_endpoint": "http://localhost:9000"})
    refusals.add(the_config, "reasoning_effort", "high")
    assert refusals.has(the_config, "reasoning_effort", "high")
    assert not refusals.has(the_config, "reasoning_effort", "low")
    assert not refusals.has(another, "reasoning_effort", "high") and not refusals.has(elsewhere, "reasoning_effort", "high")
    the_time[0] = 599
    assert refusals.has(the_config, "reasoning_effort", "high")
    the_time[0] = 600
    assert not refusals.has(the_config, "reasoning_effort", "high")
    # its size is fixed, and the oldest goes first
    for a_level in ("low", "medium", "high"):
        refusals.add(another, "reasoning_effort", a_level)
    assert [refusals.has(another, "reasoning_effort", a_level) for a_level in ("low", "medium", "high")] == [False, True, True]


def test_one_name_can_be_the_beginning_of_another():
    assert vllm_fields.the_refusal_is_about("unknown field 'reasoning_effort'", "reasoning_effort")
    assert not vllm_fields.the_refusal_is_about("unknown field 'reasoning_effort_2'", "reasoning_effort")
    assert not vllm_fields.the_refusal_is_about("unknown field 'reasoning'", "reasoning_effort")


def test_the_start_log_finds_a_typing_mistake(monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_models_that_always_think", "gpt-oss-20b, gpt-os-20b")
    (a_good_one, a_mistake) = vllm_fields.start_lines({"gpt-oss-20b"})
    assert "LISTS NO MODEL" in a_mistake and "gpt-os-20b" in a_mistake and "LISTS NO MODEL" not in a_good_one
    # the server wasn't there to ask
    assert not any("LISTS NO MODEL" in a_line for a_line in vllm_fields.start_lines(set()))
