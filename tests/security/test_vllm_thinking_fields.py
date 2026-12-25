"""The thinking switch and the level reach vLLM.

The optional fields of a vLLM request - the switch
(`chat_template_kwargs.enable_thinking`) and the level
(`reasoning_effort`) - are built by ONE function, and the operator's
settings decide what goes in them.

These tests are from the caller's side: the real request that goes
out, and the server that refuses a field.
"""

import json

import pytest

from letta.llm_api import vllm_fields
from letta.llm_api.openai_client import OpenAIClient
from letta.schemas.enums import AgentType
from letta.schemas.letta_message_content import TextContent
from letta.schemas.llm_config import LLMConfig
from letta.schemas.message import Message as PydanticMessage


def _llm_config(the_model="qwen3-30b", enable_reasoner=True, thinking_level=None, endpoint_type="vllm"):
    return LLMConfig(
        model=the_model,
        model_endpoint_type=endpoint_type,
        model_endpoint="http://localhost:8000",
        context_window=8192,
        enable_reasoner=enable_reasoner,
        thinking_level=thinking_level,
    )


def _the_body(the_config):
    the_client = OpenAIClient()
    return the_client.build_request_data(
        agent_type=AgentType.letta_v1_agent,
        messages=[PydanticMessage(role="user", content=[TextContent(text="ping")])],
        llm_config=the_config,
    )


class TestTheFields:
    """One function builds the optional fields."""

    def test_the_switch_is_sent(self):
        the_extra = _the_body(_llm_config(enable_reasoner=True)).get("extra_body", {})
        assert the_extra.get("chat_template_kwargs") == {"enable_thinking": True}

    def test_the_switch_off_is_sent(self):
        """Qwen3-style models think by default, so false is sent too."""
        the_extra = _the_body(_llm_config(enable_reasoner=False)).get("extra_body", {})
        assert the_extra.get("chat_template_kwargs") == {"enable_thinking": False}

    def test_no_level_means_no_level(self):
        """The level is empty by default: the default 'high' that
        nobody chose is not a choice."""
        the_extra = _the_body(_llm_config()).get("extra_body", {})
        assert "reasoning_effort" not in the_extra

    def test_the_chosen_level_is_in_the_request(self):
        the_extra = _the_body(_llm_config(thinking_level="low")).get("extra_body", {})
        assert the_extra.get("reasoning_effort") == "low"

    def test_a_switch_off_sends_no_level(self):
        """The model does not think, so a level would say otherwise."""
        the_extra = _the_body(_llm_config(enable_reasoner=False, thinking_level="high")).get("extra_body", {})
        assert "reasoning_effort" not in the_extra
        assert the_extra.get("chat_template_kwargs") == {"enable_thinking": False}

    def test_an_ollama_body_is_unchanged(self):
        the_extra = _the_body(_llm_config(endpoint_type="ollama")).get("extra_body", {})
        assert the_extra == {"chat_template_args": {"enable_thinking": True}}

    def test_only_the_three_levels(self):
        for the_level in vllm_fields.THE_LEVELS:
            the_extra = _the_body(_llm_config(thinking_level=the_level)).get("extra_body", {})
            assert the_extra.get("reasoning_effort") == the_level


class TestTheOperator:
    """The operator decides, and an agent's own row cannot overrule."""

    def test_the_operator_switches_a_model_off(self, monkeypatch):
        from letta.settings import settings

        # the settings are read once, when the class is made: a test
        # sets the settings themselves
        monkeypatch.setattr(settings, "vllm_models_without_thinking_switch", "qwen3-30b")
        the_extra = _the_body(_llm_config(enable_reasoner=True)).get("extra_body", {})
        assert "chat_template_kwargs" not in the_extra

    def test_the_operator_leaves_another_model_alone(self, monkeypatch):
        from letta.settings import settings

        monkeypatch.setattr(settings, "vllm_models_without_thinking_switch", "qwen3-30b")
        the_extra = _the_body(_llm_config(the_model="gemma-4", enable_reasoner=True)).get("extra_body", {})
        assert the_extra.get("chat_template_kwargs") == {"enable_thinking": True}

    def test_the_operator_leaves_the_level_off(self, monkeypatch):
        from letta.settings import settings

        monkeypatch.setattr(settings, "vllm_models_without_thinking_level", "qwen3-30b")
        the_extra = _the_body(_llm_config(thinking_level="high")).get("extra_body", {})
        assert "reasoning_effort" not in the_extra

    def test_a_model_that_always_thinks_cannot_stop(self, monkeypatch):
        """For a model that cannot stop thinking, off becomes low."""
        from letta.settings import settings

        monkeypatch.setattr(settings, "vllm_models_that_always_think", "gpt-oss-120b")
        the_extra = _the_body(_llm_config(the_model="gpt-oss-120b", enable_reasoner=False)).get("extra_body", {})
        assert the_extra.get("chat_template_kwargs") == {"enable_thinking": True}
        assert the_extra.get("reasoning_effort") == "low"

    def test_the_list_is_empty_by_default(self):
        assert vllm_fields.the_setting(vllm_fields.SETTING_WITHOUT_THINKING_SWITCH) == []


class TestWhichRefusalIsAboutAField:
    """One function, with a table of real texts."""

    @pytest.mark.parametrize(
        "the_text, the_field, the_answer",
        [
            ("chat_template is not supported for Mistral tokenizers", "chat_template_kwargs", True),
            ("Unknown field reasoning_effort", "reasoning_effort", True),
            # `reasoning` is the beginning of `reasoning_effort`: a 400
            # about the one is not about the other
            ("Unknown field reasoning_effort", "reasoning", False),
            ("Unknown field reasoning", "reasoning", True),
            ("Unknown field reasoning", "reasoning_effort", False),
            ("the model is too long", "chat_template_kwargs", False),
            ("", "chat_template_kwargs", False),
        ],
    )
    def test_the_names_are_whole_words(self, the_text, the_field, the_answer):
        assert vllm_fields.the_refusal_is_about(the_text, the_field) is the_answer


class TestTheMemory:
    """A small memory with a clock that a test can set."""

    def test_a_refusal_is_remembered(self):
        the_memory = vllm_fields.TheMemory(the_clock=lambda: 1000.0)
        assert the_memory.was_refused("http://a", "m", "chat_template_kwargs", True) is False
        the_memory.remember("http://a", "m", "chat_template_kwargs", True)
        assert the_memory.was_refused("http://a", "m", "chat_template_kwargs", True) is True

    def test_it_is_for_that_address_and_that_model(self):
        the_memory = vllm_fields.TheMemory(the_clock=lambda: 1000.0)
        the_memory.remember("http://a", "m", "chat_template_kwargs", True)
        assert the_memory.was_refused("http://b", "m", "chat_template_kwargs", True) is False
        assert the_memory.was_refused("http://a", "other", "chat_template_kwargs", True) is False

    def test_it_is_for_that_value(self):
        the_memory = vllm_fields.TheMemory(the_clock=lambda: 1000.0)
        the_memory.remember("http://a", "m", "reasoning_effort", "low")
        assert the_memory.was_refused("http://a", "m", "reasoning_effort", "high") is False

    def test_it_is_forgotten_after_its_time(self):
        the_clock = [1000.0]
        the_memory = vllm_fields.TheMemory(the_clock=lambda: the_clock[0], the_lives=600)
        the_memory.remember("http://a", "m", "chat_template_kwargs", True)
        the_clock[0] = 1000.0 + 601
        assert the_memory.was_refused("http://a", "m", "chat_template_kwargs", True) is False

    def test_its_size_is_fixed(self):
        the_memory = vllm_fields.TheMemory(the_clock=lambda: 1000.0, the_size=4)
        for a_number in range(10):
            the_memory.remember("http://a", f"m{a_number}", "chat_template_kwargs", True)
        assert the_memory.the_size() <= 4

    def test_it_keeps_no_key_and_no_text(self):
        the_memory = vllm_fields.TheMemory(the_clock=lambda: 1000.0)
        the_memory.remember("http://a", "m", "chat_template_kwargs", True)
        the_stored = json.dumps([str(a_key) for a_key in the_memory._refusals])
        assert "sk-" not in the_stored
        assert "password" not in the_stored
