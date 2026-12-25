"""The modes of tool calling and their defaults. The check itself: tests/security/test_tool_capability_check.py."""

import pytest

from letta.llm_api.tool_capability_probe import ToolCapabilityCache, resolve_tool_calling_mode
from letta.schemas.llm_config import LLMConfig, ModelConstraints


# -------------------------------------------------------
# Fixtures
# -------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_cache():
    """Reset the singleton cache before each test."""
    ToolCapabilityCache.reset()
    yield
    ToolCapabilityCache.reset()


def _make_config(
    model="test-model",
    endpoint_type="ollama",
    endpoint="http://localhost:11434/v1",
    tool_calling_mode="auto",
):
    """Create an LLMConfig with the given tool_calling_mode."""
    return LLMConfig(
        model=model,
        model_endpoint_type=endpoint_type,
        model_endpoint=endpoint,
        context_window=8192,
        handle=f"{endpoint_type}/{model}",
        constraints=ModelConstraints(
            tool_calling_mode=tool_calling_mode,
        ) if tool_calling_mode else None,
    )


# -------------------------------------------------------
# resolve_tool_calling_mode tests
# -------------------------------------------------------

class TestResolveToolCallingMode:

    def test_native_mode_passes_through(self):
        config = _make_config(tool_calling_mode="native")
        assert resolve_tool_calling_mode(config) == "native"

    def test_prompt_mode_passes_through(self):
        config = _make_config(tool_calling_mode="prompt")
        assert resolve_tool_calling_mode(config) == "prompt"


# -------------------------------------------------------
# apply_default_constraints integration
# -------------------------------------------------------

class TestAutoApplyConstraints:

    def test_ollama_gets_auto_mode(self):
        """Ollama provider should get tool_calling_mode='auto' by default."""
        config = LLMConfig(
            model="test-model",
            model_endpoint_type="ollama",
            model_endpoint="http://localhost:11434/v1",
            context_window=131072,
            handle="ollama/test-model",
        )
        # apply_default_constraints is a model_validator, so it runs on construction
        assert config.constraints is not None
        assert config.constraints.tool_calling_mode == "auto"

    def test_vllm_gets_auto_mode(self):
        """vLLM provider should get tool_calling_mode='auto' by default."""
        config = LLMConfig(
            model="test-model",
            model_endpoint_type="vllm",
            model_endpoint="http://localhost:8000/v1",
            context_window=131072,
            handle="vllm/test-model",
        )
        assert config.constraints is not None
        assert config.constraints.tool_calling_mode == "auto"

    def test_openai_stays_native(self):
        """OpenAI provider should NOT get auto-apply (no constraints)."""
        config = LLMConfig(
            model="gpt-4",
            model_endpoint_type="openai",
            model_endpoint="https://api.openai.com/v1",
            context_window=128000,
            handle="openai/gpt-4",
        )
        # OpenAI should not get auto-applied constraints
        assert config.constraints is None

    def test_small_context_gets_aggressive_constraints(self):
        """Very small context should still get degraded constraints."""
        config = LLMConfig(
            model="tiny-model",
            model_endpoint_type="openai",
            model_endpoint="https://api.openai.com/v1",
            context_window=4096,
            handle="openai/tiny-model",
        )
        assert config.constraints is not None
        assert config.constraints.force_external_summarizer is True
        assert config.constraints.json_repair_level == "aggressive"

    def test_explicit_constraints_not_overridden(self):
        """If constraints are already set, auto-apply should not override."""
        config = LLMConfig(
            model="test-model",
            model_endpoint_type="ollama",
            model_endpoint="http://localhost:11434/v1",
            context_window=131072,
            handle="ollama/test-model",
            constraints=ModelConstraints(
                tool_calling_mode="prompt",
            ),
        )
        assert config.constraints.tool_calling_mode == "prompt"


# -------------------------------------------------------
# resolved_tool_calling_mode field tests
# -------------------------------------------------------


class TestResolvedToolCallingMode:
    """Tests for the resolved_tool_calling_mode field on LLMConfig."""

    def test_field_defaults_to_none(self):
        config = _make_config()
        assert config.resolved_tool_calling_mode is None

    def test_field_is_excluded_from_serialization(self):
        """resolved_tool_calling_mode should not appear in dict/JSON export."""
        config = _make_config()
        config.resolved_tool_calling_mode = "prompt"
        d = config.model_dump()
        assert "resolved_tool_calling_mode" not in d

    def test_downstream_reads_resolved_field(self):
        """If resolved_tool_calling_mode is set, resolve returns it directly."""
        config = _make_config()
        config.resolved_tool_calling_mode = "prompt"

        # Should return "prompt" without calling probe at all
        result = resolve_tool_calling_mode(config)
        assert result == "prompt"
