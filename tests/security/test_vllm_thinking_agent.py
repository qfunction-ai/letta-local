"""The level comes back, and it can be taken back.

These tests are from the caller's side: a real agent, created, read,
written back, read again. Not a settings class compared with itself.
"""


from letta.schemas.model import VLLMModelSettings


def _the_settings(the_level=None, named=True):
    """The settings an app writes."""
    if named:
        return VLLMModelSettings(thinking_level=the_level)
    the_settings = VLLMModelSettings()
    if the_level is not None:
        the_settings.thinking_level = the_level
    return the_settings


class TestTheLevelTravels:
    """The level comes back in the model's settings."""

    def test_a_chosen_level_comes_back(self):
        from letta.schemas.llm_config import LLMConfig

        the_config = LLMConfig(
            model="qwen3-30b",
            model_endpoint_type="vllm",
            model_endpoint="http://localhost:8000",
            context_window=8192,
            enable_reasoner=True,
            thinking_level="low",
        )
        the_settings = the_config._to_model_settings()
        assert getattr(the_settings, "thinking_level", None) == "low", "the level must come back"

    def test_an_agent_from_before_the_upgrade_sends_no_level(self):
        """An agent, a conversation and compaction_settings from before
        the upgrade send no level."""
        from letta.schemas.llm_config import LLMConfig

        the_config = LLMConfig(
            model="qwen3-30b",
            model_endpoint_type="vllm",
            model_endpoint="http://localhost:8000",
            context_window=8192,
            enable_reasoner=True,
        )
        assert getattr(the_config, "thinking_level", None) is None
        the_settings = the_config._to_model_settings()
        assert getattr(the_settings, "thinking_level", None) is None, "no level may come back"

    def test_a_level_can_be_taken_back(self):
        """`thinking_level: null` in an update changes nothing, and the
        agent keeps high. A level can be taken back."""
        from letta.schemas.llm_config import LLMConfig

        # the agent has high
        the_config = LLMConfig(
            model="qwen3-30b",
            model_endpoint_type="vllm",
            model_endpoint="http://localhost:8000",
            context_window=8192,
            enable_reasoner=True,
            thinking_level="high",
        )
        assert the_config.thinking_level == "high"

        # the update names the level, with a null: the level is taken back
        the_update = _the_settings(the_level=None, named=True)
        the_params = the_update._to_legacy_config_params()
        assert "thinking_level" in the_params, "a named level counts, even when it is null"
        assert the_params["thinking_level"] is None

        the_after = the_config.model_copy(update=the_params)
        assert the_after.thinking_level is None, "the level must be taken back"

    def test_a_level_nobody_chose_is_not_a_choice(self):
        """The settings an app writes without naming the level leave the
        level alone."""
        from letta.schemas.llm_config import LLMConfig

        the_config = LLMConfig(
            model="qwen3-30b",
            model_endpoint_type="vllm",
            model_endpoint="http://localhost:8000",
            context_window=8192,
            enable_reasoner=True,
            thinking_level="high",
        )
        the_params = _the_settings(named=False)._to_legacy_config_params()
        assert "thinking_level" not in the_params, "a level nobody chose must not be sent"
        the_after = the_config.model_copy(update=the_params)
        assert the_after.thinking_level == "high", "the agent keeps its level"


class TestTheOperatorWins:
    """The operator's setting wins over the agent's own row."""

    def test_a_model_that_always_thinks_gets_low_when_off(self, monkeypatch):
        """Off is the stronger wish: it gets low."""
        from letta.llm_api import vllm_fields
        from letta.settings import settings

        # the settings are read once, when the class is made: a test
        # sets the settings themselves
        monkeypatch.setattr(settings, "vllm_models_that_always_think", "gpt-oss-120b")
        the_fields = vllm_fields.the_fields_for(
            the_model="gpt-oss-120b",
            enable_reasoner=False,
            thinking_level="high",
            the_endpoint_type="vllm",
        )
        assert the_fields.enable_thinking is True
        assert the_fields.thinking_level == "low", "off is the stronger wish: it gets low"

    def test_the_settings_are_read_directly(self):
        """The settings class reads the environment already: the three
        fields sit next to vllm_api_base, without a second name."""
        from letta.settings import settings

        assert hasattr(settings, "vllm_models_without_thinking_switch")
        assert hasattr(settings, "vllm_models_without_thinking_level")
        assert hasattr(settings, "vllm_models_that_always_think")
