import re
from typing import TYPE_CHECKING, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from letta.errors import LettaInvalidArgumentError
from letta.log import get_logger
from letta.model_aliases import get_deprecated_google_handle_replacement, get_deprecated_google_model_replacement
from letta.schemas.enums import AgentType, ProviderCategory
from letta.schemas.response_format import ResponseFormatUnion

if TYPE_CHECKING:
    from letta.schemas.model import ModelSettings

logger = get_logger(__name__)


class ModelConstraints(BaseModel):
    """Declares what a model CANNOT do, enabling graceful degradation.

    Set this on LLMConfig for models with known limitations — small local
    models, quantized models, 1-bit models, etc. The agent loop and
    supporting systems check these constraints to avoid requesting
    capabilities the model doesn't have.
    """

    # Tool calling
    tool_calling_mode: Literal["native", "prompt", "auto"] = Field(
        "auto",
        description="Tool calling mode. 'native' uses OpenAI-style tool calling, "
        "'prompt' embeds tools in the system prompt and parses JSON from output, "
        "'auto' detects based on model capabilities.",
    )
    tool_call_retry_count: int = Field(
        0,
        description="No effect since 0.16.46. A model is told about a call that can't be read at most twice in a turn.",
    )

    # Output format
    disable_structured_output: bool = Field(
        False,
        description="Disable structured output (json_schema response_format, strict mode). "
        "Use for models with degraded JSON generation capabilities.",
    )
    disable_streaming: bool = Field(
        False,
        description="Force non-streaming mode for models that don't support SSE streaming.",
    )

    # Context
    min_context_window: int = Field(
        4096,
        description="Minimum viable context window. Agent creation fails below this.",
    )
    force_external_summarizer: bool = Field(
        False,
        description="Don't use the agent's own model for summarization. "
        "Force the external summarizer model instead.",
    )

    # JSON robustness
    json_repair_level: Literal["none", "basic", "aggressive"] = Field(
        "basic",
        description="No effect since 0.16.46. The arguments of a tool call are never repaired.",
    )

    # Tool schema complexity
    max_tools: Optional[int] = Field(
        None,
        description="Maximum number of tools to send to the model. When exceeded, "
        "non-essential tools are dropped (base tools first, then memory tools). "
        "None = unlimited.",
    )
    simplify_tool_schemas: bool = Field(
        False,
        description="Strip optional parameters, replace enums with string+description, "
        "and truncate descriptions to reduce schema complexity for small models.",
    )

    def relax_constraints_after_probe(self, resolved_tool_calling_mode: str) -> None:
        """Relax format-level defaults after probe confirms model capability.

        Called by the agent loop after resolve_tool_calling_mode_async().
        When a model supports native tool calling, the defensive format
        constraints auto-applied by apply_default_constraints are unnecessary
        overhead.

        simplify_tool_schemas and max_tools are NOT relaxed because the probe
        tests with 1 trivial tool and cannot predict whether the model handles
        the real tool set. The simplifier is idempotent (no-op on simple
        schemas) and max_tools is a no-op when under the limit, so keeping them
        active is cheap insurance.

        If the probe resolves to "prompt", constraints stay as-is — the model
        needs the aggressive repair pipeline.
        """
        if resolved_tool_calling_mode != "native":
            return

        # Native tool calling — no need for repair retries
        if self.tool_call_retry_count > 0:
            self.tool_call_retry_count = 0
        # Model can handle structured output natively
        if self.disable_structured_output:
            self.disable_structured_output = False
        # Native tool calling means basic JSON repair is sufficient
        if self.json_repair_level == "aggressive":
            self.json_repair_level = "basic"


class LLMConfig(BaseModel):
    """Configuration for Language Model (LLM) connection and generation parameters.

    .. deprecated::
        LLMConfig is deprecated and should not be used as an input or return type in API calls.
        Use the schemas in letta.schemas.model (ModelSettings, OpenAIModelSettings, etc.) instead.
        For conversion, use the _to_model() method or Model._from_llm_config() method.
    """

    model: str = Field(..., description="LLM model name. ")
    display_name: Optional[str] = Field(None, description="A human-friendly display name for the model.")

    model_endpoint_type: Literal[
        "openai",
        "anthropic",
        "google_ai",
        "google_vertex",
        "azure",
        "groq",
        "ollama",
        "webui",
        "webui-legacy",
        "lmstudio",
        "lmstudio-legacy",
        "lmstudio-chatcompletions",
        "llamacpp",
        "koboldcpp",
        "vllm",
        "hugging-face",
        "minimax",
        "mistral",
        "together",  # completions endpoint
        "bedrock",
        "deepseek",
        "xai",
        "zai",
        "zai_coding",
        "baseten",
        "fireworks",
        "openrouter",
        "chatgpt_oauth",
        "localai",
        "llamafile",
        "mlx",
        "openai_compatible",
        "bitnet",
    ] = Field(..., description="The endpoint type for the model.")
    model_endpoint: Optional[str] = Field(None, description="The endpoint for the model.")
    provider_name: Optional[str] = Field(None, description="The provider name for the model.")
    provider_category: Optional[ProviderCategory] = Field(None, description="The provider category for the model.")
    model_wrapper: Optional[str] = Field(None, description="The wrapper for the model.")
    context_window: int = Field(..., description="The context window size for the model.")
    put_inner_thoughts_in_kwargs: Optional[bool] = Field(
        False,
        description="Puts 'inner_thoughts' as a kwarg in the function call if this is set to True. This helps with function calling performance and also the generation of inner thoughts.",
    )
    handle: Optional[str] = Field(None, description="The handle for this config, in the format provider/model-name.")
    temperature: float = Field(
        1.0,
        description="The temperature to use when generating text with the model. A higher temperature will result in more random text.",
    )
    max_tokens: Optional[int] = Field(
        None,
        description=(
            "The maximum number of tokens to generate. If not set, the model will use its default value. "
            "NOTE: this doubles as wedged-generation protection — a capped generation COMPLETES "
            "(finish_reason=length), re-engaging every existing bound (budgets, max_steps, loop "
            "detection). An uncapped degenerate generation never completes its call, so no "
            "post-completion bound can act. On local servers the cap reaches the wire via the LEGACY "
            "max_tokens param (v0.16.36 — max_completion_tokens was silently ignored by Ollama 0.40.4, "
            "live-verified; OpenAI rejects both-params-set, hence the local-only branch). The budget is "
            "JOINT on Ollama (reasoning+content share it). Recommended for small local models: 8192-16384 "
            "(healthy 4B deliberation measured at 160-425 completion tokens — 40-100x headroom); local "
            "providers default to 16384 via slot insurance when unset."
        ),
    )
    enable_reasoner: bool = Field(
        True, description="Whether or not the model should use extended thinking if it is a 'reasoning' style model"
    )
    reasoning_effort: Optional[Literal["none", "minimal", "low", "medium", "high", "xhigh"]] = Field(
        None,
        description="The reasoning effort to use when generating text reasoning models",
    )
    max_reasoning_tokens: int = Field(
        0,
        description="Configurable thinking budget for extended thinking. Used for enable_reasoner and also for Google Vertex models like Gemini 2.5 Flash. Minimum value is 1024 when used with enable_reasoner.",
    )
    thinking_level: Optional[Literal["low", "medium", "high"]] = Field(
        None,
        description=(
            "How much thinking vLLM is asked for: low, medium or high. "
            "Empty means that nothing is sent - the level is a choice, and the "
            "default 'high' that nobody chose is not a choice. "
            "The switch stays enable_reasoner: 'none' is off, everything else is on."
        ),
    )
    effort: Optional[Literal["low", "medium", "high", "max"]] = Field(
        None,
        description="The effort level for Anthropic models that support it (Opus 4.5, Opus 4.6). Controls token spending and thinking behavior. Not setting this gives similar performance to 'high'.",
    )
    frequency_penalty: Optional[float] = Field(
        None,  # Can also deafult to 0.0?
        description="Positive values penalize new tokens based on their existing frequency in the text so far, decreasing the model's likelihood to repeat the same line verbatim. From OpenAI: Number between -2.0 and 2.0.",
    )
    compatibility_type: Optional[Literal["gguf", "mlx"]] = Field(None, description="The framework compatibility type for the model.")
    constraints: Optional[ModelConstraints] = Field(
        None,
        description="Model capability constraints for graceful degradation. "
        "Set for models with known limitations (e.g., 1-bit models, small local models).",
    )
    tool_calling_mode: Optional[Literal["native", "prompt"]] = Field(
        None,
        description="Override tool calling mode. If set, overrides auto-detection. "
        "Use 'prompt' for models unreliable at native tool calling "
        "(e.g., reasoning models on Ollama).",
    )
    # Runtime-only field: set by the agent loop after probing tool calling capability.
    # Not persisted to the database. If None, resolve_tool_calling_mode() must be called.
    resolved_tool_calling_mode: Optional[str] = Field(
        None,
        description="Resolved tool_calling_mode ('native' or 'prompt'). "
        "Set by the agent loop after probing. Ephemeral — not persisted.",
        exclude=True,  # Don't include in serialization
    )
    valid_tool_names: Optional[set[str]] = Field(
        None,
        description="Runtime-only: set of valid tool names for the current agent. "
        "Used by prompt-based tool calling fallback to check if send_message "
        "is available. Not persisted to DB.",
        exclude=True,  # Don't include in serialization
    )
    verbosity: Optional[Literal["low", "medium", "high"]] = Field(
        None,
        description="Soft control for how verbose model output should be, used for GPT-5 models.",
    )
    tier: Optional[str] = Field(None, description="The cost tier for the model (cloud only).")

    # FIXME hack to silence pydantic protected namespace warning
    model_config = ConfigDict(protected_namespaces=())
    parallel_tool_calls: Optional[bool] = Field(
        False,
        description="Deprecated: Use model_settings to configure parallel tool calls instead. If set to True, enables parallel tool calling. Defaults to False.",
        deprecated=True,
    )
    response_format: Optional[ResponseFormatUnion] = Field(
        None,
        description="The response format for the model's output. Supports text, json_object, and json_schema (structured outputs). Can be set via model_settings.",
    )
    strict: bool = Field(
        False,
        description="Enable strict mode for tool calling. When true, tool schemas include strict: true and additionalProperties: false, guaranteeing tool outputs match JSON schemas.",
    )
    return_logprobs: bool = Field(
        False,
        description="Whether to return log probabilities of the output tokens. Useful for RL training.",
    )
    top_logprobs: Optional[int] = Field(
        None,
        description="Number of most likely tokens to return at each position (0-20). Requires return_logprobs=True.",
    )
    return_token_ids: bool = Field(
        False,
        description="Whether to return token IDs for all LLM generations via SGLang native endpoint. "
        "Required for multi-turn RL training with loss masking. Only works with SGLang provider.",
    )
    tool_call_parser: Optional[str] = Field(
        None,
        description="SGLang tool call parser name (e.g. 'glm47', 'qwen25', 'hermes'). "
        "Used by the SGLang native adapter to parse tool calls from raw model output.",
    )

    @model_validator(mode="before")
    @classmethod
    def redirect_deprecated_google_models(cls, values):
        model = values.get("model")
        model_endpoint_type = values.get("model_endpoint_type")
        redirected_model = get_deprecated_google_model_replacement(model_endpoint_type=model_endpoint_type, model=model)

        if redirected_model != model:
            logger.warning(
                "Model '%s' has been discontinued by Google; automatically using '%s' instead.",
                model,
                redirected_model,
            )
            values["model"] = redirected_model

            handle = values.get("handle")
            redirected_handle = get_deprecated_google_handle_replacement(handle)
            if redirected_handle != handle:
                values["handle"] = redirected_handle

        return values

    @model_validator(mode="before")
    @classmethod
    def set_model_specific_defaults(cls, values):
        """
        Set model-specific default values for fields like max_tokens, context_window, etc.
        This ensures the same defaults from default_config are applied automatically.
        """
        model = values.get("model")
        if model is None:
            return values

        # Set max_tokens defaults based on model (only if not explicitly provided)
        if "max_tokens" not in values:
            if re.match(r"^gpt-5\.[23]", model) and "-chat" not in model:
                values["max_tokens"] = 128000
            elif model.startswith("gpt-5"):
                values["max_tokens"] = 16384
            elif model == "gpt-4.1":
                values["max_tokens"] = 8192

        # Set context_window defaults if not provided
        if values.get("context_window") is None:
            if model.startswith("gpt-5"):  # Covers both gpt-5 and gpt-5.1
                values["context_window"] = 272000
            elif model == "gpt-4.1":
                values["context_window"] = 256000
            elif model == "gpt-4o" or model == "gpt-4o-mini":
                values["context_window"] = 128000
            elif model == "gpt-4":
                values["context_window"] = 8192

        # Set verbosity defaults for GPT-5 models
        if model.startswith("gpt-5") and values.get("verbosity") is None:
            values["verbosity"] = "medium"

        return values

    @model_validator(mode="before")
    @classmethod
    def set_default_enable_reasoner(cls, values):
        # NOTE: this is really only applicable for models that can toggle reasoning on-and-off, like 3.7
        # We can also use this field to identify if a model is a "reasoning" model (o1/o3, etc.) if we want
        # if any(openai_reasoner_model in values.get("model", "") for openai_reasoner_model in ["o3-mini", "o1"]):
        #     values["enable_reasoner"] = True
        #     values["put_inner_thoughts_in_kwargs"] = False
        return values

    @property
    def is_local_inference_endpoint(self) -> bool:
        """v0.16.36: True when this endpoint is a local inference server.

        THE one definition (consumed by apply_default_constraints AND the
        openai_client request builder — the v0.16.20 copy-divergence lesson;
        source-guard-pinned). Shape matches the original v0.16.20 detection:
        local provider types, or openai-type pointing at a non-api.openai.com
        endpoint (Ollama /v1, vLLM, LM Studio proxies).
        """
        endpoint_type = (self.model_endpoint_type or "").lower()
        endpoint = self.model_endpoint or ""
        local_provider_types = {"ollama", "vllm", "localai", "llamacpp", "llamafile", "mlx", "openai_compatible", "bitnet"}
        if endpoint_type in local_provider_types:
            return True
        return endpoint_type == "openai" and endpoint != "" and "api.openai.com" not in endpoint

    @model_validator(mode="after")
    def apply_default_constraints(self):
        """Auto-apply ModelConstraints for models with known limitations.

        Small-context models and local inference providers get sensible defaults
        for degraded operation: forced external summarizer, disabled structured
        output, tool-call retries, and aggressive JSON repair. This prevents the
        agent loop from breaking on models that can't handle the full capability set.
        """
        if self.constraints is not None:
            return self

        # v0.16.36: detection via the shared helper (one definition, two consumers)
        if self.is_local_inference_endpoint:
            reason = "local inference endpoint"
            logger.info(
                f"Auto-applying tool calling constraints for {self.model} "
                f"({reason})"
            )
            # v0.16.36 slot insurance: local single-slot servers (Ollama -np 1
            # default) have bounded abandoned-generation spin ONLY if the token
            # cap actually reaches the server (made real this release: legacy
            # max_tokens — see openai_client; max_completion_tokens was silently
            # ignored by Ollama 0.40.4, live A/B verified). Also the ONLY current
            # bound on the paragraph-cycling deliberation class (LLM07 addendum:
            # the v0.16.35 watchdog's token-run signature cannot see varied-token
            # cycling; the cap terminates it deterministically at the limit).
            # Joint budget (gate 1b: reasoning+content share it); healthy 4B runs
            # measured 160-425 completion tokens — 16k is 40-100x headroom.
            # Explicit config always wins (the constraints pattern).
            if self.max_tokens is None:
                self.max_tokens = 16384
                logger.info(
                    f"Slot insurance: defaulting max_tokens=16384 for local "
                    f"provider {self.model} (bounds abandoned-generation spin and "
                    f"cycling-class deliberation)"
                )
            self.constraints = ModelConstraints(
                tool_calling_mode="auto",
                disable_structured_output=True,
                tool_call_retry_count=3,
                json_repair_level="aggressive",
                max_tools=15,
                simplify_tool_schemas=True,
            )
            return self

        context_window = self.context_window
        if context_window < 8192:
            logger.info(
                f"Auto-applying degraded model constraints for {self.model} "
                f"(context_window={context_window})"
            )
            self.constraints = ModelConstraints(
                force_external_summarizer=True,
                disable_structured_output=True,
                tool_call_retry_count=2,
                json_repair_level="aggressive",
            )

        return self

    @model_validator(mode="before")
    @classmethod
    def set_default_put_inner_thoughts(cls, values):
        """
        Dynamically set the default for put_inner_thoughts_in_kwargs based on the model field,
        falling back to True if no specific rule is defined.
        """
        model = values.get("model")

        if model is None:
            return values

        # Default put_inner_thoughts_in_kwargs to False for all models
        # Reasoning models (o1, o3, o4, claude-sonnet-4, etc.) will have this set to False below
        # Non-reasoner models should also default to False to avoid unwanted reasoning token generation
        if values.get("put_inner_thoughts_in_kwargs") is None:
            values["put_inner_thoughts_in_kwargs"] = False

        # For the o1/o3 series from OpenAI, set to False by default
        # We can set this flag to `true` if desired, which will enable "double-think"
        from letta.llm_api.openai_client import is_openai_reasoning_model

        if is_openai_reasoning_model(model):
            values["put_inner_thoughts_in_kwargs"] = False

        if values.get("model_endpoint_type") in ("anthropic", "bedrock") and (
            model.startswith("claude-3-7-sonnet")
            or model.startswith("claude-sonnet-4")
            or model.startswith("claude-opus-4")
            or model.startswith("claude-haiku-4-5")
            or model.startswith("claude-opus-4-5")
            or model.startswith("claude-opus-4-6")
        ):
            values["put_inner_thoughts_in_kwargs"] = False

        return values

    @model_validator(mode="before")
    @classmethod
    def validate_codex_reasoning_effort(cls, values):
        """
        Validate that gpt-5-codex models do not use 'minimal' reasoning effort.
        Codex models require at least 'low' reasoning effort.
        """
        from letta.llm_api.openai_client import does_not_support_minimal_reasoning

        model = values.get("model")
        reasoning_effort = values.get("reasoning_effort")

        if model and does_not_support_minimal_reasoning(model) and reasoning_effort == "minimal":
            raise LettaInvalidArgumentError(
                f"Model '{model}' does not support 'minimal' reasoning effort. Please use 'low', 'medium', or 'high' instead."
            )
        return values

    @classmethod
    def default_config(cls, model_name: str):
        """
        Convenience function to generate a default `LLMConfig` from a model name. Only some models are supported in this function.

        Args:
            model_name (str): The name of the model (gpt-4, gpt-4o-mini, letta).
        """
        if model_name == "gpt-4":
            return cls(
                model="gpt-4",
                model_endpoint_type="openai",
                model_endpoint="https://api.openai.com/v1",
                model_wrapper=None,
                context_window=8192,
                put_inner_thoughts_in_kwargs=True,
            )
        elif model_name == "gpt-4o-mini":
            return cls(
                model="gpt-4o-mini",
                model_endpoint_type="openai",
                model_endpoint="https://api.openai.com/v1",
                model_wrapper=None,
                context_window=128000,
            )
        elif model_name == "gpt-4o":
            return cls(
                model="gpt-4o",
                model_endpoint_type="openai",
                model_endpoint="https://api.openai.com/v1",
                model_wrapper=None,
                context_window=128000,
            )
        elif model_name == "gpt-4.1":
            return cls(
                model="gpt-4.1",
                model_endpoint_type="openai",
                model_endpoint="https://api.openai.com/v1",
                model_wrapper=None,
                context_window=256000,
                max_tokens=8192,
            )
        elif model_name == "gpt-5":
            return cls(
                model="gpt-5",
                model_endpoint_type="openai",
                model_endpoint="https://api.openai.com/v1",
                model_wrapper=None,
                context_window=272000,
                reasoning_effort="minimal",
                verbosity="medium",
                max_tokens=16384,
            )
        elif model_name == "gpt-5.1":
            return cls(
                model="gpt-5.1",
                model_endpoint_type="openai",
                model_endpoint="https://api.openai.com/v1",
                model_wrapper=None,
                context_window=272000,  # Same as GPT-5
                reasoning_effort="none",  # Default to "none" for GPT-5.1
                verbosity="medium",
                max_tokens=16384,
            )
        elif model_name == "gpt-5.2":
            return cls(
                model="gpt-5.2",
                model_endpoint_type="openai",
                model_endpoint="https://api.openai.com/v1",
                model_wrapper=None,
                context_window=272000,
                reasoning_effort="none",  # Default to "none" for GPT-5.2
                verbosity="medium",
                max_tokens=128000,
            )
        else:
            raise ValueError(f"Model {model_name} not supported.")

    def pretty_print(self) -> str:
        return (
            f"{self.model}"
            + (f" [type={self.model_endpoint_type}]" if self.model_endpoint_type else "")
            + (f" [ip={self.model_endpoint}]" if self.model_endpoint else "")
        )

    def _to_model_settings(self) -> "ModelSettings":
        """
        Convert LLMConfig back into a Model schema (OpenAIModelSettings, AnthropicModelSettings, etc.).
        This is the inverse of the _to_legacy_config_params() methods in model.py.
        """
        from letta.schemas.model import (
            AnthropicModelSettings,
            AnthropicThinking,
            AzureModelSettings,
            BedrockModelSettings,
            ChatGPTOAuthModelSettings,
            ChatGPTOAuthReasoning,
            DeepseekModelSettings,
            GeminiThinkingConfig,
            GoogleAIModelSettings,
            GoogleVertexModelSettings,
            GroqModelSettings,
            ModelSettings,
            OllamaModelSettings,
            OpenAIModelSettings,
            OpenAIReasoning,
            OpenRouterModelSettings,
            SGLangModelSettings,
            TogetherModelSettings,
            VLLMModelSettings,
            XAIModelSettings,
            ZAIModelSettings,
        )

        if self.model_endpoint_type == "openai":
            handle = self.handle or ""
            provider_name = (self.provider_name or "").lower()
            if handle.startswith("sglang/") or "sglang" in provider_name:
                return SGLangModelSettings(
                    max_output_tokens=self.max_tokens or 4096,
                    temperature=self.temperature,
                    reasoning=OpenAIReasoning(reasoning_effort=self.reasoning_effort or "minimal"),
                    strict=self.strict,
                    tool_call_parser=self.tool_call_parser,
                )
            return OpenAIModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
                reasoning=OpenAIReasoning(reasoning_effort=self.reasoning_effort or "minimal"),
                strict=self.strict,
            )
        elif self.model_endpoint_type == "anthropic":
            thinking_type = "enabled" if self.enable_reasoner else "disabled"
            return AnthropicModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
                thinking=AnthropicThinking(type=thinking_type, budget_tokens=self.max_reasoning_tokens or 1024),
                verbosity=self.verbosity,
                strict=self.strict,
                effort=self.effort,
            )
        elif self.model_endpoint_type == "google_ai":
            return GoogleAIModelSettings(
                max_output_tokens=self.max_tokens or 65536,
                temperature=self.temperature,
                thinking_config=GeminiThinkingConfig(
                    include_thoughts=self.max_reasoning_tokens > 0, thinking_budget=self.max_reasoning_tokens or 1024
                ),
            )
        elif self.model_endpoint_type == "google_vertex":
            return GoogleVertexModelSettings(
                max_output_tokens=self.max_tokens or 65536,
                temperature=self.temperature,
                thinking_config=GeminiThinkingConfig(
                    include_thoughts=self.max_reasoning_tokens > 0, thinking_budget=self.max_reasoning_tokens or 1024
                ),
            )
        elif self.model_endpoint_type == "azure":
            return AzureModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
            )
        elif self.model_endpoint_type == "xai":
            return XAIModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
            )
        elif self.model_endpoint_type in ("zai", "zai_coding"):
            from letta.schemas.model import ZAIThinking

            thinking_type = "enabled" if self.enable_reasoner else "disabled"
            return ZAIModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
                thinking=ZAIThinking(type=thinking_type, clear_thinking=False),
            )
        elif self.model_endpoint_type == "groq":
            return GroqModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
            )
        elif self.model_endpoint_type == "deepseek":
            return DeepseekModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
            )
        elif self.model_endpoint_type == "together":
            return TogetherModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
            )
        elif self.model_endpoint_type == "bedrock":
            return BedrockModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
            )
        elif self.model_endpoint_type == "openrouter":
            return OpenRouterModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
            )
        elif self.model_endpoint_type == "chatgpt_oauth":
            return ChatGPTOAuthModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
                reasoning=ChatGPTOAuthReasoning(reasoning_effort=self.reasoning_effort or "medium"),
            )
        elif self.model_endpoint_type == "baseten":
            from letta.schemas.model import BasetenModelSettings

            return BasetenModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
            )
        elif self.model_endpoint_type == "ollama":
            return OllamaModelSettings(
                max_output_tokens=self.max_tokens or 2048,
                temperature=self.temperature,
                reasoning=OpenAIReasoning(reasoning_effort="none"),
                strict=False,
            )
        elif self.model_endpoint_type == "vllm":
            # what is true today, so that writing it back changes nothing
            the_effort = self.reasoning_effort if self.reasoning_effort not in (None, "none") else "high"
            return VLLMModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
                reasoning=OpenAIReasoning(reasoning_effort=the_effort if self.enable_reasoner else "none"),
                strict=False,
                # the level the caller chose, and it counts only if the
                # caller named it: a level that nobody chose is not a
                # choice
                thinking_level=self.thinking_level if "thinking_level" in self.model_fields_set else None,
            )
        elif self.model_endpoint_type == "minimax":
            # MiniMax uses Anthropic-compatible API
            thinking_type = "enabled" if self.enable_reasoner else "disabled"
            return AnthropicModelSettings(
                max_output_tokens=self.max_tokens or 4096,
                temperature=self.temperature,
                thinking=AnthropicThinking(type=thinking_type, budget_tokens=self.max_reasoning_tokens or 1024),
                verbosity=self.verbosity,
                strict=self.strict,
            )
        else:
            # If we don't know the model type, use the base ModelSettings schema
            return ModelSettings(max_output_tokens=self.max_tokens or 4096)

    @classmethod
    def is_openai_reasoning_model(cls, config: "LLMConfig") -> bool:
        from letta.llm_api.openai_client import is_openai_reasoning_model

        return config.model_endpoint_type == "openai" and is_openai_reasoning_model(config.model)

    @classmethod
    def is_anthropic_reasoning_model(cls, config: "LLMConfig") -> bool:
        return config.model_endpoint_type in ("anthropic", "bedrock") and (
            config.model.startswith("claude-opus-4")
            or config.model.startswith("claude-sonnet-4")
            or config.model.startswith("claude-3-7-sonnet")
            or config.model.startswith("claude-haiku-4-5")
            or config.model.startswith("claude-opus-4-5")
            or config.model.startswith("claude-opus-4-6")
        )

    @classmethod
    def is_google_vertex_reasoning_model(cls, config: "LLMConfig") -> bool:
        return config.model_endpoint_type == "google_vertex" and (
            config.model.startswith("gemini-2.5-flash") or config.model.startswith("gemini-2.5-pro")
        )

    @classmethod
    def is_google_ai_reasoning_model(cls, config: "LLMConfig") -> bool:
        return config.model_endpoint_type == "google_ai" and (
            config.model.startswith("gemini-2.5-flash") or config.model.startswith("gemini-2.5-pro")
        )

    @classmethod
    def is_zai_reasoning_model(cls, config: "LLMConfig") -> bool:
        return config.model_endpoint_type in ("zai", "zai_coding") and (
            config.model.startswith("glm-4.5")
            or config.model.startswith("glm-4.6")
            or config.model.startswith("glm-4.7")
            or config.model.startswith("glm-5")
        )

    @classmethod
    def is_openrouter_reasoning_model(cls, config: "LLMConfig") -> bool:
        """Check if this is an OpenRouter model that supports reasoning.

        OpenRouter model names include provider prefix, e.g.:
        - anthropic/claude-sonnet-4
        - openai/o3-mini
        - moonshotai/kimi-k2-thinking
        - deepseek/deepseek-r1
        """
        if config.model_endpoint_type != "openrouter":
            return False
        model = config.model.lower()
        # OpenAI reasoning models
        if "/o1" in model or "/o3" in model or "/o4" in model or "/gpt-5" in model:
            return True
        # Anthropic Claude reasoning models
        if "claude-3-7-sonnet" in model or "claude-sonnet-4" in model or "claude-opus-4" in model or "claude-haiku-4" in model:
            return True
        # Google Gemini reasoning models
        if "gemini" in model:
            return True
        # ZAI GLM reasoning models
        if "glm-4.5" in model or "glm-4.6" in model or "glm-4.7" in model or "glm-5" in model:
            return True
        # DeepSeek reasoning models
        if "deepseek-r1" in model or "deepseek-reasoner" in model:
            return True
        # Moonshot Kimi reasoning models
        if "kimi" in model:
            return True
        return False

    @classmethod
    def supports_verbosity(cls, config: "LLMConfig") -> bool:
        """Check if the model supports verbosity control."""
        return config.model_endpoint_type == "openai" and config.model.startswith("gpt-5")

    @classmethod
    def apply_reasoning_setting_to_config(cls, config: "LLMConfig", reasoning: bool, agent_type: Optional["AgentType"] = None):
        """
        Normalize reasoning-related flags on the config based on the requested
        "reasoning" setting, model capabilities, and optionally the agent type.

        For AgentType.letta_v1_agent, we enforce stricter semantics:
        - OpenAI native reasoning (o1/o3/o4/gpt-5): force enabled (non-togglable)
        - Anthropic (claude 3.7 / 4): toggle honored (default on elsewhere)
        - Google Gemini (2.5 family): force disabled until native reasoning supported
        - All others: disabled (no simulated reasoning via kwargs)
        """
        from letta.llm_api.openai_client import does_not_support_minimal_reasoning, supports_none_reasoning_effort

        # V1 agent policy: do not allow simulated reasoning for non-native models
        if agent_type is not None and agent_type == AgentType.letta_v1_agent:
            # OpenAI native reasoning models: always on
            if cls.is_openai_reasoning_model(config):
                config.put_inner_thoughts_in_kwargs = False
                config.enable_reasoner = True
                if config.reasoning_effort is None:
                    # GPT-5.1 models default to "none" reasoning effort (their unique feature)
                    if supports_none_reasoning_effort(config.model):
                        config.reasoning_effort = "none"  # Always default to "none" for GPT-5.1
                    # Codex models cannot use "minimal" reasoning effort
                    elif config.model.startswith("gpt-5") and not does_not_support_minimal_reasoning(config.model):
                        config.reasoning_effort = "minimal"
                    else:
                        config.reasoning_effort = "medium"
                if config.model.startswith("gpt-5") and config.verbosity is None:
                    config.verbosity = "medium"
                return config

            # Anthropic 3.7/4 and Gemini: toggle honored
            is_google_reasoner_with_configurable_thinking = (
                (cls.is_google_vertex_reasoning_model(config) or cls.is_google_ai_reasoning_model(config))
                and not config.model.startswith("gemini-2.5-pro")
                and not config.model.startswith("gemini-3")
            )
            if cls.is_anthropic_reasoning_model(config) or is_google_reasoner_with_configurable_thinking:
                config.enable_reasoner = bool(reasoning)
                config.put_inner_thoughts_in_kwargs = False
                # Opus 4.6 / Sonnet 4.6 use adaptive thinking (no budget_tokens), so max_reasoning_tokens is unused
                is_adaptive_thinking_model = config.model.startswith("claude-opus-4-6") or config.model.startswith("claude-sonnet-4-6")
                if config.enable_reasoner and config.max_reasoning_tokens == 0 and not is_adaptive_thinking_model:
                    config.max_reasoning_tokens = 1024
                # Set default effort level for Claude Opus 4.5 and Opus 4.6
                if (
                    config.model.startswith("claude-opus-4-5")
                    or config.model.startswith("claude-opus-4-6")
                    or config.model.startswith("claude-sonnet-4-6")
                ) and config.effort is None:
                    config.effort = "medium"
                return config

            # ZAI GLM-4.5+ models: toggle honored (similar to Anthropic)
            if cls.is_zai_reasoning_model(config):
                config.enable_reasoner = bool(reasoning)
                config.put_inner_thoughts_in_kwargs = False
                return config

            # OpenRouter reasoning models: toggle honored
            if cls.is_openrouter_reasoning_model(config):
                config.enable_reasoner = bool(reasoning)
                config.put_inner_thoughts_in_kwargs = False
                return config

            # Baseten models: toggle honored
            if config.model_endpoint_type == "baseten":
                config.enable_reasoner = bool(reasoning)
                config.put_inner_thoughts_in_kwargs = False
                return config

            # Google Gemini 2.5 Pro and Gemini 3: not possible to disable
            if config.model.startswith("gemini-2.5-pro") or config.model.startswith("gemini-3"):
                config.put_inner_thoughts_in_kwargs = False
                config.enable_reasoner = True
                if config.max_reasoning_tokens == 0:
                    config.max_reasoning_tokens = 1024
                return config

            # Provider-detected reasoning capability (e.g., Ollama "thinking" capability)
            # The provider set enable_reasoner=True, and reasoning=True was passed.
            # Honor it — the model has native reasoning support.
            if reasoning:
                config.put_inner_thoughts_in_kwargs = False
                config.enable_reasoner = True
                return config

            # Everything else: disabled (no inner_thoughts-in-kwargs simulation)
            config.put_inner_thoughts_in_kwargs = False
            config.enable_reasoner = False
            config.max_reasoning_tokens = 0
            return config

        if not reasoning:
            if cls.is_openai_reasoning_model(config):
                # GPT-5.1 models can actually disable reasoning using "none" effort
                if supports_none_reasoning_effort(config.model):
                    config.put_inner_thoughts_in_kwargs = False
                    config.enable_reasoner = True
                    config.reasoning_effort = "none"
                else:
                    logger.warning("Reasoning cannot be disabled for OpenAI o1/o3/gpt-5 models")
                    config.put_inner_thoughts_in_kwargs = False
                    config.enable_reasoner = True
                    if config.reasoning_effort is None:
                        # GPT-5 models default to minimal, others to medium
                        # Codex models cannot use "minimal" reasoning effort
                        if config.model.startswith("gpt-5") and not does_not_support_minimal_reasoning(config.model):
                            config.reasoning_effort = "minimal"
                        else:
                            config.reasoning_effort = "medium"
                # Set verbosity for GPT-5 models
                if config.model.startswith("gpt-5") and config.verbosity is None:
                    config.verbosity = "medium"
            elif config.model.startswith("gemini-2.5-pro") or config.model.startswith("gemini-3"):
                logger.warning(f"Reasoning cannot be disabled for {config.model} model")
                # Handle as non-reasoner until we support summary
                config.put_inner_thoughts_in_kwargs = True
                config.enable_reasoner = True
                if config.max_reasoning_tokens == 0:
                    config.max_reasoning_tokens = 1024
            else:
                config.put_inner_thoughts_in_kwargs = False
                config.enable_reasoner = False

        else:
            config.enable_reasoner = True
            if cls.is_anthropic_reasoning_model(config):
                config.put_inner_thoughts_in_kwargs = False
                # Opus 4.6 / Sonnet 4.6 use adaptive thinking (no budget_tokens), so max_reasoning_tokens is unused
                is_adaptive_thinking_model = config.model.startswith("claude-opus-4-6") or config.model.startswith("claude-sonnet-4-6")
                if config.max_reasoning_tokens == 0 and not is_adaptive_thinking_model:
                    config.max_reasoning_tokens = 1024
                # Set default effort level for Claude Opus 4.5 and Opus 4.6
                if (
                    config.model.startswith("claude-opus-4-5")
                    or config.model.startswith("claude-opus-4-6")
                    or config.model.startswith("claude-sonnet-4-6")
                ) and config.effort is None:
                    config.effort = "medium"
            elif cls.is_google_vertex_reasoning_model(config) or cls.is_google_ai_reasoning_model(config):
                # Handle as non-reasoner until we support summary
                config.put_inner_thoughts_in_kwargs = True
                if config.max_reasoning_tokens == 0:
                    config.max_reasoning_tokens = 1024
            elif cls.is_zai_reasoning_model(config):
                config.put_inner_thoughts_in_kwargs = False
            elif cls.is_openrouter_reasoning_model(config):
                config.put_inner_thoughts_in_kwargs = False
            elif cls.is_openai_reasoning_model(config):
                config.put_inner_thoughts_in_kwargs = False
                if config.reasoning_effort is None:
                    # GPT-5.1 models default to "none" even when reasoning is enabled
                    if supports_none_reasoning_effort(config.model):
                        config.reasoning_effort = "none"  # Default to "none" for GPT-5.1
                    # GPT-5 models default to minimal, others to medium
                    # Codex models cannot use "minimal" reasoning effort
                    elif config.model.startswith("gpt-5") and not does_not_support_minimal_reasoning(config.model):
                        config.reasoning_effort = "minimal"
                    else:
                        config.reasoning_effort = "medium"
                # Set verbosity for GPT-5 models
                if config.model.startswith("gpt-5") and config.verbosity is None:
                    config.verbosity = "medium"
            else:
                config.put_inner_thoughts_in_kwargs = True

        return config
