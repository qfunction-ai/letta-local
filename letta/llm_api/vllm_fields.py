"""The optional fields of a vLLM request: the thinking switch and the level.

Nobody else writes one of them. This file decides which of them a request gets,
and what happens when the server refuses one.
"""

import re
import time
from typing import Any, Dict, Iterable, List, Optional, Set

import openai

from letta.llm_api.error_utils import is_context_window_overflow_message
from letta.schemas.llm_config import LLMConfig
from letta.settings import model_settings

SWITCH = "chat_template_kwargs"
LEVEL = "reasoning_effort"


def is_listed(the_model: str, the_setting: str) -> bool:
    return the_model in _the_names(the_setting)


def _the_names(the_setting: str) -> List[str]:
    """The operator's setting: names with commas, as vLLM lists its models."""
    return [a_name.strip() for a_name in getattr(model_settings, the_setting).split(",") if a_name.strip()]


def the_fields_for(llm_config: LLMConfig) -> Dict[str, Any]:
    """The optional fields for this model, without those that the server refused lately.

    The switch goes out in both directions, because some models think unless told
    not to. A level goes out only if somebody chose it, and never when the switch is off.
    """
    the_model, thinks, the_level = llm_config.model, bool(llm_config.enable_reasoner), llm_config.thinking_level
    if not thinks:
        the_level = None
        if is_listed(the_model, "vllm_models_that_always_think"):
            thinks, the_level = True, "low"

    the_fields: Dict[str, Any] = {}
    if not is_listed(the_model, "vllm_models_without_thinking_switch"):
        the_fields[SWITCH] = {"enable_thinking": thinks}
    if the_level and not is_listed(the_model, "vllm_models_without_thinking_level"):
        the_fields[LEVEL] = the_level
    return {a_field: a_value for a_field, a_value in the_fields.items() if not REFUSALS.has(llm_config, a_field, a_value)}


# What vLLM says about a field without its name.
THE_KNOWN_TEXTS = {SWITCH: ("chat_template is not supported for Mistral tokenizers",), LEVEL: ()}


def the_refusal_is_about(the_text: str, the_field: str) -> bool:
    """Whether a 400 with this text is about this field: its name as a whole word, or a known text.

    A whole word, because one name can be the beginning of another.
    """
    if any(a_text.lower() in the_text.lower() for a_text in THE_KNOWN_TEXTS[the_field]):
        return True
    return re.search(rf"(?<![\w-]){re.escape(the_field)}(?![\w-])", the_text) is not None


def the_refused_field(the_text: str, the_fields: Iterable[str] = (SWITCH, LEVEL)) -> Optional[str]:
    """Which of the fields a 400 with this text is about."""
    # that error can quote the chat, and with it any name
    if is_context_window_overflow_message(the_text):
        return None
    return next((a_field for a_field in the_fields if the_refusal_is_about(the_text, a_field)), None)


class Refusals:
    """What a server refused, for ten minutes. Each worker has its own.

    It holds address, model, field and value: never a key, never a text.
    """

    def __init__(self, the_clock=time.monotonic, the_size: int = 256, the_seconds: float = 600):
        self._clock, self._size, self._seconds = the_clock, the_size, the_seconds
        self._until: Dict[tuple, float] = {}

    @staticmethod
    def _the_key(llm_config: LLMConfig, the_field: str, the_value: Any) -> tuple:
        return (llm_config.model_endpoint, llm_config.model, the_field, str(the_value))

    def add(self, llm_config: LLMConfig, the_field: str, the_value: Any) -> None:
        the_key = self._the_key(llm_config, the_field, the_value)
        self._until.pop(the_key, None)
        self._until[the_key] = self._clock() + self._seconds
        while len(self._until) > self._size:  # the oldest goes first
            self._until.pop(next(iter(self._until)))

    def has(self, llm_config: LLMConfig, the_field: str, the_value: Any) -> bool:
        return self._until.get(self._the_key(llm_config, the_field, the_value), 0) > self._clock()

    def clear(self) -> None:
        self._until.clear()


REFUSALS = Refusals()


class Attempt:
    """One request, sent again without a field that the server refuses.

    One field at a time, each at most once. A refusal is remembered only if the
    request without the field succeeds. If it doesn't, the caller gets the first error.
    """

    def __init__(self, request_data: dict, llm_config: LLMConfig):
        self.request_data = request_data
        self._llm_config = llm_config
        self._refused: Dict[str, Any] = {}
        self._first_error: Optional[Exception] = None

    def _the_refused_field(self, the_error: Exception) -> Optional[str]:
        if self._llm_config.model_endpoint_type != "vllm" or not isinstance(the_error, openai.BadRequestError):
            return None
        the_extra = self.request_data.get("extra_body") or {}
        return the_refused_field(str(the_error), [a_field for a_field in (SWITCH, LEVEL) if a_field in the_extra])

    def leave_out_the_refused_field_or_raise(self, the_error: Exception) -> None:
        the_field = self._the_refused_field(the_error)
        self._first_error = self._first_error or the_error
        if the_field is None:
            raise self._first_error
        the_extra = dict(self.request_data["extra_body"])
        self._refused[the_field] = the_extra.pop(the_field)
        self.request_data = {**self.request_data, "extra_body": the_extra}

    def remember_what_was_refused(self) -> None:
        for a_field, a_value in self._refused.items():
            REFUSALS.add(self._llm_config, a_field, a_value)


def start_lines(the_models: Set[str]) -> List[str]:
    """What the start log says about the operator's four settings: a line for each name.

    A typing mistake would do nothing, silently. Without any model, the server wasn't there to ask.
    """
    the_lines = []
    for a_setting, a_meaning in (
        ("vllm_models_without_thinking_switch", "gets no thinking switch"),
        ("vllm_models_without_thinking_level", "gets no thinking level"),
        ("vllm_models_that_always_think", "always thinks: off is sent as the level low"),
        ("vllm_models_without_kept_thinking", "doesn't get its thinking back between two tool calls"),
    ):
        for a_name in _the_names(a_setting):
            a_doubt = "" if a_name in the_models or not the_models else " BUT THE MODEL SERVER LISTS NO MODEL WITH THIS NAME"
            the_lines.append(f"{a_setting.upper()}: {a_name} {a_meaning}.{a_doubt}")
    return the_lines
