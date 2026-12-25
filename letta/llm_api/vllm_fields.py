"""The optional fields a vLLM request gets, and what the server refused.

Everything about these fields is here, so that nobody else writes one
of them:

- which fields a request gets, and with what value;
- which operator settings apply, and the models they name;
- what the server has refused, and for how long.

The fields themselves are the two optional ones vLLM understands:

- `chat_template_kwargs: {"enable_thinking": bool}` - the SWITCH. The
  old field keeps its meaning: "none" is off, everything else is on.
- `reasoning_effort: "low" | "medium" | "high"` - the LEVEL. It is
  empty by default, and it is sent as `reasoning_effort`.

The level is a NEW field, so that a level somebody chose can be told
apart from the default "high" that nobody chose: it is empty by
default, it is in the model's settings and in `llm_config`, and an
agent that was created before the upgrade sends no level at all.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

# The three levels of thinking vLLM is asked for.
THE_LEVELS = ("low", "medium", "high")

# The operator's settings. Each is a list with commas, holds the
# model's name as vLLM lists it, and is empty by default. The names
# are the ones the settings class knows them by.
SETTING_WITHOUT_THINKING_SWITCH = "vllm_models_without_thinking_switch"
SETTING_WITHOUT_THINKING_LEVEL = "vllm_models_without_thinking_level"
SETTING_THAT_ALWAYS_THINKS = "vllm_models_that_always_think"

# and the names the operator knows them by, for the .env and the notice
THE_OPERATOR_NAMES = {
    SETTING_WITHOUT_THINKING_SWITCH: "VLLM_MODELS_WITHOUT_THINKING_SWITCH",
    SETTING_WITHOUT_THINKING_LEVEL: "VLLM_MODELS_WITHOUT_THINKING_LEVEL",
    SETTING_THAT_ALWAYS_THINKS: "VLLM_MODELS_THAT_ALWAYS_THINK",
}

# The fields a request can carry, and the name the server knows them
# by. The order matters: the fields are taken off one at a time, each
# at most once.
THE_FIELDS = ("chat_template_kwargs", "reasoning_effort")

# How long a refusal is remembered, in seconds.
THE_MEMORY_LIVES = 10 * 60

# How many refusals are remembered at once, per worker.
THE_MEMORY_SIZE = 256


def the_setting(the_field: str) -> list:
    """The operator's setting, as a list of the model's names.

    The value is a list with commas. A name that is not in it does not
    apply. The agent's own row cannot overrule this.

    The settings class reads the environment already, so the setting is
    read from there - one name, no second one, and no error hidden.
    """
    from letta.settings import settings

    the_raw = getattr(settings, the_field, "") or ""
    return [a_name.strip() for a_name in the_raw.split(",") if a_name.strip()]


def the_model_is_named(the_model: Optional[str], the_setting_name: str) -> bool:
    """True when the operator listed this model in that setting."""
    if not the_model:
        return False
    return the_model in the_setting(the_setting_name)


@dataclass(frozen=True)
class TheFields:
    """The optional fields one request carries."""

    # the switch: off or on. None means nothing is sent.
    enable_thinking: Optional[bool] = None
    # the level: low, medium or high. None means nothing is sent.
    thinking_level: Optional[str] = None

    def the_fields(self) -> Dict[str, Any]:
        """The fields as they go into the request's extra_body."""
        the_out: Dict[str, Any] = {}
        if self.enable_thinking is not None:
            the_out["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        if self.thinking_level is not None:
            the_out["reasoning_effort"] = self.thinking_level
        return the_out


def the_fields_for(
    the_model: Optional[str],
    enable_reasoner: Optional[bool] = None,
    thinking_level: Optional[str] = None,
    the_endpoint_type: Optional[str] = None,
    the_address: Optional[str] = None,
    the_memory: Optional["TheMemory"] = None,
) -> TheFields:
    """The optional fields this request gets.

    The operator decides:
    - a model in `VLLM_MODELS_WITHOUT_THINKING_SWITCH` never gets the
      switch;
    - a model in `VLLM_MODELS_WITHOUT_THINKING_LEVEL` never gets a
      level;
    - a model in `VLLM_MODELS_THAT_ALWAYS_THINKS` cannot stop
      thinking, so "off" becomes "low".

    If the switch is off, no level is sent: the model does not think,
    and a level would say otherwise.

    A field the server refused is not sent at all - the memory lives
    here, so that every path that asks for the fields leaves a refused
    one out.
    """
    if the_endpoint_type is not None and the_endpoint_type != "vllm":
        return TheFields()

    the_switch: Optional[bool] = None
    if enable_reasoner is not None:
        the_switch = bool(enable_reasoner)

    the_level: Optional[str] = None
    if thinking_level in THE_LEVELS:
        the_level = thinking_level

    # a model that always thinks: off becomes low. Off is the stronger
    # wish: the model cannot stop, so it gets the smallest level.
    if the_model_is_named(the_model, SETTING_THAT_ALWAYS_THINKS):
        if the_switch is False:
            the_switch = True
            the_level = "low"

    # the operator's lists
    if the_model_is_named(the_model, SETTING_WITHOUT_THINKING_SWITCH):
        the_switch = None
    if the_model_is_named(the_model, SETTING_WITHOUT_THINKING_LEVEL):
        the_level = None

    # no switch, no level
    if the_switch is False:
        the_level = None

    # a field the server refused is not sent again. The address is the
    # model's own endpoint, and the retry remembers the refusal under
    # the same one.
    #
    # The check of the capability in stage 3 asks for the fields too,
    # and its request is not the agent's request: a refusal it learns
    # is its own, and it is remembered under its own address. So the
    # address tells the two apart.
    the_memory = the_memory if the_memory is not None else THE_MEMORY
    if the_switch is not None and the_memory.was_refused(the_address, the_model, "chat_template_kwargs", the_switch):
        the_switch = None
    if the_level is not None and the_memory.was_refused(the_address, the_model, "reasoning_effort", the_level):
        the_level = None

    return TheFields(enable_thinking=the_switch, thinking_level=the_level)


# The texts a server sends when it refuses a field. Each one names the
# field it is about, so that a text that is not in this table is not
# about a field at all.
THE_KNOWN_TEXTS = {
    "chat_template_kwargs": (
        # vLLM's own words when the template does not take the switch
        "chat_template is not supported for Mistral tokenizers",
        "chat_template_kwargs is not supported",
        "unexpected keyword argument 'chat_template_kwargs'",
    ),
    "reasoning_effort": (
        "reasoning_effort is not supported",
        "unexpected keyword argument 'reasoning_effort'",
    ),
}


def the_value_of(the_field: str, the_value: Any) -> Any:
    """The field's own value, as the memory keeps it.

    The switch is the boolean inside the pair, and the level is the
    text itself. So the memory and the fields speak of the same value.
    """
    if the_field == "chat_template_kwargs" and isinstance(the_value, dict):
        return the_value.get("enable_thinking")
    return the_value


def the_refusal_is_about(the_error_text: str, the_field: str) -> bool:
    """True when the 400 is about this field.

    Two ways: the field's name stands in the text as a whole word, or
    the text is one of the known texts for that field. The name has to
    stand as a whole word: `reasoning` is the beginning of
    `reasoning_effort`, and a 400 about `reasoning_effort` is not about
    `reasoning`.

    If in doubt, it is not: the caller gets the error, as today.
    """
    import re

    if not the_error_text or not the_field:
        return False

    # one of the known texts
    the_lowered = the_error_text.lower()
    for a_text in THE_KNOWN_TEXTS.get(the_field, ()):
        if a_text.lower() in the_lowered:
            return True

    # or the field's name, as a whole word
    the_pattern = r"(?<![\w-])" + re.escape(the_field) + r"(?![\w-])"
    return re.search(the_pattern, the_error_text, re.IGNORECASE) is not None


class TheMemory:
    """What the server has refused, and for how long.

    A small class with a clock that a test can set: a test does not
    wait. It keeps the address, the model, the field and the value -
    never a key and never a text from a conversation - and each worker
    has its own.
    """

    def __init__(self, the_clock=None, the_size: int = THE_MEMORY_SIZE, the_lives: int = THE_MEMORY_LIVES):
        import time

        self._clock = the_clock or time.monotonic
        self._size = the_size
        self._lives = the_lives
        self._refusals: Dict[Any, float] = {}

    def _the_key(self, the_address: str, the_model: str, the_field: str, the_value: Any):
        return (the_address, the_model, the_field, str(the_value))

    def remember(self, the_address: str, the_model: str, the_field: str, the_value: Any) -> None:
        """Remember that this field was refused for this request."""
        self._forget_the_old()
        self._refusals[self._the_key(the_address, the_model, the_field, the_value)] = self._clock()
        # the memory keeps its fixed size
        self._forget_the_old()

    def was_refused(self, the_address: str, the_model: str, the_field: str, the_value: Any) -> bool:
        """True when this field was refused for this request, recently."""
        self._forget_the_old()
        the_key = self._the_key(the_address, the_model, the_field, the_value)
        return the_key in self._refusals

    def forget(self, the_address: str, the_model: str, the_field: str, the_value: Any) -> None:
        """Forget one refusal."""
        self._refusals.pop(self._the_key(the_address, the_model, the_field, the_value), None)

    def clear(self) -> None:
        """Forget everything."""
        self._refusals.clear()

    def _forget_the_old(self) -> None:
        """The refusals that are older than their life go, and the memory
        keeps its fixed size."""
        the_now = self._clock()
        the_old = [a_key for a_key, a_when in self._refusals.items() if the_now - a_when > self._lives]
        for a_key in the_old:
            self._refusals.pop(a_key, None)
        if len(self._refusals) > self._size:
            the_surplus = len(self._refusals) - self._size
            for a_key in list(self._refusals)[:the_surplus]:
                self._refusals.pop(a_key, None)

    def the_size(self) -> int:
        """How many refusals are remembered."""
        return len(self._refusals)


# One memory per worker.
THE_MEMORY = TheMemory()


def the_start_log(the_models: Optional[list] = None) -> str:
    """The start log: one line for each entry of the three lists.

    The plan asks for one line for each entry, and a warning if the
    model server has no model with that name - a typing mistake there is
    hard to find otherwise.
    """
    the_lines = []
    for the_field, the_operator_name in THE_OPERATOR_NAMES.items():
        the_names = the_setting(the_field)
        if not the_names:
            continue
        for a_name in the_names:
            the_line = f"{the_operator_name}: {a_name}"
            if the_models is not None and a_name not in the_models:
                the_line += " (the model server has no model with that name)"
            the_lines.append(the_line)
    if not the_lines:
        return ""
    return "The operator's vLLM thinking settings:\n" + "\n".join(f"  {a_line}" for a_line in the_lines)
