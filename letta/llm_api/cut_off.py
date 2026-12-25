"""Was the model's answer cut off? One place decides.

It was, if one of these is true:

- the finish reason is `length`, another way to stop early (`abort`, `error`,
  `repetition`, `content_filter`), or a word we don't know;
- the tokens of THIS answer, thinking included, have reached the limit that
  THIS request carried. vLLM closes cut-off arguments itself for some models,
  so that they parse, and reports `tool_calls`: only the count shows the cut.
  Never compare the tokens of a whole turn: a long turn isn't a cut-off answer;
- a stream ended with neither a finish reason nor usage.
"""

from typing import Any, Optional

from letta.llm_api.finish_reason import EARLY_STOP_REASONS, translate_finish_reason

THE_LIMIT = "max_tokens_exceeded"
AN_ERROR = "llm_api_error"

_COMPLETE = frozenset({"stop", "tool_calls"})


def the_limit_of_a_request(request_data: Any) -> Optional[int]:
    """The token limit that a request carried, or None if it carried none."""
    if not isinstance(request_data, dict):
        return None
    # Gemini keeps its limit one level deeper
    for a_place in (request_data, request_data.get("extra_body"), request_data.get("config")):
        if not isinstance(a_place, dict):
            continue
        for a_key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
            a_limit = a_place.get(a_key)
            if isinstance(a_limit, int) and not isinstance(a_limit, bool) and a_limit > 0:
                return a_limit
    return None


def the_tokens_of_a_stream(the_interface: Any) -> Optional[int]:
    """What the provider reported at the end of this answer, never an estimate."""
    if getattr(the_interface, "a_whole_answer_has_a_reason", False) and the_interface.finish_reason is None:
        return None
    return the_interface.output_tokens


def why_the_answer_was_cut_off(
    finish_reason: Optional[str],
    completion_tokens: Optional[int] = None,
    max_tokens: Optional[int] = None,
    is_a_stream: bool = False,
) -> Optional[str]:
    """The stop reason for the turn if the answer was cut off, and None if it wasn't.

    Args:
        finish_reason: what the provider said about this answer.
        completion_tokens: the tokens of this one answer, not of the turn.
        max_tokens: the limit that this request carried.
        is_a_stream: a stream that ends without a reason and without usage broke off.
    """
    if max_tokens and completion_tokens and completion_tokens >= max_tokens:
        return THE_LIMIT
    the_word = translate_finish_reason(finish_reason) if isinstance(finish_reason, str) else None
    if the_word is None:
        return AN_ERROR if is_a_stream and not completion_tokens else None
    if the_word == "length":
        return THE_LIMIT
    if the_word in EARLY_STOP_REASONS or the_word not in _COMPLETE:
        return AN_ERROR
    return None
