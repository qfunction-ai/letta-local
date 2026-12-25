"""The provider's finish reason, translated into one set of names.

Every provider says why it stopped in its own words. The loop needs
one set: `stop` for a complete answer, `length` for an answer that
was cut at the limit, `tool_calls` for an answer that ended in a call,
and the provider's own word for the other ways to stop early.

There is ONE table here, and every provider's words go through it:
the streaming interfaces, the two whole-answer clients, and the
prompt-mode path. A word we don't know keeps its name: the caller
logs it once and carries on.
"""

from typing import Optional

# The reasons that mean "the answer was cut short", whatever the
# provider calls them.
EARLY_STOP_REASONS = frozenset(
    {
        "length",
        "max_tokens",
        "max_output_tokens",
        "abort",
        "error",
        "repetition",
        "content_filter",
    }
)

# Every provider's word, and ours.
#
# OpenAI: stop, length, tool_calls, function_call, content_filter.
# Anthropic: end_turn, stop_sequence, tool_use, max_tokens,
# model_context_window_exceeded, refusal, pause_turn, compaction.
# Gemini: STOP, MAX_TOKENS, SAFETY, RECITATION, BLOCKLIST,
# PROHIBITED_CONTENT, SPII, MALFORMED_FUNCTION_CALL,
# UNEXPECTED_TOOL_CALL, FINISH_REASON_UNSPECIFIED.
# vLLM adds: abort, error, repetition.
#
# The value is ours; the key is the provider's word, lowercased.
_PROVIDER_WORDS = {
    # a complete answer
    "stop": "stop",
    "end_turn": "stop",
    "stop_sequence": "stop",
    # an answer that ended in a call. ONE word for it, everywhere:
    # "tool_calls". Anthropic's "tool_use" and the OpenAI shape's older
    # "function_call" both become it.
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "tool_use": "tool_calls",
    # the limit
    "length": "length",
    "max_tokens": "length",
    "max_output_tokens": "length",
    "model_context_window_exceeded": "length",
    # the other ways to stop early
    "content_filter": "content_filter",
    "refusal": "content_filter",
    "safety": "content_filter",
    "recitation": "content_filter",
    "blocklist": "content_filter",
    "prohibited_content": "content_filter",
    "spii": "content_filter",
    "error": "error",
    "malformed_function_call": "error",
    "unexpected_tool_call": "error",
    "abort": "abort",
    "repetition": "repetition",
    # they keep their name
    "pause_turn": "pause_turn",
    "compaction": "compaction",
}

# The words that mean "the provider did not say why it stopped".
_NOT_GIVEN = frozenset({"finish_reason_unspecified"})


def translate_finish_reason(reason: Optional[str]) -> Optional[str]:
    """The provider's reason, in our names.

    None comes back as None: the provider did not say why it stopped,
    and nothing may be concluded from that. An empty text comes back
    as None too. A word we don't know comes back as it is: the caller
    logs it once and carries on, as it does today.
    """
    if reason is None:
        return None
    the_word = str(reason).strip()
    if not the_word:
        # an empty text as the reason: the provider said nothing
        return None
    # Gemini writes its reasons in capitals.
    lowered = the_word.lower()
    if lowered in _NOT_GIVEN:
        # the provider did not say
        return None
    return _PROVIDER_WORDS.get(lowered, the_word)


def the_reason_of_a_response(the_response: dict) -> Optional[str]:
    """OpenAI's Responses API has a status, and a reason only if the answer isn't complete."""
    the_reason = (the_response.get("incomplete_details") or {}).get("reason")
    if the_reason:
        return translate_finish_reason(the_reason)
    the_status = the_response.get("status")
    return "stop" if the_status == "completed" else None if not the_status else "error"


def is_early_stop(reason: Optional[str]) -> bool:
    """True when the answer was cut short, whatever the provider called
    it."""
    if reason is None:
        return False
    return str(reason).strip().lower() in EARLY_STOP_REASONS
