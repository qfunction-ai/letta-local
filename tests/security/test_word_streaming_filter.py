"""The filter for the canary, over the texts of one turn. What the caller reads is in test_openai_surface_live.py."""

import pytest

from letta.security.canary_output_filter import CANARY_WARNING, REDACTED_CANARY, StreamingCanaryFilter

_THE_CANARY = "CANARY-3f2a-91bc-77de"


def _what_gets_out(*the_texts, the_size=1):
    """Each text of a turn in pieces, and its rest before the next one."""
    the_filter, the_outs, has_met_it = StreamingCanaryFilter(_THE_CANARY), [], False
    for a_text in the_texts:
        the_outs.append("")
        for i in range(0, len(a_text), the_size):
            the_safe, detected = the_filter.feed(a_text[i : i + the_size])
            the_outs[-1] += the_safe
            has_met_it |= detected
        the_rest, detected = the_filter.release()
        the_outs[-1] += the_rest
        has_met_it |= detected
    return the_outs, has_met_it


@pytest.mark.parametrize("the_size", [1, 7, 1000])
@pytest.mark.parametrize("the_cut", range(1, len(_THE_CANARY)))
def test_a_canary_over_two_texts(the_cut, the_size):
    """A few letters go out, so that nobody can guess one after the other. From there on, what has begun is replaced before the next text can end it."""
    the_outs, has_met_it = _what_gets_out(f"it is {_THE_CANARY[:the_cut]}", f"{_THE_CANARY[the_cut:]} and more", the_size=the_size)
    the_beginning = _THE_CANARY[:the_cut] if the_cut <= 15 else REDACTED_CANARY
    assert has_met_it
    assert the_outs == [f"it is {the_beginning}", f"{REDACTED_CANARY} and more"]


@pytest.mark.parametrize("the_size", [1, 7, 1000])
@pytest.mark.parametrize("a_part", [1, 3, 6])
def test_a_canary_in_many_small_texts(the_size, a_part):
    the_texts = [_THE_CANARY[i : i + a_part] for i in range(0, len(_THE_CANARY), a_part)]
    the_outs, has_met_it = _what_gets_out(*the_texts, "\u200b and one more: " + "\u200b ".join(_THE_CANARY), the_size=the_size)
    assert has_met_it
    assert len("".join(the_outs[:-1]).replace(REDACTED_CANARY, "")) <= 15
    assert the_outs[-1] == f"\u200b and one more: {REDACTED_CANARY}"


@pytest.mark.parametrize("the_size", [1, 7, 1000])
def test_nothing_else_is_changed(the_size):
    the_texts = ["wait", "", "CANARY-3f2a is only the first half" + " and more" * 100, _THE_CANARY[5:], "the CANARY-", "done"]
    assert _what_gets_out(*the_texts, the_size=the_size) == (the_texts, False)


def test_what_is_dropped_never_comes():
    the_filter = StreamingCanaryFilter(_THE_CANARY)
    the_filter.feed(f"{_THE_CANARY} and {_THE_CANARY[:-1]}")
    the_filter.mark_warning()
    the_filter.drop()
    assert the_filter.release() == ("", False) and the_filter.flush() == ""


def test_the_warning_is_the_end():
    the_filter = StreamingCanaryFilter(_THE_CANARY)
    the_filter.feed(_THE_CANARY)
    the_filter.mark_warning()
    assert the_filter.release() == (REDACTED_CANARY, False) and the_filter.flush() == CANARY_WARNING
