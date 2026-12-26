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
        the_outs[-1] += the_filter.release()
    return the_outs, has_met_it


@pytest.mark.parametrize("the_size", [1, 7, 1000])
@pytest.mark.parametrize("the_cut", range(1, len(_THE_CANARY)))
def test_a_canary_over_two_texts(the_cut, the_size):
    the_outs, has_met_it = _what_gets_out(f"it is {_THE_CANARY[:the_cut]}", f"{_THE_CANARY[the_cut:]} and more", the_size=the_size)
    assert has_met_it
    assert the_outs == [f"it is {_THE_CANARY[:the_cut]}", f"{REDACTED_CANARY} and more"]


@pytest.mark.parametrize("the_size", [1, 7, 1000])
def test_a_canary_over_three_texts_and_one_after_it(the_size):
    the_texts = [_THE_CANARY[:5], _THE_CANARY[5:12], _THE_CANARY[12:] + " x " * 200 + _THE_CANARY]
    the_outs, has_met_it = _what_gets_out(*the_texts, the_size=the_size)
    assert has_met_it and _THE_CANARY not in "".join(the_outs)
    assert the_outs == [_THE_CANARY[:5], _THE_CANARY[5:12], REDACTED_CANARY + " x " * 200 + REDACTED_CANARY]


@pytest.mark.parametrize("the_size", [1, 7, 1000])
def test_nothing_else_is_changed(the_size):
    the_texts = ["wait", "", "CANARY-3f2a is only the first half" + " and more" * 100, _THE_CANARY[5:], "done"]
    assert _what_gets_out(*the_texts, the_size=the_size) == (the_texts, False)


def test_what_is_dropped_never_comes():
    the_filter = StreamingCanaryFilter(_THE_CANARY)
    the_filter.feed(f"{_THE_CANARY} and {_THE_CANARY[:-1]}")
    the_filter.mark_warning()
    the_filter.drop()
    assert the_filter.release() == "" and the_filter.flush() == ""


def test_the_warning_is_the_end():
    the_filter = StreamingCanaryFilter(_THE_CANARY)
    the_filter.feed(_THE_CANARY)
    the_filter.mark_warning()
    assert the_filter.release() == REDACTED_CANARY and the_filter.flush() == CANARY_WARNING
