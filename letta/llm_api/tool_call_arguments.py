"""Can a tool call be read? One function, one answer, for every loop.

The whole text is parsed once and must be one JSON object. Nothing is cut out,
added, completed or replaced: a call that the model didn't finish must never
become a call that looks whole, and a call that can't be read must never run
with empty arguments.
"""

import json
import math
from typing import Any, Dict, Optional

# deeper than any real call, and far from Python's own limit
MAX_NESTING_DEPTH = 64

# What the model gets back for a call that couldn't be read. None of the texts holds
# anything that the model wrote. Never `{}`: the model would learn from its own
# history that an empty call is fine.
UNREADABLE_ARGUMENTS = {"unreadable": "The arguments of this call could not be read and are not shown."}
A_STORED_CALL_IS_UNREADABLE = "[The arguments of this call could not be read. Don't repeat it from here.]"
UNREADABLE_RESULT = "This call was not run. Its arguments were not one JSON object. Send the whole call again."


def _an_object_without_doubled_keys(the_pairs: list) -> dict:
    the_object = dict(the_pairs)
    if len(the_object) != len(the_pairs):
        raise ValueError("a key occurs twice")
    return the_object


def _check_the_values(the_value: Any) -> None:
    """Refuses what JSON doesn't have, but Python's parser accepts, and what is nested too deeply."""
    the_rest = [(the_value, 1)]
    while the_rest:
        a_value, the_depth = the_rest.pop()
        if the_depth > MAX_NESTING_DEPTH:
            raise ValueError("nested too deeply")
        if isinstance(a_value, float) and not math.isfinite(a_value):
            raise ValueError("not a finite number")
        if isinstance(a_value, (dict, list)):
            the_inner = a_value.values() if isinstance(a_value, dict) else a_value
            the_rest.extend((an_inner, the_depth + 1) for an_inner in the_inner)


def parse_strictly(a_text: str) -> Any:
    """Like `json.loads`, but a text that parsers read differently, or can't pass on, raises a ValueError.

    That is a doubled key at any depth, a number that isn't finite, and very deep nesting.
    """
    try:
        # strict=False allows a raw line break inside a string. It changes no value.
        the_value = json.loads(a_text, strict=False, object_pairs_hook=_an_object_without_doubled_keys)
    except RecursionError:
        raise ValueError("nested too deeply") from None
    _check_the_values(the_value)
    return the_value


def read_tool_call_arguments(the_text: Optional[str], may_be_empty: bool = False) -> Optional[Dict[str, Any]]:
    """The arguments of a call, or None if they can't be read.

    Args:
        the_text: the arguments exactly as the model wrote them.
        may_be_empty: no text at all counts as `{}`. Only for a tool that has no
            parameters of its own.
    """
    try:
        if not the_text or not the_text.strip():
            return {} if may_be_empty else None
        the_arguments = parse_strictly(the_text)
        # some providers send the object as a JSON text
        if isinstance(the_arguments, str):
            the_arguments = parse_strictly(the_arguments)
        return the_arguments if isinstance(the_arguments, dict) else None
    except Exception:  # whatever goes wrong while it is read: it can't be read
        return None


def is_the_text_of(the_text: str, the_arguments: Dict[str, Any]) -> bool:
    """True if every ordinary JSON parser reads the same object from this text."""
    try:
        return json.loads(the_text) == the_arguments
    except ValueError:
        return False
