"""The JSON of every answer, written by Python's own encoder.

orjson did this until December 2026. Its serializer can write past its buffer
when it gets certain nested lists (CVE-2026-120506, CVE-2026-111186), what an
answer holds can come from any caller, and there is no fixed release.
"""

import dataclasses
import json
from datetime import date, datetime, time
from enum import Enum
from typing import Any
from uuid import UUID

from starlette.responses import JSONResponse, Response

from letta.helpers.json_helpers import sanitize_unicode_surrogates


def _as_json(value: Any) -> Any:
    """The types that json doesn't know, in the form that orjson gave them."""
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {a_field.name: getattr(value, a_field.name) for a_field in dataclasses.fields(value)}
    if hasattr(value, "tolist"):  # numpy
        return value.tolist()
    raise TypeError(f"Type is not JSON serializable: {type(value).__name__}")


def _with_plain_keys_and_numbers(value: Any) -> Any:
    """JSON has no NaN and no infinity: they are null. A key is a string."""
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    if isinstance(value, dict):
        return {
            a_key if isinstance(a_key, (str, int, float, bool)) or a_key is None else _as_json(a_key): _with_plain_keys_and_numbers(an_item)
            for a_key, an_item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_with_plain_keys_and_numbers(an_item) for an_item in value]
    return value


def _is_deep(value: Any, levels: int = 100) -> bool:
    the_items = value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else ()
    return not levels or any(_is_deep(an_item, levels - 1) for an_item in the_items)


def to_json(content: Any, indent: int | None = None) -> bytes:
    def _write(what: Any) -> str:
        separators = (",", ":") if indent is None else None
        return json.dumps(what, ensure_ascii=False, allow_nan=False, indent=indent, separators=separators, default=_as_json)

    try:
        the_text = _write(content)
    except (TypeError, ValueError):
        the_text = _write(_with_plain_keys_and_numbers(content))
    try:
        return the_text.encode("utf-8")
    except UnicodeEncodeError:
        # a model or a user can send half of a surrogate pair, which UTF-8 doesn't have
        return sanitize_unicode_surrogates(the_text).encode("utf-8")


class SafeJSONResponse(JSONResponse):
    """An answer that holds NaN or half a surrogate pair is sent, and is not a 500."""

    def render(self, content: Any) -> bytes:
        return to_json(content)


class IndentedJSONResponse(Response):
    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        # indentation repeats for each level: a small body of deep lists became an answer of 545 MB
        return to_json(content, indent=None if _is_deep(content) else 2)
