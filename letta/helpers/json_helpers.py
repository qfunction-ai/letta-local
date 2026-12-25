import base64
import json
import re
from datetime import datetime
from typing import Any

from letta.llm_api.tool_call_arguments import parse_strictly

# Precompiled regex for surrogate range U+D800..U+DFFF — much faster than char-by-char ord() loop
_SURROGATE_RE = re.compile("[\ud800-\udfff]")


def sanitize_unicode_surrogates(value: Any) -> Any:
    """Recursively remove invalid Unicode surrogate characters from strings.

    Unicode surrogate pairs (U+D800 to U+DFFF) are used internally by UTF-16 encoding
    but are invalid as standalone characters in UTF-8. When present, they cause
    UnicodeEncodeError when encoding to UTF-8, breaking API requests that need to
    serialize data to JSON.

    This function sanitizes:
    - Strings: removes unpaired surrogates that can't be encoded to UTF-8
    - Dicts: recursively sanitizes all string values
    - Lists: recursively sanitizes all elements
    - Other types: returned as-is

    Args:
        value: The value to sanitize

    Returns:
        The sanitized value with surrogate characters removed from all strings
    """
    if isinstance(value, str):
        # Remove lone surrogate characters (U+D800 to U+DFFF) which are invalid in UTF-8.
        # re.sub runs in C and is orders of magnitude faster than a char-by-char Python loop,
        # which was blocking the asyncio event loop on large LLM payloads.
        try:
            return _SURROGATE_RE.sub("", value)
        except Exception:
            # Fallback: try encode with errors="replace" which replaces surrogates with �
            try:
                return value.encode("utf-8", errors="replace").decode("utf-8")
            except Exception:
                # Last resort: return original (should never reach here)
                return value
    elif isinstance(value, dict):
        # Recursively sanitize dictionary keys and values
        return {sanitize_unicode_surrogates(k): sanitize_unicode_surrogates(v) for k, v in value.items()}
    elif isinstance(value, list):
        # Recursively sanitize list elements
        return [sanitize_unicode_surrogates(item) for item in value]
    elif isinstance(value, tuple):
        # Recursively sanitize tuple elements (return as tuple)
        return tuple(sanitize_unicode_surrogates(item) for item in value)
    else:
        # Return other types as-is (int, float, bool, None, etc.)
        return value


def sanitize_null_bytes(value: Any) -> Any:
    """Recursively remove null bytes (0x00) from strings.

    PostgreSQL TEXT columns don't accept null bytes in UTF-8 encoding, which causes
    asyncpg.exceptions.CharacterNotInRepertoireError when data with null bytes is inserted.

    This function sanitizes:
    - Strings: removes all null bytes
    - Dicts: recursively sanitizes all string values
    - Lists: recursively sanitizes all elements
    - Other types: returned as-is

    Args:
        value: The value to sanitize

    Returns:
        The sanitized value with null bytes removed from all strings
    """
    if isinstance(value, str):
        # Remove null bytes from strings
        return value.replace("\x00", "")
    elif isinstance(value, dict):
        # Recursively sanitize dictionary keys and values
        return {sanitize_null_bytes(k): sanitize_null_bytes(v) for k, v in value.items()}
    elif isinstance(value, list):
        # Recursively sanitize list elements
        return [sanitize_null_bytes(item) for item in value]
    elif isinstance(value, tuple):
        # Recursively sanitize tuple elements (return as tuple)
        return tuple(sanitize_null_bytes(item) for item in value)
    else:
        # Return other types as-is (int, float, bool, None, etc.)
        return value


def json_loads(data):
    return json.loads(data, strict=False)


def json_dumps(data, indent=2) -> str:
    """Serialize data to JSON string, sanitizing null bytes to prevent PostgreSQL errors.

    PostgreSQL TEXT columns reject null bytes (0x00) in UTF-8 encoding. This function
    sanitizes all strings in the data structure before JSON serialization to prevent
    asyncpg.exceptions.CharacterNotInRepertoireError.

    Args:
        data: The data to serialize
        indent: JSON indentation level (default: 2)

    Returns:
        JSON string with null bytes removed from all string values
    """
    # Sanitize null bytes before serialization to prevent PostgreSQL errors
    sanitized_data = sanitize_null_bytes(data)

    def safe_serializer(obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, bytes):
            try:
                decoded = obj.decode("utf-8")
                # Also sanitize decoded bytes
                return decoded.replace("\x00", "")
            except Exception:
                # TODO: this is to handle Gemini thought signatures, b64 decode this back to bytes when sending back to Gemini
                return base64.b64encode(obj).decode("utf-8")
        raise TypeError(f"Type {type(obj)} not serializable")

    return json.dumps(sanitized_data, indent=indent, default=safe_serializer, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Tool calls in prompt mode: the whole reply is one envelope, or it is text.
# Nothing is repaired. The arguments of native calls: tool_call_arguments.py
# ---------------------------------------------------------------------------

def _strip_one_code_fence(text: str) -> str:
    """Strip ONE optional code fence around the text.

    A fenced envelope is still a call: a model that puts its call in a
    ```json fence means the call. Anything else around the fence
    (prose before or after) is NOT stripped - the caller sees the
    whole reply and decides.
    """
    stripped = text.strip()
    # words on the fence's own line are prose too, and prose makes it a text reply
    if not re.match(r"```[\w+-]*[ \t]*(\r?\n|$)", stripped):
        return stripped
    # the opening fence, then the optional language tag
    lines = stripped.split("\n")
    if len(lines) < 2:
        return stripped
    # drop the opening fence line
    lines = lines[1:]
    # drop the closing fence line (the last non-empty line, if it is a fence)
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and lines[-1].strip() == "```":
        lines.pop()
    return "\n".join(lines).strip()


def _parse_strict_tool_call_envelope(text: str) -> dict | None:
    """Parse the text as ONE tool-call envelope, or return None.

    The text must be, after the surrounding whitespace and ONE optional
    code fence are stripped, exactly one JSON object with a "function"
    and a "params". Anything else - prose around it, a second envelope,
    a quote of an envelope - is not a tool call.
    """
    candidate_text = _strip_one_code_fence(text)
    if not candidate_text:
        return None
    try:
        candidate = parse_strictly(candidate_text)
    except ValueError:
        return None
    if not isinstance(candidate, dict):
        return None
    if "function" not in candidate or "params" not in candidate:
        return None
    # the envelope's shape: "function" is the call's NAME (a string) and
    # "params" is the call's ARGUMENTS (an object). A "function" that
    # is not a string, or a "params" that is not an object, is not a
    # tool call - the caller's code would fail on it later, and the
    # decision must be made HERE, where the envelope is read.
    if not isinstance(candidate.get("function"), str) or not candidate["function"].strip():
        return None
    if not isinstance(candidate.get("params"), dict):
        return None
    return candidate
