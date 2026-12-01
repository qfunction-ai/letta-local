"""Redaction for span attributes and events (v0.16.42 R2S-4).

trace_method records every parameter of a traced function, and the request middleware records the JSON
body. A provider's api_key, a Secret (which holds plaintext when no encryption key is set), environment
variable values and tokens ended up in the trace store. Values are now redacted by parameter or key name,
and inside dicts, lists and pydantic models, before they become span attributes.
"""

import itertools
import re

REDACTED = "<redacted>"
_MAX_DEPTH = 6
_MAX_ITEMS = 100

_SECRET_NAME = re.compile(
    r"(?:^|_)(?:api_key|apikey|access_key|secret_key|secret|secrets|token|access_token|refresh_token|auth_token|id_token"
    r"|password|passwd|authorization|credential|credentials|private_key|client_secret|bearer)$"
    r"|_enc$"
    r"|^(?:env_vars|environment_variables|tool_exec_environment_variables|secrets_json|headers|custom_headers)$",
    re.IGNORECASE,
)


def is_secret_name(name) -> bool:
    return isinstance(name, str) and _SECRET_NAME.search(name.replace("-", "_")) is not None


def redact(value, _depth=0):
    """A copy of value with secret-named keys and Secret objects replaced. Plain values are returned as they are."""
    from pydantic import BaseModel

    from letta.schemas.secret import Secret

    if _depth > _MAX_DEPTH:
        return "<…>"
    if isinstance(value, Secret):
        return REDACTED
    if isinstance(value, BaseModel):
        out = {"__type__": type(value).__name__}
        for name in type(value).model_fields:
            out[name] = REDACTED if is_secret_name(name) else redact(getattr(value, name, None), _depth + 1)
        return out
    if isinstance(value, dict):
        return {k: (REDACTED if is_secret_name(k) else redact(v, _depth + 1)) for k, v in itertools.islice(value.items(), _MAX_ITEMS)}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [redact(v, _depth + 1) for v in itertools.islice(value, _MAX_ITEMS)]
    return value


def redact_param(name, value):
    """Redact a named value: the whole value when the name is secret-like, else whatever is secret inside it."""
    return REDACTED if is_secret_name(name) else redact(value)
