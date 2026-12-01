"""v0.16.42 R2S-4: secrets don't reach span attributes or events (reviewer-authored).

trace_method recorded every parameter of a traced function (repr of models included), and the request
middleware recorded the JSON body, so a provider's api_key, a Secret (plaintext when no encryption key is set),
environment-variable values and tokens reached the trace store. Secret-named parameters and keys are now
redacted, and so are secrets inside dicts, lists and pydantic models. log_attributes and log_event redact
by key as well.
"""

import contextlib
from typing import Optional

import pytest
from pydantic import BaseModel

CANARY = "canary-r2s4-value"


class _Provider(BaseModel):
    name: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None


class _Span:
    def __init__(self):
        self.attributes = {}
        self.events = []

    def set_attribute(self, key, value):
        self.attributes[key] = value

    def set_attributes(self, attributes):
        self.attributes.update(attributes)

    def add_event(self, name, attributes=None, timestamp=None):
        self.events.append((name, attributes))

    def set_status(self, *a, **k):
        pass

    def record_exception(self, *a, **k):
        pass


class _Tracer:
    def __init__(self):
        self.spans = []

    @contextlib.contextmanager
    def start_as_current_span(self, name):
        span = _Span()
        self.spans.append(span)
        yield span


@pytest.fixture
def traced(monkeypatch):
    import letta.otel.tracing as tracing

    tracer = _Tracer()
    monkeypatch.setattr(tracing, "_is_tracing_initialized", True)
    monkeypatch.setattr(tracing, "tracer", tracer)
    return tracing, tracer


@pytest.mark.parametrize(
    "name",
    ["api_key", "access_token", "password", "api_key_enc", "secrets", "env_vars", "headers", "client_secret", "Authorization", "x-api-key"],
)
def test_secret_names(name):
    from letta.otel.redact import is_secret_name

    assert is_secret_name(name)


@pytest.mark.parametrize("name", ["max_tokens", "tokens", "token_count", "name", "agent_id", "base_url", "secret_count_hint"])
def test_ordinary_names(name):
    from letta.otel.redact import is_secret_name

    assert not is_secret_name(name)


def test_nested_values_are_redacted():
    from letta.otel.redact import REDACTED, redact
    from letta.schemas.secret import Secret

    value = {
        "provider": {"name": "p", "api_key": CANARY},
        "items": [_Provider(name="q", api_key=CANARY)],
        "wrapped": Secret.model_construct(encrypted_value=CANARY),
    }
    out = redact(value)
    assert CANARY not in repr(out)
    assert out["provider"] == {"name": "p", "api_key": REDACTED}
    assert out["items"][0]["name"] == "q" and out["items"][0]["api_key"] == REDACTED
    assert out["wrapped"] == REDACTED


def test_trace_method_parameters(traced):
    tracing, tracer = traced

    @tracing.trace_method
    def create(self_, provider, api_key, max_tokens, env_vars):
        return "ok"

    assert create(object(), _Provider(name="p", api_key=CANARY, base_url="http://x"), CANARY, 512, {"K": CANARY}) == "ok"
    attributes = tracer.spans[0].attributes
    assert CANARY not in repr(attributes)
    assert attributes["parameter.api_key"] == "<redacted>"
    assert attributes["parameter.env_vars"] == "<redacted>"
    assert attributes["parameter.max_tokens"] == "512"
    assert "http://x" in attributes["parameter.provider"], "non-secret fields are still recorded"


def test_trace_method_secret_object_parameter(traced):
    from letta.schemas.secret import Secret

    tracing, tracer = traced

    @tracing.trace_method
    def store(self_, value):
        return None

    store(object(), Secret.model_construct(encrypted_value=CANARY))
    assert CANARY not in repr(tracer.spans[0].attributes)


def test_log_attributes_and_events(monkeypatch):
    import letta.otel.tracing as tracing

    span = _Span()
    monkeypatch.setattr(tracing.trace, "get_current_span", lambda: span)
    tracing.log_attributes({"api_key": CANARY, "model": "m"})
    tracing.log_event("e", {"request": {"headers": {"Authorization": CANARY}, "model": "m"}, "token": CANARY})
    assert CANARY not in repr(span.attributes) and CANARY not in repr(span.events)
    assert span.attributes["model"] == "m"
