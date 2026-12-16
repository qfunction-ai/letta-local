"""The span exporter scrubs unconditionally: no '?' gate, scheme-generic
URL tokens (userinfo/query/fragment stripped via _url_for_span), a
'='-token pass for scheme-less shapes, and every string attribute
(parameter.* included) goes through the message scrub. Tests drive
export() with a fake inner exporter."""

from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.trace import SpanContext, Status, StatusCode
from opentelemetry.trace.span import TraceFlags

from letta.otel.tracing import QueryScrubbingSpanExporter, _url_for_span


class _Inner:
    """Fake inner exporter: records the spans it is given."""

    def __init__(self):
        self.spans = []

    def export(self, spans):
        self.spans.extend(spans)
        from opentelemetry.sdk.trace.export import SpanExportResult

        return SpanExportResult.SUCCESS


def _span(attrs=None, events=None, status=None):
    ctx = SpanContext(
        trace_id=0x11111111111111111111111111111111,
        span_id=0x2222222222222222,
        is_remote=False,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )
    return ReadableSpan(
        name="s",
        context=ctx,
        parent=None,
        resource=None,
        attributes=attrs or {},
        events=events or [],
        links=(),
        kind=None,
        status=status,
        start_time=0,
        end_time=0,
        instrumentation_scope=None,
    )


def _export(span):
    inner = _Inner()
    exporter = QueryScrubbingSpanExporter(inner)
    exporter.export([span])
    return inner.spans


def test_userinfo_without_query_is_stripped():
    """'… for url: https://user:tok@host/p' has no '?': the old '?' gate
    exported it as-is; the userinfo must be gone."""
    msg = "Connection error for url: https://user:tok@host/p"
    out = _export(_span(events=[Event(name="exception", attributes={"exception.message": msg}, timestamp=0)]))
    text = str(out[0].events[0].attributes)
    assert "tok" not in text and "user:tok" not in text
    assert "https://host/p" in text


def test_fragment_token_is_stripped():
    """'…/cb#access_token=…' has no '?': the fragment must be gone."""
    msg = "redirected to https://host/cb#access_token=abc"
    out = _export(_span(events=[Event(name="exception", attributes={"exception.stacktrace": msg}, timestamp=0)]))
    text = str(out[0].events[0].attributes)
    assert "access_token=abc" not in text
    assert "https://host/cb" in text


def test_postgresql_userinfo_in_exception_message():
    """A connection string with userinfo in an exception message:
    scheme-generic token rule strips it."""
    msg = "could not connect to postgresql://user:pass@db/x: server closed"
    out = _export(_span(events=[Event(name="exception", attributes={"exception.message": msg}, timestamp=0)]))
    text = str(out[0].events[0].attributes)
    assert "pass" not in text
    assert "postgresql://db/x" in text


def test_status_description_without_question_mark():
    """status.description scrubbed even without a '?' in it."""
    desc = "Failed: amqp://u:p@h/v refused"
    out = _export(_span(status=Status(StatusCode.ERROR, desc)))
    assert out[0].status.description == "Failed: amqp://h/v refused"


def test_parameter_url_attribute_is_scrubbed():
    """A plain string parameter (not a _URL_KEYS key) goes through the
    message scrub."""
    out = _export(_span(attrs={"parameter.url": "https://u:p@h/x?token=t"}))
    text = str(out[0].attributes.get("parameter.url"))
    assert ":p@" not in text and "token=t" not in text
    assert out[0].attributes.get("parameter.url") == "https://h/x"


def test_scheme_less_token_with_equals_is_stripped():
    """host:port/path?key=v inside a longer string: the '='-token pass
    strips ?… (and #…)."""
    msg = "dial tcp 10.0.0.5:5432/db?password=x failed"
    out = _export(_span(attrs={"parameter.detail": msg}))
    text = out[0].attributes.get("parameter.detail")
    assert "password=x" not in text
    assert "?password" not in text


def test_harmless_message_unchanged_and_span_not_rebuilt():
    """A message with nothing URL-shaped: the span is NOT rebuilt (the
    same object identity comes back) and the text is unchanged."""
    msg = "all systems nominal"
    span = _span(events=[Event(name="exception", attributes={"exception.message": msg}, timestamp=0)])
    out = _export(span)
    assert out[0] is span
    assert out[0].events[0].attributes["exception.message"] == msg


def test_two_megabyte_slash_string_is_linear(monkeypatch):
    """A 2 MB 'a/'-run (the quadratic-backtracking PoC shape) must pass
    through export() in under 1 s: the scheme-less pass is a linear
    split, not a backtracking regex. RED at 61e5b2a1 (the '='-token
    regex there is roughly cubic on this input)."""
    import time

    from letta.otel.tracing import QueryScrubbingSpanExporter

    value = "a/" * (1024 * 1024)  # 2 MB
    span = _span(attrs={"parameter.detail": value})
    inner = _Inner()
    exporter = QueryScrubbingSpanExporter(inner)
    start = time.monotonic()
    exporter.export([span])
    elapsed = time.monotonic() - start
    assert elapsed < 1.0, f"export() took {elapsed:.2f}s on a 2 MB slash string"
    assert inner.spans[0] is span  # nothing URL-shaped: unchanged, not rebuilt


def test_two_megabyte_base64_like_is_linear(monkeypatch):
    """A 2 MB base64-like blob (letters/digits/slashes, no '=') through
    export() in under 1 s."""
    import string
    import time

    from letta.otel.tracing import QueryScrubbingSpanExporter

    alphabet = string.ascii_letters + string.digits + "/+"
    reps = (1024 * 1024 * 2) // len(alphabet)
    value = (alphabet * reps)[: 1024 * 1024 * 2]
    span = _span(attrs={"parameter.blob": value})
    inner = _Inner()
    exporter = QueryScrubbingSpanExporter(inner)
    start = time.monotonic()
    exporter.export([span])
    elapsed = time.monotonic() - start
    assert elapsed < 1.0, f"export() took {elapsed:.2f}s on a 2 MB blob"
    assert inner.spans[0] is span


def test_two_megabyte_letters_only_is_linear(monkeypatch):
    """A 2 MB run of scheme characters (letters, no '/', no '?'): the
    bounded scheme ({0,31} + a start anchor) cannot backtrack through it.
    RED at a5d1f850 (the unbounded '* ' scheme walked every start
    position — hours on this input)."""
    import time

    from letta.otel.tracing import QueryScrubbingSpanExporter

    value = "a" * (1024 * 1024 * 2)
    span = _span(attrs={"parameter.digest": value})
    inner = _Inner()
    exporter = QueryScrubbingSpanExporter(inner)
    start = time.monotonic()
    exporter.export([span])
    elapsed = time.monotonic() - start
    assert elapsed < 1.0, f"export() took {elapsed:.2f}s on 2 MB of letters"
    assert inner.spans[0] is span


def test_two_megabyte_scheme_char_run_is_linear(monkeypatch):
    """A 2 MB run of scheme-alphabet characters ('qz.1+' repeated): must
    not trigger quadratic scheme matching."""
    import time

    from letta.otel.tracing import QueryScrubbingSpanExporter

    value = "qz.1+" * 400_000
    span = _span(attrs={"parameter.tokenish": value})
    inner = _Inner()
    exporter = QueryScrubbingSpanExporter(inner)
    start = time.monotonic()
    exporter.export([span])
    elapsed = time.monotonic() - start
    assert elapsed < 1.0, f"export() took {elapsed:.2f}s on 2 MB of scheme chars"
    assert inner.spans[0] is span


def test_uppercase_scheme_is_matched():
    """HTTPS:// and PostgreSQL:// are matched too (IGNORECASE)."""
    msg = "failed: HTTPS://u:p@h/x and PostgreSQL://admin:secret@db/y"
    out = _export(_span(events=[Event(name="exception", attributes={"exception.message": msg}, timestamp=0)]))
    text = str(out[0].events[0].attributes)
    assert ":p@" not in text and ":secret@" not in text
    assert "HTTPS://h/x" in text and "PostgreSQL://db/y" in text


def test_url_for_span_empty_user_still_strips_password():
    """':pass@h' inside a scheme url: _url_for_span handles the empty
    user."""
    assert _url_for_span("redis://:pass@h:6379/0") == "redis://h:6379/0"
    assert _url_for_span("wss://u:p@h/x?q=1") == "wss://h/x"
