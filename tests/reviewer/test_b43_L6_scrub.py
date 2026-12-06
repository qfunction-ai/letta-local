"""L6: the span-export scrubber closes two gaps.

E-1: EVERY exported attribute is scrubbed — events carried only
exception.message/exception.stacktrace through the message scrub, but
log_event records tool arguments and results on ordinary event
attributes, and those exported verbatim. A single helper now scrubs a
value: a str through the message scrub, a list or tuple of strings
element by element (returned as the same type), URL keys through
_url_for_span. Span attributes no longer skip non-str values.

E-2: userinfo shapes that slipped through — the authority cut assumed
the userinfo contained no '/', and JSON-escaped (backslash-slash) text
broke the '://' marker. A userinfo-tail sweep now runs on the whole
value BEFORE the token pass: for each '@' from the right, the zone
between the authority start and that '@' containing ':' (credentials)
cuts everything from the authority start to the '@' — unless the '@'
sits inside a query or fragment (after the first '?' or '#') and the
zone doesn't start with ':' (an 'h:8080/p?x=a@b' query remnant must
stay). Linear: find/rfind + slicing only, no regex backtracking.
"""

import time

import pytest
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.trace import SpanContext
from opentelemetry.trace.span import TraceFlags

from letta.otel.tracing import QueryScrubbingSpanExporter, _url_for_span


class _Inner:
    def __init__(self):
        self.spans = []

    def export(self, spans):
        self.spans.extend(spans)
        from opentelemetry.sdk.trace.export import SpanExportResult

        return SpanExportResult.SUCCESS


def _span(attrs=None, events=None):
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
        status=None,
        start_time=0,
        end_time=0,
        instrumentation_scope=None,
    )


def _export(span):
    inner = _Inner()
    QueryScrubbingSpanExporter(inner).export([span])
    return inner.spans


# --- E-1: every event attribute scrubbed; sequences kept as sequences ---


def test_event_args_tuple_and_scalars_scrubbed():
    """An event recording tool arguments (a tuple of strings with
    credentials), a URL attribute, and an int — the credentials never
    export, the tuple stays a tuple, the int is unchanged."""
    events = [
        Event(
            name="start_fetch_webpage_execution",
            attributes={"url": "https://user:PW@h/x?api_key=K", "args": ("https://u:P2@h/?t=1",), "n": 3},
            timestamp=0,
        )
    ]
    out = _export(_span(events=events))
    assert len(out) == 1
    exported = out[0].events[0].attributes
    flat = repr(exported)
    assert "PW" not in flat
    assert "K" not in flat
    assert "P2" not in flat
    assert isinstance(exported["args"], tuple)
    assert exported["n"] == 3


def test_event_url_key_scrubbed():
    events = [Event(name="e", attributes={"url": "https://u:PW2@h/x?api_key=K2"}, timestamp=0)]
    out = _export(_span(events=events))
    flat = repr(out[0].events[0].attributes)
    assert "PW2" not in flat
    assert "K2" not in flat


def test_span_attribute_list_is_scrubbed():
    """A span attribute holding a LIST of strings is scrubbed element by
    element (span attributes previously skipped non-str values)."""
    out = _export(_span(attrs={"tags": ["https://u:P3@h/?t=1", "plain"]}))
    got = out[0].attributes["tags"]
    assert isinstance(got, list)
    assert "P3" not in repr(got)
    assert got[1] == "plain"


def test_span_attribute_tuple_is_scrubbed():
    out = _export(_span(attrs={"tags": ("https://u:P4@h/?t=1",)}))
    got = out[0].attributes["tags"]
    assert isinstance(got, tuple)
    assert "P4" not in repr(got)


# --- E-2: the userinfo shapes that leaked ---


@pytest.mark.parametrize(
    "text, must_not_contain",
    [
        ("postgresql://user:pa/SECRETPW@host/db", ["SECRETPW"]),
        ("redis://:SECRET#PW@h", ["SECRET"]),
        ("redis://:ab?SECRET@h", ["SECRET"]),
        ("Error 1https://user:SECRETPW@h/x?token=T", ["SECRETPW", "T"]),
        ("see //user:SECRETPW@host/path", ["SECRETPW"]),
        ("https:\\/\\/user:SECRETPW@h\\/x?token=T", ["SECRETPW", "T"]),
    ],
)
def test_userinfo_shapes_scrubbed(text, must_not_contain):
    out = _export(_span(attrs={"error": text}))
    got = out[0].attributes["error"]
    for secret in must_not_contain:
        assert secret not in got, f"{secret!r} leaked from {text!r}: {got!r}"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("https://h/p?email=a@b.com", "https://h/p"),
        ("https://h:8080/p?x=a@b", "https://h:8080/p"),
        ("https://h:8080/p#a@b", "https://h:8080/p"),
        ("https://h/users/@me", "https://h/users/@me"),
        # L6d controls: the port and the path '@me' survive — digits+'@'
        # is a password only when the '@' is in the SAME zone as the ':'
        ("postgresql://h:5432/db?user=@me", "postgresql://h:5432/db"),
        ("https://h/users/@me?port=8080", "https://h/users/@me"),
    ],
)
def test_no_overscrubbing(text, expected):
    """Controls: an '@' inside a query or path must not trigger the
    userinfo cut; host and path survive (L6b adds the '#' variant)."""
    out = _export(_span(attrs={"error": text}))
    assert out[0].attributes["error"] == expected


# --- L6b: the sweep is linear over the WHOLE value; ports are not passwords ---


def test_l6b_stacktrace_tail_credentials_scrubbed():
    """The leaking 'for url:' line sits past the old 4096-char window —
    the sweep must run over the whole value."""
    text = "x " * 5000 + "for url: postgresql://u:pa/SECRETPW@h/db"
    out = _export(_span(attrs={"error": text}))
    got = out[0].attributes["error"]
    assert "SECRETPW" not in got
    assert "host" in got or "h/db" in got


def test_l6b_long_prefix_redis_under_half_second():
    """100k chars before the credentials: scrubbed AND fast."""
    import time

    text = "a" * 100000 + " redis://:SECRET#PW@h"
    exporter = QueryScrubbingSpanExporter.__new__(QueryScrubbingSpanExporter)
    start = time.monotonic()
    out = exporter._scrub_message(text)
    elapsed = time.monotonic() - start
    assert "SECRET" not in out
    assert elapsed < 0.5, f"scrub took {elapsed:.3f}s"


@pytest.mark.parametrize(
    "text",
    [
        "postgresql://user:ab?SECRET@h/db",
        "postgresql://user:ab#SECRET@h/db",
    ],
)
def test_l6b_port_vs_password_query_fragment_rows(text):
    """A zone whose ':' shapes like a port is not credentials: an '@'
    after '?' or '#' with a real credential zone still cuts — the
    username prefix and the password beginning must not survive."""
    out = _export(_span(attrs={"error": text}))
    got = out[0].attributes["error"]
    assert "SECRET" not in got
    assert ":ab" not in got
    assert got == "postgresql://h/db"


def test_plain_userinfo_url_control():
    """The classic shape keeps host and path with the userinfo gone."""
    out = _export(_span(attrs={"error": "https://u:p@h/x"}))
    assert out[0].attributes["error"] == "https://h/x"


def test_url_for_span_postgresql_row():
    """_url_for_span itself handles the password-contains-slash shape."""
    assert "SECRETPW" not in _url_for_span("postgresql://user:pa/SECRETPW@host/db")
    assert _url_for_span("postgresql://user:pa/SECRETPW@host/db") == "postgresql://host/db"


# --- L6d: digits before '@' are a password; colons after a port-only '@'
#     keep being classified (no exhausted latch) ---


@pytest.mark.parametrize(
    "text, must_not_contain",
    [
        # a port is digits + '/?#' only: digits + '@' is a password
        ("postgresql://user:12345@host/db", ["12345"]),
        # a later '@' in the same zone must still cut, even after a
        # port-only '@' already passed (the exhausted latch missed both)
        ("https://h:8080/p@u:pw@host/x", ["pw"]),
        ("//a:1/@x:secret@h/z", ["secret"]),
    ],
)
def test_l6d_digits_before_at_are_passwords_and_later_at_still_cuts(text, must_not_contain):
    out = _export(_span(attrs={"error": text}))
    got = out[0].attributes["error"]
    for secret in must_not_contain:
        assert secret not in got, f"{secret!r} leaked from {text!r}: {got!r}"


def test_l6d_url_for_span_digits_before_at_are_passwords():
    assert "12345" not in _url_for_span("postgresql://user:12345@host/db")
    assert "pw" not in _url_for_span("https://h:8080/p@u:pw@host/x")
    assert "secret" not in _url_for_span("//a:1/@x:secret@h/z")


def test_l6d_scrub_message_digits_before_at_are_passwords():
    exporter = QueryScrubbingSpanExporter.__new__(QueryScrubbingSpanExporter)
    assert "12345" not in exporter._scrub_message("postgresql://user:12345@host/db")
    assert "pw" not in exporter._scrub_message("https://h:8080/p@u:pw@host/x")
    assert "secret" not in exporter._scrub_message("//a:1/@x:secret@h/z")


# --- M1: the sweep stops at token boundaries; credentials are any ':'
#     zone not inside a path query (rule 4 replaces the port rule) ---


@pytest.mark.parametrize(
    "text, must_not_contain",
    [
        # the reviewer's rebuild repro: prose tokens — the sentence's
        # email must not be merged into the URL's zone
        ("postgresql://app:2024/Xy9SECRET@db/letta", ["Xy9SECRET"]),
        ('"//user:pw@host', ["pw"]),
        ("x=//user:pw@host", ["pw"]),
        ("//user:pw@host", ["pw"]),
        # the existing leak rows, re-pinned under the new rules
        # (rule 4: digits+'@' is a password; digits+'/' has no ?/# after
        # the zone's '/', so 'app:2024/…' cuts; ':SECRET#PW' has no zone
        # '/', so the '#' does not excuse it; 'h:8080/p@u:pw@host' cuts
        # at the first '@' after 'p' — chars before '@' are not '/')
        ("postgresql://user:12345@host/db", ["12345"]),
        ("postgresql://u:pa/SECRETPW@host/db", ["SECRETPW"]),
        ("postgresql://user:ab?SECRET@h/db", ["SECRET"]),
        ("redis://:SECRET#PW@h", ["SECRET"]),
        ("https://h:8080/p@u:pw@host/x", ["pw"]),
    ],
)
def test_m1_token_boundary_and_rule4_rows_cut(text, must_not_contain):
    out = _export(_span(attrs={"error": text}))
    got = out[0].attributes["error"]
    for secret in must_not_contain:
        assert secret not in got, f"{secret!r} leaked from {text!r}: {got!r}"


@pytest.mark.parametrize(
    "text",
    [
        # the rebuild repro must stay WHOLE: the email is its own token
        # (zone reset at whitespace) and 'me@corp.com' has no authority
        "see https://example.com/docs at 10:30 or email me@corp.com",
        "https://h/users/@me",
        "https://h:8080/users/@me",
    ],
)
def test_m1_unchanged_rows(text):
    out = _export(_span(attrs={"error": text}))
    assert out[0].attributes["error"] == text


@pytest.mark.parametrize(
    "url, must_contain",
    [
        # a query '@' after the zone's path slash: rule 4 rejects the
        # zone (no cut), the query strip keeps the host
        ("https://calendar.example/ev?start=2026-12-06T10:30:00Z&organizer=ops@corp.com", "calendar.example"),
        # a query '@' with NO path slash in the zone ('h:8080' + '?x=a@b'):
        # with no '/' the '#'/'?' is a query on the authority itself
        ("https://h:8080/p?x=a@b", "https://h:8080/p"),
    ],
)
def test_m1_host_kept_through_url_for_span(url, must_contain):
    got = _url_for_span(url)
    assert must_contain in got, f"{must_contain!r} lost from {url!r}: {got!r}"


def test_m1_empty_host_drops_the_userinfo():
    """An empty host does not keep the userinfo: dropping 'u:p@' from
    'https://u:p@/x' leaves 'https:///x' — no host is named either way,
    so the credentials go. Removing the cut fails this test."""
    exporter = QueryScrubbingSpanExporter.__new__(QueryScrubbingSpanExporter)
    assert exporter._scrub_message("https://u:p@/x") == "https:///x"
    assert exporter._scrub_message("//user:pw@/x") == "///x"


def test_m1_prose_wall_300k_under_half_second():
    """The prose wall: every token boundary resets, so the sweep must
    stay linear on the sentence the reviewer reproduced."""
    import time

    text = "see https://a/b at 10:30 or e@c.d " * 10000  # 300k chars
    exporter = QueryScrubbingSpanExporter.__new__(QueryScrubbingSpanExporter)
    start = time.monotonic()
    exporter._scrub_message(text)
    elapsed = time.monotonic() - start
    assert elapsed < 0.5, f"scrub took {elapsed:.3f}s on the 300k prose wall"


# --- linear timing: the hostile shapes at ~200k characters ---


@pytest.mark.parametrize(
    "text",
    [
        "a:" * 100000 + "@",
        "/" * 200000,
        "@" * 200000,
        ":/@" * 70000,
        "https://" * 25000,
        # L6c: port-heavy walls (each '@' re-walking the ':' list was
        # quadratic — 72 s at 80k chars before the pointer fix)
        "http://" + ":1/" * 60000 + "@" * 60000,
        "//" + ":80/" * 50000 + "@x/" * 50000,
        "://" + ":99999?" * 40000 + "@" * 40000,
        "://a" + ":1/" * 60000 + "@",
    ],
)
def test_scrub_is_linear_on_hostile_shapes(text):
    exporter = QueryScrubbingSpanExporter.__new__(QueryScrubbingSpanExporter)
    start = time.monotonic()
    exporter._scrub_message(text)
    elapsed = time.monotonic() - start
    assert elapsed < 0.5, f"scrub took {elapsed:.3f}s on a {len(text)}-char hostile shape"


# --- M4b: no per-'@' rescans — the walls at 640k characters ---


@pytest.mark.parametrize(
    "text",
    [
        "https://h/" + "x@" * 320000,
        "https://h/p?" + "a@" * 320000,
        "https://h:1/" + "@x/" * 213000,
        "https://h/" + "/@" * 320000,
    ],
)
def test_scrub_is_linear_on_at_run_walls_at_640k(text):
    """Each '@' that does not cut must be judged in O(1): a query flag
    set as the scan passes (no find back-walk) and a precomputed
    next-stop table (no forward find and no slice)."""
    exporter = QueryScrubbingSpanExporter.__new__(QueryScrubbingSpanExporter)
    start = time.monotonic()
    exporter._scrub_message(text)
    elapsed = time.monotonic() - start
    assert elapsed < 0.5, f"scrub took {elapsed:.3f}s on a {len(text)}-char @-run wall"


def test_m4b_exporter_row_first_at_cut_later_at_still_strips():
    """End to end through _scrub_message: the first '@' cuts the zone
    'h:8080/p' (its ':' is credentials under rule 4), the rest of the
    text keeps scanning; the remaining 'u:pw@host/x' loses its
    userinfo at the _url_for_span stage inside the message scrub —
    'pw' must never export."""
    exporter = QueryScrubbingSpanExporter.__new__(QueryScrubbingSpanExporter)
    out = exporter._scrub_message("https://h:8080/p@u:pw@host/x")
    assert "pw" not in out
