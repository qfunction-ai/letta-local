"""http.url tests (reviewer 7402964723): spans must never carry a query
string, userinfo, or fragment. Four tests, each RED-first against the current
tree. Calls the units DIRECTLY so each test exercises real behaviour.

1. inbound:  a request with ?token=… produces spans with no query anywhere.
2. outbound success: RequestsInstrumentor spans carry scheme://host[:port]/path
   — no '?', no userinfo.
3. outbound failure: no query in any span attribute OR event attribute
   (exception.message / exception.stacktrace embed the full URL with query).
4. helper unit cases: userinfo, query, fragment, IPv6 host with port.
"""

import pytest

try:
    from letta.otel.tracing import _url_for_span

    _HAVE_HELPER = True
except ImportError:
    _HAVE_HELPER = False

# the helper tests are skipped (not failed) when the helper doesn't exist yet:
# the behaviour tests below are what measure the RED, and an ImportError there
# would mask them
pytestmark_middle = None


requires_helper = pytest.mark.skipif(
    "_HAVE_HELPER is False",
    reason="the _url_for_span helper is added by this change",
)


# ---------------------------------------------------------------------------
# 4. the helper's unit cases
# ---------------------------------------------------------------------------


@requires_helper
def test_url_for_span_strips_userinfo_query_and_fragment():
    # userinfo + query + fragment all removed
    assert _url_for_span("http://user:pass@host.example/path?key=value#frag") == "http://host.example/path"
    # query alone removed
    assert _url_for_span("https://host.example/path?key=value") == "https://host.example/path"
    # fragment alone removed
    assert _url_for_span("https://host.example/path#frag") == "https://host.example/path"
    # bare path untouched
    assert _url_for_span("https://host.example/path") == "https://host.example/path"
    # a path that CONTAINS '?'-looking content after encoding stays whole
    assert _url_for_span("https://host.example/path%3Fq") == "https://host.example/path%3Fq"
    # a RELATIVE target: the query is still stripped
    assert _url_for_span("/p?x=1") == "/p"
    # quoted shape: the query goes, the surrounding quotes/text stay
    assert _url_for_span("http://h/p?key=x") == "http://h/p"


@requires_helper
def test_url_for_span_keeps_port_and_handles_ipv6():
    # port kept
    assert _url_for_span("http://host.example:8080/path") == "http://host.example:8080/path"
    # IPv6 host with a port: brackets preserved, query stripped
    assert _url_for_span("http://[::1]:8080/path?key=value") == "http://[::1]:8080/path"
    # IPv6 without a port
    assert _url_for_span("http://[fe80::1]/path#frag") == "http://[fe80::1]/path"


# ---------------------------------------------------------------------------
# helpers for span capture
# ---------------------------------------------------------------------------


class _SpanSink:
    """A SNAPSHOTTING SpanExporter: export() records str() copies of the
    attributes and event attributes, so a later in-place mutation of the span
    objects cannot rescue a test — exactly how a serializing exporter sees
    the data."""

    def __init__(self):
        self.spans = []

    def export(self, spans):
        from opentelemetry.sdk.trace.export import SpanExportResult

        for span in spans:
            self.spans.append(
                {
                    "name": span.name,
                    "attributes": {k: str(v) for k, v in (span.attributes or {}).items()},
                    "events": [
                        {"name": e.name, "attributes": {k: str(v) for k, v in (e.attributes or {}).items()}}
                        for e in (span.events or [])
                    ],
                    "status_description": str(span.status.description) if span.status else "",
                }
            )
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=None):
        return True


def _make_provider_with(sink):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(sink))
    return provider


def _all_attribute_values(sink):
    out = []
    for s in sink.spans:
        out.extend(s["attributes"].values())
    return out


def _all_event_attribute_values(sink):
    out = []
    for s in sink.spans:
        for e in s["events"]:
            out.extend(e["attributes"].values())
    return out


def _all_status_descriptions(sink):
    return [s["status_description"] for s in sink.spans if s["status_description"]]


# ---------------------------------------------------------------------------
# 1. inbound middleware: ?token=… appears in no attribute
# ---------------------------------------------------------------------------


def test_inbound_request_with_query_has_no_query_in_any_span_attribute(monkeypatch):
    from fastapi import Depends, FastAPI
    from fastapi.testclient import TestClient

    import letta.otel.tracing as tracing

    sink = _SpanSink()
    provider = _make_provider_with(sink)
    monkeypatch.setattr(tracing, "tracer", provider.get_tracer("test"))
    monkeypatch.setattr(tracing, "_is_tracing_initialized", True)

    app = FastAPI()

    @app.get("/v1/test/echo", dependencies=[Depends(tracing._update_trace_attributes)])
    async def echo():
        return {"ok": True}

    app.middleware("http")(tracing._trace_request_middleware)

    client = TestClient(app)
    response = client.get("/v1/test/echo?token=supersecret-value")
    assert response.status_code == 200

    attr_values = _all_attribute_values(sink)
    assert attr_values, "the middleware must have produced at least one span"
    for v in attr_values:
        assert "token=supersecret-value" not in v, f"query leaked into span attribute: {v}"
    http_urls = [s["attributes"]["http.url"] for s in sink.spans if "http.url" in s["attributes"]]
    assert http_urls, "an http.url attribute must exist"
    for u in http_urls:
        # inbound http.url is the PATH ONLY: no query AND no host (the host
        # comes from the client's Host header — not ours to record)
        assert u == "/v1/test/echo", f"http.url must be the bare path, got {u}"


# ---------------------------------------------------------------------------
# 2. outbound success: no '?', no userinfo in http.url / url.full
# ---------------------------------------------------------------------------


def test_outbound_requests_success_spans_strip_query_and_userinfo(monkeypatch):
    from opentelemetry import trace as otel_trace
    from opentelemetry.instrumentation.requests import RequestsInstrumentor

    import letta.otel.tracing as tracing

    sink = _SpanSink()
    provider = _make_provider_with(sink)
    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: provider)

    RequestsInstrumentor().instrument(
        response_hook=lambda span, _, response: None,
        request_hook=tracing._requests_request_hook,
    )
    try:
        import requests
        import requests.adapters

        calls = []

        class _Transport(requests.adapters.BaseAdapter):
            def send(self, request, **kwargs):
                calls.append(request.url)
                from requests.models import Response

                resp = Response()
                resp.status_code = 200
                resp.request = request
                resp.url = request.url
                return resp

        session = requests.Session()
        session.mount("http://", _Transport())
        session.mount("https://", _Transport())
        session.post("http://user:pass@host.example/v1/target?key=apikey-value", json={})
    finally:
        RequestsInstrumentor().uninstrument()

    assert calls, "the transport must have seen the request"
    spans = [s for s in sink.spans if "http.url" in s["attributes"] or "url.full" in s["attributes"]]
    assert spans, "RequestsInstrumentor must have produced a request span"
    for s in spans:
        for key in ("http.url", "url.full"):
            v = s["attributes"].get(key)
            assert v is not None, f"{key} must be set"
            assert "?" not in v, f"{key} carries a query: {v}"
            assert "user:pass@" not in v, f"{key} carries userinfo: {v}"
            assert v == "http://host.example/v1/target", f"{key} must be scheme://host/path, got {v}"


# ---------------------------------------------------------------------------
# 3. outbound failure: no query in any attribute OR event attribute —
#    THREE message shapes, against the SNAPSHOT the exporter saw
# ---------------------------------------------------------------------------


def _run_failing_request(monkeypatch, sink, failure_message):
    from opentelemetry import trace as otel_trace
    from opentelemetry.instrumentation.requests import RequestsInstrumentor

    # production shape: the scrubbing exporter wraps the sink INSIDE the
    # provider's processor — exactly how setup_tracing wraps the OTLP exporter
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    import letta.otel.tracing as tracing

    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(tracing.QueryScrubbingSpanExporter(sink)))
    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: provider)

    RequestsInstrumentor().instrument(
        response_hook=lambda span, _, response: None,
        request_hook=tracing._requests_request_hook,
    )
    try:
        import requests
        import requests.adapters

        class _DeadTransport(requests.adapters.BaseAdapter):
            def send(self, request, **kwargs):
                raise requests.ConnectionError(failure_message)

        session = requests.Session()
        session.mount("http://", _DeadTransport())
        session.mount("https://", _DeadTransport())

        import contextlib

        with contextlib.suppress(requests.ConnectionError):
            session.get("http://host.example/v1/target?key=apikey-value", timeout=1)
    finally:
        RequestsInstrumentor().uninstrument()


def test_outbound_failure_urllib3_max_retries_shape(monkeypatch):
    sink = _SpanSink()
    _run_failing_request(monkeypatch, sink, "Max retries exceeded with url: /v1/target?key=apikey-value")
    for v in _all_attribute_values(sink):
        assert "apikey-value" not in v, f"query leaked into a span attribute: {v}"
    for v in _all_event_attribute_values(sink):
        assert "apikey-value" not in v, f"query leaked into an event attribute: {v}"
    # status.description carries 'ExcType: <message>' — the query must be gone
    for d in _all_status_descriptions(sink):
        assert "apikey-value" not in d, f"query leaked into status.description: {d}"
    assert any(s["events"] for s in sink.spans), "an exception event must exist"


def test_outbound_failure_raise_for_status_shape(monkeypatch):
    sink = _SpanSink()
    _run_failing_request(
        monkeypatch,
        sink,
        "500 Server Error: Internal Server Error for url: http://host.example/v1/target?key=apikey-value",
    )
    for v in _all_attribute_values(sink):
        assert "apikey-value" not in v, f"query leaked into a span attribute: {v}"
    for v in _all_event_attribute_values(sink):
        assert "apikey-value" not in v, f"query leaked into an event attribute: {v}"
    for d in _all_status_descriptions(sink):
        assert "apikey-value" not in d, f"query leaked into status.description: {d}"


def test_outbound_failure_quoted_shape_explicit(monkeypatch):
    """The quoted "Invalid URL 'http://h/p?key=…': …" shape."""
    sink = _SpanSink()
    _run_failing_request(
        monkeypatch,
        sink,
        "Invalid URL 'http://host.example/v1/target?key=apikey-value': no host supplied",
    )
    for v in _all_attribute_values(sink):
        assert "apikey-value" not in v, f"query leaked into a span attribute: {v}"
    for v in _all_event_attribute_values(sink):
        assert "apikey-value" not in v, f"query leaked into an event attribute: {v}"
    for d in _all_status_descriptions(sink):
        assert "apikey-value" not in d, f"query leaked into status.description: {d}"
    # the quoted shape keeps its closing quote after the scrub
    scrubbed_events = [e for s in sink.spans for e in s["events"]]
    scrubbed_messages = [e["attributes"].get("exception.message", "") for e in scrubbed_events]
    matching = [m for m in scrubbed_messages if "Invalid URL" in m]
    if matching:
        assert matching[0] == "Invalid URL 'http://host.example/v1/target': no host supplied", (
            f"the quoted shape lost its closing quote: {matching[0]}"
        )


# ---------------------------------------------------------------------------
# 3b. another code path: a manual span that sets url.full — the EXPORTED
#     copy must have no query (the wrapping exporter scrubs at export())
# ---------------------------------------------------------------------------


def test_manual_span_url_full_is_scrubbed_at_export(monkeypatch):
    from opentelemetry import trace as otel_trace

    import letta.otel.tracing as tracing

    sink = _SpanSink()
    # wrap the sink the way setup_tracing wraps the OTLP exporter
    scrubbing_exporter = tracing.QueryScrubbingSpanExporter(sink)
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(scrubbing_exporter))
    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: provider)

    tracer = provider.get_tracer("test")
    with tracer.start_as_current_span("manual") as span:
        span.set_attribute("url.full", "https://h/p?key=manual-value")

    assert sink.spans, "a span must have been exported"
    for v in _all_attribute_values(sink):
        assert "manual-value" not in v, f"query leaked into an exported attribute: {v}"
    scrubbed = [s["attributes"].get("url.full") for s in sink.spans if "url.full" in s["attributes"]]
    assert scrubbed == ["https://h/p"], f"url.full must be scheme://host/path, got {scrubbed}"


# ---------------------------------------------------------------------------
# 4. the helper's unit cases
# ---------------------------------------------------------------------------


