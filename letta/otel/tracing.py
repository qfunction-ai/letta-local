import asyncio
import inspect
import itertools
import json
import re
import time
from functools import wraps
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from letta.log import get_logger
from letta.otel.resource import get_resource, is_pytest_environment
from letta.settings import settings

# The SDK and exporter imports (OTLPSpanExporter, RequestsInstrumentor,
# TracerProvider, BatchSpanProcessor) are NOT module-level: opentelemetry
# 1.46's sdk.logs runs a resource-detector thread pool at import time
# (a class-body Resource.create in sdk/logs/__init__), and the sandboxed
# tool subprocess imports this module through letta.utils under the
# seccomp fork block — a module-level import would kill every sandboxed
# tool whose script takes agent_state. They load inside setup_tracing(),
# the only place they are used; server behaviour with tracing configured
# is unchanged because setup imports them on first use.

logger = get_logger(__name__)  # TODO: set up logger config for this
tracer = trace.get_tracer(__name__)


def _cut_userinfo(value: str) -> str:
    """The userinfo-tail sweep for leaked-credential shapes, linear over
    the WHOLE value.

    One left-to-right pass. The four rules (all O(1) per zone with
    running flags):

    1. The ZONE ends at whitespace, '"', "'", '`', '<' or '>' — the
       authority resets there (prose 'see https://example.com/docs at
       10:30 or email me@corp.com' must not merge the sentence into one
       zone and rewrite the email's domain).
    2. An AUTHORITY starts at '://', or at '//' following the start of
       text, whitespace, a quote, '=', ',', '(', '[' or '{'.
    3. An '@' directly after '/' is a PATH ('/@me'), never a userinfo.
    4. A zone is CREDENTIALS iff it contains ':' and has no '?' or '#'
       after a '/' inside the zone. There is no separate port rule: a
       port's ':' fails rule 4 by itself ('h:8080/p?x=a@b' — the '?'
       comes after the zone's '/'; 'user:12345@' has no '?'/'#' after a
       '/', so it cuts), and digits+'@' is a password because it too
       fails rule 4.

    Each '@' is judged in O(1): its zone (authority start → '@') holds
    a non-port ':' (rule 4), the '@' is not directly after the zone's
    '/' (rule 3), and a non-empty host must follow the '@' up to the
    next '/'. Cut ranges are collected, then the output is built once
    (a cut removes authority-start → '@' inclusive, and the ://@ → ://
    and //@ → // collapse drops the leftover '@').

    This catches shapes the old first-slash authority cut missed: a
    password containing '/' (postgresql://u:pa/SECRETPW@h/db), a
    scheme-less '//user:pass@host', JSON-escaped text (the caller
    unescapes backslash-slash first), and credentials at any offset —
    exception stacktraces routinely run past 4k and the leaking
    '…for url: …' line sits at the END.

    Linearity: each ':' is classified at most twice. The scan keeps a
    POINTER into the colon list and a REMEMBERED first-credential-colon
    for the current zone. A ':' whose digits run up to the current '@'
    is a port for that '@' only — it is re-checked once at the next
    '@' (where the digit run must end at the new boundary) and then
    memoised. Port-only zones ('http://' + ':1/' * n + '@' * n) thus
    advance the pointer monotonically: O(n) total, no re-walk.
    """
    n = len(value)
    # precompute, in ONE right-to-left pass: for each position, the
    # index of the next '/', whitespace, quote, backtick or angle
    # bracket after it — or n (the end). The host after a cut position
    # is non-empty iff next_stop[pos] > pos, with no slice and no
    # forward find.
    _STOPS = set(" \t\n\r\"'`<>")
    next_stop = [n] * (n + 1)
    nxt = n
    for j in range(n - 1, -1, -1):
        next_stop[j] = nxt
        ch_j = value[j]
        if ch_j == "/" or ch_j in _STOPS:
            nxt = j
    authority_start = -1  # nearest authority start at or before i
    zone_path_slash = -1  # the last '/' INSIDE the current zone (after
    # the authority start) — a '?' or '#' after it is a path query, and
    # a zone holding one is a path remnant, not credentials
    zone_query_after_slash = False  # a '?' or '#' was seen after the
    # zone's last '/': set as the scan passes, cleared when a new '/'
    # arrives or the zone resets — read instead of calling find
    colon_positions = []  # ':' positions since authority_start
    colon_ptr = 0  # next ':' in colon_positions not yet classified
    # classification of colons up to colon_ptr: True = credential
    classified = []
    # remembered result: the first credential ':' found in the current
    # zone — reused by later '@' until a cut or a new authority resets
    first_cred_colon = None
    cuts = []  # (start, at) ranges to remove, '@' inclusive
    i = 0
    while i < n:
        ch = value[i]
        if ch == ":" and i + 2 < n and value[i + 1] == "/" and value[i + 2] == "/":
            authority_start = i + 3
            zone_path_slash = -1
            zone_query_after_slash = False
            colon_positions = []
            colon_ptr = 0
            classified = []
            first_cred_colon = None
            i += 3
            continue
        if ch == "/" and i + 1 < n and value[i + 1] == "/":
            prev = value[i - 1] if i > 0 else " "
            # an authority starts at '//' following the start of text,
            # whitespace, a quote, '=', ',', '(', '[' or '{'
            if authority_start != i + 2 and (i == 0 or prev in " \t\n\r\"'`=,([{"):
                authority_start = i + 2
                zone_path_slash = -1
                zone_query_after_slash = False
                colon_positions = []
                colon_ptr = 0
                classified = []
                first_cred_colon = None
                i += 2
                continue
        if authority_start != -1:
            if ch == "/" and i > authority_start:
                zone_path_slash = i
                zone_query_after_slash = False
            elif ch == "?" or ch == "#":
                if zone_path_slash != -1:
                    zone_query_after_slash = True
            elif ch == " " or ch == "\t" or ch == "\n" or ch == "\r" or ch == '"' or ch == "'" or ch == "`" or ch == "<" or ch == ">":
                # the zone ends at a token boundary: reset the authority
                authority_start = -1
                zone_path_slash = -1
                zone_query_after_slash = False
                colon_positions = []
                colon_ptr = 0
                classified = []
                first_cred_colon = None
        if ch == ":":
            colon_positions.append(i)
        elif ch == "@" and authority_start != -1:
            if first_cred_colon is not None:
                cred_colon = first_cred_colon
            else:
                # rule 4 first: if a '?' or '#' was seen after the zone's
                # last '/', this zone is a path query remnant — no colon
                # in it is credentials, and no port-vs-password question
                # even arises. The classification below only runs for
                # zones rule 4 does not already reject.
                in_path_query = zone_query_after_slash and zone_path_slash != -1
                cred_colon = None
                if not in_path_query:
                    # classify colons from the pointer up to the current
                    # '@'. EVERY non-classified ':' in a zone rule 4
                    # accepts is a credential ':' — digits before '@'
                    # are a password (a port's ':' fails rule 4 via the
                    # zone's '?/#', and a bare digits+'/' colon like
                    # 'app:2024/…' has its '?' check later in the zone;
                    # within a rule-4-accepted zone there is no port).
                    while colon_ptr < len(colon_positions):
                        cp = colon_positions[colon_ptr]
                        if cp < i:
                            classified.append(True)
                            first_cred_colon = cp
                            cred_colon = cp
                            break
                        break
            if cred_colon is not None:
                # rule 4 (via the flag): the zone is credentials iff it
                # contains ':' and has no '?' or '#' after a '/' inside
                # the zone (a path query remnant like 'h:8080/p?x=a@b'
                # is not credentials; with NO '/' in the zone, a '?'/'#'
                # is a query on the authority itself — the flag stays
                # False and 'redis://:SECRET#PW@h' still cuts).
                # rule 3: an '@' DIRECTLY after '/' is a path ('/@me',
                # '/users/@me') — the character before the '@' is '/'.
                in_path_query = zone_query_after_slash and zone_path_slash != -1
                direct_after_slash = i > 0 and value[i - 1] == "/"
                if not in_path_query and not direct_after_slash:
                    # host non-empty: the next stop (a '/' or a token
                    # boundary) after the '@' must be beyond i+1 — read
                    # from the precomputed table, no slice, no find.
                    # An empty host does not keep the userinfo: '…@/x'
                    # names no host either way, so the credentials
                    # still go (the ://@ → :// and //@ → /// collapse
                    # leaves 'https:///x' / '///x'). Removing this cut
                    # fails test_m1_empty_host_drops_the_userinfo.
                    if next_stop[i + 1] > i + 1:
                        cuts.append((authority_start, i))
                    authority_start = -1
                    zone_path_slash = -1
                    zone_query_after_slash = False
                    colon_positions = []
                    colon_ptr = 0
                    classified = []
                    first_cred_colon = None
        i += 1
    if not cuts:
        return value
    out = []
    prev = 0
    for start, at in cuts:
        out.append(value[prev:start])
        prev = at + 1
    out.append(value[prev:])
    # the cuts leave a doubled '@' where the userinfo met the host; the
    # '://@' → '://' and '//@' → '///' collapses drop the leftover '@'
    # ('//@' keeps the empty-host slash: '///x', not '//x')
    return "".join(out).replace("://@", "://").replace("//@", "///")


def _url_for_span(url: str) -> str:
    """The ONE strip helper for URLs recorded on spans: scheme://host[:port]/path.

    Strips userinfo (user:pass@), query (?...), and fragment (#...). The
    inbound middleware uses it for http.url (a request with ?token=… must not
    record the token); the outbound requests request_hook uses it for
    http.url/url.full; a future httpx instrumentor (or an httpx2 one for the
    Anthropic family, whose SDK moved to httpx2) must reuse it too — this
    comment is the pointer. IPv6 hosts keep their brackets; ports are kept.
    JSON-escaped text (backslash-slash) is unescaped first, and the
    userinfo-tail sweep (_cut_userinfo) runs on the whole url before the
    authority cut — a password containing '/' (postgresql://
    user:pa/SECRETPW@host/db) no longer leaks.
    """
    if not url:
        return url
    url = url.replace("\\/", "/")
    url = _cut_userinfo(url)
    # fragment first (it can contain '?' characters that are NOT a query)
    if "#" in url:
        url = url.split("#", 1)[0]
    # userinfo + host + path live before '?'
    base = url.split("?", 1)[0]
    # strip userinfo: everything between '://' and the LAST '@' before the
    # path's first '/' is userinfo (user:pass@host — the '@' of the userinfo
    # is dropped; '@' inside a path is legal and stays)
    scheme_sep = base.find("://")
    auth_start = scheme_sep + 3 if scheme_sep != -1 else 0
    slash = base.find("/", auth_start)
    authority_end = slash if slash != -1 else len(base)
    authority = base[:authority_end]
    path = base[authority_end:]
    if "@" in authority[auth_start:]:
        # an empty host does not keep the userinfo: 'https://u:p@/x' has
        # no host between the '@' and the path, so no host is named
        # either way — the credentials still go ('https:///x'). Removing
        # this cut fails test_m1_empty_host_drops_the_userinfo.
        after = authority[auth_start:].rsplit("@", 1)[-1]
        authority = authority[:auth_start] + after
    return authority + path


class QueryScrubbingSpanExporter:
    """Wraps the real span exporter and scrubs query strings out of URL-shaped
    attributes and exception events BEFORE the inner export serializes them.

    Why an exporter and not a SpanProcessor: a processor's on_end runs in
    REGISTRATION order, and the batch exporter is registered first — the span
    can reach serialization before a later processor scrubs it (a race with
    BatchSpanProcessor, a guaranteed leak with SimpleSpanProcessor). Inside
    export() the scrub is unconditional.

    Builds NEW ReadableSpans through the SDK's public constructor with
    scrubbed attributes and NEW Events (no private-field mutation). URL keys
    are ALWAYS run through _url_for_span (a relative http.target like
    /p?x=1 loses its query). Messages/stacktraces have the '?…' stripped from
    any url or absolute-path token — covering urllib3's 'Max retries exceeded
    with url: /p?key=…', requests' raise_for_status '… for url: https://h/p?key=…',
    and quoted "Invalid URL 'http://h/p?key=…': …" shapes.
    """

    # attribute keys whose values are whole URLs
    _URL_KEYS: frozenset = frozenset({"http.url", "url.full", "url.original", "http.target"})

    # matches a url token: ANY scheme (postgresql://, redis://, amqp://,
    # ws://, …) or an absolute path /…
    _URL_TOKEN = re.compile(
        r"((?<![a-z0-9+.\-])[a-z][a-z0-9+.\-]{0,31}://[^\s'\"<>()]+|(?<![\w])/(?:[^\s'\"<>()])*)",
        re.IGNORECASE,
    )

    def __init__(self, inner):
        self._inner = inner

    def _scrub_url_token(self, m):
        token = m.group(0)
        if "://" in token:
            return _url_for_span(token)
        # absolute path (or scheme-less host:port/path): strip ?… and #…
        token = token.split("?", 1)[0]
        return token.split("#", 1)[0]

    _DELIMITERS = re.compile(r"([\s'\"<>()]+)")

    def _scrub_message(self, value):
        """Three linear passes, no backtracking-prone regex: (0) the
        userinfo-tail sweep (_cut_userinfo — credentials after '://' or
        '//', wherever they sit, JSON-escaped text unescaped first);
        (1) the scheme-generic URL-token sub (measured safe: ~6 ms on
        200k chars); (2) a delimiter split (re.split keeps the
        separators) so each scheme-less token is checked with plain
        `in` — a token with '=' and a '?'/'#' loses its ?…/#…
        (host:port/path?key=v shapes). No regex alternation with
        overlapping greedy runs, so a long slash-heavy string cannot
        trigger quadratic/cubic backtracking on the export thread."""
        value = _cut_userinfo(value.replace("\\/", "/"))
        value = self._URL_TOKEN.sub(self._scrub_url_token, value)
        parts = self._DELIMITERS.split(value)
        for i, part in enumerate(parts):
            if i % 2 == 0 and "=" in part and ("?" in part or "#" in part):
                part = part.split("?", 1)[0].split("#", 1)[0]
                parts[i] = part
        return "".join(parts)

    def _scrubbed_event(self, event):
        e_attrs = dict(event.attributes or {}) if event.attributes else None
        if not e_attrs:
            return event
        changed = False
        for key in list(e_attrs.keys()):
            scrubbed = self._scrubbed_value(key, e_attrs[key])
            if scrubbed != e_attrs[key]:
                e_attrs[key] = scrubbed
                changed = True
        if not changed:
            return event
        from opentelemetry.sdk.trace import Event

        return Event(name=event.name, attributes=e_attrs, timestamp=event.timestamp)

    def _scrubbed_value(self, key, value):
        """Scrub ONE attribute value: a str through the message scrub, a
        list or tuple of strings element by element (returned as the
        same type), URL keys through _url_for_span. Anything else
        (ints, bools, …) is returned unchanged. log_event records tool
        arguments and results on ordinary event attributes — they must
        not export verbatim."""
        if isinstance(value, str):
            if key in self._URL_KEYS:
                return _url_for_span(value)
            if key == "http.request.body.keys":
                return value
            return self._scrub_message(value)
        if isinstance(value, (list, tuple)):
            items = [self._scrubbed_value(key, item) for item in value]
            if all(isinstance(item, str) for item in items):
                # keep the scrubbed sequence homogeneous (the SDK
                # requires homogeneous attribute sequences)
                return type(value)(items)
            return value
        return value

    def export(self, spans):
        from opentelemetry.sdk.trace import ReadableSpan as _ReadableSpan

        scrubbed_spans = []
        for span in spans:
            attrs = dict(span.attributes) if span.attributes else None
            changed = False
            if attrs:
                # every attribute — strings, lists and tuples of strings
                # included — runs through the value scrub (URL keys
                # through _url_for_span, everything else through the
                # message scrub). Unconditional; the comparison avoids
                # rebuilding unchanged spans.
                for key, value in list(attrs.items()):
                    scrubbed = self._scrubbed_value(key, value)
                    if scrubbed != value:
                        attrs[key] = scrubbed
                        changed = True
            events = list(span.events) if span.events else []
            new_events = None
            if events:
                new_events = []
                for event in events:
                    new = self._scrubbed_event(event)
                    if new is not event:
                        changed = True
                    new_events.append(new)
            # status.description: the API's set_status_on_exception default
            # writes 'ExcType: <message>' — and the message embeds the FULL
            # url with its query (measured). Scrub it too.
            status = span.status
            new_status = status
            if status and status.description:
                scrubbed_desc = self._scrub_message(status.description)
                if scrubbed_desc != status.description:
                    from opentelemetry.trace import Status

                    new_status = Status(status.status_code, scrubbed_desc)
                    changed = True
            if changed:
                scrubbed_spans.append(
                    _ReadableSpan(
                        name=span.name,
                        context=span.context,
                        parent=span.parent,
                        resource=span.resource,
                        attributes=attrs,
                        events=new_events if new_events is not None else (list(span.events) if span.events else []),
                        links=span.links,
                        kind=span.kind,
                        status=new_status,
                        start_time=span.start_time,
                        end_time=span.end_time,
                        instrumentation_scope=span.instrumentation_scope,
                    )
                )
            else:
                scrubbed_spans.append(span)
        return self._inner.export(scrubbed_spans)

    def shutdown(self):
        return self._inner.shutdown()

    def force_flush(self, timeout_millis=None):
        return self._inner.force_flush(timeout_millis)


_is_tracing_initialized = False

_excluded_v1_endpoints_regex: List[str] = [
    # "^GET /v1/agents/(?P<agent_id>[^/]+)/messages$",
    # "^GET /v1/agents/(?P<agent_id>[^/]+)/context$",
    # "^GET /v1/agents/(?P<agent_id>[^/]+)/archival-memory$",
    # "^GET /v1/agents/(?P<agent_id>[^/]+)/sources$",
    # r"^POST /v1/voice-beta/.*/chat/completions$",
    "^GET /v1/health$",
]


async def _trace_request_middleware(request: Request, call_next):
    # Capture earliest possible timestamp when request enters application
    entry_time = time.time()

    if not _is_tracing_initialized:
        return await call_next(request)
    initial_span_name = f"{request.method} {request.url.path}"
    if any(re.match(regex, initial_span_name) for regex in _excluded_v1_endpoints_regex):
        return await call_next(request)

    with tracer.start_as_current_span(
        initial_span_name,
        kind=trace.SpanKind.SERVER,
        # the exception's MESSAGE must not reach the span: the status
        # description is 'ExcType: <message>' by default
        record_exception=_payload_capture_enabled(),
        set_status_on_exception=_payload_capture_enabled(),
    ) as span:
        # Record when we entered the application (useful for detecting worker queuing)
        span.set_attribute("entry.timestamp_ms", int(entry_time * 1000))

        try:
            response = await call_next(request)

            # Update span name with the full registered template after
            # FastAPI has matched the route (route.path is
            # router-relative under 0.137+ nesting); keep the initial
            # method+URL-path name when the map yields nothing
            from letta.server.rest_api.route_scopes import request_route_template

            template = request_route_template(request)
            if template:
                span.update_name(f"{request.method} {template}")

            span.set_attribute("http.status_code", response.status_code)
            span.set_status(Status(StatusCode.OK if response.status_code < 400 else StatusCode.ERROR))
            return response
        except Exception as e:
            span.set_status(Status(StatusCode.ERROR))
            # With the provider trace capture OFF, only the exception's
            # TYPE is recorded: some exceptions carry raw model output
            # or tool text in their message, and that content must not
            # reach a span.
            if _payload_capture_enabled():
                span.record_exception(e)
            else:
                _record_exception_type(span, e)
            raise


async def _update_trace_attributes(request: Request):
    """Dependency to update trace attributes after FastAPI has processed the request"""
    if not _is_tracing_initialized:
        return

    # exclusion matching happens HERE, on the template from the identity
    # map (a missing template fails closed: excluded means skipped, and
    # an unknown route is skipped too)
    from letta.server.rest_api.route_scopes import request_route_template

    template = request_route_template(request)
    if template is None:
        return
    full_name = f"{request.method} {template}"
    if any(re.match(regex, full_name) for regex in _excluded_v1_endpoints_regex):
        return

    span = trace.get_current_span()
    if not span:
        return

    # Wrap attribute-setting work in a span to measure time before body parsing
    with tracer.start_as_current_span("trace.set_attributes"):
        # Update span name with the full registered template (route.path
        # is router-relative under 0.137+ nesting)
        span.update_name(full_name)

        # Add request info
        span.set_attribute("http.method", request.method)
        # path ONLY: a request with ?token=… must not record the token, and
        # the host comes from the client's Host header — not ours to record
        # (post-345/post-413 rule). The outbound hook keeps the full
        # scheme://host[:port]/path form; here it is the bare path. A url that
        # is already a plain string (non-Starlette callers/tests) is stripped
        # through the same helper, which keeps only scheme://host/path — or
        # just the path when there is no authority.
        request_url = request.url
        inbound_url = getattr(request_url, "path", None) or _url_for_span(str(request_url))
        span.set_attribute("http.url", inbound_url)

        # Add path params
        for key, value in request.path_params.items():
            span.set_attribute(f"http.{key}", value)

        # Add the following headers to span if available
        header_attributes = {
            "user_id": "user.id",
            "x-organization-id": "organization.id",
            "x-project-id": "project.id",
            "x-agent-id": "agent.id",
            "x-template-id": "template.id",
            "x-base-template-id": "base_template.id",
            "user-agent": "client",
            "x-stainless-package-version": "sdk.version",
            "x-stainless-lang": "sdk.language",
            "x-letta-source": "source",
        }
        for header_key, span_key in header_attributes.items():
            header_value = request.headers.get(header_key)
            if header_value:
                span.set_attribute(span_key, header_value)

    # Add request body if available (only for JSON requests)
    #
    # The SURFACE's templates are SKIPPED: the body there is read by
    # the handler itself, with a byte counter, so the cap is enforced
    # as the bytes arrive. A body read here would consume the stream
    # before the handler's counter ran, and the cap would be a cap on
    # nothing.
    content_type = request.headers.get("content-type", "")
    if (
        "application/json" in content_type
        and request.method in ("POST", "PUT", "PATCH")
        and not _is_a_surface_request(request)
    ):
        try:
            with tracer.start_as_current_span("trace.request_body"):
                body = await request.json()
                #: the key names only. A body value can be a secret whose key
                # says nothing (an environment variable's "value"), so no body value is recorded.
                if isinstance(body, dict):
                    span.set_attribute("http.request.body.keys", ",".join(sorted(str(k) for k in body)))
        except Exception:
            # Ignore JSON parsing errors (empty body, invalid JSON, etc.)
            pass


def _is_a_surface_request(request: Request) -> bool:
    """Whether the request is one of the OpenAI-compatible surface's
    routes.

    The surface's handler reads the body itself, with a byte counter,
    so the trace dependency must not read it first.
    """
    try:
        from letta.server.rest_api.route_scopes import is_openai_surface_route, request_route_template

        return is_openai_surface_route(request_route_template(request))
    except Exception:
        return False


async def _trace_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    status_code = getattr(exc, "status_code", 500)
    error_msg = str(exc)

    # Add error details to current span.
    #
    # With the provider trace capture OFF, only the exception's TYPE
    # is recorded: some exceptions carry raw model output or tool
    # text in their message, and that content must not reach a span.
    span = trace.get_current_span()
    if span:
        if _payload_capture_enabled():
            span.record_exception(
                exc,
                attributes={
                    "exception.message": error_msg,
                    "exception.type": type(exc).__name__,
                },
            )
        else:
            # the type only, and NOT through record_exception (which
            # records the message itself)
            _record_exception_type(span, exc)

    # A request VALIDATION error is a 422: the client's payload was
    # malformed, not the server. Return the app's 422 shape (the
    # stringified errors + the trace id) instead of falling through to
    # the generic 500 below.
    if isinstance(exc, RequestValidationError):
        from fastapi.responses import JSONResponse as _JSONResponse

        return _JSONResponse(
            status_code=422,
            content={"detail": repr(exc.errors()), "trace_id": get_trace_id() or ""},
        )

    # A non-HTTP exception is an unhandled server error: record the span
    # (for forensics) but return the app's generic 500 body — the
    # exception's text must not reach the client through the tracing
    # handler when tracing is on.
    if not isinstance(exc, HTTPException):
        from fastapi.responses import JSONResponse as _JSONResponse

        return _JSONResponse(status_code=500, content={"detail": "An unknown error occurred", "trace_id": get_trace_id() or ""})
    return JSONResponse(status_code=status_code, content={"detail": error_msg, "trace_id": get_trace_id() or ""})


def _requests_request_hook(span, request_obj):
    """Outbound strip: the instrumentor has ALREADY set http.url/url.full to
    the full url (query included) by the time this runs; overwrite both with
    scheme://host[:port]/path. The same strip rule as the inbound middleware —
    one helper (_url_for_span) for both, and for any httpx instrumentor added
    later (or an httpx2 one for the Anthropic family)."""
    if not span or not span.get_span_context().is_valid:
        return
    url = getattr(request_obj, "url", None)
    try:
        raw = str(url) if url is not None else None
    except Exception:
        raw = None
    if raw:
        span.set_attribute("http.url", _url_for_span(raw))
        span.set_attribute("url.full", _url_for_span(raw))


def setup_tracing(
    endpoint: str,
    app: Optional[FastAPI] = None,
    service_name: str = "memgpt-server",
) -> None:
    if is_pytest_environment():
        return
    assert endpoint

    global _is_tracing_initialized

    # the SDK and exporter imports load here, not at module level (see the
    # module-header note: opentelemetry-sdk 1.46 spawns a thread pool at
    # import, which the sandbox's fork block refuses)
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.requests import RequestsInstrumentor
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    tracer_provider = TracerProvider(resource=get_resource(service_name))
    # the scrubbing WRAPPER goes INSIDE the batch processor: export()-time
    # scrubbing cannot be raced by processor registration order
    tracer_provider.add_span_processor(
        BatchSpanProcessor(QueryScrubbingSpanExporter(OTLPSpanExporter(endpoint=endpoint)))
    )
    _is_tracing_initialized = True
    trace.set_tracer_provider(tracer_provider)

    # Instrumentors (e.g., RequestsInstrumentor)
    def requests_callback(span: trace.Span, _: Any, response: Any) -> None:
        if hasattr(response, "status_code"):
            span.set_status(Status(StatusCode.OK if response.status_code < 400 else StatusCode.ERROR))

    RequestsInstrumentor().instrument(response_hook=requests_callback, request_hook=_requests_request_hook)

    if settings.sqlalchemy_tracing:
        from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        # For OpenTelemetry SQLAlchemy instrumentation, we need to use the sync_engine
        async_engine = db_registry.get_async_engine()
        if async_engine:
            # Access the sync_engine attribute safely
            try:
                SQLAlchemyInstrumentor().instrument(
                    engine=async_engine.sync_engine,
                    enable_commenter=True,
                    commenter_options={},
                    enable_attribute_commenter=True,
                )
            except Exception:
                # Fall back to instrumenting without specifying an engine
                # This will still capture some SQL operations
                SQLAlchemyInstrumentor().instrument(
                    enable_commenter=True,
                    commenter_options={},
                    enable_attribute_commenter=True,
                )
        else:
            # If no async engine is available, instrument without an engine
            SQLAlchemyInstrumentor().instrument(
                enable_commenter=True,
                commenter_options={},
                enable_attribute_commenter=True,
            )

        # Additionally set up our custom instrumentation
        try:
            from letta.otel.sqlalchemy_instrumentation_integration import setup_letta_db_instrumentation

            setup_letta_db_instrumentation(enable_joined_monitoring=True)
        except Exception as e:
            # Log but continue if our custom instrumentation fails
            logger.warning(f"Failed to setup Letta DB instrumentation: {e}")

    if app:
        # Add middleware first
        app.middleware("http")(_trace_request_middleware)

        # Register exception handlers for tracing.
        #
        # The HTTPException handler is the SURFACE's handler, wrapped:
        # the tracing handler records the exception on the span, and
        # then the surface's shape is applied - so turning the tracing
        # on does not REMOVE the shape from the surface's refusals.
        app.exception_handler(HTTPException)(_the_traced_surface_handler)
        app.exception_handler(RequestValidationError)(_trace_error_handler)
        app.exception_handler(Exception)(_trace_error_handler)


async def _the_traced_surface_handler(request: Request, exc: HTTPException):
    """The tracing RECORDS the exception, and the surface ANSWERS.

    The tracing handler replaces the app's HTTPException handler, so
    without this the surface's refusals would lose their shape the
    moment the tracing is turned on.

    So the exception is recorded on the span HERE - the type only,
    and never the message - and the ANSWER comes from the surface's
    own handler: the shape on a surface route, and the tree's own
    answer everywhere else.
    """
    from letta.server.rest_api.app import _the_surface_http_exception_handler

    span = trace.get_current_span()
    if span:
        if _payload_capture_enabled():
            span.record_exception(
                exc,
                attributes={
                    "exception.message": str(exc),
                    "exception.type": type(exc).__name__,
                },
            )
        else:
            # the type only, and NOT through record_exception (which
            # records the message itself)
            _record_exception_type(span, exc)

    from letta.server.rest_api.app import _the_surface_template, is_openai_surface_route

    if not is_openai_surface_route(_the_surface_template(request)):
        # off the surface: the answer tracing always gave
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc), "trace_id": get_trace_id() or ""})
    return await _the_surface_http_exception_handler(request, exc)


def _record_exception_type(span, exc: Exception) -> None:
    """Record the exception's TYPE on a span, and not its message.

    With the provider trace capture off, the message must not reach
    the span: some exceptions carry raw model output or tool text. The
    type is recorded so the failure stays diagnosable.

    `record_exception` is not used: it records the message itself. A
    span that cannot take an attribute gets the type as an event
    instead, so the type is never silently dropped.
    """
    exc_type = type(exc).__name__
    set_attribute = getattr(span, "set_attribute", None)
    if callable(set_attribute):
        set_attribute("exception.type", exc_type)
        # The status carries the TYPE only: the API's default status
        # description is 'ExcType: <message>', and the message embeds
        # the model's output or the tool's text.
        set_status = getattr(span, "set_status", None)
        if callable(set_status):
            try:
                from opentelemetry.trace import Status, StatusCode

                set_status(Status(StatusCode.ERROR, exc_type))
            except Exception:
                pass
        return
    add_event = getattr(span, "add_event", None)
    if callable(add_event):
        add_event("exception", {"exception.type": exc_type})

def _payload_capture_enabled() -> bool:
    """Whether the payload parameters may be recorded on a span.

    Provider trace capture is off by default; with it off, the request,
    the tool arguments and the tool result are not recorded. The check
    is lazy (the settings object is imported on first use) so importing
    this module does not pull the settings in.
    """
    try:
        from letta.settings import settings

        return bool(settings.track_provider_trace)
    except Exception:
        # fail closed: no payload is recorded if the state is unknown
        return False


# The parameters whose values are CONTENT — the provider request (the
# whole prompt), the input messages, the response, the block updates, the
# passage text, the summarizer prompts, the tool calls and their results.
# With provider trace capture OFF these are never recorded.
_CONTENT_PARAM_NAMES = {
    "request_data",
    "response_data",
    "input_messages",
    "messages",
    "function_args",
    "args",
    "kwargs",
    "tool_result",
    "tool_args",
    "tool_call",
    "tool_calls",
    "blocks",
    "block_value",
    "block_values",
    "passages",
    "passage_text",
    "source_text",
    "file_content",
    "file_value",
    "file_text",
    "summary",
    "summarizer_prompt",
    "prompt",
    "content",
    "text",
}


# The parameters that are known to be NON-content: ids, counts, flags,
# model names and sizes. With provider trace capture OFF only these are
# recorded. A parameter that is not on this list is not recorded — the
# allow-list fails closed.
_NON_CONTENT_PARAM_NAMES = {
    "agent_id",
    "agent_ids",
    "run_id",
    "run_ids",
    "step_id",
    "step_ids",
    "conversation_id",
    "block_id",
    "block_ids",
    "message_id",
    "message_ids",
    "tool_id",
    "tool_ids",
    "organization_id",
    "project_id",
    "user_id",
    "app_id",
    "credential_id",
    "principal_id",
    "model",
    "model_handle",
    "model_name",
    "provider",
    "provider_type",
    "count",
    "counts",
    "total",
    "size",
    "max_steps",
    "max_tokens",
    "temperature",
    "top_p",
    "stream",
    "streaming",
    "background",
    "include_reasoning",
    "return_logprobs",
    "stop_reason",
    "status",
    "code",
    "page",
    "limit",
    "offset",
    "label",
    "name",
    "kind",
    "type",
    "version",
    "created_at",
    "updated_at",
}


def trace_method(func):
    """Decorator that traces function execution with OpenTelemetry"""

    def _get_span_name(func, args):
        if args and hasattr(args[0], "__class__"):
            class_name = args[0].__class__.__name__
        else:
            class_name = func.__module__
        return f"{class_name}.{func.__name__}"

    def _add_parameters_to_span(span, func, args, kwargs):
        try:
            # Add method parameters as span attributes
            sig = inspect.signature(func)
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()

            # Skip 'self' when adding parameters if it exists
            param_items = list(bound_args.arguments.items())
            if args and hasattr(args[0], "__class__"):
                param_items = param_items[1:]

            # Parameters to skip entirely (known to be large)
            # This is opt-out: only skip specific large objects
            SKIP_PARAMS = {
                "agent_state",
                "messages",
                "in_context_messages",
                "message_sequence",
                "content",  # File content, large text
                "tool_returns",
                "memory",
                "sources",
                "context",
                "source_code",  # Full code files
                "system",  # System prompts
                "text_chunks",  # Large arrays of text
                "embeddings",  # Vector arrays
                "embedding",  # Single vectors
                "file_bytes",  # Binary data
                "chunks",  # Large chunk arrays
            }

            # Priority parameters that should ALWAYS be logged (exempt from opt-out)
            NEVER_SKIP_PARAMS = {"request_data"}

            # With provider trace capture OFF, the span records ONLY the
            # parameters whose names are known to be non-content: ids,
            # counts, flags, model names and sizes. Everything else is
            # dropped — the provider request (the whole prompt), the
            # input messages, the response, the block updates, the
            # passage text, the summarizer prompts and the tool calls.
            #
            # This is an ALLOW-list, not a deny-list: a deny-list only
            # knows about the names someone thought of, so a new
            # content-bearing parameter (or one that already existed and
            # was never on the list) would leak by default. An
            # allow-list fails closed — a parameter nobody has thought
            # about is not recorded.
            #
            # With capture ON, today's behaviour stays: everything that
            # is not on the size opt-out list is recorded.
            if not _payload_capture_enabled():
                SKIP_PARAMS = SKIP_PARAMS | _CONTENT_PARAM_NAMES
                RECORD_PARAMS = _NON_CONTENT_PARAM_NAMES
            else:
                RECORD_PARAMS = None

            # Max size for parameter value strings
            MAX_PARAM_SIZE = 1024 * 1024 * 2  # 2MB (supports ~500k tokens)
            # Max total size for all parameters
            MAX_TOTAL_SIZE = 1024 * 1024 * 4  # 4MB
            total_size = 0

            from letta.otel.redact import REDACTED, is_secret_name, redact  # v0.16.42

            for name, value in param_items:
                try:
                    # With the capture OFF, only the allow-listed
                    # non-content parameters are recorded at all — with
                    # one exception: a SECRET-NAMED parameter is still
                    # recorded, as the redacted marker. The fact that a
                    # secret-named parameter was passed is a useful
                    # signal and carries no content; dropping the
                    # attribute entirely would lose it, and the
                    # redaction test expects the marker.
                    #
                    # The check is BEFORE the size opt-out, so a
                    # content-bearing parameter cannot slip through on
                    # either path.
                    if RECORD_PARAMS is not None and name not in RECORD_PARAMS and not is_secret_name(name):
                        continue
                    # a secret-named parameter is recorded as redacted; anything else is
                    # recorded with the secrets inside it (dict keys, model fields, Secret objects) redacted.
                    if is_secret_name(name):
                        span.set_attribute(f"parameter.{name}", REDACTED)
                        total_size += len(REDACTED)
                        continue
                    # Check if we've exceeded total size limit (except for priority params)
                    if total_size > MAX_TOTAL_SIZE and name not in NEVER_SKIP_PARAMS:
                        span.set_attribute("parameters.truncated", True)
                        span.set_attribute("parameters.truncated_reason", f"Total size exceeded {MAX_TOTAL_SIZE} bytes")
                        break

                    # Skip parameters known to be large (opt-out list, but respect ALWAYS_LOG)
                    if name in SKIP_PARAMS and name not in NEVER_SKIP_PARAMS:
                        # Try to extract ID for observability
                        type_name = type(value).__name__
                        id_info = ""

                        try:
                            # Handle lists/iterables (e.g., messages)
                            if hasattr(value, "__iter__") and not isinstance(value, (str, bytes, dict)):
                                ids = []
                                count = 0
                                # Use itertools.islice to avoid converting entire iterable
                                for item in itertools.islice(value, 5):
                                    count += 1
                                    if hasattr(item, "id"):
                                        ids.append(str(item.id))

                                # Try to get total count if it's a sized iterable
                                total_count = None
                                if hasattr(value, "__len__"):
                                    try:
                                        total_count = len(value)
                                    except (TypeError, AttributeError):
                                        pass

                                if ids:
                                    suffix = ""
                                    if total_count is not None and total_count > 5:
                                        suffix = f"... ({total_count} total)"
                                    elif count == 5:
                                        suffix = "..."
                                    id_info = f", ids=[{','.join(ids)}{suffix}]"
                            # Handle single objects with id attribute
                            elif hasattr(value, "id"):
                                id_info = f", id={value.id}"
                        except (TypeError, AttributeError, ValueError):
                            pass

                        param_value = f"<{type_name} (excluded{id_info})>"
                        span.set_attribute(f"parameter.{name}", param_value)
                        total_size += len(param_value)
                        continue

                    # secrets inside the value (dict keys, model fields, Secret objects) are redacted
                    # before it is turned into a string.
                    value = redact(value)

                    # Try repr first with length limit, fallback to str if needed
                    str_value = None

                    # For simple types, use str directly
                    if isinstance(value, (str, int, float, bool, type(None))):
                        str_value = str(value)
                    else:
                        # For complex objects, try to get a truncated representation
                        try:
                            # Test if str() works (some objects have broken __str__)
                            try:
                                str(value)
                                # If str() works and is reasonable, use repr
                                str_value = repr(value)
                            except Exception:
                                # If str() fails, mark as serialization failed
                                raise ValueError("str() failed")

                            # If repr is already too long, try to be smarter
                            if len(str_value) > MAX_PARAM_SIZE * 2:
                                # For collections, show just the type and size
                                if hasattr(value, "__len__"):
                                    try:
                                        str_value = f"<{type(value).__name__} with {len(value)} items>"
                                    except (TypeError, AttributeError):
                                        str_value = f"<{type(value).__name__}>"
                                else:
                                    str_value = f"<{type(value).__name__}>"
                        except (RecursionError, MemoryError, ValueError):
                            # Handle cases where repr or str causes issues
                            str_value = f"<serialization failed: {type(value).__name__}>"
                        except Exception as e:
                            # Fallback for any other issues
                            str_value = f"<serialization failed: {type(e).__name__}>"

                    # Apply size limit
                    original_size = len(str_value)
                    if original_size > MAX_PARAM_SIZE:
                        str_value = str_value[:MAX_PARAM_SIZE] + f"... (truncated, original size: {original_size} chars)"

                    span.set_attribute(f"parameter.{name}", str_value)
                    total_size += len(str_value)

                except (TypeError, ValueError, AttributeError, RecursionError, MemoryError) as e:
                    try:
                        error_msg = f"<serialization failed: {type(e).__name__}>"
                        span.set_attribute(f"parameter.{name}", error_msg)
                        total_size += len(error_msg)
                    except Exception:
                        # If even the fallback fails, skip this parameter
                        pass

        except (TypeError, ValueError, AttributeError) as e:
            logger.debug(f"Failed to add parameters to span: {type(e).__name__}: {e}")
        except Exception as e:
            # Catch-all for any other unexpected exceptions
            logger.debug(f"Unexpected error adding parameters to span: {type(e).__name__}: {e}")

    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        if not _is_tracing_initialized:
            return await func(*args, **kwargs)

        # OpenTelemetry's own context manager records the exception -
        # WITH ITS MESSAGE - when the block exits with one. So the
        # wrapper opens the span with record_exception off and records
        # the type itself: with the capture off, the message must
        # reach no span.
        with tracer.start_as_current_span(
            _get_span_name(func, args),
            record_exception=_payload_capture_enabled(),
            set_status_on_exception=_payload_capture_enabled(),
        ) as span:
            _add_parameters_to_span(span, func, args, kwargs)

            try:
                result = await func(*args, **kwargs)
                span.set_status(Status(StatusCode.OK))
                return result
            except Exception as e:
                # With the provider trace capture OFF, only the
                # exception's TYPE is recorded: some exceptions carry
                # raw model output or tool text in their message, and
                # that content must not reach a span.
                span.set_status(Status(StatusCode.ERROR))
                if _payload_capture_enabled():
                    span.record_exception(
                        e,
                        attributes={
                            "exception.type": type(e).__name__,
                            "function.name": func.__name__,
                            "function.module": func.__module__,
                        },
                    )
                else:
                    _record_exception_type(span, e)
                raise
            except asyncio.CancelledError as e:
                # Get current task info
                current_task = asyncio.current_task()
                task_name = current_task.get_name() if current_task else "unknown"

                # Log detailed information
                logger.error(f"Task {task_name} cancelled in {func.__module__}.{func.__name__}")

                # Add to span. With the provider trace capture OFF,
                # only the exception's TYPE is recorded: the message
                # may carry raw model output or tool text.
                span.set_status(Status(StatusCode.ERROR))
                if _payload_capture_enabled():
                    span.record_exception(
                        e,
                        attributes={
                            "exception.type": "asyncio.CancelledError",
                            "task.name": task_name,
                            "function.name": func.__name__,
                            "function.module": func.__module__,
                            "cancellation.timestamp": time.time_ns(),
                        },
                    )
                else:
                    _record_exception_type(span, e)
                raise

    @wraps(func)
    def sync_wrapper(*args, **kwargs):
        if not _is_tracing_initialized:
            return func(*args, **kwargs)

        # OpenTelemetry's own context manager records the exception -
        # WITH ITS MESSAGE - when the block exits with one. So the
        # wrapper opens the span with record_exception off and records
        # the type itself: with the capture off, the message must
        # reach no span.
        with tracer.start_as_current_span(
            _get_span_name(func, args),
            record_exception=_payload_capture_enabled(),
            set_status_on_exception=_payload_capture_enabled(),
        ) as span:
            _add_parameters_to_span(span, func, args, kwargs)

            try:
                result = func(*args, **kwargs)
                span.set_status(Status(StatusCode.OK))
                return result
            except Exception as e:
                # With the provider trace capture OFF, only the
                # exception's TYPE is recorded: some exceptions carry
                # raw model output or tool text in their message, and
                # that content must not reach a span.
                span.set_status(Status(StatusCode.ERROR))
                if _payload_capture_enabled():
                    span.record_exception(
                        e,
                        attributes={
                            "exception.type": type(e).__name__,
                            "function.name": func.__name__,
                            "function.module": func.__module__,
                        },
                    )
                else:
                    _record_exception_type(span, e)
                raise

    return async_wrapper if inspect.iscoroutinefunction(func) else sync_wrapper


def safe_json_dumps(data) -> str:
    """
    Safely serialize data to JSON, handling edge cases like byte arrays.

    Used primarily for OTEL tracing to prevent serialization errors from
    breaking the streaming flow when logging request/response data.

    Args:
        data: Data to serialize (dict, bytes, str, etc.)

    Returns:
        JSON string representation, or error message if serialization fails
    """
    try:
        # Handle byte arrays (e.g., from Gemini)
        if isinstance(data, bytes):
            try:
                # Try to decode as UTF-8 first
                decoded = data.decode("utf-8")
                # Try to parse as JSON
                try:
                    parsed = json.loads(decoded)
                    return json.dumps(parsed)
                except json.JSONDecodeError:
                    # If not JSON, return the decoded string
                    return json.dumps({"raw_text": decoded})
            except UnicodeDecodeError:
                # If decode fails, return base64 representation
                import base64

                return json.dumps({"base64": base64.b64encode(data).decode("ascii")})

        # Normal case: try direct serialization
        return json.dumps(data)
    except Exception as e:
        # Last resort: return error message
        logger.warning(f"Failed to serialize data to JSON: {e}", exc_info=True)
        return json.dumps({"error": f"Serialization failed: {str(e)}", "type": str(type(data))})


# the span attributes that carry a payload (the provider request, the
# provider response, the reasoning, the tool arguments and the tool
# result). They are recorded only when provider trace capture is on.
_PAYLOAD_ATTRIBUTES = {
    "request_data",
    "response_data",
    "prompt",
    "completion",
    "reasoning.content",
    "tool_args",
    "tool_result",
    "function_args",
}


def log_attributes(attributes: Dict[str, Any]) -> None:
    current_span = trace.get_current_span()
    if current_span:
        from letta.otel.redact import REDACTED, is_secret_name  # v0.16.42

        if not _payload_capture_enabled():
            # the payload attributes are dropped with the capture off —
            # the span keeps the non-payload facts
            attributes = {k: v for k, v in attributes.items() if k not in _PAYLOAD_ATTRIBUTES}
        current_span.set_attributes({k: (REDACTED if is_secret_name(k) else v) for k, v in attributes.items()})


# the span EVENTS that carry a payload. The event itself still fires
# (the step happened); its payload attributes do not.
_PAYLOAD_EVENTS = {
    "llm_request_sent",
    "llm_response_received",
    "reasoning.captured",
}


# the event attributes that are known to be NON-content. With provider
# trace capture OFF, only these are recorded on an event; everything
# else is dropped. The allow-list fails closed.
_NON_CONTENT_EVENT_ATTRIBUTES = {
    "agent_id",
    "run_id",
    "step_id",
    "conversation_id",
    "block_id",
    "message_id",
    "tool_id",
    "organization_id",
    "model",
    "model_name",
    "provider",
    "provider_type",
    "count",
    "counts",
    "total",
    "size",
    "max_steps",
    "max_tokens",
    "temperature",
    "top_p",
    "stream",
    "streaming",
    "background",
    "include_reasoning",
    "stop_reason",
    "status",
    "code",
    "label",
    "name",
    "kind",
    "type",
    "version",
    "created_at",
    "updated_at",
    "tool_name",
    "tool_call_name",
    "duration_ms",
    "elapsed_ms",
    "tokens",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
}


def log_event(name: str, attributes: Optional[Dict[str, Any]] = None, timestamp: Optional[int] = None) -> None:
    current_span = trace.get_current_span()
    if current_span:
        if timestamp is None:
            timestamp = time.time_ns()

        def _safe_convert(v):
            if isinstance(v, (str, bool, int, float)):
                return v
            return str(v)

        from letta.otel.redact import redact_param  # v0.16.42

        if attributes and not _payload_capture_enabled():
            # a payload event with the capture off keeps only the
            # non-payload facts. This is an ALLOW-list, like the span
            # parameters: an attribute nobody has classified is not
            # recorded.
            attributes = {k: v for k, v in attributes.items() if k in _NON_CONTENT_EVENT_ATTRIBUTES}

        attributes = {k: _safe_convert(redact_param(k, v)) for k, v in attributes.items()} if attributes else None
        current_span.add_event(name=name, attributes=attributes, timestamp=timestamp)


def get_trace_id() -> Optional[str]:
    span = trace.get_current_span()
    if span and span.get_span_context().trace_id:
        return format(span.get_span_context().trace_id, "032x")
    return None
