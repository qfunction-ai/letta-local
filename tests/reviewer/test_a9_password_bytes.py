"""v0.16.42 A-9: the password check compares bytes (reviewer-authored).

hmac.compare_digest raises TypeError when a str argument has non-ASCII characters. A request whose
Authorization or X-BARE-PASSWORD header had a byte >= 0x80 got a 500 instead of a 401, and a server whose
password has a non-ASCII character answered every request with a 500. The middleware now compares the
header's bytes as sent with the UTF-8 bytes of the expected value.

These tests run the real middleware as an ASGI app, with raw header bytes as a client sends them.
"""

import asyncio

import pytest

from letta.server.rest_api.middleware.check_password import CheckPasswordMiddleware


async def _inner(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
    await send({"type": "http.response.body", "body": b"ok"})


def _status(password, headers, path="/v1/agents/"):
    mw = CheckPasswordMiddleware(_inner, password=password)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"testserver"), *headers],
        "client": ("127.0.0.1", 1234),
        "server": ("testserver", 80),
    }
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(mw(scope, receive, send))
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


def test_ascii_password_accepted():
    assert _status("pw123", [(b"authorization", b"Bearer pw123")]) == 200


def test_wrong_password_401():
    assert _status("pw123", [(b"authorization", b"Bearer nope")]) == 401


def test_missing_header_401():
    assert _status("pw123", []) == 401


@pytest.mark.parametrize("header", [b"authorization", b"x-bare-password"])
def test_non_ascii_header_is_401_not_500(header):
    assert _status("pw123", [(header, "Bearer pässwörd".encode("utf-8"))]) == 401
    assert _status("pw123", [(header, b"\xff\xfe\x80")]) == 401


def test_non_ascii_password_in_authorization():
    assert _status("pässwörd€", [(b"authorization", "Bearer pässwörd€".encode("utf-8"))]) == 200


def test_non_ascii_password_bare_header():
    assert _status("pässwörd€", [(b"x-bare-password", "password pässwörd€".encode("utf-8"))]) == 200


def test_non_ascii_password_wrong_401():
    assert _status("pässwörd€", [(b"authorization", b"Bearer passwoerd")]) == 401
    assert _status("pässwörd€", []) == 401


def test_health_stays_exempt():
    assert _status("pässwörd€", [], path="/v1/health/") == 200
