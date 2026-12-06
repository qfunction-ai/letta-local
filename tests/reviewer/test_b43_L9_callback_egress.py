"""L9: run/job completion callbacks go through the egress guard with no
oracle.

Both RunManager._dispatch_callback_async and JobManager.
_dispatch_callback_async delegate to callback_dispatch.dispatch_callback,
which sends through guarded_mcp_http_client (scheme/name/IP validation,
resolve, per-address checks, pinning, same-origin-only redirects, ENT-1
proxy rules). The stored result carries no oracle about internal
addresses: a refused destination stores only the generic "not allowed"
text with NO status code; any other failure stores only
"callback failed: <ExceptionClassName>" — no URL, no exception message.
Logs carry the owner id and the display URL only (_url_for_span).

Fake DNS patches socket.getaddrinfo; the guard's transport gets a
recording inner transport (the m2 pattern); a local listener counts
requests for the loopback case. No real network beyond localhost.
"""

import asyncio
import socket
import threading

import httpx
import pytest

import letta.services.mcp.http_guard as guard
from letta.otel.tracing import _url_for_span
from letta.services.job_manager import JobManager
from letta.services.run_manager import RunManager

PIN = "93.184.216.34"
LOCAL = "127.0.0.1"
META = "169.254.169.254"
INTERNAL = "10.0.0.5"

NOT_ALLOWED = "callback not sent: destination not allowed by the egress policy"


class _RecordingTransport(httpx.AsyncHTTPTransport):
    def __init__(self, responses):
        self.requests = []
        self._responses = list(responses)

    async def handle_async_request(self, request):
        self.requests.append({"url": str(request.url), "content": request.read()})
        if self._responses:
            return self._responses.pop(0)
        return httpx.Response(200)


def _fake_dns(monkeypatch, ips):
    """Every getaddrinfo call returns `ips` (the guard resolves with
    positional (host, port) through _resolver)."""

    def fake_getaddrinfo(host, port=None, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 443)) for ip in ips]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)


def _attach_inner(monkeypatch, responses):
    """Make every guarded client produced by dispatch_callback use a
    recording inner transport (the m2 pattern): patch
    guard.guarded_mcp_http_client, which the helper imports lazily at
    call time — so at HEAD (no helper) these tests exercise the real
    managers, and after the change the helper's client is instrumented."""
    inners = []

    real_guarded = guard.guarded_mcp_http_client

    def guarded_with_recorder(*a, **k):
        client = real_guarded(*a, **k)
        inner = _RecordingTransport(responses)
        client._transport._inner = inner
        inners.append(inner)
        return client

    monkeypatch.setattr(guard, "guarded_mcp_http_client", guarded_with_recorder)
    return inners


@pytest.fixture(autouse=True)
def _clean_proxy_env(monkeypatch):
    for var in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY",
                "https_proxy", "http_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(var, raising=False)


def _run(coro):
    return asyncio.run(coro)


def _run_info():
    return {"run_id": "run-1234-5678", "callback_url": None, "status": "completed", "completed_at": None, "metadata": {}}


def _job_info():
    return {"job_id": "job-1234-5678", "callback_url": None, "status": "completed", "completed_at": None, "metadata": {}}


# --- (a) a loopback destination: zero requests, generic error, no status ---


def test_loopback_destination_refused_for_both_managers(monkeypatch):
    received = []

    class _Listener:
        def __enter__(self):
            import socket as s

            self._srv = s.socket()
            self._srv.bind(("127.0.0.1", 0))
            self._srv.listen(4)
            self.port = self._srv.getsockname()[1]
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._serve, daemon=True)
            self._thread.start()
            return self

        def _serve(self):
            while not self._stop.is_set():
                try:
                    self._srv.settimeout(0.2)
                    conn, _ = self._srv.accept()
                except OSError:
                    continue
                conn.recv(4096)
                received.append(1)
                conn.sendall(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
                conn.close()

        def __exit__(self, *exc):
            self._stop.set()
            self._thread.join(timeout=1)
            self._srv.close()
            return False

    with _Listener() as listener:
        url = f"http://127.0.0.1:{listener.port}/x"

        info = _run_info()
        info["callback_url"] = url
        result = _run(RunManager()._dispatch_callback_async(info))
        assert result.get("callback_error") == NOT_ALLOWED
        assert "callback_status_code" not in result

        info = _job_info()
        info["callback_url"] = url
        result = _run(JobManager()._dispatch_callback_async(info))
        assert result.get("callback_error") == NOT_ALLOWED
        assert "callback_status_code" not in result

    assert received == [], "a loopback callback must produce zero requests"


# --- (b) the metadata address: refused the same way ---


def test_metadata_address_refused_for_both_managers(monkeypatch):
    _attach_inner(monkeypatch, [httpx.Response(204)])
    url = "http://169.254.169.254/latest/meta-data/"

    info = _run_info()
    info["callback_url"] = url
    result = _run(RunManager()._dispatch_callback_async(info))
    assert result.get("callback_error") == NOT_ALLOWED
    assert "callback_status_code" not in result

    info = _job_info()
    info["callback_url"] = url
    result = _run(JobManager()._dispatch_callback_async(info))
    assert result.get("callback_error") == NOT_ALLOWED
    assert "callback_status_code" not in result


# --- (c) a hostname resolving to an internal address: refused ---


def test_internal_resolution_refused_for_both_managers(monkeypatch):
    _attach_inner(monkeypatch, [httpx.Response(204)])
    _fake_dns(monkeypatch, [INTERNAL])
    url = "http://internal-host.example/x"

    info = _run_info()
    info["callback_url"] = url
    result = _run(RunManager()._dispatch_callback_async(info))
    assert result.get("callback_error") == NOT_ALLOWED
    assert "callback_status_code" not in result

    info = _job_info()
    info["callback_url"] = url
    result = _run(JobManager()._dispatch_callback_async(info))
    assert result.get("callback_error") == NOT_ALLOWED
    assert "callback_status_code" not in result


# --- (d) a public destination: the status code is stored, no error ---


def test_public_destination_status_stored_for_both_managers(monkeypatch):
    _fake_dns(monkeypatch, [PIN])
    inners = _attach_inner(monkeypatch, [httpx.Response(204), httpx.Response(204)])

    info = _run_info()
    info["callback_url"] = "http://public.example/x"
    result = _run(RunManager()._dispatch_callback_async(info))
    assert result.get("callback_status_code") == 204
    assert "callback_error" not in result

    info = _job_info()
    info["callback_url"] = "http://public.example/x"
    result = _run(JobManager()._dispatch_callback_async(info))
    assert result.get("callback_status_code") == 204
    assert "callback_error" not in result

    assert len(inners) == 2 and len(inners[0].requests) == 1 and len(inners[1].requests) == 1


# --- (e) no oracle: a ConnectError stores only the class name ---


def test_connect_error_stores_only_the_class_name(monkeypatch, caplog):
    import logging

    _fake_dns(monkeypatch, [PIN])

    class _FailingTransport(httpx.AsyncHTTPTransport):
        async def handle_async_request(self, request):
            raise httpx.ConnectError("connect timed out to https://u:PW@h/x?token=T with secret detail")

    real_guarded = guard.guarded_mcp_http_client

    def guarded_with_failing(*a, **k):
        client = real_guarded(*a, **k)
        client._transport._inner = _FailingTransport()
        return client

    monkeypatch.setattr(guard, "guarded_mcp_http_client", guarded_with_failing)

    url = "https://u:PW@h/x?token=T"
    for manager, info in ((RunManager(), _run_info()), (JobManager(), _job_info())):
        caplog.clear()
        info["callback_url"] = url
        with caplog.at_level(logging.INFO):
            result = _run(manager._dispatch_callback_async(info))
        assert result.get("callback_error") == "callback failed: ConnectError"
        assert "callback_status_code" not in result
        joined = result.get("callback_error", "") + "\n".join(rec.getMessage() for rec in caplog.records)
        assert "PW" not in joined
        assert "T" not in joined.replace("ConnectError", "").replace("callback failed", "")
        assert "secret detail" not in joined


# --- logging: the owner id and the display URL only ---


def test_logs_carry_owner_and_display_url_only(monkeypatch, caplog):
    import logging

    _fake_dns(monkeypatch, [PIN])
    _attach_inner(monkeypatch, [httpx.Response(204), httpx.Response(204)])

    info = _run_info()
    info["callback_url"] = "https://u:PW@public.example/x?token=T"
    with caplog.at_level(logging.INFO, logger="letta.services.callback_dispatch"):
        _run(RunManager()._dispatch_callback_async(info))
    run_lines = [rec.getMessage() for rec in caplog.records if "run-1234-5678" in rec.getMessage()]
    assert run_lines, "the run id must appear in the dispatch log"
    assert any(_url_for_span("https://u:PW@public.example/x?token=T") in line for line in run_lines)
    for line in run_lines:
        assert "PW" not in line and "token=T" not in line

    caplog.clear()
    info = _job_info()
    info["callback_url"] = "https://u:PW@public.example/x?token=T"
    with caplog.at_level(logging.INFO, logger="letta.services.callback_dispatch"):
        _run(JobManager()._dispatch_callback_async(info))
    job_lines = [rec.getMessage() for rec in caplog.records if "job-1234-5678" in rec.getMessage()]
    assert job_lines, "the job id must appear in the dispatch log"
    for line in job_lines:
        assert "PW" not in line and "token=T" not in line
