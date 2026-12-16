"""M2 RED: an unresolvable callback host must store exactly
'callback not sent: destination not allowed by the egress policy'
(the DNS-existence oracle must close). Run against HEAD in a worktree."""

import asyncio
import socket

import pytest

from letta.services.job_manager import JobManager
from letta.services.run_manager import RunManager

NOT_ALLOWED = "callback not sent: destination not allowed by the egress policy"


def _fake_dns_fail(monkeypatch):
    """Every getaddrinfo call raises socket.gaierror (the host does not
    resolve). The guard resolves with positional (host, port)."""

    def fail_getaddrinfo(host, port=None, *args, **kwargs):
        raise socket.gaierror(8, "nodename nor servname provided, or not known")

    monkeypatch.setattr(socket, "getaddrinfo", fail_getaddrinfo)


@pytest.fixture(autouse=True)
def _clean_proxy_env(monkeypatch):
    for var in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY",
                "https_proxy", "http_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(var, raising=False)


def _run_info():
    return {"run_id": "run-1234-5678", "callback_url": None, "status": "completed", "completed_at": None, "metadata": {}}


def _job_info():
    return {"job_id": "job-1234-5678", "callback_url": None, "status": "completed", "completed_at": None, "metadata": {}}


def test_unresolvable_name_reads_as_refused_for_both_managers(monkeypatch):
    _fake_dns_fail(monkeypatch)
    url = "http://this-host-does-not-resolve.example/x"

    info = _run_info()
    info["callback_url"] = url
    result = asyncio.run(RunManager()._dispatch_callback_async(info))
    assert result.get("callback_error") == NOT_ALLOWED, result
    assert "callback_status_code" not in result

    info = _job_info()
    info["callback_url"] = url
    result = asyncio.run(JobManager()._dispatch_callback_async(info))
    assert result.get("callback_error") == NOT_ALLOWED, result
    assert "callback_status_code" not in result
