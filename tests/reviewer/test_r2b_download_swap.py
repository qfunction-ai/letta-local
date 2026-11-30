# tests/reviewer/test_r2b_download_swap.py  (reviewer-authored, Protocol v1.1; commit unchanged)
# R-2b: the download route must not follow a symlink swapped in after
# _validate_path resolved the path. Drives the real get_agent_file and
# consumes the returned response over ASGI, so the bytes that would be
# served are what is checked (a path-based FileResponse opens the file
# only when it is sent).
import asyncio
import os

import pytest
from fastapi import HTTPException

import letta.server.rest_api.routers.v1.agent_files as route

AID = "agent-r2b"
SECRET = b"ROOT-ONLY-SECRET\n"
NOTES = b"agent notes\n"


class _Mgr:
    async def get_actor_or_default_async(self, actor_id=None):
        return object()

    async def get_agent_by_id_async(self, agent_id=None, actor=None):
        return object()


class _Server:
    user_manager = _Mgr()
    agent_manager = _Mgr()


class _Headers:
    actor_id = None


async def _serve(resp):
    status, chunks = [], []
    requested = []

    async def receive():
        # v2: like a real server, deliver the request once and then wait (no
        # disconnect while the client is connected). v1 returned a request on
        # every call without suspending, so starlette's listen_for_disconnect
        # (ASGI spec < 2.4) spun forever and a StreamingResponse never finished.
        if not requested:
            requested.append(True)
            return {"type": "http.request", "body": b"", "more_body": False}
        await asyncio.Event().wait()

    async def send(msg):
        if msg["type"] == "http.response.start":
            status.append(msg["status"])
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))

    scope = {"type": "http", "method": "GET", "path": "/", "raw_path": b"/", "query_string": b"",
             "headers": [], "http_version": "1.1", "scheme": "http", "server": ("t", 80), "client": ("t", 1)}
    await resp(scope, receive, send)
    return (status[0] if status else None), b"".join(chunks)


def _setup(tmp_path, monkeypatch, swap):
    base = tmp_path / AID
    base.mkdir()
    (base / "notes.txt").write_bytes(NOTES)
    outside = tmp_path / "outside-secret.txt"
    outside.write_bytes(SECRET)
    monkeypatch.setattr(route, "_agent_file_dir", lambda state, create=True: base)
    calls = {"validate": 0}
    real_validate = route._validate_path

    def _validate_then_swap(base_dir, path):
        resolved = real_validate(base_dir, path)
        calls["validate"] += 1
        if swap:
            os.unlink(base / "notes.txt")
            os.symlink(outside, base / "notes.txt")
        return resolved

    monkeypatch.setattr(route, "_validate_path", _validate_then_swap)
    return calls


def _get():
    async def go():
        resp = await route.get_agent_file(AID, "notes.txt", server=_Server(), headers=_Headers())
        return await _serve(resp)
    return asyncio.run(go())


def test_swap_after_validate_is_refused_404(tmp_path, monkeypatch):
    calls = _setup(tmp_path, monkeypatch, swap=True)
    with pytest.raises(HTTPException) as ei:
        status, body = _get()
        assert SECRET not in body, "the route served the symlink target (R-2b)"
        pytest.fail(f"no refusal: status={status} body={body[:40]!r}")
    assert ei.value.status_code == 404
    assert calls["validate"] == 1, "the route must still validate the path with _validate_path"


def test_unswapped_download_still_serves_the_file(tmp_path, monkeypatch):
    calls = _setup(tmp_path, monkeypatch, swap=False)
    status, body = _get()
    assert status == 200 and body == NOTES, (status, body)
    assert calls["validate"] == 1
