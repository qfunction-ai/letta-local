# tests/reviewer/test_r3_list_symlinks.py  (reviewer-authored, Protocol v1.1; commit unchanged)
# R-3: the list route does not report symlinks (to files or to dirs).
# Calls the real list_agent_files coroutine with a stub server.
import asyncio
import os

import letta.server.rest_api.routers.v1.agent_files as route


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


def test_list_excludes_symlinks(tmp_path, monkeypatch):
    base = tmp_path / "agent-r3"
    base.mkdir()
    (base / "real.txt").write_bytes(b"12345")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_bytes(b"x" * 1000)
    os.symlink(outside / "secret.txt", base / "link.txt")
    os.symlink(outside, base / "linkdir")

    monkeypatch.setattr(route, "_agent_file_dir", lambda state, create=True: base)

    resp = asyncio.run(route.list_agent_files("agent-r3", prefix=None, server=_Server(), headers=_Headers()))

    names = sorted(f.name for f in resp.files)
    assert names == ["real.txt"], names
    assert resp.total_size == 5, resp.total_size

