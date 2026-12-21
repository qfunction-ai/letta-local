# The list route does not report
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


def test_a_copy_writes_the_copy_and_leaves_the_original_untouched(tmp_path):
    """The copy is a COPY: the copy's content changes and the
    original is untouched.

    The memory repo's local storage copies a file. The write-outcome
    is what matters: the destination holds the new content, and the
    source is exactly as it was - a copy that wrote through to the
    original would make the write outcome wrong in a way nothing else
    would show.
    """
    import asyncio

    from letta.services.memory_repo.storage.local import LocalStorageBackend

    root = tmp_path / "repo"
    storage = LocalStorageBackend(str(root))

    async def go():
        await storage.upload_bytes("notes/original.txt", b"the original content")
        await storage.copy("notes/original.txt", "notes/copy.txt")
        # the copy is changed after the copy
        await storage.upload_bytes("notes/copy.txt", b"the copy's own content")
        return (
            await storage.download_bytes("notes/original.txt"),
            await storage.download_bytes("notes/copy.txt"),
        )

    original, copied = asyncio.run(go())

    # the ORIGINAL is untouched
    assert original == b"the original content", original
    # and the COPY carries its own content
    assert copied == b"the copy's own content", copied
