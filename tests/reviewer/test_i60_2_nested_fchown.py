# tests/reviewer/test_i60_2_nested_fchown.py  (reviewer-authored, Protocol v1.1; commit unchanged)
# TestI602 / I60-2: promoting nested .staging/a/b/f creates a/ and a/b/
# through the ownership helper (fchown runs for each), and the file is
# promoted. Calls the real AsyncToolSandboxBase.promote_staging_files.
# pwd.getpwnam and os.fchown are patched on the shared modules, so this
# works wherever ensure_agent_dir lives.
import asyncio
import importlib
import os
import pwd
from types import SimpleNamespace


def _sandbox(agent_id):
    base_mod = importlib.import_module("letta.services.tool_sandbox.base")
    cls0 = base_mod.AsyncToolSandboxBase
    stubs = {name: (lambda *a, **k: None) for name in cls0.__abstractmethods__}
    cls = type("_I602Sandbox", (cls0,), stubs)
    sb = cls.__new__(cls)
    sb.agent_id = agent_id
    return sb


def test_nested_promotion_fchowns_each_new_dir(tmp_path, monkeypatch):
    fps = importlib.import_module("letta.settings").file_persistence_settings
    monkeypatch.setattr(fps, "agent_files_dir", str(tmp_path))
    monkeypatch.setattr(pwd, "getpwnam", lambda name: SimpleNamespace(pw_uid=os.getuid() + 4242, pw_gid=os.getgid() + 4242))
    chowned = set()

    def _record(fd, uid, gid):
        chowned.add(os.fstat(fd).st_ino)

    monkeypatch.setattr(os, "fchown", _record)

    agent_dir = tmp_path / "agent-i602"
    nested = agent_dir / ".staging" / "a" / "b"
    nested.mkdir(parents=True)
    (nested / "f").write_bytes(b"nested\n")

    asyncio.run(_sandbox("agent-i602").promote_staging_files())

    assert (agent_dir / "a" / "b" / "f").read_bytes() == b"nested\n", "the nested file was not promoted"
    a_ino = os.lstat(agent_dir / "a").st_ino
    ab_ino = os.lstat(agent_dir / "a" / "b").st_ino
    assert a_ino in chowned, "fchown did not run for a/ (I60-2)"
    assert ab_ino in chowned, "fchown did not run for a/b/ (I60-2)"
