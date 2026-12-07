# tests/reviewer/test_i62_dirs.py  (reviewer-authored, Protocol v1.1; commit unchanged)
# I62-1: ensure_agent_dir warns and continues when fchown raises EPERM.
# I62-2: _agent_file_dir (the creating path, its default) creates a missing base dir.
# Modules are resolved at test time (importlib), so a sys.modules purge by
# another test file cannot leave these patches on stale module objects.
import errno
import importlib
import logging
import os
from types import SimpleNamespace


def _helper():
    return importlib.import_module("letta.helpers.agent_files")


def test_i62_1_fchown_eperm_warns_and_continues(tmp_path, monkeypatch, caplog):
    h = _helper()
    monkeypatch.setattr(h._pwd, "getpwnam", lambda name: SimpleNamespace(pw_uid=os.getuid() + 4242, pw_gid=os.getgid() + 4242))

    def _eperm(fd, uid, gid):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "fchown", _eperm)
    caplog.set_level(logging.WARNING)
    target = tmp_path / "agent-i621"

    h.ensure_agent_dir(target)  # must not raise

    assert target.is_dir() and not target.is_symlink()
    assert any("fchown failed" in r.getMessage() for r in caplog.records), [r.getMessage() for r in caplog.records]


def test_i62_2_agent_file_dir_creates_missing_base(tmp_path, monkeypatch):
    h = _helper()
    fp = importlib.import_module("letta.functions.function_sets.file_persistence")
    fps = importlib.import_module("letta.settings").file_persistence_settings

    def _no_letta_user(name):
        raise KeyError(name)

    monkeypatch.setattr(h._pwd, "getpwnam", _no_letta_user)
    monkeypatch.delenv("LETTA_AGENT_FILES_DIR", raising=False)
    base = tmp_path / "missing-parent" / "agent_files"
    monkeypatch.setattr(fps, "agent_files_dir", str(base))

    out = fp._agent_file_dir(SimpleNamespace(id="agent-i622"))  # default create=True

    assert base.is_dir(), "the missing base dir was not created (I62-2)"
    assert os.path.realpath(out) == os.path.realpath(base / "agent-i622") and (base / "agent-i622").is_dir()
