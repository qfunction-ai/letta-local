"""Reviewer-authored (R-2 / I68-1 / I71-3), version 2. Do not edit; report problems instead.

The swap happens inside open(): by then the code under test has already done its
pre-open lstat on a regular file, and a symlink to an outside "root-only" file is
put in place just before that file is opened. The root-side fallbacks must never
return the outside file's content.

(Version 1 swapped inside os.lstat. os.path.realpath also calls os.lstat, so the
swap fired before the code's own check, and the test could not go red.)"""
import asyncio
import builtins
import os

import pytest

import letta.functions.function_sets.file_persistence as fp
from letta.services.tool_executor.files_tool_executor import LettaFileToolExecutor

SECRET = "ROOT-ONLY-SECRET-7f3a"


class _State:
    id = "agent-t1"


@pytest.fixture
def agent_dir(tmp_path, monkeypatch):
    base = tmp_path / "agent_files" / _State.id
    base.mkdir(parents=True)
    target = os.path.join(str(base), "f.txt")
    with open(target, "w") as f:
        f.write("benign line\n")
    secret = tmp_path / "outside-secret.txt"
    secret.write_text(SECRET + "\n")
    monkeypatch.setattr(fp, "_agent_file_dir", lambda state, create=True: str(base))
    return base, target, str(secret)


def _swap_on_open(monkeypatch, target, secret, nth):
    """On the nth open() of `target`, replace it with a symlink to `secret` first."""
    real_open = builtins.open
    calls = {"n": 0, "swapped": False}

    def racing_open(p, *a, **kw):
        if isinstance(p, (str, bytes, os.PathLike)) and os.fspath(p) == target:
            calls["n"] += 1
            if calls["n"] == nth and not calls["swapped"]:
                calls["swapped"] = True
                os.unlink(target)
                os.symlink(secret, target)
        return real_open(p, *a, **kw)

    monkeypatch.setattr(builtins, "open", racing_open)
    return calls


def _ex():
    return object.__new__(LettaFileToolExecutor)


def test_open_fallback_refuses_swap_at_open(agent_dir, monkeypatch):
    base, target, secret = agent_dir
    calls = _swap_on_open(monkeypatch, target, secret, nth=1)
    out = _ex()._open_file_from_filesystem(_State(), "f.txt", None, None)
    assert calls["swapped"], "precondition: the swap happened at open()"
    assert out is None or SECRET not in out, f"outside file content returned: {out!r}"


@pytest.mark.parametrize("nth", [1, 2])
def test_grep_fallback_refuses_swap_at_any_open(agent_dir, monkeypatch, nth):
    base, target, secret = agent_dir
    calls = _swap_on_open(monkeypatch, target, secret, nth=nth)
    out = asyncio.run(_ex()._grep_files_filesystem(_State(), pattern=SECRET))
    assert calls["swapped"], f"precondition: open() #{nth} of the file happened"
    assert SECRET not in (out or ""), f"outside file content returned (swap at open #{nth}): {out!r}"


def test_open_fallback_still_reads_regular_file(tmp_path, monkeypatch):
    """Positive control: a plain file inside the agent dir is still readable."""
    base = tmp_path / "agent_files" / _State.id
    base.mkdir(parents=True)
    (base / "ok.txt").write_text("hello\n")
    monkeypatch.setattr(fp, "_agent_file_dir", lambda state, create=True: str(base))
    out = _ex()._open_file_from_filesystem(_State(), "ok.txt", None, None)
    assert out is not None and "hello" in out


def test_open_fallback_missing_file_returns_none(tmp_path, monkeypatch):
    """A file that isn't on disk returns None (the caller then raises its 'not attached' error)."""
    base = tmp_path / "agent_files" / _State.id
    base.mkdir(parents=True)
    monkeypatch.setattr(fp, "_agent_file_dir", lambda state, create=True: str(base))
    assert _ex()._open_file_from_filesystem(_State(), "nope.txt", None, None) is None
