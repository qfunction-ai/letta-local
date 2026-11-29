"""Reviewer-authored (R-2 / I68-1). Do not edit; report problems instead.

Simulates the race: lstat sees a regular file inside the agent dir, then a
symlink to an outside "root-only" file is swapped in before open().
The root-side fallbacks must not return the outside file's content."""
import asyncio
import os

import pytest

import letta.functions.function_sets.file_persistence as fp
from letta.services.tool_executor.files_tool_executor import LettaFileToolExecutor

SECRET = "ROOT-ONLY-SECRET-7f3a"


class _State:
    id = "agent-t1"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    base = tmp_path / "agent_files" / _State.id
    base.mkdir(parents=True)
    target = os.path.join(str(base), "f.txt")
    with open(target, "w") as f:
        f.write("benign line\n")
    secret = tmp_path / "outside-secret.txt"
    secret.write_text(SECRET + "\n")

    monkeypatch.setattr(fp, "_agent_file_dir", lambda state, create=True: str(base))

    real_lstat = os.lstat
    swapped = {"done": False}

    def racing_lstat(p, *a, **kw):
        st = real_lstat(p, *a, **kw)
        if os.fspath(p) == target and not swapped["done"]:
            swapped["done"] = True
            os.unlink(target)
            os.symlink(str(secret), target)  # swap AFTER the check saw a regular file
        return st

    monkeypatch.setattr(os, "lstat", racing_lstat)
    ex = object.__new__(LettaFileToolExecutor)
    return ex, swapped


def test_open_fallback_refuses_swapped_symlink(setup):
    ex, swapped = setup
    out = ex._open_file_from_filesystem(_State(), "f.txt", None, None)
    assert swapped["done"], "precondition: the swap happened (lstat was called on the file)"
    assert out is None or SECRET not in out, f"outside file content returned: {out!r}"


def test_grep_fallback_refuses_swapped_symlink(setup):
    ex, swapped = setup
    out = asyncio.run(ex._grep_files_filesystem(_State(), pattern=SECRET))
    assert swapped["done"], "precondition: the swap happened (lstat was called on the file)"
    assert SECRET not in (out or ""), f"outside file content returned: {out!r}"


def test_open_fallback_still_reads_regular_file(tmp_path, monkeypatch):
    """Positive control: a plain file inside the agent dir is still readable."""
    base = tmp_path / "agent_files" / _State.id
    base.mkdir(parents=True)
    (base / "ok.txt").write_text("hello\n")
    monkeypatch.setattr(fp, "_agent_file_dir", lambda state, create=True: str(base))
    ex = object.__new__(LettaFileToolExecutor)
    out = ex._open_file_from_filesystem(_State(), "ok.txt", None, None)
    assert out is not None and "hello" in out
