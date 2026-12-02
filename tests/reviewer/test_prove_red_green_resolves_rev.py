"""v0.16.42: prove_red_green.sh resolves its <fix-commit> to a sha before using it in the worktree (reviewer).

The script runs `git -C <worktree> checkout <fix>^` and `<fix>` to swap product files. A relative rev such as
HEAD~1 then resolves against the worktree's own HEAD (the fix commit), not the caller's, so RED and GREEN
silently used the wrong commits. This builds a four-commit repo and proves the fix commit as HEAD~1.

Every git and script call here runs without the caller's GIT_* variables (the P0-10 convention). Git exports GIT_DIR (and others)
to hooks, and this file runs inside the pre-push hook: an inherited GIT_DIR would point these commands at
the caller's repository instead of the temporary one.
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "prove_red_green.sh"


def _clean_env(**extra: str) -> dict[str, str]:
    # Same convention as test_p010_hook_baseline.py and test_p07_hook_ruff_gate.py (P0-10).
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PYTEST"))}
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env.update(extra)
    return env


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=_clean_env())
    return r.stdout


def _commit(repo: Path, msg: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", "commit", "-q", "-m", msg)


def _relative_rev_proof(tmp_path: Path) -> subprocess.CompletedProcess:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "product.txt").write_text("old\n")
    _commit(repo, "c1: product old")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_product.py").write_text(
        "from pathlib import Path\n\n\ndef test_product_is_new():\n"
        "    assert (Path(__file__).resolve().parents[1] / 'product.txt').read_text() == 'new\\n'\n"
    )
    _commit(repo, "c2: test")
    (repo / "product.txt").write_text("new\n")
    _commit(repo, "c3: fix")
    (repo / "unrelated.txt").write_text("x\n")
    _commit(repo, "c4: unrelated, so the fix is HEAD~1")

    # The script runs `python -m pytest`, so put this interpreter first on PATH. Use a wrapper, not a
    # symlink: a venv's python finds its site-packages from the path it was started by, so a symlink in
    # another directory would start the base interpreter, without pytest.
    shim = tmp_path / "bin"
    shim.mkdir()
    py = shim / "python"
    py.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    py.chmod(0o755)
    env = _clean_env(PATH=f"{shim}{os.pathsep}{os.environ.get('PATH', '')}")
    pre = subprocess.run([str(py), "-c", "import pytest"], env=env, capture_output=True, text=True)
    assert pre.returncode == 0, f"harness problem, not the bug: the python on PATH can't import pytest\n{pre.stderr}"

    return subprocess.run(
        ["bash", str(SCRIPT), "HEAD~1", "tests/test_product.py"],
        cwd=repo, env=env, capture_output=True, text=True, timeout=120,
    )


def test_relative_fix_rev_proves_the_right_commit(tmp_path):
    r = _relative_rev_proof(tmp_path)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "RED-GREEN OK" in out, out


def test_an_inherited_git_dir_leaves_the_callers_repo_alone(tmp_path, monkeypatch):
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    _git(decoy, "init", "-q")
    (decoy / "keep.txt").write_text("keep\n")
    _commit(decoy, "decoy")
    config_before = (decoy / ".git" / "config").read_text()
    head_before = _git(decoy, "rev-parse", "HEAD")
    index_before = (decoy / ".git" / "index").read_bytes()

    # What a pre-push hook sees: GIT_DIR and GIT_WORK_TREE naming the repository being pushed.
    monkeypatch.setenv("GIT_DIR", str(decoy / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(decoy))
    (tmp_path / "work").mkdir()
    r = _relative_rev_proof(tmp_path / "work")

    assert (decoy / ".git" / "config").read_text() == config_before, "the caller's git config changed"
    assert _git(decoy, "rev-parse", "HEAD") == head_before, "the caller's HEAD moved"
    assert (decoy / ".git" / "index").read_bytes() == index_before, "the caller's index changed"
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "RED-GREEN OK" in out, out
