"""v0.16.42: prove_red_green.sh keeps the worktree's index in step with its files (reviewer-authored).

v1.2 restored a deleted product file for RED with `git checkout <fix>^ -- f`, which also stages it, and
removed it for GREEN with `rm -f`, which doesn't unstage it. A test that reads the index (`git ls-files`)
then still saw the deleted file at GREEN: a commit that renamed files could never prove GREEN (Interim-250,
the naming sweep's plan-file renames). Added files had the mirror problem at RED.

Every git and script call runs without the caller's GIT_* variables (P0-10): this file runs inside the
pre-push hook.
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "prove_red_green.sh"


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PYTEST"))}
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env.update(extra)
    return env


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=_clean_env()).stdout


def _commit(repo, msg):
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", "commit", "-q", "-m", msg)


def _prove(tmp_path, change):
    repo = tmp_path / "repo"
    (repo / "plans").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "plans" / "OLD_NAME.md").write_text("plan\n")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_index.py").write_text(
        "import subprocess\n\n\ndef test_the_index_has_only_the_new_name():\n"
        "    names = subprocess.run(['git', 'ls-files'], capture_output=True, text=True, check=True).stdout.split()\n"
        "    assert 'plans/OLD_NAME.md' not in names and 'plans/NEW_NAME.md' in names, names\n"
    )
    _commit(repo, "base: old name, and the test")
    change(repo)
    _commit(repo, "the fix")
    shim = tmp_path / "bin"
    shim.mkdir()
    py = shim / "python"
    py.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    py.chmod(0o755)
    env = _clean_env(PATH=f"{shim}{os.pathsep}{os.environ.get('PATH', '')}")
    pre = subprocess.run([str(py), "-c", "import pytest"], env=env, capture_output=True, text=True)
    assert pre.returncode == 0, f"harness problem, not the bug: the python on PATH can't import pytest\n{pre.stderr}"
    r = subprocess.run(["bash", str(SCRIPT), "HEAD", "tests/test_index.py"], cwd=repo, env=env, capture_output=True, text=True, timeout=120)
    return r.stdout + r.stderr, r.returncode


def test_a_rename_proves_red_then_green(tmp_path):
    out, rc = _prove(tmp_path, lambda repo: _git(repo, "mv", "plans/OLD_NAME.md", "plans/NEW_NAME.md"))
    assert rc == 0 and "RED-GREEN OK" in out, out
    assert "1 failed" in out.split("== GREEN")[0], out  # RED failed on the index, before GREEN


def test_a_delete_and_an_add_in_separate_files_prove_too(tmp_path):
    def change(repo):
        (repo / "plans" / "NEW_NAME.md").write_text("a different plan\n")
        _git(repo, "rm", "-q", "plans/OLD_NAME.md")

    out, rc = _prove(tmp_path, change)
    assert rc == 0 and "RED-GREEN OK" in out, out
