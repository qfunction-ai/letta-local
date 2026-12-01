"""v0.16.42 P0-7, part 2: the pre-push hook fails closed on ruff and keeps letta/ free of undefined names
(reviewer-authored).

- If ruff can't run, the hook blocks. `python -m ruff` exits 1 for a missing module, the same code as
  "violations found", so before this the ruff step passed silently with no ruff at all.
- Undefined names (F821) in letta/ stay at zero, checked tree-wide with the repository's own ruff config on
  every push (the changed-file check only sees changed files, and runs --isolated).
Each case runs the real hook against a throwaway git repository with every GIT_* variable removed (see P0-10).
"""

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
HOOK = REPO / "scripts/hooks/pre-push"
PASS_T = "def test_ok():\n    assert True\n"
CLEAN_PY = "def f(x):\n    return x\n"
UNDEFINED_PY = "def f():\n    return name_that_does_not_exist\n"


def _module_ruff_runs():
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    r = subprocess.run([sys.executable, "-m", "ruff", "--version"], capture_output=True, text=True, env=env)
    return r.returncode == 0 and r.stdout.startswith("ruff ")


def _make_toy(tmp_path, ruff_works=True):
    if shutil.which("git") is None or shutil.which("bash") is None:
        pytest.skip("git and bash are required")
    repo = tmp_path / "toy"
    (repo / "tests/reviewer").mkdir(parents=True)
    (repo / "scripts/hooks").mkdir(parents=True)
    shutil.copy(HOOK, repo / "scripts/hooks/pre-push")
    shim = tmp_path / "py"
    # Prefer the project's own ruff (the interpreter running these tests); fall back to one on PATH.
    ruff = shutil.which("ruff")
    if not ruff_works:
        ruff_line = 'echo "No module named ruff" >&2; exit 1'
    elif _module_ruff_runs() or not ruff:
        ruff_line = f'exec "{sys.executable}" -m ruff "$@"'
    else:
        ruff_line = f'exec "{ruff}" "$@"'
    shim.write_text(f'#!/bin/bash\nif [ "$1" = "-m" ] && [ "$2" = "ruff" ]; then shift 2; {ruff_line}; fi\nexec "{sys.executable}" "$@"\n')
    shim.chmod(0o755)
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PYTEST"))}
    clean_env.pop("VIRTUAL_ENV", None)
    clean_env["GIT_CONFIG_NOSYSTEM"] = "1"
    clean_env["HOME"] = str(tmp_path)

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=clean_env).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")

    def commit(files, msg):
        for name, text in files.items():
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        git("add", "-A")
        git("commit", "-qm", msg)
        return git("rev-parse", "HEAD")

    def push(remote_sha):
        head = git("rev-parse", "HEAD")
        env = dict(clean_env)
        env["PYTHON"] = str(shim)
        return subprocess.run(
            ["bash", "scripts/hooks/pre-push"],
            cwd=repo,
            input=f"refs/heads/x {head} refs/heads/x {remote_sha}\n",
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )

    return commit, push


def _base(commit, letta_files):
    files = {"tests/test_v041_a.py": PASS_T, "tests/reviewer/test_r.py": PASS_T}
    files.update(letta_files)
    return commit(files, "base")


def test_clean_tree_passes(tmp_path):
    commit, push = _make_toy(tmp_path)
    base = _base(commit, {"letta/__init__.py": "", "letta/x.py": CLEAN_PY})
    commit({"tests/reviewer/test_r2.py": PASS_T}, "unrelated")
    r = push(base)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ruff: letta/ F821-clean (tree-wide)" in r.stdout


def test_undefined_name_in_an_unchanged_file_blocks(tmp_path):
    # The changed-file check can't see it (the file isn't in the pushed range); the tree-wide gate does.
    commit, push = _make_toy(tmp_path)
    base = _base(commit, {"letta/__init__.py": "", "letta/x.py": UNDEFINED_PY})
    commit({"tests/reviewer/test_r2.py": PASS_T}, "unrelated")
    r = push(base)
    assert r.returncode == 1
    assert "letta/x.py" in r.stderr and "F821" in r.stderr
    assert "the tree must stay at zero" in r.stderr


def test_gate_uses_the_repository_config(tmp_path):
    # ExceptionGroup is a builtin from Python 3.11: undefined for ruff's default target, defined for the repo's.
    commit, push = _make_toy(tmp_path)
    pyproject = '[tool.ruff]\ntarget-version = "py311"\n'
    eg = "def f():\n    return ExceptionGroup\n"
    base = _base(commit, {"pyproject.toml": pyproject, "letta/__init__.py": "", "letta/eg.py": eg})
    commit({"tests/reviewer/test_r2.py": PASS_T}, "unrelated")
    r = push(base)
    assert r.returncode == 0, r.stdout + r.stderr


def test_ruff_missing_blocks(tmp_path):
    commit, push = _make_toy(tmp_path, ruff_works=False)
    base = _base(commit, {"letta/__init__.py": "", "letta/x.py": CLEAN_PY})
    commit({"tests/reviewer/test_r2.py": PASS_T}, "unrelated")
    r = push(base)
    assert r.returncode == 1
    assert "ruff can't run" in r.stderr


def test_every_subprocess_in_this_file_passes_an_explicit_env():
    import ast

    tree = ast.parse(pathlib.Path(__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "subprocess.run":
            assert any(k.arg == "env" for k in node.keywords), ast.unparse(node)[:120]
