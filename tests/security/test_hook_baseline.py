"""The pre-push hook's pytest step has a baseline, like its ruff step, and its
rig-function check reads past here-strings.

The hook blocks only on test failures that are NEW relative to the remote tip. It still fails closed: a
collection error, an unparsable failure list or no remote tip to compare with (a new branch) blocks.
P0-15: the rig-function check treated a here-string (`<<< "SELECT ..."`) as a heredoc tagged SELECT and
skipped every line after it, so most of the rig went unchecked.
Each case runs the real hook against a throwaway git repository, with every GIT_* variable removed: when this
test itself runs inside the hook (git push exports GIT_DIR), an inherited GIT_DIR would point the throwaway
repo's git commands at the real repository.
"""

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
HOOK = REPO / "scripts/hooks/pre-push"
ZERO = "0" * 40

PASS_T = "def test_ok():\n    assert True\n"
PRE_FAIL = "def test_ok():\n    assert True\n\ndef test_pre():\n    assert False\n"
PRE_FIXED = "def test_ok():\n    assert True\n\ndef test_pre():\n    assert True\n"


@pytest.fixture
def toy(tmp_path):
    if shutil.which("git") is None or shutil.which("bash") is None:
        pytest.skip("git and bash are required")
    repo = tmp_path / "toy"
    (repo / "tests/reviewer").mkdir(parents=True)
    (repo / "scripts/hooks").mkdir(parents=True)
    shutil.copy(HOOK, repo / "scripts/hooks/pre-push")
    shim = tmp_path / "py"
    ruff = shutil.which("ruff")
    ruff_line = f'exec "{ruff}" "$@"' if ruff else f'exec "{sys.executable}" -m ruff "$@"'
    shim.write_text(f'#!/bin/bash\nif [ "$1" = "-m" ] && [ "$2" = "ruff" ]; then shift 2; {ruff_line}; fi\nexec "{sys.executable}" "$@"\n')
    shim.chmod(0o755)

    # The hook runs inside `git push`, which exports GIT_DIR (and friends) for the repository being pushed.
    # Every git call here, and the hook under test, must see only the throwaway repo: strip all GIT_* vars.
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PYTEST"))}
    clean_env.pop("VIRTUAL_ENV", None)
    clean_env["GIT_CONFIG_NOSYSTEM"] = "1"
    clean_env["HOME"] = str(tmp_path)  # no global config either: identity comes only from the toy repo

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=clean_env).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")

    def commit(files, msg):
        for name, text in files.items():
            path = repo / name
            if text is None:
                path.unlink()
            else:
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

    return SimpleToy(commit, push, git)


class SimpleToy:
    def __init__(self, commit, push, git):
        self.commit, self.push, self.git = commit, push, git


def _base(toy, v041=PRE_FAIL):
    return toy.commit({"tests/test_v041_a.py": v041, "tests/reviewer/test_r.py": PASS_T}, "base")


def test_preexisting_failure_does_not_block(toy):
    base = _base(toy)
    toy.commit({"tests/reviewer/test_r2.py": PASS_T}, "unrelated")
    r = toy.push(base)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "all present at the remote tip" in r.stdout
    assert "test_v041_a.py::test_pre" in r.stdout


def test_new_failure_blocks(toy):
    base = _base(toy)
    toy.commit({"tests/reviewer/test_new.py": "def test_new():\n    assert False\n"}, "new failing test")
    r = toy.push(base)
    assert r.returncode == 1
    assert "NEW failure" in r.stderr and "test_new.py::test_new" in r.stderr


def test_regression_against_a_clean_tip_blocks(toy):
    _base(toy)
    clean = toy.commit({"tests/test_v041_a.py": PRE_FIXED}, "fix")
    toy.commit({"tests/test_v041_a.py": PRE_FAIL}, "regress")
    r = toy.push(clean)
    assert r.returncode == 1
    assert "NEW failure" in r.stderr


def test_new_branch_without_a_tip_blocks(toy):
    _base(toy)
    r = toy.push(ZERO)
    assert r.returncode == 1
    assert "no baseline comparison possible" in r.stderr


def test_collection_error_blocks(toy):
    base = _base(toy)
    toy.commit({"tests/reviewer/test_bad.py": "def broken(:\n"}, "syntax error")
    r = toy.push(base)
    assert r.returncode == 1
    assert "rc=2" in r.stderr


def test_all_green_passes(toy):
    base = _base(toy, v041=PRE_FIXED)
    toy.commit({"tests/reviewer/test_r2.py": PASS_T}, "more")
    r = toy.push(base)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "pre-push: ruff + pytest + rig-function check clean" in r.stdout


def test_baseline_worktree_is_cleaned_up(toy):
    base = _base(toy)
    toy.commit({"tests/reviewer/test_r2.py": PASS_T}, "unrelated")
    toy.push(base)
    assert len(toy.git("worktree", "list").splitlines()) == 1


# ---------------------------------------------------------------- P0-15: rig-function check

RIG_HEAD = "#!/usr/bin/env bash\n_known() { :; }\n_known\n"
HERE_STRING = 'x="$(cat <<< "SELECT 1")"\n'


def test_rig_function_check_reads_past_a_here_string(toy):
    base = _base(toy, v041=PRE_FIXED)
    toy.commit({"scripts/smoke/smoke_test.sh": RIG_HEAD + HERE_STRING + "_never_defined arg\n"}, "rig")
    r = toy.push(base)
    assert r.returncode == 1
    assert "UNDEFINED RIG FUNCTIONS: _never_defined" in r.stderr


def test_rig_function_check_still_skips_real_heredoc_bodies(toy):
    base = _base(toy, v041=PRE_FIXED)
    body = RIG_HEAD + HERE_STRING + "python3 - <<'PY'\n_not_bash arg\nPY\n_known\n"
    toy.commit({"scripts/smoke/smoke_test.sh": body}, "rig")
    r = toy.push(base)
    assert r.returncode == 0, r.stdout + r.stderr


def test_runs_isolated_even_inside_a_git_hook(toy, tmp_path, monkeypatch):
    # Simulate being run by the hook during `git push` from another repository.
    # This test's own git calls must not inherit GIT_* either: inside a real push, a bare `git init` here
    # would re-initialise the repository being pushed (and set core.bare there).
    clean = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    victim = tmp_path / "victim"
    subprocess.run(["git", "init", "-q", str(victim)], check=True, capture_output=True, env=clean)
    monkeypatch.setenv("GIT_DIR", str(victim / ".git"))
    base = _base(toy)
    toy.commit({"tests/reviewer/test_r2.py": PASS_T}, "unrelated")
    toy.push(base)
    out = subprocess.run(["git", "-C", str(victim), "log", "--oneline"], capture_output=True, text=True, env=clean)
    assert out.stdout == ""  # no commits landed in the other repository
    cfg = subprocess.run(["git", "-C", str(victim), "config", "--get", "core.bare"], capture_output=True, text=True, env=clean)
    assert cfg.stdout.strip() != "true"


def test_every_git_call_in_this_file_passes_an_explicit_env():
    import ast

    tree = ast.parse(pathlib.Path(__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "subprocess.run":
            assert any(k.arg == "env" for k in node.keywords), ast.unparse(node)[:120]


# ---------------------------------------------------------------------------
# The pytest folder is resolved per worktree (tests/security, else
# tests/reviewer, neither refuses), and a ref with no remote tip gets the
# newest ancestor on an origin branch as its baseline (origin/main only as
# the fallback).
# ---------------------------------------------------------------------------


def _folder_toy(tmp_path, folder):
    """A toy repo whose test folder is exactly `folder` ("tests/security",
    "tests/reviewer" or None), with the hook copied in and a python shim so
    the hook's ruff and pytest run under this suite's interpreter."""
    if shutil.which("git") is None or shutil.which("bash") is None:
        pytest.skip("git and bash are required")
    repo = tmp_path / "toy"
    if folder:
        (repo / folder).mkdir(parents=True)
    (repo / "scripts/hooks").mkdir(parents=True)
    shutil.copy(HOOK, repo / "scripts/hooks/pre-push")
    shim = tmp_path / "py"
    ruff = shutil.which("ruff")
    ruff_line = f'exec "{ruff}" "$@"' if ruff else f'exec "{sys.executable}" -m ruff "$@"'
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
            if text is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
        git("add", "-A")
        git("commit", "-qm", msg)
        return git("rev-parse", "HEAD")

    def push(remote_sha, local_sha=None):
        head = local_sha or git("rev-parse", "HEAD")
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

    return SimpleToy(commit, push, git)


def test_the_hook_resolves_a_security_only_folder(tmp_path):
    toy = _folder_toy(tmp_path, "tests/security")
    toy.commit({"tests/test_v041_a.py": PASS_T, "tests/security/test_s.py": PASS_T}, "base")
    r = toy.push(toy.git("rev-parse", "HEAD"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "tests/security" in r.stdout, r.stdout + r.stderr


def test_the_hook_resolves_a_reviewer_only_folder(tmp_path):
    toy = _folder_toy(tmp_path, "tests/reviewer")
    toy.commit({"tests/test_v041_a.py": PASS_T, "tests/reviewer/test_r.py": PASS_T}, "base")
    r = toy.push(toy.git("rev-parse", "HEAD"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "tests/reviewer" in r.stdout, r.stdout + r.stderr


def test_the_hook_refuses_a_worktree_with_neither_folder(tmp_path):
    toy = _folder_toy(tmp_path, None)
    toy.commit({"base.txt": "one\n"}, "base")
    r = toy.push(toy.git("rev-parse", "HEAD"))
    assert r.returncode == 1
    assert "neither tests/security nor tests/reviewer" in r.stderr, r.stderr


def test_a_new_ref_gets_the_newest_origin_branch_tip_as_its_baseline(tmp_path):
    """The staging scenario: the pushed commit sits on a branch tip other
    than main and has no remote tip of its own. The baseline must be that
    branch tip, not the merge-base with origin/main. The .py file carries
    an undefined name at the base (main), is fixed at the origin branch
    tip, and re-breaks in the pushed commit — so the hook must report a
    NEW ruff error (clean at the branch tip) and block. With the old
    merge-base-with-origin/main baseline the error is pre-existing there
    too, the hook would proceed and exit 0."""
    toy = _folder_toy(tmp_path, "tests/reviewer")
    base_main = toy.commit(
        {"tests/test_v041_a.py": PASS_T, "tests/reviewer/test_r.py": PASS_T, "checked.py": "missing_fn_xyz()\n"},
        "base with the undefined name",
    )
    toy.git("update-ref", "refs/remotes/origin/main", base_main)
    branch_tip = toy.commit({"checked.py": "print('fixed')\n"}, "the origin branch tip fixes it")
    toy.git("update-ref", "refs/remotes/origin/topic", branch_tip)
    toy.commit({"checked.py": "missing_fn_xyz()\n"}, "the pushed commit re-breaks it")
    r = toy.push(ZERO)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "ruff: NEW errors" in r.stderr, r.stdout + r.stderr


def test_a_test_moved_across_folders_keeps_its_baseline_failure(tmp_path):
    """The folder move must not turn an already-failing test into a NEW
    failure: the baseline has tests/reviewer/test_x.py failing, the pushed
    commit moves it to tests/security/test_x.py unchanged — the baseline
    failure list is mapped onto the pushed folder before the comparison,
    so the push passes as pre-existing."""
    toy = _folder_toy(tmp_path, "tests/reviewer")
    base = toy.commit(
        {"tests/test_v041_a.py": PASS_T, "tests/reviewer/test_x.py": PRE_FAIL, "checked.py": "print('ok')\n"},
        "base with one failing test in the reviewer folder",
    )
    # the move: the same file, same failing content, in tests/security
    toy.commit(
        {"tests/reviewer/test_x.py": None, "tests/security/test_x.py": PRE_FAIL},
        "move the test folder",
    )
    r = toy.push(base)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "all present at the remote tip" in r.stdout, r.stdout + r.stderr


def test_a_new_failure_in_the_moved_folder_still_blocks(tmp_path):
    """A test that is NEW in the moved folder still blocks: the baseline
    has tests/reviewer/test_x.py passing, the pushed commit adds a failing
    tests/security/test_y.py — not covered by the folder mapping."""
    toy = _folder_toy(tmp_path, "tests/reviewer")
    base = toy.commit(
        {"tests/test_v041_a.py": PASS_T, "tests/reviewer/test_x.py": PASS_T, "checked.py": "print('ok')\n"},
        "base all green",
    )
    toy.commit(
        {"tests/security/test_x.py": PASS_T, "tests/security/test_y.py": PRE_FAIL},
        "move the folder and add a failing test",
    )
    r = toy.push(base)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "NEW failure" in r.stderr and "test_y" in r.stderr, r.stdout + r.stderr
