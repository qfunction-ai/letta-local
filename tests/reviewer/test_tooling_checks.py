"""Tooling checks: the CI self-test and the grep gate.

P0-1: the smoke rig and post_evidence.sh refuse to start without SMOKE_IMAGE and SMOKE_PROMPT_MODEL (no
default image tag; check 19 can't silently go unobserved).
P0-5: check 27 read ${PC_RAW} before assigning it (the rig printed "PC_RAW: unbound variable").
P0-13: post_evidence.sh has no default issue, takes GH_TOKEN_CMD like post_log.sh (run before the preflight
and again before posting), and checks it can read the issue before the rig runs.
P0-16: the rig's self-test and refusal paths start no container, so they must not run the cleanup trap's
`docker compose down -v` (which would remove a running smoke stack and its volumes).
The CI half of this part (P0-12/P0-6) is in test_ci_self_checks.py, which lands with the workflow change.

Every subprocess gets an explicit env with no GIT_* variables (this file runs inside the pre-push hook). The
rig is only run on paths that stop before its header (which writes /tmp/letta_rig_probe_markers), so this file
can't disturb a smoke run on the same host; the smoke run itself is the positive control for P0-1.
"""

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
RIG = ROOT / "scripts/smoke/smoke_test.sh"
POST = ROOT / "scripts/smoke/post_evidence.sh"

STUB = """#!/bin/sh
echo "$(basename "$0") $*" >> "$STUB_LOG"
exit 1
"""

GH_STUB = """#!/bin/sh
[ "$1 $2 $3" = "api -X POST" ] && cat > /dev/null
echo "${GH_TOKEN:-}|$*" >> "$GH_LOG"
[ "${FAKE_GH_RC:-0}" = "0" ] || exit "$FAKE_GH_RC"
case "$*" in *"-X POST"*) echo "https://example.invalid/comment/1" ;; *) echo 7 ;; esac
"""

FAKE_RIG = """#!/bin/bash
touch "$RIG_MARK"
echo "  PASS  1. fake"
"""

MINT = 'n=$(( $(cat "$MINT_COUNT" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$MINT_COUNT"; echo "tok-$n"'


def _base_env(tmp_path, stubs):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PYTEST", "SMOKE_", "EVIDENCE_", "GH_"))}
    env.pop("OLD_IMAGE", None)
    env.pop("NEW_IMAGE", None)
    env["PATH"] = f"{stubs}{os.pathsep}{pathlib.Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
    env["HOME"] = str(tmp_path)
    return env


@pytest.fixture
def stubs(tmp_path):
    d = tmp_path / "stubbin"
    d.mkdir()
    for name in ("docker", "curl"):
        (d / name).write_text(STUB)
        (d / name).chmod(0o755)
    (d / "gh").write_text(GH_STUB)
    (d / "gh").chmod(0o755)
    return d


# ------------------------------------------------------------------ the rig (P0-1, P0-16)


def _run_rig(tmp_path, stubs, **extra):
    env = _base_env(tmp_path, stubs)
    env["STUB_LOG"] = str(tmp_path / "stub.log")
    env.update(extra)
    r = subprocess.run(["bash", str(RIG)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    log = (tmp_path / "stub.log").read_text() if (tmp_path / "stub.log").exists() else ""
    return r, log


def test_rig_refuses_without_image(tmp_path, stubs):
    r, log = _run_rig(tmp_path, stubs, SMOKE_PROMPT_MODEL="m")
    assert r.returncode == 2, r.stdout[-500:] + r.stderr[-500:]
    assert "REFUSED" in r.stderr and "SMOKE_IMAGE" in r.stderr
    assert log == "", f"the refusal ran commands: {log}"


def test_rig_refuses_without_prompt_model(tmp_path, stubs):
    r, log = _run_rig(tmp_path, stubs, SMOKE_IMAGE="img:x")
    assert r.returncode == 2, r.stdout[-500:] + r.stderr[-500:]
    assert "REFUSED" in r.stderr and "SMOKE_PROMPT_MODEL" in r.stderr
    assert log == "", f"the refusal ran commands: {log}"


def test_rig_has_no_default_image():
    assert "letta-local:smoke}" not in RIG.read_text()


def test_self_test_does_not_touch_docker(tmp_path, stubs):
    r, log = _run_rig(tmp_path, stubs, SMOKE_SELF_TEST="1")
    assert r.returncode == 0, r.stdout[-800:]
    assert "== self-test: all planted leaks tripped their verdict functions ==" in r.stdout
    assert "docker" not in log, f"the self-test ran docker: {log}"


# ------------------------------------------------------------------ check 27 (P0-5)


def test_check27_positive_control_captured_before_use():
    text = RIG.read_text()
    assigned = text.index('PC_RAW="$(')
    first_use = text.index("${PC_RAW}")
    assert assigned < first_use, "check 27 reads ${PC_RAW} before assigning it"


# ------------------------------------------------------------------ post_evidence.sh (P0-1, P0-13)


@pytest.fixture
def tree(tmp_path):
    smoke = tmp_path / "tree/scripts/smoke"
    smoke.mkdir(parents=True)
    shutil.copy(POST, smoke / "post_evidence.sh")
    scanner = ROOT / "scripts/secret_scan.py"  # P0-4: post_evidence.sh runs the shared scan
    if scanner.exists():
        shutil.copy(scanner, smoke.parent / "secret_scan.py")
    for rig in ("smoke_test.sh", "upg_witness.sh"):
        (smoke / rig).write_text(FAKE_RIG)
    return tmp_path / "tree"


def _run_post(tmp_path, stubs, tree, kind="smoke", **extra):
    env = _base_env(tmp_path, stubs)
    env.update(
        STUB_LOG=str(tmp_path / "stub.log"),
        GH_LOG=str(tmp_path / "gh.log"),
        RIG_MARK=str(tmp_path / "rig.ran"),
        MINT_COUNT=str(tmp_path / "mint.count"),
        EVIDENCE_REPO="o/r",
        EVIDENCE_LABEL="t",
        EVIDENCE_OUT=str(tmp_path / "out"),
    )
    env.update(extra)
    r = subprocess.run(
        ["bash", str(tree / "scripts/smoke/post_evidence.sh"), kind], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
    )
    gh = (tmp_path / "gh.log").read_text().splitlines() if (tmp_path / "gh.log").exists() else []
    return r, gh, (tmp_path / "rig.ran").exists()


SMOKE_INPUTS = {"SMOKE_IMAGE": "img:x", "SMOKE_PROMPT_MODEL": "m"}


def test_post_refuses_without_issue(tmp_path, stubs, tree):
    r, gh, ran = _run_post(tmp_path, stubs, tree, GH_TOKEN="t0", **SMOKE_INPUTS)
    assert r.returncode == 4, r.stdout + r.stderr
    assert "EVIDENCE_ISSUE" in r.stderr
    assert not ran and gh == []


def test_post_refuses_without_prompt_model(tmp_path, stubs, tree):
    r, gh, ran = _run_post(tmp_path, stubs, tree, GH_TOKEN="t0", EVIDENCE_ISSUE="7", SMOKE_IMAGE="img:x")
    assert r.returncode == 4, r.stdout + r.stderr
    assert "SMOKE_PROMPT_MODEL" in r.stderr
    assert not ran and gh == []


def test_post_upg_refuses_without_new_image(tmp_path, stubs, tree):
    r, gh, ran = _run_post(tmp_path, stubs, tree, kind="upg", GH_TOKEN="t0", EVIDENCE_ISSUE="7", OLD_IMAGE="img:old")
    assert r.returncode == 4, r.stdout + r.stderr
    assert "NEW_IMAGE" in r.stderr
    assert not ran and gh == []


def test_post_refuses_when_issue_unreadable(tmp_path, stubs, tree):
    r, gh, ran = _run_post(tmp_path, stubs, tree, GH_TOKEN="t0", EVIDENCE_ISSUE="7", FAKE_GH_RC="1", **SMOKE_INPUTS)
    assert r.returncode == 4, r.stdout + r.stderr
    assert not ran
    assert gh == ["t0|api repos/o/r/issues/7 --jq .number"], gh


def test_post_refuses_when_token_cmd_fails(tmp_path, stubs, tree):
    r, gh, ran = _run_post(tmp_path, stubs, tree, EVIDENCE_ISSUE="7", **{"GH_TOKEN_CMD": "exit 1"}, **SMOKE_INPUTS)
    assert r.returncode == 4, r.stdout + r.stderr
    assert not ran and gh == []


def test_post_token_cmd_runs_before_preflight_and_before_posting(tmp_path, stubs, tree):
    r, gh, ran = _run_post(tmp_path, stubs, tree, EVIDENCE_ISSUE="7", **{"GH_TOKEN_CMD": MINT}, **SMOKE_INPUTS)
    assert r.returncode == 0, r.stdout + r.stderr
    assert ran
    assert gh[0] == "tok-1|api repos/o/r/issues/7 --jq .number", gh
    assert len(gh) == 2 and gh[1].startswith("tok-2|api -X POST repos/o/r/issues/7/comments"), gh


def test_post_dry_run_needs_no_issue_or_github(tmp_path, stubs, tree):
    # Control: a dry run posts nothing, so it needs neither an issue nor GitHub access.
    r, gh, ran = _run_post(tmp_path, stubs, tree, EVIDENCE_DRY_RUN="1", **SMOKE_INPUTS)
    assert r.returncode == 0, r.stdout + r.stderr
    assert ran and gh == []


def test_post_self_test_still_passes(tmp_path, stubs):
    env = _base_env(tmp_path, stubs)
    r = subprocess.run(["bash", str(POST), "self-test"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "all passed" in r.stdout, r.stdout + r.stderr
