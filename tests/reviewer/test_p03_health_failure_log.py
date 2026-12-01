"""v0.16.42 P0-3 follow-up: when the server never gets healthy, the rig says why (reviewer-authored).

At e064cc4a the smoke run stopped at check 1 ("no response after 120s") and the rig's cleanup trap removed the
stack before anyone could read the container log. The health-failure branch now prints the container's state
and its last 80 log lines, with database URLs masked (an image older than S-16 prints the password at
startup), before it exits.

The branch is run on its own with a stand-in `docker`; the rig itself is not run (it writes /tmp files a
smoke run on the same host uses).
"""

import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
RIG = ROOT / "scripts/smoke/smoke_test.sh"
PW = "pl" + "anted-pw-h1"

DOCKER = """#!/bin/sh
echo "docker $*" >> "$STUB_LOG"
case "$*" in
  *" ps -aq letta"*) echo ctr123 ;;
  "inspect "*) echo "exited exit=1 restarts=0" ;;
  *" logs --no-color --tail 80 letta"*)
    echo "Attempting to migrate database..."
    echo "Using database:  postgres""ql+pg8000://letta:${PLANTED}@localhost:5432/letta"
    echo "sqlalchemy.exc.ProgrammingError: planted failure"
    echo "cache at redis://:${PLANTED}@cache:6379/0"
    echo "ERROR: Database migration failed!" ;;
esac
exit 0
"""


def _branch():
    text = RIG.read_text()
    start = text.index('  bad "1. server healthy (no response on ${BASE} after 120s)"')
    end = text.index("  exit 1\nfi\n", start) + len("  exit 1\n")
    return text, text[start:end]


def _run(tmp_path):
    text, branch = _branch()
    defs = [ln for ln in text.splitlines() if re.match(r"^(ok|bad|_mask_db_urls)\(\)\s*\{", ln)]
    assert len(defs) == 3, defs
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "docker").write_text(DOCKER)
    (stub / "docker").chmod(0o755)
    script = "\n".join(["set -uo pipefail", "PASS=0; FAIL=0", "COMPOSE_FILE=c.yml; BASE=http://localhost:1", *defs, branch])
    env = {"PATH": f"{stub}{os.pathsep}/usr/bin:/bin", "STUB_LOG": str(tmp_path / "log"), "PLANTED": PW}
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=60)
    return r, (tmp_path / "log").read_text()


def test_health_failure_prints_state_and_masked_log(tmp_path):
    r, log = _run(tmp_path)
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert "  FAIL  1. server healthy" in out
    assert "container state: exited exit=1 restarts=0" in out
    assert "    | ERROR: Database migration failed!" in out
    assert "    | sqlalchemy.exc.ProgrammingError: planted failure" in out
    assert PW not in out, "the log dump printed a password"
    assert "letta:<redacted>@localhost" in out and "redis://:<redacted>@cache" in out
    assert out.index("ERROR: Database migration failed!") < out.index("aborting")
    assert "logs --no-color --tail 80 letta" in log


def test_the_dump_comes_before_the_exit_and_runs_no_teardown(tmp_path):
    _, log = _run(tmp_path)
    assert " down" not in log  # the trap does the teardown, after the dump
