"""v0.16.42 P0-4: one secret scan in the repository (reviewer-authored).

post_evidence.sh had its own inline pattern list, and the reviewer kit's post_log.sh another, with different
coverage (bearer tokens, JWTs and secret-like assignments were only in the kit's). scripts/secret_scan.py is
now the one scan: post_evidence.sh runs it on every log before posting and refuses if it hits or can't run.
It prints pattern names and line numbers, never the matched value. Approved fixtures come from an allowlist
file (SECRET_SCAN_ALLOW); values that must not be named in a public repository come from an extra-patterns
file outside it (SECRET_SCAN_EXTRA).

Samples are assembled at runtime so this file contains no secret-shaped literals.
Every subprocess gets an explicit env with no GIT_* variables (this file runs inside the pre-push hook).
"""

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCAN = ROOT / "scripts/secret_scan.py"
POST = ROOT / "scripts/smoke/post_evidence.sh"

SAMPLES = {
    "github-token": "token " + "gh" + "p_" + "a1" * 15,
    "api-key": "key " + "s" + "k-" + "b2" * 12,
    "aws-key": "AK" + "IA" + "C3D4E5F6G7H8J9K2",
    "private-key": "-----" + "BEGIN RSA PRIV" + "ATE KEY-----",
    "slack-token": "xo" + "xb-" + "1234567890-abc",
    "bearer": "Authorization: " + "Bea" + "rer " + "c" * 24,
    "jwt": "ey" + "J" + "d" * 12 + "." + "e" * 12 + ".sig",
    "db-url-password": "postgres" + "ql://user:" + "pw" + "@db:5432/x",
    "pgpassword": "PGPASS" + "WORD=" + "f" * 8,
    "secret-assign": "API" + "_KEY=" + "g" * 10,
}


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "SECRET_SCAN_", "EVIDENCE_", "GH_"))}
    env.update(extra)
    return env


def _scan(tmp_path, text, **extra):
    f = tmp_path / "log.txt"
    f.write_text(text)
    return subprocess.run([sys.executable, str(SCAN), str(f)], capture_output=True, text=True, env=_env(**extra), timeout=60)


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_each_pattern_hits(tmp_path, name):
    r = _scan(tmp_path, "ok line\n" + SAMPLES[name] + "\n")
    assert r.returncode == 1, r.stdout + r.stderr
    assert f"[{name}]" in r.stdout and "at lines: 2" in r.stdout


def test_clean_text_passes(tmp_path):
    r = _scan(tmp_path, "== smoke: PASS=67 FAIL=0 ==\nmax_tokens=512\nAuthorization header present\n")
    assert r.returncode == 0, r.stdout


def test_values_are_never_printed(tmp_path):
    r = _scan(tmp_path, "\n".join(SAMPLES.values()) + "\n")
    assert r.returncode == 1
    for value in SAMPLES.values():
        assert value not in r.stdout + r.stderr


def test_allowlist_masks_exact_fixtures_only(tmp_path):
    allow = tmp_path / "allow"
    allow.write_text(SAMPLES["secret-assign"] + "\n")
    assert _scan(tmp_path, SAMPLES["secret-assign"] + "\n", **{"SECRET_SCAN_ALLOW": str(allow)}).returncode == 0
    r = _scan(tmp_path, SAMPLES["secret-assign"] + " " + SAMPLES["github-token"] + "\n", **{"SECRET_SCAN_ALLOW": str(allow)})
    assert r.returncode == 1 and "[github-token]" in r.stdout


def test_extra_patterns_file(tmp_path):
    extra = tmp_path / "extra"
    extra.write_text("private-word\tzq-private-[0-9]+\n")
    r = _scan(tmp_path, "see zq-private-42\n", **{"SECRET_SCAN_EXTRA": str(extra)})
    assert r.returncode == 1 and "[private-word]" in r.stdout
    extra.write_text("no tab here\n")
    assert _scan(tmp_path, "x\n", **{"SECRET_SCAN_EXTRA": str(extra)}).returncode == 2


def test_usage_and_unreadable_file_are_errors(tmp_path):
    assert subprocess.run([sys.executable, str(SCAN)], capture_output=True, env=_env(), timeout=60).returncode == 2
    r = subprocess.run([sys.executable, str(SCAN), str(tmp_path / "missing")], capture_output=True, env=_env(), timeout=60)
    assert r.returncode == 2


def test_the_scanner_does_not_match_itself():
    r = subprocess.run([sys.executable, str(SCAN), str(SCAN)], capture_output=True, text=True, env=_env(), timeout=60)
    assert r.returncode == 0, r.stdout


FAKE_RIG = '#!/bin/bash\necho "  PASS  1. fake"\necho "$RIG_LINE"\n'


def _post(tmp_path, rig_line, with_scanner=True):
    smoke = tmp_path / "tree/scripts/smoke"
    smoke.mkdir(parents=True)
    shutil.copy(POST, smoke / "post_evidence.sh")
    if with_scanner:
        shutil.copy(SCAN, smoke.parent / "secret_scan.py")
    (smoke / "smoke_test.sh").write_text(FAKE_RIG)
    env = _env(
        EVIDENCE_DRY_RUN="1",
        EVIDENCE_LABEL="t",
        EVIDENCE_OUT=str(tmp_path / "out"),
        SMOKE_IMAGE="img:x",
        SMOKE_PROMPT_MODEL="m",
        RIG_LINE=rig_line,
        HOME=str(tmp_path),
    )
    return subprocess.run(
        ["bash", str(smoke / "post_evidence.sh"), "smoke"], cwd=tmp_path, capture_output=True, text=True, env=env, timeout=120
    )


def test_post_evidence_uses_the_shared_scan(tmp_path):
    # A bearer token: the shared scan knows it; post_evidence.sh's old inline list did not.
    r = _post(tmp_path, SAMPLES["bearer"])
    assert r.returncode == 2, r.stdout + r.stderr
    assert "REFUSED" in r.stderr and "[bearer]" in r.stderr
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


def test_post_evidence_refuses_without_the_scanner(tmp_path):
    r = _post(tmp_path, "nothing secret here", with_scanner=False)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "REFUSED" in r.stderr


def test_post_evidence_clean_log_still_posts(tmp_path):
    r = _post(tmp_path, "nothing secret here")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "out/evidence-t-part1.md").exists()
