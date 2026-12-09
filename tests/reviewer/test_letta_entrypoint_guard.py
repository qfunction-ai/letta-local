#!/usr/bin/env python3
"""The embedded-postgres data-directory major guard: unit tests.

letta-entrypoint.sh is a shell decision, so the tests drive the script
itself in a sandbox: a fake PG_VERSION, a fake pg_config that reports
the image's major, and controlled environment. The cases:

- an external database (LETTA_PG_URI or LETTA_PG_HOST set): the script
  must not even look at the data directory;
- a data directory missing, or an empty PG_VERSION file: initialise as
  before (the base entrypoint runs);
- PG_VERSION 15, 17 (matching), and 18: refuse any mismatch, older or
  newer, with the dump/restore instructions and a nonzero exit — and a
  matching major falls through to the base entrypoint.
"""
import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "letta-entrypoint.sh"

FAKE_BASE_ENTRYPOINT = """#!/bin/sh
echo BASE-ENTRYPOINT-REACHED "$@"
exit 0
"""

FAKE_PG_CONFIG = """#!/bin/sh
echo "PostgreSQL 17.6 (the image's major)"
"""


def _sandbox(tmp_path: Path, pg_version: str | None, env_extra: dict, pgdata_sub: str = "data"):
    """A sandbox with a fake base entrypoint and pg_config on PATH."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_base = bin_dir / "docker-entrypoint.sh"
    fake_base.write_text(FAKE_BASE_ENTRYPOINT)
    fake_base.chmod(fake_base.stat().st_mode | stat.S_IEXEC)
    fake_pg = bin_dir / "pg_config"
    fake_pg.write_text(FAKE_PG_CONFIG)
    fake_pg.chmod(fake_pg.stat().st_mode | stat.S_IEXEC)

    pgdata = tmp_path / pgdata_sub
    if pg_version is not None:
        pgdata.mkdir(parents=True, exist_ok=True)
        (pgdata / "PG_VERSION").write_text(pg_version)

    env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "PGDATA": str(pgdata),
        "HOME": str(tmp_path),
    }
    env.update(env_extra)
    return env, pgdata


def _run(env, tmp_path):
    return subprocess.run(
        ["/bin/sh", str(SCRIPT), "postgres"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        cwd=tmp_path,
    )


def test_external_uri_never_touches_the_data_dir(tmp_path):
    env, pgdata = _sandbox(tmp_path, "15", {"LETTA_PG_URI": "postgresql://db.example.internal/letta"})
    # a probe: if the script reads the dir, the sentinel flips
    assert (pgdata / "PG_VERSION").read_text() == "15"
    r = _run(env, tmp_path)
    assert r.returncode == 0, f"external URI must pass through: {r.stderr}"
    assert "BASE-ENTRYPOINT-REACHED" in r.stdout, "the base entrypoint must run untouched"
    assert (pgdata / "PG_VERSION").read_text() == "15"


def test_external_host_likewise(tmp_path):
    env, _ = _sandbox(tmp_path, "15", {"LETTA_PG_HOST": "db.example.internal"})
    r = _run(env, tmp_path)
    assert r.returncode == 0
    assert "BASE-ENTRYPOINT-REACHED" in r.stdout


def test_missing_data_dir_initialises(tmp_path):
    env, _ = _sandbox(tmp_path, None, {})
    r = _run(env, tmp_path)
    assert r.returncode == 0, f"a missing data dir must initialise as before: {r.stderr}"
    assert "BASE-ENTRYPOINT-REACHED" in r.stdout


def test_empty_pg_version_file_initialises(tmp_path):
    env, pgdata = _sandbox(tmp_path, "", {})
    r = _run(env, tmp_path)
    assert r.returncode == 0, f"an empty PG_VERSION must not refuse: {r.stderr}"
    assert "BASE-ENTRYPOINT-REACHED" in r.stdout


def test_pg15_data_dir_is_refused(tmp_path):
    env, pgdata = _sandbox(tmp_path, "15", {})
    r = _run(env, tmp_path)
    assert r.returncode != 0, "an older major must be refused"
    assert "PG_VERSION=15" in r.stderr
    assert "pg_dumpall" in r.stderr
    assert "will not initialise over" in r.stderr
    assert "BASE-ENTRYPOINT-REACHED" not in r.stdout
    assert (pgdata / "PG_VERSION").read_text() == "15", "the data dir must be untouched"


def test_pg18_data_dir_is_refused_too(tmp_path):
    env, _ = _sandbox(tmp_path, "18", {})
    r = _run(env, tmp_path)
    assert r.returncode != 0, "a newer major must be refused as well"
    assert "PG_VERSION=18" in r.stderr


def test_matching_major_falls_through(tmp_path):
    env, pgdata = _sandbox(tmp_path, "17", {})
    r = _run(env, tmp_path)
    assert r.returncode == 0, f"a matching major must proceed: {r.stderr}"
    assert "BASE-ENTRYPOINT-REACHED" in r.stdout
