"""v0.16.42 P0-8 small batch (reviewer-authored): secret files created 0600 from the start; `.letta/` ignored.

P4 (deferred from 0.16.41): startup.sh wrote the generated Postgres password to ${LETTA_DIR}/pg_password and the
Redis password into redis.conf with the default umask, then chmod 600, so each file was briefly readable by
others. Each write now runs under `umask 077`. I52-5: a local `.letta/` directory (keys, passwords, the database)
was not in .gitignore.
"""

import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
STARTUP = ROOT / "letta/server/startup.sh"


def test_every_pg_password_write_runs_under_umask_077():
    text = STARTUP.read_text()
    writes = [ln for ln in text.splitlines() if re.search(r'>\s*"\$\{LETTA_DIR:-/data/letta\}/pg_password"', ln)]
    assert len(writes) == 2, writes
    for ln in writes:
        assert re.match(r"\s*\( umask 077; printf '%s' \"\$POSTGRES_PASSWORD\" > ", ln), ln


def test_redis_conf_is_written_under_umask_077():
    text = STARTUP.read_text()
    assert '( umask 077; cat > "$REDIS_CONF" <<REDISCONF' in text
    assert not re.search(r'^\s*cat > "\$REDIS_CONF"', text, re.M)


def test_the_redis_block_still_writes_the_config_0600(tmp_path):
    text = STARTUP.read_text()
    start = text.index('    REDIS_CONF="${LETTA_DIR:-/data/letta}/redis.conf"')
    end = text.index('    chmod 600 "$REDIS_CONF"', start) + len('    chmod 600 "$REDIS_CONF"')
    (tmp_path / "blk.sh").write_text(text[start:end] + "\n")
    env = {"PATH": "/usr/bin:/bin", "LETTA_DIR": str(tmp_path / "d"), "REDIS_PASSWORD": "pw-x"}
    r = subprocess.run(["sh", "-c", "umask 022; . ./blk.sh"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    conf = tmp_path / "d/redis.conf"
    assert oct(os.stat(conf).st_mode & 0o777) == "0o600"
    assert conf.read_text() == "bind 127.0.0.1\nrequirepass pw-x\n"


def test_letta_dir_is_gitignored():
    lines = [ln.strip() for ln in (ROOT / ".gitignore").read_text().splitlines()]
    assert ".letta/" in lines
