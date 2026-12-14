"""Rig check 31: the tool-call policy rule in the rig.

S-16: alembic/env.py printed the full database URI, password included, on every server start (startup.sh runs
`alembic upgrade head`), so the password reached the container log and any log collector. It now prints the
URI with the password hidden. The repository's secret scan missed that form (`postgresql+pg8000://`); its
database-URL pattern now takes any driver suffix and skips SQLAlchemy's redacted `***`.

Check 31 runs the Alembic Migration Tester's `alembic check` on the rig's freshly migrated database (31a) and
checks the server log for a database password (31b). Its verdicts mask URLs and never print log lines.

Samples with passwords are assembled at run time so this file contains no secret-shaped literals.
"""

import ast
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
ENV_PY = ROOT / "alembic/env.py"
SCAN = ROOT / "scripts/secret_scan.py"
RIG = ROOT / "scripts/smoke/smoke_test.sh"
VERDICT = re.compile(r"^  (PASS|FAIL|INVALID)  ", re.M)

PW = "pl" + "anted-pw-16"


def _url(driver, password=PW):
    return "postgres" + "ql" + driver + "://letta:" + password + "@localhost:5432/letta"


# ------------------------------------------------------------------ S-16: env.py


def test_env_py_never_prints_the_raw_uri():
    tree = ast.parse(ENV_PY.read_text())
    prints = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"]
    assert prints, "the 'Using database:' line is expected (check 31b looks for it)"
    for call in prints:
        src = ast.unparse(call)
        if "sync_pg_uri" in src:
            assert "render_as_string(hide_password=True)" in src, src
            assert not any(isinstance(a, ast.Name) and a.id == "sync_pg_uri" for a in call.args), src


def test_env_py_keeps_the_using_database_label():
    assert "Using database: " in ENV_PY.read_text()


# ------------------------------------------------------------------ the secret scan


def _scan(tmp_path, text):
    f = tmp_path / "log.txt"
    f.write_text(text)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "SECRET_SCAN_"))}
    return subprocess.run([sys.executable, str(SCAN), str(f)], capture_output=True, text=True, env=env, timeout=60)


def test_scan_catches_database_urls_with_any_driver(tmp_path):
    for driver in ("", "+pg8000", "+psycopg", "+psycopg2", "+asyncpg"):
        r = _scan(tmp_path, "Using database:  " + _url(driver) + "\n")
        assert r.returncode == 1 and "[db-url-password]" in r.stdout, (driver, r.stdout)
        assert PW not in r.stdout + r.stderr


def test_scan_accepts_the_redacted_form(tmp_path):
    r = _scan(tmp_path, "Using database:  " + _url("+pg8000", "***") + "\n")
    assert r.returncode == 0, r.stdout


# ------------------------------------------------------------------ check 31 verdicts, through bash


def _rig():
    return RIG.read_text()


def _function(text, name):
    m = re.search(rf"^{name}\(\) \{{[^\n]*\n.*?^\}}\n", text, re.S | re.M)
    assert m, f"no top-level {name}() in the rig"
    return m.group(0)


def _run_verdict(call, *args):
    text = _rig()
    emitters = [ln for ln in text.splitlines() if re.match(r"^(ok|bad|skip|mark_invalid|_mask_db_urls)\(\)\s*\{", ln)]
    assert len(emitters) == 5, emitters
    script = "\n".join([
        "set -uo pipefail",
        "PASS=0; FAIL=0; INVALID=0; SKIP=0",
        *emitters,
        _function(text, "verdict_31a"),
        _function(text, "verdict_31b"),
        f'{call} "$@"',
    ])
    r = subprocess.run(["bash", "-c", script, "verdict", *args], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin"}, timeout=60)
    return r.stdout + r.stderr


def _one(out, kind):
    assert VERDICT.findall(out) == [kind], out
    assert PW not in out, "a verdict printed the planted password"


def test_31a_clean_is_pass():
    _one(_run_verdict("verdict_31a", "0", "Using database:  " + _url("+pg8000", "***")
                      + "\nNo new upgrade operations detected."), "PASS")


def test_31a_drift_is_fail_and_names_the_operations():
    out = _run_verdict("verdict_31a", "255",
                       "INFO  [alembic.autogenerate.compare] Detected removed index 'ix_x' on 't'\n"
                       "FAILED: New upgrade operations detected: [('remove_index', ...)]")
    _one(out, "FAIL")
    assert "Detected removed index 'ix_x'" in out


def test_31a_no_run_is_invalid_and_masks_the_password():
    out = _run_verdict("verdict_31a", "1", "Using database:  " + _url("+pg8000")
                       + "\nsqlalchemy.exc.OperationalError: connection refused")
    _one(out, "INVALID")
    assert "letta:<redacted>@" in out


def test_31a_exit_zero_without_the_verdict_line_is_invalid():
    _one(_run_verdict("verdict_31a", "0", "Using database:  " + _url("", "***")), "INVALID")


def test_31b_redacted_log_is_pass():
    _one(_run_verdict("verdict_31b", "Attempting to migrate database...\nUsing database:  "
                      + _url("+pg8000", "***") + "\nDatabase migration completed successfully."), "PASS")


def test_31b_password_in_log_is_fail_without_printing_it():
    _one(_run_verdict("verdict_31b", "Using database:  " + _url("+pg8000")), "FAIL")


def test_31b_no_alembic_line_is_invalid():
    _one(_run_verdict("verdict_31b", "Attempting to migrate database...\nDatabase migration completed successfully."),
         "INVALID")


# ------------------------------------------------------------------ check 31 wiring


def test_check31_builds_the_uri_inside_the_container():
    text = _rig()
    block = text[text.index('echo "== check 31:'):text.index("verdict_31b \"$(docker compose")]
    assert "exec -T letta sh -c" in block
    # the sh -c script is single-quoted, so $(cat ...pg_password) runs inside the container, not in the rig
    m = re.search(r"sh -c \\\n\s*'([^']*)'", block)
    assert m, block
    assert "$(cat \"${LETTA_DIR:-/data/letta}/pg_password\"" in m.group(1) and "exec alembic check" in m.group(1)
    assert "unset R31_OUT" in block


def test_no_single_quoted_credential_headers_in_sh_c():
    """The deny-sample requests run inside `sh -c "..."`; a header value
    written as -H 'Authorization: Bearer \$VAR' is single-quoted by the
    container shell, so \$VAR never expands and the request carries the
    literal string as the token (the bug that made 36.4 vacuously 401).
    Any sh -c line in the rig carrying such a header fails here."""
    import re

    rig = _rig()
    sh_c_lines = [line for line in rig.splitlines() if 'sh -c "' in line]
    bs = chr(92)
    bad_header = re.compile(
        re.escape("-H 'Authorization: Bearer " + bs + "$")
        + "|"
        + re.escape("-H 'X-Letta-User-Assertion: " + bs + "$")
    )
    offenders = [line.strip()[:160] for line in sh_c_lines if bad_header.search(line)]
    assert offenders == [], (
        "a sh -c line carries a single-quoted credential header; the "
        "container shell will not expand it: " + repr(offenders)
    )


def test_expected_counts_check31():
    assert "\nEXPECTED=86\n" in _rig()  # Phase 4 added check 32; 36.4b adds one


def test_self_test_has_check31_canaries():
    text = _rig()
    selftest = text[text.index('if [ "${SMOKE_SELF_TEST:-0}" = "1" ]; then'):text.index("# P0-1: refuse before anything starts")]
    assert len(re.findall(r"^  _probe_exact \w+ +\"\(31[ab]-\d\)", selftest, re.M)) == 7
    assert "T-8 (31-mask)" in selftest
