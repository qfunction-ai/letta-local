"""Interim-273: the rig dumps the first 60 log lines on a check-1 failure and prints an informational disk line.

The 0.16.43-smoke FAIL (check 1) hid Postgres's own report behind an 80-line tail of wait-loop output. The rig
now dumps the FIRST 60 lines (where Postgres reports why it didn't start) through the same URL mask, before the
tail. At start it also prints an informational disk line (`Docker disk (start): <avail> available (<use%> used)`)
with a WARN under 5 GB — no new verdict, EXPECTED unchanged (reviewer, Interim-273).
"""

import os
import stat
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RIG = ROOT / "scripts/smoke/smoke_test.sh"


@pytest.fixture
def rig_text():
    return RIG.read_text()


def test_check1_failure_dumps_head_then_tail(rig_text):
    assert "_dump_container_log" in rig_text
    assert 'logs --no-color letta 2>&1 | _mask_db_urls | head -60' in rig_text
    assert "--tail 80" in rig_text
    # both sections' titles, so a reader can tell them apart
    assert "first 60 lines" in rig_text and "last 80 lines" in rig_text


def test_disk_line_prints_and_warns_under_5gb():
    assert "Docker disk (start):" in RIG.read_text()
    assert "WARN" in RIG.read_text()


def test_rig_disk_line_via_stub_docker(tmp_path, monkeypatch):
    # Run the rig's disk-line block with a stub docker that answers df and exits on compose.
    # 1.3G (< 5 GB) must WARN.
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "docker").write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        '  *"--entrypoint df"*) printf "Filesystem  Size  Used Avail Use%%\\n"; printf "overlay  59G  55G  %s  %s%%  /\\n" "$AVAIL" "$USE" ;;\n'
        '  *"compose"*) exit 0 ;;\n'
        "esac\n"
    )
    (stub / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("AVAIL", "1.3G")
    monkeypatch.setenv("USE", "98")
    text = RIG.read_text()
    block = text[text.index('if [ -n "${SMOKE_IMAGE}" ]; then'):text.index("echo \"== starting container ==")]
    out = __import__("subprocess").run(["bash", "-c", block], capture_output=True, text=True,
                                       env={**_clean_env(), "SMOKE_IMAGE": "stub:img"})
    assert "Docker disk (start): 1.3G available (98% used)" in out.stdout
    assert "WARN" in out.stdout and "1.3G" in out.stdout


def _clean_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PYTEST"))}
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def test_rig_disk_line_no_warn_at_20gb(tmp_path, monkeypatch):
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "docker").write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        '  *"--entrypoint df"*) printf "Filesystem  Size  Used Avail Use%%\\n"; printf "overlay  59G  55G  %s  %s%%  /\\n" "$AVAIL" "$USE" ;;\n'
        '  *"compose"*) exit 0 ;;\n'
        "esac\n"
    )
    (stub / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("AVAIL", "20G")
    monkeypatch.setenv("USE", "20")
    text = RIG.read_text()
    block = text[text.index("if [ -n \"${SMOKE_IMAGE}\" ]; then"):text.index("echo \"== starting container ==")]
    out = __import__("subprocess").run(["bash", "-c", block], capture_output=True, text=True,
                                       env={**_clean_env(), "SMOKE_IMAGE": "stub:img"})
    assert "Docker disk (start): 20G available (20% used)" in out.stdout
    assert "WARN" not in out.stdout


def test_the_witness_stays_shellcheck_clean():
    import subprocess
    r = subprocess.run(["shellcheck", "-f", "gcc", str(ROOT / "scripts/smoke/backup_witness.sh")],
                       capture_output=True, text=True)
    assert "SC2164" not in r.stdout + r.stderr
    assert "SC2120" not in r.stdout + r.stderr
    mode = stat.S_IMODE((ROOT / "scripts/smoke/backup_witness.sh").stat().st_mode)
    assert mode == 0o755
