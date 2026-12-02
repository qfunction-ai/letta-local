"""v0.16.43 item 4: the backup and restore witness and its documentation (reviewer-authored, ER-9.3).

scripts/smoke/backup_witness.sh backs up the image's two volumes with the stack stopped, wipes them, restores, and
checks the agent, its memory, file, policy, a tool run, an encrypted secret (with the same key, and refused with a
different key), `alembic check` and the log. Its verdict functions have canaries (BKP_SELF_TEST=1), run here.
"""

import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
WITNESS = ROOT / "scripts/smoke/backup_witness.sh"
DOC = ROOT / "docs/backup-restore.md"


def test_the_witness_self_test_passes():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PYTEST"))}
    env["BKP_SELF_TEST"] = "1"
    r = subprocess.run(["bash", str(WITNESS)], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "== self-test: 0 failed ==" in r.stdout
    assert " BAD " not in r.stdout


def test_the_witness_counts_twelve_verdicts():
    text = WITNESS.read_text()
    assert "\nEXPECTED=12\n" in text
    # every verdict function is called at least once outside the self-test
    live = text.split('if [ "${BKP_SELF_TEST:-0}" = "1" ]; then', 1)[1].split("\nfi\n", 1)[1]
    calls = re.findall(r"^\s*verdict_bkp_\w+", live, re.M)
    assert len(calls) == 12, calls


def test_the_witness_never_puts_the_database_password_on_a_command_line():
    text = WITNESS.read_text()
    assert "PGPASSWORD=$(cat" in text  # read inside the container
    assert 'pg_password" 2>/dev/null)@localhost' in text  # the alembic URL is built inside the container
    assert "_mask_db_urls" in text  # and masked before anything from alembic is printed


def test_the_doc_names_the_three_pieces_and_the_key():
    doc = DOC.read_text()
    for needle in ("/var/lib/postgresql/data", "/data/letta", "LETTA_ENCRYPTION_KEY", "pg_password", "backup_witness.sh"):
        assert needle in doc, needle
    assert "docs/backup-restore.md" in (ROOT / "README.md").read_text()
