"""The backup and restore witness and its documentation.

scripts/smoke/backup_witness.sh backs up the image's two volumes (the data one WITHOUT ./keys) plus keys/ as a
separate archive, with the stack stopped, wipes them, restores (keys/ back at 0700/0600), and checks the agent, its
memory, file, policy, a tool run, an encrypted secret, `alembic check` and the log. Since v0.16.44 gen 1 runs with the
GENERATED key (no LETTA_ENCRYPTION_KEY), and the different-key generation expects maintenance mode (503 key_mismatch),
not a decrypt refusal. Its verdict functions have canaries (BKP_SELF_TEST=1), run here.
"""

import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
WITNESS = ROOT / "scripts/smoke/backup_witness.sh"
DOC = ROOT / "docs/backup-restore.md"
README = ROOT / "README.md"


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
    assert "docs/backup-restore.md" in README.read_text()


def test_the_log_verdict_needs_a_log_to_pass():
    # v1.1: an empty or missing log is INVALID (nothing observed), not clean; the container log is scanned too,
    # with the password in a 0600 file passed to grep -f (never on a command line).
    text = WITNESS.read_text()
    assert '_want INVALID "log empty (no control)"    verdict_bkp_log "0|0"' in text
    assert 'grep -cFf "${PW_FILE}" "${LOG_FILE}"' in text and 'chmod 600 "${PW_FILE}"' in text
    assert "compose logs --no-color letta" in text


# ---- v0.16.44: the key file, the separate keys/ backup, key-reset, maintenance mode ----


def test_the_docs_name_the_key_path_exclude_and_key_reset():
    doc = DOC.read_text()
    readme = README.read_text()
    # the key now lives in one of two places, both named in the doc
    assert "/data/letta/keys/encryption_key" in doc
    assert "LETTA_ENCRYPTION_KEY_FILE" in doc
    assert "/data/letta/keys/encryption_key" in readme
    # keys/ is a separate artefact, excluded from the data archive
    assert "--exclude='./keys'" in doc
    assert "keys.tgz" in doc
    assert "chmod 700" in doc and "chmod 600" in doc
    # losing the key: the documented recovery is key-reset
    assert "letta deployment key-reset --discard-secrets --yes" in doc
    assert "letta deployment key-reset" in readme
    # maintenance mode and the recovery order are documented
    assert "key_mismatch" in doc and "ambiguous_secrets" in doc
    assert "reencrypt --apply --yes" in doc and "restart" in doc.lower()
    # the rollback section says the plain image swap is unsupported
    assert "not supported" in doc.lower()


def test_the_readme_quick_start_example_sets_the_key():
    readme = README.read_text()
    # the start_server example carries the key through LETTA_ENCRYPTION_KEY_FILE
    example = readme[readme.index("start_server(port=8383)") - 900 : readme.index("start_server(port=8383)")]
    assert "LETTA_ENCRYPTION_KEY_FILE" in example


def test_the_readme_quick_start_makes_the_key_once_and_keeps_it():
    """A key generated inline (LETTA_ENCRYPTION_KEY="$(python …)") changes on
    every start, so a restart cannot read the secrets stored before it.
    The quick start must make the key ONCE into a kept file and start with
    LETTA_ENCRYPTION_KEY_FILE — never set LETTA_ENCRYPTION_KEY from a
    command substitution."""
    import re as _re

    readme = README.read_text()
    for line in readme.splitlines():
        # the guarded .env append (grep -q ... || echo >> .env) is the
        # review-approved pattern: the key lands in the kept file, never
        # in the environment
        if _re.search(r'LETTA_ENCRYPTION_KEY=.*\$\(', line) and 'grep -q' not in line:
            raise AssertionError(f"inline key generation loses secrets: {line}")
    # the umask: a chmod afterwards leaves the file open to others for a moment
    assert '(umask 077; python -c "import secrets;print(secrets.token_urlsafe(48))" > ~/.letta-encryption-key)' in readme
    assert 'export LETTA_ENCRYPTION_KEY_FILE' in readme and '="$HOME/.letta-encryption-key"' in readme
    # the keep-and-back-up sentence is present
    assert "Back the file up" in readme


def test_the_readme_drops_the_sh_c_letta_pg_uri_lines():
    # `docker exec <container> letta secrets reencrypt` works directly now
    assert "sh -c 'LETTA_PG_URI" not in README.read_text()


def test_the_witness_backs_up_keys_separately_and_expects_maintenance():
    text = WITNESS.read_text()
    # keys/ is archived separately (keys.tgz)...
    assert "tar czf /b/keys.tgz -C /v ./keys" in text
    # ...and the data tarball excludes it
    assert "tar czf /b/${v}.tgz --exclude='./keys' -C /v ." in text
    # gen 1 runs with the generated key: a compose up without LETTA_ENCRYPTION_KEY exists
    # (the env-key compose variant behind BKP_ENV_KEY is optional)
    live = text.split('echo "== gen 1', 1)[1].split('echo "== gen 3', 1)[0]
    gen1_up = [line for line in live.splitlines() if "compose up -d letta" in line]
    assert gen1_up, "no compose up in the gen-1/gen-2 region"
    assert any("LETTA_ENCRYPTION_KEY" not in line for line in gen1_up), gen1_up
    # restore puts keys/ back at 0700/0600
    assert "chmod 700 /data/letta/keys" in text and "chmod 600 /data/letta/keys/encryption_key" in text
    # the different-key generation expects maintenance: 503 key_mismatch,
    # and a server that STARTS (200) is a failure, never a pass
    verdict = text[text.index("verdict_bkp_maintenance()") : text.index('if [ "${BKP_SELF_TEST:-0}" = "1" ]; then')]
    assert '[ "${__c}" = "503" ]' in verdict
    assert 'key_mismatch' in verdict
    assert '[ "${__c}" = "200" ]' in verdict and 'bad' in verdict.split('[ "${__c}" = "200" ]')[1][:400]
