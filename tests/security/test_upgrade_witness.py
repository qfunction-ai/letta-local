"""The upgrade witness: from 0.16.41 as well as 0.16.40.1, with the tool-call-policy migration on the upgraded database
.

The release gate needs upgrade tests from 0.16.41 and 0.16.40.1. upg_witness.sh covered only 0.16.40.1 and
checked nothing about the new tool-call-policy migration. v3 takes UPG_FROM (the shipped version; the old
image's startup.sh must match that tag's), skips the layout move from 0.16.41, and plants a duplicate policy in
gen 1 so the migration runs with work to do. Gen 2 must leave one row (the latest), record the removed one in
the audit log, have the constraint, serve the policy API, and pass `alembic check`. 12 verdicts.

The witness is only run here on paths that stop before Docker (self-test, refusals); a stand-in `docker` logs
any call. Every subprocess gets an explicit env with no GIT_* variables (this file runs inside the pre-push hook).
"""

import os
import pathlib
import re
import shutil
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
UPG = ROOT / "scripts/smoke/upg_witness.sh"
POST = ROOT / "scripts/smoke/post_evidence.sh"
SCAN = ROOT / "scripts/secret_scan.py"

STUB = '#!/bin/sh\necho "$(basename "$0") $*" >> "$STUB_LOG"\nexit 1\n'


def _env(tmp_path, **extra):
    stub = tmp_path / "stub"
    stub.mkdir(exist_ok=True)
    for name in ("docker", "curl"):
        (stub / name).write_text(STUB)
        (stub / name).chmod(0o755)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GIT_", "PYTEST", "SMOKE_", "EVIDENCE_", "GH_", "UPG_"))}
    env.pop("OLD_IMAGE", None)
    env.pop("NEW_IMAGE", None)
    env["PATH"] = f"{stub}{os.pathsep}{env.get('PATH', '')}"
    env["STUB_LOG"] = str(tmp_path / "stub.log")
    env.update(extra)
    return env


def _run(tmp_path, **extra):
    r = subprocess.run(["bash", str(UPG)], cwd=ROOT, env=_env(tmp_path, **extra), capture_output=True, text=True, timeout=120)
    log = (tmp_path / "stub.log").read_text() if (tmp_path / "stub.log").exists() else ""
    return r, log


def test_self_test_passes_with_the_migration_canaries(tmp_path):
    r, log = _run(tmp_path, UPG_SELF_TEST="1")
    assert r.returncode == 0, r.stdout[-1500:]
    assert "== self-test: 0 failed ==" in r.stdout
    for name in ("policy migration: one row left, the latest", "policy migration: one row left, but not the latest",
                 "policy migration: two rows left", "policy migration: audit event", "policy migration: no audit event",
                 "policy migration: constraint", "policy migration: no constraint", "alembic clean", "alembic drift",
                 "alembic did not run", "alembic verdict masks the password", "model migration: renamed handle",
                 "model migration: the old handle still shared", "model migration: no psql answer",
                 "GET 400 shows the whole refusal", "tool unparsable shows the response"):
        assert re.search(rf"^  ok    {re.escape(name)}$", r.stdout, re.M), name
    assert log == ""


def test_upg_from_is_required(tmp_path):
    r, log = _run(tmp_path, OLD_IMAGE="img:old", NEW_IMAGE="img:new")
    assert r.returncode != 0 and "UPG_FROM" in r.stderr
    assert log == "", f"ran commands before refusing: {log}"


def test_upg_from_must_be_a_known_version(tmp_path):
    r, log = _run(tmp_path, UPG_FROM="0.16.39", OLD_IMAGE="img:old", NEW_IMAGE="img:new")
    assert r.returncode == 2 and "0.16.40.1, 0.16.41, 0.16.42, 0.16.43 or 0.16.44" in r.stderr
    assert log == ""


def test_provenance_is_checked_against_the_upg_from_tag():
    text = UPG.read_text()
    assert 'git show "v${UPG_FROM}:letta/server/startup.sh"' in text
    assert "v0.16.40.1:letta/server/startup.sh" not in text


def test_from_0_16_41_there_is_no_layout_move():
    text = UPG.read_text()
    gen1_41 = re.search(r'cat > "\$\{OVR\}/gen1-0\.16\.41\.yml" <<\'YML\'\n(.*?)\nYML\n', text, re.S).group(1)
    assert "/root/.letta" not in gen1_41 and "e1-pgdata:/var/lib/postgresql/data" in gen1_41
    copy = text.index("cp -a /from/. /to/")
    guard = text.rfind('if [ "${UPG_FROM}" = "0.16.40.1" ]; then', 0, copy)
    assert guard != -1 and text.index("fi", copy) > copy
    # 0.16.41 moved LETTA_DIR to /data/letta; 0.16.42 keeps that layout; only
    # the 0.16.40.1 generation still reads /root/.letta
    assert 'if [ "${UPG_FROM}" = "0.16.41" ] || [ "${UPG_FROM}" = "0.16.42" ] || [ "${UPG_FROM}" = "0.16.43" ] || [ "${UPG_FROM}" = "0.16.44" ]; then OLD_DIR=/data/letta; else OLD_DIR=/root/.letta; fi' in text
    assert 'cat ${OLD_DIR}/agent_files/${AGENT_ID}/upg/notes.txt' in text


def test_the_shared_path_migrates_the_pg_major_before_gen_2():
    # The .44 image ships postgres 17 and refuses the pg-15 data directory
    # the .41/.42 images initialised on e1-pgdata. Before gen 2 swaps the
    # image, the shared path runs the documented dump-and-restore: dumpall
    # from the old image against the kept volume, restore into a fresh
    # e1-pgdata17, and gen 2's override mounts the migrated volume. The
    # pre-migration volume stays for a manual rollback.
    text = UPG.read_text()
    shared = text[text.index('echo "== no layout move from 0.16.41'):text.index('echo "== gen 2: ${NEW_IMAGE}')]
    for piece in ('compose stop letta', 'pg_dumpall -U letta', 'e1-pgdata17:/var/lib/postgresql/data',
                  "psql -U upgmigrate -d postgres -q -v ON_ERROR_STOP=1", 'e1-pgdata17:/var/lib/postgresql/data'):
        assert piece in shared, piece
    gen2_yml = shared[shared.index('cat > "${OVR}/gen2.yml"'):]
    assert 'e1-pgdata17:/var/lib/postgresql/data' in gen2_yml and 'e1-pgdata:' not in gen2_yml
    assert 'the pre-migration volume is kept' in shared


def test_gen1_plants_a_duplicate_and_checks_it_took():
    text = UPG.read_text()
    assert '-X PUT "${BASE}/v1/agents/${AGENT_ID}/policy"' in text
    plant = text[text.index("INSERT INTO tool_call_policies"):text.index('[ "${G1_ROWS}" = "2" ]')]
    assert "'tcp-upg-planted'" in plant and "'2020-01-01', '2020-01-01'" in plant
    assert re.search(r'\[ "\$\{G1_ROWS\}" = "2" \] \|\| \{ inv "the duplicate policy was not planted', text)
    # planted before gen 1 goes down
    assert text.index("tcp-upg-planted") < text.index("compose down >/dev/null 2>&1   # NO -v")


def test_gen2_runs_the_duplicate_policy_verdicts_and_expects_12():
    text = UPG.read_text()
    gen2 = text[text.index('echo "== gen 2: the duplicate-policy migration on the upgraded database =="'):]
    for call in ("verdict_upg_policy_rows", "verdict_upg_dedup_event", "verdict_upg_constraint",
                 'verdict_upg_get "policy API on the upgraded agent"', "verdict_upg_alembic"):
        assert call in gen2, call
    assert "id = 'sevt-p03-tcp-upg-planted'" in gen2 and "event_data->>'method' = 'migration_dedup'" in gen2
    assert "expected PASS: 16, or 21 from 0.16.42" in text
    # the exit gate accepts the legacy .42 set (21) and the set with the
    # probe plant and the v-senv verdict (23)
    assert "[ \"${PASS}\" -eq 21 ] || [ \"${PASS}\" -eq 23 ]" in text
    assert '[ "${PASS}" -eq 16 ]' in text and '[ "${PASS}" -eq 21 ]' in text
    assert "unset R_OUT" in gen2


def test_psql_and_alembic_read_the_password_inside_the_container():
    text = UPG.read_text()
    helper = re.search(r"^upg_psql\(\) \{.*?^\}\n", text, re.S | re.M).group(0)
    assert "compose exec -T letta sh -c '" in helper and "pg_password" in helper and "psql -h localhost" in helper
    assert re.search(r"compose exec -T letta sh -c \\\n\s*'cd /app && LETTA_PG_URI=\"postgresql://letta:\$\(cat ", text)


def _post_tree(tmp_path):
    smoke = tmp_path / "tree/scripts/smoke"
    smoke.mkdir(parents=True)
    shutil.copy(POST, smoke / "post_evidence.sh")
    shutil.copy(SCAN, smoke.parent / "secret_scan.py")
    (smoke / "upg_witness.sh").write_text('#!/bin/bash\ntouch "$RIG_MARK"\necho "  PASS  1. fake"\n')
    return tmp_path / "tree"


def test_post_evidence_upg_requires_upg_from(tmp_path):
    tree = _post_tree(tmp_path)
    mark = tmp_path / "ran"
    env = _env(tmp_path, EVIDENCE_DRY_RUN="1", EVIDENCE_LABEL="t", EVIDENCE_OUT=str(tmp_path / "out"),
               OLD_IMAGE="img:old", NEW_IMAGE="img:new", RIG_MARK=str(mark), HOME=str(tmp_path))
    r = subprocess.run(["bash", str(tree / "scripts/smoke/post_evidence.sh"), "upg"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 4, r.stdout + r.stderr
    assert "UPG_FROM" in r.stderr and not mark.exists()
    env["UPG_FROM"] = "0.16.41"
    r = subprocess.run(["bash", str(tree / "scripts/smoke/post_evidence.sh"), "upg"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert mark.exists()


def test_gen1_plants_the_byok_collision_and_gen2_checks_the_migration():
    # v4: migration c41f9e2a7b3d runs on a real upgraded database with a BYOK model under a server prefix.
    text = UPG.read_text()
    plant = text[text.index("# v4 path: a BYOK model listed"):text.index("compose down >/dev/null 2>&1   # NO -v")]
    assert "provider_category = 'byok'" in plant and "handle = 'openai-proxy/k9-model'" in plant
    assert "SELECT * FROM providers WHERE organization_id IS NULL" in plant  # copied from the old version's own rows
    assert "'{provider_name}'" in plant and "_created_by_id = (SELECT _created_by_id FROM agents" in plant
    gen2 = text[text.index('echo "== gen 2: the model migration on the upgraded database =="'):text.index("R_OUT=")]
    # 0.16.42 already lives under the rename migration (its own): one shape verdict +
    # a load verdict; the pre-0.16.42 path keeps the rename watch (3 + 1 get).
    assert 'if [ "${UPG_FROM}" = "0.16.42" ]; then' in gen2
    assert gen2.count("verdict_upg_k9 ") == 4 and 'verdict_upg_get "the pinned agent loads"' in gen2
    assert "id = 'sevt-k9-${K9_ID}'" in gen2 and "event_data->>'method' = 'pinned_to_byok'" in gen2
    assert gen2.count('"k9upg/k9-model"') == 3
    # the plant failing is INVALID for all four, not a silent pass
    assert 'for _k9 in "model renamed" "agent pinned" "audit event" "agent loads"; do' in gen2


def test_a_migrated_model_load_refusal_prints_the_rows_it_was_rebuilt_from():
    # v4.1: both v4 runs failed "the pinned agent loads" with the cause cut off at 160 characters.
    text = UPG.read_text()
    assert 'head -c 160 <<< "$3"' not in text
    assert "tr -s '[:space:]' ' ' <<< \"$3\" | head -c 700" in text
    gen2 = text[text.index('echo "== gen 2: the model migration on the upgraded database =="'):text.index("R_OUT=")]
    diag = gen2[gen2.index('if [ "${G2_KCODE}" != 200 ]; then'):gen2.index("else\n  for _k9 in")]
    for row in ("the migrated provider row", "the migrated model row", "the migrated agent llm_config"):
        assert f'echo "  diag  {row}: ' in diag, row
    assert "FROM providers WHERE id = '${K9_PROV}'" in diag and "FROM provider_models WHERE id = '${K9_MODEL}'" in diag
    assert "(api_key_enc IS NOT NULL OR api_key IS NOT NULL)::text" in diag  # whether a key is set, never the key
    assert "llm_config::jsonb - 'model_endpoint'" in diag
    # diag lines are not verdicts: the count stays 16
    assert not any(v in diag for v in ("ok ", "bad ", "inv ")), diag


def test_the_planted_ids_have_the_shape_the_server_validates():
    # v4.2: v4.1's run showed the load refused by the ProviderModel schema: 'model-k9upg' does not match
    # ^model-[a-fA-F0-9]{8}. The plant must use ids the server itself could have made.
    text = UPG.read_text()
    prov = re.search(r'^K9_PROV="([^"]+)"$', text, re.M).group(1)
    model = re.search(r'^K9_MODEL="([^"]+)"$', text, re.M).group(1)
    assert re.match(r"^provider-[a-fA-F0-9]{8}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{12}$", prov), prov
    assert re.match(r"^model-[a-fA-F0-9]{8}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{12}$", model), model
    assert "k9upg'" not in text.replace("name = 'k9upg'", "")  # no hand-made id left anywhere
    plant = text[text.index("# v4 path: a BYOK model listed"):text.index("compose down >/dev/null 2>&1   # NO -v")]
    assert "UPDATE k9p SET id = '${K9_PROV}'" in plant and "UPDATE k9m SET id = '${K9_MODEL}'" in plant
    assert "provider_id = '${K9_PROV}'" in plant


def test_an_unparsable_tool_run_prints_what_came_back():
    # v4.3: the 0.16.40.1 v4.2 run gave "gen-2 tool run … unparsable response" with nothing to tell a
    # timeout (empty) from an error page. The verdict now prints the size and the start of the response.
    text = UPG.read_text()
    assert '(unparsable response — nothing observed)"' not in text
    assert "unparsable response — nothing observed; ${#2} bytes: $(tr -s '[:space:]' ' ' <<< \"$2\" | head -c 300)" in text


def test_compose_mode_is_the_real_shipped_stack():
    # UPG_MODE=compose is the approved shipped-stack witness: gen 1 runs the
    # 0.16.43-era compose.yaml restored from the tag (git show, never a
    # checkout) with the .43 server image and a password-only .env; gen 2
    # pulls the checkout's compose.yaml (the key requirement) and swaps ONLY
    # letta_server's image; the verdicts are the keyless refusal, the v2
    # pair, the agent loads, and the rollback — whose compose failure mode
    # (unknown alembic revisions) is recorded as a finding, not smoothed.
    text = pathlib.Path("scripts/smoke/upg_witness.sh").read_text()
    assert "run_compose_witness" in text
    assert 'git show "v${UPG_FROM}:compose.yaml"' in text
    assert 'cp compose.yaml "${SHIPDIR}/compose.gen2.yml"' in text
    assert 'grep -qi "LETTA_ENCRYPTION_KEY"' in text
    assert "the start is refused without LETTA_ENCRYPTION_KEY" in text
    assert "only letta_server's image changed; letta_db untouched" in text
    assert "the pre-upgrade backup taken before gen 2 (pg_dump -Fc" in text
    assert "the plain image pull-back refuses as documented" in text
    assert "DROP SCHEMA IF EXISTS letta CASCADE" in text
    assert "pg_restore -U letta -d letta" in text
    assert "the .43 rollback serves on the restored database with the key set" in text
    # the shipped stack's SQL leg runs inside the db container (local socket)
    assert "exec -T letta_db psql" in text
    # the .43 single flow no longer carries the smoke-compose gen-2 branch
    assert 'SMOKE_IMAGE="${NEW_IMAGE}" compose up -d letta' not in text

def test_upg_from_0_16_44_is_accepted_and_reaches_provenance(tmp_path):
    # the .44 witness exists and dispatches before the shared flows: with
    # stubbed docker the run gets all the way to the OLD_IMAGE provenance
    # check (exit 3, INVALID), not a version refusal (exit 2).
    r, log = _run(tmp_path, UPG_FROM="0.16.44", OLD_IMAGE="img:old", NEW_IMAGE="img:new")
    assert r.returncode == 3, (r.returncode, r.stdout[-800:], r.stderr[-400:])
    assert "OLD_IMAGE is not proven to be v0.16.44" in r.stdout
    # the only stub activity before provenance is the self-clean volume rm;
    # no generation ever starts: no API traffic and no compose up
    assert "curl" not in log and "up -d" not in log, log


def test_the_44_witness_branch_is_self_contained():
    text = UPG.read_text()
    assert "run_44_witness" in text
    assert 'if [ "${UPG_FROM}" = "0.16.44" ]; then\n  run_44_witness\nfi' in text
    # the mode gate covers 0.16.44
    assert 'if [ "${UPG_FROM}" = "0.16.43" ] || [ "${UPG_FROM}" = "0.16.44" ]; then' in text
    # the .44 witness exits through its own gate (the shared tail gate never sees it)
    tail = text[text.index("echo \"== upg: PASS="):]
    assert "0.16.44" not in tail


def test_the_44_witness_carries_the_spec_verdicts():
    text = UPG.read_text()
    w = text[text.index("run_44_witness() {"):text.index('if [ "${UPG_FROM}" = "0.16.44" ]; then')]
    for piece in (
        "44 v1: GET /v1/admin/posture answers 200",
        "44 v2: the server password is still refused on a data route",
        "44 v3: the gen-1 app credential still authenticates on a data route",
        "44 v4 agent: the app-scoped agent is readable by its app",
        "44 v5 agent: the gen-1 secret still decrypts under the same key",
        "44 v6 agent: the app-scoped agent returns 404 to the second app",
        "verdict_upg_alembic",
        "byte-identical (sha256 unchanged)",
        "the gen-2 log shows no database password generation",
    ):
        assert piece in w, piece


def test_the_44_witness_plants_through_app_principals_and_mints_inside_the_containers():
    text = UPG.read_text()
    w = text[text.index("run_44_witness() {"):text.index('if [ "${UPG_FROM}" = "0.16.44" ]; then')]
    # the app setup: the app, the linked user, the credential, the ES256 identity
    for route in ("/v1/admin/apps", "/users", "/credentials", "/identity"):
        assert route in w, route
    # the PEM never leaves the containers; assertions are minted inside them
    assert "X-Letta-User-Assertion" in w
    # both modes copy the helper in: docker cp (single) and the compose cp
    assert "docker cp" in w and 'cp "$1"' in w
    assert "cp_mint" in w
    # the agent carries the marker and the secret; the create uses the
    # app credential with the assertion header
    assert '\\"secrets\\": {\\"UPG_SECRET\\"' in w
    assert "X-Letta-User-Assertion: ${ASSERT44}" in w


def test_the_44_witness_single_mode_prints_only_the_password_digest():
    text = UPG.read_text()
    w = text[text.index("run_44_witness() {"):text.index('if [ "${UPG_FROM}" = "0.16.44" ]; then')]
    # the digests travel through sha256sum inside the container; the value
    # is never printed (no cat of the password file outside a URI assembly)
    assert 'sha256sum "${LETTA_DIR:-/data/letta}/pg_password"' in w
    for line in w.splitlines():
        if 'cat "${LETTA_DIR:-/data/letta}/pg_password"' in line:
            assert 'LETTA_PG_URI=' in line, line
    assert "password file sha256 before=" in w
    # single mode uses the key the image generates, not an environment key:
    # single.env carries no LETTA_ENCRYPTION_KEY line, and the ledger proves
    # the generated key file survives the upgrade (digests only)
    assert 'LETTA_ENCRYPTION_KEY "${LETTA_ENCRYPTION_KEY}" >> "${W44}/single.env"' not in w
    assert 'sha256sum "${LETTA_DIR:-/data/letta}/keys/encryption_key"' in w
    assert "the generated encryption key file is byte-identical across the upgrade" in w
    # the published port is loopback-only, like the compose override
    assert '-p "127.0.0.1:${PORT}:8283"' in w


def test_the_ledger_ties_new_image_to_the_code_under_test():
    text = UPG.read_text()
    head = text[:text.index("run_44_witness() {")]
    # both images print their revision label; the run is INVALID when the
    # NEW_IMAGE label is missing or its commit drifted from HEAD in the
    # code under test
    assert 'org.opencontainers.image.revision' in head
    assert 'OLD_IMAGE revision label=' in head and 'NEW_IMAGE revision label=' in head
    assert "git diff --quiet \"${NEW_REV}\" HEAD -- Dockerfile init.sql letta/ pyproject.toml uv.lock compose.yaml" in head
    no_label = head[head.index('NEW_IMAGE carries no org.opencontainers.image.revision'):]
    drift = head[head.index('NEW_IMAGE revision ${NEW_REV} differs from HEAD'):]
    assert "exit 3" in no_label and "exit 3" in drift


def test_the_44_negative_control_deletes_through_the_api_between_generations():
    text = UPG.read_text()
    w = text[text.index("run_44_witness() {"):text.index('if [ "${UPG_FROM}" = "0.16.44" ]; then')]
    assert 'NEG="${UPG_NEGATIVE:-0}"' in w
    # the delete happens after gen 1 is stopped and before gen 2 starts
    assert w.index("44 negative control: the gen-1 agent deleted through the API") < w.index("== 0.16.44 gen 2:")
    assert "-X DELETE" in w
    # the contract: exactly the agent verdicts fail (FAIL=2: v4 and v5),
    # everything else passes, and the run exits nonzero
    assert "negative control: correct" in w and "negative control: UNEXPECTED" in w
    assert "[ \"${FAIL}\" -eq 2 ]" in w
    tail = w[w.index("negative control: correct"):]
    correct_part = tail[:tail.index("negative control: UNEXPECTED")]
    unexpected_part = tail[tail.index("negative control: UNEXPECTED"):]
    # a correct pattern exits 1; a broken control must not look like a
    # working one, so it exits with its own code
    assert "exit 1" in correct_part and "exit 4" in unexpected_part


def test_the_44_compose_path_swaps_only_the_server_image():
    text = UPG.read_text()
    w = text[text.index("run_44_witness() {"):text.index('if [ "${UPG_FROM}" = "0.16.44" ]; then')]
    # gen 1: the .44 compose restored from the tag; gen 2: the checkout's
    assert 'git show "v0.16.44:compose.yaml"' in w
    assert "compose.gen2.yml" in w
