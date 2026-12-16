"""The Migration Tester workflow carries the Postgres-routed test files.

Every test file that skips itself without LETTA_TEST_PG_URI must be
listed in the workflow's Postgres step — otherwise it silently never
runs in CI. The discovery below scans the tree for the marker (the
`fresh_pg` fixture and direct LETTA_TEST_PG_URI reads); a new file using
either marker and missing from the list fails this module. The alembic
steps keep their order too: `upgrade head` first, then `alembic check` —
drift is measured on the migrated schema.
"""
import pathlib
import re

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "migration-test.yml"
# this file's own folder (tests/reviewer before the test-folder rename,
# tests/security after it); the workflow names the files as "$T"/<file>
TDIR = str(pathlib.Path(__file__).resolve().parent.relative_to(ROOT))

# files already run by the earlier migration-data step
ALREADY_RUN = {f"{TDIR}/test_k9_migration_data.py"}
# the cross-organization suite's Postgres parts are driven by
# LETTA_TEST_PG_URI through the folder's conftest; the file itself carries
# no marker string, so the discovery pins it explicitly
EXPLICIT_PG_FILES = {f"{TDIR}/test_cross_org_ids.py"}
EXCLUDED = {
    f"{TDIR}/conftest.py",  # the marker lives in its fixtures
    f"{TDIR}/test_migration_data_in_ci.py",  # introspects CI, needs no PG
    f"{TDIR}/test_migration_test_workflow.py",  # this file
}


def _workflow():
    return yaml.safe_load(WORKFLOW.read_text())


def _pg_routed_files_from_workflow():
    listed = set()
    for step in _workflow()["jobs"]["test"]["steps"]:
        env = step.get("env") or {}
        if env.get("LETTA_TEST_PG_URI") and step.get("name", "").lower().startswith("postgres-routed"):
            run = step.get("run", "")
            # the folder is resolved in the step: T=tests/security, else tests/reviewer
            assert 'T=tests/security; [ -d "$T" ] || T=tests/reviewer' in run, run
            assert not re.search(r"tests/[\w/]+\.py", run), "name the files through $T, not a fixed folder"
            listed |= {f"{TDIR}/{name}" for name in re.findall(r'"\$T"/(\w+\.py)', run)}
    assert listed, "no Postgres-routed files found in the workflow (the parse matched nothing)"
    return listed


def _discovered_pg_only_files():
    found = set(EXPLICIT_PG_FILES)
    for path in (ROOT / "tests").rglob("*.py"):
        rel = str(path.relative_to(ROOT))
        if rel in EXCLUDED or rel in ALREADY_RUN:
            continue
        text = path.read_text()
        if "LETTA_TEST_PG_URI" in text or "fresh_pg" in text:
            found.add(rel)
    return found


def test_the_pg_routed_step_lists_every_pg_only_file():
    listed = _pg_routed_files_from_workflow()
    expected = _discovered_pg_only_files() - ALREADY_RUN
    assert listed == expected, (
        f"workflow lists: {sorted(listed)}\n"
        f"discovered PG-only files: {sorted(expected)}\n"
        "a test file that skips without LETTA_TEST_PG_URI must be listed in migration-test.yml"
    )


def test_alembic_check_runs_after_upgrade_head():
    # the workflow runs `upgrade head` then `check` inside one step (the
    # reviewer pinned this shape: keep it); a later separate step is
    # accepted too — the invariant is that check never precedes upgrade
    upgrade_pos = None
    check_pos = None
    for step in _workflow()["jobs"]["test"]["steps"]:
        run = step.get("run", "")
        if "alembic upgrade head" in run and upgrade_pos is None:
            upgrade_pos = (upgrade_pos or 0) or (step.get("name"), run.index("alembic upgrade head"))
        if "alembic check" in run and check_pos is None:
            check_pos = (check_pos or 0) or (step.get("name"), run.index("alembic check"))
    assert upgrade_pos is not None, "the migration step must run alembic upgrade head"
    assert check_pos is not None, "alembic check must run"
    assert check_pos[0] != upgrade_pos[0] or check_pos[1] > upgrade_pos[1], (
        "alembic check must run after upgrade head (drift is measured on the migrated schema)"
    )


def test_the_pg_routed_step_provisions_a_fresh_database_with_vector():
    step = next(
        s for s in _workflow()["jobs"]["test"]["steps"] if s.get("name", "").lower().startswith("postgres-routed")
    )
    run = step.get("run", "")
    assert "DROP DATABASE IF EXISTS" in run and "CREATE DATABASE" in run, (
        "the step must provision a FRESH database: the service database was migrated and seeded by the earlier steps"
    )
    assert run.count("CREATE EXTENSION IF NOT EXISTS vector") >= 2, (
        "the vector extension must be created in the fresh database and in template1 — "
        "the per-test databases the fixtures create (CREATE DATABASE) inherit template1"
    )
    assert "-d template1" in run, "template1 must get the extension so created databases inherit it"
    env_uri = (step.get("env") or {}).get("LETTA_TEST_PG_URI", "")
    assert env_uri.endswith("/pg_routed_tests"), (
        f"the URI must point at the fresh database, not the migrated+seeded service database; got {env_uri}"
    )
