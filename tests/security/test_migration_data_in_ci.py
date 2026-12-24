"""The migration data tests run in CI.

test_k9_migration_data.py (in this folder) runs a migration's own SQL on seeded rows in Postgres and is skipped
without LETTA_TEST_PG_URI. The Migration Tester job (the required alembic-migration-test check) has the Postgres
service, so it sets the variable and runs that file; this test keeps that step in place.
"""

import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/migration-test.yml"


def test_the_migration_tester_runs_the_data_tests_against_its_postgres():
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["test"]["steps"]
    runs = [s for s in steps if '"$T"/test_k9_migration_data.py' in str(s.get("run", ""))]
    assert len(runs) == 1, "the Migration Tester must run the migration data tests"
    step = runs[0]
    assert 'T=tests/security; [ -d "$T" ] || T=tests/reviewer' in step["run"], step["run"]
    assert str(step.get("env", {}).get("LETTA_TEST_PG_URI", "")).startswith("postgresql://"), step
    assert "pytest" in step["run"]
    names = [s.get("name", "") for s in steps]
    assert names.index(step.get("name", "")) > names.index("Test alembic migration"), "run after the migration test"
