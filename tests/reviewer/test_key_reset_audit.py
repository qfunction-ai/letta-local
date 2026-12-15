"""`letta deployment key-reset` leaves an audit trail.

Every key-reset run that writes something records exactly one
encryption_key_reset security event: scope deployment, event_data with
the mode, the values nulled per table.column, the legacy rows left for
the next preflight, and via — never a value, a key or a key-file path.
The discarded mode writes the event in the SAME transaction as the NULL
updates and the new check row (an injected failure after the NULLs
leaves neither); a dry run writes nothing, event included. No change to
the legacy plaintext handling: after a discard and then a preflight, no
legacy plaintext remains.

Postgres only: key-reset refuses anything else, and the runs go through
the fresh-Postgres factory (real migrations, real registry).
"""

import json

import pytest

from letta.cli.deployment_cli import KEY_CHECK_PROBE, KEY_CHECK_STATE_KEY
from letta.helpers.crypto_utils import CryptoUtils
from tests.reviewer.conftest import _seed, _table_rows

pytestmark = pytest.mark.skipif(
    not pytest.importorskip("os").environ.get("LETTA_TEST_PG_URI"),
    reason="key-reset runs only on the test Postgres",
)


def _run_key_reset(*args):
    from letta.main import app

    from typer.testing import CliRunner

    return CliRunner().invoke(app, ["deployment", "key-reset", *args])


def _run_preflight():
    from letta.main import app

    from typer.testing import CliRunner

    return CliRunner().invoke(app, ["deployment", "preflight"])


def _reset_events(uri):
    from sqlalchemy import text

    from tests.reviewer.conftest import _sync_engine

    engine = _sync_engine(uri)
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT event_type, scope, principal_id, event_data FROM security_events WHERE event_type = 'encryption_key_reset'")
        ).all()
    engine.dispose()
    return rows


def _all_events(uri):
    from sqlalchemy import text

    from tests.reviewer.conftest import _sync_engine

    engine = _sync_engine(uri)
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT event_type, scope, principal_id, event_data FROM security_events")).all()
    engine.dispose()
    return rows


def test_a_discard_writes_exactly_one_event_with_counts_and_no_values(fresh_pg):
    from letta.settings import settings

    uri = fresh_pg()
    old_key = settings.resolved_encryption_key()[0]
    _seed(
        uri,
        [
            "INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-k', 'org-seed', 'agent-seed', 'TOKEN', 'legacy-plaintext-marker', 'enc:v1:someciphertext')",
            "INSERT INTO sandbox_environment_variables (id, organization_id, sandbox_config_id, key, value, value_enc) VALUES ('sev-k', 'org-seed', 'cfg-seed', 'TOKEN', 'ph', 'enc:v1:anotherciphertext')",
        ],
    )
    result = _run_key_reset("--discard-secrets", "--yes")
    assert result.exit_code == 0, (result.stdout, result.stderr)
    events = _reset_events(uri)
    assert len(events) == 1, events
    event_type, scope, principal_id, event_data = events[0]
    assert event_type == "encryption_key_reset"
    assert scope == "deployment"
    assert principal_id == "admin"
    assert event_data["mode"] == "discarded", event_data
    from letta.cli.secrets_cli import SECRET_TABLES

    expected_nulled = {f"{table}.{column}": 0 for table, cols in SECRET_TABLES.items() for _attr, column in cols}
    expected_nulled["agent_environment_variables.value_enc"] = 1
    expected_nulled["sandbox_environment_variables.value_enc"] = 1
    assert event_data["nulled"] == expected_nulled, event_data
    assert event_data["legacy_rows_left"] == 2, event_data
    assert event_data["via"] == "cli", event_data
    # no value, no key, no key-file path anywhere in the record
    dumped = json.dumps([list(row) for row in events], default=str)
    assert "legacy-plaintext-marker" not in dumped
    assert "enc:v1:someciphertext" not in dumped
    assert "enc:v1:anotherciphertext" not in dumped
    assert old_key not in dumped
    assert "encryption_key" not in dumped.replace("encryption_key_reset", "")
    # the writes happened: the enc columns are NULL and the check row decrypts
    env_rows = _table_rows(uri, "agent_environment_variables", ["value", "value_enc"])
    assert env_rows[0][1] is None and env_rows[0][0] == "legacy-plaintext-marker"
    stored = _table_rows(uri, "deployment_state", ["key", "value"], order_by="key")
    check = [row[1] for row in stored if row[0] == KEY_CHECK_STATE_KEY][0]
    assert CryptoUtils.decrypt(check) == KEY_CHECK_PROBE


def test_the_empty_database_path_writes_its_event(fresh_pg):
    uri = fresh_pg()
    result = _run_key_reset()
    assert result.exit_code == 0, (result.stdout, result.stderr)
    events = _reset_events(uri)
    assert len(events) == 1, events
    event_type, scope, principal_id, event_data = events[0]
    assert event_type == "encryption_key_reset"
    assert scope == "deployment"
    assert principal_id == "admin"
    assert event_data["mode"] == "empty_db_check_written", event_data
    assert event_data["nulled"] == {}, event_data
    assert event_data["legacy_rows_left"] == 0, event_data
    assert event_data["via"] == "cli", event_data


def test_a_dry_run_writes_nothing_including_no_event(fresh_pg):
    uri = fresh_pg()
    _seed(
        uri,
        [
            "INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-k', 'org-seed', 'agent-seed', 'TOKEN', 'ph', 'enc:v1:someciphertext')",
        ],
    )
    before_rows = _table_rows(uri, "agent_environment_variables", ["value", "value_enc"])
    result = _run_key_reset("--discard-secrets")
    assert result.exit_code == 2, (result.stdout, result.stderr)
    assert _all_events(uri) == [], _all_events(uri)
    assert _table_rows(uri, "agent_environment_variables", ["value", "value_enc"]) == before_rows
    stored = _table_rows(uri, "deployment_state", ["key", "value"], order_by="key")
    assert KEY_CHECK_STATE_KEY not in [row[0] for row in stored]


def test_a_failure_injected_after_the_nulls_leaves_neither_the_nulls_nor_the_event(fresh_pg, monkeypatch):
    uri = fresh_pg()
    _seed(
        uri,
        [
            "INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-k', 'org-seed', 'agent-seed', 'TOKEN', 'legacy-plaintext-marker', 'enc:v1:someciphertext')",
        ],
    )
    before_rows = _table_rows(uri, "agent_environment_variables", ["value", "value_enc"])

    from letta.orm.deployment_state import DeploymentStateManager

    original_set = DeploymentStateManager.set

    async def _boom(self, key, value, session=None):
        raise RuntimeError("injected failure after the NULLs")

    monkeypatch.setattr(DeploymentStateManager, "set", _boom)
    result = _run_key_reset("--discard-secrets", "--yes")
    monkeypatch.setattr(DeploymentStateManager, "set", original_set)
    assert result.exit_code != 0, (result.stdout, result.stderr)
    # nothing committed: the ciphertext is still there, no check row, no event
    assert _table_rows(uri, "agent_environment_variables", ["value", "value_enc"]) == before_rows
    stored = _table_rows(uri, "deployment_state", ["key", "value"], order_by="key")
    assert KEY_CHECK_STATE_KEY not in [row[0] for row in stored]
    assert _all_events(uri) == [], _all_events(uri)


def test_after_a_discard_and_a_preflight_no_legacy_plaintext_remains(fresh_pg):
    uri = fresh_pg()
    _seed(
        uri,
        [
            "INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-k', 'org-seed', 'agent-seed', 'TOKEN', 'legacy-plaintext-marker', NULL)",
        ],
    )
    result = _run_key_reset("--discard-secrets", "--yes")
    assert result.exit_code == 0, (result.stdout, result.stderr)
    pre = _run_preflight()
    assert pre.exit_code == 0, (pre.stdout, pre.stderr)
    rows = _table_rows(uri, "agent_environment_variables", ["value", "value_enc"])
    assert rows[0][0] in (None, ""), rows
    from letta.helpers.crypto_utils import CryptoUtils

    assert rows[0][1].startswith("enc:v1:"), rows
    assert CryptoUtils.decrypt(rows[0][1]) == "legacy-plaintext-marker"


def test_the_reset_event_ids_are_unique_per_run(fresh_pg):
    uri = fresh_pg()
    assert _run_key_reset().exit_code == 0
    assert _run_key_reset().exit_code == 0
    events = _reset_events(uri)
    assert len(events) == 2, events
    ids = _table_rows(uri, "security_events", ["id"], order_by="id")
    assert len({row[0] for row in ids}) == len(ids)
