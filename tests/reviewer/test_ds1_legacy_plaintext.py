"""v0.16.43 data-safety DS-1: no plaintext copies of secrets (reviewer-authored; Thanksgiving review A-3).

Encryption at rest stores secrets in `*_enc` columns. The MCP manager still wrote a plaintext copy of an SSE
token, custom headers and the OAuth codes, tokens and client secret into the legacy columns ("dual-write during
migration"), with or without LETTA_ENCRYPTION_KEY, so a database dump held them in clear. `letta secrets
reencrypt` and the startup report looked only at `*_enc`, so they called such a database clean.

Now:
- the MCP manager writes only `*_enc` and clears the legacy column;
- migration e7d1a3b5c9f2 clears legacy plaintext wherever `*_enc` holds the value (no key needed: reads use
  `*_enc` first);
- `letta secrets reencrypt` moves legacy plaintext that has no `*_enc` value into `*_enc`, encrypted and marked,
  and clears it; its dry run and the startup report count such rows.
"""

import importlib.util
import pathlib
import re
import sqlite3

ROOT = pathlib.Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "alembic/versions/e7d1a3b5c9f2_clear_legacy_plaintext_secrets.py"
MANAGER = ROOT / "letta/services/mcp_server_manager.py"

EXPECTED_LEGACY = {
    ("mcp_server", "token", "token_enc", "text"),
    ("mcp_server", "custom_headers", "custom_headers_enc", "json"),
    ("mcp_oauth", "authorization_code", "authorization_code_enc", "text"),
    ("mcp_oauth", "access_token", "access_token_enc", "text"),
    ("mcp_oauth", "refresh_token", "refresh_token_enc", "text"),
    ("mcp_oauth", "client_secret", "client_secret_enc", "text"),
    ("providers", "api_key", "api_key_enc", "text"),
    ("providers", "access_key", "access_key_enc", "text"),
    ("sandbox_environment_variables", "value", "value_enc", "notnull_text"),
    ("agent_environment_variables", "value", "value_enc", "notnull_text"),
}


def _migration():
    spec = importlib.util.spec_from_file_location("ds1_migration", MIGRATION)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- the write path ---


def test_the_mcp_manager_writes_no_plaintext_copy():
    src = MANAGER.read_text()
    assert "Keep plaintext for dual-write" not in src
    writes = re.findall(
        r"\.(token|custom_headers|authorization_code|access_token|refresh_token|client_secret)\s*=\s*(update_data|session_update)\b", src
    )
    assert writes == [], writes


# --- the inventory ---


def test_the_legacy_inventory_is_complete():
    from letta.cli.secrets_cli import LEGACY_COLUMNS

    assert set(LEGACY_COLUMNS) == EXPECTED_LEGACY


def test_the_inventory_matches_the_orm():
    # Read from the ORM source (the column names as declared), so this runs without a database driver.
    files = {
        "mcp_server": "letta/orm/mcp_server.py",
        "mcp_oauth": "letta/orm/mcp_oauth.py",
        "providers": "letta/orm/provider.py",
        "sandbox_environment_variables": "letta/orm/sandbox_config.py",
        "agent_environment_variables": "letta/orm/sandbox_config.py",
    }
    for table, legacy, enc, _ in EXPECTED_LEGACY:
        src = (ROOT / files[table]).read_text()
        body = src.split(f'__tablename__ = "{table}"', 1)[1].split("\nclass ", 1)[0]
        cols = set(re.findall(r"^    (\w+): Mapped", body, re.M))
        assert legacy in cols and enc in cols, (table, legacy, enc, sorted(cols))


# --- the migration, on real rows (SQLite; the SQL is plain UPDATEs) ---

SCHEMA = """
CREATE TABLE mcp_server (id TEXT PRIMARY KEY, token TEXT, token_enc TEXT, custom_headers JSON, custom_headers_enc TEXT);
CREATE TABLE mcp_oauth (id TEXT PRIMARY KEY, authorization_code TEXT, authorization_code_enc TEXT, access_token TEXT,
  access_token_enc TEXT, refresh_token TEXT, refresh_token_enc TEXT, client_secret TEXT, client_secret_enc TEXT);
CREATE TABLE providers (id TEXT PRIMARY KEY, api_key TEXT, api_key_enc TEXT, access_key TEXT, access_key_enc TEXT);
CREATE TABLE sandbox_environment_variables (id TEXT PRIMARY KEY, value TEXT NOT NULL, value_enc TEXT);
CREATE TABLE agent_environment_variables (id TEXT PRIMARY KEY, value TEXT NOT NULL, value_enc TEXT);
"""
SEED = """
INSERT INTO mcp_server VALUES ('s-both', 'tok', 'enc:v1:x', '{"a": "b"}', 'enc:v1:y'), ('s-only', 'tok', NULL, '{"a": "b"}', NULL),
  ('s-enc', NULL, 'enc:v1:x', NULL, 'enc:v1:y');
INSERT INTO mcp_oauth VALUES ('o-both', 'c', 'enc:v1:1', 'a', 'enc:v1:2', 'r', 'enc:v1:3', 's', 'enc:v1:4'),
  ('o-only', 'c', NULL, 'a', NULL, 'r', NULL, 's', NULL);
INSERT INTO providers VALUES ('p-both', 'k', 'enc:v1:k', 'ak', 'enc:v1:a'), ('p-only', 'k', NULL, NULL, NULL);
INSERT INTO sandbox_environment_variables VALUES ('e-both', 'v', 'enc:v1:v'), ('e-only', 'v', NULL), ('e-new', '', 'enc:v1:v');
INSERT INTO agent_environment_variables VALUES ('a-both', 'v', 'enc:v1:v'), ('a-only', 'v', NULL);
"""


def _db():
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA + SEED)
    return db


def _run(db):
    changed = 0
    for stmt in _migration().CLEAR_SQL:
        changed += db.execute(stmt).rowcount
    return changed


def test_the_migration_clears_plaintext_only_where_enc_holds_the_value():
    db = _db()
    assert _run(db) == 10  # 2 mcp_server + 4 mcp_oauth + 2 providers + 1 + 1 env vars
    rows = lambda q: db.execute(q).fetchall()  # noqa: E731
    assert rows("SELECT id, token, custom_headers FROM mcp_server ORDER BY id") == [
        ("s-both", None, None), ("s-enc", None, None), ("s-only", "tok", '{"a": "b"}')]
    assert rows("SELECT id, authorization_code, access_token, refresh_token, client_secret FROM mcp_oauth ORDER BY id") == [
        ("o-both", None, None, None, None), ("o-only", "c", "a", "r", "s")]
    assert rows("SELECT id, api_key, access_key FROM providers ORDER BY id") == [("p-both", None, None), ("p-only", "k", None)]
    assert rows("SELECT id, value FROM sandbox_environment_variables ORDER BY id") == [("e-both", ""), ("e-new", ""), ("e-only", "v")]
    assert rows("SELECT id, value FROM agent_environment_variables ORDER BY id") == [("a-both", ""), ("a-only", "v")]
    # the encrypted values are untouched
    assert rows("SELECT count(*) FROM mcp_oauth WHERE access_token_enc = 'enc:v1:2'") == [(1,)]


def test_a_second_run_changes_nothing():
    db = _db()
    _run(db)
    assert _run(db) == 0


def test_the_migration_is_wired_and_the_only_head():
    text = MIGRATION.read_text()
    assert 'down_revision: Union[str, None] = "c41f9e2a7b3d"' in text
    assert "for stmt in CLEAR_SQL:" in text
    children = [p.name for p in (ROOT / "alembic/versions").glob("*.py") if '"e7d1a3b5c9f2"' in p.read_text() and p != MIGRATION]
    # DS-2 follows it (test_ds2_audit_survives_agent_delete.py keeps that one the only head)
    assert children == ["f1c3d5e7a9b2_security_events_survive_agent_delete.py"], children


# --- reencrypt and the report ---


def test_the_legacy_plan():
    from letta.cli.secrets_cli import legacy_action

    assert legacy_action("text", "tok", "enc:v1:x") == "clear"
    assert legacy_action("text", "tok", None) == "move"
    assert legacy_action("text", None, None) is None
    assert legacy_action("text", "", None) is None
    assert legacy_action("notnull_text", "", "enc:v1:v") is None
    assert legacy_action("notnull_text", "v", None) == "move"
    assert legacy_action("json", {"a": "b"}, None) == "move"


def test_legacy_values_become_the_plaintext_the_readers_expect():
    from letta.cli.secrets_cli import legacy_cleared, legacy_plaintext

    assert legacy_plaintext("text", "tok") == "tok"
    assert legacy_plaintext("json", {"a": "b"}) == '{"a": "b"}'  # what the manager encrypts for custom_headers
    assert legacy_plaintext("json", '{"a": "b"}') == '{"a": "b"}'
    assert legacy_cleared("text") is None and legacy_cleared("json") is None
    assert legacy_cleared("notnull_text") == ""  # NOT NULL column


def test_reencrypt_and_the_report_cover_the_legacy_columns():
    src = (ROOT / "letta/cli/secrets_cli.py").read_text()
    for fn in ("_dry_run", "_apply", "report_unmarked_secret_rows"):
        body = src.split(f"def {fn}(", 1)[1].split("\ndef ", 1)[0]
        assert "LEGACY_COLUMNS" in body or "_legacy" in body, fn
