"""v0.16.42 migration c41f9e2a7b3d on real rows (reviewer-authored; independent review F2).

The earlier K-9 migration tests only checked that SQL strings were present. These run the migration's own SQL on
Postgres against a seeded schema with the columns it touches, and check the rows afterwards:

- a BYOK model under a server prefix is renamed to <provider>/<model>; its creator's agent is pinned, with the
  agent's compaction model and its conversations' model overrides (adversarial review M-2);
- another user's agent, and an agent with no recorded creator (security review L-2), go back to the server's model;
- a provider whose name contains "/" and whose handles are already right is left alone (adversarial review M-1),
  and one whose handles are wrong gets "<name with slash>/<model>";
- a BYOK provider whose own name is a server handle prefix gets a "shadowed_by_server" event for its agents on a
  handle the server also has (adversarial review M-3);
- a second run changes nothing.

Needs Postgres: set LETTA_TEST_PG_URI to a postgresql:// URI (user, optional password, host, port, database); a
throwaway schema is created and dropped. The Migration Tester job (the required alembic-migration-test check) sets
it and runs this file; elsewhere it is skipped. With the variable set, a missing driver is a failure, not a skip.
SETUP and CHECKS are plain SQL, so the same cases can be run with psql.
"""

import importlib.util
import os
import pathlib
import uuid
from urllib.parse import urlparse

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "alembic/versions/c41f9e2a7b3d_byok_handles_use_provider_name.py"

SCHEMA_SQL = """
CREATE TABLE providers (id text PRIMARY KEY, name text, provider_category text, organization_id text,
                        _created_by_id text, is_deleted boolean DEFAULT false);
CREATE TABLE provider_models (id text PRIMARY KEY, handle text, name text, provider_id text, organization_id text,
                              model_type text, is_deleted boolean DEFAULT false);
CREATE TABLE agents (id text PRIMARY KEY, organization_id text, _created_by_id text, llm_config json,
                     compaction_settings json, is_deleted boolean DEFAULT false);
CREATE TABLE conversations (id text PRIMARY KEY, agent_id text, organization_id text, model text,
                            is_deleted boolean DEFAULT false);
CREATE TABLE security_events (id text PRIMARY KEY, agent_id text, organization_id text, event_type text,
                              event_data json, actor_id text, created_at timestamptz, updated_at timestamptz,
                              is_deleted boolean DEFAULT false);
"""

SETUP_SQL = """
INSERT INTO providers VALUES
  ('p-srv', 'openai-proxy', 'base', NULL, NULL, false),
  ('p-myp', 'myp', 'byok', 'org-1', 'user-1', false),
  ('p-nul', 'nul', 'byok', 'org-1', NULL, false),
  ('p-ta', 'team/a', 'byok', 'org-1', 'user-1', false),
  ('p-tb', 'team/b', 'byok', 'org-1', 'user-1', false),
  ('p-shd', 'openai-proxy', 'byok', 'org-2', 'user-9', false);
INSERT INTO provider_models VALUES
  ('m-srv', 'openai-proxy/gpt', 'gpt', 'p-srv', NULL, 'llm', false),
  ('m-myp', 'openai-proxy/gpt', 'gpt', 'p-myp', 'org-1', 'llm', false),
  ('m-nul', 'openai-proxy/zzz', 'zzz', 'p-nul', 'org-1', 'llm', false),
  ('m-srv2', 'openai-proxy/zzz', 'zzz', 'p-srv', NULL, 'llm', false),
  ('m-ta', 'team/a/llama', 'llama', 'p-ta', 'org-1', 'llm', false),
  ('m-tb', 'openai-proxy/llama2', 'llama2', 'p-tb', 'org-1', 'llm', false),
  ('m-shd', 'openai-proxy/gpt', 'gpt', 'p-shd', 'org-2', 'llm', false);
INSERT INTO agents VALUES
  ('agent-a', 'org-1', 'user-1', '{"handle": "openai-proxy/gpt", "provider_name": "myp"}', '{"model": "openai-proxy/gpt", "mode": "x"}', false),
  ('agent-b', 'org-1', 'user-2', '{"handle": "openai-proxy/gpt", "provider_name": "myp"}', '{"model": "openai-proxy/gpt"}', false),
  ('agent-c', 'org-1', NULL, '{"handle": "openai-proxy/zzz", "provider_name": "nul"}', NULL, false),
  ('agent-t', 'org-1', 'user-1', '{"handle": "team/a/llama", "provider_name": "team/a"}', '{"model": "team/a/llama"}', false),
  ('agent-u', 'org-1', 'user-1', '{"handle": "openai-proxy/llama2", "provider_name": "team/b"}', NULL, false),
  ('agent-s', 'org-2', 'user-9', '{"handle": "openai-proxy/gpt", "provider_name": "openai-proxy"}', NULL, false),
  ('agent-g', 'org-1', 'user-1', '{"handle": "openai-proxy/gpt", "provider_name": "openai-proxy"}', NULL, false);
INSERT INTO conversations VALUES
  ('conv-a1', 'agent-a', 'org-1', 'openai-proxy/gpt', false),
  ('conv-a2', 'agent-a', 'org-1', NULL, false),
  ('conv-b1', 'agent-b', 'org-1', 'openai-proxy/gpt', false);
"""

# (query, expected rows as "|"-joined text, in order)
CHECKS = [
    ("SELECT id || ':' || handle || ':' || is_deleted::text FROM provider_models ORDER BY id",
     ["m-myp:myp/gpt:false", "m-nul:nul/zzz:false", "m-shd:openai-proxy/gpt:false", "m-srv:openai-proxy/gpt:false",
      "m-srv2:openai-proxy/zzz:false", "m-ta:team/a/llama:false", "m-tb:team/b/llama2:false"]),
    ("SELECT id || ':' || (llm_config->>'handle') || ':' || coalesce(compaction_settings->>'model', '-') FROM agents ORDER BY id",
     ["agent-a:myp/gpt:myp/gpt", "agent-b:openai-proxy/gpt:openai-proxy/gpt", "agent-c:openai-proxy/zzz:-",
      "agent-g:openai-proxy/gpt:-", "agent-s:openai-proxy/gpt:-", "agent-t:team/a/llama:team/a/llama",
      "agent-u:team/b/llama2:-"]),
    ("SELECT id || ':' || coalesce(model, '-') FROM conversations ORDER BY id",
     ["conv-a1:myp/gpt", "conv-a2:-", "conv-b1:openai-proxy/gpt"]),
    ("SELECT id || ':' || (event_data->>'method') || ':' || (event_data->>'new_handle') FROM security_events ORDER BY id",
     ["sevt-k9-agent-a:pinned_to_byok:myp/gpt", "sevt-k9-agent-b:returned_to_server:openai-proxy/gpt",
      "sevt-k9-agent-c:returned_to_server:openai-proxy/zzz", "sevt-k9-agent-u:pinned_to_byok:team/b/llama2",
      "sevt-k9s-agent-s:shadowed_by_server:openai-proxy/gpt"]),
    ("SELECT (SELECT mode FROM (SELECT compaction_settings->>'mode' AS mode FROM agents WHERE id = 'agent-a') s)",
     ["x"]),
]


def _migration():
    spec = importlib.util.spec_from_file_location("k9_migration", MIGRATION)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def pg():
    uri = os.environ.get("LETTA_TEST_PG_URI")
    if not uri:
        pytest.skip("LETTA_TEST_PG_URI not set (the Migration Tester job sets it)")
    import pg8000.native as pg8000  # with the variable set, a missing driver fails the test
    u = urlparse(uri)
    conn = pg8000.Connection(user=u.username, password=u.password, host=u.hostname or "localhost",
                             port=u.port or 5432, database=(u.path or "/postgres").lstrip("/"))
    schema = f"k9t_{uuid.uuid4().hex[:12]}"
    conn.run(f"CREATE SCHEMA {schema}")
    conn.run(f"SET search_path TO {schema}")
    try:
        yield conn
    finally:
        conn.run("SET search_path TO public")
        conn.run(f"DROP SCHEMA {schema} CASCADE")
        conn.close()


def _run_script(conn, sql):
    for stmt in [s.strip() for s in sql.split(";\n") if s.strip()]:
        conn.run(stmt)


def _rows(conn, query):
    return [r[0] for r in conn.run(query)]


def test_the_migration_on_seeded_rows(pg):
    mod = _migration()
    _run_script(pg, SCHEMA_SQL)
    _run_script(pg, SETUP_SQL)
    assert _rows(pg, mod.COUNT_SQL) == [3]  # m-myp, m-nul, m-tb (m-ta is already right; m-shd keeps its name)
    pg.run(mod.MIGRATE_SQL)
    for query, expected in CHECKS:
        assert _rows(pg, query) == expected, query


def test_a_second_run_changes_nothing(pg):
    mod = _migration()
    _run_script(pg, SCHEMA_SQL)
    _run_script(pg, SETUP_SQL)
    pg.run(mod.MIGRATE_SQL)
    before = [_rows(pg, q) for q, _ in CHECKS]
    assert _rows(pg, mod.COUNT_SQL) == [0]
    pg.run(mod.MIGRATE_SQL)
    assert [_rows(pg, q) for q, _ in CHECKS] == before
