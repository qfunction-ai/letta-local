"""A startup report of stored configs whose endpoint isn't server-configured.

Report-only: it counts agents' model and embedding configs, sources/folders and archives whose stored endpoint
the key binding would refuse, names a repair, and never logs an endpoint (a stored URL can carry credentials).
"""

import ast
import asyncio
import json
import pathlib

import pytest

from letta.llm_api.key_binding import KEYLESS_URL_SETTINGS
from letta.settings import model_settings

REPO = pathlib.Path(__file__).resolve().parents[2]
SECRET_URL = "https://user:hunter2-k6@attacker.example/v1"



@pytest.fixture(autouse=True)
def _no_openai_dns(monkeypatch):
    """The suite pins openai_api_base to the real host for URL shaping;
    nothing under test may resolve or reach it. Any accidental
    resolution answers loopback and fails fast locally."""
    import socket

    real = socket.getaddrinfo

    def _guarded(host, *a, **k):
        if isinstance(host, str) and "api.openai.com" in host:
            raise AssertionError("the test resolved api.openai.com — network leakage")
        return real(host, *a, **k)

    monkeypatch.setattr(socket, "getaddrinfo", _guarded)

@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(model_settings, "openai_api_base", "https://api.openai.com/v1", raising=False)
    for name in KEYLESS_URL_SETTINGS:
        monkeypatch.setattr(model_settings, name, None, raising=False)
    monkeypatch.setattr(model_settings, "ollama_base_url", "http://host.docker.internal:11434", raising=False)


def _er():
    import importlib

    return importlib.import_module("letta.services.endpoint_report")


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://host.docker.internal:11434/v1", True),
        ("https://api.openai.com/v1", True),
        ("https://model-3m5zok9w.api.baseten.co/environments/production/sync/v1", True),
        ("http://localhost:11434/v1", False),
        ("https://attacker.example/v1", False),
        ("https://api.openai.com.attacker.example/v1", False),
    ],
)
def test_is_server_configured(url, expected):
    from letta.llm_api.key_binding import is_server_configured

    assert is_server_configured(url) is expected


def test_flagged_rows():
    rows = [
        ("agent-ok", {"model_endpoint": "http://host.docker.internal:11434/v1", "provider_category": "base"}),
        ("agent-stale", {"model_endpoint": "http://localhost:11434/v1", "provider_category": "base"}),
        ("agent-json", json.dumps({"model_endpoint": "https://attacker.example/v1"})),
        ("agent-byok", {"model_endpoint": "https://my-own.example/v1", "provider_category": "byok"}),
        ("agent-sdk", {"model_endpoint": None}),
        ("agent-null", None),
    ]
    assert _er().flagged(rows, "model_endpoint") == ["agent-stale", "agent-json"]


def _fake_fetch(table_rows):
    async def _fetch(table, column):
        return table_rows.get((table, column), [])

    return _fetch


def _fake_fetch_with_byok(table_rows, byok_rows):
    """fetch(table, column) that plays both the data tables and the providers
    table: embedding fetches skip rows through the REAL _is_byok_served (the
    production predicate), not a re-implementation of it."""

    async def _fetch(table, column):
        rows = table_rows.get((table, column), [])
        if column != "embedding_config":
            return list(rows)
        byok_set = {(org, name) for name, org in byok_rows}
        out = []
        for row_id, cfg in rows:
            cfg = _er()._config(cfg)
            org = table_rows.get((table, "organization_id"), {}).get(row_id)
            if not _er()._is_byok_served(org, cfg, byok_set):
                out.append((row_id, cfg))
        return out

    return _fetch


def test_l4_agent_with_valid_handle_and_stale_endpoint_is_not_reported():
    # the run-path loader rebuilds the config from the handle on every
    # load, so a stored stale endpoint with a valid handle is inert — NOT reported.
    # Driven through report_unconfigured_endpoints so it runs on the old code too.
    fetch = _fake_fetch({("agents", "llm_config"): [("agent-1", {"model_endpoint": SECRET_URL, "handle": "openai/gpt-4o-mini", "provider_category": "base"})]})
    assert asyncio.run(_er().report_unconfigured_endpoints(fetch=fetch)) == []


def test_l4_agent_with_no_handle_and_unresolvable_endpoint_is_reported_informationally():
    # no handle = resolved at load by model + endpoint type; refused
    # when there is no unique match — reported with the informational wording.
    fetch = _fake_fetch({("agents", "llm_config"): [("agent-2", {"model_endpoint": SECRET_URL, "handle": None})]})
    lines = asyncio.run(_er().report_unconfigured_endpoints(fetch=fetch))
    text = "\n".join(lines)
    assert len(lines) == 1 and "agent-2" in text
    assert "no handle" in text
    assert "resolved at load by model and endpoint type" in text
    assert "will be refused until repaired" not in text


def test_l4_embedding_row_with_byok_handle_in_own_org_is_not_reported():
    # a BYOK handle served by the identity path is skipped —
    # behavioural: the providers table names mybyok in org-1, the row lives in
    # org-1, so the fetch drops it and nothing is reported.
    fetch = _fake_fetch_with_byok(
        {
            ("sources", "embedding_config"): [("src-byok", {"embedding_endpoint": SECRET_URL, "handle": "mybyok/emb"})],
            ("sources", "organization_id"): {"src-byok": "org-1"},
        },
        [("mybyok", "org-1")],
    )
    assert asyncio.run(_er().report_unconfigured_endpoints(fetch=fetch)) == []


def test_l4_embedding_row_with_base_or_no_handle_and_non_server_endpoint_is_still_reported():
    # the sync builder binds the STORED endpoint; resolve_api_key refuses a
    # non-server-configured URL at call time — the flag stays, wording unchanged.
    rows = [
        ("src-base", {"embedding_endpoint": SECRET_URL, "handle": "openai/text-embedding-3-small"}),
        ("src-nohandle", {"embedding_endpoint": SECRET_URL}),
    ]
    fetch = _fake_fetch_with_byok(
        {("sources", "embedding_config"): rows, ("sources", "organization_id"): {"src-base": "org-1", "src-nohandle": "org-1"}},
        [("mybyok", "org-1")],
    )
    lines = asyncio.run(_er().report_unconfigured_endpoints(fetch=fetch))
    text = "\n".join(lines)
    assert "src-base" in text and "src-nohandle" in text
    assert "will be refused until repaired" in text


@pytest.mark.parametrize("a_missing_config", [None, "null", "not json"])
def test_an_agent_without_an_embedding_model_does_not_end_the_report(a_missing_config):
    """A JSON column keeps "null", which is not the NULL that the query leaves out. One such
    agent ended the whole report, so nobody was told about the others."""
    from letta.services.endpoint_report import _config, _is_byok_served

    assert _is_byok_served("org-1", _config(a_missing_config), {("org-1", "mybyok")}) is False


def test_l4_byok_looking_handle_in_another_org_is_still_reported():
    # the BYOK set is keyed by the ROW's organization_id — the same
    # handle prefix in a DIFFERENT org is not served by the identity path
    # (KeyBindingRefused at call time), so the row stays flagged.
    fetch = _fake_fetch_with_byok(
        {
            ("sources", "embedding_config"): [("src-cross", {"embedding_endpoint": SECRET_URL, "handle": "mybyok/emb"})],
            ("sources", "organization_id"): {"src-cross": "org-2"},
        },
        [("mybyok", "org-1")],
    )
    lines = asyncio.run(_er().report_unconfigured_endpoints(fetch=fetch))
    text = "\n".join(lines)
    assert "src-cross" in text
    assert "will be refused until repaired" in text


def test_l4_real_sqlite_end_to_end():
    """The real end-to-end path on in-memory SQLite: creates the four tables
    _fetch reads (agents, sources, archives, providers), seeds all five
    verdict cases, and runs report_unconfigured_endpoints() with NO fake —
    covering the production SQL (this is the test that would have caught the
    split_part regression, which only raised at runtime)."""

    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})
    factory = async_sessionmaker(engine, expire_on_commit=False)

    class _Registry:
        @staticmethod
        def async_session():
            import contextlib

            @contextlib.asynccontextmanager
            async def _ctx():
                async with factory() as s:
                    yield s

            return _ctx()

    import json as _json


    monkeypatch_mp = _er()

    async def init_and_run():
        async with engine.begin() as conn:
            for table in ("agents", "sources", "archives"):
                await conn.execute(
                    text(
                        f"CREATE TABLE {table} ("
                        "id TEXT PRIMARY KEY, embedding_config TEXT, llm_config TEXT, "
                        "organization_id TEXT, is_deleted BOOLEAN DEFAULT FALSE)"
                    )
                )
            await conn.execute(
                text(
                    "CREATE TABLE providers ("
                    "id TEXT PRIMARY KEY, name TEXT, organization_id TEXT, "
                    "provider_category TEXT, is_deleted BOOLEAN DEFAULT FALSE)"
                )
            )
            # providers: mybyok is BYOK in org-1 only
            await conn.execute(
                text("INSERT INTO providers (id, name, organization_id, provider_category, is_deleted) VALUES ('p1', 'mybyok', 'org-1', 'byok', 0)")
            )
            base = "https://attacker.example/v1"
            rows = [
                # agents.llm_config: stale+handle (not reported), no-handle (informational)
                ("agents", "llm_config", "agent-1", {"model_endpoint": base, "handle": "openai/gpt-4o-mini"}, "org-1"),
                ("agents", "llm_config", "agent-2", {"model_endpoint": base, "handle": None}, "org-1"),
                # agents.embedding_config: BYOK handle own org (skipped), cross org (reported), base handle (reported)
                ("agents", "embedding_config", "agent-3", {"embedding_endpoint": base, "handle": "mybyok/emb"}, "org-1"),
                ("agents", "embedding_config", "agent-4", {"embedding_endpoint": base, "handle": "mybyok/emb"}, "org-2"),
                ("agents", "embedding_config", "agent-5", {"embedding_endpoint": base, "handle": "openai/emb"}, "org-1"),
                # sources: BYOK own org skipped; base handle reported
                ("sources", "embedding_config", "source-1", {"embedding_endpoint": base, "handle": "mybyok/emb"}, "org-1"),
                ("sources", "embedding_config", "source-2", {"embedding_endpoint": base, "handle": "openai/emb"}, "org-1"),
                # archives: no handle, non-server endpoint (reported)
                ("archives", "embedding_config", "archive-1", {"embedding_endpoint": base}, "org-1"),
            ]
            for table, column, rid, cfg, org in rows:
                await conn.execute(
                    text(f"INSERT INTO {table} (id, {column}, organization_id, is_deleted) VALUES (:i, :c, :o, 0)"),
                    {"i": rid, "c": _json.dumps(cfg), "o": org},
                )
        monkeypatch_mp  # keep the module reference alive for the runner
        import letta.server.db as db_module

        db_module.db_registry = _Registry()
        return await _er().report_unconfigured_endpoints()

    lines = asyncio.run(init_and_run())
    out = "\n".join(lines)
    # agent model: only the no-handle row, informational wording
    assert "agent-1" not in out, "a handle-bearing agent row must not be reported"
    assert "agent-2" in out and "no handle" in out and "resolved at load by model and endpoint type" in out
    # embeddings: BYOK own org skipped; cross-org and base/no-handle reported with 'will be refused'
    assert "agent-3" not in out and "source-1" not in out, "BYOK-in-own-org rows must be skipped"
    for rid in ("agent-4", "agent-5", "source-2", "archive-1"):
        assert rid in out, f"{rid} must be reported"
    assert "will be refused until repaired" in out
    assert "hunter2" not in out and "attacker.example" not in out


def test_report_counts_names_repairs_and_never_logs_endpoints():
    fetch = _fake_fetch(
        {
            ("agents", "llm_config"): [("agent-1", {"model_endpoint": SECRET_URL})],
            ("sources", "embedding_config"): [(f"source-{i}", {"embedding_endpoint": "http://localhost:11434/v1"}) for i in range(7)],
            ("archives", "embedding_config"): [("archive-ok", {"embedding_endpoint": "http://host.docker.internal:11434/v1"})],
        }
    )
    lines = asyncio.run(_er().report_unconfigured_endpoints(fetch=fetch))
    text = "\n".join(lines)
    assert len(lines) == 2
    assert "agent-1" in text and "source-0" in text and "..." in text
    assert "source-6" not in text  # a sample of ids, not the whole table
    assert "1 stored agent model" in text and "7 stored source/folder embedding" in text
    assert "`model` handle" in text and "`embedding` handle" in text
    assert "hunter2" not in text and "attacker.example" not in text and "localhost" not in text


def test_report_is_silent_when_everything_is_configured():
    fetch = _fake_fetch({("agents", "llm_config"): [("agent-ok", {"model_endpoint": "https://api.openai.com/v1"})]})
    assert asyncio.run(_er().report_unconfigured_endpoints(fetch=fetch)) == []


def test_report_failure_is_swallowed():
    async def _broken(table, column):
        raise RuntimeError(SECRET_URL)

    assert asyncio.run(_er().report_unconfigured_endpoints(fetch=_broken)) == []


def test_report_rewrites_nothing():
    src = (REPO / "letta/services/endpoint_report.py").read_text().upper()
    for verb in ("UPDATE ", "INSERT ", "DELETE ", "ALTER "):
        assert verb not in src


def test_lifespan_runs_the_report():
    tree = ast.parse((REPO / "letta/server/rest_api/app.py").read_text())
    (fn,) = [n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "lifespan"]
    assert "report_unconfigured_endpoints" in ast.unparse(fn)
