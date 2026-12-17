"""Startup scan of stored values that carry a server secret.

The scan (letta/security/server_credentials.py::scan_stored_values_for_secrets)
pages sandbox_environment_variables and agent_environment_variables, decrypts
value_enc in memory only, and warns once per row whose value carries a server
secret (the runtime strip's own rule: get_sensitive_env_values() +
_value_carries_secret()). Time-budgeted; never blocks or fails startup; never
logs a secret value or any part of one (no 8-character substring of any secret
appears in any log record).
"""

import asyncio

from letta.schemas.secret import Secret
from letta.security import server_credentials as sc
from letta.settings import settings as app_settings

# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------


class FakeRow:
    """Row-tuple stand-in: what the dedicated select returns (id, key, value,
    value_enc, owner_id, organization_id, created_at)."""

    def __init__(self, id, key, value=None, value_enc=None, owner="agent-1", org="org-1", created_at=None):
        import datetime as _dt

        self.id = id
        self.key = key
        self.value = value
        self.value_enc = value_enc
        self.owner_id = owner
        self.organization_id = org
        self.created_at = created_at or _dt.datetime(2026, 12, 4, i=0) if False else _dt.datetime(2026, 12, 4)


class FakeModel:
    """Stands in for one ORM model: serves fixed pages through a fake
    session.execute() honoring the (created_at, id) keyset cursor."""

    def __init__(self, name, pages):
        self._name = name
        self._pages = pages
        self.cursors = []
        # column attributes the scan's select() references
        self.id = "id"
        self.key = "key"
        self.value = "value"
        self.value_enc = "value_enc"
        self.sandbox_config_id = "sandbox_config_id"
        self.agent_id = "agent_id"
        self.organization_id = "organization_id"
        self.created_at = "created_at"
        self.is_deleted = "is_deleted"

    def rows_flat(self):
        out = []
        for page in self._pages:
            for r in page:
                out.append((r.id, r.key, r.value, r.value_enc, r.owner_id, r.organization_id))
        return out

    async def execute(self, stmt):
        """Serve the next page after the id cursor."""
        rows = self.rows_flat()
        cursor = self.cursors[-1] if self.cursors else None
        if cursor is not None:
            rows = [r for r in rows if r[0] > cursor]
        page = rows[:200]
        self.cursors.append(page[-1][0] if page else None)
        return _FakeResult(page)

    async def list_async(self, db_session=None, after=None, limit=None, **kw):
        raise AssertionError("the scan must not use list_async anymore")


class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class _SelectCapture:
    """Captures the last executed statement so tests can assert paging."""

    last = None


class FakeSession:
    """Async context manager whose execute() routes by the compiled FROM table
    name — the scan compiles real ORM classes, so the FROM names the source."""

    def __init__(self, fakes):
        self._fakes = {f._name: f for f in fakes}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def execute(self, stmt):
        compiled = str(stmt)
        for table_name, fake in self._fakes.items():
            if table_name in compiled:
                fake.last_stmt = compiled
                return await fake.execute(stmt)
        raise AssertionError(f"no fake model matched the statement: {compiled[:120]}")


class FakeDbRegistry:
    def __init__(self, session):
        self._session = session

    def async_session(self):
        return self._session


def _make_pages(rows, page_size):
    return [rows[i : i + page_size] for i in range(0, len(rows), page_size)] or [[]]


def _install_fake(model_pages, monkeypatch):
    """Patch db_registry with a fake session serving the fixed pages, and make
    the module-level `from letta.orm.sandbox_config import ...` inside the scan
    resolve to the fake models. Returns (sandbox_fake, agent_fake)."""

    sandbox = FakeModel("sandbox_environment_variables", model_pages[0])
    agent = FakeModel("agent_environment_variables", model_pages[1])

    session = FakeSession([sandbox, agent])
    registry = FakeDbRegistry(session)

    import letta.server.db as db_mod

    monkeypatch.setattr(db_mod, "db_registry", registry, raising=False)

    real_import = __import__

    def fake_import(name, *a, **kw):
        if name == "letta.orm.sandbox_config":
            mod = real_import(name, *a, **kw)
            mod.SandboxEnvironmentVariable = sandbox
            mod.AgentEnvironmentVariable = agent
            return mod
        return real_import(name, *a, **kw)

    return sandbox, agent


async def run_scan():
    seen: list[str] = []
    await sc.scan_stored_values_for_secrets(seen_ids=seen)
    return seen


SENSITIVE = {"sk-vllm-" + "a" * 57, "server-password-" + "b" * 20}


# ---------------------------------------------------------------------------
# 1. three planted values: exactly two warnings, no secret material in logs
# ---------------------------------------------------------------------------


def test_three_planted_values_warn_exactly_and_leak_nothing(monkeypatch, caplog):
    import logging

    vllm_dummy = "sk-vllm-" + "a" * 57
    pw_dummy = "server-password-" + "b" * 20
    rows_agent = [
        FakeRow("agent-env-1", "VL_KEY", value="Bearer " + vllm_dummy),
        FakeRow("agent-env-2", "DB_PASS", value=pw_dummy),
        FakeRow("agent-env-3", "CLEAN", value="just-a-normal-value"),
    ]
    _sandbox, _agent = _install_fake(([], _make_pages(rows_agent, 200)), monkeypatch)
    monkeypatch.setattr(sc, "get_sensitive_env_values", lambda: set(SENSITIVE))
    monkeypatch.setattr(app_settings, "secret_scan_budget_seconds", 30.0)

    with caplog.at_level(logging.DEBUG, logger=sc.logger.name):
        asyncio.run(run_scan())

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "carries a server secret" in r.message]
    assert len(warnings) == 2, caplog.text
    warned_keys = {w.args[1] for w in warnings}
    assert warned_keys == {"VL_KEY", "DB_PASS"}
    kinds = sorted(w.args[0] for w in warnings)
    assert kinds == sorted(["agent environment variable (also exposed as agent secrets)"] * 2)
    # owner label + owner id + organization present
    assert all(w.args[2] == "agent" for w in warnings)
    assert all(w.args[3] == "agent-1" for w in warnings)
    assert all(w.args[4] == "org-1" for w in warnings)
    # summary WARNING present, mentions 2 flagged
    summaries = [r for r in caplog.records if "Stored-secret scan complete" in r.message and r.levelno == logging.WARNING]
    assert len(summaries) == 1
    assert summaries[0].args[0] == 2
    # no 8-char substring of either dummy secret anywhere in the log
    for secret in (vllm_dummy, pw_dummy):
        for i in range(len(secret) - 7):
            assert secret[i : i + 8] not in caplog.text


# ---------------------------------------------------------------------------
# 2. encrypted stored values are detected (decrypt in memory only)
# ---------------------------------------------------------------------------


def test_encrypted_stored_value_is_detected(monkeypatch, caplog):
    import logging

    pw_dummy = "server-password-" + "b" * 20
    enc = Secret.from_plaintext(pw_dummy).get_encrypted()
    rows_sandbox = [FakeRow("sb-env-1", "SNEAKY", value_enc=enc, owner="sbx-1")]
    _sandbox, _agent = _install_fake((_make_pages(rows_sandbox, 200), []), monkeypatch)
    monkeypatch.setattr(sc, "get_sensitive_env_values", lambda: set(SENSITIVE))
    monkeypatch.setattr(app_settings, "secret_scan_budget_seconds", 30.0)

    with caplog.at_level(logging.DEBUG, logger=sc.logger.name):
        asyncio.run(run_scan())

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "carries a server secret" in r.message]
    assert len(warnings) == 1
    assert warnings[0].args[1] == "SNEAKY"
    assert warnings[0].args[0] == "sandbox environment variable"
    assert warnings[0].args[2] == "sandbox config"
    assert warnings[0].args[3] == "sbx-1"
    # the plaintext (8-char substrings) never appears
    for i in range(len(pw_dummy) - 7):
        assert pw_dummy[i : i + 8] not in caplog.text


# ---------------------------------------------------------------------------
# 3. the budget path: logs "incomplete" and returns
# ---------------------------------------------------------------------------


def test_time_budget_logs_incomplete_and_stops(monkeypatch, caplog):
    import logging

    secret = "sk-vllm-" + "a" * 57
    rows = [FakeRow(f"agent-env-{i}", f"K{i}", value="clean-" + str(i)) for i in range(500)]
    rows.append(FakeRow("agent-env-late", "LATE", value="carries " + secret))
    pages = _make_pages(rows, 200)
    _sandbox, _agent = _install_fake(([], pages), monkeypatch)
    monkeypatch.setattr(sc, "get_sensitive_env_values", lambda: set(SENSITIVE))
    monkeypatch.setattr(app_settings, "secret_scan_budget_seconds", 0.0001)

    with caplog.at_level(logging.DEBUG, logger=sc.logger.name):
        asyncio.run(run_scan())

    incompletes = [r for r in caplog.records if "Stored-secret scan incomplete" in r.message]
    assert len(incompletes) == 1
    assert "time budget" in incompletes[0].message
    # the late row was never reached
    assert all(r.message == "" or "LATE" not in r.message for r in caplog.records)
    # no scan-complete summary
    assert not [r for r in caplog.records if "Stored-secret scan complete" in r.message]


# ---------------------------------------------------------------------------
# 4. the leak check is concrete: no 8-char substring in ANY record (dedicated)
# ---------------------------------------------------------------------------


def test_no_substring_of_any_secret_in_any_log_record(monkeypatch, caplog):
    import logging

    vllm_dummy = "sk-vllm-" + "a" * 57
    rows_agent = [
        FakeRow("agent-env-1", "VL_KEY", value="x" + vllm_dummy + "y"),
        FakeRow("agent-env-2", "OK", value="harmless"),
    ]
    _sandbox, _agent = _install_fake(([], _make_pages(rows_agent, 200)), monkeypatch)
    monkeypatch.setattr(sc, "get_sensitive_env_values", lambda: set(SENSITIVE))
    monkeypatch.setattr(app_settings, "secret_scan_budget_seconds", 30.0)

    with caplog.at_level(logging.DEBUG, logger=sc.logger.name):
        asyncio.run(run_scan())

    for i in range(len(vllm_dummy) - 7):
        assert vllm_dummy[i : i + 8] not in caplog.text


# ---------------------------------------------------------------------------
# 5. paging: rows spanning multiple pages are ALL checked, cursor moves forward
# ---------------------------------------------------------------------------


def test_paging_checks_every_row_and_advances_the_cursor(monkeypatch, caplog):
    import logging

    secret = "sk-vllm-" + "a" * 57
    rows = [FakeRow(f"agent-env-{i:03d}", f"K{i:03d}", value="plain") for i in range(250)]
    rows.append(FakeRow("agent-env-flag", "FLAGGED", value="has " + secret))
    pages = _make_pages(rows, 200)
    _sandbox, _agent = _install_fake(([], pages), monkeypatch)
    monkeypatch.setattr(sc, "get_sensitive_env_values", lambda: set(SENSITIVE))
    monkeypatch.setattr(app_settings, "secret_scan_budget_seconds", 60.0)

    with caplog.at_level(logging.DEBUG, logger=sc.logger.name):
        asyncio.run(run_scan())

    # the flag fired from the LAST page (row 250 of 251) — proves all pages read
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "carries a server secret" in r.message]
    assert len(warnings) == 1
    assert warnings[0].args[1] == "FLAGGED"
    # summary says 251 checked
    summaries = [r for r in caplog.records if "Stored-secret scan complete" in r.message and r.levelno == logging.WARNING]
    assert summaries[0].args[1] == 251


# ---------------------------------------------------------------------------
# 6. the hook point: scheduled as create_task next to the endpoint-report call
# ---------------------------------------------------------------------------


def test_scan_is_scheduled_next_to_k6_not_inside_statement_timeout():
    """The wiring must live AFTER the statement_timeout try/except (Postgres-only,
    raises on SQLite) and use asyncio.create_task next to the endpoint-report call."""
    source = open("letta/server/rest_api/app.py").read()
    k6_pos = source.find("await report_unconfigured_endpoints()")
    ready_pos = source.find('set_readiness_state(reason="ready", source="lifespan_startup_complete")')
    timeout_pos = source.find('text("SHOW statement_timeout")')
    sched_pos = source.find("scan_stored_values_for_secrets(), name=")
    create_pos = source.find("asyncio.create_task(\n            scan_stored_values_for_secrets()")
    assert k6_pos > 0 and ready_pos > 0 and timeout_pos > 0 and sched_pos > 0
    # after startup, before ready
    assert k6_pos < sched_pos < ready_pos
    # NOT inside the statement_timeout try block (which ends long before )
    assert sched_pos > timeout_pos
    # scheduled with create_task, not awaited
    assert create_pos > 0
    assert "await scan_stored_values_for_secrets()" not in source
    # strong reference + shutdown cancel
    assert "_stored_secret_scan_task" in source
    cancel_pos = source.find("_stored_secret_scan_task.cancel()")
    yield_pos = source.find("\n    yield\n")
    assert yield_pos < cancel_pos


# ---------------------------------------------------------------------------
# 7. undecryptable rows: counted, never logged
# ---------------------------------------------------------------------------


def test_undecryptable_row_is_counted_and_never_logged(monkeypatch, caplog):
    import logging

    from letta.helpers.crypto_utils import ENCRYPTION_MARKER

    rows_agent = [
        # a MARKED ciphertext that cannot decrypt (no key configured) makes
        # get_plaintext_async RAISE — the scan's undecryptable path
        FakeRow("agent-env-bad", "BAD_ENC", value_enc=ENCRYPTION_MARKER + "corrupted-or-wrong-key"),
        FakeRow("agent-env-good", "GOOD", value="harmless"),
    ]
    _sandbox, _agent = _install_fake(([], _make_pages(rows_agent, 200)), monkeypatch)
    monkeypatch.setattr(sc, "get_sensitive_env_values", lambda: set(SENSITIVE))
    monkeypatch.setattr(app_settings, "secret_scan_budget_seconds", 30.0)

    with caplog.at_level(logging.DEBUG, logger=sc.logger.name):
        asyncio.run(run_scan())

    # counted in the summary (undecryptable = 1), and the row's name/ciphertext
    # appears nowhere
    summaries = [r for r in caplog.records if "Stored-secret scan complete" in r.message]
    assert len(summaries) == 1
    assert summaries[0].args[2] == 1
    assert "BAD_ENC" not in caplog.text
    assert "corrupted-or-wrong-key" not in caplog.text


# ---------------------------------------------------------------------------
# 8. empty sensitive set: debug + return without reading the DB
# ---------------------------------------------------------------------------


def test_empty_sensitive_set_still_scans_for_app_tokens(monkeypatch, caplog):
    import logging

    # Application tokens are matched by SHAPE (the marker anywhere
    # in the value), not against configured secrets — the scan runs even
    # when no server secret is configured, and flags a stored token value
    # naming the owner and the key, never the value.
    token_value = "tok-" + "llapp_" + "9f2c41d7ab"
    rows_agent = [FakeRow("agent-env-9", "APP_TOKEN", value=token_value)]
    _sandbox, _agent = _install_fake(([], _make_pages(rows_agent, 200)), monkeypatch)
    monkeypatch.setattr(sc, "get_sensitive_env_values", lambda: set())
    monkeypatch.setattr(app_settings, "secret_scan_budget_seconds", 30.0)

    with caplog.at_level(logging.DEBUG, logger=sc.logger.name):
        asyncio.run(run_scan())

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "application token" in r.message]
    assert len(warnings) == 1, caplog.text
    assert "APP_TOKEN" in caplog.text
    assert token_value not in caplog.text


# ---------------------------------------------------------------------------
# 9. budget <= 0 disables the scan with one info line
# ---------------------------------------------------------------------------


def test_nonpositive_budget_disables_the_scan(monkeypatch, caplog):
    import logging

    _sandbox, _agent = _install_fake(([], []), monkeypatch)
    monkeypatch.setattr(sc, "get_sensitive_env_values", lambda: set(SENSITIVE))
    monkeypatch.setattr(app_settings, "secret_scan_budget_seconds", 0.0)

    with caplog.at_level(logging.DEBUG, logger=sc.logger.name):
        asyncio.run(run_scan())

    assert any("Stored-secret scan disabled" in r.message for r in caplog.records)
    assert not [r for r in caplog.records if "Stored-secret scan complete" in r.message]


# ---------------------------------------------------------------------------
# 10. REAL DATABASE (async SQLite): the dedicated query's keyset cursor,
# soft-delete filter, and no SECURITY warnings — the fakes can't see these.
# ---------------------------------------------------------------------------


def test_real_database_paging_soft_delete_and_no_security_warnings(monkeypatch, caplog):
    """Real async SQLite in memory with just the two env-var tables:
    450 rows across three pages (some sharing created_at), one flagged row on
    the LAST page, one soft-deleted flagged row that must NOT be reported, one
    encrypted flagged row — and no log record containing the list_async
    SECURITY line (the whole reason for the dedicated query)."""
    import logging
    import uuid
    from datetime import datetime, timedelta

    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    _test_key = "w1-real-db-test-key-" + "k" * 16

    from letta.helpers.crypto_utils import CryptoUtils
    from letta.security import server_credentials as sc_mod
    from letta.settings import settings as _app_settings

    monkeypatch.setattr(_app_settings, "encryption_key", _test_key, raising=False)

    vllm_dummy = "sk-vllm-" + "a" * 57
    pw_dummy = "server-password-" + "b" * 20

    engine = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
    )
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

    import letta.server.db as db_mod

    monkeypatch.setattr(db_mod, "db_registry", _Registry(), raising=False)

    async def init_and_seed():
        async with engine.begin() as conn:
            for table, owner_col in (
                ("sandbox_environment_variables", "sandbox_config_id"),
                ("agent_environment_variables", "agent_id"),
            ):
                await conn.execute(
                    text(
                        f"CREATE TABLE {table} ("
                        "id TEXT PRIMARY KEY, key TEXT, value TEXT, value_enc TEXT, "
                        f"{owner_col} TEXT, organization_id TEXT, "
                        "created_at TIMESTAMP, is_deleted BOOLEAN DEFAULT FALSE)"
                    )
                )
                base = datetime(2026, 12, 4, 12, 0, 0)
                # 450 rows across 3 pages of 200; every 3rd row shares the
                # previous row's created_at (tie handling), flagged rows on
                # pages 1 and 3.
                for i in range(450):
                    created = base + timedelta(seconds=i - (i % 3))  # ties on i%3!=0
                    key = f"K{i:03d}"
                    value = None
                    value_enc = None
                    if i == 449:  # last row = last page: the flagged one
                        key = "FLAGGED_LAST"
                        value = "carries " + vllm_dummy
                    elif i == 100:
                        key = "ENCRYPTED_FLAG"
                        value_enc = CryptoUtils.encrypt(pw_dummy, _test_key)
                    deleted = "1" if i == 200 else "0"  # soft-deleted flagged row
                    key = "SOFT_DELETED" if i == 200 else key
                    value = "carries " + pw_dummy if i == 200 else value
                    await conn.execute(
                        text(
                            f"INSERT INTO {table} (id, key, value, value_enc, {owner_col}, "
                            "organization_id, created_at, is_deleted) "
                            "VALUES (:id, :key, :value, :value_enc, :owner, :org, :created, :deleted)"
                        ),
                        {
                            "id": f"{table[:4]}-{i:03d}-{uuid.uuid4().hex[:6]}",
                            "key": key,
                            "value": value,
                            "value_enc": value_enc,
                            "owner": "owner-1",
                            "org": "org-1",
                            "created": created,
                            "deleted": deleted,
                        },
                    )

    asyncio.run(init_and_seed())

    monkeypatch.setattr(sc_mod, "get_sensitive_env_values", lambda: set(SENSITIVE))
    monkeypatch.setattr(app_settings, "secret_scan_budget_seconds", 60.0)

    with caplog.at_level(logging.DEBUG, logger=sc_mod.logger.name):
        seen_ids = asyncio.run(run_scan())

    # No SECURITY line anywhere: the dedicated query never goes through list_async.
    assert "SECURITY: Listing" not in caplog.text

    # The soft-deleted row is NOT reported; the last-page row and the
    # encrypted row ARE.
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "carries a server secret" in r.message]
    warned_keys = {w.args[1] for w in warnings}
    assert "FLAGGED_LAST" in warned_keys
    assert "ENCRYPTED_FLAG" in warned_keys
    assert "SOFT_DELETED" not in warned_keys
    # two live flagged rows per table × 2 tables = 4 warnings
    assert len(warnings) == 4

    # every live row was checked: 450 per table minus 1 soft-deleted per table
    summaries = [r for r in caplog.records if "Stored-secret scan complete" in r.message and r.levelno == logging.WARNING]
    assert len(summaries) == 1
    expected_checked = sum(
        1
        for table, _ in (("sandbox_environment_variables", None), ("agent_environment_variables", None))
    ) * 0  # placeholder replaced below by a direct recount
    async def _recount():
        async with engine.connect() as conn:
            total = 0
            for table in ("sandbox_environment_variables", "agent_environment_variables"):
                result = await conn.execute(text(f"SELECT COUNT(*) FROM {table} WHERE is_deleted = 0"))
                total += result.scalar()
            return total
    expected_checked = asyncio.run(_recount())
    # 'checked' excludes undecryptable rows (they are counted separately) and
    # soft-deleted rows (filtered in the query).
    undecryptable = summaries[0].args[2]

    assert summaries[0].args[1] + undecryptable == expected_checked

    # every live row was seen EXACTLY ONCE (no row skipped by the cursor, no
    # row visited twice): the returned ids match the live ids exactly.
    async def _live_ids():
        async with engine.connect() as conn:
            ids = []
            for table in ("sandbox_environment_variables", "agent_environment_variables"):
                result = await conn.execute(text(f"SELECT id FROM {table} WHERE is_deleted = 0"))
                ids.extend(r[0] for r in result.all())
            return ids
    live_ids = asyncio.run(_live_ids())
    assert sorted(seen_ids) == sorted(live_ids)
    assert len(seen_ids) == len(set(seen_ids))

    # no secret material in the log (8-char substrings)
    for secret in (vllm_dummy, pw_dummy):
        for i in range(len(secret) - 7):
            assert secret[i : i + 8] not in caplog.text


# ---------------------------------------------------------------------------
# 11. a failed page fetch must NOT end in "complete" — it is incomplete
# ---------------------------------------------------------------------------


def test_failed_page_fetch_logs_incomplete_and_never_complete(monkeypatch, caplog):
    """One page fetch raising (e.g. the DB connection drops mid-scan) must end
    the source with the INCOMPLETE line carrying the page-fetch reason — the
    same shared format as the budget cause — and the scan must never log a
    'complete' summary for data it only partially read."""
    import logging

    secret = "sk-vllm-" + "a" * 57
    rows_ok = [FakeRow(f"agent-env-{i}", f"K{i}", value="clean-" + str(i)) for i in range(200)]
    _sandbox, _agent = _install_fake(([], _make_pages(rows_ok, 200)), monkeypatch)
    monkeypatch.setattr(sc, "get_sensitive_env_values", lambda: set(SENSITIVE))
    monkeypatch.setattr(app_settings, "secret_scan_budget_seconds", 30.0)

    # the SECOND page fetch raises (connection dropped): first call serves a
    # full page, second call blows up
    original_execute = _agent.execute
    calls = {"n": 0}

    async def flaky_execute(stmt):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ConnectionError("db connection dropped mid-scan")
        return await original_execute(stmt)

    _agent.execute = flaky_execute

    # called DIRECTLY with no arguments: this test must run unchanged against
    # the previous implementation too (run_scan's seen_ids hook doesn't exist
    # there, and a TypeError there would fail the test for the wrong reason)
    with caplog.at_level(logging.DEBUG, logger=sc.logger.name):
        asyncio.run(sc.scan_stored_values_for_secrets())

    incompletes = [r for r in caplog.records if "Stored-secret scan incomplete" in r.message]
    assert len(incompletes) == 1, caplog.text
    assert "page fetch failed" in incompletes[0].getMessage()
    assert "ConnectionError" in incompletes[0].getMessage()
    # no "complete" summary: the scan did NOT read everything
    completes = [r for r in caplog.records if "Stored-secret scan complete" in r.message]
    assert not completes, caplog.text
    # no secret material in the log (8-char substrings)
    for i in range(len(secret) - 7):
        assert secret[i : i + 8] not in caplog.text
