"""K: JSON null vs SQL NULL in the legacy-plaintext paths.

One shared SQL predicate decides "legacy plaintext present" for the
scan, the counts and the startup report; a JSON `null` legacy value is
NOT plaintext. Apply clears JSON-null residue without moving it
(nothing encrypted, `*_enc` untouched). Postgres note: on a JSON-typed
column the driver may decode a JSON null to Python None — the shared
predicate and legacy_action's belt-and-braces keep all three paths
consistent there too. Postgres itself was NOT run."""

import asyncio
import os
import sqlite3
import tempfile
import unittest.mock

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from letta.cli import secrets_cli
from letta.helpers.crypto_utils import CryptoUtils
from letta.settings import settings

KEY = "k" * 32

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _make_all_tables(conn):
    cols_by_table = {}
    for table, legacy, enc, kind in secrets_cli.LEGACY_COLUMNS:
        cols_by_table.setdefault(table, []).append((legacy, enc, kind))
    for table, cols in cols_by_table.items():
        extra = ", name TEXT" if table == "mcp_server" else ""
        defs = ", ".join(
            f"{legacy} TEXT" + (" NOT NULL DEFAULT ''" if kind == "notnull_text" else "") + f", {enc} TEXT"
            for legacy, enc, kind in cols
        )
        conn.execute(f"CREATE TABLE {table} (id TEXT PRIMARY KEY{extra}, {defs})")


@pytest.fixture()
def db(monkeypatch):
    monkeypatch.setattr(settings, "encryption_key", KEY)
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    conn = sqlite3.connect(tmp.name)
    _make_all_tables(conn)
    conn.commit()
    conn.close()
    yield tmp.name
    os.unlink(tmp.name)


@pytest.fixture()
def registry(db):
    engine = create_async_engine(f"sqlite+aiosqlite:///{db}")

    class _FakeRegistry:
        def __init__(self, eng):
            self._sm = async_sessionmaker(eng, expire_on_commit=False)

        def async_session(self):
            return self._sm()

    with unittest.mock.patch.object(secrets_cli, "db_registry", _FakeRegistry(engine)):
        yield engine
    asyncio.run(engine.dispose())


def _run_apply():
    skipped = []
    changed = asyncio.run(secrets_cli._apply_legacy(skipped))
    return changed, skipped


def _legacy_counts():
    return asyncio.run(secrets_cli._legacy_counts())


def _dry_run():
    return asyncio.run(secrets_cli._dry_run())


def _row(db, id_):
    conn = sqlite3.connect(db)
    row = conn.execute(
        "SELECT custom_headers, custom_headers_enc FROM mcp_server WHERE id = ?", (id_,)
    ).fetchone()
    conn.close()
    return row


def test_json_null_rows_are_not_counted_and_apply_clears_without_moving(db, registry, monkeypatch):

    monkeypatch.setattr(settings, "encryption_key", KEY)
    conn = sqlite3.connect(db)
    enc = CryptoUtils.encrypt('{"h": "v"}')
    # JSON-null legacy + enc set; JSON-null legacy + no enc
    conn.execute(
        "INSERT INTO mcp_server (id, custom_headers, custom_headers_enc) VALUES ('k-enc', 'null', ?)", (enc,)
    )
    conn.execute("INSERT INTO mcp_server (id, custom_headers, custom_headers_enc) VALUES ('k-noenc', 'null', NULL)")
    conn.commit()
    conn.close()

    counts = _legacy_counts()
    assert counts == {"clear": 0, "move": 0, "kept": 0}, "JSON null is not legacy plaintext: nothing counted"

    dry = _dry_run()
    assert dry["legacy"] == {"clear": 0, "move": 0, "kept": 0}, "no report warning for JSON-null rows"

    changed, _skipped = _run_apply()
    assert changed is True, "apply still runs (the residue clear)"
    legacy_after, enc_after = _row(db, "k-enc")
    assert legacy_after is None, "JSON-null residue cleared to SQL NULL"
    assert enc_after == enc, "*_enc untouched by the residue clear"
    legacy_after, enc_after = _row(db, "k-noenc")
    assert legacy_after is None
    assert enc_after is None, "the no-enc JSON-null row was NOT moved (nothing encrypted)"


def test_a_real_json_headers_row_is_still_moved(db, registry):
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO mcp_server (id, custom_headers, custom_headers_enc) VALUES ('k-real', ?, NULL)",
        ('{"h": "v"}',),
    )
    conn.commit()
    conn.close()

    counts = _legacy_counts()
    assert counts == {"clear": 0, "move": 1, "kept": 0}, "a real headers row is still counted as a move"

    changed, _moved_skipped = _run_apply()
    assert changed is True
    legacy_after, enc_after = _row(db, "k-real")
    assert legacy_after is None, "moved: the legacy copy cleared"
    assert enc_after is not None and enc_after.startswith("enc:v1:")
    assert CryptoUtils.decrypt(enc_after) == '{"h": "v"}'


def test_a_ds1_cleared_row_is_still_untouched(db, registry):
    conn = sqlite3.connect(db)
    enc = CryptoUtils.encrypt('{"h": "v"}')
    conn.execute(
        "INSERT INTO mcp_server (id, custom_headers, custom_headers_enc) VALUES ('k-cleared', NULL, ?)", (enc,)
    )
    conn.commit()
    conn.close()

    counts = _legacy_counts()
    assert counts == {"clear": 0, "move": 0, "kept": 0}, "a cleared row is not legacy plaintext"

    _changed, _cleared_skipped = _run_apply()
    legacy_after, enc_after = _row(db, "k-cleared")
    assert legacy_after is None, "the migration-cleared row stays cleared"
    assert enc_after == enc, "its enc value untouched"
