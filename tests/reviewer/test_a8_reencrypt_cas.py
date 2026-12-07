"""v0.16.43 A-8: `letta secrets reencrypt --apply` is safe against a live server (reviewer-authored).

The README runs it with `docker exec` into the running container. The work list (each row's value) was built
first and rewritten later with `UPDATE ... WHERE id = :id`, so a key rotated through the API in between was
overwritten with the stale value, which encrypted and round-tripped fine, so nothing was flagged. And each table
was one transaction doing a PBKDF2 encrypt per row while holding its locks.

Now every UPDATE is a compare-and-swap on the value the scan read; a row changed meanwhile is left as the API
wrote it and reported for a re-run. Rows are rewritten in batches. The legacy-column pass (DS-1) does the same.

The database here is a small in-memory fake that understands exactly the statements the command issues, so the
test needs no driver; a hook in it changes a row between the scan and the rewrite, as a concurrent API write.
"""

import asyncio
import re

import pytest

KEY = "a8-test-key-not-a-secret-0123456789abcdef"


class _Result:
    def __init__(self, rows=None, rowcount=0):
        self._rows = rows or []
        self.rowcount = rowcount

    def all(self):
        return list(self._rows)

    def one(self):
        assert len(self._rows) == 1
        return self._rows[0]

    def scalar_one_or_none(self):
        return self._rows[0][0] if self._rows else None


class _Begin:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class _FakeDB:
    """tables: {table: {row_id: {col: value}}}. before_update(table, row_id) runs before each UPDATE."""

    def __init__(self, tables):
        self.tables = tables
        self.before_update = None
        self.transactions = 0

    def registry(self):
        db = self

        class _Session:
            def begin(self):
                db.transactions += 1
                return _Begin()

            async def execute(self, sql, params=None):
                return db.execute(str(sql), params or {})

            async def commit(self):
                pass

        class _Ctx:
            async def __aenter__(self):
                return _Session()

            async def __aexit__(self, *a):
                return False

        class _Reg:
            @staticmethod
            def async_session():
                return _Ctx()

        return _Reg

    def execute(self, sql, p):
        # K: the shared predicate — json columns also exclude the JSON-null text
        m = re.fullmatch(
            r"SELECT id, (\w+)(?:, (\w+))? FROM (\w+) WHERE (\w+) IS NOT NULL(?: AND CAST\((\w+) AS TEXT\) <> 'null')?",
            sql,
        )
        if m:
            col_a, col_b, table, cond, json_col = m.groups()
            rows = [
                (rid, r[col_a]) + ((r[col_b],) if col_b else ())
                for rid, r in self.tables[table].items()
                if r.get(cond) is not None and not (json_col and str(r.get(json_col)) == "null")
            ]
            return _Result(rows)
        m = re.fullmatch(r"SELECT id, (\w+)(?:, (\w+))? FROM (\w+) WHERE (\w+) IS NOT NULL", sql)
        if m:
            c1, c2, table, cond = m.groups()
            rows = [(rid, r[c1]) + ((r[c2],) if c2 else ()) for rid, r in self.tables[table].items() if r.get(cond) is not None]
            return _Result(rows)
        # K: the JSON-null residue clear (nothing encrypted, enc untouched)
        m = re.fullmatch(r"UPDATE (\w+) SET (\w+) = NULL WHERE (\w+) IS NOT NULL AND CAST\((\w+) AS TEXT\) = 'null'", sql)
        if m:
            table, col, cond, json_col = m.groups()
            n = 0
            for rid, r in self.tables[table].items():
                if r.get(cond) is not None and str(r.get(json_col)) == "null":
                    r[col] = None
                    n += 1
            return _Result(rowcount=n)
        m = re.fullmatch(r"SELECT (\w+)(?:, (\w+))? FROM (\w+) WHERE id = :id", sql)
        if m:
            c1, c2, table = m.groups()
            r = self.tables[table][p["id"]]
            return _Result([(r[c1],) + ((r[c2],) if c2 else ())])
        m = re.fullmatch(r"SELECT COUNT\(\*\) FROM (\w+) WHERE .*", sql)
        if m:
            return _Result([(0,)])
        m = re.fullmatch(r"UPDATE (\w+) SET (.+?) WHERE id = :id(.*)", sql)
        assert m, sql
        table, sets, conds = m.groups()
        if self.before_update:
            self.before_update(table, p["id"])
        r = self.tables[table][p["id"]]
        for cond in [c.strip() for c in conds.split(" AND ") if c.strip()]:
            if (c := re.fullmatch(r"(\w+) = :old", cond)) and r[c.group(1)] != p["old"]:
                return _Result(rowcount=0)
            if (c := re.fullmatch(r"(\w+) IS NULL", cond)) and r[c.group(1)] is not None:
                return _Result(rowcount=0)
            if (c := re.fullmatch(r"(\w+) IS NOT NULL", cond)) and r[c.group(1)] is None:
                return _Result(rowcount=0)
        for assign in sets.split(", "):
            col, param = assign.split(" = :")
            r[col] = p[param]
        return _Result(rowcount=1)


def _tables():
    empty = lambda **kw: {  # noqa: E731
        "agent_environment_variables": {},
        "sandbox_environment_variables": {},
        "providers": {},
        "mcp_server": {},
        "mcp_oauth": {},
    } | kw
    return empty(
        providers={
            "p-1": {"api_key_enc": "old-plain-key-1", "access_key_enc": None, "api_key": None, "access_key": None},
            "p-2": {"api_key_enc": "old-plain-key-2", "access_key_enc": None, "api_key": None, "access_key": None},
        },
        mcp_server={"m-1": {"token_enc": None, "custom_headers_enc": None, "token": "legacy-token", "custom_headers": None}},
    )


@pytest.fixture
def cli(monkeypatch):
    import sqlalchemy

    import letta.cli.secrets_cli as secrets_cli
    from letta.settings import settings

    monkeypatch.setattr(settings, "encryption_key", KEY)
    monkeypatch.setattr(sqlalchemy, "text", lambda s: s, raising=False)
    return secrets_cli


def test_a_row_rotated_during_apply_keeps_the_new_value(cli, monkeypatch):
    from letta.helpers.crypto_utils import CryptoUtils

    db = _FakeDB(_tables())
    monkeypatch.setattr(cli, "db_registry", db.registry())

    def rotate(table, row_id):  # the API rotates p-1's key after the scan, before the rewrite
        if (table, row_id) == ("providers", "p-1") and db.tables["providers"]["p-1"]["api_key_enc"] == "old-plain-key-1":
            db.tables["providers"]["p-1"]["api_key_enc"] = CryptoUtils.encrypt("rotated-key")

    db.before_update = rotate
    skipped = []
    asyncio.run(cli._apply(treat_ambiguous=False, skipped=skipped))
    p1 = db.tables["providers"]["p-1"]["api_key_enc"]
    assert CryptoUtils.decrypt(p1) == "rotated-key", "the stale pre-rotation value overwrote the API's"
    assert "providers.api_key_enc id=p-1" in skipped
    assert CryptoUtils.decrypt(db.tables["providers"]["p-2"]["api_key_enc"]) == "old-plain-key-2"  # the rest is done


def test_a_legacy_row_changed_during_apply_is_left_alone(cli, monkeypatch):
    from letta.helpers.crypto_utils import CryptoUtils

    db = _FakeDB(_tables())
    monkeypatch.setattr(cli, "db_registry", db.registry())

    def api_write(table, row_id):  # the API stores a new token (DS-1 write path: *_enc set, legacy cleared)
        if (table, row_id) == ("mcp_server", "m-1") and db.tables["mcp_server"]["m-1"]["token"] == "legacy-token":
            db.tables["mcp_server"]["m-1"].update(token_enc=CryptoUtils.encrypt("api-token"), token=None)

    db.before_update = api_write
    skipped = []
    asyncio.run(cli._apply(treat_ambiguous=False, skipped=skipped))
    assert CryptoUtils.decrypt(db.tables["mcp_server"]["m-1"]["token_enc"]) == "api-token"
    assert "mcp_server.token id=m-1" in skipped


def test_without_concurrent_writes_everything_is_rewritten(cli, monkeypatch):
    from letta.helpers.crypto_utils import CryptoUtils

    db = _FakeDB(_tables())
    monkeypatch.setattr(cli, "db_registry", db.registry())
    skipped = []
    assert asyncio.run(cli._apply(treat_ambiguous=False, skipped=skipped)) is True
    assert skipped == []
    assert CryptoUtils.decrypt(db.tables["providers"]["p-1"]["api_key_enc"]) == "old-plain-key-1"
    m1 = db.tables["mcp_server"]["m-1"]
    assert m1["token"] is None and CryptoUtils.decrypt(m1["token_enc"]) == "legacy-token"
    assert asyncio.run(cli._apply(treat_ambiguous=False, skipped=[])) is False  # idempotent


def test_rows_are_rewritten_in_batches(cli, monkeypatch):
    tables = _tables()
    tables["providers"] = {
        f"p-{i}": {"api_key_enc": f"plain-{i}", "access_key_enc": None, "api_key": None, "access_key": None} for i in range(7)
    }
    db = _FakeDB(tables)
    monkeypatch.setattr(cli, "db_registry", db.registry())
    monkeypatch.setattr(cli, "APPLY_BATCH", 3)
    asyncio.run(cli._apply(treat_ambiguous=False, skipped=[]))
    assert db.transactions == 3 + 1  # 7 provider rows in batches of 3, then one batch for the legacy row


def test_the_command_reports_skipped_rows():
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[2] / "letta/cli/secrets_cli.py").read_text()
    assert "changed while this ran, left as it is" in src
    assert "_apply(treat_ambiguous=treat_ambiguous, skipped=skipped)" in src
