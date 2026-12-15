"""The DS-1 migration must clear a legacy plaintext column only when
its `*_enc` value VERIFIES (decrypts under the configured key). An
`*_enc` value that no longer decrypts (key changed, corruption) means
the legacy copy is the secret's only readable form — clearing it
destroys the secret. No key configured → clear nothing.

The tests run upgrade() the way alembic does: a real SQLAlchemy engine
and MigrationContext, so op.get_bind() is a real Connection and the
migration's SQLAlchemy calls are exercised for real."""

import importlib.util
import pathlib

import pytest
from sqlalchemy import create_engine

from letta.helpers.crypto_utils import CryptoUtils

ROOT = pathlib.Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "alembic/versions/e7d1a3b5c9f2_clear_legacy_plaintext_secrets.py"

KEY = "g" * 32


def _make_all_tables(conn):
    """Bare versions of every table the migration touches, with ALL the
    legacy+enc columns (a table appears once per legacy column in the
    migration's inventory, so group them)."""
    import importlib.util as _ilu

    spec = _ilu.spec_from_file_location("ds1_migration_g_tables", MIGRATION)
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cols_by_table = {}
    for table, legacy, enc, pk, cleared in mod._LEGACY:
        cols_by_table.setdefault(table, (pk, []))[1].append((legacy, enc, cleared))
    with conn.begin():
        for table, (pk, cols) in cols_by_table.items():
            extra = ", name TEXT" if table == "mcp_server" else ""
            col_defs = ", ".join(
                f"{legacy} TEXT" + (" NOT NULL DEFAULT ''" if cleared != "NULL" else "") + f", {enc} TEXT"
                for legacy, enc, cleared in cols
            )
            conn.exec_driver_sql(
                f"CREATE TABLE IF NOT EXISTS {table} ({pk} TEXT PRIMARY KEY{extra}, {col_defs})"
            )


def _load_migration():
    spec = importlib.util.spec_from_file_location("ds1_migration_g", MIGRATION)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_migration(engine):
    """Run upgrade() the way alembic does: a real MigrationContext and
    Operations context over the engine's connection, so `op` is the
    real proxy and op.get_bind() a real SQLAlchemy Connection. The
    harness commits after upgrade() — that is the alembic environment's
    job in a real run (env.py), not the migration's."""
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    with engine.connect() as conn:
        ctx = MigrationContext.configure(conn)
        with Operations.context(ctx):
            _load_migration().upgrade()
        conn.commit()


@pytest.fixture()
def engine(monkeypatch):
    from letta.settings import settings as _s

    monkeypatch.setattr(_s, "encryption_key", KEY)
    eng = create_engine("sqlite://")
    _make_all_tables(eng.connect())
    good_enc = CryptoUtils.encrypt("real-secret")
    rows = [
        ("g-good", "good", "plain-canary-1", good_enc),
        ("g-bad", "bad", "plain-canary-2", "enc:v1: garbage-not-decryptable"),
        ("g-empty", "empty", "plain-canary-3", None),
    ]
    with eng.connect() as conn:
        for id_, name, token, enc in rows:
            with conn.begin():
                conn.exec_driver_sql(
                    "INSERT INTO mcp_server (id, name, token, token_enc) VALUES (?, ?, ?, ?)",
                    (id_, name, token, enc),
                )
    return eng


def _token(engine, id_):
    with engine.connect() as conn:
        row = conn.exec_driver_sql(
            "SELECT token, token_enc FROM mcp_server WHERE id = ?", (id_,)
        ).fetchone()
    return row


def test_good_enc_clears_the_legacy_copy(engine):
    _run_migration(engine)
    token, enc = _token(engine, "g-good")
    assert token is None, "the legacy copy must be cleared when the enc value verifies"
    assert enc is not None


def test_unverifiable_enc_keeps_the_legacy_copy(engine):
    """`*_enc` holds garbage that cannot decrypt under the key: the
    legacy plaintext is the secret's only readable form — kept."""
    _run_migration(engine)
    token, enc = _token(engine, "g-bad")
    assert token == "plain-canary-2", "the legacy copy must survive an unverifiable enc value"
    assert enc == "enc:v1: garbage-not-decryptable"


def test_no_enc_value_is_untouched(engine):
    _run_migration(engine)
    token, enc = _token(engine, "g-empty")
    assert token == "plain-canary-3", "no enc value: left for reencrypt"
    assert enc is None


def test_no_key_configured_clears_nothing(monkeypatch):
    from letta.settings import settings as _s

    monkeypatch.setattr(_s, "encryption_key", None)
    engine = create_engine("sqlite://")
    _make_all_tables(engine.connect())
    with engine.connect() as conn:
        with conn.begin():
            conn.exec_driver_sql(
                "INSERT INTO mcp_server (id, name, token, token_enc) VALUES "
                "('g-x', 'x', 'plain-x', 'enc:v1: garbage')"
            )
    _run_migration(engine)
    token, enc = _token(engine, "g-x")
    assert token == "plain-x", "with no key nothing can be verified, nothing cleared"
    assert enc == "enc:v1: garbage"
