"""Add the provider trace retention's index on created_at.

The provider-trace retention filters on created_at. The column already
exists (it comes from the base ORM: letta/orm/base.py, a
server_default=func.now() column) — what was missing was the INDEX, so
every retention run scanned the whole table.

The index is created CONCURRENTLY on Postgres: the retention runs on a
schedule against a table that can be large, and a plain CREATE INDEX
takes a write lock for the duration.

It also creates the retention's LOCK ROW table: SQLite has no
advisory locks, so the cross-worker guard is a row with a unique id
(the INSERT is the lock) and an expiry.

The rows written before the upgrade keep their own timestamps; the
retention deletes them when they age past the window (the consumer
notice says the first purge removes what was already stored).
"""

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

revision: str = "c8d9e0f1a2b3"
down_revision: Union[str, None] = "b4e5f6a7c8d9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _is_postgres() -> bool:
    try:
        return op.get_bind().dialect.name == "postgresql"
    except Exception:
        return False


def _concurrently(statement, parameters: dict | None = None) -> None:
    """Run a CONCURRENTLY statement outside any transaction block.

    `op.get_context().autocommit_block()` is the documented way, but it
    only sets SQLAlchemy's AUTOCOMMIT isolation level; with the pg8000
    driver the DBAPI is still inside a transaction, and the server
    refuses the statement ("CREATE INDEX CONCURRENTLY cannot run inside
    a transaction block").

    So the statement goes out on a NEW connection taken from the
    migration's OWN engine, with AUTOCOMMIT set on that connection. The
    engine's URL and connect arguments are the ones every other
    migration uses — the query string (`sslmode=`) and a Unix-socket
    host included — and env.py's NullPool makes it a fresh connection.
    """
    from sqlalchemy import text as sa_text

    engine = op.get_bind().engine
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        if parameters:
            conn.execute(sa_text(statement), parameters)
        else:
            conn.execute(sa_text(statement))


def _drop_invalid_index(index_name: str) -> None:
    """Drop an index left INVALID by an interrupted concurrent build.

    A `CREATE INDEX CONCURRENTLY` that fails partway leaves an INVALID
    index behind. `IF NOT EXISTS` would then skip it on every later
    run, and the retention would scan the whole table forever. So an
    invalid index of this name is dropped (CONCURRENTLY) before the
    create.
    """
    from sqlalchemy import text as sa_text

    engine = op.get_bind().engine
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        invalid = conn.execute(
            sa_text(
                "SELECT count(*) FROM pg_class c JOIN pg_index i ON i.indexrelid = c.oid "
                "WHERE c.relname = :index_name AND NOT i.indisvalid"
            ),
            {"index_name": index_name},
        ).scalar()
        if invalid:
            conn.execute(sa_text(f'DROP INDEX CONCURRENTLY IF EXISTS "{index_name}"'))



def upgrade() -> None:
    # provider_traces.created_at ALREADY EXISTS (it comes from the base
    # ORM: letta/orm/base.py, a server_default=func.now() column). The
    # missing piece was the INDEX — without it every retention run scans
    # the whole table.

    # the retention's SQLite lock row: the cross-worker guard (a unique
    # id, so the INSERT is the lock). Postgres uses an advisory lock
    # instead, but the table exists for both databases so the schema
    # does not fork.
    op.create_table(
        "provider_trace_retention_lock",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("acquired_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("holder", sa.String(), nullable=True),
        # the base mixin's columns (letta/orm/base.py) — they come with
        # the table, so `alembic check` reports no drift
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True, server_default=sa.func.now()),
        sa.Column("is_deleted", sa.Boolean(), nullable=False, server_default=sa.text("FALSE")),
        sa.Column("_created_by_id", sa.String(), nullable=True),
        sa.Column("_last_updated_by_id", sa.String(), nullable=True),
    )

    # the index, CONCURRENTLY on Postgres (no write lock for the duration).
    # CREATE INDEX CONCURRENTLY cannot run inside a transaction block, and
    # alembic runs each migration inside one — so the statements go in an
    # autocommit block. IF NOT EXISTS stays: an interrupted concurrent
    # build leaves an INVALID index behind, and the retry must not fail.
    if _is_postgres():
        for _index, _table in (
            ("ix_provider_traces_created_at", "provider_traces"),
            ("ix_provider_trace_metadata_created_at", "provider_trace_metadata"),
        ):
            # an interrupted concurrent build leaves an INVALID index;
            # drop it first, or IF NOT EXISTS would skip it forever
            _drop_invalid_index(_index)
            _concurrently(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {_index} ON {_table} (created_at)")
    else:
        op.create_index("ix_provider_traces_created_at", "provider_traces", ["created_at"], unique=False, if_not_exists=True)
        op.create_index(
            "ix_provider_trace_metadata_created_at",
            "provider_trace_metadata",
            ["created_at"],
            unique=False,
            if_not_exists=True,
        )


def downgrade() -> None:
    op.drop_table("provider_trace_retention_lock")

    if _is_postgres():
        # DROP INDEX CONCURRENTLY also cannot run inside a transaction
        _concurrently("DROP INDEX CONCURRENTLY IF EXISTS ix_provider_traces_created_at")
        _concurrently("DROP INDEX CONCURRENTLY IF EXISTS ix_provider_trace_metadata_created_at")
    else:
        op.drop_index("ix_provider_traces_created_at", table_name="provider_traces", if_exists=True)
        op.drop_index("ix_provider_trace_metadata_created_at", table_name="provider_trace_metadata", if_exists=True)
