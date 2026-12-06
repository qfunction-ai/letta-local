"""Clear legacy plaintext copies of secrets (v0.16.43 data-safety DS-1)

Secrets live in `*_enc` columns (encrypted and marked when LETTA_ENCRYPTION_KEY is set). Until v0.16.43 the MCP
manager also wrote a plaintext copy of SSE tokens, custom headers and OAuth codes, tokens and client secrets into
the legacy columns, so a database dump held them in clear (review finding A-3). Old installs can also carry
legacy plaintext from before the `*_enc` columns existed.

This migration clears a legacy column wherever its `*_enc` column holds a value THAT VERIFIES: the encrypted
value must decrypt under the configured key. If the key changed, an `*_enc` value that no longer
decrypts means clearing the legacy copy would destroy the secret's only readable form — such rows keep their
legacy copy and stay counted by the `letta secrets reencrypt` report. Rows with a legacy value and no `*_enc`
value are also left for `letta secrets reencrypt`, which moves them into `*_enc` (encrypted and marked) and
clears them; the startup report counts them. With no key configured nothing can be verified, so nothing is
cleared. Idempotent. The downgrade does nothing: older versions read `*_enc` first too.

Revision ID: e7d1a3b5c9f2
Revises: c41f9e2a7b3d
Create Date: 2026-12-01
"""

import logging
from typing import Sequence, Union

from sqlalchemy import text

from alembic import op

logger = logging.getLogger("alembic.runtime.migration")

revision: str = "e7d1a3b5c9f2"
down_revision: Union[str, None] = "c41f9e2a7b3d"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# (table, legacy column, encrypted column, primary-key column, value that means "cleared"):
# NULL, or '' for NOT NULL columns.
_LEGACY = (
    ("mcp_server", "token", "token_enc", "id", "NULL"),
    ("mcp_server", "custom_headers", "custom_headers_enc", "id", "NULL"),
    ("mcp_oauth", "authorization_code", "authorization_code_enc", "id", "NULL"),
    ("mcp_oauth", "access_token", "access_token_enc", "id", "NULL"),
    ("mcp_oauth", "refresh_token", "refresh_token_enc", "id", "NULL"),
    ("mcp_oauth", "client_secret", "client_secret_enc", "id", "NULL"),
    ("providers", "api_key", "api_key_enc", "id", "NULL"),
    ("providers", "access_key", "access_key_enc", "id", "NULL"),
    ("sandbox_environment_variables", "value", "value_enc", "id", "''"),
    ("agent_environment_variables", "value", "value_enc", "id", "''"),
)


def _enc_verifies(enc_value: str) -> bool:
    """True iff the encrypted value decrypts under the configured key.

    A legacy plaintext copy may only be cleared when its `*_enc` twin is
    PROVEN good: if the key changed (or the value is corrupt), the enc
    column will never decrypt, and clearing the legacy copy would
    destroy the only readable form of the secret. Reads use `*_enc`
    first, so an unverifiable enc value means BOTH copies are dead once
    the legacy one is gone. No key configured → nothing can be verified
    → clear nothing (the reencrypt report still counts the rows)."""
    from letta.helpers.crypto_utils import CryptoUtils

    try:
        plaintext = CryptoUtils.decrypt(enc_value)
    except Exception:
        return False
    return plaintext is not None


def upgrade() -> None:
    conn = op.get_bind()  # a SQLAlchemy Connection (alembic's real bind)
    for table, legacy, enc, pk, cleared in _LEGACY:
        select_sql = (
            f"SELECT {pk}, {enc} FROM {table} "
            f"WHERE {legacy} IS NOT NULL AND {enc} IS NOT NULL"
            + (" AND " + legacy + " <> ''" if cleared == "''" else "")
        )
        rows = conn.execute(text(select_sql)).fetchall()
        good = [(pk_value, enc_value) for pk_value, enc_value in rows if _enc_verifies(enc_value)]
        # startup visibility, COUNTS ONLY (never values): one line per
        # inventory row so the operator sees what the migration cleared
        logger.info("%s.%s: %d with both values, %d verified, %d cleared", table, legacy, len(rows), len(good), len(good))
        if not good:
            continue
        update_sql = (
            f"UPDATE {table} SET {legacy} = "
            + ("NULL" if cleared == "NULL" else "''")
            + f" WHERE {pk} = :pk"
        )
        params = [{"pk": pk_value} for pk_value, _ in good]
        # a list of dicts runs as an executemany under SQLAlchemy 2.0
        conn.execute(text(update_sql), params)


def downgrade() -> None:
    pass
