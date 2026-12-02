"""Clear legacy plaintext copies of secrets (v0.16.43 data-safety DS-1)

Secrets live in `*_enc` columns (encrypted and marked when LETTA_ENCRYPTION_KEY is set). Until v0.16.43 the MCP
manager also wrote a plaintext copy of SSE tokens, custom headers and OAuth codes, tokens and client secrets into
the legacy columns, so a database dump held them in clear (review finding A-3). Old installs can also carry
legacy plaintext from before the `*_enc` columns existed.

This migration clears a legacy column wherever its `*_enc` column holds a value. Readers use `*_enc` first, so
nothing reads the cleared copy; no key is needed. Rows with a legacy value and no `*_enc` value are left for
`letta secrets reencrypt`, which moves them into `*_enc` (encrypted and marked) and clears them; the startup
report counts them. Plain UPDATEs, idempotent. The downgrade does nothing: older versions read `*_enc` first too.

Revision ID: e7d1a3b5c9f2
Revises: c41f9e2a7b3d
Create Date: 2026-12-01
"""

from typing import Sequence, Union

from alembic import op

revision: str = "e7d1a3b5c9f2"
down_revision: Union[str, None] = "c41f9e2a7b3d"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# (table, legacy column, encrypted column, value that means "cleared"): NULL, or '' for NOT NULL columns.
_LEGACY = (
    ("mcp_server", "token", "token_enc", "NULL"),
    ("mcp_server", "custom_headers", "custom_headers_enc", "NULL"),
    ("mcp_oauth", "authorization_code", "authorization_code_enc", "NULL"),
    ("mcp_oauth", "access_token", "access_token_enc", "NULL"),
    ("mcp_oauth", "refresh_token", "refresh_token_enc", "NULL"),
    ("mcp_oauth", "client_secret", "client_secret_enc", "NULL"),
    ("providers", "api_key", "api_key_enc", "NULL"),
    ("providers", "access_key", "access_key_enc", "NULL"),
    ("sandbox_environment_variables", "value", "value_enc", "''"),
    ("agent_environment_variables", "value", "value_enc", "''"),
)

CLEAR_SQL = [
    (
        f"UPDATE {table} SET {legacy} = {cleared} WHERE {legacy} IS NOT NULL AND {enc} IS NOT NULL"
        + (f" AND {legacy} <> ''" if cleared == "''" else "")
    )
    for table, legacy, enc, cleared in _LEGACY
]


def upgrade() -> None:
    for stmt in CLEAR_SQL:
        op.execute(stmt)


def downgrade() -> None:
    pass
