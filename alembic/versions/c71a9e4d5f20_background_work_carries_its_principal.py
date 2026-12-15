"""background work carries its principal (principal_id on runs, jobs, llm_batch_job)

Nullable principal_id (String(64)) on the three rows that background work
is resumed from: runs (the background message runs and the sleeptime
runs), jobs (the batch create row) and llm_batch_job (the row the
scheduler poller reads to resume LLM batches). Storage form: 'admin',
'app:<app_id>', or NULL — NULL means legacy or system, which are exempt
from the resume checks. No backfill: existing rows keep NULL.

A plain non-unique index per table (the resume checks look rows up by
principal when an app is revoked).

Downgrade drops the indexes and the columns.
"""

import sqlalchemy as sa
from alembic import op
from typing import Sequence, Union

# revision identifiers, used by Alembic.
revision: str = "c71a9e4d5f20"
down_revision: Union[str, None] = "b8d4e6f2a5c7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("runs", sa.Column("principal_id", sa.String(length=64), nullable=True))
    op.add_column("jobs", sa.Column("principal_id", sa.String(length=64), nullable=True))
    op.add_column("llm_batch_job", sa.Column("principal_id", sa.String(length=64), nullable=True))
    op.create_index("ix_runs_principal_id", "runs", ["principal_id"])
    op.create_index("ix_jobs_principal_id", "jobs", ["principal_id"])
    op.create_index("ix_llm_batch_job_principal_id", "llm_batch_job", ["principal_id"])


def downgrade() -> None:
    op.drop_index("ix_llm_batch_job_principal_id", table_name="llm_batch_job")
    op.drop_index("ix_jobs_principal_id", table_name="jobs")
    op.drop_index("ix_runs_principal_id", table_name="runs")
    op.drop_column("llm_batch_job", "principal_id")
    op.drop_column("jobs", "principal_id")
    op.drop_column("runs", "principal_id")
