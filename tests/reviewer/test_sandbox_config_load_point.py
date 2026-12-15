"""The sandbox config load point carries the row's identity.

SandboxConfig.to_pydantic() is the load point for stored sandbox configs.
When it drops the row's id, the schema generates a fresh one, and every
caller of the returned id — the startup's create-or-update, the sandbox
env-var lookups, the REST views — addresses a row that does not exist.
This pure-object test pins the identity without a database; the
behavioral suite lives in tests/reviewer/test_deployment_preflight.py
(the Migration Tester job runs it under Postgres).
"""

from letta.orm.sandbox_config import SandboxConfig as SandboxConfigModel
from letta.schemas.sandbox_config import SandboxType


def test_the_load_point_preserves_the_row_id_without_a_database():
    """The pure-object RED: an in-memory ORM row loaded through the
    manager's load point must keep its id. No database involved — this is
    the exact defect the upgrade run tripped."""
    from letta.schemas.sandbox_config import SandboxType

    row = SandboxConfigModel(
        id="sandbox-abcdef01-0000-0000-0000-000000000001",
        type=SandboxType.LOCAL,
        organization_id="org-00000000-0000-4000-8000-000000000000",
        config={"sandbox_dir": "/legacy/tool-exec-dir"},
    )
    loaded = row.to_pydantic()
    assert loaded.id == row.id, (
        f"the load point must carry the row's id ({row.id}); the schema generated {loaded.id} "
        "and every caller of the returned id addresses a row that does not exist"
    )


