"""v0.16.44: sandbox network — the default port list narrows, a grant
whose hash matches the tool's source binds network egress, stored
configs intersect with the operator's list at load, writes still
refuse, sandbox config writes are admin-only, and the upgrade strip
records what it removed."""

import asyncio
import json
from unittest.mock import MagicMock

import pytest

import letta.services.tool_sandbox.net_ports as net_ports
from letta.orm.app_security_managers import ToolNetworkGrantManager


def _tool(tool_id="tool-1", source="def f():\n    pass\n", pip="requests", npm="", source_type="custom"):
    tool = MagicMock()
    tool.id = tool_id
    tool.source_code = source
    tool.pip_requirements = pip
    tool.npm_requirements = npm
    tool.source_type = source_type
    return tool


def _run(coro):
    return asyncio.run(coro)


def test_an_ungranted_tool_gets_no_network(monkeypatch):
    """A requires_network tool without a grant row promotes nothing — the
    sandbox config keeps whatever allow_tcp_connect it had."""
    manager = ToolNetworkGrantManager()
    monkeypatch.setattr(manager, "get", _async_none)
    assert _run(manager.has_valid_grant(_tool())) is False


async def _async_none(*a, **k):
    return None


def test_a_granted_tool_does_get_network(monkeypatch):
    """A grant row whose hash matches the tool's current source,
    requirements and type allows the promotion."""
    manager = ToolNetworkGrantManager()
    tool = _tool()
    grant = MagicMock()
    grant.grant_hash = manager.compute_grant_hash(tool)

    async def _get(tool_id):
        return grant

    monkeypatch.setattr(manager, "get", _get)
    assert _run(manager.has_valid_grant(tool)) is True


def test_editing_the_source_voids_the_grant(monkeypatch):
    """The grant's hash is over source, requirements and type: change any
    of them and the row no longer matches — no promotion."""
    manager = ToolNetworkGrantManager()
    tool = _tool()
    grant = MagicMock()
    grant.grant_hash = manager.compute_grant_hash(tool)

    async def _get(tool_id):
        return grant

    monkeypatch.setattr(ToolNetworkGrantManager, "get", _get)
    edited = _tool(source="def f():\n    return 1\n")
    assert _run(manager.has_valid_grant(edited)) is False, "a source change voids the grant in effect"
    assert _run(manager.has_valid_grant(_tool(pip="requests==1"))) is False, "a pip change voids it too"
    assert _run(manager.has_valid_grant(_tool(npm="left-pad"))) is False, "an npm change voids it too"


def test_a_source_change_through_a_path_that_does_not_void_still_loses_network(monkeypatch):
    """The runtime hash check is what binds: a write path that skips the
    update path's void (an MCP upsert, a direct DB write) still loses
    network, because the executor recomputes the hash from the tool as
    it now exists."""
    manager = ToolNetworkGrantManager()
    tool = _tool()
    grant = MagicMock()
    grant.grant_hash = manager.compute_grant_hash(tool)

    async def _get(tool_id):
        return grant

    monkeypatch.setattr(manager, "get", _get)
    # the row still exists, but the tool's bytes moved under it
    moved = _tool(source="def f():\n    return 'changed elsewhere'\n")
    assert _run(manager.has_valid_grant(moved)) is False


def test_a_missing_grants_table_means_no_promotion_and_no_crash(monkeypatch):
    """SQLite (no Postgres-only table) or any lookup error answers no
    network, fail closed, with a warning logged once — never a crash in
    the executor."""
    warned = []

    manager = ToolNetworkGrantManager()

    async def _boom(tool_id):
        raise RuntimeError("no such table: tool_network_grants")

    monkeypatch.setattr(manager, "get", _boom)
    import letta.orm.app_security_managers as asm

    monkeypatch.setattr(asm, "_grants_store_warned", False)

    class _Capture:
        def warning(self, *a, **k):
            warned.append(a)

    monkeypatch.setattr(asm, "logger", _Capture())
    assert _run(manager.has_valid_grant(_tool())) is False
    assert _run(manager.has_valid_grant(_tool())) is False
    assert len(warned) == 1, "the warning logs once, not per call"


def test_an_app_cannot_create_a_sandbox_config(monkeypatch):
    """Sandbox config writes are admin-only: an app credential gets 403
    on create, update and delete; an admin passes."""
    from fastapi import HTTPException
    from letta.server.rest_api.principal import Principal
    from letta.server.rest_api.routers.v1.sandbox_configs import refuse_non_admin_sandbox_write

    def _request(principal):
        req = MagicMock()
        req.state.principal = principal
        return req

    with pytest.raises(HTTPException) as exc:
        refuse_non_admin_sandbox_write(_request(Principal(kind="app", app_id="app-1", credential_id="c")))
    assert exc.value.status_code == 403
    assert "admin credential" in exc.value.detail

    refuse_non_admin_sandbox_write(_request(Principal(kind="admin")))
    with pytest.raises(HTTPException):
        refuse_non_admin_sandbox_write(_request(None))


def test_a_stored_config_with_only_port_80_runs_with_the_fallback(monkeypatch):
    """With 80 off the operator's list, a stored config that named only
    80 loads on the operator's list (the fallback), with a warning —
    never a refusal."""
    warned = []

    class _Capture:
        def warning(self, *a, **k):
            warned.append(a)

    monkeypatch.setattr(net_ports, "logger", _Capture())
    monkeypatch.setenv(net_ports.ENV_VAR, "443")
    try:
        result = net_ports.intersect_with_operator_ports([80], origin="sandbox config s-1", env={net_ports.ENV_VAR: "443"})
        assert result == [443], "the fallback is the operator's list"
        assert warned, "the fallback warns"
    finally:
        monkeypatch.delenv(net_ports.ENV_VAR)


def test_an_api_write_with_port_80_is_refused():
    """Behaviour preservation, now with 80 outside the default: the
    write-path validator still refuses a port the operator list
    doesn't carry."""
    with pytest.raises(ValueError):
        net_ports.check_within_operator_ports([80], env={})


def test_a_stored_config_with_a_mixed_list_intersects(monkeypatch):
    """A stored config with (443, 8080) and an operator list of (443,)
    runs with (443,) and a warning naming what was dropped."""
    warned = []

    class _Capture:
        def warning(self, *a, **k):
            warned.append(a)

    monkeypatch.setattr(net_ports, "logger", _Capture())
    result = net_ports.intersect_with_operator_ports([443, 8080], origin="sandbox config s-2", env={net_ports.ENV_VAR: "443"})
    assert result == [443]
    assert any(b"8080" in str(a[0]).encode() or "8080" in str(a[0]) for a in warned)


def test_the_startup_logs_the_grant_count():
    """Startup logs tool_network_grants=<n> (counts only)."""
    source = open("letta/server/rest_api/app.py").read()
    assert "tool_network_grants=" in source


def test_the_migration_dry_run_apply_and_downgrade():
    """collect_strips is the dry run (pure); upgrade strips and records;
    the downgrade restores and drops. Driven on sqlite in-memory here —
    the Postgres pass runs through the alembic migration workflow."""
    import sqlalchemy as sa
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    eng = sa.create_engine("sqlite://")
    with eng.connect() as conn:
        conn.execute(sa.text("CREATE TABLE sandbox_configs (id VARCHAR PRIMARY KEY, organization_id VARCHAR, config JSON)"))
        # a real Landlock config shape with ALL five strippable fields set
        full = {
            "config": {
                "allow_tcp_connect": True,
                "allow_tcp_bind": True,
                "allowed_read_paths": ["/srv/data"],
                "allowed_write_paths": ["/tmp/out"],
                "allowed_execute_paths": ["/usr/bin/python3"],
                "allowed_tcp_connect_ports": [443],
                "unrelated": "stays",
            }
        }
        conn.execute(
            sa.text(
                "INSERT INTO sandbox_configs (id, organization_id, config) VALUES (:i, :o, :c)"
            ),
            {"i": "sc-1", "o": "org-1", "c": json.dumps(full)},
        )
        conn.execute(
            sa.text(
                "INSERT INTO sandbox_configs (id, organization_id, config) VALUES (:i, :o, :c)"
            ),
            {"i": "sc-2", "o": "org-1", "c": json.dumps({"config": {"x": 1}})},
        )
        conn.commit()

        ctx = MigrationContext.configure(conn)
        ops = Operations(ctx)
        import alembic

        alembic.op._proxy = ops

        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "strip_sandbox_network_migration", "alembic/versions/e5f6a7b8c9d0_strip_pre44_sandbox_network.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # the dry run: pure — the configs keep their fields
        strips = mod.collect_strips(conn)
        assert len(strips) == 1, strips
        assert set(strips[0]["removed"]) == {
            "allow_tcp_connect",
            "allow_tcp_bind",
            "allowed_read_paths",
            "allowed_write_paths",
            "allowed_execute_paths",
        }
        after_dry = conn.execute(sa.text("SELECT config FROM sandbox_configs WHERE id = 'sc-1'")).scalar()
        assert "allow_tcp_connect" in after_dry, "the dry run writes nothing"

        # apply: all five fields are recorded, removed; the rest stays
        mod.upgrade(bind=conn)
        sc1 = json.loads(conn.execute(sa.text("SELECT config FROM sandbox_configs WHERE id = 'sc-1'")).scalar())
        for field in (
            "allow_tcp_connect",
            "allow_tcp_bind",
            "allowed_read_paths",
            "allowed_write_paths",
            "allowed_execute_paths",
        ):
            assert field not in sc1["config"], field
        assert sc1["config"]["allowed_tcp_connect_ports"] == [443], "the port list is not a stripped field"
        assert sc1["config"]["unrelated"] == "stays"
        sc2_after = json.loads(conn.execute(sa.text("SELECT config FROM sandbox_configs WHERE id = 'sc-2'")).scalar())
        assert sc2_after["config"]["x"] == 1, "a config with nothing to strip is untouched"
        recorded = conn.execute(sa.text("SELECT sandbox_config_id, removed FROM sandbox_config_upgrade_strips")).fetchall()
        assert {r[0] for r in recorded} == {"sc-1"}
        removed = json.loads([r[1] for r in recorded if r[0] == "sc-1"][0])
        assert set(removed) == {
            "allow_tcp_connect",
            "allow_tcp_bind",
            "allowed_read_paths",
            "allowed_write_paths",
            "allowed_execute_paths",
        }

        # downgrade: every stripped field comes back, then the table drops
        mod.downgrade(bind=conn)
        restored = json.loads(conn.execute(sa.text("SELECT config FROM sandbox_configs WHERE id = 'sc-1'")).scalar())
        assert restored["config"]["allow_tcp_connect"] is True
        assert restored["config"]["allow_tcp_bind"] is True
        assert restored["config"]["allowed_read_paths"] == ["/srv/data"]
        assert restored["config"]["allowed_write_paths"] == ["/tmp/out"]
        assert restored["config"]["allowed_execute_paths"] == ["/usr/bin/python3"]
        tables = conn.execute(sa.text("SELECT name FROM sqlite_master WHERE type='table' AND name='sandbox_config_upgrade_strips'")).fetchall()
        assert tables == []


def test_a_missing_grants_store_does_not_fail_a_source_update(monkeypatch):
    """The tool update path's grant void is fail-open: on a deployment
    without the grants table (the overrides migration is
    Postgres-only), the revoke error is logged and the update proceeds —
    the runtime hash check still blocks network."""
    import letta.orm.app_security_managers as asm
    import letta.services.tool_manager as tm

    async def _boom(self, tool_id):
        raise RuntimeError("no such table: tool_network_grants")

    monkeypatch.setattr(asm.ToolNetworkGrantManager, "revoke", _boom)
    logged = []

    class _Capture:
        def warning(self, *a, **k):
            logged.append(a)

    monkeypatch.setattr(tm, "logger", _Capture())
    actor = MagicMock(organization_id="org-1", id="user-1")
    _run(tm.void_tool_network_grant("tool-1", actor))
    assert logged, "the skip is logged"

    # and the happy path still audits the void
    audited = []

    class _Manager:
        async def revoke(self, tool_id):
            pass

    class _Audit:
        async def log(self, *a, **k):
            audited.append(k)

    monkeypatch.setattr(asm.ToolNetworkGrantManager, "revoke", _Manager.revoke)
    monkeypatch.setattr("letta.security.audit.AuditLogger.log", _Audit.log)
    _run(tm.void_tool_network_grant("tool-1", actor))
    assert audited and audited[0]["event_type"] == "tool_network_grant_voided"


def test_an_admin_grant_reaches_a_tool_in_any_organization(monkeypatch):
    """The admin is deployment-wide: the lookup is by id across all
    organizations, a grant on a tool in a NON-default org succeeds, and
    both audit events name that tool's organization; an unknown id gets
    404."""
    import letta.server.rest_api.routers.v1.admin as admin_router
    from fastapi import HTTPException

    row = MagicMock()
    row.id = "tool-org-b"
    row.organization_id = "org-b"

    async def _found(tool_id):
        return (row, "org-b")

    async def _none(tool_id):
        return None

    events = []

    class _Manager:
        def compute_grant_hash(self, tool):
            return "hash-1"

        async def grant(self, tool_id, grant_hash, granted_by):
            self.granted = (tool_id, grant_hash)

        async def revoke(self, tool_id):
            self.revoked = tool_id

    import letta.orm.app_security_managers as asm

    monkeypatch.setattr(admin_router, "_tool_any_org", _found)
    monkeypatch.setattr(asm.ToolNetworkGrantManager, "grant", _Manager.grant)
    monkeypatch.setattr(asm.ToolNetworkGrantManager, "revoke", _Manager.revoke)
    monkeypatch.setattr(asm.ToolNetworkGrantManager, "compute_grant_hash", staticmethod(lambda tool: "hash-1"))

    class _Audit:
        async def log(self, *a, **k):
            events.append(k)

    monkeypatch.setattr("letta.security.audit.AuditLogger.log", _Audit.log)

    _run(admin_router.grant_tool_network("tool-org-b"))
    assert events and events[-1]["organization_id"] is None and (events[-1]["event_data"] or {}).get("organization_id") == "org-b", "the grant event carries the org in event_data (the column is NULL under the deployment scope shape)"
    assert events[-1]["event_data"]["organization_id"] == "org-b"

    _run(admin_router.revoke_tool_network("tool-org-b"))
    assert events[-1]["organization_id"] is None and (events[-1]["event_data"] or {}).get("organization_id") == "org-b", "the revoke event carries the org in event_data (the column is NULL under the deployment scope shape)"

    monkeypatch.setattr(admin_router, "_tool_any_org", _none)
    with pytest.raises(HTTPException) as exc:
        _run(admin_router.grant_tool_network("tool-unknown"))
    assert exc.value.status_code == 404


def _real_pydantic_tool(source="def f():\n    pass\n", pip_version="1.2.3", tool_id="tool-real"):
    """A real pydantic Tool — the object the executor holds — carrying
    PipRequirement and NpmRequirement models."""
    from letta.schemas.npm_requirement import NpmRequirement
    from letta.schemas.pip_requirement import PipRequirement
    from letta.schemas.tool import Tool as PydanticTool
    from letta.schemas.enums import ToolType

    return PydanticTool(
        id="tool-1a2b3c4d",
        name="net_tool",
        tool_type=ToolType.CUSTOM,
        source_code=source,
        pip_requirements=[PipRequirement(name="requests", version=pip_version)],
        npm_requirements=[NpmRequirement(name="left-pad", version="2.0.0")],
        tags=[],
        return_char_limit=4096,
        description="",
    )


def test_the_orm_row_and_its_pydantic_hash_identically():
    """No monkeypatched hash: an ORM Tool row with pip and npm
    requirements and its to_pydantic() produce the SAME hash — the grant
    route hashes the row, the executor hashes the pydantic model."""
    import json

    from letta.orm.tool import Tool as ToolModel
    from letta.schemas.enums import ToolType

    row_data = dict(
        id="tool-1a2b3c4d",
        name="net_tool",
        tool_type=ToolType.CUSTOM,
        source_code="def f():\n    pass\n",
        pip_requirements=[{"name": "requests", "version": "1.2.3"}],
        npm_requirements=[{"name": "left-pad", "version": "2.0.0"}],
        tags=[],
        return_char_limit=4096,
        description="",
    )
    row = ToolModel(**row_data)
    model = row.to_pydantic()
    manager = ToolNetworkGrantManager()
    assert manager.compute_grant_hash(row) == manager.compute_grant_hash(model)
    # and the executor's promotion answers with real objects: granted with the
    # row's hash, the pydantic tool validates
    grant = MagicMock()
    grant.grant_hash = manager.compute_grant_hash(row)

    async def _get(tool_id):
        return grant

    manager.get = _get
    assert _run(manager.has_valid_grant(model)) is True


def test_changing_one_requirement_version_stops_the_promotion():
    """The hash covers the requirements: bump requests' version and the
    same grant row stops matching — with a real pydantic Tool, no
    stubs."""
    manager = ToolNetworkGrantManager()
    tool = _real_pydantic_tool()
    grant = MagicMock()
    grant.grant_hash = manager.compute_grant_hash(tool)

    async def _get(tool_id):
        return grant

    manager.get = _get
    assert _run(manager.has_valid_grant(tool)) is True
    bumped = _real_pydantic_tool(pip_version="9.9.9")
    assert _run(manager.has_valid_grant(bumped)) is False, "one version bump voids the grant"


def test_granting_twice_updates_instead_of_500(monkeypatch):
    """The grant is an upsert: the second grant updates the hash (and the
    granter/timestamp) rather than hitting the primary key."""
    rows = {}

    class _Row:
        def __init__(self, tool_id, grant_hash, granted_by):
            self.tool_id = tool_id
            self.grant_hash = grant_hash
            self.granted_by = granted_by

    class _Query:
        def __init__(self, session):
            self._session = session

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    monkeypatch.setattr(ToolNetworkGrantManager, "get", _async_none)
    manager = ToolNetworkGrantManager()

    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, model, tool_id):
            return rows.get(tool_id)

        def add(self, row):
            # a real session flushes an INSERT with an existing primary
            # key as an IntegrityError — mirror that, so a non-upsert
            # grant() is caught
            if row.tool_id in rows:
                raise RuntimeError(f"UNIQUE constraint failed: tool_network_grants.tool_id ({row.tool_id})")
            rows[row.tool_id] = row

        async def flush(self):
            return None

    import letta.server.db as _db

    class _Registry:
        @staticmethod
        def async_session():
            return _Session()

    monkeypatch.setattr(_db, "db_registry", _Registry)
    _run(manager.grant("tool-1", "hash-first", "admin"))
    _run(manager.grant("tool-1", "hash-second", "admin"))
    assert rows["tool-1"].grant_hash == "hash-second", "the second hash wins"


def test_a_versionless_requirement_hashes_the_same_on_both_sides():
    """A JSON column can hold {"name": "requests"} with no version key;
    its to_pydantic() gives version=None. With exclude_none normalization
    both sides hash identically and the promotion validates — the grant
    is not silently broken."""
    from letta.orm.tool import Tool as ToolModel
    from letta.schemas.enums import ToolType

    row_data = dict(
        id="tool-2b3c4d5e",
        name="net_tool_no_version",
        tool_type=ToolType.CUSTOM,
        source_code="def f():\n    pass\n",
        pip_requirements=[{"name": "requests"}],
        npm_requirements=[{"name": "left-pad"}],
        tags=[],
        return_char_limit=4096,
        description="",
    )
    row = ToolModel(**row_data)
    model = row.to_pydantic()
    manager = ToolNetworkGrantManager()
    assert manager.compute_grant_hash(row) == manager.compute_grant_hash(model)
    grant = MagicMock()
    grant.grant_hash = manager.compute_grant_hash(row)

    async def _get(tool_id):
        return grant

    manager.get = _get
    assert _run(manager.has_valid_grant(model)) is True, "the versionless grant is not silently broken"
