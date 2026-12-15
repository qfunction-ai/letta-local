"""The admin-scope opt-out routes: an admin gets 200 under the default
data plane, an app gets 403, and both write the same override rows and
audit events as today's metadata/policy paths."""

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException


class _Request:
    def __init__(self, kind="admin"):
        self.state = SimpleNamespace(principal=SimpleNamespace(kind=kind, app_id="app-x", credential_id="cred-x"))


def _policy_module():
    from letta.server.rest_api.routers.v1 import agent_policies as _ap

    return _ap


def _server_and_actor():
    server = MagicMock()
    server.user_manager.get_actor_or_default_async = AsyncMock(
        return_value=SimpleNamespace(id="user-admin", organization_id="org-x")
    )
    server.agent_manager.get_agent_by_id_async = AsyncMock(
        return_value=SimpleNamespace(id=f"agent-{uuid.uuid4()}", organization_id="org-x")
    )
    return server


def test_the_admin_sets_and_clears_content_validation_opt_out():
    """Under the default LETTA_ADMIN_DATA_PLANE=deny the admin
    credential is the opt-out path: the route writes the same audited
    content_validation_off row as today's metadata path, and an enable
    revokes it."""
    _ap = _policy_module()
    server = _server_and_actor()
    agent_id = f"agent-{uuid.uuid4()}"

    rows = []
    with patch("letta.orm.app_security_managers.AgentSecurityOverrideManager") as _mgr, \
            patch("letta.security.audit.AuditLogger") as _log, \
            patch.object(_ap, "_resolve_agent_at_deployment_scope", new=AsyncMock(return_value="org-x")):
        _mgr.return_value.upsert = AsyncMock(side_effect=lambda **kw: rows.append(("upsert", kw["kind"])) or SimpleNamespace(value=kw["value"], set_by=kw["set_by"]))
        _mgr.return_value.revoke = AsyncMock(side_effect=lambda **kw: rows.append(("revoke", kw["kind"])))
        _log.return_value.log = AsyncMock()
        off = asyncio.run(_ap.set_content_validation_opt_out(
            agent_id, _ap.ContentValidationOptOutRequest(enabled=False), _Request(), server, SimpleNamespace(actor_id="user-admin")
        ))
        on = asyncio.run(_ap.set_content_validation_opt_out(
            agent_id, _ap.ContentValidationOptOutRequest(enabled=True), _Request(), server, SimpleNamespace(actor_id="user-admin")
        ))
    assert off["enabled"] is False and off["set_by"] == "admin"
    assert on["enabled"] is True
    assert ("upsert", "content_validation_off") in rows and ("revoke", "content_validation_off") in rows


def test_the_admin_sets_and_clears_loop_detection_opt_out():
    _ap = _policy_module()
    server = _server_and_actor()
    agent_id = f"agent-{uuid.uuid4()}"

    rows = []
    with patch("letta.orm.app_security_managers.AgentSecurityOverrideManager") as _mgr, \
            patch("letta.security.audit.AuditLogger") as _log, \
            patch.object(_ap, "_resolve_agent_at_deployment_scope", new=AsyncMock(return_value="org-x")), \
            patch.object(_ap, "_set_stored_loop_detection", new=AsyncMock()):
        _mgr.return_value.upsert = AsyncMock(side_effect=lambda **kw: rows.append(("upsert", kw["kind"])) or SimpleNamespace(value=kw["value"], set_by=kw["set_by"]))
        _mgr.return_value.revoke = AsyncMock(side_effect=lambda **kw: rows.append(("revoke", kw["kind"])))
        _log.return_value.log = AsyncMock()
        off = asyncio.run(_ap.set_loop_detection_opt_out(
            agent_id, _ap.LoopDetectionOptOutRequest(enabled=False), _Request(), server, SimpleNamespace(actor_id="user-admin")
        ))
        asyncio.run(_ap.set_loop_detection_opt_out(
            agent_id, _ap.LoopDetectionOptOutRequest(enabled=True), _Request(), server, SimpleNamespace(actor_id="user-admin")
        ))
    assert off["enabled"] is False
    assert ("upsert", "loop_detection_off") in rows and ("revoke", "loop_detection_off") in rows


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["set_content_validation_opt_out", "set_loop_detection_opt_out"])
async def test_an_app_gets_403_on_both_opt_out_routes(route):
    _ap = _policy_module()
    body = (_ap.ContentValidationOptOutRequest(enabled=False) if route.startswith("set_content") else _ap.LoopDetectionOptOutRequest(enabled=False))
    with pytest.raises(HTTPException) as excinfo:
        await getattr(_ap, route)(f"agent-{uuid.uuid4()}", body, _Request(kind="app"), _server_and_actor(), SimpleNamespace(actor_id="user-x"))
    assert excinfo.value.status_code == 403
    assert "admin" in excinfo.value.detail


def test_the_notice_names_the_admin_route_as_the_opt_out_path():
    from pathlib import Path

    notice = (Path(__file__).resolve().parents[2] / "plans" / "V016_44_CONSUMER_NOTICE.md").read_text()
    assert "content_validation_opt_out" in notice or "loop_detection_opt_out" in notice
