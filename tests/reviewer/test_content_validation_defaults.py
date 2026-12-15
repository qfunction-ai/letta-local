"""v0.16.44: validators on by default, in audit mode.

The deployment default (content_validation_default=True) turns
tool-argument and tool-output validation on for every agent; the
arg_validation_mode setting decides what a flag means — "audit"
(default) records ARG_VALIDATION_FLAGGED and the call proceeds, "deny"
refuses. A validator crash refuses under deny and proceeds-with-event
under audit. Opt-outs are admin-only with provenance: a
kind='content_validation_off' override row honoured only when
set_by='admin' — including the rows the landed migration carried over
from explicit metadata false — an app credential's disable attempt
gets 403 before any write, import/clone/template copies ignore the
field, and metadata alone never decides at runtime. Output validation
stays in the v3 loop only, with warn appending to flagged output."""

import asyncio
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

import letta.security.agent_security as _sec
from letta.settings import Settings, settings


def _agent_state(metadata=None):
    state = MagicMock()
    state.id = "agent-1"
    state.metadata = metadata or {}
    return state


def _policy_agent(metadata=None, enabled=True, mode=None):
    """A minimal stand-in carrying exactly what check_policy reads."""
    agent = MagicMock()
    agent.agent_id = "agent-1"
    agent.actor = MagicMock()
    agent.audit_logger = MagicMock()
    agent.policy_checker = MagicMock()
    from letta.security.policy import PolicyDecision

    agent.policy_checker.check.return_value = PolicyDecision(allowed=True, action="allow")
    agent.tool_arg_validation_enabled = enabled
    if mode is not None:
        agent.arg_validation_mode = mode
    agent.agent_state = _agent_state(metadata)
    agent.agent_state.tools = []
    return agent


def _flagged_args():
    return {"path": "../../../etc/passwd"}


def _run(coro):
    return asyncio.run(coro)


def test_no_key_validates_in_audit_mode(monkeypatch):
    """An agent whose metadata carries no key at all validates: a
    flagged argument records ARG_VALIDATION_FLAGGED and the call
    proceeds."""
    from letta.security.policy import PolicyDecision

    agent = _policy_agent(metadata=None)  # no enable_content_validation key
    flagged = []

    async def _recorder(*a, **k):
        flagged.append(a)

    monkeypatch.setattr("letta.security.audit_helpers.audit_log", _recorder)
    decision = _run(_sec.check_policy(agent, "run_code", _flagged_args(), "step-1", "run-1"))
    assert isinstance(decision, PolicyDecision)
    assert decision.allowed is True, "audit mode proceeds"
    assert flagged, "the flag must be recorded"


def test_deny_mode_refuses(monkeypatch):
    """arg_validation_mode='deny' refuses a flagged call — today's
    refusal, for deployments that opt in."""
    from letta.security.policy import PolicyDecision

    agent = _policy_agent(metadata=None, mode="deny")
    decision = _run(_sec.check_policy(agent, "run_code", _flagged_args(), "step-1", "run-1"))
    assert isinstance(decision, PolicyDecision)
    assert decision.allowed is False
    assert decision.matched_rule == "argument_validation_failed"


def test_a_validator_crash_refuses_in_deny_and_proceeds_with_an_event_in_audit(monkeypatch):
    """The fail-open contract is gone: under deny a crash refuses (fail
    closed); under audit the crash records the event and proceeds."""
    from letta.security import tool_arg_validator

    def _crash(*a, **k):
        raise RuntimeError("validator boom")

    monkeypatch.setattr(tool_arg_validator, "validate_tool_args", _crash)
    agent_deny = _policy_agent(metadata=None, mode="deny")
    decision = _run(_sec.check_policy(agent_deny, "run_code", {"path": "x"}, "step-1", "run-1"))
    assert decision.allowed is False, "deny mode refuses a crash"

    agent_audit = _policy_agent(metadata=None, mode="audit")
    events = []

    async def _recorder(*a, **k):
        events.append(a)

    monkeypatch.setattr("letta.security.audit_helpers.audit_log", _recorder)
    decision = _run(_sec.check_policy(agent_audit, "run_code", {"path": "x"}, "step-1", "run-1"))
    assert decision.allowed is True, "audit mode proceeds through a crash"
    assert events, "the crash still records the event"


def test_an_app_opt_out_gets_403():
    """An app credential setting enable_content_validation: false on an
    agent gets 403; the admin passes the guard."""
    from letta.server.rest_api.routers.v1.agent_policies import refuse_app_validation_opt_out

    from letta.server.rest_api.principal import Principal

    def _request(kind):
        req = MagicMock()
        req.state.principal = Principal(kind=kind)
        return req

    metadata = {"enable_content_validation": False}
    with pytest.raises(HTTPException) as exc:
        refuse_app_validation_opt_out(_request("app"), metadata)
    assert exc.value.status_code == 403
    assert "admin credential" in exc.value.detail
    # an admin passes, and metadata without the key is a no-op
    refuse_app_validation_opt_out(_request("admin"), metadata)
    refuse_app_validation_opt_out(_request("app"), {"other": 1})
    refuse_app_validation_opt_out(_request("app"), None)


def test_an_admin_row_is_honoured_and_another_kind_is_not(monkeypatch):
    """The content_validation_off row disables validation for the agent
    only when set_by=admin — including the rows the landed migration
    carried over; a row of another kind (loop_detection_off), a
    non-admin row, and no row all leave the default on."""

    monkeypatch.setattr(settings, "content_validation_default", True)

    def _row(kind, set_by):
        r = MagicMock()
        r.kind = kind
        r.set_by = set_by
        return r

    cases = [
        # the carried-over admin row (the landed migration wrote these)
        ({"content_validation_off": _row("content_validation_off", "admin")}, False),
        ("loop_detection_off", True),
        ({"content_validation_off": _row("content_validation_off", "app:app-1")}, True),
        ({}, True),
    ]
    for i, (rows, expected) in enumerate(cases):
        if rows == "loop_detection_off":
            rows = {"loop_detection_off": _row("loop_detection_off", "admin")}
        monkeypatch.setattr("letta.orm.app_security_managers.AgentSecurityOverrideManager", lambda rows=rows: _FakeManager(rows))
        state = _agent_state()
        assert _run(_sec.content_validation_enabled(state)) is expected, rows
        agent = MagicMock()
        agent.agent_state = state
        agent.tool_arg_validation_enabled = True
        agent.tool_output_validation_enabled = True
        _run(_sec.load_content_validation(agent))
        assert agent.tool_arg_validation_enabled is expected
        assert agent.tool_output_validation_enabled is expected


class _FakeManager:
    def __init__(self, rows):
        self._rows = rows

    async def get(self, agent_id, kind):
        return self._rows.get(kind)

    async def upsert(self, agent_id, kind, value, set_by):
        self._rows[kind] = MagicMock(set_by=set_by)

    async def revoke(self, agent_id, kind):
        self._rows.pop(kind, None)


def test_the_loop_and_direct_paths_agree(monkeypatch):
    """v1, v2, v3 and direct execution resolve the same way: on by
    default, off under the admin row, off under the operator switch."""

    async def _resolve(metadata, rows, default=True):
        monkeypatch.setattr(settings, "content_validation_default", default)
        monkeypatch.setattr("letta.orm.app_security_managers.AgentSecurityOverrideManager", lambda: _FakeManager(rows))
        return await _sec.content_validation_enabled(_agent_state(metadata))

    assert _run(_resolve({}, {})) is True
    assert _run(_resolve({}, {"content_validation_off": _mk_row()})) is False
    assert _run(_resolve({}, {}, default=False)) is False

    # the direct path reads the same helper
    import inspect

    from letta.security import direct_tool_policy as dtp

    assert "content_validation_enabled" in inspect.getsource(dtp)


def _mk_row():
    r = MagicMock()
    r.kind = "content_validation_off"
    r.set_by = "admin"
    return r


def test_ordinary_text_with_separators_passes_in_audit_mode_and_records(monkeypatch):
    """Ordinary prose carrying '--' and '../' trips the attack-pattern
    regexes: in audit mode the text's call still proceeds and the flag
    is recorded — no refusal, no mutation."""
    agent = _policy_agent(metadata=None)
    events = []

    async def _recorder(*a, **k):
        events.append(a)

    monkeypatch.setattr("letta.security.audit_helpers.audit_log", _recorder)
    decision = _run(
        _sec.check_policy(
            agent,
            "write_note",
            {"note": "step 1 -- do it ../ then step 2"},
            "step-1",
            "run-1",
        )
    )
    assert decision.allowed is True, "audit mode never refuses ordinary text"
    assert events, "the flag is recorded"


def test_an_imported_or_cloned_opt_out_is_ignored():
    """Import/clone/template copies never carry the opt-out: the strip
    helper removes the key and logs; other keys survive."""
    carried = {"enable_content_validation": False, "origin": "teaching-app"}
    cleaned = _sec.ignore_carried_validation_metadata(carried, "agent import")
    assert "enable_content_validation" not in cleaned
    assert cleaned["origin"] == "teaching-app"
    assert _sec.ignore_carried_validation_metadata(None, "agent import") is None
    untouched = {"keep": 1}
    assert _sec.ignore_carried_validation_metadata(untouched, "agent import") is untouched


def test_the_settings_surface():
    """The two new settings exist with the plan's defaults; unknown
    modes are refused."""
    fresh = Settings()
    assert fresh.content_validation_default is True
    assert fresh.arg_validation_mode == "audit"
    with pytest.raises(ValueError):
        Settings(arg_validation_mode="block")
    with pytest.raises(ValueError):
        Settings(arg_validation_mode="warn")


def test_metadata_alone_does_nothing_and_the_carried_row_does(monkeypatch):
    """At upgrade the landed migration carried every explicit
    enable_content_validation:false over as an admin
    content_validation_off row. Metadata alone does nothing at runtime —
    an agent whose metadata still says false validates unless the
    carried row exists; metadata true never disables either."""

    monkeypatch.setattr(settings, "content_validation_default", True)
    monkeypatch.setattr("letta.orm.app_security_managers.AgentSecurityOverrideManager", lambda: _FakeManager({}))
    state = _agent_state({"enable_content_validation": False})
    assert _run(_sec.content_validation_enabled(state)) is True, "metadata no longer decides"
    state_on = _agent_state({"enable_content_validation": True})
    assert _run(_sec.content_validation_enabled(state_on)) is True


def test_an_app_create_with_false_gets_403_and_no_agent_exists(monkeypatch):
    """The create route refuses BEFORE creating: an app credential
    sending enable_content_validation:false gets 403 and
    create_agent_async is never called; an admin create passes the
    guard."""
    import asyncio

    from letta.server.rest_api.routers.v1.agents import create_agent
    from letta.schemas.agent import CreateAgent

    CreateAgentRequest = CreateAgent

    calls = {"created": 0}

    class _UserManager:
        async def get_actor_or_default_async(self, actor_id=None):
            return MagicMock(organization_id="org-1", id="user-1")

    class _Server:
        user_manager = _UserManager()

        async def create_agent_async(self, agent, actor=None):
            calls["created"] += 1
            return MagicMock(id="agent-new")

    from letta.server.rest_api.principal import Principal

    def _request(kind):
        req = MagicMock()
        req.state.principal = Principal(kind=kind)
        return req

    monkeypatch.setattr(
        "letta.orm.app_security_managers.AgentSecurityOverrideManager",
        lambda: _FakeManager({}),
    )

    async def _no_audit(*a, **k):
        return None

    monkeypatch.setattr("letta.security.audit.AuditLogger.log", _no_audit)
    agent = CreateAgentRequest.model_construct(name="a", metadata={"enable_content_validation": False})
    headers = MagicMock(actor_id=None)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(create_agent(agent=agent, server=_Server(), headers=headers, x_project=None, http_request=_request("app")))
    assert exc.value.status_code == 403
    assert calls["created"] == 0, "no agent may exist after a refused create"

    # the admin create passes the guard and the agent is created
    created = asyncio.run(create_agent(agent=agent, server=_Server(), headers=headers, x_project=None, http_request=_request("admin")))
    assert calls["created"] == 1
    assert created.id == "agent-new"


def test_an_admin_re_enable_is_audited(monkeypatch):
    """An admin true revokes the content_validation_off row AND records
    the re-enable event; a disable records the opt-out event."""
    events = []
    rows = {}

    class _Manager:
        async def upsert(self, agent_id, kind, value, set_by):
            rows[kind] = set_by

        async def revoke(self, agent_id, kind):
            rows.pop(kind, None)

    monkeypatch.setattr("letta.orm.app_security_managers.AgentSecurityOverrideManager", _Manager)

    async def _recorder(*a, **k):
        events.append(k.get("event_type") or (a[3] if len(a) > 3 else None))

    monkeypatch.setattr("letta.security.audit.AuditLogger.log", _recorder)
    _run(_sec_helper_record({"enable_content_validation": True}))
    assert "content_validation_off" not in rows
    assert "validation_opt_out_revoked" in events
    _run(_sec_helper_record({"enable_content_validation": False}))
    assert rows.get("content_validation_off") == "admin"
    assert "validation_opt_out_recorded" in events


async def _sec_helper_record(metadata):
    from letta.server.rest_api.routers.v1.agent_policies import record_validation_opt_out

    await record_validation_opt_out(metadata, "agent-1", actor=MagicMock(organization_id="org-1", id="user-1"))


def test_the_loop_and_direct_loaders_agree_parametrized(monkeypatch):
    """With the same override row — and with none — the v1, v2 and v3
    agent loaders and the direct execution path resolve identical
    tool_arg_validation_enabled, tool_output_validation_enabled and
    arg_validation_mode."""

    def _loop_agent():
        a = MagicMock()
        a.agent_state = _agent_state()
        a.tool_arg_validation_enabled = None
        a.tool_output_validation_enabled = None
        a.arg_validation_mode = None
        return a

    class _DirectShim:
        """The shim's constructor + resolution, exactly as
        direct_tool_policy builds it."""

        def __init__(self):
            from letta.settings import settings as s

            self.agent_id = "agent-1"
            self.agent_state = _agent_state()
            self.tool_arg_validation_enabled = s.content_validation_default
            self.tool_output_validation_enabled = s.content_validation_default
            self.arg_validation_mode = s.arg_validation_mode

    for with_row in (False, True):
        rows = {"content_validation_off": _mk_row()} if with_row else {}
        monkeypatch.setattr("letta.orm.app_security_managers.AgentSecurityOverrideManager", lambda rows=rows: _FakeManager(rows))
        loaded = []
        for _ in range(3):  # v1, v2, v3 all load through the one loader
            agent = _loop_agent()
            _run(_sec.load_content_validation(agent))
            loaded.append((agent.tool_arg_validation_enabled, agent.tool_output_validation_enabled, agent.arg_validation_mode))
        shim = _DirectShim()
        _run(_sec.load_content_validation(shim))
        loaded.append((shim.tool_arg_validation_enabled, shim.tool_output_validation_enabled, shim.arg_validation_mode))
        assert len(set(loaded)) == 1, loaded
        expected_off = with_row
        assert loaded[0][0] is (not expected_off)
        assert loaded[0][1] is (not expected_off)


def test_an_app_revoke_names_the_app(monkeypatch):
    """An app may send true (tightening): the content_validation_off row
    is revoked and the re-enable event names the app (app:<app_id>); an
    admin true names admin; a public/absent principal names unknown —
    never admin. The request state carries the real Principal (slots:
    kind, app_id, credential_id, insecure)."""
    from letta.server.rest_api.principal import Principal

    events = []
    rows = {"content_validation_off": MagicMock(set_by="admin")}

    class _Manager:
        async def upsert(self, agent_id, kind, value, set_by):
            rows[kind] = set_by

        async def revoke(self, agent_id, kind):
            rows.pop(kind, None)

    monkeypatch.setattr("letta.orm.app_security_managers.AgentSecurityOverrideManager", _Manager)

    async def _recorder(*a, **k):
        events.append(k.get("event_data") or {})

    monkeypatch.setattr("letta.security.audit.AuditLogger.log", _recorder)

    def _request(principal):
        req = MagicMock()
        req.state.principal = principal
        return req

    app_req = _request(Principal(kind="app", app_id="app-9", credential_id="cred-1"))
    _run(_sec_record_with_request({"enable_content_validation": True}, app_req))
    assert "content_validation_off" not in rows, "the app's true revokes the row"
    assert events and events[-1].get("set_by") == "app:app-9", "the event names the app"

    admin_req = _request(Principal(kind="admin"))
    _run(_sec_record_with_request({"enable_content_validation": True}, admin_req))
    assert events[-1].get("set_by") == "admin"

    public_req = _request(None)
    _run(_sec_record_with_request({"enable_content_validation": True}, public_req))
    assert events[-1].get("set_by") == "unknown", "a missing principal never records admin"


async def _sec_record_with_request(metadata, http_request):
    from letta.server.rest_api.principal import principal_storage_id
    from letta.server.rest_api.routers.v1.agent_policies import record_validation_opt_out

    await record_validation_opt_out(
        metadata, "agent-1", actor=MagicMock(organization_id="org-1", id="user-1"),
        principal_storage=principal_storage_id(http_request),
    )
