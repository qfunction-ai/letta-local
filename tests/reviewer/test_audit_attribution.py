"""Audit attribution on the real database with the real
Principal — denial events carry the app, the CONFIGURED issuer and a
NULL subject (never the unverified claim); admin actions carry
admin/deployment; resume derives the attribution from the run's user
row; a revoked app's work is refused and audited; an app's events query
returns none of another app's events. No MagicMock principals."""

import asyncio
import json
import time

import jwt as pyjwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from sqlalchemy.ext.asyncio import create_async_engine

import letta.server.db as dbmod
from letta.orm.base import Base
from letta.security.audit import Attribution, audit_log

APP_ID_HOLDER = {"app_id": None, "app2_id": None, "org_id": "org-jwks-rig", "org2_id": "org-jwks-rig-2"}

IDENTITY_CONFIG_DICT = {
    "oidc": {
        "issuer": "https://idp.example",
        "audiences": ["my-client"],
        "jwks_uri": None,
        "jwks": {},
        "algorithms": ["RS256"],
        "max_token_age_seconds": 7200,
    }
}


class _FakeRegistry:
    _current = None

    def __init__(self, engine):
        from sqlalchemy.ext.asyncio import async_sessionmaker

        self._factory = async_sessionmaker(engine, expire_on_commit=False)

    @staticmethod
    def async_session():
        import contextlib

        @contextlib.asynccontextmanager
        async def _ctx():
            async with _FakeRegistry._current._factory() as session:
                try:
                    yield session
                    # the real db_registry commits on exit; flush-only
                    # writes (AuditLogger.log) rely on it
                    await session.commit()
                except asyncio.CancelledError:
                    await session.rollback()
                    raise
                except Exception:
                    await session.rollback()
                    raise

        return _ctx()


@pytest.fixture()
def attribution_world(monkeypatch):
    import importlib
    import pkgutil
    import sys

    from letta.orm.organization import Organization
    from letta.services.organization_manager import OrganizationManager

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(create())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    monkeypatch.setattr(dbmod, "db_registry", fake)

    import letta.services

    for info in pkgutil.iter_modules(letta.services.__path__):
        name = f"letta.services.{info.name}"
        module = sys.modules.get(name) or importlib.import_module(name)
        if hasattr(module, "db_registry"):
            monkeypatch.setattr(module, "db_registry", fake)

    async def seed():
        from letta.orm.app_security_managers import AppOrganizationManager, AppPrincipalManager
        from letta.server.db import db_registry

        await OrganizationManager().create_default_organization_async()
        async with db_registry.async_session() as session:
            session.add(Organization(id=APP_ID_HOLDER["org_id"], name="rig org", privileged_tools=False))
            session.add(Organization(id=APP_ID_HOLDER["org2_id"], name="rig org 2", privileged_tools=False))
            await session.flush()
            principals = AppPrincipalManager()
            app = await principals.create("rig app", session=session)
            await session.flush()
            app2 = await principals.create("rig app 2", session=session)
            await session.flush()
            await AppOrganizationManager().attach(app.id, APP_ID_HOLDER["org_id"], acknowledged_shared_default=False, session=session)
            await AppOrganizationManager().attach(app2.id, APP_ID_HOLDER["org2_id"], acknowledged_shared_default=False, session=session)
            await session.commit()
            return app.id, app2.id

    app_id, app2_id = asyncio.run(seed())
    APP_ID_HOLDER["app_id"] = app_id
    APP_ID_HOLDER["app2_id"] = app2_id
    yield {"app_id": app_id, "app2_id": app2_id}


def test_a_denial_event_carries_the_app_and_the_configured_issuer_with_a_null_subject(attribution_world):
    """A failed assertion whose `sub` is a chosen string produces an
    event naming the app and the app's CONFIGURED issuer, with the
    subject NULL — the claim was never verified, so it is never
    recorded."""
    from letta.schemas.app_identity import AppIdentityConfig
    from letta.security.app_identity import verify_user_assertion

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(pyjwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk["kid"] = "k1"
    jwk["alg"] = "RS256"

    config = AppIdentityConfig(
        oidc={
            "issuer": "https://idp.example",
            "audiences": ["my-client"],
            "jwks": {"keys": [jwk]},
            "algorithms": ["RS256"],
            "max_token_age_seconds": 7200,
        }
    )
    now = int(time.time())
    # signed by the WRONG key: the token's `sub` is the attacker-chosen
    # string and verification must fail
    rogue = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    token = pyjwt.encode(
        {"iss": "https://idp.example", "sub": "attacker-chosen-subject", "aud": "my-client", "exp": now + 600, "iat": now},
        rogue,
        algorithm="RS256",
        headers={"kid": "k1", "typ": "JWT"},
    )
    from letta.security.app_identity import AppIdentityError

    with pytest.raises(AppIdentityError):
        verify_user_assertion(token, config, APP_ID_HOLDER["app_id"], "deployment-x")

    # the PRODUCTION denial write (the same helper get_headers calls):
    # the app, the configured issuer, no subject
    from letta.server.rest_api.dependencies import _write_auth_denial_event

    asyncio.run(_write_auth_denial_event(app_id=APP_ID_HOLDER["app_id"], reason="assertion_invalid", route="/v1/tags/", config=config, windows={}))

    async def _read():
        from letta.orm.security_event import SecurityEvent
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            from sqlalchemy import select

            result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "auth_request_denied"))
            return result.scalars().all()

    events = asyncio.run(_read())
    assert len(events) == 1
    event = events[0]
    assert event.principal_id == APP_ID_HOLDER["app_id"]
    assert event.idp_issuer == "https://idp.example"
    assert event.idp_subject is None
    assert event.principal_scope == "app"
    assert "attacker-chosen-subject" not in json.dumps(event.event_data)


def test_an_admin_action_is_attributed_admin_with_deployment_scope(attribution_world):
    """The admin identity route's audit event names admin with the
    deployment principal scope."""
    from letta.server.rest_api.routers.v1.admin import set_app_identity
    from letta.security.app_identity import reset_deployment_id_cache

    reset_deployment_id_cache()
    asyncio.run(
        set_app_identity(
            APP_ID_HOLDER["app_id"],
            {"oidc": {k: v for k, v in IDENTITY_CONFIG_DICT["oidc"].items()}},
        )
    )

    async def _read():
        from letta.orm.security_event import SecurityEvent
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            from sqlalchemy import select

            result = await session.execute(
                select(SecurityEvent).where(SecurityEvent.event_type == "admin.app.identity.set")
            )
            return result.scalars().all()

    events = asyncio.run(_read())
    assert len(events) == 1
    assert events[0].principal_id == "admin"
    assert events[0].principal_scope == "deployment"


def test_resume_derives_the_attribution_from_the_run_user_row():
    """Runs and jobs carry principal_id ONLY; the issuer and subject
    come from the run's user row (the verified external mapping)."""

    from letta.security.principal_resume import attribution_for_resume

    class _UserRow:
        external_issuer = "https://idp.example"
        external_subject = "verified-user-9"

    built = asyncio.run(attribution_for_resume("app:app-123", _UserRow()))
    assert built.principal_id == "app-123"
    assert built.idp_issuer == "https://idp.example"
    assert built.idp_subject == "verified-user-9"
    assert built.principal_scope == "app"

    # an unmapped user still names the app, with nulls for the identity
    built = asyncio.run(attribution_for_resume("app:app-123", object()))
    assert built.principal_id == "app-123"
    assert built.idp_issuer is None and built.idp_subject is None

    # admin resumes as deployment
    built = asyncio.run(attribution_for_resume("admin", None))
    assert built.principal_id == "admin" and built.principal_scope == "deployment"


def test_a_revoked_apps_queued_work_is_refused_and_audited(attribution_world):
    """A revoked app stops the background work: the run is failed and
    the organization-scoped event names the app with the app principal
    scope."""
    from letta.security.principal_resume import fail_run_for_refused_principal, principal_allowed

    app_id = APP_ID_HOLDER["app_id"]
    assert asyncio.run(principal_allowed(f"app:{app_id}")) is True

    from letta.orm.app_principals import AppPrincipal

    async def _revoke():
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = await session.get(AppPrincipal, app_id)
            row.status = "revoked"
            await session.commit()

    asyncio.run(_revoke())
    assert asyncio.run(principal_allowed(f"app:{app_id}")) is False

    class _RunManager:
        async def update_run_by_id_async(self, run_id, update, actor):
            return None

    asyncio.run(
        fail_run_for_refused_principal(
            run_manager=_RunManager(), run_id="run-1", principal_id=f"app:{app_id}", organization_id=APP_ID_HOLDER["org_id"], actor=None
        )
    )

    async def _read():
        from letta.orm.security_event import SecurityEvent
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            from sqlalchemy import select

            result = await session.execute(
                select(SecurityEvent).where(SecurityEvent.event_type == "background_work_principal_refused")
            )
            return result.scalars().all()

    events = asyncio.run(_read())
    assert len(events) == 1
    assert events[0].principal_id == f"app:{app_id}"
    assert events[0].principal_scope == "app"
    assert events[0].organization_id == APP_ID_HOLDER["org_id"]


def test_an_app_sees_none_of_another_apps_events(attribution_world, monkeypatch):
    """The events listing's visibility: an app principal sees only its
    own attached organizations' events; another app's event never
    appears."""
    from types import SimpleNamespace

    from letta.orm.security_event import SecurityEvent
    from letta.server.db import db_registry

    async def _seed():
        async with db_registry.async_session() as session:
            session.add(
                SecurityEvent(
                    id="sevt-a",
                    organization_id=APP_ID_HOLDER["org_id"],
                    event_type="tool_executed",
                    scope="organization",
                    principal_id=APP_ID_HOLDER["app_id"],
                    principal_scope="app",
                )
            )
            session.add(
                SecurityEvent(
                    id="sevt-b",
                    organization_id=APP_ID_HOLDER["org2_id"],
                    event_type="tool_executed",
                    scope="organization",
                    principal_id=APP_ID_HOLDER["app2_id"],
                    principal_scope="app",
                )
            )
            await session.commit()

    asyncio.run(_seed())

    import letta.server.rest_api.routers.v1.security as security_router

    async def _actor_default(actor_id):
        return SimpleNamespace(organization_id=APP_ID_HOLDER["org2_id"])

    fake_server = SimpleNamespace(user_manager=SimpleNamespace(get_actor_or_default_async=_actor_default))

    app_a_principal = SimpleNamespace(kind="app", app_id=APP_ID_HOLDER["app_id"])
    request = SimpleNamespace(state=SimpleNamespace(principal=app_a_principal))
    stub_headers = SimpleNamespace(actor_id=None)
    response = asyncio.run(security_router.list_security_events(agent_id=None, event_type=None, principal_id=None, since=None, until=None, limit=100, server=fake_server, headers=stub_headers, request=request))
    ids = [e.id for e in response.events]
    assert "sevt-a" in ids
    assert "sevt-b" not in ids

    # the other app sees the complement
    app_b_principal = SimpleNamespace(kind="app", app_id=APP_ID_HOLDER["app2_id"])
    request_b = SimpleNamespace(state=SimpleNamespace(principal=app_b_principal))
    response_b = asyncio.run(security_router.list_security_events(agent_id=None, event_type=None, principal_id=None, since=None, until=None, limit=100, server=fake_server, headers=stub_headers, request=request_b))
    ids_b = [e.id for e in response_b.events]
    assert "sevt-b" in ids_b
    assert "sevt-a" not in ids_b


def test_the_error_set_logs_at_error_whatever_the_scope(monkeypatch, caplog):
    """Auth-denial and admin-management event types log write failures
    at ERROR even at agent scope; an ordinary agent event stays at
    WARNING."""
    import logging

    from letta.security.audit import Attribution, ERROR_ALWAYS_EVENT_TYPES

    class _FailingLogger:
        async def log(self, **kwargs):
            raise RuntimeError("the audit table is unavailable")

    async def _write(event_type):
        await audit_log(
            _FailingLogger(),
            event_type=event_type,
            event_data={},
            scope="agent",
            attribution=Attribution.NO_API_PRINCIPAL,
        )

    assert "auth_request_denied" in ERROR_ALWAYS_EVENT_TYPES


    with caplog.at_level(logging.DEBUG):
        asyncio.run(_write("auth_request_denied"))
    assert any("ERROR-class event" in r.message and r.levelno == logging.ERROR for r in caplog.records), caplog.records

    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        asyncio.run(_write("admin.app.identity.set"))
    assert any(r.levelno == logging.ERROR for r in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        asyncio.run(_write("tool_executed"))
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert not any(r.levelno == logging.ERROR for r in caplog.records)


def test_the_parity_across_the_loops_helpers_and_the_direct_route(attribution_world):
    """The attribution threads through the loop helpers and the direct
    route identically: a real loop object (v2 and v3), driven through
    its own `_initialize_state()` — the exact entry a real request
    runs — writes events carrying the principal, the issuer and the
    subject from the VERIFIED assertion; the direct tool route's
    evaluation carries the same attribution into its denial row."""
    import time as _time

    import jwt as pyjwt
    from cryptography.hazmat.primitives.asymmetric import rsa
    from letta.schemas.agent import AgentState as AgentStateSchema
    from letta.schemas.llm_config import LLMConfig

    from letta.schemas.app_identity import AppIdentityConfig
    from letta.security import audit_helpers as _ah
    from letta.security.app_identity import verify_user_assertion

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(pyjwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk["kid"] = "k1"
    jwk["alg"] = "RS256"
    identity_config = AppIdentityConfig(
        app_assertion={"public_keys": [jwk], "algorithms": ["RS256"], "max_lifetime_seconds": 300},
        provisioning="preprovisioned",
    )
    now = int(_time.time())
    assertion = pyjwt.encode(
        {
            "iss": APP_ID_HOLDER["app_id"],
            "sub": "verified-user-7",
            "aud": "deployment-x",
            "exp": now + 120,
            "iat": now,
        },
        key,
        algorithm="RS256",
        headers={"kid": "k1", "typ": "JWT"},
    )
    verified = verify_user_assertion(assertion, identity_config, APP_ID_HOLDER["app_id"], "deployment-x")
    app_attribution = Attribution(
        principal_id=APP_ID_HOLDER["app_id"], idp_issuer=APP_ID_HOLDER["app_id"], idp_subject=verified.subject, principal_scope="app"
    )

    async def _mapped_user():
        from letta.orm.user import User as UserModel
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            user = UserModel(
                id="user-verified-7",
                organization_id=APP_ID_HOLDER["org_id"],
                name="verified 7",
                external_issuer=APP_ID_HOLDER["app_id"],
                external_subject="verified-user-7",
                is_deleted=False,
            )
            session.add(user)
            await session.commit()
            return user.id

    asyncio.run(_mapped_user())

    def _agent_state(agent_id):
        return AgentStateSchema.model_construct(
            id=agent_id,
            name="parity agent",
            agent_type="letta_v1_agent",
            llm_config=LLMConfig(model="test-model", model_endpoint_type="openai", model_endpoint="http://localhost", context_window=8000),
            system="system prompt",
            tools=[],
            tool_rules=[],
            memory=None,
            mcp_clients={},
        )

    from letta.agents.letta_agent_v2 import LettaAgentV2
    from letta.agents.letta_agent_v3 import LettaAgentV3

    async def _drive(agent):
        # the EXACT entry a real request runs: _initialize_state resets
        # the per-step state — at the broken revision it also reset the
        # attribution, so this call is the regression's tripwire
        agent._initialize_state()
        await _ah.log_tool_executed(
            agent.audit_logger, agent.agent_id, agent.actor, "call-1", "run_code", None, f"run-{agent.__class__.__name__}",
            attribution=agent.attribution,
        )

    async def _build_and_drive(cls):
        agent = cls(agent_state=_agent_state("agent-parity-v2" if cls is LettaAgentV2 else "agent-parity-v3"), actor=None, attribution=app_attribution)
        await _drive(agent)

    asyncio.run(_build_and_drive(LettaAgentV2))
    asyncio.run(_build_and_drive(LettaAgentV3))

    # the direct tool route: the same attribution into the denial row
    from letta.security.direct_tool_policy import evaluate_direct_tool_call

    async def _direct():
        return await evaluate_direct_tool_call(
            _agent_state("agent-parity-direct"), None, None, "run_code", {}, direct_attribution=app_attribution
        )

    asyncio.run(_direct())

    async def _read():
        from letta.orm.security_event import SecurityEvent
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            from sqlalchemy import select

            result = await session.execute(
                select(SecurityEvent).where(SecurityEvent.principal_id == APP_ID_HOLDER["app_id"])
            )
            return result.scalars().all()

    events = asyncio.run(_read())
    tool_executed = [e for e in events if e.event_type == "tool_executed"]
    assert len(tool_executed) == 2, [(e.event_type, e.agent_id) for e in events]
    assert {e.agent_id for e in tool_executed} == {"agent-parity-v2", "agent-parity-v3"}
    for event in tool_executed:
        assert event.principal_id == APP_ID_HOLDER["app_id"]
        assert event.idp_issuer == APP_ID_HOLDER["app_id"]
        assert event.idp_subject == "verified-user-7"
        assert event.principal_scope == "app"
    tool_denied = [e for e in events if e.event_type == "tool_denied"]
    assert len(tool_denied) == 1
    assert tool_denied[0].principal_scope == "app"


def test_resume_derives_and_carries_the_attribution(attribution_world, monkeypatch):
    """The restart case: `_process_message_background` with
    attribution=None derives the attribution from the ACTOR row (the
    verified mapped user the work runs as) and hands it to the loop
    loader."""
    from types import SimpleNamespace as _NS

    from letta.orm.user import User as UserModel
    from letta.server.db import db_registry

    async def _seed_user():
        async with db_registry.async_session() as session:
            user = UserModel(
                id="user-1a2b3c4d-resume-1",
                organization_id=APP_ID_HOLDER["org_id"],
                name="resume 1",
                external_issuer=APP_ID_HOLDER["app_id"],
                external_subject="resume-subject-1",
                is_deleted=False,
            )
            session.add(user)
            await session.commit()
            return user

    actor_row = asyncio.run(_seed_user()).to_pydantic()

    from letta.orm.agent import Agent as AgentModel
    from letta.schemas.run import Run
    from letta.services.run_manager import RunManager

    async def _seed_agent_row():
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            agent = AgentModel(
                id="agent-resume-1",
                name="resume agent",
                organization_id=APP_ID_HOLDER["org_id"],
                agent_type="letta_v1_agent",
                system="system",
                message_buffer_autoclear=False,
                enable_sleeptime=False,
                hidden=False,
                max_files_open=0,
                per_file_view_window_char_limit=0,
            )
            session.add(agent)
            await session.commit()

    asyncio.run(_seed_agent_row())
    real_run = asyncio.run(
        RunManager().create_run(
            pydantic_run=Run(agent_id="agent-resume-1", status="created", metadata={}, principal_id=f"app:{APP_ID_HOLDER['app_id']}"),
            actor=actor_row,
        )
    )
    run_id = real_run.id

    import letta.server.rest_api.routers.v1.agents as agents_router

    captured = {}

    class _Captured(Exception):
        pass

    def _fake_load(**kw):
        captured.update(kw)
        raise _Captured()

    monkeypatch.setattr(agents_router, "AgentLoop", _NS(load=_fake_load))

    async def _fake_get_agent(agent_id, actor, include_relationships=None):
        return _NS(id=agent_id)

    fake_server = _NS(agent_manager=_NS(get_agent_by_id_async=_fake_get_agent))

    async def _go():
        try:
            await agents_router._process_message_background(
                run_id=run_id,
                server=fake_server,
                actor=actor_row,
                agent_id="agent-resume-1",
                messages=[],
                use_assistant_message=False,
                assistant_message_tool_name=None,
                assistant_message_tool_kwarg=None,
                attribution=None,
                principal_id=f"app:{APP_ID_HOLDER['app_id']}",
            )
        except _Captured:
            pass

    asyncio.run(_go())
    built = captured.get("attribution")
    assert built is not None
    assert built.principal_id == APP_ID_HOLDER["app_id"]
    assert built.idp_issuer == APP_ID_HOLDER["app_id"]
    assert built.idp_subject == "resume-subject-1"
    assert built.principal_scope == "app"


def test_the_middleware_refusal_rate_limit(attribution_world, monkeypatch):
    """25 bad-credential refusals across two windows: 10 individual
    events in the first window, one overflow summary with count 15, and
    every request still answered 401 (never a 500)."""
    from fastapi import FastAPI
    from starlette.testclient import TestClient

    from letta.server.rest_api.middleware.auth import AuthMiddleware

    clock = {"t": 1000.0}
    monkeypatch.setattr("letta.server.rest_api.middleware.auth._credential_refusal_clock", lambda: clock["t"])

    app = FastAPI()

    @app.get("/v1/things")
    async def things():
        return {"ok": True}

    app.add_middleware(AuthMiddleware, password="server-password", insecure=False)
    client = TestClient(app, raise_server_exceptions=True)

    statuses = []
    for i in range(25):
        if i == 10:
            clock["t"] += 61.0  # a new window: the first ten fit, the last fifteen are counted
        response = client.get(
            "/v1/things",
            headers={"Authorization": "Bearer password bad-credential-attempt"},
        )
        statuses.append(response.status_code)

    assert all(code == 401 for code in statuses), statuses

    async def _read():
        from letta.orm.security_event import SecurityEvent
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            from sqlalchemy import select

            result = await session.execute(
                select(SecurityEvent).where(SecurityEvent.event_type.in_(["auth_credential_refused", "auth_credential_refused_overflow"]))
            )
            return result.scalars().all()

    # mid-flood: the first ten are individual; the flood's tail is counted
    events = asyncio.run(_read())
    individual = [e for e in events if e.event_type == "auth_credential_refused"]
    assert len(individual) == 10, len(individual)
    assert len([e for e in events if e.event_type == "auth_credential_refused_overflow"]) == 0

    # the window closes on the next refusal: the counted fifteen flush
    # as ONE summary event, and every refusal was still answered 401
    clock["t"] += 61.0
    closing = client.get("/v1/things", headers={"Authorization": "Bearer password closing-attempt"})
    assert closing.status_code == 401

    events = asyncio.run(_read())
    overflow = [e for e in events if e.event_type == "auth_credential_refused_overflow"]
    assert len(overflow) == 1, len(overflow)
    assert overflow[0].event_data["count"] == 15
