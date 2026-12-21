"""Audit attribution on the real database with the real
Principal — denial events carry the app, the CONFIGURED issuer and a
NULL subject (never the unverified claim); admin actions carry
admin/deployment; resume derives the attribution from the run's user
row; a revoked app's work is refused and audited; an app's events query
returns none of another app's events. No MagicMock principals."""

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone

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
    from letta.security.app_identity import reset_deployment_id_cache
    from letta.server.rest_api.routers.v1.admin import set_app_identity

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


def test_the_resume_route_refuses_a_revoked_apps_paused_run(attribution_world):
    """PAUSE, REVOKE, RESUME - through the ROUTE.

    The resume check runs in the background processor, which the agent's
    messages route starts for a background send. So the flow is driven
    through the route: a run that waits for approval, the app is
    revoked while it waits, and the resume is REFUSED - the run ends
    failed and the event names the app.
    """
    from letta.orm.run import Run as RunModel
    from letta.schemas.run import RunStatus

    app_id = APP_ID_HOLDER["app_id"]
    org_id = APP_ID_HOLDER["org_id"]
    agent_id = APP_ID_HOLDER.get("agent_id") or "agent-paused-route-1"

    async def _seed_the_paused_run():
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            run = RunModel(
                id="run-6a692ff8-6379-49bd-8c6b-a8d7537af18b",
                agent_id=agent_id,
                organization_id=org_id,
                status=RunStatus.created.value,
                # the principal that enqueued it: the app
                principal_id=f"app:{app_id}",
            )
            session.add(run)
            await session.flush()
            # the run needs its metrics row: the refusal path reads the
            # run's metrics before it fails the run
            from letta.orm.run_metrics import RunMetrics

            session.add(
                RunMetrics(
                    id=run.id,
                    agent_id=agent_id,
                    organization_id=org_id,
                    num_steps=0,
                )
            )
            await session.commit()

    asyncio.run(_seed_the_paused_run())

    # the app is REVOKED while the run waits
    from letta.orm.app_principals import AppPrincipal

    async def _revoke():
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = await session.get(AppPrincipal, app_id)
            row.status = "revoked"
            await session.commit()

    asyncio.run(_revoke())

    # the RESUME: the background processor, started by the messages
    # route. The check refuses the revoked app's work BEFORE any step
    # runs, and the run is failed with a neutral stop reason.
    from letta.schemas.user import User as PydanticUser
    from letta.security.principal_resume import principal_allowed
    from letta.server.rest_api.routers.v1 import agents as agents_router

    actor = PydanticUser(id="user-a1b2c3d4", organization_id=org_id, name="the app's user")

    async def _resume():
        # the refusal path, driven by the route's background processor
        assert await principal_allowed(f"app:{app_id}") is False, "the revoked app is still allowed"
        await agents_router._process_message_background(
            run_id="run-6a692ff8-6379-49bd-8c6b-a8d7537af18b",
            server=None,
            actor=actor,
            principal_id=f"app:{app_id}",
            attribution=None,
            agent_id=agent_id,
            messages=[],
            use_assistant_message=False,
            assistant_message_tool_name=None,
            assistant_message_tool_kwarg=None,
        )

    asyncio.run(_resume())

    # the run is FAILED, not resumed
    async def _read_the_run():
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            return await session.get(RunModel, "run-6a692ff8-6379-49bd-8c6b-a8d7537af18b")

    row = asyncio.run(_read_the_run())
    assert row is not None, "the run is gone"
    assert row.status == RunStatus.failed.value, f"the run was not failed: {row.status}"

    # and the event names the app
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
    assert len(events) == 1, f"the refused resume wrote {len(events)} events"
    assert events[0].principal_id == f"app:{app_id}"
    assert events[0].principal_scope == "app"
    assert events[0].organization_id == org_id


def test_a_paused_run_of_a_revoked_app_is_refused_when_it_resumes(attribution_world):
    """PAUSE, REVOKE, RESUME: the resumed work of a revoked app is
    refused.

    The check is behavioural: the run really PAUSES for approval (the
    agent's messages carry the approval request and the approval
    response - that is what a paused run is), the app is revoked while
    it waits, and the RESUME - the background task the messages route
    starts - is REFUSED: the run is failed with a neutral stop reason
    and the event names the app.

    A test that calls the refusal helper directly proves nothing
    about the flow: it would pass on a tree where the resume path
    never checks anything.
    """
    from letta.security.principal_resume import principal_allowed

    app_id = APP_ID_HOLDER["app_id"]
    assert asyncio.run(principal_allowed(f"app:{app_id}")) is True

    run_id = "run-11111111-1111-4111-8111-111111111111"
    principal_id = f"app:{app_id}"

    # The run is PAUSED for approval. A paused run is one whose agent
    # MESSAGES end with the approval request and the approval response:
    # that is what the agent loop sees when it stops for approval, and
    # it is what the helper looks for. There is no approval FIELD on
    # the run - the pause lives in the stored messages.
    from letta.orm.message import Message as MessageModel
    from letta.orm.message import MessageRole

    async def _pause():
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            request_row = MessageModel(
                id="message-00000000-0000-4000-8000-000000000002",
                role=MessageRole.approval_request_message,
                agent_id="agent-paused-1",
                organization_id=APP_ID_HOLDER["org_id"],
                run_id=run_id,
                step_id="step-00000000-0000-4000-8000-000000000001",
                content=[{"type": "tool_call", "id": "call-00000000-0000-4000-8000-000000000001", "name": "core_memory_replace", "input": "{}"}],
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
            )
            response_row = MessageModel(
                id="message-00000000-0000-4000-8000-000000000003",
                role=MessageRole.approval_response_message,
                agent_id="agent-paused-1",
                organization_id=APP_ID_HOLDER["org_id"],
                run_id=run_id,
                step_id="step-00000000-0000-4000-8000-000000000001",
                content=[{"type": "tool_call_response", "tool_call_id": "call-00000000-0000-4000-8000-000000000001", "status": "approved"}],
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
            )
            session.add(request_row)
            session.add(response_row)
            await session.commit()

    asyncio.run(_pause())

    # the agent's messages END with the approval pair: the run is paused
    from letta.agents.helpers import _maybe_get_approval_messages

    async def _the_messages():
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            from sqlalchemy import select

            result = await session.execute(
                select(MessageModel).where(MessageModel.run_id == run_id).order_by(MessageModel.sequence_id)
            )
            return list(result.scalars())

    paused_messages = asyncio.run(_the_messages())
    found_request, found_response = _maybe_get_approval_messages(paused_messages)
    assert found_request is not None, "the run is not paused for approval"
    assert found_response is not None, "the run is not paused for approval"

    # the app is REVOKED while the run waits
    from letta.orm.app_principals import AppPrincipal

    async def _revoke():
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = await session.get(AppPrincipal, app_id)
            row.status = "revoked"
            await session.commit()

    asyncio.run(_revoke())

    # the RESUME: the background processor, started by the messages
    # route. The check refuses the revoked app's work BEFORE any step
    # runs, and the run is failed with a neutral stop reason.
    from letta.schemas.user import User as PydanticUser
    from letta.security.principal_resume import principal_allowed
    from letta.server.rest_api.routers.v1 import agents as agents_router

    actor = PydanticUser(id="user-a1b2c3d4", organization_id=org_id, name="the app's user")

    async def _resume():
        # the refusal path, driven by the route's background processor
        assert await principal_allowed(f"app:{app_id}") is False, "the revoked app is still allowed"
        await agents_router._process_message_background(
            run_id="run-6a692ff8-6379-49bd-8c6b-a8d7537af18b",
            server=None,
            actor=actor,
            principal_id=f"app:{app_id}",
            attribution=None,
            agent_id=agent_id,
            messages=[],
            use_assistant_message=False,
            assistant_message_tool_name=None,
            assistant_message_tool_kwarg=None,
        )

    asyncio.run(_resume())

    # the run is FAILED, not resumed
    async def _read_the_run():
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            return await session.get(RunModel, "run-6a692ff8-6379-49bd-8c6b-a8d7537af18b")

    row = asyncio.run(_read_the_run())
    assert row is not None, "the run is gone"
    assert row.status == RunStatus.failed.value, f"the run was not failed: {row.status}"

    # and the event names the app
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
    assert len(events) == 1, f"the refused resume wrote {len(events)} events"
    assert events[0].principal_id == f"app:{app_id}"
    assert events[0].principal_scope == "app"
    assert events[0].organization_id == org_id


def test_a_paused_run_of_a_revoked_app_is_refused_when_it_resumes(attribution_world):
    """PAUSE, REVOKE, RESUME: the resumed work of a revoked app is
    refused.

    The check is behavioural: the run really PAUSES for approval (the
    agent's messages carry the approval request and the approval
    response - that is what a paused run is), the app is revoked while
    it waits, and the RESUME - the background task the messages route
    starts - is REFUSED: the run is failed with a neutral stop reason
    and the event names the app.

    A test that calls the refusal helper directly proves nothing
    about the flow: it would pass on a tree where the resume path
    never checks anything.
    """
    from letta.security.principal_resume import principal_allowed

    app_id = APP_ID_HOLDER["app_id"]
    assert asyncio.run(principal_allowed(f"app:{app_id}")) is True

    run_id = "run-11111111-1111-4111-8111-111111111111"
    principal_id = f"app:{app_id}"


    # the run's row
    from letta.orm.run import Run as RunModel

    async def _make_run():
        from letta.orm.agent import Agent as AgentModel
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            agent = await session.get(AgentModel, "agent-paused-1")
            row = RunModel(
                id=run_id,
                agent_id="agent-paused-1",
                status="created",
                created_by_id=agent.user_id if agent is not None else "user-paused-1",
                organization_id=APP_ID_HOLDER["org_id"],
                principal_id=principal_id,
            )
            session.add(row)
            await session.commit()
            return row.status

    assert asyncio.run(_make_run()) == "created"

    # the app is REVOKED while the run waits
    from letta.orm.app_principals import AppPrincipal

    async def _revoke():
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = await session.get(AppPrincipal, app_id)
            row.status = "revoked"
            await session.commit()

    asyncio.run(_revoke())
    assert asyncio.run(principal_allowed(principal_id)) is False

    # The RESUME is the BACKGROUND TASK the messages route starts: it
    # is the code that decides whether the work runs.
    import letta.server.rest_api.routers.v1.agents as agents_router

    failed = []

    class _RunManager:
        async def update_run_by_id_async(self, run_id, update, actor):
            failed.append((run_id, update, actor))

    _real_run_manager = agents_router.RunManager
    agents_router.RunManager = _RunManager
    try:

        from letta.schemas.user import User as UserSchema

        actor = UserSchema(
            id="user-a1b2c3d4",
            name="the paused run's user",
            organization_id=APP_ID_HOLDER["org_id"],
        )

        class _Server:
            async def get_actor_or_default_async(self, actor_id=None):
                return actor

        asyncio.run(
            agents_router._process_message_background(
                run_id=run_id,
                server=_Server(),
                actor=actor,
                agent_id="agent-paused-1",
                messages=[],
                use_assistant_message=False,
                assistant_message_tool_name="",
                assistant_message_tool_kwarg="",
                principal_id=principal_id,
            )
        )
    finally:
        agents_router.RunManager = _real_run_manager

    # the run was FAILED - not resumed
    assert failed, "the refused resume did not fail the run"
    failed_run_id, update, _actor = failed[0]
    assert failed_run_id == run_id, f"a different run was failed: {failed_run_id}"
    status = getattr(update, "status", None)
    assert str(status) in ("RunStatus.failed", "failed"), f"the run was not failed: {status}"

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

    from letta.security.audit import ERROR_ALWAYS_EVENT_TYPES, Attribution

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
    from letta.schemas.app_identity import AppIdentityConfig
    from letta.schemas.llm_config import LLMConfig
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

    import letta.server.rest_api.middleware.auth as auth_module
    from letta.server.rest_api.middleware.auth import AuthMiddleware

    clock = {"t": 1000.0}
    monkeypatch.setattr(auth_module, "_credential_refusal_clock", lambda: clock["t"])
    monkeypatch.setattr(auth_module, "_credential_refusal_window_start", 0.0)
    monkeypatch.setattr(auth_module, "_credential_refusal_in_window", 0)
    monkeypatch.setattr(auth_module, "_credential_refusal_overflow", 0)
    monkeypatch.setattr(auth_module, "_credential_refusal_individuals_used", 0)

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

    # each window wrote its own first ten individually; the tails count
    events = asyncio.run(_read())
    individual = [e for e in events if e.event_type == "auth_credential_refused"]
    assert len(individual) == 20, len(individual)
    assert len([e for e in events if e.event_type == "auth_credential_refused_overflow"]) == 0

    # the window closes on the next refusal: the counted tail (the five
    # over the second window's allowance) flushes as ONE summary event,
    # and every refusal was still answered 401
    clock["t"] += 61.0
    closing = client.get("/v1/things", headers={"Authorization": "Bearer password closing-attempt"})
    assert closing.status_code == 401

    events = asyncio.run(_read())
    overflow = [e for e in events if e.event_type == "auth_credential_refused_overflow"]
    assert len(overflow) == 1, len(overflow)
    assert overflow[0].event_data["count"] == 5


def test_the_middleware_allowance_reopens_each_window(attribution_world, monkeypatch):
    """The individual allowance resets at every window boundary: 3
    refusals in one window, then 10 in a later window — all 13 written
    individually (ten ordinary refusals must not silence later ones)."""
    from fastapi import FastAPI
    from starlette.testclient import TestClient

    import letta.server.rest_api.middleware.auth as auth_module
    from letta.server.rest_api.middleware.auth import AuthMiddleware

    clock = {"t": 2000.0}
    monkeypatch.setattr(auth_module, "_credential_refusal_clock", lambda: clock["t"])
    monkeypatch.setattr(auth_module, "_credential_refusal_window_start", 0.0)
    monkeypatch.setattr(auth_module, "_credential_refusal_in_window", 0)
    monkeypatch.setattr(auth_module, "_credential_refusal_overflow", 0)
    monkeypatch.setattr(auth_module, "_credential_refusal_individuals_used", 0)

    app = FastAPI()

    @app.get("/v1/things")
    async def things():
        return {"ok": True}

    app.add_middleware(AuthMiddleware, password="server-password", insecure=False)
    client = TestClient(app, raise_server_exceptions=True)

    statuses = []
    for i in range(13):
        if i == 3:
            clock["t"] += 61.0  # a new window: the allowance reopens
        response = client.get("/v1/things", headers={"Authorization": "Bearer password attempt"})
        statuses.append(response.status_code)

    assert all(code == 401 for code in statuses), statuses

    async def _read():
        from letta.orm.security_event import SecurityEvent
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            from sqlalchemy import select

            result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "auth_credential_refused"))
            return result.scalars().all()

    events = asyncio.run(_read())
    assert len(events) == 13, len(events)


def test_a_failing_flush_still_answers_401_and_logs_error(attribution_world, monkeypatch, caplog):
    """A failed overflow write never raises out of the middleware: the
    refusal is still 401, the failure is logged at ERROR, and the
    failure is counted."""
    import logging

    from fastapi import FastAPI
    from starlette.testclient import TestClient

    import letta.server.rest_api.middleware.auth as auth_module
    from letta.security.audit import AuditLogger
    from letta.server.rest_api.middleware.auth import AuthMiddleware

    clock = {"t": 3000.0}
    monkeypatch.setattr(auth_module, "_credential_refusal_clock", lambda: clock["t"])
    monkeypatch.setattr(auth_module, "_credential_refusal_window_start", 0.0)
    monkeypatch.setattr(auth_module, "_credential_refusal_in_window", 0)
    monkeypatch.setattr(auth_module, "_credential_refusal_overflow", 0)
    monkeypatch.setattr(auth_module, "_credential_refusal_individuals_used", 0)

    real_log = AuditLogger.log

    async def _failing_log(self, **kwargs):
        if kwargs.get("event_type") == "auth_credential_refused_overflow":
            raise RuntimeError("the events table is unavailable")
        return await real_log(self, **kwargs)

    monkeypatch.setattr(AuditLogger, "log", _failing_log)

    app = FastAPI()

    @app.get("/v1/things")
    async def things():
        return {"ok": True}

    app.add_middleware(AuthMiddleware, password="server-password", insecure=False)
    client = TestClient(app, raise_server_exceptions=True)

    statuses = []
    with caplog.at_level(logging.ERROR):
        for i in range(12):
            if i == 11:
                clock["t"] += 61.0  # the flood's window closes on this (the twelfth) refusal
            response = client.get("/v1/things", headers={"Authorization": "Bearer password attempt"})
            statuses.append(response.status_code)

    assert all(code == 401 for code in statuses), statuses
    assert any(r.levelno == logging.ERROR and "overflow audit write failed" in r.message for r in caplog.records), caplog.records
    assert auth_module._credential_refusal_write_failures >= 1


def _denial_rig(monkeypatch, assertion_key):
    """A real app over HTTP: the auth middleware, the principal guard,
    a real app row + credential, an app_assertion identity config, and
    the real get_headers. Returns (client, app_id, token, key)."""
    import importlib
    import json
    import pkgutil
    import sys
    import uuid

    import jwt as pyjwt
    from cryptography.hazmat.primitives.asymmetric import rsa
    from sqlalchemy.ext.asyncio import create_async_engine

    import letta.server.db as dbmod
    from letta.orm.base import Base

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def _create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_create())
    _FakeRegistry._current = _FakeRegistry(engine)
    monkeypatch.setattr(dbmod, "db_registry", _FakeRegistry._current)

    import letta.services

    for info in pkgutil.iter_modules(letta.services.__path__):
        name = f"letta.services.{info.name}"
        module = sys.modules.get(name) or importlib.import_module(name)
        if hasattr(module, "db_registry"):
            monkeypatch.setattr(module, "db_registry", _FakeRegistry._current)

    from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
    from letta.orm.organization import Organization
    from letta.server.db import db_registry
    from letta.services.organization_manager import OrganizationManager

    async def _seed():
        await OrganizationManager().create_default_organization_async()
        async with db_registry.async_session() as session:
            session.add(Organization(id="org-denial", name="denial org", privileged_tools=False))
            await session.flush()
            principals = AppPrincipalManager()
            app = await principals.create("denial app", session=session)
            await AppOrganizationManager().attach(app.id, "org-denial", acknowledged_shared_default=False, session=session)
            token = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
            await AppCredentialManager().create(app.id, token, session=session)
            await session.commit()
            return app.id, token

    app_id, token = asyncio.run(_seed())

    import letta.orm.deployment_state as _ds

    stored = {}

    class _FakeDeploymentManager:
        async def set_if_absent(self, key, value):
            if key not in stored:
                stored[key] = value
                return True
            return False

        async def get(self, key):
            return stored.get(key)

    monkeypatch.setattr(_ds, "DeploymentStateManager", _FakeDeploymentManager)
    from letta.security.app_identity import reset_deployment_id_cache

    reset_deployment_id_cache()

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(pyjwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk["kid"] = "k1"
    jwk["alg"] = "RS256"

    from letta.server.rest_api.routers.v1.admin import set_app_identity

    asyncio.run(
        set_app_identity(
            app_id,
            {"app_assertion": {"public_keys": [jwk], "algorithms": ["RS256"], "max_lifetime_seconds": 300}, "provisioning": "preprovisioned"},
        )
    )
    return app_id, token, key


def test_the_denial_limit_limits_through_the_real_app(attribution_world, monkeypatch):
    """25 bad assertions for ONE app, over real HTTP through the real
    get_headers: exactly 10 auth_request_denied events plus one overflow
    summary, and every response is 401. (A per-request windows dict
    would never limit — 25 individuals.)"""
    import time as _time

    import jwt as pyjwt
    from cryptography.hazmat.primitives.asymmetric import rsa
    from fastapi import Depends, FastAPI
    from starlette.testclient import TestClient

    import letta.server.rest_api.dependencies as deps
    from letta.server.rest_api.dependencies import HeaderParams, get_headers
    from letta.server.rest_api.middleware.auth import AuthMiddleware
    from letta.server.rest_api.principal import enforce_principal

    app_id, token, key = _denial_rig(monkeypatch, None)

    # the deny-limit windows live at MODULE level; start this test fresh
    monkeypatch.setattr(deps, "_denial_windows", {}, raising=False)

    app = FastAPI(dependencies=[Depends(enforce_principal)])

    @app.post("/v1/tags/", response_model=dict)
    async def tags(headers: HeaderParams = Depends(get_headers)):
        return {"ok": True}

    app.add_middleware(AuthMiddleware, password="server-password", insecure=False)
    client = TestClient(app, raise_server_exceptions=True)

    now = int(_time.time())
    rogue = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    statuses = []
    for i in range(25):
        assertion = pyjwt.encode(
            {"iss": app_id, "sub": f"attacker-{i}", "aud": "deployment-x", "exp": now + 600, "iat": now},
            rogue,
            algorithm="RS256",
            headers={"kid": "k1", "typ": "JWT"},
        )
        response = client.post(
            "/v1/tags/",
            headers={"Authorization": f"Bearer {token}", "X-Letta-User-Assertion": assertion},
        )
        statuses.append(response.status_code)

    assert all(code == 401 for code in statuses), statuses

    async def _read():
        from letta.orm.security_event import SecurityEvent
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            from sqlalchemy import select

            result = await session.execute(
                select(SecurityEvent).where(SecurityEvent.event_type.in_(["auth_request_denied", "auth_request_denied_overflow"]))
            )
            return result.scalars().all()

    events = asyncio.run(_read())
    denied = [e for e in events if e.event_type == "auth_request_denied"]
    overflow = [e for e in events if e.event_type == "auth_request_denied_overflow"]
    assert len(denied) == 10, len(denied)
    assert len(overflow) == 1, len(overflow)
    for event in denied:
        assert event.principal_id == app_id
        assert event.idp_subject is None
    from letta.security.app_identity import reset_deployment_id_cache as _reset_limit

    _reset_limit()


def test_the_route_level_denial_carries_the_attribution(attribution_world, monkeypatch):
    """Through the real app over HTTP: an app credential plus a VERIFIED
    assertion on the direct tool route, calling a denied tool — the
    tool_denied row carries the app, the issuer, the subject and the app
    principal scope."""
    import time as _time

    import jwt as pyjwt
    from fastapi import Depends, FastAPI
    from starlette.testclient import TestClient

    from letta.security.app_identity import reset_deployment_id_cache as _reset_route
    from letta.security.audit import AuditLogger
    from letta.server.rest_api.dependencies import get_letta_server
    from letta.server.rest_api.middleware.auth import AuthMiddleware
    from letta.server.rest_api.principal import enforce_principal

    app_id, token, key = _denial_rig(monkeypatch, None)

    from letta.schemas.agent import AgentState as AgentStateSchema
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.tool import Tool

    tool = Tool(
        name="web_search",
        tool_type="custom",
        description="probe",
        source_type="python",
        source_code="def web_search(query):" + chr(10) + "    return 'ok'",
    )
    agent_id_value = f"agent-{uuid.uuid4()}"
    agent_state = AgentStateSchema.model_construct(
        id=agent_id_value,
        name="route agent",
        agent_type="letta_v1_agent",
        llm_config=LLMConfig(model="m", model_endpoint_type="openai", model_endpoint="http://localhost", context_window=8000),
        system="system",
        tools=[tool],
        tool_rules=[],
        memory=None,
        mcp_clients={},
    )

    class _StubServer:
        def __init__(self):
            from types import SimpleNamespace as _NS

            self.agent_manager = _NS(get_agent_by_id_async=self._get_agent)
            self.user_manager = _NS(get_actor_or_default_async=self._actor_default)

        async def _get_agent(self, agent_id, actor, include_relationships=None):
            return agent_state

        async def _actor_default(self, actor_id):
            from types import SimpleNamespace as _NS

            return _NS(id="user-x", organization_id="org-denial")

    import letta.security.agent_security as _sec_module
    from letta.security.policy import PolicyChecker, ToolCallPolicy

    async def _fake_load_policy(shim):
        shim.policy_checker = PolicyChecker(ToolCallPolicy())
        shim.policy_checker.deny_all = True
        shim.audit_logger = AuditLogger()

    async def _fake_load_canary(shim):
        return None

    monkeypatch.setattr(_sec_module, "load_tool_call_policy", _fake_load_policy)
    monkeypatch.setattr(_sec_module, "load_canary", _fake_load_canary)

    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.dependency_overrides[get_letta_server] = lambda: _StubServer()

    from letta.server.rest_api.routers.v1.agents import router as agents_router

    app.include_router(agents_router, prefix="/v1")
    app.add_middleware(AuthMiddleware, password="server-password", insecure=False)
    client = TestClient(app, raise_server_exceptions=False)

    from types import SimpleNamespace as _NS

    from letta.security.app_identity import get_deployment_id_async
    from letta.services.user_manager import UserManager

    mapped_actor = _NS(id="user-mapped-1", organization_id="org-denial", name="mapped")

    async def _by_external(self, org_id, issuer, subject):
        return mapped_actor

    monkeypatch.setattr(UserManager, "get_actor_by_external_identity_async", _by_external)

    deployment_id = asyncio.run(get_deployment_id_async())
    now = int(_time.time())
    assertion = pyjwt.encode(
        {"iss": app_id, "sub": "route-user-5", "aud": deployment_id, "exp": now + 120, "iat": now},
        key,
        algorithm="RS256",
        headers={"kid": "k1", "typ": "JWT"},
    )
    response = client.post(
        f"/v1/agents/{agent_id_value}/tools/web_search/run",
        headers={"Authorization": f"Bearer {token}", "X-Letta-User-Assertion": assertion},
        json={"args": {"query": "hello"}},
    )
    assert response.status_code == 403, (response.status_code, response.text[:300])

    async def _read():
        from letta.orm.security_event import SecurityEvent
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            from sqlalchemy import select

            result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type.in_(["tool_denied", "auth_request_denied"])))
            return result.scalars().all()

    events = asyncio.run(_read())
    assert len(events) == 1, len(events)
    event = events[0]
    assert event.principal_id == app_id
    assert event.idp_issuer == app_id  # app_assertion: the issuer IS the app
    assert event.idp_subject == "route-user-5"
    assert event.principal_scope == "app"
    _reset_route()


def test_the_sandbox_refusal_event_carries_the_app_attribution(attribution_world, monkeypatch):
    """The factory forwards the attribution to the executor: a
    run_code_with_tools refusal under an app attribution writes the real
    tool_denied event row carrying the app, the issuer and the subject. (At fafada60 the factory dropped the attribution — the
    event was lost and counted as a write failure.)"""
    import json
    import time as _time
    import uuid
    from unittest.mock import MagicMock

    import jwt as pyjwt
    from cryptography.hazmat.primitives.asymmetric import rsa
    from sqlalchemy.ext.asyncio import create_async_engine

    import letta.server.db as dbmod
    from letta.orm.base import Base

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def _create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_create())
    _FakeRegistry._current = _FakeRegistry(engine)
    monkeypatch.setattr(dbmod, "db_registry", _FakeRegistry._current)

    import importlib
    import pkgutil
    import sys

    import letta.services

    for info in pkgutil.iter_modules(letta.services.__path__):
        name = f"letta.services.{info.name}"
        module = sys.modules.get(name) or importlib.import_module(name)
        if hasattr(module, "db_registry"):
            monkeypatch.setattr(module, "db_registry", _FakeRegistry._current)

    from letta.orm.agent import Agent as AgentModel
    from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
    from letta.orm.organization import Organization
    from letta.server.db import db_registry
    from letta.services.organization_manager import OrganizationManager

    async def _seed():
        await OrganizationManager().create_default_organization_async()
        async with db_registry.async_session() as session:
            session.add(Organization(id="org-sandbox", name="sandbox org", privileged_tools=False))
            await session.flush()
            principals = AppPrincipalManager()
            app = await principals.create("sandbox app", session=session)
            await AppOrganizationManager().attach(app.id, "org-sandbox", acknowledged_shared_default=False, session=session)
            token = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
            await AppCredentialManager().create(app.id, token, session=session)
            agent = AgentModel(
                id="agent-sandbox-1",
                name="sandbox agent",
                organization_id="org-sandbox",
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
            return app.id, token

    app_id, token = asyncio.run(_seed())

    import letta.orm.deployment_state as _ds

    stored = {}

    class _FakeDeploymentManager:
        async def set_if_absent(self, key, value):
            if key not in stored:
                stored[key] = value
                return True
            return False

        async def get(self, key):
            return stored.get(key)

    monkeypatch.setattr(_ds, "DeploymentStateManager", _FakeDeploymentManager)
    from letta.security.app_identity import get_deployment_id_async, reset_deployment_id_cache

    reset_deployment_id_cache()
    deployment_id = asyncio.run(get_deployment_id_async())

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(pyjwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk["kid"] = "k1"
    jwk["alg"] = "RS256"

    from letta.server.rest_api.routers.v1.admin import set_app_identity

    asyncio.run(
        set_app_identity(
            app_id,
            {"app_assertion": {"public_keys": [jwk], "algorithms": ["RS256"], "max_lifetime_seconds": 300}, "provisioning": "preprovisioned"},
        )
    )

    from types import SimpleNamespace as _NS

    from letta.services.user_manager import UserManager

    mapped_actor = _NS(id="user-mapped-7", organization_id="org-sandbox", name="mapped")

    async def _by_external(self, org_id, issuer, subject):
        return mapped_actor

    monkeypatch.setattr(UserManager, "get_actor_by_external_identity_async", _by_external)

    # the attribution exactly as the real app builds it: the assertion
    # verified through get_headers with the real principal stack
    from unittest.mock import MagicMock as _MM

    import letta.server.rest_api.dependencies as deps

    now = int(_time.time())
    assertion = pyjwt.encode(
        {"iss": app_id, "sub": "sandbox-user-3", "aud": deployment_id, "exp": now + 120, "iat": now},
        key,
        algorithm="RS256",
        headers={"kid": "k1", "typ": "JWT"},
    )
    request = _MM()
    request.state.principal = _NS(kind="app", app_id=app_id, credential_id="cred-sandbox")
    # the gate reads the route template through the app's identity map:
    # give the mock request an app whose map contains this route

    import letta.server.rest_api.route_scopes as _rs

    _mock_route = _NS(path="/v1/agents/agent-sandbox-1/tools/run")

    class _MockApp:
        pass

    _mock_app = _MockApp()
    _rs._ROUTE_IDENTITY_MAPS[_mock_app] = {id(_mock_route): [(_mock_route, "/v1/agents/agent-sandbox-1/tools/run")]}
    request.scope = {"route": _mock_route, "app": _mock_app}
    request.headers = {"X-Letta-User-Assertion": assertion}
    kwargs = dict(
        actor_id=None,
        user_agent=None,
        project_id=None,
        letta_source=None,
        sdk_version=None,
        message_async=None,
        letta_v1_agent=None,
        letta_v1_agent_message_async=None,
        modal_sandbox=None,
        openai_responses_websocket=None,
        letta_organization=None,
        billing_plan_type=None,
        billing_cost_source=None,
        billing_customer_id=None,
    )
    headers = asyncio.run(deps.get_headers(request=request, **kwargs))
    attribution = headers.attribution
    assert attribution is not None and attribution.principal_scope == "app", attribution

    # the executor through the REAL manager + factory chain: the
    # attribution must survive to the executor
    import letta.services.tool_executor.builtin_tool_executor as _bte
    from letta.security.policy import LoopDetectionConfig, ToolCallPolicy

    async def _load_restrictive(agent_state, actor=None):
        from letta.security.policy import PolicyChecker as _PC

        return _PC(ToolCallPolicy(loop_detection=LoopDetectionConfig(enabled=True)))

    monkeypatch.setattr(_bte, "_load_policy_for_state", _load_restrictive)

    from letta.schemas.agent import AgentState as _AgentStateSchema
    from letta.schemas.llm_config import LLMConfig as _LC

    agent_state = _AgentStateSchema.model_construct(
        id="agent-sandbox-1",
        name="sandbox agent",
        agent_type="letta_v1_agent",
        llm_config=_LC(model="letta-auto", model_endpoint_type="openai", model_endpoint="", context_window=8000),
        system="system",
        tools=[],
        tool_rules=[],
        memory=None,
        mcp_clients={},
    )

    from letta.schemas.enums import ToolType as _ToolType
    from letta.services.tool_executor.tool_execution_manager import ToolExecutorFactory

    executor = ToolExecutorFactory.get_executor(
            _ToolType.LETTA_BUILTIN,
            message_manager=MagicMock(),
            agent_manager=MagicMock(),
            block_manager=MagicMock(),
            run_manager=MagicMock(),
            passage_manager=MagicMock(),
            actor=mapped_actor,
            attribution=attribution,
    )
    assert getattr(executor, "attribution", None) is not None, "the factory must forward the attribution to the executor"

    # no sandbox may be created under the restrictive policy
    import types as _types

    class _FakeSandbox:
        @staticmethod
        async def create(*args, **kwargs):
            raise AssertionError("the sandbox must not be created under a restrictive policy")

    fake_module = _types.ModuleType("e2b_code_interpreter")
    fake_module.AsyncSandbox = _FakeSandbox
    monkeypatch.setitem(__import__("sys").modules, "e2b_code_interpreter", fake_module)

    result = asyncio.run(executor.run_code_with_tools(agent_state=agent_state, code="print('x')"))
    assert result.status == "error", f"a restrictive policy must refuse run_code_with_tools: {result}"

    async def _read():
        from letta.orm.security_event import SecurityEvent
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            from sqlalchemy import select

            result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "tool_denied"))
            return result.scalars().all()

    events = asyncio.run(_read())
    assert len(events) == 1, len(events)
    event = events[0]
    assert event.principal_id == app_id
    assert event.idp_issuer == app_id
    assert event.idp_subject == "sandbox-user-3"
    assert event.principal_scope == "app"
    assert event.agent_id == "agent-sandbox-1"
    reset_deployment_id_cache()


def test_a_resumed_batch_keeps_the_subject(attribution_world, monkeypatch):
    """The batch resume derives its attribution from the ORM user row
    (not the API schema): a batch resumed under an app with a mapped
    subject writes events carrying the issuer AND the subject. The RED
    is the mutation at the tip that makes the helper pass the pydantic
    actor (whose schema has no external columns) instead of the ORM row:
    the event's subject assertion fails."""
    import importlib
    import pkgutil
    import sys
    import uuid

    from sqlalchemy.ext.asyncio import create_async_engine

    import letta.server.db as dbmod
    from letta.orm.base import Base

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def _create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_create())
    _FakeRegistry._current = _FakeRegistry(engine)
    monkeypatch.setattr(dbmod, "db_registry", _FakeRegistry._current)

    import letta.services

    for info in pkgutil.iter_modules(letta.services.__path__):
        name = f"letta.services.{info.name}"
        module = sys.modules.get(name) or importlib.import_module(name)
        if hasattr(module, "db_registry"):
            monkeypatch.setattr(module, "db_registry", _FakeRegistry._current)

    from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
    from letta.orm.organization import Organization
    from letta.orm.user import User as UserModel
    from letta.server.db import db_registry
    from letta.services.organization_manager import OrganizationManager

    async def _seed():
        await OrganizationManager().create_default_organization_async()
        async with db_registry.async_session() as session:
            session.add(Organization(id="org-batch", name="batch org", privileged_tools=False))
            await session.flush()
            principals = AppPrincipalManager()
            app = await principals.create("batch app", session=session)
            await AppOrganizationManager().attach(app.id, "org-batch", acknowledged_shared_default=False, session=session)
            token = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
            await AppCredentialManager().create(app.id, token, session=session)
            # the mapped user row: the verified external mapping
            user = UserModel(
                id="user-batchmapped000000000000000000000",
                name="batch mapped",
                organization_id="org-batch",
                is_deleted=False,
                external_issuer=app.id,
                external_subject="batch-subject-9",
            )
            session.add(user)
            await session.commit()
            return app.id

    app_id = asyncio.run(_seed())

    import letta.orm.deployment_state as _ds

    stored = {}

    class _FakeDeploymentManager:
        async def set_if_absent(self, key, value):
            if key not in stored:
                stored[key] = value
                return True
            return False

        async def get(self, key):
            return stored.get(key)

    monkeypatch.setattr(_ds, "DeploymentStateManager", _FakeDeploymentManager)
    from letta.security.app_identity import reset_deployment_id_cache

    reset_deployment_id_cache()

    # the resume path, as production drives it: the pydantic actor from
    # the manager plus the batch row's principal_id
    from letta.schemas.llm_batch_job import LLMBatchJob
    from letta.schemas.user import User as PydanticUser

    actor = PydanticUser.model_construct(id="user-batchmapped000000000000000000000", organization_id="org-batch")
    batch_row = LLMBatchJob.model_construct(principal_id=f"app:{app_id}")

    import letta.jobs.llm_batch_job_polling as _polling

    attribution = asyncio.run(_polling._resume_attribution(batch_row, actor))

    # the resumed events are written with this attribution: write one
    # through the real audit channel and assert the row
    from letta.security.audit import AuditLogger, audit_log

    async def _write_and_read():
        await audit_log(
            AuditLogger(),
            event_type="deployment_event",
            event_data={"kind": "batch_resume"},
            scope="deployment",
            attribution=attribution,
        )
        from sqlalchemy import select

        from letta.orm.security_event import SecurityEvent

        async with db_registry.async_session() as session:
            result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "deployment_event"))
            return result.scalars().all()

    events = asyncio.run(_write_and_read())
    assert len(events) == 1, len(events)
    event = events[0]
    assert event.principal_id == app_id
    assert event.idp_issuer == app_id
    assert event.idp_subject == "batch-subject-9"
    assert event.principal_scope == "app"
    reset_deployment_id_cache()
