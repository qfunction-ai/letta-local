"""A fresh app organization can create its first agent.

The agent-creation route resolves tool names within the requesting
organization, and at 327eb69b a new app's organization carried no tools
(create_app seeded nothing; the only seeding is the startup's default
org pass, the explicit tools route, and the lazy upsert inside
list_tools_async which agent creation never calls) — so the first
agent creation under an app credential failed with "Tools not found by
name". The fix is self-healing: agent creation upserts the base tools
for the requesting actor and retries the resolution once, which covers
every organization created outside the startup seeding, is idempotent,
and cannot leave a half-created app behind.

Drives the real route through a small FastAPI app (httpx
ASGITransport) with the AuthMiddleware, letta.server.db.db_registry
patched to an in-memory aiosqlite engine carrying the real metadata,
the admin router for the app/credential/user setup, and the agents
router for the create under the app credential + ES256 user assertion.
"""

import asyncio
import contextlib
import json
import os
import unittest.mock
import uuid

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ec import SECP256R1, generate_private_key
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

PASSWORD = "unit-test-password-" + uuid.uuid4().hex


class _FakeRegistry:
    """Instance-based on purpose: other harness files use class-global
    singletons, and a static async_session would resolve against whoever
    was imported last. The instance carries its own factory."""

    def __init__(self, engine):

        self._factory = async_sessionmaker(engine, expire_on_commit=False)

    def async_session(self):
        @contextlib.asynccontextmanager
        async def _ctx():
            async with self._factory() as session:
                yield session
                await session.commit()

        return _ctx()


async def _make_engine():
    # the full metadata, not a selective list: which tables exist must not
    # depend on which other test module imported which ORM models first —
    # the agent-creation route reads provider_models, and in a suite order
    # where no earlier test had imported that model the table was missing
    import letta.orm  # noqa: F401
    from letta.orm.base import Base

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)
    return engine


@pytest.fixture()
def registry(monkeypatch):
    engine = asyncio.run(_make_engine())
    fake = _FakeRegistry(engine)
    # The single binding: db_registry is one shared instance — every module
    # that imports it holds the same object, so patching the object's own
    # async_session binds once for all of them, including modules another
    # test file imported before this one ran. Patching module-by-module
    # names leaked exactly there: an importer outside the list kept the
    # real object, its engine reached for a database nothing in the unit
    # environment serves, and the file failed only in the suite order.
    import letta.server.db

    monkeypatch.setattr(letta.server.db.db_registry, "async_session", fake.async_session)
    # The sweep covers the reverse leak: another file's fixture that
    # name-patched letta.server.db BEFORE importing a service module left
    # that module holding ITS fake (monkeypatch's teardown then restores
    # the fake as the original), and the stale binding answered routes in
    # this file with the wrong engine. Re-point every imported service
    # module at this fixture's fake; teardown puts back whatever was there.
    import importlib
    import pkgutil
    import sys

    import letta.services

    for _info in pkgutil.iter_modules(letta.services.__path__):
        _name = f"letta.services.{_info.name}"
        _module = sys.modules.get(_name) or importlib.import_module(_name)
        if hasattr(_module, "db_registry"):
            monkeypatch.setattr(_module, "db_registry", fake)
    yield engine
    asyncio.run(engine.dispose())


def _make_app():
    from fastapi import FastAPI

    from letta.server.rest_api.middleware.auth import AuthMiddleware
    from letta.server.rest_api.routers.v1.admin import router as admin_router
    from letta.server.rest_api.routers.v1.agents import router as agents_router

    app = FastAPI()
    app.include_router(admin_router, prefix="/v1")
    app.include_router(agents_router, prefix="/v1")
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)
    return app


@contextlib.asynccontextmanager
async def client():
    from letta.security import server_credentials

    with (
        unittest.mock.patch.object(server_credentials, "_server_password", PASSWORD),
        unittest.mock.patch.dict(os.environ, {"LETTA_SERVER_SECURE": "true"}),
    ):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_make_app()), base_url="http://test") as http:
            yield http


def run_manager(body):
    async def _wrapped():
        return await body()

    return asyncio.run(_wrapped())


def run(body):
    async def _wrapped():
        async with client() as http:
            return await body(http)

    return asyncio.run(_wrapped())


def _auth():
    return {"Authorization": f"Bearer {PASSWORD}"}


async def _setup_app(http):
    """The app, its identity config, a linked user, a credential, and
    the deployment id — everything the assertion flow needs."""
    from letta.server.db import db_registry

    response = await http.post("/v1/admin/apps", json={"name": "boot-app"}, headers=_auth())
    assert response.status_code == 200, response.text
    app_id = response.json()["id"]

    key = generate_private_key(SECP256R1())
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    jwk = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(key.public_key()))
    jwk["kid"] = "boot-1"
    jwk["alg"] = "ES256"
    response = await http.put(
        f"/v1/admin/apps/{app_id}/identity",
        json={"app_assertion": {"public_keys": [jwk], "algorithms": ["ES256"]}, "provisioning": "preprovisioned"},
        headers=_auth(),
    )
    assert response.status_code == 200, response.text
    response = await http.post(
        f"/v1/admin/apps/{app_id}/users",
        json={"name": "boot-user", "external_issuer": app_id, "external_subject": "boot"},
        headers=_auth(),
    )
    assert response.status_code == 200, response.text
    response = await http.post(f"/v1/admin/apps/{app_id}/credentials", headers=_auth())
    assert response.status_code == 200, response.text
    app_key = response.json()["token"]

    async with db_registry.async_session() as session:
        from letta.orm.deployment_state import DeploymentState as DeploymentStateModel

        session.add(DeploymentStateModel(key="deployment_id", value=str(uuid.uuid4())))
        await session.commit()

    # the model handle the create resolves within the app's organization
    from letta.orm.app_security_managers import AppOrganizationManager

    org_id = (await AppOrganizationManager().list_for_app(app_id))[0].organization_id
    provider_id = f"provider-{uuid.uuid4()}"
    model_id = f"model-{uuid.uuid4()}"
    async with db_registry.async_session() as session:
        from letta.orm.provider import Provider as ProviderOrm
        from letta.orm.provider_model import ProviderModel as ProviderModelOrm

        session.add(
            ProviderOrm(
                id=provider_id,
                name="ollama",
                provider_type="ollama",
                provider_category="byok",
                base_url="http://host.invalid/v1",
                organization_id=org_id,
            )
        )
        session.add(
            ProviderModelOrm(
                id=model_id,
                provider_id=provider_id,
                handle="ollama/nemotron-3-nano:4b",
                display_name="nemotron-3-nano:4b",
                name="nemotron-3-nano:4b",
                model_type="llm",
                model_endpoint_type="ollama",
                max_context_window=8192,
                supports_tool_calling=True,
                organization_id=org_id,
            )
        )
        session.add(
            ProviderModelOrm(
                id=f"model-{uuid.uuid4()}",
                provider_id=provider_id,
                handle="ollama/nemotron-3-nano:4b",
                display_name="nemotron-3-nano:4b",
                name="nemotron-3-nano:4b",
                model_type="embedding",
                model_endpoint_type="ollama",
                embedding_dim=4096,
                organization_id=org_id,
            )
        )
        await session.commit()
    return app_id, app_key, pem, org_id


def _mint(pem, app_id, deployment_id):
    now = int(__import__("time").time())
    return jwt.encode(
        {"iss": app_id, "aud": deployment_id, "sub": "boot", "iat": now, "exp": now + 240},
        pem,
        algorithm="ES256",
        headers={"kid": "boot-1"},
    )


def test_first_agent_creation_in_a_fresh_app_organization_succeeds_and_seeds_the_tools(registry):
    """The user-visible failure: an agent create through the real route
    under an app credential, using the default tool set, returns 200 at
    the fix — at 327eb69b it fails with "Tools not found by name" — and
    the organization carries the base tools afterwards."""

    async def body(http):
        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel
        from letta.server.db import db_registry

        app_id, app_key, pem, org_id = await _setup_app(http)
        deployment_id = None
        async with db_registry.async_session() as session:
            from letta.orm.deployment_state import DeploymentState as DeploymentStateModel

            deployment_id = (
                await session.execute(select(DeploymentStateModel.value).where(DeploymentStateModel.key == "deployment_id"))
            ).scalar_one()
        assertion = _mint(pem, app_id, deployment_id)
        headers = {"Authorization": f"Bearer {app_key}", "X-Letta-User-Assertion": assertion}

        response = await http.post(
            "/v1/agents/",
            json={
                "model": "ollama/nemotron-3-nano:4b",
                "embedding": "ollama/nemotron-3-nano:4b",
                "model_settings": {"provider_type": "ollama", "temperature": 0.0},
                "name": "boot-agent",
                "memory_blocks": [{"label": "persona", "value": "w"}],
            },
            headers=headers,
        )
        assert response.status_code == 200, response.text
        agent_id = response.json()["id"]
        assert agent_id

        # the second creation in the same organization: the repair
        # upserts, never duplicates
        response = await http.post(
            "/v1/agents/",
            json={
                "model": "ollama/nemotron-3-nano:4b",
                "embedding": "ollama/nemotron-3-nano:4b",
                "model_settings": {"provider_type": "ollama", "temperature": 0.0},
                "name": "boot-agent-2",
                "memory_blocks": [{"label": "persona", "value": "w"}],
            },
            headers=headers,
        )
        assert response.status_code == 200, response.text

        async with db_registry.async_session() as session:
            tools = (await session.execute(select(ToolModel).where(ToolModel.organization_id == org_id))).scalars().all()
        names = {tool.name for tool in tools}
        assert "run_code_with_tools" in names, f"the base tools missing after the repair; present: {sorted(names)}"
        run_code = [tool for tool in tools if tool.name == "run_code_with_tools"]
        assert len(run_code) == 1, f"run_code_with_tools duplicated: {len(run_code)}"

    run(body)


def test_the_repair_never_materializes_a_non_base_tool(registry):
    """The negative bound: the self-healing repair upserts the base tool
    set and nothing else. An agent create naming a tool that exists
    nowhere must still refuse, and the refusal must not have materialized
    the unknown name into the organization."""

    async def body(http):
        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel
        from letta.server.db import db_registry

        app_id, app_key, pem, org_id = await _setup_app(http)
        deployment_id = None
        async with db_registry.async_session() as session:
            from letta.orm.deployment_state import DeploymentState as DeploymentStateModel

            deployment_id = (
                await session.execute(select(DeploymentStateModel.value).where(DeploymentStateModel.key == "deployment_id"))
            ).scalar_one()
        assertion = _mint(pem, app_id, deployment_id)
        headers = {"Authorization": f"Bearer {app_key}", "X-Letta-User-Assertion": assertion}

        response = await http.post(
            "/v1/agents/",
            json={
                "model": "ollama/nemotron-3-nano:4b",
                "embedding": "ollama/nemotron-3-nano:4b",
                "model_settings": {"provider_type": "ollama", "temperature": 0.0},
                "name": "boot-agent-negative",
                "memory_blocks": [{"label": "persona", "value": "w"}],
                "tool_names": ["definitely_not_a_base_tool"],
            },
            headers=headers,
        )
        assert response.status_code != 200, f"an unknown tool name was accepted: {response.text}"

        async with db_registry.async_session() as session:
            tools = (await session.execute(select(ToolModel).where(ToolModel.organization_id == org_id))).scalars().all()
        names = {tool.name for tool in tools}
        assert "definitely_not_a_base_tool" not in names, f"the repair materialized an unknown tool: {sorted(names)}"
        run_code = [tool for tool in tools if tool.name == "run_code_with_tools"]
        assert len(run_code) <= 1, f"run_code_with_tools duplicated: {len(run_code)}"

    run(body)


@pytest.mark.xfail(
    strict=True,
    reason="the sqlite upsert path is check-then-create: the (name, organization_id) unique "
    "constraint keeps the data idempotent (no duplicate rows) but the losing create raises "
    "IntegrityError, so one of two racing creates errors; the Postgres path is a native "
    "on_conflict_do_update on the same index elements and is safe (proven on Postgres by "
    "test_deployment_preflight's two-concurrent-creates test)",
)
def test_two_concurrent_creates_stay_idempotent(registry):
    """The concurrency bound: two agent creates racing in the same fresh
    organization both run the repair, and the upsert's idempotency keeps
    exactly one copy of each base tool."""

    async def body(http):
        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel
        from letta.server.db import db_registry

        app_id, app_key, pem, org_id = await _setup_app(http)
        deployment_id = None
        async with db_registry.async_session() as session:
            from letta.orm.deployment_state import DeploymentState as DeploymentStateModel

            deployment_id = (
                await session.execute(select(DeploymentStateModel.value).where(DeploymentStateModel.key == "deployment_id"))
            ).scalar_one()
        assertion = _mint(pem, app_id, deployment_id)
        headers = {"Authorization": f"Bearer {app_key}", "X-Letta-User-Assertion": assertion}

        async def create(name):
            return await http.post(
                "/v1/agents/",
                json={
                    "model": "ollama/nemotron-3-nano:4b",
                    "embedding": "ollama/nemotron-3-nano:4b",
                    "model_settings": {"provider_type": "ollama", "temperature": 0.0},
                    "name": name,
                    "memory_blocks": [{"label": "persona", "value": "w"}],
                },
                headers=headers,
            )

        first, second = await asyncio.gather(create("boot-agent-a"), create("boot-agent-b"))
        assert first.status_code == 200, first.text
        assert second.status_code == 200, second.text

        async with db_registry.async_session() as session:
            tools = (await session.execute(select(ToolModel).where(ToolModel.organization_id == org_id))).scalars().all()
        run_code = [tool for tool in tools if tool.name == "run_code_with_tools"]
        assert len(run_code) == 1, f"run_code_with_tools duplicated under concurrency: {len(run_code)}"

    run(body)

async def _seed_org_with_actor(org_id):
    """A fresh organization, its requesting actor, and the org-scoped
    byok provider model the create resolves, seeded through the
    fixture's registry (the same shape _setup_app seeds)."""
    import uuid

    from letta.orm.organization import Organization
    from letta.orm.provider import Provider as ProviderOrm
    from letta.orm.provider_model import ProviderModel as ProviderModelOrm
    from letta.schemas.user import User as PydanticUser
    from letta.server.db import db_registry
    from letta.services.user_manager import UserManager

    provider_id = f"provider-{uuid.uuid4()}"
    async with db_registry.async_session() as session:
        session.add(Organization(id=org_id, name="gate org", privileged_tools=False))
        session.add(
            ProviderOrm(
                id=provider_id,
                name="ollama",
                provider_type="ollama",
                provider_category="byok",
                base_url="http://host.invalid/v1",
                organization_id=org_id,
            )
        )
        session.add(
            ProviderModelOrm(
                id=f"model-{uuid.uuid4()}",
                provider_id=provider_id,
                handle="ollama/nemotron-3-nano:4b",
                display_name="nemotron-3-nano:4b",
                name="nemotron-3-nano:4b",
                model_type="llm",
                model_endpoint_type="ollama",
                max_context_window=8192,
                supports_tool_calling=True,
                organization_id=org_id,
            )
        )
        await session.flush()
    return await UserManager().create_actor_async(PydanticUser(name="gate user", organization_id=org_id))


def _gate_llm_config():
    """The handle shape the route's own creates resolve to (BYOK ollama
    on the suite's dead host) — the routing validator accepts it as-is."""
    from letta.schemas.llm_config import LLMConfig

    return LLMConfig(
        model="nemotron-3-nano:4b",
        model_endpoint_type="ollama",
        model_endpoint="http://host.invalid/v1",
        provider_name="ollama",
        context_window=8192,
        handle="ollama/nemotron-3-nano:4b",
    )


def test_the_gate_interleaving_does_not_re_raise_the_stale_error(registry, monkeypatch):
    """The race: a competing create's repair commits the base tools
    between this create's failed resolve and its gate. The gate then
    finds nothing missing — and the stale code re-raised the original
    "Tools not found by name" error instead of resolving again.

    The interleaving is forced by a hook (not by timing): right after
    the first failed resolve, the REAL base-tool repair runs for the
    organization and commits, and then the create continues. On the
    tree before the fix this fails by assertion with "Tools not found
    by name"; with the fix the create resolves again and succeeds.

    This is the same interleaving as the Postgres case in
    test_deployment_preflight.py, exercised on the sqlite rig so it
    runs in tests/security on every commit.
    """

    async def body():
        from letta.schemas.agent import CreateAgent
        from letta.services.agent_manager import AgentManager
        from letta.services.tool_manager import ToolManager

        actor = await _seed_org_with_actor("org-gate-interleaved")
        manager = AgentManager()

        original_resolve = AgentManager._resolve_tools_async
        original_upsert = ToolManager.upsert_base_tools_async
        state = {"resolved": 0}

        async def patched_resolve(session, names, ids, org_id, ignore_invalid_tools=False):
            # _resolve_tools_async is a staticmethod: the patch keeps
            # its exact signature (no self), or the call fails with a
            # TypeError instead of the assertion under test.
            try:
                result = await original_resolve(session, names, ids, org_id, ignore_invalid_tools=ignore_invalid_tools)
            except ValueError:
                # the FIRST resolve failed (the organization has no base
                # tools): the competing create's repair commits right
                # here, between the failed resolve and the gate.
                state["resolved"] += 1
                if state["resolved"] == 1:
                    await original_upsert(ToolManager(), actor=actor, insert_only=True)
                raise
            state["resolved"] += 1
            return result

        AgentManager._resolve_tools_async = staticmethod(patched_resolve)
        try:
            raised = None
            created = None
            try:
                created = await manager.create_agent_async(
                    agent_create=CreateAgent(name="boot-agent-interleaved", llm_config=_gate_llm_config()),
                    actor=actor,
                )
            except ValueError as e:
                raised = str(e)
        finally:
            # the restore must put the STATICMETHOD back: assigning the
            # plain function would make it an instance method for the
            # next test in the file
            AgentManager._resolve_tools_async = staticmethod(original_resolve)

        return created, raised, state

    created, raised, state = asyncio.run(body())
    assert raised is None, f"the create raised the stale error: {raised}"
    assert created is not None, "the create produced no agent"
    assert state["resolved"] >= 2, f"the resolution was not retried: {state}"


def test_a_competitor_committing_between_the_gate_and_the_repair_still_creates(registry, monkeypatch):
    """The ordering guard: the gate finds the base tools missing, and a
    competitor commits them BEFORE this create's repair runs. The
    repair then finds the rows already there, and the create resolves
    and succeeds. This ordering worked before the fix and must keep
    working (it is a guard, not a RED)."""

    async def body():
        from letta.schemas.agent import CreateAgent
        from letta.services.agent_manager import AgentManager
        from letta.services.tool_manager import ToolManager

        actor = await _seed_org_with_actor("org-gate-competitor")
        manager = AgentManager()

        original_upsert = ToolManager.upsert_base_tools_async
        state = {"competitor_committed": False}

        async def patched_upsert(self, actor=None, allowed_types=None, insert_only=False):
            if not state["competitor_committed"]:
                state["competitor_committed"] = True
                # the competitor's repair commits first
                await original_upsert(self, actor=actor, insert_only=True)
            # then this create's own repair runs (the rows are there)
            return await original_upsert(self, actor=actor, insert_only=True)

        ToolManager.upsert_base_tools_async = patched_upsert
        try:
            created = await manager.create_agent_async(
                agent_create=CreateAgent(name="boot-agent-competitor", llm_config=_gate_llm_config()),
                actor=actor,
            )
        finally:
            ToolManager.upsert_base_tools_async = original_upsert
        return created, state

    created, state = asyncio.run(body())
    assert created is not None, "the create produced no agent"
    assert state["competitor_committed"], "the competitor's repair never ran"


def test_an_unknown_name_in_a_fresh_org_triggers_no_repair(registry, monkeypatch):
    """The gate: a bad request must never write. A fresh organization
    plus one unknown custom name gets today's error with zero repair
    upserts and zero tool rows written."""

    async def body():
        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel
        from letta.schemas.agent import CreateAgent
        from letta.server.db import db_registry
        from letta.services.agent_manager import AgentManager
        from letta.services.tool_manager import ToolManager

        original = ToolManager.upsert_base_tools_async

        async def spy(self, *args, **kwargs):
            body.upsert_calls += 1
            return await original(self, *args, **kwargs)

        body.upsert_calls = 0
        monkeypatch.setattr(ToolManager, "upsert_base_tools_async", spy)

        actor = await _seed_org_with_actor("org-gate-fresh")
        manager = AgentManager()
        create = CreateAgent(name="boot-agent-unknown", llm_config=_gate_llm_config(), tools=["definitely_not_a_base_tool"])

        raised = None
        try:
            await manager.create_agent_async(agent_create=create, actor=actor)
        except ValueError as e:
            raised = str(e)
        assert raised is not None, "an unknown tool name was accepted"
        assert "definitely_not_a_base_tool" in raised, raised
        assert body.upsert_calls == 0, f"the repair ran on a bad request: {body.upsert_calls}"

        async with db_registry.async_session() as session:
            tools = (await session.execute(select(ToolModel).where(ToolModel.organization_id == "org-gate-fresh"))).scalars().all()
        assert tools == [], f"the failed create wrote tool rows: {sorted(tool.name for tool in tools)}"

    asyncio.run(body())


def test_an_unknown_name_in_a_seeded_org_triggers_no_repair(registry, monkeypatch):
    """Same gate in an organization that already carries its base tools:
    the first create succeeds through the repair, then a bad request
    leaves the organization's tool rows untouched — no rewrite, no
    attribution churn."""

    async def body():
        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel
        from letta.schemas.agent import CreateAgent
        from letta.server.db import db_registry
        from letta.services.agent_manager import AgentManager
        from letta.services.tool_manager import ToolManager

        actor = await _seed_org_with_actor("org-gate-seeded")
        manager = AgentManager()

        # the first create seeds the organization's base tools (the
        # repair is exactly what makes it succeed)
        first = await manager.create_agent_async(
            agent_create=CreateAgent(name="boot-agent-first", llm_config=_gate_llm_config()), actor=actor
        )
        assert first is not None

        async with db_registry.async_session() as session:
            rows_before = (
                await session.execute(
                    select(ToolModel.name, ToolModel.updated_at).where(ToolModel.organization_id == "org-gate-seeded").order_by(ToolModel.name)
                )
            ).all()

        original = ToolManager.upsert_base_tools_async

        async def spy(self, *args, **kwargs):
            body.upsert_calls += 1
            return await original(self, *args, **kwargs)

        body.upsert_calls = 0
        monkeypatch.setattr(ToolManager, "upsert_base_tools_async", spy)

        raised = None
        try:
            await manager.create_agent_async(
                agent_create=CreateAgent(name="boot-agent-second", llm_config=_gate_llm_config(), tools=["definitely_not_a_base_tool"]),
                actor=actor,
            )
        except ValueError as e:
            raised = str(e)
        assert raised is not None, "an unknown tool name was accepted"
        assert "definitely_not_a_base_tool" in raised, raised
        assert body.upsert_calls == 0, f"the repair ran on a bad request: {body.upsert_calls}"

        async with db_registry.async_session() as session:
            rows_after = (
                await session.execute(
                    select(ToolModel.name, ToolModel.updated_at).where(ToolModel.organization_id == "org-gate-seeded").order_by(ToolModel.name)
                )
            ).all()
        assert list(rows_after) == list(rows_before), "the failed create rewrote the organization's tool rows"

    asyncio.run(body())


def test_a_mix_of_base_and_unknown_names_triggers_no_repair(registry, monkeypatch):
    """The gate is all-or-nothing: a request naming one missing base tool
    and one unknown name gets the error with no repair — the repair may
    never write on behalf of an unknown name."""

    async def body():
        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel
        from letta.schemas.agent import CreateAgent
        from letta.server.db import db_registry
        from letta.services.agent_manager import AgentManager
        from letta.services.tool_manager import ToolManager

        original = ToolManager.upsert_base_tools_async

        async def spy(self, *args, **kwargs):
            body.upsert_calls += 1
            return await original(self, *args, **kwargs)

        body.upsert_calls = 0
        monkeypatch.setattr(ToolManager, "upsert_base_tools_async", spy)

        actor = await _seed_org_with_actor("org-gate-mix")
        manager = AgentManager()
        create = CreateAgent(name="boot-agent-mix", llm_config=_gate_llm_config(), tools=["run_code_with_tools", "definitely_not_a_base_tool"])

        raised = None
        try:
            await manager.create_agent_async(agent_create=create, actor=actor)
        except ValueError as e:
            raised = str(e)
        assert raised is not None, "a mixed request was accepted"
        assert "definitely_not_a_base_tool" in raised, raised
        assert body.upsert_calls == 0, f"the repair ran on a bad request: {body.upsert_calls}"

        async with db_registry.async_session() as session:
            tools = (await session.execute(select(ToolModel).where(ToolModel.organization_id == "org-gate-mix"))).scalars().all()
        assert tools == [], f"the failed create wrote tool rows: {sorted(tool.name for tool in tools)}"

    asyncio.run(body())
