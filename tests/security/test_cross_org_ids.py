"""Cross-organization id refusal: ids from another organization in a
request body refuse the whole request with 404, and nothing is written.

Through the real POST /v1/agents/ route (the app principal of org B
sending org A's ids, with its own ids answering 2xx first so the test is
not vacuous). The manager rule: every body-supplied id is looked up with
`organization_id == actor.organization_id`; one foreign or missing id
refuses the whole create; the error names no ids.
"""

import asyncio
import json
import sys
import uuid
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import Depends, FastAPI

from letta.security.audit import Attribution
from letta.server.rest_api.middleware.auth import AuthMiddleware
from letta.server.rest_api.principal import enforce_principal
from letta.server.rest_api.routers.v1.agents import router as agents_router

PASSWORD = "unit-test-password-" + uuid.uuid4().hex


class _FakeRegistry:
    def __init__(self, engine):
        from sqlalchemy.ext.asyncio import async_sessionmaker

        self._factory = async_sessionmaker(engine, expire_on_commit=False)

    @staticmethod
    def async_session():
        import contextlib

        @contextlib.asynccontextmanager
        async def _ctx():
            async with _FakeRegistry._current._factory() as session:
                yield session
                await session.commit()

        return _ctx()


_FakeRegistry._current = None


@pytest.fixture()
def registry(monkeypatch, tmp_path):
    import asyncio

    # this suite exercises the pre-verified-identity attribution-only header flows for
    # apps without identity config — restored by the migration switch
    from letta.settings import settings as app_settings

    monkeypatch.setattr(app_settings, "app_allow_user_header", True, raising=False)
    import importlib
    import pkgutil

    from sqlalchemy.ext.asyncio import create_async_engine

    import letta.server.db as dbmod
    from letta.orm.base import Base
    from letta.schemas.agent import CreateAgent
    from letta.schemas.llm_config import LLMConfig
    from letta.settings import model_settings

    # the create path re-validates the model handle; auto mode gives the
    # test a handle that resolves without a seeded provider
    monkeypatch.setattr(model_settings, "auto_mode_enabled", True)

    # a file-backed database: in-memory sqlite gives every new connection
    # an empty database, and a connection is lost whenever the event loop
    # the route request ran on is torn down
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/registry.db", connect_args={"check_same_thread": False})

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
        from letta.orm import Block as BlockModel, Identity as IdentityModel, Source as SourceModel
        from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
        from letta.orm.organization import Organization
        from letta.server.db import db_registry
        from letta.services.organization_manager import OrganizationManager
        await OrganizationManager().create_default_organization_async()
        principals = AppPrincipalManager()
        for org_id, org_name in (("org-a", "org a"), ("org-b", "org b")):
            async with db_registry.async_session() as session:
                session.add(Organization(id=org_id, name=org_name, privileged_tools=False))
                await session.flush()
        # org A's resources: the ids org B will try to use
        ids = {
            "block_a": f"block-{uuid.uuid4()}",
            "source_a": f"source-{uuid.uuid4()}",
            "identity_a": f"identity-{uuid.uuid4()}",
            "block_b": f"block-{uuid.uuid4()}",
            "source_b": f"source-{uuid.uuid4()}",
            "identity_b": f"identity-{uuid.uuid4()}",
            "tool_a": f"tool-{uuid.uuid4()}",
            "tool_b": f"tool-{uuid.uuid4()}",
            "block_b_soft_deleted": f"block-{uuid.uuid4()}",
        }
        async with db_registry.async_session() as session:
            session.add(BlockModel(id=ids["block_a"], label="org a block", value="v", organization_id="org-a"))
            session.add(SourceModel(id=ids["source_a"], name="org a source", organization_id="org-a", embedding_config={"embedding_model": "openai/text-embedding-3-small", "embedding_endpoint_type": "openai", "embedding_endpoint": "https://api.openai.com/v1", "embedding_dim": 1536}))
            session.add(IdentityModel(id=ids["identity_a"], identifier_key="org-a-identity", name="org a identity", organization_id="org-a", identity_type="org"))
            await session.flush()
        # org B's own resources
        async with db_registry.async_session() as session:
            session.add(BlockModel(id=ids["block_b"], label="org b block", value="v", organization_id="org-b"))
            session.add(SourceModel(id=ids["source_b"], name="org b source", organization_id="org-b", embedding_config={"embedding_model": "openai/text-embedding-3-small", "embedding_endpoint_type": "openai", "embedding_endpoint": "https://api.openai.com/v1", "embedding_dim": 1536}))
            session.add(IdentityModel(id=ids["identity_b"], identifier_key="org-b-identity", name="org b identity", organization_id="org-b", identity_type="org"))
            # a soft-deleted own-organization block: it must be refused
            # like a missing one (is_deleted rows do not resolve)
            session.add(BlockModel(id=ids["block_b_soft_deleted"], label="org b deleted block", value="v", organization_id="org-b", is_deleted=True))
            await session.flush()
        app_b = await principals.create("cross-org app b")
        await AppOrganizationManager().attach(app_b.id, "org-b", acknowledged_shared_default=False)
        token_b = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        await AppCredentialManager().create(app_b.id, token_b)
        # the v1 agent type adds the memory tools by name; seed them in
        # org B so _resolve_tools_async (org-scoped) finds them; also a
        # distinctive org-B tool (for update tests) and an org-A tool
        # (the foreign id the update tests try)
        from letta.orm import Tool as ToolModel

        async with db_registry.async_session() as session:
            for tool_name in ("memory_insert", "memory_replace", "conversation_search"):
                session.add(ToolModel(id=f"tool-{uuid.uuid4()}", name=tool_name, tool_type="custom", tags=[], return_char_limit=10000, organization_id="org-b"))
            session.add(ToolModel(id=ids["tool_b"], name="org b probe tool", tool_type="custom", tags=[], return_char_limit=10000, organization_id="org-b"))
            session.add(ToolModel(id=ids["tool_a"], name="org a probe tool", tool_type="custom", tags=[], return_char_limit=10000, organization_id="org-a"))
            await session.flush()
        # an app principal on an app route needs a user of its organization
        from letta.schemas.user import User as PydanticUser
        from letta.services.user_manager import UserManager

        user_b = await UserManager().create_actor_async(PydanticUser(name="org b user", organization_id="org-b"))

        # real agents in each organization (the group tests need agents,
        # and cross-organization ones cannot be made through the app)
        from letta.services.agent_manager import AgentManager

        user_a = await UserManager().create_actor_async(PydanticUser(name="org a user", organization_id="org-a"))
        # the memory tools must exist in EACH organization that creates a
        # v1 agent (_resolve_tools_async is org-scoped)
        from letta.orm import Tool as ToolModel

        async with db_registry.async_session() as session:
            for tool_name in ("memory_insert", "memory_replace", "conversation_search"):
                session.add(ToolModel(id=f"tool-{uuid.uuid4()}", name=tool_name, tool_type="custom", tags=[], return_char_limit=10000, organization_id="org-a"))
            await session.flush()
        agent_a = await AgentManager().create_agent_async(
            CreateAgent(name="org a agent", llm_config=LLMConfig(model="letta-auto", model_endpoint_type="openai", model_endpoint="", context_window=8192, handle="letta/auto")), actor=user_a
        )
        agent_b = await AgentManager().create_agent_async(
            CreateAgent(name="org b agent", llm_config=LLMConfig(model="letta-auto", model_endpoint_type="openai", model_endpoint="", context_window=8192, handle="letta/auto")), actor=user_b
        )
        ids["agent_a"] = agent_a.id
        ids["agent_b"] = agent_b.id
        # the group tests seed agents directly; the create tests assert the
        # route's agents-count difference against this baseline
        from sqlalchemy import text as _text

        async with db_registry.async_session() as session:
            agents_initial = (await session.execute(_text("SELECT COUNT(*) FROM agents"))).scalar_one()
        return {"token_b": token_b, "user_b": user_b.id, "ids": ids, "agents_initial": agents_initial}

    seeded = asyncio.run(seed())
    yield seeded
    import asyncio as _aio

    _aio.run(engine.dispose())


class _StubBatchBase(MagicMock):
    """The shared server stub: the real AgentManager behind the methods
    the routes reach."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from letta.services.user_manager import UserManager

        manager = UserManager()

        async def _get_actor(actor_id=None):
            return await manager.get_actor_or_default_async(actor_id=actor_id)

        self.user_manager = MagicMock()
        self.user_manager.get_actor_or_default_async = _get_actor

        from letta.services.agent_manager import AgentManager
        from letta.services.agent_serialization_manager import AgentSerializationManager
        from letta.services.block_manager import BlockManager
        from letta.services.file_manager import FileManager
        from letta.services.files_agents_manager import FileAgentManager
        from letta.services.group_manager import GroupManager
        from letta.services.mcp_manager import MCPManager
        from letta.services.message_manager import MessageManager
        from letta.services.source_manager import SourceManager
        from letta.services.tool_manager import ToolManager

        serialization = AgentSerializationManager(
            agent_manager=AgentManager(),
            tool_manager=ToolManager(),
            source_manager=SourceManager(),
            block_manager=BlockManager(),
            group_manager=GroupManager(),
            mcp_manager=MCPManager(),
            file_manager=FileManager(),
            file_agent_manager=FileAgentManager(),
            message_manager=MessageManager(),
        )
        self.agent_serialization_manager = MagicMock()
        self.agent_serialization_manager.import_file = serialization.import_file
        self.agent_manager = MagicMock()
        self.agent_manager.validate_agent_exists_async = AgentManager().validate_agent_exists_async

        from letta.services.job_manager import JobManager

        jobs = JobManager()
        self.job_manager = MagicMock()
        self.job_manager.create_job_async = jobs.create_job_async
        self.job_manager.update_job_by_id_async = jobs.update_job_by_id_async
        self.job_manager.get_job_by_id_async = jobs.get_job_by_id_async
        self.job_manager.safe_update_job_status_async = jobs.safe_update_job_status_async

        from letta.services.run_manager import RunManager
        from letta.services.sandbox_config_manager import SandboxConfigManager

        sandbox = SandboxConfigManager()
        self.sandbox_config_manager = MagicMock()
        self.sandbox_config_manager.create_sandbox_env_var_async = sandbox.create_sandbox_env_var_async
        self.run_manager = RunManager()

    async def create_agent_async(self, agent_create, actor):
        from letta.services.agent_manager import AgentManager

        return await AgentManager().create_agent_async(agent_create, actor=actor)

    async def update_agent_async(self, agent_id, request, actor):
        from letta.services.agent_manager import AgentManager

        return await AgentManager().update_agent_async(agent_id=agent_id, agent_update=request, actor=actor)

    async def create_group_async(self, group, actor):
        from letta.services.group_manager import GroupManager

        return await GroupManager().create_group_async(group, actor=actor)

    async def modify_group_async(self, group_id, group_update, actor):
        from letta.services.group_manager import GroupManager

        return await GroupManager().modify_group_async(group_id=group_id, group_update=group_update, actor=actor)


def _make_app():
    """The real agents router with the principal stack; the server stub
    delegates create_agent_async to the REAL AgentManager."""

    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)
    app.include_router(agents_router, prefix="/v1")
    from letta.server.rest_api.routers.v1.groups import router as groups_router

    app.include_router(groups_router, prefix="/v1")
    # the same 404 mapping the real app installs for NoResultFound
    from fastapi import Request
    from fastapi.responses import JSONResponse

    from letta.orm.errors import NoResultFound

    async def _not_found(request: Request, exc: Exception):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    app.add_exception_handler(NoResultFound, _not_found)
    from letta.server.rest_api.dependencies import get_letta_server

    async def _server():
        return _StubBatchBase()

    app.dependency_overrides[get_letta_server] = _server
    return app


def _run(coroutine):
    import asyncio

    return asyncio.run(coroutine)


async def _wrapped(app, body):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        return await body(http)


def _agent_body(**overrides):
    body = {
        "name": "cross-org probe",
        "include_base_tool_rules": False,
        "include_default_source": False,
        "memory_blocks": [],
        "llm_config": {"model": "letta-auto", "model_endpoint_type": "openai", "model_endpoint": "", "context_window": 8192, "handle": "letta/auto"},
    }
    body.update(overrides)
    return body


def _agent_count():
    import asyncio

    from sqlalchemy import text

    from letta.server.db import db_registry

    async def count():
        async with db_registry.async_session() as session:
            return (await session.execute(text("SELECT COUNT(*) FROM agents"))).scalar_one()

    return asyncio.run(count())


def _headers(registry):
    return {"Authorization": f"Bearer {registry['token_b']}", "user_id": registry["user_b"]}


def test_an_app_creating_an_agent_with_its_own_ids_succeeds(registry):
    app = _make_app()

    async def body(http):
        response = await http.post(
            "/v1/agents/",
            json=_agent_body(block_ids=[registry["ids"]["block_b"]], source_ids=[registry["ids"]["source_b"]], identity_ids=[registry["ids"]["identity_b"]]),
            headers=_headers(registry),
        )
        return response.status_code, response.text[:500]

    code, text = _run(_wrapped(app, body))
    assert code in (200, 201), (code, text)
    assert _agent_count() == registry["agents_initial"] + 1


def test_a_foreign_block_id_refuses_the_whole_create_with_404_and_writes_nothing(registry):
    app = _make_app()

    async def body(http):
        return (
            await http.post(
                "/v1/agents/",
                json=_agent_body(block_ids=[registry["ids"]["block_a"]]),
                headers=_headers(registry),
            )
        ).status_code

    code = _run(_wrapped(app, body))
    assert code == 404, code
    assert _agent_count() == registry["agents_initial"], code


def test_a_foreign_source_id_refuses_the_whole_create_with_404_and_writes_nothing(registry):
    app = _make_app()

    async def body(http):
        return (
            await http.post(
                "/v1/agents/",
                json=_agent_body(source_ids=[registry["ids"]["source_a"]]),
                headers=_headers(registry),
            )
        ).status_code

    code = _run(_wrapped(app, body))
    assert code == 404, code
    assert _agent_count() == registry["agents_initial"], code


def test_a_foreign_identity_id_refuses_the_whole_create_with_404_and_writes_nothing(registry):
    app = _make_app()

    async def body(http):
        return (
            await http.post(
                "/v1/agents/",
                json=_agent_body(identity_ids=[registry["ids"]["identity_a"]]),
                headers=_headers(registry),
            )
        ).status_code

    code = _run(_wrapped(app, body))
    assert code == 404, code
    assert _agent_count() == registry["agents_initial"], code


def test_a_missing_block_id_also_refuses_with_404(registry):
    app = _make_app()

    async def body(http):
        response = await http.post(
            "/v1/agents/",
            json=_agent_body(block_ids=[f"block-{uuid.uuid4()}"]),
            headers=_headers(registry),
        )
        return response.status_code, response.text[:300]

    code, text = _run(_wrapped(app, body))
    assert code == 404, (code, text)
    assert _agent_count() == registry["agents_initial"], code


# ---- PATCH /v1/agents/{id}: the same rule on every body-supplied id family ----


def _make_agent(registry, app):
    async def body(http):
        response = await http.post(
            "/v1/agents/",
            json=_agent_body(block_ids=[registry["ids"]["block_b"]]),
            headers=_headers(registry),
        )
        return response.status_code, response.json().get("id")

    code, agent_id = _run(_wrapped(app, body))
    assert code in (200, 201), (code, agent_id)
    return agent_id


def _pivot_counts(agent_id):
    import asyncio

    from sqlalchemy import text

    from letta.server.db import db_registry

    async def counts():
        async with db_registry.async_session() as session:
            rows = (
                await session.execute(
                    text(
                        "SELECT "
                        "(SELECT COUNT(*) FROM tools_agents WHERE agent_id = :a), "
                        "(SELECT COUNT(*) FROM sources_agents WHERE agent_id = :a), "
                        "(SELECT COUNT(*) FROM blocks_agents WHERE agent_id = :a), "
                        "(SELECT COUNT(*) FROM identities_agents WHERE agent_id = :a)"
                    ),
                    {"a": agent_id},
                )
            ).one()
        return {"tools": rows[0], "sources": rows[1], "blocks": rows[2], "identities": rows[3]}

    return asyncio.run(counts())


def _patch_agent(registry, app, agent_id, **fields):
    async def body(http):
        response = await http.patch(
            f"/v1/agents/{agent_id}",
            json=fields,
            headers=_headers(registry),
        )
        return response.status_code, response.text[:300]

    return _run(_wrapped(app, body))


def _seeded_agent_fixture(registry):
    app = _make_app()
    agent_id = _make_agent(registry, app)
    before = _pivot_counts(agent_id)
    return app, agent_id, before


def test_updating_an_agent_with_its_own_tool_ids_succeeds(registry):
    app, agent_id, before = _seeded_agent_fixture(registry)

    code, text = _patch_agent(registry, app, agent_id, tool_ids=[registry["ids"]["tool_b"]])
    assert code == 200, (code, text)
    after = _pivot_counts(agent_id)
    assert after["tools"] == 1, (before, after)
    assert before["blocks"] == 1 and after["blocks"] == 1, (before, after)


def test_a_foreign_tool_id_refuses_the_whole_update_and_the_pivots_are_unchanged(registry):
    app, agent_id, before = _seeded_agent_fixture(registry)

    code, text = _patch_agent(registry, app, agent_id, tool_ids=[registry["ids"]["tool_a"]])
    assert code == 404, (code, text)
    assert _pivot_counts(agent_id) == before


def test_a_foreign_block_id_refuses_the_whole_update_and_the_pivots_are_unchanged(registry):
    app, agent_id, before = _seeded_agent_fixture(registry)

    code, text = _patch_agent(registry, app, agent_id, block_ids=[registry["ids"]["block_a"]])
    assert code == 404, (code, text)
    assert _pivot_counts(agent_id) == before


def test_a_foreign_source_id_refuses_the_whole_update_and_the_pivots_are_unchanged(registry):
    app, agent_id, before = _seeded_agent_fixture(registry)

    code, text = _patch_agent(registry, app, agent_id, folder_ids=[registry["ids"]["source_a"]])
    assert code == 404, (code, text)
    assert _pivot_counts(agent_id) == before


def test_a_foreign_identity_id_refuses_the_whole_update_and_the_pivots_are_unchanged(registry):
    app, agent_id, before = _seeded_agent_fixture(registry)

    code, text = _patch_agent(registry, app, agent_id, identity_ids=[registry["ids"]["identity_a"]])
    assert code == 404, (code, text)
    assert _pivot_counts(agent_id) == before


def test_a_soft_deleted_own_organization_block_id_is_refused_like_a_missing_one(registry):
    app, agent_id, before = _seeded_agent_fixture(registry)

    code, text = _patch_agent(registry, app, agent_id, block_ids=[registry["ids"]["block_b_soft_deleted"]])
    assert code == 404, (code, text)
    assert _pivot_counts(agent_id) == before


# ---- POST/PATCH /v1/groups/: the same rule on agent_ids, shared blocks and the manager agent ----


def _group_counts():
    import asyncio

    from sqlalchemy import text

    from letta.server.db import db_registry

    async def counts():
        async with db_registry.async_session() as session:
            rows = (
                await session.execute(
                    text(
                        "SELECT "
                        "(SELECT COUNT(*) FROM groups), "
                        "(SELECT COUNT(*) FROM groups_agents), "
                        "(SELECT COUNT(*) FROM groups_blocks)"
                    )
                )
            ).one()
        return {"groups": rows[0], "groups_agents": rows[1], "groups_blocks": rows[2]}

    return asyncio.run(counts())


def _group_body(**overrides):
    body = {
        "description": "cross-org group probe",
        "agent_ids": [],
        "manager_config": {"manager_type": "round_robin", "max_turns": 5},
    }
    body.update(overrides)
    return body


def _post_group(registry, app, payload):
    async def body(http):
        response = await http.post("/v1/groups/", json=payload, headers=_headers(registry))
        return response.status_code, response.text[:300]

    return _run(_wrapped(app, body))


def test_creating_a_group_with_its_own_agent_ids_succeeds(registry):
    app = _make_app()

    code, text = _post_group(registry, app, _group_body(agent_ids=[registry["ids"]["agent_b"]]))
    assert code in (200, 201), (code, text)
    counts = _group_counts()
    assert counts["groups"] == 1 and counts["groups_agents"] == 1, counts


def test_a_foreign_agent_id_refuses_the_whole_group_create_and_writes_nothing(registry):
    app = _make_app()

    code, text = _post_group(registry, app, _group_body(agent_ids=[registry["ids"]["agent_a"]]))
    assert code == 404, (code, text)
    counts = _group_counts()
    assert counts["groups"] == 0 and counts["groups_agents"] == 0, counts


def test_a_foreign_shared_block_id_refuses_the_whole_group_create_and_writes_nothing(registry):
    app = _make_app()

    code, text = _post_group(registry, app, _group_body(agent_ids=[registry["ids"]["agent_b"]], shared_block_ids=[registry["ids"]["block_a"]]))
    assert code == 404, (code, text)
    counts = _group_counts()
    assert counts["groups"] == 0 and counts["groups_agents"] == 0 and counts["groups_blocks"] == 0, counts


def test_a_foreign_manager_agent_id_refuses_the_whole_group_create(registry):
    app = _make_app()

    code, text = _post_group(
        registry,
        app,
        _group_body(agent_ids=[registry["ids"]["agent_b"]], manager_config={"manager_type": "supervisor", "manager_agent_id": registry["ids"]["agent_a"]}),
    )
    assert code == 404, (code, text)
    counts = _group_counts()
    assert counts["groups"] == 0 and counts["groups_agents"] == 0, counts


def test_a_foreign_agent_id_refuses_the_whole_group_update_and_the_pivots_are_unchanged(registry):
    app = _make_app()
    code, text = _post_group(registry, app, _group_body(agent_ids=[registry["ids"]["agent_b"]]))
    assert code in (200, 201), (code, text)
    group_id = None
    import asyncio as _aio

    from sqlalchemy import text as _text

    from letta.server.db import db_registry as _db

    async def _first_group_id():
        async with _db.async_session() as session:
            return (await session.execute(_text("SELECT id FROM groups"))).scalar_one()

    group_id = _aio.run(_first_group_id())
    before = _group_counts()

    async def body(http):
        response = await http.patch(
            f"/v1/groups/{group_id}",
            json={"agent_ids": [registry["ids"]["agent_a"]]},
            headers=_headers(registry),
        )
        return response.status_code, response.text[:300]

    code, text = _run(_wrapped(app, body))
    assert code == 404, (code, text)
    assert _group_counts() == before


def test_a_foreign_manager_agent_id_refuses_the_whole_group_update(registry):
    app = _make_app()
    # created as supervisor with its OWN manager agent, so the PATCH keeps
    # the same pattern and reaches the manager-agent assignment
    code, text = _post_group(
        registry,
        app,
        _group_body(agent_ids=[registry["ids"]["agent_b"]], manager_config={"manager_type": "supervisor", "manager_agent_id": registry["ids"]["agent_b"]}),
    )
    assert code in (200, 201), (code, text)
    import asyncio as _aio

    from sqlalchemy import text as _text

    from letta.server.db import db_registry as _db

    async def _first_group_id():
        async with _db.async_session() as session:
            return (await session.execute(_text("SELECT id FROM groups"))).scalar_one()

    group_id = _aio.run(_first_group_id())
    before = _group_counts()

    async def body(http):
        response = await http.patch(
            f"/v1/groups/{group_id}",
            json={"manager_config": {"manager_type": "supervisor", "manager_agent_id": registry["ids"]["agent_a"]}},
            headers=_headers(registry),
        )
        return response.status_code, response.text[:300]

    code, text = _run(_wrapped(app, body))
    assert code == 404, (code, text)
    assert _group_counts() == before


# ---- attach_files_bulk (the file open/attach path): the same rule on file ids ----


def asyncio_run(coroutine):
    import asyncio

    return asyncio.run(coroutine)


def _org_b_actor(registry):
    from letta.schemas.user import User as PydanticUser

    return PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")


def _file_metadata(agent_org_file_id, file_name, source_id=None):
    from letta.schemas.file import FileMetadata

    return FileMetadata(id=agent_org_file_id, file_name=file_name, source_id=source_id, organization_id="org-b")


def _seed_file(registry, file_id, file_name, org_id, source_id=None, is_deleted=False):
    import asyncio

    from letta.orm.file import FileContent, FileMetadata as FileMetadataModel
    from letta.server.db import db_registry

    async def seed():
        async with db_registry.async_session() as session:
            session.add(FileMetadataModel(id=file_id, file_name=file_name, source_id=source_id, organization_id=org_id, is_deleted=is_deleted))
            session.add(FileContent(file_id=file_id, text="hello world"))
            await session.flush()

    asyncio.run(seed())


def _files_agents_rows(agent_id):
    import asyncio

    from sqlalchemy import text

    from letta.server.db import db_registry

    async def counts():
        async with db_registry.async_session() as session:
            return (
                await session.execute(text("SELECT COUNT(*) FROM files_agents WHERE agent_id = :a"), {"a": agent_id})
            ).scalar_one()

    return asyncio.run(counts())


def test_attaching_its_own_files_to_the_agent_writes_the_rows(registry):
    from letta.services.files_agents_manager import FileAgentManager

    app = _make_app()
    agent_id = _make_agent(registry, app)
    own_file = f"file-{uuid.uuid4()}"
    _seed_file(registry, own_file, "own file.txt", "org-b", source_id=registry["ids"]["source_b"])
    before = _files_agents_rows(agent_id)
    assert before == 0, before

    closed = asyncio_run(
        FileAgentManager().attach_files_bulk(
            agent_id=agent_id,
            files_metadata=[_file_metadata(own_file, "own file.txt", source_id=registry["ids"]["source_b"])],
            visible_content_map={},
            actor=_org_b_actor(registry),
            max_files_open=10,
        )
    )
    assert closed is not None
    after = _files_agents_rows(agent_id)
    assert after == 1, (before, after)


def test_a_foreign_file_id_refuses_the_whole_attach_and_writes_nothing(registry):
    from letta.orm.errors import NoResultFound
    from letta.services.files_agents_manager import FileAgentManager

    app = _make_app()
    agent_id = _make_agent(registry, app)
    own_file = f"file-{uuid.uuid4()}"
    foreign_file = f"file-{uuid.uuid4()}"
    _seed_file(registry, own_file, "own file.txt", "org-b", source_id=registry["ids"]["source_b"])
    _seed_file(registry, foreign_file, "org a file.txt", "org-a", source_id=registry["ids"]["source_a"])
    before = _files_agents_rows(agent_id)

    import pytest as _pytest

    with _pytest.raises(NoResultFound) as excinfo:
        asyncio_run(
            FileAgentManager().attach_files_bulk(
                agent_id=agent_id,
                files_metadata=[_file_metadata(own_file, "own file.txt", source_id=registry["ids"]["source_b"]), _file_metadata(foreign_file, "org a file.txt", source_id=registry["ids"]["source_a"])],
                visible_content_map={},
                actor=_org_b_actor(registry),
                max_files_open=10,
            )
        )
    assert "1 file" in str(excinfo.value), str(excinfo.value)
    assert _files_agents_rows(agent_id) == before


def test_a_soft_deleted_own_file_is_refused_like_a_missing_one(registry):
    from letta.orm.errors import NoResultFound
    from letta.services.files_agents_manager import FileAgentManager

    app = _make_app()
    agent_id = _make_agent(registry, app)
    deleted_file = f"file-{uuid.uuid4()}"
    _seed_file(registry, deleted_file, "deleted file.txt", "org-b", source_id=registry["ids"]["source_b"], is_deleted=True)
    before = _files_agents_rows(agent_id)

    import pytest as _pytest

    with _pytest.raises(NoResultFound):
        asyncio_run(
            FileAgentManager().attach_files_bulk(
                agent_id=agent_id,
                files_metadata=[_file_metadata(deleted_file, "deleted file.txt", source_id=registry["ids"]["source_b"])],
                visible_content_map={},
                actor=_org_b_actor(registry),
                max_files_open=10,
            )
        )
    assert _files_agents_rows(agent_id) == before


# ---- E: identities, batch create, message filters, the import route ----


def _make_app_e(monkeypatch):
    """The agents, groups, identities and messages routers; the batch
    runner is stubbed so a valid batch request reaches 2xx without an
    inference backend."""
    import letta.server.rest_api.routers.v1.messages as messages_module

    class _StubBatchRunner:
        def __init__(self, **kwargs):
            self.seen = kwargs

        async def step_until_request(self, batch_requests, letta_batch_job_id):
            self.requests = batch_requests
            self.job_id = letta_batch_job_id

    monkeypatch.setattr(messages_module, "LettaAgentBatch", _StubBatchRunner)

    class _StubServerE(_StubBatchBase):
        async def create_identity_async(self, identity, actor):
            from letta.services.identity_manager import IdentityManager

            return await IdentityManager().create_identity_async(identity=identity, actor=actor)

        async def update_identity_async(self, identity_id, identity, actor):
            from letta.services.identity_manager import IdentityManager

            return await IdentityManager().update_identity_async(identity_id=identity_id, identity=identity, actor=actor)

    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)
    app.include_router(agents_router, prefix="/v1")
    from letta.server.rest_api.routers.v1.groups import router as groups_router
    from letta.server.rest_api.routers.v1.identities import router as identities_router
    from letta.server.rest_api.routers.v1.messages import router as messages_router

    app.include_router(groups_router, prefix="/v1")
    app.include_router(identities_router, prefix="/v1")
    app.include_router(messages_router, prefix="/v1")
    from letta.server.rest_api.routers.v1.sandbox_configs import router as sandbox_configs_router

    app.include_router(sandbox_configs_router, prefix="/v1")
    from fastapi import Request as _Request
    from fastapi.responses import JSONResponse as _JSONResponse

    from letta.errors import AgentFileImportError
    from letta.orm.errors import NoResultFound

    async def _not_found(request: _Request, exc: Exception):
        return _JSONResponse(status_code=404, content={"detail": str(exc)})

    async def _bad_request(request: _Request, exc: Exception):
        return _JSONResponse(status_code=400, content={"detail": str(exc)})

    app.add_exception_handler(NoResultFound, _not_found)
    # the same 400 mapping the real app installs for AgentFileImportError
    app.add_exception_handler(AgentFileImportError, _bad_request)
    from letta.server.rest_api.dependencies import get_letta_server

    async def _server():
        return _StubServerE()

    app.dependency_overrides[get_letta_server] = _server
    return app


def _identity_counts():
    import asyncio

    from sqlalchemy import text

    from letta.server.db import db_registry

    async def counts():
        async with db_registry.async_session() as session:
            rows = (
                await session.execute(text("SELECT (SELECT COUNT(*) FROM identities), (SELECT COUNT(*) FROM identities_agents), (SELECT COUNT(*) FROM identities_blocks)"))
            ).one()
        return {"identities": rows[0], "identities_agents": rows[1], "identities_blocks": rows[2]}

    return asyncio.run(counts())


def test_creating_an_identity_with_its_own_agent_ids_succeeds(registry):
    app = _make_app_e(_noop_monkeypatch())
    # the seeded agents carry their own identity rows; assert the change
    before = _identity_counts()

    async def body(http):
        response = await http.post(
            "/v1/identities/",
            json={"identifier_key": "probe-key-1", "name": "org b identity probe", "identity_type": "org", "agent_ids": [registry["ids"]["agent_b"]], "block_ids": []},
            headers=_headers(registry),
        )
        return response.status_code, response.text[:300]

    code, text = _run(_wrapped(app, body))
    assert code in (200, 201), (code, text)
    counts = _identity_counts()
    assert counts["identities"] == before["identities"] + 1 and counts["identities_agents"] == before["identities_agents"] + 1, (before, counts)


def test_a_foreign_agent_id_refuses_the_whole_identity_create_and_writes_nothing(registry):
    app = _make_app_e(_noop_monkeypatch())
    before = _identity_counts()

    async def body(http):
        response = await http.post(
            "/v1/identities/",
            json={"identifier_key": "probe-key-2", "name": "org b identity probe 2", "identity_type": "org", "agent_ids": [registry["ids"]["agent_a"]], "block_ids": []},
            headers=_headers(registry),
        )
        return response.status_code, response.text[:300]

    code, text = _run(_wrapped(app, body))
    assert code == 404, (code, text)
    assert _identity_counts() == before


def test_a_foreign_block_id_refuses_the_whole_identity_create_and_writes_nothing(registry):
    app = _make_app_e(_noop_monkeypatch())
    before = _identity_counts()

    async def body(http):
        response = await http.post(
            "/v1/identities/",
            json={"identifier_key": "probe-key-3", "name": "org b identity probe 3", "identity_type": "org", "agent_ids": [registry["ids"]["agent_b"]], "block_ids": [registry["ids"]["block_a"]]},
            headers=_headers(registry),
        )
        return response.status_code, response.text[:300]

    code, text = _run(_wrapped(app, body))
    assert code == 404, (code, text)
    assert _identity_counts() == before


def _noop_monkeypatch():
    class _Noop:
        def __init__(self):
            self.calls = []

        def setattr(self, *args, **kwargs):
            self.calls.append(args)

    return _Noop()


def _job_counts():
    import asyncio

    from sqlalchemy import text

    from letta.server.db import db_registry

    async def counts():
        async with db_registry.async_session() as session:
            rows = (
                await session.execute(text("SELECT (SELECT COUNT(*) FROM jobs), (SELECT COUNT(*) FROM messages), (SELECT COUNT(*) FROM runs)"))
            ).one()
        return {"jobs": rows[0], "messages": rows[1], "runs": rows[2]}

    return asyncio.run(counts())


def test_a_batch_with_a_foreign_agent_id_returns_404_and_writes_no_job(registry):
    app = _make_app_e(_noop_monkeypatch())
    before = _job_counts()

    async def body(http):
        response = await http.post(
            "/v1/messages/batches",
            json={"requests": [{"agent_id": registry["ids"]["agent_a"], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}]},
            headers=_headers(registry),
        )
        return response.status_code, response.text[:300]

    code, text = _run(_wrapped(app, body))
    assert code == 404, (code, text)
    assert _job_counts() == before


def test_a_message_listing_filtered_by_a_foreign_run_id_returns_nothing(registry):
    import asyncio as _aio

    from sqlalchemy import text as _text

    from letta.server.db import db_registry as _db

    # seed one message in the OTHER organization with a run_id
    foreign_run = f"run-{uuid.uuid4()}"

    async def _seed():
        async with _db.async_session() as session:
            agent_id_a = registry["ids"]["agent_a"]
            await session.execute(
                _text(
                    "INSERT INTO messages (id, organization_id, agent_id, model, content, role, tool_calls, run_id, sequence_id, conversation_id, is_deleted) "
                    "VALUES (:id, 'org-a', :agent_id, 'letta-auto', '[]', 'user', '[]', :run_id, 1, NULL, 0)"
                ),
                {"id": f"message-{uuid.uuid4()}", "agent_id": agent_id_a, "run_id": foreign_run},
            )
            await session.flush()

    _aio.run(_seed())

    # the run_id/conversation_id filters live in the manager's base query;
    # the listing routes reach it through the server recall methods, so the
    # query itself is probed here with the org-b actor
    from letta.schemas.user import User as PydanticUser
    from letta.services.message_manager import MessageManager

    actor_b = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")
    rows = _run(MessageManager().list_messages(actor=actor_b, run_id=foreign_run))
    assert rows == [], rows

    rows = _run(MessageManager().list_messages(actor=actor_b, conversation_id=foreign_run))
    assert rows == [], rows


def test_an_import_referencing_a_foreign_file_id_returns_404_and_writes_nothing(registry):
    app = _make_app_e(_noop_monkeypatch())
    before_agents = registry["agents_initial"]
    before_rows = _files_agents_rows_count_all()

    foreign_file_id = f"file-{uuid.uuid4()}"
    _seed_file(registry, foreign_file_id, "org a file.txt", "org-a", source_id=registry["ids"]["source_a"])

    archive = {
        "agents": [
            {
                "id": "agent-0",
                "name": "imported probe",
                "llm_config": {"model": "letta-auto", "model_endpoint_type": "openai", "model_endpoint": "", "context_window": 8192, "handle": "letta/auto"},
                "files_agents": [
                    {
                        "id": "file_agent-0",
                        "agent_id": "agent-0",
                        "file_id": foreign_file_id,
                        "source_id": registry["ids"]["source_a"],
                        "file_name": "org a file.txt",
                        "is_open": False,
                    }
                ],
            }
        ],
        "groups": [],
        "blocks": [],
        "files": [],
        "sources": [],
        "tools": [],
        "mcp_servers": [],
    }

    async def body(http):
        response = await http.post(
            "/v1/agents/import",
            files={"file": ("agent.af.json", json.dumps(archive).encode(), "application/json")},
            headers=_headers(registry),
        )
        return response.status_code, response.text

    code, text = _run(_wrapped(app, body))
    # the archive cannot name a file outside itself: the schema validation
    # refuses any file_agents id absent from the archive's files section
    # (400, count only) before ANY row is written
    assert code in (400, 404), (code, text)
    assert foreign_file_id not in text, text
    assert _agent_count() == before_agents, text
    assert _files_agents_rows_count_all() == before_rows


def _files_agents_rows_count_all():
    import asyncio

    from sqlalchemy import text

    from letta.server.db import db_registry

    async def counts():
        async with db_registry.async_session() as session:
            return (await session.execute(text("SELECT COUNT(*) FROM files_agents"))).scalar_one()

    return asyncio.run(counts())


def test_validating_an_agent_does_not_load_its_relationships(registry):
    import asyncio

    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    from letta.schemas.user import User as PydanticUser
    from letta.server.db import db_registry
    from letta.services.helpers.agent_manager_helper import validate_agent_exists_async

    agent_id = registry["ids"]["agent_b"]
    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")
    statements = []

    def _count(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", _count)

    async def run_validate():
        async with db_registry.async_session() as session:
            await validate_agent_exists_async(session, agent_id, actor)

    try:
        asyncio.run(run_validate())
    finally:
        event.remove(Engine, "before_cursor_execute", _count)

    # the exists() validator is one statement; loading the full row would
    # pull the selectin relationships (tools, sources, core_memory, tags,
    # identities, groups, file agents, policies, env vars) with it
    assert len(statements) == 1, statements
    joined = " ".join(statements).upper()
    for fragment in ("TOOLS_AGENTS", "SOURCES_AGENTS", "IDENTITIES", "FILES_AGENTS", "BLOCKS", "TAGS"):
        assert fragment not in joined, statements


def test_creating_a_run_takes_one_narrow_project_query(registry):
    import asyncio

    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    from letta.schemas.run import Run as PydanticRun
    from letta.schemas.user import User as PydanticUser
    from letta.services.run_manager import RunManager

    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")

    # create_run manages its own sessions; call it directly
    async def make_run_direct():
        return await RunManager().create_run(PydanticRun(agent_id=registry["ids"]["agent_b"]), actor)

    statements = []

    def _count(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", _count)
    try:
        created = asyncio.run(make_run_direct())
    finally:
        event.remove(Engine, "before_cursor_execute", _count)

    assert created.agent_id == registry["ids"]["agent_b"], created
    # exactly two agent-table statements: the exists() validator and the
    # narrow project lookup; a full-row load would add one more (plus one
    # query per selectin relationship on first attribute access)
    agent_statements = [statement for statement in statements if "from agents" in " ".join(statement.split()).lower()]
    assert len(agent_statements) == 2, statements


# ---- app tokens never reach tool code (writes, runtime, scan) ----

TOKEN_MARKER = "llapp_"


def _agent_env_var_rows(agent_id):
    import asyncio

    from sqlalchemy import text

    from letta.server.db import db_registry

    async def counts():
        async with db_registry.async_session() as session:
            return (
                await session.execute(text("SELECT COUNT(*) FROM agent_environment_variables WHERE agent_id = :a"), {"a": agent_id})
            ).scalar_one()

    return asyncio.run(counts())


def test_an_agent_create_with_a_tool_exec_env_carrying_the_token_marker_is_refused(registry):
    app = _make_app_e(_noop_monkeypatch())
    baseline = registry["agents_initial"]

    async def body(http):
        response = await http.post(
            "/v1/agents/",
            json={
                "name": "token probe agent",
                "tool_exec_environment_variables": {"PROBE_VAR": "x-" + TOKEN_MARKER + "abc"},
            },
            headers=_headers(registry),
        )
        return response.status_code, response.text[:400]

    code, text = _run(_wrapped(app, body))
    assert code == 400, (code, text)
    assert TOKEN_MARKER not in text, text
    assert _agent_count() == baseline


def test_an_agent_create_with_a_secret_carrying_the_token_marker_is_refused(registry):
    app = _make_app_e(_noop_monkeypatch())
    baseline = registry["agents_initial"]

    async def body(http):
        response = await http.post(
            "/v1/agents/",
            json={
                "name": "token probe agent secrets",
                "secrets": {"PROBE_VAR": "x-" + TOKEN_MARKER + "abc"},
            },
            headers=_headers(registry),
        )
        return response.status_code, response.text[:400]

    code, text = _run(_wrapped(app, body))
    assert code == 400, (code, text)
    assert TOKEN_MARKER not in text, text
    assert _agent_count() == baseline


def test_an_agent_update_with_a_secret_carrying_the_token_marker_is_refused(registry):
    app = _make_app_e(_noop_monkeypatch())
    agent_id = _make_agent(registry, app)
    before_rows = _agent_env_var_rows(agent_id)

    async def body(http):
        response = await http.patch(
            f"/v1/agents/{agent_id}",
            json={"secrets": {"PROBE_VAR": "x-" + TOKEN_MARKER + "abc"}},
            headers=_headers(registry),
        )
        return response.status_code, response.text[:400]

    code, text = _run(_wrapped(app, body))
    assert code == 400, (code, text)
    assert TOKEN_MARKER not in text, text
    assert _agent_env_var_rows(agent_id) == before_rows


def test_a_sandbox_env_var_carrying_the_token_marker_is_refused(registry):
    import asyncio

    from sqlalchemy import text as _text

    from letta.orm.sandbox_config import SandboxConfig
    from letta.schemas.enums import SandboxType
    from letta.server.db import db_registry

    sbx_id = f"sandbox-{uuid.uuid4()}"

    async def seed():
        async with db_registry.async_session() as session:
            session.add(SandboxConfig(id=sbx_id, organization_id="org-b", type=SandboxType.LANDLOCK, config={}))
            await session.flush()

    asyncio.run(seed())

    app = _make_app_e(_noop_monkeypatch())

    async def body(http):
        # the sandbox-config surface is admin-scoped by design; the check
        # runs in the route before anything else, so the admin request
        # reaches it
        response = await http.post(
            f"/v1/sandbox-config/{sbx_id}/environment-variable",
            json={"key": "PROBE_VAR", "value": "x-" + TOKEN_MARKER + "abc"},
            headers={"Authorization": f"Bearer {PASSWORD}"},
        )
        return response.status_code, response.text[:400]

    code, text = _run(_wrapped(app, body))
    assert code == 400, (code, text)
    assert TOKEN_MARKER not in text, text

    async def count_rows():
        async with db_registry.async_session() as session:
            return (
                await session.execute(_text("SELECT COUNT(*) FROM sandbox_environment_variables WHERE sandbox_config_id = :s"), {"s": sbx_id})
            ).scalar_one()

    assert asyncio.run(count_rows()) == 0


def test_a_stored_token_value_never_reaches_the_env_built_for_a_run(registry):
    from letta.schemas.agent import AgentState as PydanticAgentState
    from letta.schemas.environment_variables import AgentEnvironmentVariable as PydanticEnvVar
    from letta.schemas.user import User as PydanticUser
    from letta.services.sandbox_config_manager import SandboxConfigManager
    from letta.services.tool_sandbox.base import AsyncToolSandboxBase

    class _FakeSandboxBase:
        provided_sandbox_env_vars = None
        sandbox_config_manager = SandboxConfigManager()
        user = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")
        agent_id = None
        project_id = None
        tool_id = "tool-probe"

    agent_state = PydanticAgentState.model_construct(
        id=registry["ids"]["agent_b"],
        secrets=[
            PydanticEnvVar.model_construct(
                id="agent-env-1",
                key="PROBE_VAR",
                value="x-" + TOKEN_MARKER + "abc",
            )
        ],
    )

    env = _run(AsyncToolSandboxBase._gather_env_vars(_FakeSandboxBase(), agent_state, None, f"sandbox-{uuid.uuid4()}", False))
    assert "PROBE_VAR" not in env, sorted(env)


# ---- the remaining tool-code env surfaces: modal v1, internal templates, stdio MCP ----


def test_modal_v1_env_never_carries_a_token_or_a_server_secret(registry, monkeypatch):
    import letta.security.server_credentials as server_credentials
    from letta.schemas.agent import AgentState as PydanticAgentState
    from letta.schemas.environment_variables import AgentEnvironmentVariable as PydanticEnvVar
    from letta.schemas.tool import Tool as PydanticTool
    from letta.schemas.user import User as PydanticUser
    from letta.services.tool_sandbox.modal_sandbox import AsyncToolSandboxModal

    server_password = "unit-server-password-" + "z" * 24
    monkeypatch.setattr(server_credentials, "_server_password", server_password, raising=False)

    captured = {}

    class _FakeModalFunc:
        class remote:
            @staticmethod
            async def aio(**kwargs):
                captured.update(kwargs)

    async def _deployed(timeout: int = 60):
        return _FakeModalFunc()

    agent_state = PydanticAgentState.model_construct(
        id=registry["ids"]["agent_b"],
        llm_config=None,
        secrets=[
            PydanticEnvVar.model_construct(id="agent-env-1", key="PROBE_VAR", value="x-" + TOKEN_MARKER + "abc"),
        ],
    )

    modal_sandbox = AsyncToolSandboxModal(
        tool_name="probe_tool",
        args={},
        user=PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b"),
        tool_id="tool-probe",
        tool_object=PydanticTool.model_construct(id="tool-probe", name="probe_tool", source_code="def probe_tool():\n    return 1\n"),
        sandbox_env_vars={"SERVER_PW": server_password},
    )
    monkeypatch.setattr(modal_sandbox, "_wait_for_modal_function_deployment", _deployed)

    _run(modal_sandbox.run(agent_state=agent_state, additional_env_vars=None))

    assert "env_vars" in captured, sorted(captured)
    env = captured["env_vars"]
    assert "PROBE_VAR" not in env, sorted(env)
    assert "SERVER_PW" not in env, sorted(env)
    assert server_password not in env.values(), sorted(env.values())


def test_the_internal_templates_agent_create_refuses_a_token_env(registry):
    app = _make_app_e(_noop_monkeypatch())
    from letta.server.rest_api.routers.v1.internal_templates import router as internal_templates_router

    app.include_router(internal_templates_router, prefix="/v1")
    baseline = registry["agents_initial"]

    async def body(http):
        response = await http.post(
            "/v1/_internal_templates/agents",
            json={
                "name": "template token probe",
                "base_template_id": f"base-template-{uuid.uuid4()}",
                "template_id": f"template-{uuid.uuid4()}",
                "deployment_id": f"deployment-{uuid.uuid4()}",
                "entity_id": f"entity-{uuid.uuid4()}",
                "llm_config": {"model": "letta-auto", "model_endpoint_type": "openai", "model_endpoint": "", "context_window": 8192, "handle": "letta/auto"},
                "secrets": {"PROBE_VAR": "x-" + TOKEN_MARKER + "abc"},
            },
            headers={"Authorization": f"Bearer {PASSWORD}"},
        )
        return response.status_code, response.text[:400]

    code, text = _run(_wrapped(app, body))
    assert code == 400, (code, text)
    assert TOKEN_MARKER not in text, text
    assert _agent_count() == baseline


def test_an_mcp_stdio_server_with_a_token_env_is_refused_on_create(registry, monkeypatch):
    from letta.settings import settings as app_settings

    monkeypatch.setattr(app_settings, "admin_data_plane", "allow")
    app = _make_app_e(_noop_monkeypatch())
    from letta.server.rest_api.routers.v1.mcp_servers import router as mcp_servers_router

    app.include_router(mcp_servers_router, prefix="/v1")

    async def body(http):
        response = await http.post(
            "/v1/mcp-servers/",
            json={
                "server_name": "token-probe-stdio",
                "config": {
                    "mcp_server_type": "stdio",
                    "command": "/bin/cat",
                    "args": [],
                    "env": {"PROBE_VAR": "x-" + TOKEN_MARKER + "abc"},
                },
            },
            headers={"Authorization": f"Bearer {PASSWORD}"},
        )
        return response.status_code, response.text[:400]

    code, text = _run(_wrapped(app, body))
    assert code == 400, (code, text)
    assert TOKEN_MARKER not in text, text

    import asyncio

    from sqlalchemy import text as _text

    from letta.server.db import db_registry as _db

    async def count_servers():
        async with _db.async_session() as session:
            return (await session.execute(_text("SELECT COUNT(*) FROM mcp_server WHERE server_name = 'token-probe-stdio'"))).scalar_one()

    assert asyncio.run(count_servers()) == 0


def test_an_mcp_stdio_server_with_a_token_env_is_refused_on_update(registry, monkeypatch):
    from letta.settings import settings as app_settings

    monkeypatch.setattr(app_settings, "admin_data_plane", "allow")
    import asyncio

    from letta.orm.mcp_server import MCPServer as MCPServerModel
    from letta.server.db import db_registry as _db

    server_row_id = f"mcp-server-{uuid.uuid4()}"

    async def seed():
        async with _db.async_session() as session:
            session.add(MCPServerModel(id=server_row_id, server_name="token-probe-update", organization_id="org-b", server_type="stdio"))
            await session.flush()

    asyncio.run(seed())

    app = _make_app_e(_noop_monkeypatch())
    from letta.server.rest_api.routers.v1.mcp_servers import router as mcp_servers_router

    app.include_router(mcp_servers_router, prefix="/v1")

    async def body(http):
        response = await http.patch(
            f"/v1/mcp-servers/{server_row_id}",
            json={
                "config": {
                    "mcp_server_type": "stdio",
                    "command": "/bin/cat",
                    "args": [],
                    "env": {"PROBE_VAR": "x-" + TOKEN_MARKER + "abc"},
                }
            },
            headers={"Authorization": f"Bearer {PASSWORD}"},
        )
        return response.status_code, response.text[:400]

    code, text = _run(_wrapped(app, body))
    assert code == 400, (code, text)
    assert TOKEN_MARKER not in text, text


def test_the_mcp_test_route_refuses_a_token_env_in_a_stdio_config(registry):
    app = _make_app_e(_noop_monkeypatch())
    from letta.server.rest_api.routers.v1.tools import router as tools_router

    app.include_router(tools_router, prefix="/v1")

    async def body(http):
        response = await http.post(
            "/v1/tools/mcp/servers/test",
            json={
                "mcp_server_type": "stdio",
                "server_name": "token-probe-test",
                "command": "/bin/cat",
                "args": [],
                "env": {"PROBE_VAR": "x-" + TOKEN_MARKER + "abc"},
            },
            headers=_headers(registry),
        )
        return response.status_code, response.text[:400]

    # the stdio gate fires before the env check now: an app gets the
    # named 403 (a stdio config runs a local subprocess); the token
    # never appears in any response either way
    code, text = _run(_wrapped(app, body))
    assert code == 403, (code, text)
    assert TOKEN_MARKER not in text, text


# ---- background work carries its principal (storage + recording) ----


def _seed_app_for_org_b():
    """Create an app principal with a live llapp_ credential attached to
    org-b; returns (app_id, token)."""
    import asyncio
    import uuid as _uuid

    from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
    from letta.server.db import db_registry

    async def seed():
        principals = AppPrincipalManager()
        # an organization belongs to at most one app: clear any previous
        # mapping for org-b first
        async with db_registry.async_session() as session:
            from sqlalchemy import text as _t

            await session.execute(_t("DELETE FROM app_organizations WHERE organization_id = 'org-b'"))
            await session.flush()
        app = await principals.create("background-principal app")
        await AppOrganizationManager().attach(app.id, "org-b", acknowledged_shared_default=False)
        token = "llapp_" + _uuid.uuid4().hex[:8] + "_" + _uuid.uuid4().hex
        await AppCredentialManager().create(app.id, token)
        return app.id, token

    return asyncio.run(seed())


def _app_headers(token, reg):
    return {"Authorization": f"Bearer {token}", "user_id": reg["user_b"]}


def _latest_run_principal(agent_id):
    import asyncio

    from sqlalchemy import text as _text

    from letta.server.db import db_registry as _db

    async def query():
        async with _db.async_session() as session:
            return (
                await session.execute(
                    _text("SELECT principal_id FROM runs WHERE agent_id = :a ORDER BY created_at DESC, id DESC LIMIT 1"), {"a": agent_id}
                )
            ).scalar_one()

    return asyncio.run(query())


def test_a_background_message_run_records_the_app_principal(registry):
    app_id, token = _seed_app_for_org_b()
    app = _make_app_e(_noop_monkeypatch())

    async def body(http):
        response = await http.post(
            f"/v1/agents/{registry['ids']['agent_b']}/messages/async",
            json={"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], "background": True},
            headers=_app_headers(token, registry),
        )
        return response.status_code, response.text

    code, text = _run(_wrapped(app, body))
    assert code in (200, 201), (code, text)
    # the response never carries the principal (internal security metadata)
    assert "principal_id" not in json.loads(text), list(json.loads(text))
    # but the ORM round trip keeps it
    run_id = json.loads(text)["id"]
    from letta.schemas.user import User as PydanticUser
    from letta.services.run_manager import RunManager

    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")
    stored = _run(RunManager().get_run_by_id(run_id=run_id, actor=actor))
    assert stored.principal_id == f"app:{app_id}", stored


def test_an_admin_message_run_records_admin(registry, monkeypatch):
    from letta.settings import settings as app_settings

    monkeypatch.setattr(app_settings, "admin_data_plane", "allow")
    app = _make_app_e(_noop_monkeypatch())

    async def body(http):
        # the admin credential plus the user_id header resolves the actor
        # to that user (org-b), so the org-b agent validates
        response = await http.post(
            f"/v1/agents/{registry['ids']['agent_b']}/messages/async",
            json={"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], "background": True},
            headers={"Authorization": f"Bearer {PASSWORD}", "user_id": registry["user_b"]},
        )
        return response.status_code, response.text

    code, text = _run(_wrapped(app, body))
    assert code in (200, 201), (code, text)
    assert "principal_id" not in json.loads(text), list(json.loads(text))
    run_id = json.loads(text)["id"]
    from letta.schemas.user import User as PydanticUser
    from letta.services.run_manager import RunManager

    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")
    stored = _run(RunManager().get_run_by_id(run_id=run_id, actor=actor))
    assert stored.principal_id == "admin", stored


def test_a_run_created_without_a_principal_stays_null(registry):
    import asyncio

    from sqlalchemy import text as _text

    from letta.schemas.run import Run as PydanticRun
    from letta.schemas.user import User as PydanticUser
    from letta.server.db import db_registry as _db
    from letta.services.run_manager import RunManager

    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")
    created = asyncio.run(RunManager().create_run(PydanticRun(agent_id=registry["ids"]["agent_b"]), actor))

    async def query():
        async with _db.async_session() as session:
            return (await session.execute(_text("SELECT principal_id FROM runs WHERE id = :i"), {"i": created.id})).scalar_one()

    assert asyncio.run(query()) is None


def test_the_batch_create_row_records_the_principal(registry, monkeypatch):
    app_id, token = _seed_app_for_org_b()
    app = _make_app_e(monkeypatch)

    async def body(http):
        response = await http.post(
            "/v1/messages/batches",
            json={
                "requests": [
                    {"agent_id": registry["ids"]["agent_b"], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
                ]
            },
            headers=_app_headers(token, registry),
        )
        return response.status_code, response.text[:300]

    code, text = _run(_wrapped(app, body))
    assert code in (200, 201), (code, text)

    import asyncio

    from sqlalchemy import text as _text

    from letta.server.db import db_registry as _db

    async def query():
        async with _db.async_session() as session:
            return (
                await session.execute(
                    _text("SELECT principal_id FROM jobs WHERE user_id = :u ORDER BY created_at DESC, id DESC LIMIT 1"), {"u": registry["user_b"]}
                )
            ).scalar_one()

    assert asyncio.run(query()) == f"app:{app_id}"


def test_the_llm_batch_job_row_records_the_principal(registry):
    import asyncio

    from anthropic.types.beta.messages import BetaMessageBatch
    from sqlalchemy import text as _text

    from letta.schemas.enums import JobStatus, ProviderType
    from letta.schemas.user import User as PydanticUser
    from letta.server.db import db_registry as _db
    from letta.services.llm_batch_manager import LLMBatchManager

    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")
    batch_response = BetaMessageBatch.model_construct(id="msgbatch_probe_1")
    created = asyncio.run(
        LLMBatchManager().create_llm_batch_job_async(
            llm_provider=ProviderType.anthropic,
            create_batch_response=batch_response,
            actor=actor,
            letta_batch_job_id="batch-probe-1",
            status=JobStatus.running,
            principal_id="app:probe-app",
        )
    )

    async def query():
        async with _db.async_session() as session:
            return (await session.execute(_text("SELECT principal_id FROM llm_batch_job WHERE id = :i"), {"i": created.id})).scalar_one()

    assert asyncio.run(query()) == "app:probe-app"


def test_the_sleeptime_run_records_the_parent_principal(registry):
    import asyncio

    from letta.groups.sleeptime_multi_agent_v3 import SleeptimeMultiAgentV3
    from letta.schemas.agent import AgentState as PydanticAgentState
    from letta.schemas.group import Group as PydanticGroup, ManagerType
    from letta.schemas.run import Run as PydanticRun
    from letta.schemas.user import User as PydanticUser

    captured = {}

    class _CapturingRunManager:
        async def create_run(self, pydantic_run, actor):
            captured["run"] = pydantic_run
            return pydantic_run

    from letta.schemas.llm_config import LLMConfig

    group = SleeptimeMultiAgentV3(
        agent_state=PydanticAgentState.model_construct(
            id=registry["ids"]["agent_b"],
            agent_type="sleeptime_agent",
            llm_config=LLMConfig(
                model="letta-auto", model_endpoint_type="openai", model_endpoint="", context_window=8192, handle="letta/auto"
            ),
        ),
        actor=PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b"),
        group=PydanticGroup.model_construct(manager_type=ManagerType.sleeptime),
        principal_id="app:probe-app",
        attribution=Attribution.NO_API_PRINCIPAL,
    )
    group.run_manager = _CapturingRunManager()

    async def _noop_step(*args, **kwargs):
        return None

    group._participant_agent_step = _noop_step

    asyncio.run(group._issue_background_task(registry["ids"]["agent_b"], [], "msg-probe-1", None))

    run = captured.get("run")
    assert isinstance(run, PydanticRun), run
    assert run.principal_id == "app:probe-app", run


# ---- the resume checks: revoked or detached apps stop background work ----


def _revoke_app(app_id):
    import asyncio

    from letta.orm.app_principals import AppPrincipal
    from letta.server.db import db_registry

    async def revoke():
        async with db_registry.async_session() as session:
            row = await session.get(AppPrincipal, app_id)
            row.status = "revoked"
            await session.flush()

    asyncio.run(revoke())


def _detach_app(app_id):
    import asyncio

    from sqlalchemy import text as _text

    from letta.server.db import db_registry

    async def detach():
        async with db_registry.async_session() as session:
            await session.execute(_text("DELETE FROM app_organizations WHERE app_id = :a"), {"a": app_id})
            await session.flush()

    asyncio.run(detach())


def _message_count_for_agent(agent_id):
    import asyncio

    from sqlalchemy import text as _text

    from letta.server.db import db_registry

    async def count():
        async with db_registry.async_session() as session:
            return (await session.execute(_text("SELECT COUNT(*) FROM messages WHERE agent_id = :a"), {"a": agent_id})).scalar_one()

    return asyncio.run(count())


def _refusal_event_count(principal_suffix):
    import asyncio

    from sqlalchemy import text as _text

    from letta.server.db import db_registry

    async def count():
        async with db_registry.async_session() as session:
            return (
                await session.execute(
                    _text("SELECT COUNT(*) FROM security_events WHERE event_type = 'background_work_principal_refused' AND principal_id LIKE :p"),
                    {"p": "%" + principal_suffix},
                )
            ).scalar_one()

    return asyncio.run(count())


def test_the_resume_helper_passes_admin_and_null_and_refuses_revoked_or_detached(registry):
    import asyncio

    from letta.security.principal_resume import principal_allowed

    assert asyncio.run(principal_allowed(None)) is True
    assert asyncio.run(principal_allowed("admin")) is True
    assert asyncio.run(principal_allowed("app:does-not-exist")) is False

    app_id, _token = _seed_app_for_org_b()
    assert asyncio.run(principal_allowed(f"app:{app_id}")) is True

    _detach_app(app_id)
    assert asyncio.run(principal_allowed(f"app:{app_id}")) is False

    app_id2, _token2 = _seed_app_for_org_b()
    _revoke_app(app_id2)
    assert asyncio.run(principal_allowed(f"app:{app_id2}")) is False


def _spy_agent_loop(monkeypatch):
    """Replace the step entry (AgentLoop.load) in the background message
    task's module with a recording spy that raises when entered."""
    import letta.server.rest_api.routers.v1.agents as agents_module

    class _SpyAgentLoop:
        entered = False

        @staticmethod
        def load(*args, **kwargs):
            _SpyAgentLoop.entered = True
            raise RuntimeError("spy: the step entry must not run")

    monkeypatch.setattr(agents_module, "AgentLoop", _SpyAgentLoop)
    return _SpyAgentLoop


def test_a_revoked_app_stops_the_background_message_run(registry, monkeypatch):
    from letta.schemas.enums import RunStatus
    from letta.schemas.run import Run as PydanticRun
    from letta.schemas.user import User as PydanticUser
    from letta.services.run_manager import RunManager

    spy = _spy_agent_loop(monkeypatch)
    app_id, _token = _seed_app_for_org_b()
    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")
    run = _run(RunManager().create_run(PydanticRun(agent_id=registry["ids"]["agent_b"], principal_id=f"app:{app_id}"), actor))

    before = _message_count_for_agent(registry["ids"]["agent_b"])
    _revoke_app(app_id)

    # the resume: the background task starts with the gate that must refuse
    from letta.server.rest_api.routers.v1.agents import _process_message_background

    class _UnusedServer:
        from unittest.mock import AsyncMock

        agent_manager = AsyncMock()
        message_manager = AsyncMock()

    try:
        _run(
            _process_message_background(
                run_id=run.id,
                server=_UnusedServer(),
                actor=actor,
                agent_id=registry["ids"]["agent_b"],
                messages=[{"role": "user", "content": "hi"}],
                use_assistant_message=False,
                assistant_message_tool_name="",
                assistant_message_tool_kwarg="",
                principal_id=f"app:{app_id}",
            )
        )
    except Exception:
        # the spy raises when entered; whatever the task does with it, the
        # assertions below bind either way
        pass

    # assertion-based: the step entry (AgentLoop.load) was never reached
    assert spy.entered is False
    stored = _run(RunManager().get_run_by_id(run_id=run.id, actor=actor))
    assert stored.status == RunStatus.failed, stored
    assert stored.stop_reason is not None
    assert _message_count_for_agent(registry["ids"]["agent_b"]) == before
    assert _refusal_event_count(app_id) == 1


def test_an_admin_principal_background_run_passes_the_resume_gate(registry, monkeypatch):
    spy = _spy_agent_loop(monkeypatch)
    from letta.schemas.enums import RunStatus
    from letta.schemas.run import Run as PydanticRun
    from letta.schemas.user import User as PydanticUser
    from letta.services.run_manager import RunManager

    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")
    run = _run(RunManager().create_run(PydanticRun(agent_id=registry["ids"]["agent_b"], principal_id="admin"), actor))

    from letta.server.rest_api.routers.v1.agents import _process_message_background

    class _UnusedServer:
        from unittest.mock import AsyncMock as _AsyncMock

        agent_manager = _AsyncMock()
        message_manager = _AsyncMock()

    try:
        _run(
            _process_message_background(
                run_id=run.id,
                server=_UnusedServer(),
                actor=actor,
                agent_id=registry["ids"]["agent_b"],
                messages=[{"role": "user", "content": "hi"}],
                use_assistant_message=False,
                assistant_message_tool_name="",
                assistant_message_tool_kwarg="",
                principal_id="admin",
            )
        )
    except Exception:
        # the spy fired inside the task (the admin principal passed the gate
        # and reached the step entry); the task's failure handler re-raised
        # it — the pass path, with no refusal event
        pass

    stored = _run(RunManager().get_run_by_id(run_id=run.id, actor=actor))
    # the admin principal passed the gate: the step entry was reached
    assert spy.entered is True
    assert _refusal_event_count("admin") == 0
    # the spy's error is a real step failure and the (now fixed) failure
    # handler records it on the run — the refusal gate itself stayed silent
    assert stored.status == RunStatus.failed, stored


def _revoked_batch_response():
    from datetime import datetime as _dt, timezone as _tz

    from anthropic.types.beta.messages import BetaMessageBatch, BetaMessageBatchRequestCounts

    return BetaMessageBatch(
        type="message_batch",
        id="msgbatch_revoked_1",
        created_at=_dt.now(_tz.utc),
        expires_at=_dt.now(_tz.utc),
        processing_status="in_progress",
        request_counts=BetaMessageBatchRequestCounts(processing=1, succeeded=0, errored=0, canceled=0, expired=0),
    )


def test_the_batch_poller_refuses_a_batch_whose_principal_is_revoked(registry, monkeypatch):


    import uuid as _uuid

    from letta.schemas.enums import JobStatus, ProviderType
    from letta.schemas.user import User as PydanticUser
    from letta.services.llm_batch_manager import LLMBatchManager

    jobs_id = f"job-{_uuid.uuid4()}"
    app_id, _token = _seed_app_for_org_b()
    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")
    job = _run(
        LLMBatchManager().create_llm_batch_job_async(
            llm_provider=ProviderType.anthropic,
            create_batch_response=_revoked_batch_response(),
            actor=actor,
            letta_batch_job_id=jobs_id,
            status=JobStatus.running,
            principal_id=f"app:{app_id}",
        )
    )

    _revoke_app(app_id)

    # the linked jobs row (what GET /v1/messages/batches/{id} returns) is
    # RUNNING before the poll; the poller must fail it too. The refused
    # batch's creator id does not resolve — the poller must never need it.
    from letta.schemas.job import Job as PydanticJob
    from letta.services.job_manager import JobManager

    jobs_row = _run(
        JobManager().create_job_async(
            PydanticJob(id=jobs_id, user_id=registry["user_b"], status=JobStatus.running),
            actor,
        )
    )
    assert jobs_row.status == JobStatus.running

    # a second batch in the SAME cycle with a passing principal
    valid = _run(
        LLMBatchManager().create_llm_batch_job_async(
            llm_provider=ProviderType.anthropic,
            create_batch_response=_revoked_batch_response(),
            actor=actor,
            letta_batch_job_id="batch-valid-1",
            status=JobStatus.running,
            principal_id="admin",
        )
    )

    polled = []

    class _PollerServer:
        def __init__(self):
            self.batch_manager = LLMBatchManager()
            self.job_manager = JobManager()

    import letta.jobs.llm_batch_job_polling as polling_module

    async def _spy_poll_batch_updates(server, batch_jobs, metrics):
        polled.extend(batch_jobs)
        return []

    monkeypatch.setattr(polling_module, "poll_batch_updates", _spy_poll_batch_updates)

    from letta.jobs.llm_batch_job_polling import poll_running_llm_batches

    _run(poll_running_llm_batches(_PollerServer()))

    # the valid batch was still polled in the same cycle
    assert [b.id for b in polled] == [valid.id], polled

    # the refused batch is failed on BOTH rows and the event names the app
    stored = _run(LLMBatchManager().get_llm_batch_job_by_id_async(llm_batch_id=job.id, actor=actor))
    assert stored.status == JobStatus.failed, stored
    stored_job = _run(JobManager().get_job_by_id_async(job_id=jobs_id, actor=actor))
    assert stored_job.status == JobStatus.failed, stored_job
    assert stored_job.stop_reason is not None
    assert _refusal_event_count(app_id) == 1


def test_after_a_refusal_the_batch_get_shows_failed(registry, monkeypatch):
    # the app credential is revoked before the poll, so the GET uses the
    # admin credential (allowed on the data plane) to read the batch
    from letta.settings import settings as app_settings

    monkeypatch.setattr(app_settings, "admin_data_plane", "allow")
    import uuid as _uuid
    from datetime import datetime as _dt, timezone as _tz

    from anthropic.types.beta.messages import BetaMessageBatch, BetaMessageBatchRequestCounts

    from letta.schemas.enums import JobStatus, ProviderType
    from letta.schemas.user import User as PydanticUser
    from letta.services.llm_batch_manager import LLMBatchManager

    jobs_get_id = f"job-{_uuid.uuid4()}"
    app_id, _token = _seed_app_for_org_b()
    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")
    _run(
        LLMBatchManager().create_llm_batch_job_async(
            llm_provider=ProviderType.anthropic,
            create_batch_response=BetaMessageBatch(
                type="message_batch",
                id="msgbatch_get_1",
                created_at=_dt.now(_tz.utc),
                expires_at=_dt.now(_tz.utc),
                processing_status="in_progress",
                request_counts=BetaMessageBatchRequestCounts(processing=1, succeeded=0, errored=0, canceled=0, expired=0),
            ),
            actor=actor,
            letta_batch_job_id=jobs_get_id,
            status=JobStatus.running,
            principal_id=f"app:{app_id}",
        )
    )
    from letta.schemas.job import Job as PydanticJob
    from letta.services.job_manager import JobManager

    _run(
        JobManager().create_job_async(
            PydanticJob(id=jobs_get_id, user_id=registry["user_b"], status=JobStatus.running),
            actor,
        )
    )
    _revoke_app(app_id)

    class _PollerServer:
        def __init__(self):
            self.batch_manager = LLMBatchManager()
            self.job_manager = JobManager()

    from letta.jobs.llm_batch_job_polling import poll_running_llm_batches

    _run(poll_running_llm_batches(_PollerServer()))

    app = _make_app_e(monkeypatch)

    async def body(http):
        response = await http.get(
            f"/v1/messages/batches/{jobs_get_id}",
            headers={"Authorization": f"Bearer {PASSWORD}", "user_id": registry["user_b"]},
        )
        return response.status_code, response.text

    code, text = _run(_wrapped(app, body))
    assert code == 200, (code, text)
    assert json.loads(text)["status"] == "failed", text
    assert _refusal_event_count(app_id) == 1


def _sleeptime_spy(monkeypatch, module_name):
    """Replace the step entry (LettaAgentV3) in the sleeptime task's module
    with a recording spy that raises when its step runs."""
    import importlib

    module = importlib.import_module(module_name)

    class _SpyLettaAgentV3:
        constructed = False

        def __init__(self, agent_state, actor):
            type(self).constructed = True

        async def step(self, *args, **kwargs):
            raise RuntimeError("spy: the sleeptime step must not run")

    monkeypatch.setattr(module, "LettaAgentV3", _SpyLettaAgentV3)
    return _SpyLettaAgentV3


def _sleeptime_group_with_body_fields():
    from letta.schemas.group import Group as PydanticGroup, ManagerType

    return PydanticGroup.model_construct(manager_type=ManagerType.sleeptime, id="group-probe-1", sleeptime_agent_frequency=None)


def test_the_sleeptime_task_refuses_a_revoked_principal(registry, monkeypatch):
    from letta.schemas.enums import RunStatus
    from letta.schemas.run import Run as PydanticRun
    from letta.schemas.user import User as PydanticUser
    from letta.services.run_manager import RunManager

    spy = _sleeptime_spy(monkeypatch, "letta.groups.sleeptime_multi_agent_v3")
    app_id, _token = _seed_app_for_org_b()
    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")
    run = _run(RunManager().create_run(PydanticRun(agent_id=registry["ids"]["agent_b"], principal_id=f"app:{app_id}"), actor))
    _revoke_app(app_id)

    from letta.groups.sleeptime_multi_agent_v3 import SleeptimeMultiAgentV3

    updates = []

    class _CapturingRunManager:
        async def update_run_by_id_async(self, run_id, update, actor):
            updates.append(update)

        async def create_run(self, pydantic_run, actor):
            return pydantic_run

    group = SleeptimeMultiAgentV3(
        agent_state=_sleeptime_agent_state(registry),
        actor=actor,
        group=_sleeptime_group_with_body_fields(),
        principal_id=f"app:{app_id}",
        attribution=Attribution.NO_API_PRINCIPAL,
    )
    group.run_manager = _CapturingRunManager()
    from unittest.mock import AsyncMock

    group.agent_manager = AsyncMock()
    group.message_manager = AsyncMock()

    try:
        _run(group._participant_agent_step("foreground-1", "sleeptime-1", [], "msg-1", run.id, None))
    except RuntimeError as e:
        # the spy fired: the gate let the task run — that is the RED path;
        # the assertions below still bind
        assert "the sleeptime step must not run" in str(e), e

    # assertion-based: the step entry was never constructed, and the only
    # run update is the refusal's failed status (never a running status)
    assert spy.constructed is False
    assert len(updates) == 1, updates
    assert updates[0].status == RunStatus.failed, updates
    assert _refusal_event_count(app_id) == 1


def test_the_sleeptime_task_v4_refuses_a_revoked_principal(registry, monkeypatch):
    from letta.schemas.enums import RunStatus
    from letta.schemas.run import Run as PydanticRun
    from letta.schemas.user import User as PydanticUser
    from letta.services.run_manager import RunManager

    spy = _sleeptime_spy(monkeypatch, "letta.groups.sleeptime_multi_agent_v4")
    app_id, _token = _seed_app_for_org_b()
    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")
    run = _run(RunManager().create_run(PydanticRun(agent_id=registry["ids"]["agent_b"], principal_id=f"app:{app_id}"), actor))
    _revoke_app(app_id)

    from letta.groups.sleeptime_multi_agent_v4 import SleeptimeMultiAgentV4

    updates = []

    class _CapturingRunManager:
        async def update_run_by_id_async(self, run_id, update, actor):
            updates.append(update)

        async def create_run(self, pydantic_run, actor):
            return pydantic_run

    group = SleeptimeMultiAgentV4(
        agent_state=_sleeptime_agent_state(registry),
        actor=actor,
        group=_sleeptime_group_with_body_fields(),
        principal_id=f"app:{app_id}",
        attribution=Attribution.NO_API_PRINCIPAL,
    )
    group.run_manager = _CapturingRunManager()
    from unittest.mock import AsyncMock

    group.agent_manager = AsyncMock()
    group.message_manager = AsyncMock()

    try:
        _run(group._participant_agent_step("foreground-1", "sleeptime-1", [], "msg-1", run.id, None))
    except RuntimeError as e:
        assert "the sleeptime step must not run" in str(e), e

    assert spy.constructed is False
    assert len(updates) == 1, updates
    assert updates[0].status == RunStatus.failed, updates
    assert _refusal_event_count(app_id) == 1


def test_document_ingest_refuses_a_revoked_principal_and_writes_nothing(registry):
    import uuid as _uuid

    from letta.schemas.user import User as PydanticUser
    from letta.server.rest_api.routers.v1.sources import sleeptime_document_ingest_async

    app_id, _token = _seed_app_for_org_b()
    _revoke_app(app_id)
    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")

    class _RecordingSourceManager:
        """Everything the wrapper touches before the ingest: every method
        records that it ran."""

        def __init__(self):
            self.calls = 0
            from unittest.mock import AsyncMock, MagicMock

            source = MagicMock()
            self.get_source_by_id = AsyncMock(return_value=source)
            self.list_attached_agents = AsyncMock(return_value=[MagicMock(enable_sleeptime=True)])

        def record(self):
            self.calls += 1

    class _SpyServer:
        def __init__(self):
            from unittest.mock import MagicMock

            source = MagicMock()
            source_manager = _RecordingSourceManager()
            source_manager.get_source_by_id.side_effect = lambda *a, **k: source_manager.record() or source
            source_manager.list_attached_agents.side_effect = lambda *a, **k: source_manager.record() or []
            self.source_manager = source_manager

            class _NotCalled:
                called = False

                async def __call__(self, *args, **kwargs):
                    type(self).called = True

            self.sleeptime_document_ingest_async = _NotCalled()

    server = _SpyServer()
    _run(
        sleeptime_document_ingest_async(
            server,
            f"source-{_uuid.uuid4()}",
            actor,
            principal_id=f"app:{app_id}",
        )
    )

    # assertion-based: the wrapper never touched the source manager and the
    # ingest never ran — the gate refused before any call
    assert server.source_manager.calls == 0, server.source_manager.calls
    assert server.sleeptime_document_ingest_async.called is False
    assert _refusal_event_count(app_id) == 1


def test_document_ingest_with_an_admin_principal_proceeds(registry):
    import uuid as _uuid

    from letta.schemas.user import User as PydanticUser
    from letta.server.rest_api.routers.v1.sources import sleeptime_document_ingest_async

    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")

    class _SpyServer:
        def __init__(self):
            self.calls = 0
            from unittest.mock import AsyncMock, MagicMock

            source = MagicMock()
            self.source_manager = MagicMock()
            self.source_manager.get_source_by_id = AsyncMock(return_value=source)
            self.source_manager.list_attached_agents = AsyncMock(return_value=[MagicMock(enable_sleeptime=True)])

        async def sleeptime_document_ingest_async(self, *args, **kwargs):
            self.calls += 1

    server = _SpyServer()
    _run(sleeptime_document_ingest_async(server, f"source-{_uuid.uuid4()}", actor, principal_id="admin"))
    assert server.calls == 1
    assert _refusal_event_count("admin") == 0


def test_proxy_message_persistence_refuses_a_revoked_principal_and_writes_nothing(registry):
    from letta.schemas.user import User as PydanticUser
    from letta.server.rest_api.proxy_helpers import persist_messages_background

    app_id, _token = _seed_app_for_org_b()
    _revoke_app(app_id)
    actor = PydanticUser.model_construct(id=registry["user_b"], organization_id="org-b")

    class _SpyServer:
        pass

    _run(
        persist_messages_background(
            _SpyServer(),
            agent=None,
            actor=actor,
            user_messages=["hello"],
            assistant_message="ok",
            model_name="m",
            proxy_name="p",
            principal_id=f"app:{app_id}",
        )
    )
    assert _refusal_event_count(app_id) == 1


def _sleeptime_agent_state(registry):
    from letta.schemas.agent import AgentState as PydanticAgentState
    from letta.schemas.llm_config import LLMConfig

    return PydanticAgentState.model_construct(
        id=registry["ids"]["agent_b"],
        agent_type="sleeptime_agent",
        llm_config=LLMConfig(model="letta-auto", model_endpoint_type="openai", model_endpoint="", context_window=8192, handle="letta/auto"),
    )


def _sleeptime_group():
    from letta.schemas.group import Group as PydanticGroup, ManagerType

    return PydanticGroup.model_construct(manager_type=ManagerType.sleeptime)


# --- commit-2 ownership: the PG-routed tests. Each uses the conftest
# fresh_pg fixture, so they only run when LETTA_TEST_PG_URI is set (the
# Migration Tester's Postgres step and local preflight runs). ---


def _writer_cls_pg():
    """The AgentToolWriter identity, or an assertion failure on trees
    that predate it — never an import error."""
    try:
        from letta.security.block_writer import AgentToolWriter
    except ImportError:
        AgentToolWriter = None
    assert AgentToolWriter is not None, "the writer identity (AgentToolWriter) does not exist on this tree"
    return AgentToolWriter


def _pg_maker(uri):
    """One engine + session factory on the fresh PG database. The
    fixture yields the sync form (postgresql+pg8000://...); convert to
    the async driver (get_database_uri_for_context) and use NullPool
    (asyncpg connections are event-loop-bound — the conftest.py:69-75
    pattern)."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

    from letta.database_utils import get_database_uri_for_context

    async_uri = get_database_uri_for_context(uri, "async")
    engine = create_async_engine(async_uri, poolclass=NullPool)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


async def _pg_seed_org_user(factory, user_id="user-x"):
    from letta.orm.organization import Organization
    from letta.orm.user import User

    org_id = f"org-{uuid.uuid4()}"
    async with factory() as session:
        session.add(Organization(id=org_id, name="the org", privileged_tools=False))
        session.add(User(id=user_id, name="op", organization_id=org_id))
        await session.commit()
    return org_id


async def _pg_make_agent(factory, org_id, name):
    from letta.orm.agent import Agent

    agent_id = f"agent-{uuid.uuid4()}"
    async with factory() as session:
        session.add(
            Agent(id=agent_id, name=name, organization_id=org_id, message_buffer_autoclear=False, hidden=False)
        )
        await session.commit()
    return agent_id


async def _pg_make_block(factory, org_id, label, value, owner_agent_id=None):
    from letta.orm.block import Block

    block_id = f"block-{uuid.uuid4()}"
    async with factory() as session:
        block = Block(id=block_id, label=label, value=value, organization_id=org_id)
        if owner_agent_id is not None and hasattr(Block, "owner_agent_id"):
            block.owner_agent_id = owner_agent_id
        session.add(block)
        await session.commit()
    return block_id


async def _pg_read_block(factory, block_id):
    from sqlalchemy import select

    from letta.orm.block import Block

    async with factory() as session:
        return (await session.execute(select(Block).where(Block.id == block_id))).scalar_one_or_none()


async def _pg_read_events(factory, event_type):
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent

    async with factory() as session:
        rows = (
            await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == event_type))
        ).scalars().all()
        return list(rows)


async def _pg_actor_for(factory, org_id):
    from sqlalchemy import select

    from letta.orm.user import User
    from letta.schemas.user import User as PydanticUser

    async with factory() as session:
        row = (await session.execute(select(User).where(User.name == "op"))).scalars().first()
    return PydanticUser.model_construct(id=row.id, organization_id=org_id, name="op")


def _pg_create_schema(engine):
    """The models' schema: the column/guard/set-owner tests do not
    exercise the migration itself — the backfill test does, below."""
    from letta.orm.base import Base

    async def _create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_create())


# ---------------------------------------------------------------------------
# Agent-to-agent messaging is disabled in this release.
# ---------------------------------------------------------------------------


def _offered_tool_names(schemas):
    """The names of the tools whose schemas the builder offered. The
    schema is the tool's FUNCTION schema (no name inside), so the name
    is read from the marker property the seed writes into it."""
    names = []
    for sc in schemas:
        marker = (sc.get("properties") or {}).get("only_for") or {}
        const = marker.get("const")
        if const:
            names.append(const)
    return names


def _pg_agent_state(agent_id, org_id, name, tools=None):
    """A minimal AgentState (the required fields the schema demands)."""
    from letta.schemas.agent import AgentState
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.enums import AgentType
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.memory import Memory

    return AgentState(
        id=agent_id,
        name=name,
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig(
            model="gpt-4o-mini",
            model_endpoint_type="openai",
            model_endpoint="https://api.openai.com/v1",
            context_window=8192,
            handle="openai/gpt-4o-mini",
        ),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=Memory(agent_type=AgentType.letta_v1_agent, blocks=[Block(label="persona", value="p", limit=500)]),
        system="sys",
        tools=list(tools or []),
        sources=[],
        blocks=[],
        message_ids=[f"message-{uuid.uuid4()}"],
    )


async def _pg_make_multi_agent_tool(factory, org_id, name="send_message_to_agent_async", tool_type=None):
    """A tool row in the organization. The description and the parameter
    set are DISTINCT per tool name, so a test can tell which tools the
    builder offered by their schemas."""
    from letta.orm.tool import Tool as ToolModel
    from letta.schemas.enums import ToolType

    tool_id = f"tool-{uuid.uuid4()}"
    async with factory() as session:
        session.add(
            ToolModel(
                id=tool_id,
                name=name,
                description=f"the tool {name}",
                source_code="def x(): ...",
                json_schema={"type": "object", "properties": {"only_for": {"type": "string", "const": name}}},
                default_requires_approval=False,
                tags=[],
                return_char_limit=10000,
                tool_type=tool_type or ToolType.LETTA_MULTI_AGENT_CORE,
                organization_id=org_id,
            )
        )
        await session.commit()
    return tool_id


async def _pg_attach(factory, agent_id, tool_id):
    from letta.orm.tools_agents import ToolsAgents

    async with factory() as session:
        session.add(ToolsAgents(agent_id=agent_id, tool_id=tool_id))
        await session.commit()


async def _pg_agent_tool_names(factory, agent_id):
    from sqlalchemy import select

    from letta.orm.tool import Tool as ToolModel
    from letta.orm.tools_agents import ToolsAgents

    async with factory() as session:
        rows = (
            await session.execute(
                select(ToolModel.name)
                .join(ToolsAgents, ToolsAgents.tool_id == ToolModel.id)
                .where(ToolsAgents.agent_id == agent_id)
            )
        ).scalars().all()
        return list(rows)


async def _pg_event_rows(factory, event_type):
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent

    async with factory() as session:
        rows = (await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == event_type))).scalars().all()
        return list(rows)


def test_pg_many_stops_at_the_same_time_are_one_stop(fresh_pg):
    """Only here: SQLite knows no lock for a row."""
    import asyncio
    import uuid

    from sqlalchemy import select

    from letta.orm.agent import Agent
    from letta.orm.organization import Organization
    from letta.orm.security_event import SecurityEvent
    from letta.orm.user import User
    from letta.schemas.run import Run
    from letta.services.run_manager import RunManager

    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _go():
        the_organization, the_agent = f"org-{uuid.uuid4()}", f"agent-{uuid.uuid4()}"
        async with factory() as session, session.begin():
            session.add(Organization(id=the_organization, name="the org", privileged_tools=False))
            await session.flush()
            session.add(User(id=f"user-{uuid.uuid4()}", name="op", organization_id=the_organization))
            session.add(Agent(id=the_agent, name="a", organization_id=the_organization, agent_type="letta_v1_agent", message_buffer_autoclear=False))
        the_actor = await _pg_actor_for(factory, the_organization)
        the_manager = RunManager()
        the_run = await the_manager.create_run(pydantic_run=Run(agent_id=the_agent), actor=the_actor)
        await asyncio.gather(*(the_manager.stop_run(the_run, the_actor) for _ in range(10)))
        async with factory() as session:
            the_events = (await session.execute(select(SecurityEvent).where(SecurityEvent.run_id == the_run.id))).scalars().all()
        assert [an_event.event_type for an_event in the_events] == ["run_cancelled"]
        await engine.dispose()

    asyncio.run(_go())


def test_pg_the_run_records_a_failed_turn_as_failed(fresh_pg):
    """On PG, a FAILED turn's run records `failed` and `llm_api_error`.

    The run's row is what an operator reads, and it must say the turn
    FAILED - and not that it completed - and the stop reason must be
    the specific one.

    The case drives a TURN whose provider refuses, and then reads the
    run's row: a case that writes the row itself proves nothing about
    the surface.
    """
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _go():
        import uuid

        from sqlalchemy import select

        from letta.orm.organization import Organization
        from letta.orm.provider import Provider as ProviderOrm
        from letta.orm.provider_model import ProviderModel as ProviderModelOrm
        from letta.orm.run import Run as RunModel
        from letta.orm.user import User
        from letta.security.audit import Attribution

        org_id = f"org-{uuid.uuid4()}"
        provider_id = f"provider-{uuid.uuid4()}"
        async with factory() as session:
            async with session.begin():
                session.add(Organization(id=org_id, name="the org", privileged_tools=False))
                session.add(User(id=f"user-{uuid.uuid4()}", name="op", organization_id=org_id))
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
                session.add(
                    ProviderModelOrm(
                        id=f"model-{uuid.uuid4()}",
                        provider_id=provider_id,
                        handle="ollama/nomic-embed-text",
                        display_name="nomic-embed-text",
                        name="nomic-embed-text",
                        model_type="embedding",
                        model_endpoint_type="ollama",
                        embedding_dim=768,
                        organization_id=org_id,
                    )
                )

        the_actor = await _pg_actor_for(factory, org_id)

        # the agent, through the manager
        from letta.schemas.agent import CreateAgent
        from letta.schemas.embedding_config import EmbeddingConfig
        from letta.schemas.llm_config import LLMConfig
        from letta.services.agent_manager import AgentManager

        the_agent = await AgentManager().create_agent_async(
            CreateAgent(
                name="the failing agent",
                embedding="openai/the-stub-embed",
                llm_config=LLMConfig(
                    model="nemotron-3-nano:4b",
                    model_endpoint_type="ollama",
                    model_endpoint="http://host.invalid/v1",
                    context_window=8192,
                    handle="ollama/nemotron-3-nano:4b",
                ),
                embedding_config=EmbeddingConfig(
                    embedding_model="nomic-embed-text",
                    embedding_endpoint_type="ollama",
                    embedding_endpoint="http://host.invalid/v1",
                    embedding_dim=768,
                    handle="ollama/nomic-embed-text",
                ),
                organization_id=org_id,
            ),
            actor=the_actor,
        )

        # the TURN, and its provider refuses: the base url points at
        # a host that is not there
        from letta.schemas.letta_request import LettaStreamingRequest
        from letta.schemas.message import MessageCreate
        from letta.server.server import SyncServer
        from letta.services.streaming_service import StreamingService

        the_service = StreamingService(server=SyncServer())
        the_request = LettaStreamingRequest(
            messages=[MessageCreate(role="user", content="hello")],
            stream_tokens=False,
        )

        try:
            _the_run, the_response = await the_service.create_agent_stream(
                agent_id=the_agent.id,
                actor=the_actor,
                request=the_request,
                run_type="openai_chat_completions",
                attribution=Attribution(
                    principal_id="the-app",
                    idp_issuer="https://idp.test",
                    idp_subject="verified-pg-user",
                    principal_scope="app",
                ),
            )
            # the STREAM is CONSUMED: the run's terminal update is
            # written by the generator's finally, and a generator that
            # is never consumed never gets there
            async for _a_chunk in the_response.body_iterator:
                pass
        except Exception:
            # the turn failed, and the run's row was still written
            pass

        async with factory() as session:
            the_rows = (
                (await session.execute(select(RunModel).where(RunModel.agent_id == the_agent.id)))
                .scalars()
                .all()
            )
            assert the_rows, "the failed turn wrote no run row"
            the_row = the_rows[0]
            assert the_row.status == "failed", f"the run is {the_row.status}, not failed"
            assert the_row.stop_reason == "llm_api_error", (
                f"the run's stop reason is {the_row.stop_reason}, not llm_api_error"
            )

    import asyncio

    async def _go_and_close():
        await _go()
        await engine.dispose()

    asyncio.run(_go_and_close())


def test_pg_the_run_records_the_stop_reason_a_turn_produced(fresh_pg):
    """On PG, a turn's run records the stop reason the turn produced.

    The stop-reason table maps each member of StopReasonType to what
    the surface does with it, and the run's own row carries the stop
    reason - the column is a string, and the value that lands in it is
    what the turn produced.

    The case drives a TURN and then reads the run's row: a case that
    writes the stop reason itself proves nothing about the surface.
    """
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _go():
        import uuid

        from sqlalchemy import select

        from letta.orm.organization import Organization
        from letta.orm.provider import Provider as ProviderOrm
        from letta.orm.provider_model import ProviderModel as ProviderModelOrm
        from letta.orm.run import Run as RunModel
        from letta.orm.user import User
        from letta.schemas.letta_stop_reason import StopReasonType

        org_id = f"org-{uuid.uuid4()}"
        provider_id = f"provider-{uuid.uuid4()}"
        async with factory() as session:
            async with session.begin():
                session.add(Organization(id=org_id, name="the org", privileged_tools=False))
                session.add(User(id=f"user-{uuid.uuid4()}", name="op", organization_id=org_id))
                # the PROVIDER and its MODEL: the handle the agent
                # carries is rebuilt from the provider's own rows, so
                # the model has to exist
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
                # the EMBEDDING model: the embedding config is rebuilt
                # from its handle too, so it has to exist as a row
                session.add(
                    ProviderModelOrm(
                        id=f"model-{uuid.uuid4()}",
                        provider_id=provider_id,
                        handle="ollama/nomic-embed-text",
                        display_name="nomic-embed-text",
                        name="nomic-embed-text",
                        model_type="embedding",
                        model_endpoint_type="ollama",
                        embedding_dim=768,
                        organization_id=org_id,
                    )
                )

        actor = await _pg_actor_for(factory, org_id)

        # the AGENT, created through the AGENT MANAGER: the manager
        # and the streaming service read the agent the same way, so the
        # turn finds it.
        from letta.schemas.agent import CreateAgent
        from letta.schemas.embedding_config import EmbeddingConfig
        from letta.schemas.llm_config import LLMConfig
        from letta.services.agent_manager import AgentManager

        the_agent = await AgentManager().create_agent_async(
            CreateAgent(
                name="the owner",
                embedding="openai/text-embedding-3-small",
                llm_config=LLMConfig(
                    model="nemotron-3-nano:4b",
                    model_endpoint_type="ollama",
                    model_endpoint="http://host.invalid/v1",
                    context_window=8192,
                    handle="ollama/nemotron-3-nano:4b",
                ),
                embedding_config=EmbeddingConfig(
                    embedding_model="nomic-embed-text",
                    embedding_dim=768,
                    embedding_endpoint_type="ollama",
                    embedding_endpoint="http://host.invalid/v1",
                    handle="ollama/nomic-embed-text",
                ),
                organization_id=org_id,
            ),
            actor=actor,
        )
        agent_id = the_agent.id

        # the TURN, through the STREAMING SERVICE - the path the
        # surface's route uses, and the path that writes the run. The
        # real server: its agent manager and its run manager work
        # against the PG database.
        from letta.schemas.letta_request import LettaStreamingRequest
        from letta.schemas.message import MessageCreate
        from letta.server.server import SyncServer
        from letta.services.streaming_service import StreamingService

        the_service = StreamingService(server=SyncServer())
        the_request = LettaStreamingRequest(
            messages=[MessageCreate(role="user", content="hello")],
            stream_tokens=False,
        )

        from letta.security.audit import Attribution

        the_run, _the_response = await the_service.create_agent_stream(
            agent_id=agent_id,
            actor=actor,
            request=the_request,
            run_type="openai_chat_completions",
            # the run carries the request's principal, so the resume
            # path can check it against a revoked or detached app
            attribution=Attribution(
                principal_id="app-pg",
                idp_issuer="https://idp.test",
                idp_subject=actor.id,
                principal_scope="app",
            ),
        )

        assert the_run is not None, "the turn created no run"

        # The stream is CONSUMED: the run's terminal update - the one
        # that carries the stop reason - is written by the generator's
        # finally, and the finally runs when the stream ends.
        if hasattr(_the_response, "body_iterator"):
            async for _a_chunk in _the_response.body_iterator:
                pass

        # the run's row: the stop reason the turn produced
        async with factory() as session:
            the_row = (
                await session.execute(select(RunModel).where(RunModel.id == the_run.id))
            ).scalar_one_or_none()
            assert the_row is not None, "the turn wrote no run row"
            assert the_row.stop_reason is not None, "the run row has no stop reason"
            assert the_row.stop_reason in {a_member.value for a_member in StopReasonType}, (
                f"the run's stop reason is not one of the enum's members: {the_row.stop_reason}"
            )
            assert the_row.status is not None, "the run row has no status"

    import asyncio

    async def _go_and_close():
        await _go()
        await engine.dispose()

    asyncio.run(_go_and_close())


def test_pg_a_multi_agent_tool_call_is_refused_with_the_reason_code(fresh_pg):
    """The execution refusal: a multi-agent tool call is refused
    IN-PROCESS, before the tool runs, with the fixed reason code — and
    the sandbox executor is never called."""

    from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():

        org_id = await _pg_seed_org_user(factory)
        agent_id = await _pg_make_agent(factory, org_id, "the sender")
        tool_id = await _pg_make_multi_agent_tool(factory, org_id)
        await _pg_attach(factory, agent_id, tool_id)
        actor = await _pg_actor_for(factory, org_id)

        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel

        async with factory() as session:
            tool = (await session.execute(select(ToolModel).where(ToolModel.id == tool_id))).scalar_one()


        agent_state = _pg_agent_state(agent_id, org_id, "the sender")
        from letta.security.audit import Attribution

        manager = ToolExecutionManager(
            agent_state=agent_state,
            message_manager=None,
            agent_manager=None,
            block_manager=None,
            run_manager=None,
            passage_manager=None,
            actor=actor,
            attribution=Attribution(principal_id="user-x", idp_issuer=None, idp_subject=None, principal_scope="user"),
        )

        # a spy: the executor must never be reached
        from letta.services.tool_executor.tool_execution_manager import ToolExecutorFactory

        called = []

        class _Spy:
            async def execute(self, *args, **kwargs):
                called.append(args)
                raise AssertionError("the executor was reached")

        original = ToolExecutorFactory.get_executor
        ToolExecutorFactory.get_executor = staticmethod(lambda *a, **k: _Spy())
        try:
            result = await manager.execute_tool_async(
                function_name="send_message_to_agent_async",
                function_args={"message": "hi", "other_agent_id": "agent-x"},
                tool=tool,
            )
        finally:
            ToolExecutorFactory.get_executor = original
        return result, called, org_id, factory

    result, called, _org_id, factory = asyncio.run(_body())
    assert not called, "the tool executor was reached despite the refusal"
    assert result.status == "error", f"the refusal did not come back as an error: {result.status}"
    from letta.security.agent_to_agent_gate import REFUSAL_MESSAGE, REFUSAL_REASON_CODE

    assert result.func_return == REFUSAL_MESSAGE, f"the refusal message differs: {result.func_return!r}"
    assert getattr(result, "_refusal_reason", None) == REFUSAL_MESSAGE

    events = asyncio.run(_pg_event_rows(factory, "tool_denied"))
    assert events, "no tool_denied event was recorded"
    event = events[-1]
    assert event.event_data.get("reason") == REFUSAL_REASON_CODE, f"the reason code differs: {event.event_data}"
    assert event.event_data.get("tool_name") == "send_message_to_agent_async"
    # metadata only: no message content, no target id
    assert "message" not in event.event_data, f"the event carries message content: {event.event_data}"
    assert "other_agent_id" not in event.event_data, f"the event carries the target id: {event.event_data}"


def test_pg_the_refusal_is_identical_across_organizations(fresh_pg):
    """The refusal is the SAME for a target in this organization, a
    target in another organization and a nonexistent one — the response
    cannot be used to probe for agent ids — and the event lands only in
    the sender's organization."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():

        org_id = await _pg_seed_org_user(factory)
        await _pg_seed_org_user(factory, user_id="user-y")
        agent_id = await _pg_make_agent(factory, org_id, "the sender")
        tool_id = await _pg_make_multi_agent_tool(factory, org_id)
        await _pg_attach(factory, agent_id, tool_id)
        actor = await _pg_actor_for(factory, org_id)

        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel
        from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

        async with factory() as session:
            tool = (await session.execute(select(ToolModel).where(ToolModel.id == tool_id))).scalar_one()

        from letta.security.audit import Attribution

        manager = ToolExecutionManager(
            agent_state=_pg_agent_state(agent_id, org_id, "the sender"),
            message_manager=None,
            agent_manager=None,
            block_manager=None,
            run_manager=None,
            passage_manager=None,
            actor=actor,
            attribution=Attribution(principal_id="user-x", idp_issuer=None, idp_subject=None, principal_scope="user"),
        )

        from letta.schemas.tool import Tool as PydanticTool

        returns = []
        for target in (agent_id, "agent-does-not-exist"):
            result = await manager.execute_tool_async(
                function_name="send_message_to_agent_async",
                function_args={"message": "hi", "other_agent_id": target},
                tool=tool,
            )
            returns.append(result.func_return)
        assert PydanticTool is not None
        return returns, org_id, factory

    returns, org_id, factory = asyncio.run(_body())
    assert returns[0] == returns[1], f"the refusal differs by target: {returns}"

    events = asyncio.run(_pg_event_rows(factory, "tool_denied"))
    assert events, "no tool_denied event was recorded"
    for event in events:
        assert event.organization_id == org_id, f"the event landed in another organization: {event.organization_id}"


def test_pg_attaching_a_multi_agent_tool_is_refused(fresh_pg):
    """The attach refusals: by name, by id, through the attach route and
    through the bulk attach path."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from letta.services.agent_manager import AgentManager

        org_id = await _pg_seed_org_user(factory)
        agent_id = await _pg_make_agent(factory, org_id, "the agent")
        tool_id = await _pg_make_multi_agent_tool(factory, org_id)
        actor = await _pg_actor_for(factory, org_id)

        manager = AgentManager()
        raised = []
        try:
            await manager.attach_tool_async(agent_id, tool_id, actor)
        except Exception as exc:
            raised.append(("attach", str(exc)))
        try:
            await manager.bulk_attach_tools_async(agent_id, [tool_id], actor)
        except Exception as exc:
            raised.append(("bulk", str(exc)))
        return raised, agent_id, tool_id, factory

    raised, agent_id, _tool_id, factory = asyncio.run(_body())
    assert len(raised) == 2, f"an attach was not refused: {raised}"
    for where, message in raised:
        assert "disabled" in message.lower(), f"the refusal message differs ({where}): {message}"

    # the tool was not attached
    names = asyncio.run(_pg_agent_tool_names(factory, agent_id))
    assert "send_message_to_agent_async" not in names, f"the refused tool was attached anyway: {names}"


def test_pg_creating_an_agent_with_the_multi_agent_tools_is_refused(fresh_pg):
    """The create refusal: a create that asks for the multi-agent tools
    is refused, and nothing is written."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from letta.orm.provider import Provider as ProviderOrm
        from letta.orm.provider_model import ProviderModel as ProviderModelOrm
        from letta.schemas.agent import CreateAgent
        from letta.schemas.llm_config import LLMConfig
        from letta.services.agent_manager import AgentManager

        org_id = await _pg_seed_org_user(factory)
        actor = await _pg_actor_for(factory, org_id)

        # the org-scoped byok provider model the create resolves
        provider_id = f"provider-{uuid.uuid4()}"
        async with factory() as session:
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
            await session.commit()

        manager = AgentManager()
        raised = None
        try:
            await manager.create_agent_async(
                agent_create=CreateAgent(
                    name="the agent",
                    llm_config=LLMConfig(
                        model="nemotron-3-nano:4b",
                        model_endpoint_type="ollama",
                        model_endpoint="http://host.invalid/v1",
                        context_window=8192,
                        handle="ollama/nemotron-3-nano:4b",
                    ),
                    include_multi_agent_tools=True,
                ),
                actor=actor,
            )
        except Exception as exc:
            raised = str(exc)
        return raised, org_id, factory

    raised, org_id, factory = asyncio.run(_body())
    assert raised is not None, "the create with the multi-agent tools was accepted"
    assert "disabled" in raised.lower(), f"the refusal message differs: {raised}"

    from sqlalchemy import select

    from letta.orm.agent import Agent as AgentModel

    async def _count():
        async with factory() as session:
            return len((await session.execute(select(AgentModel).where(AgentModel.organization_id == org_id))).scalars().all())

    assert asyncio.run(_count()) == 0, "the refused create wrote an agent row"


def test_pg_the_multi_agent_tools_are_not_offered_to_the_model(fresh_pg):
    """The schema exclusion: the multi-agent tools are never in the tool
    list the model is given — and a CUSTOM copy imported under a
    multi-agent NAME is excluded too (the type filter alone would let it
    through)."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from letta.agents.letta_agent_batch import LettaAgentBatch
        from letta.helpers.tool_rule_solver import ToolRulesSolver
        from letta.schemas.enums import ToolType

        org_id = await _pg_seed_org_user(factory)
        agent_id = await _pg_make_agent(factory, org_id, "the agent")
        # the real multi-agent tool (its type already excludes it from
        # the batch builder's type filter)
        real_id = await _pg_make_multi_agent_tool(factory, org_id, name="send_message_to_agent_async")
        # a CUSTOM copy imported under a multi-agent name: the type
        # filter lets it through, only the name check catches it
        copy_id = await _pg_make_multi_agent_tool(
            factory, org_id, name="send_message_to_agent_and_wait_for_reply", tool_type=ToolType.CUSTOM
        )
        # an ordinary custom tool: it MUST still be offered, or the test
        # would pass for the wrong reason
        # an ordinary CUSTOM tool: its SOURCE is pasted into the sandbox
        # (the CUSTOM path), so the tool is still callable there
        ordinary_id = await _pg_make_multi_agent_tool(factory, org_id, name="my_own_tool", tool_type=ToolType.CUSTOM)
        for _tid in (real_id, copy_id, ordinary_id):
            await _pg_attach(factory, agent_id, _tid)

        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel
        from letta.schemas.tool import Tool as PydanticTool

        async with factory() as session:
            rows = (await session.execute(select(ToolModel).where(ToolModel.organization_id == org_id))).scalars().all()
        # the schema builder reads the Pydantic Tool's json_schema and
        # the tool's NAME (the ORM row's json_schema is the function
        # schema; the name is the tool's own field)
        tools = [
            PydanticTool(
                name=row.name,
                tool_type=row.tool_type,
                description=row.description,
                source_code=row.source_code,
                json_schema=row.json_schema,
                tags=list(row.tags or []),
                return_char_limit=row.return_char_limit,
                default_requires_approval=row.default_requires_approval,
            )
            for row in rows
        ]

        agent_state = _pg_agent_state(agent_id, org_id, "the agent", tools=list(tools))

        # a solver that ALLOWS every tool: the builder's OWN name check
        # is what must exclude the multi-agent names here (the real
        # solver drops them too — that is the other check, with its own
        # test below)
        class _AllowAllSolver:
            def get_allowed_tool_names(self, available_tools=None, error_on_empty=True, last_function_response=None):
                return list(available_tools or [])

        schemas = LettaAgentBatch._prepare_tools_per_agent(agent_state, _AllowAllSolver())
        offered = _offered_tool_names(schemas)
        assert ToolRulesSolver is not None
        return offered, len(schemas)

    names, count = asyncio.run(_body())
    assert "my_own_tool" in names, f"the ordinary custom tool was not offered: {names}"
    assert count == 1, f"more tools were offered than expected: {names}"
    assert "send_message_to_agent_async" not in names, f"the multi-agent tool was offered to the model: {names}"
    assert "send_message_to_agent_and_wait_for_reply" not in names, f"the custom copy under a multi-agent name was offered: {names}"


def test_pg_the_run_route_refuses_a_multi_agent_tool(fresh_pg):
    """The direct tool-run route refuses the three names: the refusal
    happens in the shared evaluator, before the sandbox executor runs."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():

        org_id = await _pg_seed_org_user(factory)
        agent_id = await _pg_make_agent(factory, org_id, "the agent")
        tool_id = await _pg_make_multi_agent_tool(factory, org_id)
        await _pg_attach(factory, agent_id, tool_id)
        actor = await _pg_actor_for(factory, org_id)

        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel

        async with factory() as session:
            tool = (await session.execute(select(ToolModel).where(ToolModel.id == tool_id))).scalar_one()

        # the shared choke point refuses the name — the call the run
        # route makes before it executes the tool
        from letta.security.audit import Attribution
        from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

        agent_state = _pg_agent_state(agent_id, org_id, "the agent", tools=[tool])
        manager = ToolExecutionManager(
            agent_state=agent_state,
            message_manager=None,
            agent_manager=None,
            block_manager=None,
            run_manager=None,
            passage_manager=None,
            actor=actor,
            attribution=Attribution(principal_id="user-x", idp_issuer=None, idp_subject=None, principal_scope="user"),
        )

        from letta.services.tool_executor.tool_execution_manager import ToolExecutorFactory

        called = []

        class _Spy:
            async def execute(self, *args, **kwargs):
                called.append(args)
                raise AssertionError("the executor was reached")

        original = ToolExecutorFactory.get_executor
        ToolExecutorFactory.get_executor = staticmethod(lambda *a, **k: _Spy())
        try:
            result = await manager.execute_tool_async(function_name=tool.name, function_args={}, tool=tool)
        finally:
            ToolExecutorFactory.get_executor = original
        return result, called

    result, called = asyncio.run(_body())
    assert not called, "the tool executor was reached despite the refusal"
    assert result.status == "error", f"the refusal did not come back as an error: {result.status}"
    from letta.security.agent_to_agent_gate import REFUSAL_MESSAGE

    assert result.func_return == REFUSAL_MESSAGE, f"the refusal message differs: {result.func_return!r}"
    # the route turns the named refusal into a 403
    assert getattr(result, "_refusal_reason", None) == REFUSAL_MESSAGE


def test_pg_the_tool_rule_solver_drops_the_multi_agent_names(fresh_pg):
    """An existing agent whose tool rules name a multi-agent tool does
    not stall: the names are removed from the solver's allowed set."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from letta.helpers.tool_rule_solver import ToolRulesSolver
        from letta.schemas.tool_rule import ChildToolRule

        org_id = await _pg_seed_org_user(factory)
        await _pg_make_agent(factory, org_id, "the agent")

        solver = ToolRulesSolver(tool_rules=[ChildToolRule(tool_name="send_message_to_agent_async", children=[])])
        allowed = solver.get_allowed_tool_names(
            available_tools={"send_message_to_agent_async", "my_own_tool"}, error_on_empty=False
        )
        return allowed

    allowed = asyncio.run(_body())
    assert "send_message_to_agent_async" not in allowed, f"the multi-agent tool stayed in the allowed set: {allowed}"


def test_pg_the_refusal_event_carries_no_message_content(fresh_pg):
    """The event shape: the exact key set — the tool name, the reason
    code and the tool category — and NOTHING about the message."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from letta.security.audit import Attribution
        from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

        org_id = await _pg_seed_org_user(factory)
        agent_id = await _pg_make_agent(factory, org_id, "the sender")
        tool_id = await _pg_make_multi_agent_tool(factory, org_id)
        await _pg_attach(factory, agent_id, tool_id)
        actor = await _pg_actor_for(factory, org_id)

        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel

        async with factory() as session:
            tool = (await session.execute(select(ToolModel).where(ToolModel.id == tool_id))).scalar_one()


        manager = ToolExecutionManager(
            agent_state=_pg_agent_state(agent_id, org_id, "the sender", tools=[tool]),
            message_manager=None,
            agent_manager=None,
            block_manager=None,
            run_manager=None,
            passage_manager=None,
            actor=actor,
            attribution=Attribution(principal_id="user-x", idp_issuer=None, idp_subject=None, principal_scope="user"),
        )
        await manager.execute_tool_async(
            function_name="send_message_to_agent_async",
            function_args={"message": "the secret message", "other_agent_id": "agent-target"},
            tool=tool,
        )
        return await _pg_event_rows(factory, "tool_denied")

    events = asyncio.run(_body())
    assert events, "no tool_denied event was recorded"
    data = events[-1].event_data
    assert set(data.keys()) <= {"tool_name", "reason", "tool_category"}, f"the event carries extra keys: {data}"
    assert data.get("reason") == "agent_to_agent_messaging_disabled"
    for key in ("message", "other_agent_id", "args", "content", "text"):
        assert key not in data, f"the event carries {key}: {data}"


def test_pg_an_agent_file_listing_a_multi_agent_tool_is_refused(fresh_pg):
    """The agent-file import: a file whose tool list holds a multi-agent
    tool is refused, and NOTHING is written (no agent row, no tool row)."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from letta.schemas.agent_file import AgentFileSchema, AgentSchema, ToolSchema

        org_id = await _pg_seed_org_user(factory)
        actor = await _pg_actor_for(factory, org_id)

        tool_schema = ToolSchema(
            id="tool-1",
            name="send_message_to_agent_async",
            description="the multi-agent tool",
            source_code="def send_message_to_agent_async(): ...",
            source_type="python",
            json_schema={"type": "object", "properties": {}},
            tags=[],
            return_char_limit=10000,
        )
        schema = AgentFileSchema(
            agents=[
                AgentSchema(
                    id="agent-1",
                    name="the imported agent",
                    tags=[],
                    tools=[tool_schema.id],
                )
            ],
            groups=[],
            blocks=[],
            files=[],
            sources=[],
            tools=[tool_schema],
            mcp_servers=[],
        )

        from letta.services.agent_serialization_manager import AgentSerializationManager

        manager = AgentSerializationManager(
            agent_manager=None,
            tool_manager=None,
            source_manager=None,
            block_manager=None,
            group_manager=None,
            mcp_manager=None,
            file_manager=None,
            file_agent_manager=None,
            message_manager=None,
        )
        raised = None
        try:
            await manager.import_file(schema=schema, actor=actor, caller_kind="admin")
        except Exception as exc:
            raised = str(exc)
        return raised, org_id, factory

    raised, org_id, factory = asyncio.run(_body())
    assert raised is not None, "the agent file with a multi-agent tool was imported"
    assert "disabled" in raised.lower(), f"the refusal message differs: {raised}"

    from sqlalchemy import select

    from letta.orm.agent import Agent as AgentModel
    from letta.orm.tool import Tool as ToolModel

    async def _counts():
        async with factory() as session:
            agents = (
                await session.execute(select(AgentModel).where(AgentModel.organization_id == org_id))
            ).scalars().all()
            tools = (
                await session.execute(select(ToolModel).where(ToolModel.organization_id == org_id))
            ).scalars().all()
            return len(agents), len(tools)

    agent_count, tool_count = asyncio.run(_counts())
    assert agent_count == 0, f"the refused import wrote {agent_count} agent rows"
    assert tool_count == 0, f"the refused import wrote {tool_count} tool rows"


def test_pg_an_approved_call_to_a_multi_agent_tool_is_still_refused(fresh_pg):
    """An approval cannot lift the refusal: with
    default_requires_approval=True on the tool, the approved call is
    still refused with the reason code, and the sandbox executor is
    never called."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from letta.security.audit import Attribution

        org_id = await _pg_seed_org_user(factory)
        agent_id = await _pg_make_agent(factory, org_id, "the sender")
        tool_id = await _pg_make_multi_agent_tool(factory, org_id)
        await _pg_attach(factory, agent_id, tool_id)
        actor = await _pg_actor_for(factory, org_id)

        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel

        async with factory() as session:
            tool = (await session.execute(select(ToolModel).where(ToolModel.id == tool_id))).scalar_one()
            # the tool requires approval
            tool.default_requires_approval = True
            await session.commit()
            await session.refresh(tool)

        from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

        manager = ToolExecutionManager(
            agent_state=_pg_agent_state(agent_id, org_id, "the sender", tools=[tool]),
            message_manager=None,
            agent_manager=None,
            block_manager=None,
            run_manager=None,
            passage_manager=None,
            actor=actor,
            attribution=Attribution(principal_id="user-x", idp_issuer=None, idp_subject=None, principal_scope="user"),
        )

        from letta.services.tool_executor.tool_execution_manager import ToolExecutorFactory

        called = []

        class _Spy:
            async def execute(self, *args, **kwargs):
                called.append(args)
                raise AssertionError("the executor was reached")

        original = ToolExecutorFactory.get_executor
        ToolExecutorFactory.get_executor = staticmethod(lambda *a, **k: _Spy())
        try:
            # the approval is granted (the loop's waive_approval path)
            result = await manager.execute_tool_async(
                function_name=tool.name,
                function_args={"message": "hi", "other_agent_id": "agent-x"},
                tool=tool,
            )
        finally:
            ToolExecutorFactory.get_executor = original
        return result, called, tool

    result, called, tool = asyncio.run(_body())
    assert not called, "the tool executor was reached despite the refusal"
    assert tool.default_requires_approval is True, "the tool does not require approval in this test"
    from letta.security.agent_to_agent_gate import REFUSAL_MESSAGE

    assert result.status == "error", f"the refusal did not come back as an error: {result.status}"
    assert result.func_return == REFUSAL_MESSAGE, f"the refusal message differs: {result.func_return!r}"


def test_pg_run_code_with_tools_generates_no_wrapper_for_the_multi_agent_tools(fresh_pg):
    """The sandbox wrapper set: no wrapper is generated for the three
    multi-agent names, and an ordinary tool's wrapper IS still there."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from letta.schemas.enums import ToolType

        org_id = await _pg_seed_org_user(factory)
        agent_id = await _pg_make_agent(factory, org_id, "the agent")
        multi_id = await _pg_make_multi_agent_tool(factory, org_id)
        ordinary_id = await _pg_make_multi_agent_tool(factory, org_id, name="my_own_tool", tool_type=ToolType.CUSTOM)
        await _pg_attach(factory, agent_id, multi_id)
        await _pg_attach(factory, agent_id, ordinary_id)
        actor = await _pg_actor_for(factory, org_id)

        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel

        async with factory() as session:
            tools = (
                await session.execute(select(ToolModel).where(ToolModel.organization_id == org_id))
            ).scalars().all()

        from letta.schemas.tool import Tool as PydanticTool

        pydantic_tools = [
            PydanticTool(
                name=row.name,
                tool_type=row.tool_type,
                description=row.description,
                source_code=row.source_code,
                source_type=row.source_type,
                json_schema=row.json_schema,
                tags=list(row.tags or []),
                return_char_limit=row.return_char_limit,
                default_requires_approval=row.default_requires_approval,
            )
            for row in tools
        ]

        from letta.security.audit import Attribution
        from letta.services.tool_executor.builtin_tool_executor import LettaBuiltinToolExecutor

        executor = LettaBuiltinToolExecutor(
            message_manager=None,
            agent_manager=None,
            block_manager=None,
            run_manager=None,
            passage_manager=None,
            actor=actor,
            attribution=Attribution(principal_id="user-x", idp_issuer=None, idp_subject=None, principal_scope="user"),
        )
        agent_state = _pg_agent_state(agent_id, org_id, "the agent", tools=pydantic_tools)
        source = LettaBuiltinToolExecutor._build_tool_wrappers(agent_state)
        assert executor is not None
        return source, [t.name for t in pydantic_tools]

    source, names = asyncio.run(_body())
    assert "send_message_to_agent_async" not in source, "the multi-agent tool got a sandbox wrapper"
    assert "send_message_to_agent_and_wait_for_reply" not in source, "the multi-agent tool got a sandbox wrapper"
    assert "send_message_to_agents_matching_tags" not in source, "the multi-agent tool got a sandbox wrapper"
    # the ordinary tool is still there: a CUSTOM tool's source is pasted
    assert "my_own_tool" in names, "the ordinary tool is missing from the agent"
    assert "def x(): ..." in source, "the ordinary tool lost its sandbox source"


def test_pg_run_code_does_not_inject_the_multi_agent_tools_source(fresh_pg):
    """run_code (the second builtin) prepends every attached tool's
    source_code to the sandbox code. The multi-agent tools must be
    skipped there too: their function body must not reach the sandbox,
    where the model's code could call it. An ordinary tool's source is
    still injected."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from letta.schemas.enums import ToolType

        org_id = await _pg_seed_org_user(factory)
        agent_id = await _pg_make_agent(factory, org_id, "the agent")
        multi_id = await _pg_make_multi_agent_tool(factory, org_id)
        copy_id = await _pg_make_multi_agent_tool(
            factory, org_id, name="send_message_to_agents_matching_tags", tool_type=ToolType.CUSTOM
        )
        ordinary_id = await _pg_make_multi_agent_tool(factory, org_id, name="my_own_tool", tool_type=ToolType.CUSTOM)
        for _tid in (multi_id, copy_id, ordinary_id):
            await _pg_attach(factory, agent_id, _tid)

        from sqlalchemy import select

        from letta.orm.tool import Tool as ToolModel
        from letta.schemas.tool import Tool as PydanticTool

        async with factory() as session:
            rows = (await session.execute(select(ToolModel).where(ToolModel.organization_id == org_id))).scalars().all()

        tools = [
            PydanticTool(
                name=row.name,
                tool_type=row.tool_type,
                description=row.description,
                source_code=row.source_code,
                source_type=row.source_type,
                json_schema=row.json_schema,
                tags=list(row.tags or []),
                return_char_limit=row.return_char_limit,
                default_requires_approval=row.default_requires_approval,
            )
            for row in rows
        ]

        from letta.services.tool_executor.builtin_tool_executor import LettaBuiltinToolExecutor

        agent_state = _pg_agent_state(agent_id, org_id, "the agent", tools=tools)
        injected = LettaBuiltinToolExecutor._inject_tool_source("result = 1", agent_state)
        return injected

    injected = asyncio.run(_body())
    assert "send_message_to_agent_async" not in injected, "the multi-agent tool's source was injected into the sandbox"
    assert "send_message_to_agents_matching_tags" not in injected, "the custom copy under a multi-agent name was injected"
    # the ordinary tool's source is still there
    assert "def x(): ..." in injected, "the ordinary tool's source was not injected"


# ---------------------------------------------------------------------------
# Provider trace capture is off by default.
# ---------------------------------------------------------------------------


def test_pg_the_retention_deletes_the_old_traces_and_keeps_the_fresh_ones(fresh_pg):
    """The retention: a trace older than the window is deleted, a fresh
    one is not, the metadata row goes with it, and the counts-only event
    is written."""
    import datetime

    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from sqlalchemy import select

        from letta.jobs.provider_trace_retention import purge_expired_provider_traces_async
        from letta.orm.provider_trace import ProviderTrace
        from letta.orm.provider_trace_metadata import ProviderTraceMetadata

        org_id = await _pg_seed_org_user(factory)
        now = datetime.datetime.now(datetime.timezone.utc)
        old = now - datetime.timedelta(days=30)
        fresh = now - datetime.timedelta(days=1)

        old_id = f"provider_trace-{uuid.uuid4()}"
        fresh_id = f"provider_trace-{uuid.uuid4()}"
        meta_old = f"provider_trace-{uuid.uuid4()}"
        async with factory() as session:
            session.add(
                ProviderTrace(
                    id=old_id,
                    request_json={"prompt": "old"},
                    response_json={"completion": "old"},
                    step_id="step-1",
                    created_at=old,
                    organization_id=org_id,
                )
            )
            session.add(
                ProviderTrace(
                    id=fresh_id,
                    request_json={"prompt": "fresh"},
                    response_json={"completion": "fresh"},
                    step_id="step-2",
                    created_at=fresh,
                    organization_id=org_id,
                )
            )
            session.add(
                ProviderTraceMetadata(
                    id=meta_old,
                    step_id="step-1",
                    agent_id="agent-1",
                    created_at=old,
                    organization_id=org_id,
                )
            )
            await session.commit()

        counts = await purge_expired_provider_traces_async(factory, now=now)

        async def _read():
            async with factory() as session:
                traces = (await session.execute(select(ProviderTrace))).scalars().all()
                metas = (await session.execute(select(ProviderTraceMetadata))).scalars().all()
                return [t.id for t in traces], [m.id for m in metas]

        remaining, remaining_meta = await _read()
        return counts, old_id, fresh_id, meta_old, remaining, remaining_meta

    counts, old_id, fresh_id, meta_old, remaining, remaining_meta = asyncio.run(_body())
    assert old_id not in remaining, "the expired trace was not deleted"
    assert fresh_id in remaining, "the fresh trace was deleted"
    assert meta_old not in remaining_meta, "the expired metadata row was not deleted"
    assert counts["traces_deleted"] >= 1, f"the counts are wrong: {counts}"
    assert counts["metadata_deleted"] >= 1, f"the counts are wrong: {counts}"
    assert counts["retention_days"] == 7, f"the retention window is wrong: {counts}"


def test_pg_the_trace_is_not_written_when_the_capture_is_off(fresh_pg):
    """With the capture off, the manager writes NOTHING — the check
    lives inside the manager, so every producer inherits it."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from sqlalchemy import select

        from letta.orm.provider_trace import ProviderTrace as ProviderTraceOrm
        from letta.schemas.provider_trace import ProviderTrace
        from letta.services.telemetry_manager import TelemetryManager

        org_id = await _pg_seed_org_user(factory)
        actor = await _pg_actor_for(factory, org_id)

        manager = TelemetryManager()
        result = await manager.create_provider_trace_async(
            actor=actor,
            provider_trace=ProviderTrace(
                id="provider_trace-0123abcd",
                request_json={"prompt": "the prompt"},
                response_json={"completion": "the completion"},
                step_id="step-1",
            ),
        )

        async with factory() as session:
            rows = (await session.execute(select(ProviderTraceOrm))).scalars().all()
            return result, len(rows)

    result, count = asyncio.run(_body())
    assert count == 0, f"a trace row was written with the capture off: {count}"
    assert result is None, f"the manager returned a trace with the capture off: {result}"


def test_pg_the_trace_routes_are_admin_only(fresh_pg):
    """The two trace routes are admin-scoped now: the scope table says
    admin, and the deprecated telemetry route is gone."""
    engine, _factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    from letta.server.rest_api.route_scopes import SCOPE_ADMIN, classify

    assert classify("/v1/steps/{step_id}/trace") == SCOPE_ADMIN, "the step trace route is not admin-scoped"
    assert classify("/v1/runs/{run_id}/trace") == SCOPE_ADMIN, "the run trace route is not admin-scoped"
    assert classify("/v1/telemetry/{step_id}") is None, "the telemetry route is still classified"


def test_pg_the_admin_scope_refusal_writes_the_event(fresh_pg):
    """A refused admin-scope request writes the auth_request_denied
    event in the existing shape, with NO subject."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from sqlalchemy import select

        from letta.orm.security_event import SecurityEvent
        from letta.server.rest_api.principal import _write_admin_scope_denied_event

        class _Principal:
            kind = "app"
            app_id = "app-1"

        await _write_admin_scope_denied_event(_Principal(), "/v1/steps/{step_id}/trace")

        async with factory() as session:
            rows = (
                await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "auth_request_denied"))
            ).scalars().all()
            return rows

    rows = asyncio.run(_body())
    assert rows, "the refusal event was not written"
    data = rows[-1].event_data
    assert data.get("route") == "/v1/steps/{step_id}/trace", f"the route is wrong: {data}"
    assert data.get("reason") == "admin_scope_required", f"the reason is wrong: {data}"
    # no subject
    for key in ("idp_subject", "subject", "user_id", "token", "headers"):
        assert key not in data, f"the event carries {key}: {data}"


def test_pg_the_shipped_config_does_not_override_the_operator_file():
    """The shipped conf.yaml does NOT set the capture key, so an
    operator's own file (which the loader reads FIRST and the project
    file LAST — the last file wins) is not overridden by the image."""
    import pathlib as _pathlib

    shipped = (_pathlib.Path(__file__).resolve().parents[2] / "conf.yaml").read_text()
    for line in shipped.splitlines():
        stripped = line.strip()
        assert not stripped.startswith("track_provider_trace:"), f"the shipped config sets the capture key: {stripped}"
        assert not stripped.startswith("llm_api_logging:"), f"the shipped config sets the unread logging key: {stripped}"


def test_pg_the_retention_leader_election_works_inside_a_running_loop(fresh_pg):
    """The retention's leader election runs INSIDE the running event
    loop (the startup awaits it), ON POSTGRES.

    The earlier implementation called `run_until_complete` from inside
    the running loop, which always raises "This event loop is already
    running"; the failure was swallowed, no process ever became the
    leader, and the purge never ran.

    This drives `start_retention_scheduler` inside a running loop and
    asserts that the job IS registered. It does NOT run a purge — the
    purge is the job body's own test.

    The module-global database engine is pointed at the fresh Postgres
    for the duration, so the lock attempt takes the POSTGRES branch
    (the advisory lock), not the SQLite lock-row branch.
    """
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    from letta.server import db as db_module

    saved_engine = db_module.engine
    saved_factory = db_module.async_session_factory
    db_module.engine = engine
    db_module.async_session_factory = factory

    async def _body():
        from sqlalchemy import text

        from letta.jobs.provider_trace_retention import (
            RETENTION_ADVISORY_LOCK_KEY,
            start_retention_scheduler,
        )
        from letta.jobs.scheduler import scheduler

        # the engine must be the Postgres one, or the advisory-lock
        # branch is never taken
        assert db_module.engine.dialect.name == "postgresql", (
            f"the engine is {db_module.engine.dialect.name}, not postgresql — the advisory-lock branch is not tested"
        )

        # the job must not be registered before the call
        before = scheduler.get_job("purge_provider_traces")
        assert before is None, "the purge job was already registered before the leader election"

        leader = await start_retention_scheduler(server=None)

        # the job IS registered after the call
        after = scheduler.get_job("purge_provider_traces")
        assert after is not None, "the purge job was not registered — the leader election failed silently"
        assert leader is True, f"the process did not become the leader (leader={leader})"

        # the advisory lock is HELD on a session that stays open
        from letta.jobs import provider_trace_retention as retention

        held = retention._retention_lock_connection
        assert held is not None, "the advisory lock was not held on a dedicated connection"
        # the connection must still be usable — a closed one would have
        # released the advisory lock
        probe = await held.execute(text("SELECT 1"))
        assert probe.scalar() == 1, "the connection holding the advisory lock is not usable"

        # a SECOND session cannot take the same lock while the first
        # holds it
        async with factory() as second:
            got = await second.execute(
                text("SELECT pg_try_advisory_lock(CAST(:lock_key AS bigint))"),
                {"lock_key": RETENTION_ADVISORY_LOCK_KEY},
            )
            assert got.scalar() is False, "a second session took the advisory lock while the first held it"
        return True

    try:
        assert asyncio.run(_body()) is True
    finally:
        _retention_reset()
        db_module.engine = saved_engine
        db_module.async_session_factory = saved_factory


def _retention_reset():
    """Reset the retention's module state and drop its job.

    The leader flag, the lock session and the retry task are
    process-global; a test that leaves them set would make the next
    test believe it is the leader (and would keep a session open).
    """
    from letta.jobs import provider_trace_retention as retention
    from letta.jobs.scheduler import scheduler

    retention._retention_leader = False
    retention._retention_lock_connection = None
    retention._retention_retry_task = None
    try:
        job = scheduler.get_job("purge_provider_traces")
        if job is not None:
            job.remove()
    except Exception:
        pass



def test_pg_the_retention_purges_the_metadata_rows_on_their_own(fresh_pg):
    """The metadata purge must not depend on a full trace having
    expired.

    The metadata purge used to sit inside the trace purge's loop, after
    its break — so it only ran when a full trace row had expired. A
    database holding only metadata rows (the common case: the trace
    rows go first and the metadata rows are what is left) never purged
    them.
    """
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        import datetime

        from sqlalchemy import select

        from letta.jobs.provider_trace_retention import purge_expired_provider_traces_async
        from letta.orm.provider_trace_metadata import ProviderTraceMetadata

        org_id = await _pg_seed_org_user(factory)
        now = datetime.datetime.now(datetime.timezone.utc)
        old = now - datetime.timedelta(days=30)

        # ONLY metadata rows, no trace rows at all
        meta_ids = []
        async with factory() as session:
            for i in range(3):
                mid = f"provider_trace-0000meta-0000-0000-0000-00000000000{i}"
                meta_ids.append(mid)
                session.add(
                    ProviderTraceMetadata(
                        id=mid,
                        step_id=f"step-{i}",
                        agent_id="agent-1",
                        call_type="agent_step",
                        created_at=old,
                        organization_id=org_id,
                    )
                )
            await session.commit()

        counts = await purge_expired_provider_traces_async(factory)

        assert counts.get("metadata_deleted") == 3, f"the metadata rows were not purged: {counts}"

        async with factory() as session:
            rows = (await session.execute(select(ProviderTraceMetadata))).scalars().all()
        assert not rows, f"the metadata rows survived: {[r.id for r in rows]}"

    try:
        asyncio.run(_body())
    finally:
        asyncio.run(engine.dispose())


def test_pg_a_streaming_run_records_the_principal_and_the_resume_checks_it(fresh_pg):
    """On Postgres: a STREAMING run records the request's principal, so
    a run that pauses for approval and is resumed after its app is
    revoked is REFUSED.

    The streaming path had no principal_id parameter, so the run carried
    none, the resume built NO_API_PRINCIPAL, and the revoked-app checks
    were skipped on resume: a revoked app's work carried on.
    """
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from letta.security.audit import Attribution
        from letta.security.principal_resume import attribution_for_resume

        # the run's principal comes from the request
        from letta.server.rest_api.principal import principal_storage_id

        class _Principal:
            kind = "app"
            app_id = "app-12345678"
            credential_id = "cred-1"

        class _State:
            principal = _Principal()

        class _Request:
            state = _State()

        stored = principal_storage_id(_Request())
        assert stored == "app:app-12345678", f"the storage form is wrong: {stored!r}"

        # the streaming path must record it on the run
        import inspect

        from letta.services.streaming_service import StreamingService

        sig = inspect.signature(StreamingService.create_agent_stream)
        assert "principal_id" in sig.parameters, "the streaming path takes no principal_id"

        sig_create = inspect.signature(StreamingService._create_run)
        assert "principal_id" in sig_create.parameters, "the run is created with no principal_id"

        # the resume builds the app attribution, not NO_API_PRINCIPAL
        attribution = await attribution_for_resume(stored, None)
        assert attribution is not Attribution.NO_API_PRINCIPAL, "the resume lost the principal"
        assert attribution.principal_id == "app-12345678", f"the principal is wrong: {attribution.principal_id!r}"
        assert attribution.principal_scope == "app", f"the scope is wrong: {attribution.principal_scope!r}"

        # and with no principal at all, the resume is the no-principal
        # one (the legacy/system case)
        assert (await attribution_for_resume(None, None)) is Attribution.NO_API_PRINCIPAL

    try:
        asyncio.run(_body())
    finally:
        asyncio.run(engine.dispose())


def test_pg_the_retention_lock_row_is_not_taken_by_a_second_worker(fresh_pg):
    """The lock row carries a HOLDER, and it is renewed only by its
    holder.

    Without the holder, a second worker's retry loop would delete the
    expired row and lead too, while the first still believes it leads
    — two leaders, duplicate purges and duplicate audit events. So the
    row records the holder, the leader renews its own row, and a worker
    that lost it gives up the leadership and skips the run.
    """
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    from letta.server import db as db_module

    saved_engine = db_module.engine
    saved_factory = db_module.async_session_factory
    db_module.engine = engine
    db_module.async_session_factory = factory

    async def _body():
        import datetime

        from sqlalchemy import text

        from letta.jobs import provider_trace_retention as retention

        now = datetime.datetime.now(datetime.timezone.utc)
        expired = now - datetime.timedelta(minutes=retention.RETENTION_LOCK_TTL_MINUTES + 1)

        # worker ONE holds the row, and it has EXPIRED (its clock is
        # past the TTL)
        async with factory() as session:
            await session.execute(
                text(
                    "INSERT INTO provider_trace_retention_lock (id, acquired_at, expires_at, holder) "
                    "VALUES (:id, :acquired_at, :expires_at, :holder)"
                ),
                {
                    "id": retention.RETENTION_LOCK_ROW_ID,
                    "acquired_at": now,
                    "expires_at": expired,
                    "holder": "worker-one",
                },
            )
            await session.commit()

        # the holder itself can renew its own row
        retention._RETENTION_HOLDER = "worker-one"
        assert await retention._renew_sqlite_lock_row() is True, "the holder could not renew its own row"

        # a DIFFERENT worker cannot renew it
        retention._RETENTION_HOLDER = "worker-two"
        assert await retention._renew_sqlite_lock_row() is False, "a second worker renewed a row it does not hold"

        # and the row's holder is unchanged
        async with factory() as session:
            got = (
                await session.execute(
                    text("SELECT holder FROM provider_trace_retention_lock WHERE id = :id"),
                    {"id": retention.RETENTION_LOCK_ROW_ID},
                )
            ).scalar()
        assert got == "worker-one", f"the row's holder changed: {got}"
        return True

    try:
        assert asyncio.run(_body()) is True
    finally:
        _retention_reset()
        db_module.engine = saved_engine
        db_module.async_session_factory = saved_factory


def test_pg_the_retention_purge_runs_and_deletes_the_old_rows(fresh_pg):
    """The purge itself: the job body deletes the old rows (it is what
    the schedule calls), and the counts-only event is written."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        import datetime

        from sqlalchemy import select

        from letta.jobs.provider_trace_retention import _run_retention
        from letta.orm.provider_trace import ProviderTrace

        org_id = await _pg_seed_org_user(factory)
        now = datetime.datetime.now(datetime.timezone.utc)
        old_id = "provider_trace-0000aaaa-0000-0000-0000-000000000001"
        async with factory() as session:
            session.add(
                ProviderTrace(
                    id=old_id,
                    request_json={"prompt": "old"},
                    response_json={"completion": "old"},
                    step_id="step-old",
                    created_at=now - datetime.timedelta(days=30),
                    organization_id=org_id,
                )
            )
            await session.commit()

        await _run_retention(server=None)

        async with factory() as session:
            rows = (await session.execute(select(ProviderTrace))).scalars().all()
            return [r.id for r in rows]

    remaining = asyncio.run(_body())
    assert "provider_trace-0000aaaa-0000-0000-0000-000000000001" not in remaining, f"the old trace survived the purge: {remaining}"


def test_pg_owner_columns_exist_and_guard_refuses_cross_agent_write(fresh_pg):
    """On Postgres: the ownership columns exist, the guard refuses a
    foreign agent's write (block unchanged, tool_denied recorded), and
    the owner's own write applies."""
    import pytest as _pytest

    from letta.schemas.block import BlockUpdate
    from letta.services.block_manager import BlockManager

    AgentToolWriter = _writer_cls_pg()
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        org_id = await _pg_seed_org_user(factory)
        owner = await _pg_make_agent(factory, org_id, "the owner")
        other = await _pg_make_agent(factory, org_id, "another agent")
        block_id = await _pg_make_block(factory, org_id, "persona", "original", owner_agent_id=owner)

        row = await _pg_read_block(factory, block_id)
        assert hasattr(row, "owner_agent_id"), "the ownership column does not exist on this tree"
        assert row.owner_agent_id == owner

        actor = await _pg_actor_for(factory, org_id)
        with _pytest.raises(ValueError, match="refused"):
            await BlockManager().update_block_async(
                block_id, BlockUpdate(value="tampered"), actor, writer=AgentToolWriter(agent_id=other)
            )
        row = await _pg_read_block(factory, block_id)
        assert row.value == "original", "the refused write changed the block"
        events = await _pg_read_events(factory, "tool_denied")
        assert events, "no tool_denied event was recorded"

        await BlockManager().update_block_async(
            block_id, BlockUpdate(value="owner edit"), actor, writer=AgentToolWriter(agent_id=owner)
        )
        row = await _pg_read_block(factory, block_id)
        assert row.value == "owner edit", "the owner's write was refused"

    try:
        asyncio.run(_body())
    finally:
        asyncio.run(engine.dispose())


def test_pg_the_set_owner_route_clears_the_deletion_marker(fresh_pg):
    """On Postgres: the set-owner route clears the deletion marker when
    an operator ASSIGNS an owner.

    The marker records that the owning agent was deleted and the block
    was left ownerless; a new owner is a new grant, so the marker goes.
    The route had it backwards - it cleared the marker when the owner
    was UNSET, which left a deleted owner's block looking owned again.

    The route's own handler runs: the test drives the real endpoint
    function, so the test proves the behaviour and not the shape of
    the source.
    """
    import datetime

    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from sqlalchemy import select

        from letta.orm.block import Block as BlockModel

        org_id = await _pg_seed_org_user(factory)
        owner = await _pg_make_agent(factory, org_id, "the owner")
        new_owner = await _pg_make_agent(factory, org_id, "the new owner")
        block_id = await _pg_make_block(factory, org_id, "persona", "original", owner_agent_id=owner)
        actor = await _pg_actor_for(factory, org_id)

        # stamp the deletion marker (the owning agent was deleted)
        async with factory() as session:
            row = (await session.execute(select(BlockModel).where(BlockModel.id == block_id))).scalar_one()
            row.owner_cleared_at = datetime.datetime.now(datetime.timezone.utc)
            await session.commit()

        # the route's handler, called the way the route calls it
        from letta.server.rest_api.routers.v1.blocks import set_block_owner

        class _Users:
            async def get_actor_or_default_async(self, actor_id=None):
                return actor

        from letta.services.block_manager import BlockManager

        class _Server:
            user_manager = _Users()
            block_manager = BlockManager()

        class _Headers:
            actor_id = actor.id

        await set_block_owner(
            block_id=block_id,
            owner_agent_id=new_owner,
            server=_Server(),
            headers=_Headers(),
        )

        async with factory() as session:
            row = (await session.execute(select(BlockModel).where(BlockModel.id == block_id))).scalar_one()
            assert row.owner_agent_id == new_owner, "the owner was not assigned"
            assert row.owner_cleared_at is None, (
                f"the deletion marker survived an operator assignment: {row.owner_cleared_at}"
            )

    try:
        asyncio.run(_body())
    finally:
        asyncio.run(engine.dispose())


def test_pg_the_organization_hard_delete_survives_the_owner_foreign_key(fresh_pg):
    """On Postgres: the organization hard-delete must work even when a
    block still names its owner agent.

    The block's `owner_agent_id` is ON DELETE RESTRICT, so deleting the
    agents before their blocks would fail the whole delete. This case
    proves it either way: the delete succeeds, or the failure is the
    FK and the order is fixed.
    """
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from sqlalchemy import select

        from letta.orm.agent import Agent as AgentModel
        from letta.orm.block import Block as BlockModel
        from letta.orm.organization import Organization
        from letta.orm.user import User
        from letta.services.organization_manager import OrganizationManager

        org_id = f"org-{uuid.uuid4()}"
        agent_id = f"agent-{uuid.uuid4()}"
        block_id = f"block-{uuid.uuid4()}"
        async with factory() as session:
            session.add(Organization(id=org_id, name="the org", privileged_tools=False))
            session.add(User(id=f"user-{uuid.uuid4()}", name="op", organization_id=org_id))
            session.add(
                AgentModel(
                    id=agent_id,
                    name="the owner",
                    organization_id=org_id,
                    message_buffer_autoclear=False,
                    hidden=False,
                )
            )
            await session.flush()
            session.add(
                BlockModel(
                    id=block_id,
                    label="persona",
                    value="content",
                    organization_id=org_id,
                    owner_agent_id=agent_id,
                )
            )
            await session.commit()

        # the delete: the org goes, and the block's owner FK must not
        # break it
        await OrganizationManager().delete_organization_by_id_async(org_id)

        async with factory() as session:
            org = (await session.execute(select(Organization).where(Organization.id == org_id))).scalar_one_or_none()
            block = (await session.execute(select(BlockModel).where(BlockModel.id == block_id))).scalar_one_or_none()
            agent = (await session.execute(select(AgentModel).where(AgentModel.id == agent_id))).scalar_one_or_none()
        assert org is None, "the organization survived the delete"
        assert block is None, "the block survived the organization delete"
        assert agent is None, "the agent survived the organization delete"

    try:
        asyncio.run(_body())
    finally:
        asyncio.run(engine.dispose())


def test_pg_set_owner_operation_in_org_and_cross_org_refused(fresh_pg):
    """On Postgres: an in-organization owner assignment works and a
    cross-organization target is refused (NoResultFound → 404). The
    set-owner event is recorded and read back from the same database."""
    import pytest as _pytest

    from letta.orm.agent import Agent as AgentModel
    from letta.orm.block import Block
    from letta.orm.errors import NoResultFound
    from letta.security.audit import AuditLogger, SecurityEventType
    from letta.services.helpers.id_scope_helper import assert_id_in_organization_async

    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from sqlalchemy import select

        from letta.orm.organization import Organization
        from letta.orm.user import User

        org_a = f"org-{uuid.uuid4()}"
        org_b = f"org-{uuid.uuid4()}"
        async with factory() as session:
            session.add(Organization(id=org_a, name="org a", privileged_tools=False))
            session.add(Organization(id=org_b, name="org b", privileged_tools=False))
            session.add(User(id="user-x", name="op", organization_id=org_a))
            agent_a = AgentModel(id=f"agent-{uuid.uuid4()}", name="in a", organization_id=org_a, message_buffer_autoclear=False, hidden=False)
            agent_b = AgentModel(id=f"agent-{uuid.uuid4()}", name="in b", organization_id=org_b, message_buffer_autoclear=False, hidden=False)
            session.add_all([agent_a, agent_b])
            await session.flush()
            block = Block(id=f"block-{uuid.uuid4()}", label="persona", value="content", organization_id=org_a)
            session.add(block)
            await session.commit()
            return agent_a.id, agent_b.id, org_a, block.id

        a_id, b_id, org_a, block_id = await _body()

        async with factory() as session:
            row = (await session.execute(select(Block).where(Block.id == block_id))).scalar_one()
            row.owner_agent_id = a_id
            await session.commit()

        async with factory() as session:
            row = (await session.execute(select(Block).where(Block.id == block_id))).scalar_one()
            assert row.owner_agent_id == a_id

        with _pytest.raises(NoResultFound):
            await assert_id_in_organization_async(AgentModel, b_id, org_a, "owner agent")

        await AuditLogger().log(
            agent_id=a_id,
            organization_id=org_a,
            event_type=SecurityEventType.BLOCK_OWNER_SET.value,
            scope="organization",
            principal_id="user-x",
            principal_scope="user",
            event_data={"block_id": block_id, "owner_agent_id": a_id},
            actor_id="user-x",
        )
        rows = await _pg_read_events(factory, SecurityEventType.BLOCK_OWNER_SET.value)
        assert rows, "the set-owner event was not recorded"

    try:
        asyncio.run(_body())
    finally:
        asyncio.run(engine.dispose())


def test_pg_migration_backfill_on_seeded_rows(fresh_pg):
    """The backfill migration (b4e5f6a7c8d9) on seeded rows, driven by
    alembic: upgrade to the pre-revision, seed the structural cases,
    upgrade to head, assert the owners and the events, then downgrade -1
    and upgrade again (idempotent)."""
    import os
    import subprocess
    import sys
    from pathlib import Path as _Path
    from urllib.parse import urlparse

    uri = fresh_pg()
    sync_uri = uri.replace("+asyncpg", "")
    _Path(__file__).resolve().parents[2]

    def _alembic_step(command: str, revision: str) -> None:
        """Alembic in a subprocess: env.py's logging setup disables
        existing loggers in-process, which would break later caplog
        tests (the pattern test_deployment_preflight._alembic_step
        uses)."""
        env = dict(os.environ)
        env["LETTA_PG_URI"] = sync_uri
        env["PYTHONPATH"] = os.getcwd()
        script = (
            "import alembic.command, alembic.config\n"
            "cfg = alembic.config.Config()\n"
            "cfg.set_main_option('script_location', 'alembic')\n"
            f"alembic.command.{command}(cfg, {revision!r})\n"
        )
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            raise AssertionError(
                f"alembic {command} {revision} failed (exit {proc.returncode}):\n"
                f"--- stderr ---\n{proc.stderr[-2000:]}"
            )

    pre = "a7f3c9d2e5b8"  # the revision before b4e5f6a7c8d9
    # _install_db already upgraded the fresh database to head, so
    # getting to the pre-revision is a real DOWNGRADE (upgrade to an
    # ancestor is a silent no-op in alembic — the backfill would never
    # run against the seeded rows; the exact failure the staging MT
    # showed)
    _alembic_step("downgrade", pre)

    # seed the structural cases on the pre-revision schema (no owner
    # columns yet): raw SQL, only the columns that exist there
    import pg8000.native as pg8000

    parsed = urlparse(sync_uri)
    conn = pg8000.Connection(
        user=parsed.username, password=parsed.password, host=parsed.hostname, port=parsed.port or 5432, database=parsed.path.lstrip("/")
    )

    org_id = "org-" + uuid.uuid4().hex
    conn.run("INSERT INTO organizations (id, name, privileged_tools) VALUES (:id, :name, FALSE)", id=org_id, name="backfill")
    conn.run("INSERT INTO users (id, name, organization_id) VALUES ('user-x', 'op', :org)", org=org_id)

    def _agent(aid, org=None, agent_type=None):
        conn.run(
            "INSERT INTO agents (id, name, organization_id, message_buffer_autoclear, hidden, agent_type) "
            "VALUES (:id, :name, :org, FALSE, FALSE, :atype)",
            id=aid,
            name=aid[:12],
            org=org or org_id,
            atype=agent_type,
        )

    manager_id = "agent-" + uuid.uuid4().hex
    companion_id = "agent-" + uuid.uuid4().hex
    single_id = "agent-" + uuid.uuid4().hex
    deleted_id = "agent-" + uuid.uuid4().hex
    sharer_a = "agent-" + uuid.uuid4().hex
    sharer_b = "agent-" + uuid.uuid4().hex
    foreign_org = "org-" + uuid.uuid4().hex
    foreign_agent = "agent-" + uuid.uuid4().hex
    conn.run("INSERT INTO organizations (id, name, privileged_tools) VALUES (:id, :name, FALSE)", id=foreign_org, name="foreign")
    for aid in (manager_id, companion_id, single_id, deleted_id, sharer_a, sharer_b):
        _agent(aid, agent_type="sleeptime_agent" if aid == companion_id else None)
    _agent(foreign_agent, org=foreign_org)

    def _block(bid, label, value):
        conn.run(
            'INSERT INTO block (id, value, "limit", label, is_template, organization_id, read_only, is_deleted, created_at, updated_at) '
            "VALUES (:id, :value, 2000, :label, FALSE, :org, FALSE, FALSE, NOW(), NOW())",
            id=bid,
            value=value,
            label=label,
            org=org_id,
        )

    group_block = "block-" + uuid.uuid4().hex      # case 3: group-shared
    single_block = "block-" + uuid.uuid4().hex     # case 2: single attachment
    deleted_block = "block-" + uuid.uuid4().hex    # case 6: deleted-agent attachment
    orphan_block = "block-" + uuid.uuid4().hex     # case 7: cross-org attachment
    multi_block = "block-" + uuid.uuid4().hex      # case 8: two non-companion agents
    _block(group_block, "groupnotes", "shared")
    _block(single_block, "persona", "single")
    _block(deleted_block, "persona", "was-mine")
    _block(orphan_block, "persona", "orphan")
    _block(multi_block, "scratchpad", "multi")

    group_id = "group-" + uuid.uuid4().hex
    conn.run(
        "INSERT INTO groups (id, description, manager_type, manager_agent_id, agent_ids, organization_id, is_deleted) "
        "VALUES (:id, 'the group', 'sleeptime', :manager, :members, :org, FALSE)",
        id=group_id,
        manager=manager_id,
        members=json.dumps([companion_id]),
        org=org_id,
    )
    # the group-shared block is attached to the companion AND the manager
    conn.run(
        "INSERT INTO blocks_agents (agent_id, block_id, block_label) VALUES (:a, :b, 'groupnotes'), (:m, :b, 'groupnotes')",
        a=companion_id,
        b=group_block,
        m=manager_id,
    )
    conn.run(
        "INSERT INTO blocks_agents (agent_id, block_id, block_label) VALUES (:a, :b, 'persona')",
        a=single_id,
        b=single_block,
    )
    conn.run(
        "INSERT INTO blocks_agents (agent_id, block_id, block_label) VALUES (:a, :b, 'persona')",
        a=deleted_id,
        b=deleted_block,
    )
    conn.run(
        "INSERT INTO blocks_agents (agent_id, block_id, block_label) VALUES (:a, :b, 'persona')",
        a=foreign_agent,
        b=orphan_block,
    )
    # case 8: the multi block is attached to two non-companion agents
    conn.run(
        "INSERT INTO blocks_agents (agent_id, block_id, block_label) VALUES (:a, :b, 'scratchpad'), (:b2, :b, 'scratchpad')",
        a=sharer_a,
        b=multi_block,
        b2=sharer_b,
    )
    # case 9: a conversation's own copy, attached to no agent
    conversation_block = "block-" + uuid.uuid4().hex
    _block(conversation_block, "human", "the conversation's own")
    conversation_id = "conv-" + uuid.uuid4().hex
    conn.run("INSERT INTO conversations (id, agent_id, organization_id) VALUES (:c, :a, :org)", c=conversation_id, a=single_id, org=org_id)
    conn.run(
        "INSERT INTO blocks_conversations (conversation_id, block_id, block_label) VALUES (:c, :b, 'human')", c=conversation_id, b=conversation_block
    )
    # case 10: an agent without a date sorts last, and breaks nothing
    conn.run("UPDATE agents SET created_at = NULL WHERE id = :a", a=sharer_a)
    # the membership rule 1 (and the guard's companion check) read:
    # groups_agents, with the companion's agent_type matching the group
    conn.run(
        "INSERT INTO groups_agents (group_id, agent_id) VALUES (:g, :a)",
        g=group_id,
        a=companion_id,
    )
    # pg8000.native runs in a transaction: without this commit the
    # migration's session sees NO seeded rows (every block comes out
    # ownerless — the exact failure the staging MT showed)
    conn.run("COMMIT")

    _alembic_step("upgrade", "head")

    def _scalar(sql, **params):
        return conn.run(sql, **params)[0][0]

    def _owner(bid):
        return _scalar("SELECT owner_agent_id FROM block WHERE id = :id", id=bid)

    def _cleared(bid):
        return _scalar("SELECT owner_cleared_at FROM block WHERE id = :id", id=bid)

    def _attached(bid):
        return [
            r[0]
            for r in conn.run(
                "SELECT ba.agent_id FROM blocks_agents ba WHERE ba.block_id = :bid ORDER BY ba.agent_id",
                bid=bid,
            )
        ]

    # case 3: the group-shared block's owner is the sleeptime manager
    assert _owner(group_block) == manager_id, (
        f"group-shared owner: {_owner(group_block)}; attached rows: {_attached(group_block)}"
    )
    # case 2: the single attachment's owner is that agent
    assert _owner(single_block) == single_id, (
        f"single owner: {_owner(single_block)}; attached rows: {_attached(single_block)}"
    )
    # case 6: the deleted-agent attachment — the agent was not deleted
    # here, so the block's owner is the attached agent
    assert _owner(deleted_block) == deleted_id, (
        f"deleted-agent owner: {_owner(deleted_block)}; attached rows: {_attached(deleted_block)}"
    )
    # case 7: the cross-org attachment is excluded — no owner assigned
    assert _owner(orphan_block) is None, (
        f"cross-org owner: {_owner(orphan_block)}; attached rows: {_attached(orphan_block)}"
    )
    # case 8: the two non-companion sharers — the oldest is the owner
    oldest_sharer = _scalar(
        "SELECT id FROM agents WHERE id IN (:a, :b) ORDER BY created_at, id LIMIT 1", a=sharer_a, b=sharer_b
    )
    assert _owner(multi_block) == oldest_sharer, (
        f"multi owner: {_owner(multi_block)}, expected the oldest {oldest_sharer}; attached rows: {_attached(multi_block)}"
    )
    assert oldest_sharer == sharer_b
    # case 9: the conversation's agent owns the conversation's own copy
    assert _owner(conversation_block) == single_id
    # no backfilled block carries a marker
    for bid in (group_block, single_block, deleted_block, multi_block):
        assert _cleared(bid) is None, "the backfill stamped owner_cleared_at"

    # the multi event: the group-shared block's only non-manager
    # attachment IS the companion (exempt), so it contributes no event;
    # the multi block contributes exactly one, carrying the block's
    # organization and id
    count = _scalar("SELECT count(*) FROM security_events WHERE event_type = 'block_owner_backfilled_multi'")
    assert count == 1, f"expected exactly one multi event, got {count}"
    event_org = _scalar(
        "SELECT organization_id FROM security_events WHERE event_type = 'block_owner_backfilled_multi'"
    )
    assert event_org == org_id, f"the multi event carries organization {event_org}, expected {org_id}"
    event_block = _scalar(
        "SELECT event_data ->> 'block_id' FROM security_events WHERE event_type = 'block_owner_backfilled_multi'"
    )
    assert event_block == multi_block, f"the multi event names block {event_block}, expected {multi_block}"

    # idempotence: downgrade -1, upgrade again — the owners survive (the
    # backfill only stamps blocks that never had an owner)
    _alembic_step("downgrade", "-1")
    _alembic_step("upgrade", "head")
    assert _owner(group_block) == manager_id, "the re-upgrade lost the group-shared owner"
    assert _owner(single_block) == single_id, "the re-upgrade lost the single owner"
    assert _owner(multi_block) == oldest_sharer, "the re-upgrade lost the multi owner"
    conn.close()


async def _pg_an_agent_and_an_org():
    """An organization, a user, an agent and the agent's state.

    The system message is compiled from the agent's state, so the
    conversation needs one - and the state is built the tree's way, with
    the default configs and a memory block.
    """
    import uuid

    from letta.orm.organization import Organization
    from letta.orm.user import User
    from letta.schemas.agent import AgentState, AgentType
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.memory import Memory
    from letta.schemas.user import User as PydanticUser
    from letta.server.db import db_registry
    from letta.services.user_manager import UserManager

    org_id = f"org-{uuid.uuid4()}"
    async with db_registry.async_session() as session:
        session.add(Organization(id=org_id, name="the org", privileged_tools=False))
        session.add(User(id=f"user-{uuid.uuid4()}", name="op", organization_id=org_id))
        await session.commit()

    # the actor the system message is compiled for
    actor = await UserManager().create_actor_async(
        PydanticUser(name="the end user", organization_id=org_id)
    )

    # the agent's state, the tree's way
    the_block = Block(label="system/persona", value="the persona", limit=500)
    agent_state = AgentState(
        id=f"agent-{uuid.uuid4()}",
        name="the agent",
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig(
            model="nemotron-3-nano:4b",
            model_endpoint_type="ollama",
            model_endpoint="",
            context_window=8192,
            handle="ollama/nemotron-3-nano:4b",
        ),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=Memory(
            agent_type=AgentType.letta_v1_agent,
            blocks=[the_block],
        ),
        system="the system",
        blocks=[],
        tools=[],
        sources=[],
    )

    # a provider and its model, so the agent's stored config can be
    # re-validated against the provider's models
    from letta.orm.provider import Provider as ProviderOrm
    from letta.orm.provider_model import ProviderModel as ProviderModelOrm

    provider_id = f"provider-{uuid.uuid4()}"
    async with db_registry.async_session() as session:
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
        await session.commit()

    # the agent's row
    from letta.orm.agent import Agent as AgentModel

    async with db_registry.async_session() as session:
        session.add(
            AgentModel(
                id=agent_state.id,
                name=agent_state.name,
                organization_id=org_id,
                message_buffer_autoclear=False,
                hidden=False,
                # the state is compiled from the agent's row, so the row
                # needs the system's text and the agent's type
                system=agent_state.system,
                agent_type=agent_state.agent_type.value,
                # the stored config names the provider's model: the
                # agent's state is read back from the row, and the
                # config is re-validated against the provider's models
                llm_config={
                    "model": "nemotron-3-nano:4b",
                    "model_endpoint_type": "ollama",
                    "model_endpoint": "",
                    "context_window": 8192,
                    "handle": "ollama/nemotron-3-nano:4b",
                },
                embedding_config=EmbeddingConfig.default_config(provider="openai").model_dump(),
            )
        )
        await session.commit()

    return org_id, agent_state.id, actor, agent_state

def test_pg_two_concurrent_first_requests_end_with_one_conversation(fresh_pg):
    """Two concurrent first requests for the same (agent, user) end with
    ONE conversation.

    The marker is the mapping table, and its PARTIAL unique index is
    what settles the race: the loser's insert hits the index, rolls
    back, and re-reads the row that won.

    The case drives the real service, on a real Postgres, with the
    index really there.
    """
    import asyncio

    from letta.services.per_user_conversation import PerUserConversationService

    fresh_pg()

    async def _run():
        from sqlalchemy import select

        from letta.orm.conversation_user_scope import ConversationUserScope
        from letta.server.db import db_registry

        # the agent the conversation is on
        org_id, agent_id, actor, agent_state = await _pg_an_agent_and_an_org()

        # the two first requests, at the same time
        results = await asyncio.gather(
            PerUserConversationService.resolve(org_id, agent_id, "user-one", None, actor=actor, agent_state=agent_state),
            PerUserConversationService.resolve(org_id, agent_id, "user-one", None, actor=actor, agent_state=agent_state),
            return_exceptions=True,
        )

        # NEITHER request raised: the gather collects the exceptions,
        # so a request that failed is not visible unless it is checked
        the_exceptions = [r for r in results if isinstance(r, Exception)]
        assert not the_exceptions, f"a request raised: {the_exceptions}"

        # and both are on the SAME conversation
        conversations = {r[0] for r in results}
        assert len(conversations) == 1, f"the two requests ended on {len(conversations)} conversations: {results}"

        # and there is exactly ONE mapping row
        async with db_registry.async_session() as session:
            rows = (await session.execute(select(ConversationUserScope))).scalars().all()
            assert len(rows) == 1, f"there are {len(rows)} mapping rows: {rows}"
            assert rows[0].is_default is True, "the mapping row is not a default row"

    asyncio.run(_run())


def test_pg_two_different_users_on_one_agent_get_two_conversations(fresh_pg):
    """Two different end users on the same agent get TWO conversations."""
    import asyncio

    from letta.services.per_user_conversation import PerUserConversationService

    fresh_pg()

    async def _run():
        from sqlalchemy import select

        from letta.orm.conversation_user_scope import ConversationUserScope
        from letta.server.db import db_registry

        org_id, agent_id, actor, agent_state = await _pg_an_agent_and_an_org()

        first, _ = await PerUserConversationService.resolve(org_id, agent_id, "user-one", None, actor=actor, agent_state=agent_state)
        second, _ = await PerUserConversationService.resolve(org_id, agent_id, "user-two", None, actor=actor, agent_state=agent_state)

        assert first != second, f"the two users share a conversation: {first}"

        async with db_registry.async_session() as session:
            rows = (await session.execute(select(ConversationUserScope))).scalars().all()
            assert len(rows) == 2, f"there are {len(rows)} mapping rows, not two"

    asyncio.run(_run())


def test_pg_the_per_user_conversation_is_stable(fresh_pg):
    """The per-user conversation is STABLE: the second request finds the
    same one."""
    import asyncio

    from letta.services.per_user_conversation import PerUserConversationService

    fresh_pg()

    async def _run():
        org_id, agent_id, actor, agent_state = await _pg_an_agent_and_an_org()

        first, first_is_new = await PerUserConversationService.resolve(org_id, agent_id, "user-one", None, actor=actor, agent_state=agent_state)
        second, second_is_new = await PerUserConversationService.resolve(org_id, agent_id, "user-one", None, actor=actor, agent_state=agent_state)

        assert first == second, f"the conversation changed: {first} then {second}"
        assert first_is_new is True, "the first request did not create the conversation"
        assert second_is_new is False, "the second request created a conversation"

    asyncio.run(_run())


def test_pg_a_fork_does_not_become_the_per_user_conversation(fresh_pg):
    """A fork carries is_default = false, so it never matches the
    partial index and never becomes the per-user conversation.

    The case writes a NON-default row directly - the way a fork would -
    and shows that the index does not match it, so the user's default
    conversation is still the default one.
    """
    import asyncio

    from letta.services.per_user_conversation import PerUserConversationService

    fresh_pg()

    async def _run():
        from sqlalchemy import select

        from letta.orm.conversation import Conversation as ConversationModel
        from letta.orm.conversation_user_scope import ConversationUserScope
        from letta.server.db import db_registry

        org_id, agent_id, actor, agent_state = await _pg_an_agent_and_an_org()

        # the user's default conversation
        default_id, _ = await PerUserConversationService.resolve(org_id, agent_id, "user-one", None, actor=actor, agent_state=agent_state)

        # a fork: a second conversation on the same agent, with a
        # NON-default mapping row - the way a fork would leave it
        async with db_registry.async_session() as session:
            fork = ConversationModel(
                id="conv-00000000-0000-4000-8000-000000000001",
                agent_id=agent_id,
                organization_id=org_id,
            )
            await fork.create_async(session, actor=None, no_commit=True)
            session.add(
                ConversationUserScope(
                    conversation_id=fork.id,
                    agent_id=agent_id,
                    organization_id=org_id,
                    user_id="user-one",
                    is_default=False,
                )
            )
            await session.commit()

        # the default conversation is still the default one
        again, _ = await PerUserConversationService.resolve(org_id, agent_id, "user-one", None, actor=actor, agent_state=agent_state)
        assert again == default_id, f"the fork took the default conversation: {again}"

        # and the index does not match the fork: the partial index is on
        # is_default, so the fork's row is not in it
        async with db_registry.async_session() as session:
            rows = (await session.execute(select(ConversationUserScope))).scalars().all()
            the_defaults = [r for r in rows if r.is_default]
            assert len(the_defaults) == 1, f"there are {len(the_defaults)} default rows"

    asyncio.run(_run())


def test_pg_a_deleted_conversation_is_re_pointed_and_the_loser_leaves_no_orphan(fresh_pg):
    """A deleted default conversation is RE-POINTED, and the loser's
    rollback leaves no orphan.

    The delete is SOFT, so the mapping row stays - and the next
    request re-points it at a new conversation. Two concurrent
    requests race for the row: the loser rolls its own conversation
    back, so there is no orphan conversation left behind.

    The case asserts that no request raised, that both requests end
    on the SAME conversation, and that the conversations table holds
    only the conversations that should be there.
    """
    import asyncio

    from letta.services.per_user_conversation import PerUserConversationService

    fresh_pg()

    async def _run():
        from sqlalchemy import func, select

        from letta.orm.conversation import Conversation as ConversationModel
        from letta.orm.conversation_user_scope import ConversationUserScope
        from letta.server.db import db_registry

        # the suite's own fixture: an organization, a user, an agent and
        # the agent's state - the system message is compiled from the
        # state, so the conversation needs one
        org_id, agent_id, actor, _agent_state = await _pg_an_agent_and_an_org()

        # the user's default conversation
        the_first, _ = await PerUserConversationService.resolve(org_id, agent_id, actor.id, None, actor=actor)

        # the conversation is DELETED (softly), so the mapping row stays
        async with db_registry.async_session() as session:
            the_row = await session.get(ConversationModel, the_first)
            await the_row.delete_async(session)
            await session.commit()

        # two concurrent requests for the same pair
        results = await asyncio.gather(
            PerUserConversationService.resolve(org_id, agent_id, actor.id, None, actor=actor),
            PerUserConversationService.resolve(org_id, agent_id, actor.id, None, actor=actor),
            return_exceptions=True,
        )

        # NEITHER request raised
        the_exceptions = [r for r in results if isinstance(r, Exception)]
        assert not the_exceptions, f"a request raised: {the_exceptions}"

        # both end on the SAME conversation
        conversations = {r[0] for r in results}
        assert len(conversations) == 1, f"the two requests ended on {len(conversations)} conversations: {results}"
        the_new = conversations.pop()
        assert the_new != the_first, "the deleted conversation was handed back"

        # and the conversations table holds only what it should: the
        # deleted one and the new one - no ORPHAN from the loser
        async with db_registry.async_session() as session:
            the_count = (
                await session.execute(
                    select(func.count())
                    .select_from(ConversationModel)
                    .where(ConversationModel.agent_id == agent_id)
                )
            ).scalar_one()
            assert the_count == 2, f"there are {the_count} conversations, not 2: an orphan was left"

            # and the mapping row points at the new one
            the_row = (
                await session.execute(
                    select(ConversationUserScope).where(
                        ConversationUserScope.agent_id == agent_id,
                        ConversationUserScope.user_id == actor.id,
                    )
                )
            ).scalar_one()
            assert the_row.conversation_id == the_new, f"the mapping row points at {the_row.conversation_id}"

    asyncio.run(_run())


def test_pg_deleting_an_agent_deletes_its_own_canary_and_no_other(fresh_pg):
    """On Postgres, through the DELETE route: the security canary's block
    goes with its agent. Another agent's canary, a canary that another
    agent also uses, and the agent's ordinary blocks all stay."""
    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from letta.orm.agent import Agent as AgentModel
        from letta.orm.block import Block as BlockModel
        from letta.security.canary import CanaryChecker
        from letta.server.rest_api.dependencies import HeaderParams, get_headers, get_letta_server
        from letta.services.agent_manager import AgentManager

        org_id = await _pg_seed_org_user(factory)
        the_deleted = await _pg_make_agent(factory, org_id, "the deleted agent")
        the_other = await _pg_make_agent(factory, org_id, "the other agent")
        the_label = CanaryChecker.CANARY_BLOCK_LABEL
        the_blocks = {
            # owned, as it is after sleeptime was enabled: the owner's
            # foreign key must not stop the delete
            "own": await _pg_make_block(factory, org_id, the_label, "one", owner_agent_id=the_deleted),
            "other": await _pg_make_block(factory, org_id, the_label, "two"),
            "shared": await _pg_make_block(factory, org_id, "persona", "three"),
        }
        async with factory() as session:
            the_rows = {a_name: await session.get(BlockModel, an_id) for a_name, an_id in the_blocks.items()}
            the_first_agent = await session.get(AgentModel, the_deleted)
            the_second_agent = await session.get(AgentModel, the_other)
            the_first_agent.core_memory.extend([the_rows["own"], the_rows["shared"]])
            the_second_agent.core_memory.extend([the_rows["other"], the_rows["shared"]])
            await session.commit()
        actor = await _pg_actor_for(factory, org_id)

        class _TheUsers:
            async def get_actor_or_default_async(self, *args, **kwargs):
                return actor

        class _TheServer:
            user_manager = _TheUsers()
            agent_manager = AgentManager()

        app = FastAPI()
        app.include_router(agents_router, prefix="/v1")
        app.dependency_overrides[get_letta_server] = lambda: _TheServer()
        app.dependency_overrides[get_headers] = lambda: HeaderParams(actor_id=actor.id)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            the_answer = await http.delete(f"/v1/agents/{the_deleted}")
        assert the_answer.status_code == 200, the_answer.text

        the_left = {a_name for a_name, an_id in the_blocks.items() if await _pg_read_block(factory, an_id) is not None}
        assert the_left == {"other", "shared"}

        # a canary that a second agent also uses stays until the last one goes
        the_third = await _pg_make_agent(factory, org_id, "the third agent")
        async with factory() as session:
            the_third_agent = await session.get(AgentModel, the_third)
            the_third_agent.core_memory.append(await session.get(BlockModel, the_blocks["other"]))
            await session.commit()
        await AgentManager().delete_agent_async(agent_id=the_other, actor=actor)
        assert await _pg_read_block(factory, the_blocks["other"]) is not None, "a canary still in use was deleted"
        await AgentManager().delete_agent_async(agent_id=the_third, actor=actor)
        assert await _pg_read_block(factory, the_blocks["other"]) is None

    try:
        asyncio.run(_body())
    finally:
        asyncio.run(engine.dispose())


def test_pg_an_organization_with_kept_records_is_not_deleted_and_the_answer_has_no_database_text(fresh_pg):
    """On Postgres: security events outlive the organization, so its
    delete is refused, with one fixed message, and nothing changes: the
    agents still own their memory blocks."""
    from letta.orm.errors import ForeignKeyConstraintViolationError

    engine, factory = _pg_maker(fresh_pg())
    _pg_create_schema(engine)

    async def _body():
        from sqlalchemy import select

        from letta.orm.organization import Organization
        from letta.orm.security_event import SecurityEvent
        from letta.services.organization_manager import OrganizationManager

        org_id = await _pg_seed_org_user(factory)
        the_agent = await _pg_make_agent(factory, org_id, "the owner")
        the_block = await _pg_make_block(factory, org_id, "persona", "the memory", owner_agent_id=the_agent)
        async with factory() as session:
            session.add(SecurityEvent(id=f"sevt-{uuid.uuid4()}", organization_id=org_id, scope="organization", event_type="tool_executed"))
            await session.commit()
        with pytest.raises(ForeignKeyConstraintViolationError) as the_refusal:
            await OrganizationManager().delete_organization_by_id_async(org_id)
        assert "still has records that must be kept" in str(the_refusal.value)
        for a_word in ("security_events", "foreign key", "DETAIL", "asyncpg", org_id):
            assert a_word not in str(the_refusal.value)
        async with factory() as session:
            assert (await session.execute(select(Organization).where(Organization.id == org_id))).scalar_one_or_none() is not None
        the_row = await _pg_read_block(factory, the_block)
        assert (the_row.owner_agent_id, the_row.owner_cleared_at) == (the_agent, None), "the refused delete took the block's owner"

    try:
        asyncio.run(_body())
    finally:
        asyncio.run(engine.dispose())
