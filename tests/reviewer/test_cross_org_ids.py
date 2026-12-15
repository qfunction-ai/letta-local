"""Cross-organization id refusal: ids from another organization in a
request body refuse the whole request with 404, and nothing is written.

Through the real POST /v1/agents/ route (the app principal of org B
sending org A's ids, with its own ids answering 2xx first so the test is
not vacuous). The manager rule: every body-supplied id is looked up with
`organization_id == actor.organization_id`; one foreign or missing id
refuses the whole create; the error names no ids.
"""

import json
import sys
import uuid
from unittest.mock import MagicMock

import httpx
import pytest

from letta.security.audit import Attribution
from fastapi import Depends, FastAPI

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

    from letta.orm.base import Base
    from letta.schemas.agent import CreateAgent
    from letta.schemas.llm_config import LLMConfig
    from letta.settings import model_settings
    import letta.server.db as dbmod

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

        from letta.services.job_manager import JobManager

        jobs = JobManager()
        self.job_manager = MagicMock()
        self.job_manager.create_job_async = jobs.create_job_async
        self.job_manager.update_job_by_id_async = jobs.update_job_by_id_async
        self.job_manager.get_job_by_id_async = jobs.get_job_by_id_async
        self.job_manager.safe_update_job_status_async = jobs.safe_update_job_status_async

        from letta.services.sandbox_config_manager import SandboxConfigManager
        from letta.services.run_manager import RunManager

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
    from sqlalchemy import text as _text
    from letta.server.db import db_registry as _db
    import asyncio as _aio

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
    from letta.services.helpers.agent_manager_helper import validate_agent_exists_async
    from letta.server.db import db_registry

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

    from letta.orm.sandbox_config import SandboxConfig
    from letta.schemas.enums import SandboxType
    from letta.server.db import db_registry
    from sqlalchemy import text as _text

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
    from letta.services.tool_sandbox.base import AsyncToolSandboxBase
    from letta.services.sandbox_config_manager import SandboxConfigManager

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

    from letta.schemas.run import Run as PydanticRun
    from letta.schemas.user import User as PydanticUser
    from letta.services.run_manager import RunManager
    from letta.server.db import db_registry as _db
    from sqlalchemy import text as _text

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

    from letta.schemas.enums import JobStatus, ProviderType
    from letta.schemas.user import User as PydanticUser
    from letta.services.llm_batch_manager import LLMBatchManager
    from letta.server.db import db_registry as _db
    from sqlalchemy import text as _text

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

    from letta.schemas.group import ManagerType
    from letta.groups.sleeptime_multi_agent_v3 import SleeptimeMultiAgentV3
    from letta.schemas.agent import AgentState as PydanticAgentState
    from letta.schemas.group import Group as PydanticGroup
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

    from letta.server.db import db_registry
    from letta.orm.app_principals import AppPrincipal

    async def revoke():
        async with db_registry.async_session() as session:
            row = await session.get(AppPrincipal, app_id)
            row.status = "revoked"
            await session.flush()

    asyncio.run(revoke())


def _detach_app(app_id):
    import asyncio

    from letta.server.db import db_registry
    from sqlalchemy import text as _text

    async def detach():
        async with db_registry.async_session() as session:
            await session.execute(_text("DELETE FROM app_organizations WHERE app_id = :a"), {"a": app_id})
            await session.flush()

    asyncio.run(detach())


def _message_count_for_agent(agent_id):
    import asyncio

    from letta.server.db import db_registry
    from sqlalchemy import text as _text

    async def count():
        async with db_registry.async_session() as session:
            return (await session.execute(_text("SELECT COUNT(*) FROM messages WHERE agent_id = :a"), {"a": agent_id})).scalar_one()

    return asyncio.run(count())


def _refusal_event_count(principal_suffix):
    import asyncio

    from letta.server.db import db_registry
    from sqlalchemy import text as _text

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


    from letta.schemas.enums import JobStatus, ProviderType
    from letta.schemas.user import User as PydanticUser
    from letta.services.llm_batch_manager import LLMBatchManager

    import uuid as _uuid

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

    from anthropic.types.beta.messages import BetaMessageBatch, BetaMessageBatchRequestCounts
    from datetime import datetime as _dt, timezone as _tz

    from letta.schemas.enums import JobStatus, ProviderType
    from letta.schemas.user import User as PydanticUser
    from letta.services.llm_batch_manager import LLMBatchManager

    jobs_get_id = f"job-{_uuid.uuid4()}"
    app_id, token = _seed_app_for_org_b()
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
