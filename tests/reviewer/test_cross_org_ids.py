"""Cross-organization id refusal: ids from another organization in a
request body refuse the whole request with 404, and nothing is written.

Through the real POST /v1/agents/ route (the app principal of org B
sending org A's ids, with its own ids answering 2xx first so the test is
not vacuous). The manager rule: every body-supplied id is looked up with
`organization_id == actor.organization_id`; one foreign or missing id
refuses the whole create; the error names no ids.
"""

import sys
import uuid
from unittest.mock import MagicMock

import httpx
import pytest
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
def registry(monkeypatch):
    import asyncio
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


def _make_app():
    """The real agents router with the principal stack; the server stub
    delegates create_agent_async to the REAL AgentManager."""

    from letta.services.agent_manager import AgentManager

    class _StubServer(MagicMock):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            from letta.services.user_manager import UserManager

            manager = UserManager()

            async def _get_actor(actor_id=None):
                return await manager.get_actor_or_default_async(actor_id=actor_id)

            self.user_manager = MagicMock()
            self.user_manager.get_actor_or_default_async = _get_actor

        async def create_agent_async(self, agent_create, actor):
            return await AgentManager().create_agent_async(agent_create, actor=actor)

        async def update_agent_async(self, agent_id, request, actor):
            return await AgentManager().update_agent_async(agent_id=agent_id, agent_update=request, actor=actor)

        async def create_group_async(self, group, actor):
            from letta.services.group_manager import GroupManager

            return await GroupManager().create_group_async(group, actor=actor)

        async def modify_group_async(self, group_id, group_update, actor):
            from letta.services.group_manager import GroupManager

            return await GroupManager().modify_group_async(group_id=group_id, group_update=group_update, actor=actor)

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
        return _StubServer()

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
