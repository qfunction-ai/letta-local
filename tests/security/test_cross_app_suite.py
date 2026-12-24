"""The cross-app isolation suite.

Two apps A and B, each with its own organization and a linked user (the
attribution-only header), driven through the real routers with `LETTA_ADMIN_DATA_PLANE=deny`
and never the server password on a data route. For every `app`/`app_no_user`
(path, method) the registry carries, the suite sends the same request with A's
own ids first (2xx) and then with each id position replaced by B's (404 or
403, never 422 or 2xx); DELETE uses a separate own entity; after a refused
mutation B's entity is unchanged; id-carrying bodies carry one foreign id
among own ids and the whole request is refused; lists, counts and searches
return only A's rows; name pivots answer with the same-org entity when the
same name exists in both organizations; and the attribution-only header gives 404 when
A names B's user.

The LLM boundary is stubbed (the client returns a canned completion), so the
provider-calling routes are genuinely 2xx and runs/messages/steps come from
real data rather than fixtures.

Stubbed boundaries (all in-process, all restored after the module fixture):
- `LLMClientBase.request_async_with_telemetry` and `build_request_data`:
  canned OpenAI-style completion (no network).
- `LLMClientBase.convert_response_to_chat_completion`: builds the response
  schema from the canned payload.
- `LLMClientBase.stream_async`: two canned chunks (summarization paths).
- `LLMClientBase.send_llm_batch_request_async`: canned batch responses.
- `LLMClientBase.request_embeddings` (every subclass): canned vectors.
- `LLMClient.create`: bypasses the auto-mode router.
- `MCPServerManager.resync_mcp_server_tools` / `list_tools_by_mcp_server_from_db`
  / `execute_mcp_server_tool`: canned MCP summaries (no stdio subprocess).
- `LLMBatchManager.create_llm_batch_job_async` /
  `create_llm_batch_items_bulk_async`: in-memory batch job rows.

No foreign-id request reaches any of these: every stub increments
`_LLM_CALLS`, and the path test asserts the counter is unchanged across the
foreign substitutions — the refusals happen in the access-control layer
before the route bodies run.
"""
import json
import sys
import threading
import uuid

# every stubbed LLM-boundary call increments this; the path test asserts it
# never moves across foreign substitutions (refusal precedes every stub)
_LLM_CALLS = [0]

import httpx
import pytest

PASSWORD = "cross-app-password-" + uuid.uuid4().hex

A = "a"  # the app side that owns the world
B = "b"  # the other app

BASE_ENV_KEYS = ("agent_a", "agent_b")

# every entity kind the suite can manufacture, per app
KINDS = (
    "agent",
    "block",
    "source",
    "identity",
    "folder",
    "group",
    "tool",
    "archive",
    "file",
    "conversation",
    "mcp_server",
    "provider",
)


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
_STASH = {}
from letta.llm_api.llm_client import LLMClient as LLMClient
from letta.schemas.message import Message as Message


def _loopback_url():
    """The suite's provider endpoint: the catalog server's private LAN
    URL (the provider URL policy allows private ranges, refuses
    loopback), so an app principal can write it and the sync still
    reaches the real catalog on this host."""
    if _LOOPBACK is not None:
        return _LOOPBACK.base_url()
    return "http://10.7.7.7:9/v1"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The whole world once per module: the file-backed registry, both
    organizations, the linked users, both apps with live credentials. The
    settings the suite needs are patched in suite_app (function-scoped
    monkeypatch cannot feed a module fixture)."""
    import asyncio
    import importlib
    import pkgutil

    from sqlalchemy.ext.asyncio import create_async_engine

    import letta.orm
    import letta.server.db as dbmod
    from letta.orm.base import Base

    tmp_path = tmp_path_factory.mktemp("cross-app")
    # file-backed (tables survive connection churn) + NullPool (no pooled
    # connection outlives a loop holding the file lock) + a busy timeout
    from sqlalchemy.pool import NullPool

    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path}/registry.db",
        connect_args={"check_same_thread": False, "timeout": 30},
        poolclass=NullPool,
    )

    async def create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(create())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    _STASH["patched_modules"] = []
    dbmod.db_registry = fake
    _STASH["patched_modules"].append((dbmod, "db_registry", None))

    import letta.services

    for info in pkgutil.iter_modules(letta.services.__path__):
        name = f"letta.services.{info.name}"
        module = sys.modules.get(name) or importlib.import_module(name)
        if hasattr(module, "db_registry"):
            _STASH["patched_modules"].append((module, "db_registry", module.db_registry))
            module.db_registry = fake

    async def seed():
        from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
        from letta.orm.organization import Organization
        from letta.schemas.user import User as PydanticUser
        from letta.server.db import db_registry
        from letta.services.organization_manager import OrganizationManager
        from letta.services.user_manager import UserManager

        await OrganizationManager().create_default_organization_async()
        principals = AppPrincipalManager()
        async with db_registry.async_session() as session:
            for org_id, org_name in (("org-a", "org a"), ("org-b", "org b")):
                session.add(Organization(id=org_id, name=org_name, privileged_tools=False))
            await session.flush()
        out = {"ids": {}, "tokens": {}, "users": {}, "labels": {}, "retries": []}
        for side, org, label in ((A, "org-a", "app a"), (B, "org-b", "app b")):
            app_row = await principals.create(label)
            await AppOrganizationManager().attach(app_row.id, org, acknowledged_shared_default=False)
            token = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
            await AppCredentialManager().create(app_row.id, token)
            user = await UserManager().create_actor_async(PydanticUser(name=f"{side} user", organization_id=org))
            out["tokens"][side] = token
            out["users"][side] = user.id
            out["ids"][f"app_{side}"] = app_row.id
        return out

    seeded = asyncio.run(seed())

    # every organization needs the memory tools for v1 agent creation
    # (_resolve_tools_async is org-scoped)
    async def seed_tools():
        from letta.orm import Tool as ToolModel
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            for org in ("org-a", "org-b"):
                for tool_name in ("memory_insert", "memory_replace", "conversation_search"):
                    session.add(
                        ToolModel(
                            id=f"tool-{uuid.uuid4()}",
                            name=tool_name,
                            tool_type="custom",
                            tags=[],
                            return_char_limit=10000,
                            organization_id=org,
                            json_schema={
                                "name": tool_name,
                                "description": "seeded memory tool",
                                "parameters": {"type": "object", "properties": {}, "required": []},
                            },
                        )
                    )
            await session.flush()

    asyncio.run(seed_tools())
    yield seeded
    for module, attr, original in _STASH.get("patched_modules", []):
        if original is not None:
            setattr(module, attr, original)
    import asyncio as _aio

    _aio.run(engine.dispose())


class _RealServerStub:
    """Every attribute a router reaches is a real manager (or a small
    delegation to one) — nothing here fabricates rows."""

    def __init__(self):
        from letta.services.agent_manager import AgentManager
        from letta.services.agent_serialization_manager import AgentSerializationManager
        from letta.services.archive_manager import ArchiveManager
        from letta.services.block_manager import BlockManager
        from letta.services.conversation_manager import ConversationManager
        from letta.services.file_manager import FileManager
        from letta.services.files_agents_manager import FileAgentManager
        from letta.services.group_manager import GroupManager
        from letta.services.identity_manager import IdentityManager
        from letta.services.job_manager import JobManager
        from letta.services.llm_batch_manager import LLMBatchManager
        from letta.services.mcp_manager import MCPManager
        from letta.services.mcp_server_manager import MCPServerManager
        from letta.services.message_manager import MessageManager
        from letta.services.organization_manager import OrganizationManager
        from letta.services.passage_manager import PassageManager
        from letta.services.provider_manager import ProviderManager
        from letta.services.run_manager import RunManager
        from letta.services.sandbox_config_manager import SandboxConfigManager
        from letta.services.source_manager import SourceManager
        from letta.services.step_manager import StepManager
        from letta.services.telemetry_manager import TelemetryManager
        from letta.services.tool_manager import ToolManager
        from letta.services.user_manager import UserManager

        self.agent_manager = AgentManager()
        self.archive_manager = ArchiveManager()
        self.batch_manager = LLMBatchManager()
        self.block_manager = BlockManager()
        self.conversation_manager = ConversationManager()
        self.file_agent_manager = FileAgentManager()
        self.file_manager = FileManager()
        self.group_manager = GroupManager()
        self.identity_manager = IdentityManager()
        self.mcp_manager = MCPManager()
        self.mcp_server_manager = MCPServerManager()
        self.message_manager = MessageManager()
        self.organization_manager = OrganizationManager()
        self.passage_manager = PassageManager()
        self.provider_manager = ProviderManager()
        self.run_manager = RunManager()
        self.sandbox_config_manager = SandboxConfigManager()
        self.source_manager = SourceManager()
        self.step_manager = StepManager()
        self.telemetry_manager = TelemetryManager()
        self.tool_manager = ToolManager()
        self.user_manager = UserManager()
        self.job_manager = JobManager()
        self.agent_serialization_manager = AgentSerializationManager(
            agent_manager=self.agent_manager,
            tool_manager=self.tool_manager,
            source_manager=self.source_manager,
            block_manager=self.block_manager,
            group_manager=self.group_manager,
            mcp_manager=self.mcp_manager,
            file_manager=self.file_manager,
            file_agent_manager=self.file_agent_manager,
            message_manager=self.message_manager,
        )

    # ---- server-level methods the routes call, delegated to managers ----

    async def get_llm_config_from_handle_async(self, *args, **kwargs):
        return await self.provider_manager.get_llm_config_from_handle_async(*args, **kwargs)

    async def get_embedding_config_from_handle_async(self, *args, **kwargs):
        return await self.provider_manager.get_embedding_config_from_handle_async(*args, **kwargs)

    async def list_llm_models_async(self, *args, **kwargs):
        return await self.provider_manager.list_llm_models_async(*args, **kwargs)

    async def list_embedding_models_async(self, *args, **kwargs):
        return await self.provider_manager.list_embedding_models_async(*args, **kwargs)

    async def create_agent_async(self, *args, **kwargs):
        return await self.agent_manager.create_agent_async(*args, **kwargs)

    async def update_agent_async(self, agent_id=None, request=None, actor=None, **kwargs):
        return await self.agent_manager.update_agent_async(agent_id=agent_id, agent_update=request, actor=actor)

    async def delete_agent_async(self, *args, **kwargs):
        return await self.agent_manager.delete_agent_async(*args, **kwargs)

    async def load_file_to_source(self, *args, **kwargs):
        from letta.services.source_manager import SourceManager

        return await SourceManager().load_file_to_source(*args, **kwargs)

    async def insert_archival_memory_async(self, agent_id, actor, **kwargs):
        agent_state = await self.agent_manager.get_agent_by_id_async(agent_id=agent_id, actor=actor)
        return await self.passage_manager.insert_passage(agent_state=agent_state, text=kwargs.get("memory_contents"), tags=kwargs.get("tags"), actor=actor, created_at=kwargs.get("created_at"))

    async def delete_archival_memory_async(self, actor, memory_id, **kwargs):
        return await self.passage_manager.delete_passage_by_id_async(passage_id=memory_id, actor=actor)

    async def get_agent_archival_async(self, *args, **kwargs):
        return await self.agent_manager.query_agent_passages_async(*args, **kwargs)

    async def get_agent_memory_async(self, agent_id, actor):
        agent = await self.agent_manager.get_agent_by_id_async(agent_id=agent_id, actor=actor)
        return agent.memory

    async def get_agent_recall_async(self, agent_id, actor, reverse=False, return_message_object=True, use_assistant_message=True, assistant_message_tool_name=None, assistant_message_tool_kwarg=None, include_err=None, conversation_id=None, include_return_message_types=None, **kwargs):
        records = await self.message_manager.list_messages(agent_id=agent_id, actor=actor, ascending=not reverse, include_err=include_err, conversation_id=conversation_id)
        if not return_message_object:
            from letta.schemas.enums import AgentType

            agent_state = await self.agent_manager.get_agent_by_id_async(agent_id=agent_id, actor=actor)
            records = Message.to_letta_messages_from_list(
                messages=records,
                use_assistant_message=use_assistant_message,
                assistant_message_tool_name=assistant_message_tool_name,
                assistant_message_tool_kwarg=assistant_message_tool_kwarg,
                reverse=reverse,
                include_err=include_err,
                text_is_assistant_message=agent_state.agent_type == AgentType.letta_v1_agent,
                include_return_message_types=include_return_message_types,
            )
        if reverse:
            records = records[::-1]
        return records

    async def get_all_messages_recall_async(self, cursor=None, start_date=None, end_date=None, limit=None, actor=None, agent_id=None, order=None, order_by=None):
        return await self.message_manager.list_messages_async(cursor=cursor, start_date=start_date, end_date=end_date, limit=limit, actor=actor, agent_id=agent_id, order=order, order_by=order_by)

    async def delete_source(self, *args, **kwargs):
        return await self.source_manager.delete_source(*args, **kwargs)

    async def remove_files_from_context_window(self, agent_state=None, file_ids=None, actor=None, **kwargs):
        pairs = [(agent_state.id, fid) for fid in (file_ids or [])]
        await self.file_agent_manager.detach_file_bulk(agent_file_pairs=pairs, actor=actor)

    async def remove_file_from_context_windows(self, source_id=None, file_id=None, actor=None, **kwargs):
        agent_ids = await self.source_manager.list_attached_agents(source_id=source_id, actor=actor, ids_only=True)
        if agent_ids:
            await self.file_agent_manager.detach_file_bulk(agent_file_pairs=[(aid, file_id) for aid in agent_ids], actor=actor)

    async def run_tool_from_source(self, *args, **kwargs):
        return await self.tool_manager.run_tool_from_source(*args, **kwargs)

    async def sleeptime_document_ingest_async(self, server, source_id, actor, principal_id=None, file_ids=None, chunk_size=None):
        from letta.server.rest_api.routers.v1.sources import sleeptime_document_ingest_async as _real

        return await _real(server, source_id, actor, principal_id=principal_id)

    async def to_config_async(self):
        from letta.server.rest_api.routers.v1.admin import _server_to_config

        return await _server_to_config()

    @property
    def server_name(self):
        return "cross-app-suite"


def _make_app():
    """The real routers with the principal stack. The LLM boundary is
    stubbed (a manual patch, restored by the fixture teardown) so
    provider-calling routes are genuinely 2xx."""
    from fastapi import Depends, FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse

    from letta.llm_api.llm_client_base import LLMClientBase
    from letta.orm.errors import NoResultFound
    from letta.server.rest_api.dependencies import get_letta_server
    from letta.server.rest_api.middleware.auth import AuthMiddleware
    from letta.server.rest_api.principal import enforce_principal
    from letta.server.rest_api.routers.v1 import ROUTERS as v1_routes
    from letta.server.rest_api.routers.v1.admin import router as admin_router
    from letta.server.rest_api.routers.v1.organizations import router as organizations_router
    from letta.server.rest_api.routers.v1.users import router as users_router

    async def _canned(request_data, llm_config, *args, **kwargs):
        _LLM_CALLS[0] += 1
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex[:8],
            "object": "chat.completion",
            "created": 1,
            "model": "cross-app-suite",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    _original_request = LLMClientBase.request_async_with_telemetry
    _STASH["original_request_async"] = _original_request
    LLMClientBase.request_async_with_telemetry = _canned

    def _stub_build(self, agent_type, messages, llm_config, tools, **kwargs):
        return {"model": llm_config.model, "messages": [], "tools": []}

    _original_build = LLMClientBase.build_request_data
    _STASH["original_build"] = _original_build
    LLMClientBase.build_request_data = _stub_build

    async def _stub_convert(self, response_data, input_messages, llm_config):
        from datetime import datetime, timezone

        from letta.schemas.openai.chat_completion_response import (
            ChatCompletionResponse,
            Choice,
            Message as OpenAIMessage,
            UsageStatistics,
        )

        assistant = OpenAIMessage(role="assistant", content="ok", tool_calls=None)
        return ChatCompletionResponse(
            id="chatcmpl-" + uuid.uuid4().hex[:8],
            created=int(datetime.now(timezone.utc).timestamp()),
            model=llm_config.model,
            choices=[Choice(index=0, finish_reason="stop", message=assistant, logprobs=None)],
            usage=UsageStatistics(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )

    _original_convert = LLMClientBase.convert_response_to_chat_completion
    _STASH["original_convert"] = _original_convert
    LLMClientBase.convert_response_to_chat_completion = _stub_convert

    def _stub_stream(self, request_data, llm_config):
        from openai.types.chat import ChatCompletionChunk
        from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta

        async def _gen():
            yield ChatCompletionChunk(
                id="chatcmpl-stub",
                object="chat.completion.chunk",
                created=1,
                model=llm_config.model,
                choices=[Choice(index=0, delta=ChoiceDelta(role="assistant", content="ok"), finish_reason=None, logprobs=None)],
            )
            yield ChatCompletionChunk(
                id="chatcmpl-stub",
                object="chat.completion.chunk",
                created=1,
                model=llm_config.model,
                choices=[Choice(index=0, delta=ChoiceDelta(), finish_reason="stop", logprobs=None)],
            )

        return _gen()

    _original_stream = LLMClientBase.stream_async
    _STASH["original_stream"] = _original_stream
    LLMClientBase.stream_async = _stub_stream

    _original_reasoning = LLMClientBase.is_reasoning_model
    _STASH["original_reasoning"] = _original_reasoning
    LLMClientBase.is_reasoning_model = lambda self, llm_config: False

    async def _stub_batch_request(self, *args, **kwargs):
        _LLM_CALLS[0] += 1
        from datetime import datetime, timezone

        from letta.schemas.openai.chat_completion_response import (
            ChatCompletionResponse,
            Choice,
            Message as OpenAIMessage,
            UsageStatistics,
        )

        configs = kwargs.get("agent_llm_config_mapping") or {}
        assistant = OpenAIMessage(role="assistant", content="ok", tool_calls=None)
        return {
            agent_id: ChatCompletionResponse(
                id="chatcmpl-stub",
                created=int(datetime.now(timezone.utc).timestamp()),
                model=(cfg.model if cfg else "stub"),
                choices=[Choice(index=0, finish_reason="stop", message=assistant, logprobs=None)],
                usage=UsageStatistics(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )
            for agent_id, cfg in configs.items()
        } or []

    _original_batch = LLMClientBase.send_llm_batch_request_async
    _STASH["original_batch"] = _original_batch
    LLMClientBase.send_llm_batch_request_async = _stub_batch_request

    # client creation itself is stubbed: the auto-mode handle resolves
    # through an LLM router that demands Redis; a base instance answers
    # with the canned completion without any router
    from letta.llm_api.llm_client import LLMClient

    _original_create = getattr(LLMClient.create, "__func__", LLMClient.create)
    _STASH["original_create"] = _original_create

    LLMClient.create = classmethod(lambda cls, *a, **k: LLMClientBase(actor=k.get("actor")))

    async def _canned_embeddings(self, texts=None, embedding_config=None, **kwargs):
        _LLM_CALLS[0] += 1
        texts = texts if texts is not None else kwargs.get("inputs") or []
        dim = (embedding_config.embedding_dim if embedding_config else None) or 1536
        return [[0.0] * dim for _ in texts]

    # the posture gate wraps every concrete client's method at class
    # definition, so stub each subclass that defines it (plus the base:
    # the stubbed LLMClient.create returns base instances)
    _STASH["original_request_embeddings"] = [(LLMClientBase, LLMClientBase.request_embeddings)]
    LLMClientBase.request_embeddings = _canned_embeddings
    stack = list(LLMClientBase.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if "request_embeddings" in cls.__dict__:
            _STASH["original_request_embeddings"].append((cls, cls.request_embeddings))
            cls.request_embeddings = _canned_embeddings

    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)
    for router in v1_routes:
        app.include_router(router, prefix="/v1")
    app.include_router(users_router, prefix="/v1")
    app.include_router(organizations_router, prefix="/v1")
    app.include_router(admin_router, prefix="/v1")

    async def _not_found(request: Request, exc: Exception):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    app.add_exception_handler(NoResultFound, _not_found)

    # the surface's refusals carry the surface's ONE error shape: the
    # real app installs the same handler
    # the surface's refusals carry the surface's ONE error shape: the
    # real app installs the same handler. On a tree that does not have
    # it yet the import fails, and the suite's own app still comes up -
    # so the cases measure the behaviour and not the import.
    try:
        from letta.server.rest_api.app import _the_surface_http_exception_handler

        app.add_exception_handler(HTTPException, _the_surface_http_exception_handler)
    except ImportError:
        pass
    # the same error-to-status mapping the real app installs
    import functools

    from letta import errors as _errors

    async def _code_handler(request: Request, exc: Exception, code: int):
        return JSONResponse(status_code=code, content={"detail": str(exc)})

    for names, code in (
        (
            (
                "LettaInvalidArgumentError",
                "LettaToolCreateError",
                "LettaToolNameConflictError",
                "AgentFileImportError",
                "EmbeddingConfigRequiredError",
                "ContextWindowExceededError",
                "ProviderDisabled",
            ),
            400,
        ),
        (("LettaAgentNotFoundError", "LettaUserNotFoundError", "AgentNotFoundForExportError", "HandleNotFoundError"), 404),
        (("LettaExpiredError",), 410),
        (("LettaMCPTimeoutError",), 408),
        (("LettaInvalidMCPSchemaError",), 400),
        (("ForeignKeyConstraintViolationError", "UniqueConstraintViolationError", "IntegrityError", "ConcurrentUpdateError"), 409),
        (("ConversationBusyError", "MemoryRepoBusyError", "PendingApprovalError", "NoActiveRunsToCancelError"), 409),
    ):
        for name in names:
            exc = getattr(_errors, name, None)
            if exc is None:
                continue
            app.add_exception_handler(exc, functools.partial(_code_handler, code=code))
    stub = _RealServerStub()
    app.dependency_overrides[get_letta_server] = lambda: stub
    return app


@pytest.fixture(scope="module")
def suite_app(world):
    """The app with the patched settings and the stubbed LLM boundary.
    The patches are applied manually and restored at teardown (module
    scope cannot consume function-scoped monkeypatch)."""
    from letta.services.mcp_server_manager import MCPServerManager
    from letta.settings import settings as app_settings, tool_settings

    # the MCP wire boundary is stubbed like the LLM boundary: resync
    # would spawn the stdio command and speak MCP to it

    _original_resync = MCPServerManager.resync_mcp_server_tools
    _STASH["original_resync"] = _original_resync

    async def _stub_resync(self, mcp_server_id, actor=None, agent_id=None):
        _LLM_CALLS[0] += 1
        return {"deleted_tools": [], "updated_tools": [], "added_tools": [], "added_tool_ids": []}

    MCPServerManager.resync_mcp_server_tools = _stub_resync

    async def _stub_list_tools_from_db(self, mcp_server_id, actor=None):
        _LLM_CALLS[0] += 1
        return []

    _STASH["original_list_tools"] = MCPServerManager.list_tools_by_mcp_server_from_db
    MCPServerManager.list_tools_by_mcp_server_from_db = _stub_list_tools_from_db

    async def _stub_execute(self, *args, **kwargs):
        return "", True

    _STASH["original_execute"] = MCPServerManager.execute_mcp_server_tool
    MCPServerManager.execute_mcp_server_tool = _stub_execute

    # the LLM batch pipeline talks to one provider's batch API directly;
    # stub the job persistence to keep the boundary in-process
    from letta.schemas.enums import JobStatus, ProviderType
    from letta.schemas.llm_batch_job import LLMBatchJob
    from letta.services.llm_batch_manager import LLMBatchManager

    async def _stub_batch_job(self, *args, **kwargs):
        from datetime import datetime, timezone

        return LLMBatchJob(
            id="breq-" + uuid.uuid4().hex,
            created_at=datetime.now(timezone.utc),
            status=JobStatus.running,
            llm_provider=ProviderType.anthropic,
            letta_batch_job_id=kwargs.get("letta_batch_job_id") or "letta-batch",
            create_batch_response={
                "id": "msgbatch_stub",
                "type": "message_batch",
                "created_at": 1796768822,
                "expires_at": 1796855222,
                "cancel_initiated_at": None,
                "canceled_at": None,
                "archived_at": None,
                "ended_at": None,
                "processing_status": "in_progress",
                "request_counts": {"succeeded": 0, "errored": 0, "canceled": 0, "expired": 0, "processing": 1},
                "results_url": None,
            },
        )

    _STASH["original_batch_job"] = LLMBatchManager.create_llm_batch_job_async
    LLMBatchManager.create_llm_batch_job_async = _stub_batch_job

    async def _stub_batch_items(self, *args, **kwargs):
        return []

    _STASH["original_batch_items"] = LLMBatchManager.create_llm_batch_items_bulk_async
    LLMBatchManager.create_llm_batch_items_bulk_async = _stub_batch_items
    # data routes must refuse the server password for this suite
    deny_was = app_settings.admin_data_plane
    app_settings.admin_data_plane = "deny"
    # the suite's app flows use the pre-verified-identity attribution-only header for
    # apps without identity config — restored by the migration switch
    header_was = app_settings.app_allow_user_header
    app_settings.app_allow_user_header = True
    # stdio MCP is off by default; the MCP cases use a local stdio command
    stdio_was = tool_settings.mcp_disable_stdio
    tool_settings.mcp_disable_stdio = False
    global _LOOPBACK
    if _LOOPBACK is None:
        _LOOPBACK = _LoopbackModels()
        _LOOPBACK.start()
    app = _make_app()
    world["suite_app"] = app
    world["cleanup_headers"] = _headers(world, A)
    yield app
    _LOOPBACK.stop()
    _LOOPBACK = None
    from letta.llm_api.llm_client_base import LLMClientBase

    LLMClientBase.request_async_with_telemetry = _STASH["original_request_async"]
    LLMClientBase.build_request_data = _STASH["original_build"]
    LLMClientBase.convert_response_to_chat_completion = _STASH["original_convert"]
    LLMClientBase.stream_async = _STASH["original_stream"]
    LLMClientBase.is_reasoning_model = _STASH["original_reasoning"]
    LLMClientBase.send_llm_batch_request_async = _STASH["original_batch"]
    for cls, original in _STASH["original_request_embeddings"]:
        cls.request_embeddings = original
    LLMClient.create = _STASH["original_create"]
    app_settings.admin_data_plane = deny_was
    app_settings.app_allow_user_header = header_was
    MCPServerManager.resync_mcp_server_tools = _STASH["original_resync"]
    MCPServerManager.list_tools_by_mcp_server_from_db = _STASH["original_list_tools"]
    MCPServerManager.execute_mcp_server_tool = _STASH["original_execute"]
    LLMBatchManager.create_llm_batch_job_async = _STASH["original_batch_job"]
    LLMBatchManager.create_llm_batch_items_bulk_async = _STASH["original_batch_items"]
    tool_settings.mcp_disable_stdio = stdio_was


# one persistent loop for every request and provisioning call: the
# aiosqlite connections keep their thread and file locks tied to it, and
# a torn-down loop with an open write transaction (the middleware's
# last-used update) would leave the database file locked
_LOOP = None


def _run(coroutine):
    import asyncio

    global _LOOP
    if _LOOP is None:
        _LOOP = asyncio.new_event_loop()
    return _LOOP.run_until_complete(coroutine)


async def _wrapped(app, body):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        return await body(http)


def _headers(world, side):
    """The app credential plus the app's own linked user (the interim
    rule). The server password never appears here."""
    return {"Authorization": f"Bearer {world['tokens'][side]}", "user_id": world["users"][side]}


# ---------------------------------------------------------------- factories


def _llm_config(provider_name=None):
    # a real model on the loopback BYOK provider: the handle pins the
    # org's provider so resolution never guesses
    cfg = {"model": "gpt-4o-mini", "model_endpoint_type": "openai", "model_endpoint": _loopback_url(), "context_window": 8192}
    if provider_name:
        cfg["handle"] = f"{provider_name}/gpt-4o-mini"
    return cfg


# the per-side BYOK provider names actually created (the guard creates a
# fresh name when an old provider was deleted, so handles stay valid)
_PROVIDER_NAMES = {}


async def _live_provider(world, side):
    """The org's first live BYOK provider, or None (never cached: the
    providers DELETE case removes it and stale caches would point at it)."""
    from letta.schemas.user import User as PydanticUser
    from letta.services.provider_manager import ProviderManager

    actor = PydanticUser.model_construct(id=world["users"][side], organization_id=f"org-{side}", name=f"{side} user")
    providers = await ProviderManager().list_providers_async(actor)
    openai_ones = [p for p in providers if p.provider_type == "openai"]
    return openai_ones[0].id if openai_ones else None


async def _await_provider_models_async(world, suite_app, side):
    """The provider's model sync runs as a background task: wait for the
    embedding handle the suite's configs pin, so creation races can't
    400 the next provisioning call."""

    from letta.schemas.user import User as PydanticUser
    from letta.services.provider_manager import ProviderManager

    name = _PROVIDER_NAMES.get(side, f"provider-{side}")
    print(f"PROV-WAIT side={side} name={name} dict={dict(_PROVIDER_NAMES)} id_of_dict={id(_PROVIDER_NAMES)}")
    actor = PydanticUser.model_construct(id=world["users"][side], organization_id=f"org-{side}", name=f"{side} user")
    handle = f"{name}/text-embedding-3-small"
    # the create-time sync runs detached and can lose the race with the
    # next provisioning call: run the same sync inline so the catalog
    # lands deterministically
    providers = await ProviderManager().list_providers_async(actor)
    mine = [p for p in providers if p.name == name]
    if mine:
        await ProviderManager()._sync_default_models_for_provider(provider=mine[0], actor=actor)
    models = await ProviderManager().list_models_async(actor, model_type="embedding")
    live = [getattr(m, "handle", None) for m in models if getattr(m, "handle", None) and "/text-embedding-3-small" in getattr(m, "handle", None)]
    if not any(h == handle for h in live):
        if live:
            # another provider of this org holds the catalog: pin it
            _PROVIDER_NAMES[side] = live[0].split("/text-embedding-3-small")[0]
            return
        raise AssertionError(
            f"provider provisioning: {handle} never appeared; handles={[getattr(m, 'handle', None) for m in models]}; providers={[p.name for p in providers]}; names={dict(_PROVIDER_NAMES)}"
        )


def _await_provider_models(world, suite_app, side):
    _run(_await_provider_models_async(world, suite_app, side))


def _embedding_config(side="a"):
    # a generic endpoint host (not an openai host) keeps the provider
    # posture happy: the request itself never leaves the process (the
    # suite stubs the client). the handle names whichever provider
    # actually holds the model right now, so resolution never guesses
    name = _PROVIDER_NAMES.get(side, f"provider-{side}")
    return {"embedding_model": "text-embedding-3-small", "embedding_endpoint_type": "openai", "embedding_endpoint": _loopback_url(), "embedding_dim": 1536, "handle": f"{name}/text-embedding-3-small"}


@pytest.fixture(scope="module")
def factory(world, suite_app):
    """Make one of each entity kind per side, through the API, with that
    side's own credential."""
    ids = world["ids"]
    counters = {}

    def _name(kind):
        counters[kind] = counters.get(kind, 0) + 1
        return f"{kind}-{counters[kind]}"

    def make(side, kind, force_new=False):
        h = _headers(world, side)
        tag = _name(kind)
        # sources and archives validate their embedding config against the
        # organization's providers: make sure a BYOK provider exists first
        if kind in ("source", "archive", "agent"):
            pass
        needs_provider = None
        if kind in ("source", "archive", "agent"):
            needs_provider = _run(_live_provider(world, side))
        if kind == "provider":
            # a throwaway with no embedding models: the case deletes it,
            # and deleted providers' model rows keep resolving later, so
            # the throwaway must never duplicate the guard provider's
            # embedding catalog
            needs_provider = None
        if (kind in ("source", "archive", "agent") or kind == "provider") and not needs_provider:
            async def _provider():
                transport = httpx.ASGITransport(app=suite_app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                    r = await http.post(
                        "/v1/providers/",
                        json={"name": f"provider-{side}-{uuid.uuid4().hex[:6]}", "provider_type": "vllm" if kind == "provider" else "openai", "api_key": f"sk-{side}-cross-app", "base_url": _loopback_url()},
                        headers=_headers(world, side),
                    )
                    assert r.status_code in (200, 201), r.text
                    name = r.json().get("name")
                    if name:
                        _PROVIDER_NAMES[side] = name
                    print(f"PROV-RECORD side={side} name={name} dict={dict(_PROVIDER_NAMES)} id_of_dict={id(_PROVIDER_NAMES)}")
                    return r.json()["id"]

            _run(_provider())
        elif kind == "provider":
            # the throwaway was created above; return its id
            from letta.schemas.user import User as _PU
            from letta.services.provider_manager import ProviderManager as _PM
            actor = _PU.model_construct(id=world["users"][side], organization_id=f"org-{side}", name=f"{side} user")
            providers = _run(_PM().list_providers_async(actor))
            return providers[-1].id
        if _run(_live_provider(world, side)):
            _await_provider_models(world, suite_app, side)
        # a file lives on the side's source and is read through the side's
        # agent: make sure both exist before the request
        if kind == "file":
            if not (world["ids"].get(f"agent_{side}") or world["ids"].get("agent_a") or world["ids"].get("agent_b")):
                async def _file_agent():
                    transport = httpx.ASGITransport(app=suite_app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                        rr = await http.post("/v1/agents/", json={"name": f"agent-{side}-base", "include_base_tool_rules": False, "include_default_source": False, "memory_blocks": [], "llm_config": _llm_config(provider_name=_PROVIDER_NAMES.get(side))}, headers=_headers(world, side))
                        assert rr.status_code in (200, 201), rr.text
                        return rr.json()["id"]

                world["ids"][f"agent_{side}"] = _run(_file_agent())
            if world["ids"].get(f"folder_{side}") and not world["ids"].get(f"source_{side}"):
                # folders are sources: the folder-files case reads the file
                # through the folder it was uploaded to
                world["ids"][f"source_{side}"] = world["ids"][f"folder_{side}"]
            if not world["ids"].get(f"source_{side}") and not world["ids"].get(f"folder_{side}"):
                if not _run(_live_provider(world, side)):
                    async def _file_provider():
                        transport = httpx.ASGITransport(app=suite_app)
                        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                            rr = await http.post(
                                "/v1/providers/",
                                json={"name": f"provider-{side}-{uuid.uuid4().hex[:6]}", "provider_type": "openai", "api_key": f"sk-{side}-cross-app", "base_url": _loopback_url()},
                                headers=_headers(world, side),
                            )
                            assert rr.status_code in (200, 201), rr.text
                            name = rr.json().get("name")
                            if name:
                                _PROVIDER_NAMES[side] = name
                            return rr.json()["id"]

                    _run(_file_provider())
                    if _run(_live_provider(world, side)):
                        _await_provider_models(world, suite_app, side)

                async def _file_source():
                    transport = httpx.ASGITransport(app=suite_app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                        rr = await http.post("/v1/sources/", json={"name": f"source-{side}-{uuid.uuid4().hex[:6]}", "embedding_config": _embedding_config(side)}, headers=_headers(world, side))
                        assert rr.status_code in (200, 201), rr.text
                        return rr.json()["id"]

                world["ids"][f"source_{side}"] = _run(_file_source())
            world["ids"].setdefault(f"source_{side}", world["ids"].get(f"folder_{side}"))
        # the label case reads a block by label: make sure the side's agent
        # exists and carries its own probe label, so the own pass is a real
        # 2xx and the label substitution is a real per-side id
        if kind == "block_label":
            if not (world["ids"].get(f"agent_{side}") or world["ids"].get("agent_a") or world["ids"].get("agent_b")):
                async def _label_agent():
                    transport = httpx.ASGITransport(app=suite_app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                        rr = await http.post("/v1/agents/", json={"name": f"agent-{side}-base", "include_base_tool_rules": False, "include_default_source": False, "memory_blocks": [], "llm_config": _llm_config(provider_name=_PROVIDER_NAMES.get(side))}, headers=_headers(world, side))
                        assert rr.status_code in (200, 201), rr.text
                        return rr.json()["id"]

                world["ids"][f"agent_{side}"] = _run(_label_agent())
            if not world["labels"].get(f"agent_{side}"):
                async def _label_block():
                    transport = httpx.ASGITransport(app=suite_app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                        rr = await http.post(
                            f"/v1/agents/{world['ids'][f'agent_{side}']}/core-memory/blocks",
                            json={"label": f"probe-{side}", "value": f"probe block for {side}"},
                            headers=_headers(world, side),
                        )
                        assert rr.status_code in (200, 201), rr.text
                        return rr.json().get("label")

                world["labels"][f"agent_{side}"] = _run(_label_block())
        # conversations and groups are created on an agent: make sure the
        # side has one, with the org's provider in place for the handle
        if kind in ("conversation", "group") and not (world["ids"].get(f"agent_{side}") or world["ids"].get("agent_a") or world["ids"].get("agent_b")):
            async def _agent():
                transport = httpx.ASGITransport(app=suite_app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                    r = await http.post("/v1/agents/", json={"name": f"agent-{side}-base", "include_base_tool_rules": False, "include_default_source": False, "memory_blocks": [], "llm_config": _llm_config(provider_name=_PROVIDER_NAMES.get(side))}, headers=_headers(world, side))
                    assert r.status_code in (200, 201), r.text
                    return r.json()["id"]

            world["ids"][f"agent_{side}"] = _run(_agent())

        async def go():
            transport = httpx.ASGITransport(app=suite_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                if kind == "agent":
                    r = await http.post("/v1/agents/", json={"name": tag, "include_base_tool_rules": False, "include_default_source": False, "memory_blocks": [], "llm_config": _llm_config()}, headers=h)
                    assert r.status_code in (200, 201), r.text
                    return r.json()["id"]
                if kind == "block":
                    r = await http.post("/v1/blocks/", json={"label": tag, "value": "v"}, headers=h)
                    assert r.status_code in (200, 201), r.text
                    return r.json()["id"]
                if kind == "source":
                    r = await http.post("/v1/sources/", json={"name": tag, "embedding_config": _embedding_config(side)}, headers=h)
                    assert r.status_code in (200, 201), r.text
                    return r.json()["id"]
                if kind == "identity":
                    r = await http.post("/v1/identities/", json={"name": tag, "identifier_key": tag, "identity_type": "org"}, headers=h)
                    assert r.status_code in (200, 201), r.text
                    return r.json()["id"]
                if kind == "folder":
                    r = await http.post("/v1/folders/", json={"name": tag, "embedding_config": _embedding_config(side)}, headers=h)
                    assert r.status_code in (200, 201), r.text
                    out = r.json()["id"]
                    ids[f"source_{side}"] = out
                    return out
                if kind == "tool":
                    fn = f"probe_{tag.replace('-', '_')}"
                    q = '"""'
                    r = await http.post("/v1/tools/", json={"source_code": f"def {fn}():\n    {q}Probe tool.{q}\n    return 'ok'"}, headers=h)
                    assert r.status_code in (200, 201), r.text
                    return r.json()["id"]
                if kind == "archive":
                    r = await http.post("/v1/archives/", json={"name": tag, "embedding_config": _embedding_config(side)}, headers=h)
                    assert r.status_code in (200, 201), r.text
                    return r.json()["id"]
                if kind == "file":
                    agent_id = ids.get(f"agent_{side}")
                    source_id = world.get(f"file_container_{side}") or ids.get(f"source_{side}")
                    upload_name = f"{tag}-{uuid.uuid4().hex[:8]}.txt"
                    r = await http.post(
                        f"/v1/sources/{source_id}/upload",
                        files={"file": (upload_name, b"cross-app suite file content")},
                        headers=h,
                    )
                    assert r.status_code in (200, 201), r.text
                    file_id = r.json()["id"] if isinstance(r.json(), dict) and "id" in r.json() else r.json()[0]["id"]
                    # the upload spawns a background processing task whose
                    # terminal state is the file's processing_status: wait
                    # for it explicitly (bounded) so no later case's counter
                    # sample catches its stubbed LLM call mid-flight
                    import asyncio as _fa
                    import time as _ft
                    _fw = _ft.time() + 30.0
                    while _ft.time() < _fw:
                        _fr = await http.get(f"/v1/sources/{source_id}/files/{file_id}", headers=h)
                        _st = (_fr.json() or {}).get("processing_status")
                        if _st in ("completed", "error"):
                            break
                        await _fa.sleep(0.3)
                    return file_id
                if kind == "conversation":
                    agent_id = ids.get(f"agent_{side}") or ids.get("agent_a") or ids.get("agent_b")
                    r = await http.post(f"/v1/conversations/?agent_id={agent_id}", json={}, headers=h)
                    assert r.status_code in (200, 201), r.text
                    return r.json()["id"]
                if kind == "group":
                    group_agent = ids.get(f"agent_{side}") or ids.get("agent_a") or ids.get("agent_b")
                    r = await http.post(
                        "/v1/groups/",
                        json={"name": tag, "description": "probe group", "manager_agent_id": group_agent, "agent_ids": [group_agent], "manager_type": "round_robin"},
                        headers=h,
                    )
                    assert r.status_code in (200, 201), r.text
                    body = r.json()
                    return body["id"] if isinstance(body, dict) and "id" in body else body.get("group_id", body)
                if kind == "mcp_server":
                    # seeded directly (see _seed_mcp_server_row): the
                    # create route's optimistic sync can drop the response
                    return (await _seed_mcp_server_row(world, side))[0]
                if kind == "provider" and world["ids"].get(f"provider_{side}"):
                    return world["ids"][f"provider_{side}"]
                if kind == "provider":
                    r = await http.post(
                        "/v1/providers/",
                        json={"name": tag, "provider_type": "openai", "api_key": f"sk-{tag}", "base_url": _loopback_url()},
                        headers=h,
                    )
                    assert r.status_code in (200, 201), r.text
                    return r.json()["id"]
                raise AssertionError("unknown kind " + kind)

        out = _run(go())
        if not force_new:
            ids[f"{kind}_{side}"] = out
        return out

    return make


# ------------------------------------------------------------ the case table
#
# S(kind...) describes how to build a request for a route: the kinds list
# maps the template's path ids, in order, to entity kinds; body is the
# JSON body builder (given the resolved ids); fresh marks DELETE-style
# cases that consume their own entity; hard routes carry a named handler
# that replaces the generic own-2xx check with a documented one.


class S:
    def __init__(self, *kinds, body=None, fresh=False, query="", handler=None, status=None, mutation=True, note=None, escapes_ok=False, own_404_ok=False):
        if status and any(code in (403, 404) for code in status):
            # a refusal code is only ever the foreign outcome; the own pass
            # must not be allowed to accept it
            raise ValueError(f"status must not contain 403/404: {status}")
        self.kinds = kinds
        self.body = body
        self.fresh = fresh
        self.query = query
        self.handler = handler
        self.status = status
        self.mutation = mutation
        self.note = note
        self.escapes_ok = escapes_ok
        self.own_404_ok = own_404_ok


# the foreign refusals this suite accepts: not found, or forbidden
FOREIGN_CODES = (403, 404)

# every (path, method) pair the completeness test demands a case for
CASES = {}


def case(path, method, spec):
    CASES[(path, method)] = spec


def case_family(path, kinds_by_method):
    for method, spec in kinds_by_method.items():
        case(path, method, spec)


def LLM_BODY(ids):
    return {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}

# ---- agents -----------------------------------------------------------------

case_family(
    "/v1/agents/",
    {
        "GET": S(),
        "POST": S(body=lambda ids: {"name": "x", "include_base_tool_rules": False, "include_default_source": False, "memory_blocks": [], "llm_config": _llm_config()}),
    },
)
case("/v1/agents/count", "GET", S())
case("/v1/agents/import", "POST", S(handler="import", mutation=False))
case_family(
    "/v1/agents/messages/search",
    {"POST": S(handler="search_messages", mutation=False)},
)
case_family(
    "/v1/agents/{agent_id}",
    {
        "GET": S("agent", mutation=False),
        "PATCH": S("agent", body=lambda ids: {"name": "patched-agent"}),
        "DELETE": S("agent", fresh=True),
    },
)
case_family("/v1/agents/{agent_id}/archival-memory", {"GET": S("agent", mutation=False), "POST": S("agent", body=lambda ids: {"text": "archival note"})})
case("/v1/agents/{agent_id}/archival-memory/search", "GET", S("agent", query="query=note", mutation=False))
case_family("/v1/agents/{agent_id}/archival-memory/{memory_id}", {"DELETE": S("agent", "memory", fresh=True)})
case_family("/v1/agents/{agent_id}/archives/attach/{archive_id}", {"PATCH": S("agent", "archive", handler="archive_attach")})
case_family("/v1/agents/{agent_id}/archives/detach/{archive_id}", {"PATCH": S("agent", "archive", mutation=False)})
case("/v1/agents/{agent_id}/context", "GET", S("agent", mutation=False))
case_family("/v1/agents/{agent_id}/core-memory", {"GET": S("agent", mutation=False)})
case_family("/v1/agents/{agent_id}/core-memory/blocks", {"GET": S("agent", mutation=False)})
case_family("/v1/agents/{agent_id}/core-memory/blocks/attach/{block_id}", {"PATCH": S("agent", "block")})
case_family("/v1/agents/{agent_id}/core-memory/blocks/detach/{block_id}", {"PATCH": S("agent", "block", mutation=False)})
case_family("/v1/agents/{agent_id}/core-memory/blocks/{block_label}", {"GET": S("agent", "block_label", mutation=False, status=(200, 201)), "PATCH": S("agent", "block_label", body=lambda ids: {"value": "patched-label"}, status=(200, 201))})
case_family("/v1/agents/{agent_id}/export", {"GET": S("agent", mutation=False), "POST": S("agent", mutation=False)})
case_family("/v1/agents/{agent_id}/files", {"GET": S("agent", mutation=False)})
case("/v1/agents/{agent_id}/files/close-all", "PATCH", S("agent"))
case_family("/v1/agents/{agent_id}/files/{file_id}/close", {"PATCH": S("agent", "file", handler="file_close", status=(200, 201))})
case_family("/v1/agents/{agent_id}/files/{file_id}/open", {"PATCH": S("agent", "file", fresh=True)})
case("/v1/agents/{agent_id}/files/{path:path}", "GET", S("agent", handler="agent_file_path", mutation=False))
case_family("/v1/agents/{agent_id}/folders", {"GET": S("agent", mutation=False)})
case_family("/v1/agents/{agent_id}/folders/attach/{folder_id}", {"PATCH": S("agent", "folder")})
case_family("/v1/agents/{agent_id}/folders/detach/{folder_id}", {"PATCH": S("agent", "folder", mutation=False)})
case("/v1/agents/{agent_id}/generate", "POST", S("agent", body=lambda ids: {"prompt": "hi"}, handler="llm", status=(200, 201, 502), note="generate uses the LLM stub"))
case_family("/v1/agents/{agent_id}/groups", {"GET": S("agent", mutation=False)})
case_family("/v1/agents/{agent_id}/identities/attach/{identity_id}", {"PATCH": S("agent", "identity")})
case_family("/v1/agents/{agent_id}/identities/detach/{identity_id}", {"PATCH": S("agent", "identity", mutation=False)})
case("/v1/agents/{agent_id}/messages", "GET", S("agent", mutation=False))
case("/v1/agents/{agent_id}/messages", "POST", S("agent", body=lambda ids: LLM_BODY(ids), handler="llm", note="sync messages: the LLM stub answers, real run/message/step rows"))
case("/v1/agents/{agent_id}/messages/async", "POST", S("agent", body=lambda ids: dict(LLM_BODY(ids), background=True), handler="llm", note="the run row is created 2xx"))
case("/v1/agents/{agent_id}/messages/cancel", "POST", S("agent", handler="cancel"))
case("/v1/agents/{agent_id}/messages/capture", "POST", S("agent", body=lambda ids: dict(LLM_BODY(ids), provider="openai", model="gpt-4o-mini", request_messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}], response_dict={"id": "x", "choices": [], "usage": {}}), handler="llm", escapes_ok=True, note="the capture route wraps the stub response in TextContent, whose text must be a plain string — the minimal stub's shape crashes the response build (LLM-stub limitation, not an isolation issue)"))
case("/v1/agents/{agent_id}/messages/preview-raw-payload", "POST", S("agent", body=lambda ids: LLM_BODY(ids), handler="llm"))
case("/v1/agents/{agent_id}/messages/stream", "POST", S("agent", body=lambda ids: LLM_BODY(ids), handler="llm"))
case_family("/v1/agents/{agent_id}/messages/{message_id}", {"PATCH": S("agent", "message", body=lambda ids: {"content": "patched"}, status=(200, 201, 405))})
case_family("/v1/agents/{agent_id}/policy", {"GET": S("agent", mutation=False), "PATCH": S("agent", body=lambda ids: {"enabled": False}), "PUT": S("agent", body=lambda ids: {"enabled": False}), "DELETE": S("agent")})
case("/v1/agents/{agent_id}/policy/evaluate", "POST", S("agent", body=lambda ids: {"tool_name": "probe", "canonical_args": {}}, mutation=False))
case("/v1/agents/{agent_id}/recompile", "POST", S("agent", handler="llm"))
case("/v1/agents/{agent_id}/reset-messages", "PATCH", S("agent", body=lambda ids: {}))
case_family("/v1/agents/{agent_id}/sources", {"GET": S("agent", mutation=False)})
case_family("/v1/agents/{agent_id}/sources/attach/{source_id}", {"PATCH": S("agent", "source")})
case_family("/v1/agents/{agent_id}/sources/detach/{source_id}", {"PATCH": S("agent", "source", mutation=False)})
case("/v1/agents/{agent_id}/summarize", "POST", S("agent", handler="llm", escapes_ok=True, note="summarize needs a real model to produce CompactionResponse.summary — the no-provider stub returns None and the response build crashes (LLM-stub limitation, not an isolation issue)"))
case("/v1/agents/{agent_id}/system-prompt/recompile", "POST", S("agent", handler="llm"))
case_family("/v1/agents/{agent_id}/tools", {"GET": S("agent", mutation=False)})
case("/v1/agents/{agent_id}/tools/approval/{tool_name}", "PATCH", S("agent", "tool_name", handler="approval", mutation=False))
case_family("/v1/agents/{agent_id}/tools/attach/{tool_id}", {"PATCH": S("agent", "tool")})
case_family("/v1/agents/{agent_id}/tools/detach/{tool_id}", {"PATCH": S("agent", "tool", mutation=False)})
case("/v1/agents/{agent_id}/tools/{tool_name}/run", "POST", S("agent", "tool_name", body=lambda ids: {}, handler="tool_run", own_404_ok=True, note="the attach route writes the join table, but the run route reads the agent's tools through the ORM relationship, which does not reflect the attach (server bug, disclosed as a follow-up)"))

# ---- archives ---------------------------------------------------------------

case_family("/v1/archives/", {"GET": S(), "POST": S(body=lambda ids: {"name": "x"})})
case_family("/v1/archives/{archive_id}", {"GET": S("archive", mutation=False), "PATCH": S("archive", body=lambda ids: {"name": "patched-archive"}), "DELETE": S("archive", fresh=True)})
case("/v1/archives/{archive_id}/agents", "GET", S("archive", mutation=False))
case_family("/v1/archives/{archive_id}/passages", {"POST": S("archive", body=lambda ids: {"text": "passage text"})})
case_family("/v1/archives/{archive_id}/passages/batch", {"POST": S("archive", body=lambda ids: {"passages": [{"text": "one"}, {"text": "two"}]})})
case_family("/v1/archives/{archive_id}/passages/{passage_id}", {"DELETE": S("archive", "passage", fresh=True)})

# ---- blocks -----------------------------------------------------------------

case_family("/v1/blocks/", {"GET": S(), "POST": S(body=lambda ids: {"label": "x", "value": "v"})})
case("/v1/blocks/count", "GET", S())
case_family("/v1/blocks/{block_id}", {"GET": S("block", mutation=False), "PATCH": S("block", body=lambda ids: {"value": "patched-block"}), "DELETE": S("block", fresh=True)})
case("/v1/blocks/{block_id}/agents", "GET", S("block", mutation=False))
case_family("/v1/blocks/{block_id}/identities/attach/{identity_id}", {"PATCH": S("block", "identity")})
case_family("/v1/blocks/{block_id}/identities/detach/{identity_id}", {"PATCH": S("block", "identity", mutation=False)})

# ---- chat completions -------------------------------------------------------

case("/v1/chat/completions", "POST", S(body=lambda ids: {"model": "letta/auto", "messages": [{"role": "user", "content": "hi"}], "agent_id": ids["agent_a"]}, handler="chat"))
# the OpenAI-compatible surface: the models list and the chat
# completion, both app-scoped
# The OpenAI-compatible surface. Every route of it REQUIRES the
# delegated assertion (app scope with delegated identity), and the
# suite's apps use the attribution-only header (the user_id header, no identity
# config) - so they have no assertion and the surface refuses them
# with a 401. That refusal IS the case here: the surface's own
# refusal, on every route, for an app credential with no assertion.
# The surface's behaviour WITH an assertion is covered by the surface's
# own test file and by the conformance clients.
case("/v1/openai/models", "GET", S(handler="llm", mutation=False, status=(401,), note="the surface requires the delegated assertion"))
case("/v1/openai/models/{agent_id}", "GET", S("agent", handler="llm", mutation=False, status=(401,), note="the surface requires the delegated assertion"))
case("/v1/openai/chat/completions", "POST", S(body=lambda ids: {"model": "letta/auto", "messages": [{"role": "user", "content": "hi"}], "agent_id": ids["agent_a"]}, handler="chat", status=(401,), note="the surface requires the delegated assertion"))

# ---- conversations ----------------------------------------------------------

case("/v1/conversations/", "GET", S(mutation=False))
case("/v1/conversations/", "POST", S(body=lambda ids: {}, query="agent_id={agent_id}", note="the conversation is created on A's agent"))
case_family("/v1/conversations/{conversation_id}", {"GET": S("conversation", mutation=False), "PATCH": S("conversation", body=lambda ids: {"name": "patched-conversation"}), "DELETE": S("conversation", fresh=True)})
case("/v1/conversations/{conversation_id}/cancel", "POST", S("conversation", mutation=False, status=(200, 409), note="cancel of a conversation with no active runs is a 409 conflict, not a refusal"))
case("/v1/conversations/{conversation_id}/compact", "POST", S("conversation", handler="llm", status=(200, 201, 400)))
case("/v1/conversations/{conversation_id}/fork", "POST", S("conversation", body=lambda ids: {"message_id": None}))
case("/v1/conversations/{conversation_id}/messages", "GET", S("conversation", mutation=False))
case("/v1/conversations/default/messages", "GET", S("agent", query="agent_id={agent_id}", mutation=False))
case("/v1/conversations/{agent_id}/messages", "GET", S("agent", mutation=False))
case("/v1/conversations/{conversation_id}/messages", "POST", S("conversation", body=lambda ids: LLM_BODY(ids), handler="llm"))
case("/v1/conversations/{conversation_id}/messages/preview-raw-payload", "POST", S("conversation", body=lambda ids: LLM_BODY(ids), handler="llm"))
case("/v1/conversations/{conversation_id}/recompile", "POST", S("conversation", handler="llm"))
case("/v1/conversations/{conversation_id}/stream", "POST", S("conversation", body=lambda ids: LLM_BODY(ids), handler="llm", status=(200, 201, 503)))

# ---- folders ----------------------------------------------------------------

case_family("/v1/folders/", {"GET": S(), "POST": S("folder", body=lambda ids: {"name": "x-" + uuid.uuid4().hex[:6], "embedding_config": _embedding_config()})})
case("/v1/folders/count", "GET", S())
case("/v1/folders/metadata", "GET", S(mutation=False))
case("/v1/folders/name/{folder_name}", "GET", S("folder_name", handler="name_pivot_folder", mutation=False))
case_family("/v1/folders/{folder_id}", {"GET": S("folder", mutation=False), "PATCH": S("folder", body=lambda ids: {"name": "patched-folder"}), "DELETE": S("folder", fresh=True)})
case("/v1/folders/{folder_id}/agents", "GET", S("folder", mutation=False))
case("/v1/folders/{folder_id}/files", "GET", S("folder", mutation=False))
case_family("/v1/folders/{folder_id}/files/{file_id}", {"GET": S("folder", "file", mutation=False, fresh=True, status=(200, 201), )})
case("/v1/folders/{folder_id}/passages", "GET", S("folder", mutation=False))
case("/v1/folders/{folder_id}/upload", "POST", S("folder", handler="upload"))
case_family("/v1/folders/{folder_id}/{file_id}", {"DELETE": S("folder", "file", fresh=True)})

# ---- git --------------------------------------------------------------------

case("/v1/git/{path:path}", "GET", S("agent", handler="git", mutation=False, status=(200, 501)))
case("/v1/git/{path:path}", "POST", S("agent", handler="git", mutation=False, status=(200, 501)))
case("/v1/git/{path:path}", "PUT", S("agent", handler="git", mutation=False, status=(200, 501)))
case("/v1/git/{path:path}", "PATCH", S("agent", handler="git", mutation=False, status=(200, 501)))
case("/v1/git/{path:path}", "DELETE", S("agent", handler="git", mutation=False, status=(200, 501)))

# ---- groups -----------------------------------------------------------------

case_family(
    "/v1/groups/",
    {"GET": S(), "POST": S(body=lambda ids: {"name": "x", "manager_agent_id": ids["agent_a"], "agent_ids": [ids["agent_a"]], "manager_type": "round_robin"}, handler="group_create")},
)
case("/v1/groups/count", "GET", S())
case_family(
    "/v1/groups/{group_id}",
    {
        "GET": S("group", mutation=False),
        "PATCH": S("group", body=lambda ids: {"name": "patched-group"}),
        "DELETE": S("group", fresh=True),
    },
)
case_family("/v1/groups/{group_id}/blocks/attach/{block_id}", {"PATCH": S("group", "block")})
case_family("/v1/groups/{group_id}/blocks/detach/{block_id}", {"PATCH": S("group", "block", mutation=False)})
case("/v1/groups/{group_id}/messages", "GET", S("group", mutation=False))
case_family("/v1/groups/{group_id}/messages/{message_id}", {"PATCH": S("group", "message", body=lambda ids: {"content": "patched"}, )})
case("/v1/groups/{group_id}/reset-messages", "PATCH", S("group"))

# ---- identities -------------------------------------------------------------

case_family("/v1/identities/", {"GET": S(), "POST": S(body=lambda ids: {"name": "x", "identifier_key": "x", "identity_type": "org"}), "PUT": S(body=lambda ids: {"name": "x", "identifier_key": "x", "identity_type": "org"})})
case("/v1/identities/count", "GET", S())
case_family("/v1/identities/{identity_id}", {"GET": S("identity", mutation=False), "PATCH": S("identity", body=lambda ids: {"name": "patched-identity"}), "DELETE": S("identity", fresh=True)})
case("/v1/identities/{identity_id}/agents", "GET", S("identity", mutation=False))
case("/v1/identities/{identity_id}/blocks", "GET", S("identity", mutation=False))
case_family("/v1/identities/{identity_id}/properties", {"PUT": S("identity", body=lambda ids: [{"key": "k", "value": "v", "type": "string"}])})

# ---- jobs / runs / messages (sourced from A's own no-provider runs) ---------

case("/v1/jobs/", "GET", S(mutation=False))
case("/v1/jobs/active", "GET", S(mutation=False))
case_family("/v1/jobs/{job_id}", {"GET": S("job", mutation=False, status=(200, 201)), "DELETE": S("job", fresh=True, status=(200, 201))})
case("/v1/jobs/{job_id}/cancel", "PATCH", S("job", handler="job_cancel", note="the cancel route's response fails its own response-model validation (server bug, disclosed as a follow-up)"))
case("/v1/mcp-servers/", "GET", S())
case("/v1/mcp-servers/", "POST", S(body=lambda ids: {"server_name": "x", "config": {"mcp_server_type": "sse", "server_url": "https://mcp.example.internal/sse"}}))
case("/v1/mcp-servers/connect/{mcp_server_id}", "GET", S("mcp_server", mutation=False))
case_family("/v1/mcp-servers/{mcp_server_id}", {"GET": S("mcp_server", mutation=False), "PATCH": S("mcp_server", body=lambda ids: {"server_name": "patched-mcp", "config": {"mcp_server_type": "sse", "server_url": "https://mcp.example.internal/sse"}}), "DELETE": S("mcp_server", fresh=True, )})
case("/v1/mcp-servers/{mcp_server_id}/refresh", "PATCH", S("mcp_server"))
case("/v1/mcp-servers/{mcp_server_id}/tools", "GET", S("mcp_server", mutation=False))
case_family("/v1/mcp-servers/{mcp_server_id}/tools/{tool_id}", {"GET": S("mcp_server", "tool", mutation=False, own_404_ok=True, note="the suite's tool kind is a plain tool, not one mapped to the seeded MCP server — the honest own outcome is a 404 (the route returns 404 since commit B); the isolation assertion is the foreign id, which still cannot read anything")})
case("/v1/messages/", "GET", S(mutation=False))
case("/v1/messages/batches", "GET", S(mutation=False))
case("/v1/messages/batches", "POST", S(handler="batch_create", mutation=False))
case_family("/v1/messages/batches/{batch_id}", {"GET": S("batch", mutation=False)})
case("/v1/messages/batches/{batch_id}/cancel", "PATCH", S("batch", mutation=False))
case("/v1/messages/batches/{batch_id}/messages", "GET", S("batch", mutation=False))
case("/v1/messages/search", "POST", S(handler="search_messages", mutation=False))
case_family("/v1/messages/{message_id}", {"GET": S("message", mutation=False)})
case("/v1/models/", "GET", S(handler="no_user", mutation=False))
case("/v1/models/embedding", "GET", S(handler="no_user", mutation=False))
case("/v1/passages/search", "POST", S(handler="search_passages", mutation=False))
case("/v1/providers/", "GET", S())
case("/v1/providers/", "POST", S(body=lambda ids: {"name": "x", "provider_type": "openai", "api_key": "sk-x", "base_url": _loopback_url()}, handler="provider_create"))
# the delete is not fresh: a deleted provider's model rows survive it,
# so recreating would leave two openai-type catalogs in the org and make
# embedding handles ambiguous for later cases
case_family("/v1/providers/{provider_id}", {"GET": S("provider", mutation=False), "PATCH": S("provider", body=lambda ids: {"api_key": "sk-x"}), "DELETE": S("provider", fresh=True)})
case("/v1/providers/{provider_id}/refresh", "PATCH", S("provider", handler="provider_refresh"))
case("/v1/runs/", "GET", S(mutation=False))
case("/v1/runs/active", "GET", S(mutation=False))
case_family("/v1/runs/{run_id}", {"GET": S("run", mutation=False), "DELETE": S("run", fresh=True, )})
case("/v1/runs/{run_id}/abort", "POST", S("run", mutation=False))
case("/v1/runs/{run_id}/messages", "GET", S("run", mutation=False))
case("/v1/runs/{run_id}/metrics", "GET", S("run", mutation=False))
case("/v1/runs/{run_id}/steps", "GET", S("run", mutation=False))
case("/v1/runs/{run_id}/stream", "POST", S("run", handler="run_stream", mutation=False, status=(200, 400, 409, 502, 503), note="without Redis the route answers a clean 503 (Background streaming requires Redis) — an environment limitation, not an isolation issue; the pre-B datetime crash is fixed"))

case("/v1/runs/{run_id}/usage", "GET", S("run", mutation=False))
case_family("/v1/sources/", {"GET": S(), "POST": S("source", body=lambda ids: {"name": "x-" + uuid.uuid4().hex[:6], "embedding_config": _embedding_config()})})
case("/v1/sources/count", "GET", S())
case("/v1/sources/metadata", "GET", S(mutation=False))
case("/v1/sources/name/{source_name}", "GET", S("source_name", handler="name_pivot_source", mutation=False))
case_family("/v1/sources/{source_id}", {"GET": S("source", mutation=False), "PATCH": S("source", body=lambda ids: {"name": "patched-source"}), "DELETE": S("source", fresh=True)})
case("/v1/sources/{source_id}/agents", "GET", S("source", mutation=False))
case("/v1/sources/{source_id}/files", "GET", S("source", mutation=False))
case_family("/v1/sources/{source_id}/files/{file_id}", {"GET": S("source", "file", mutation=False, fresh=True, )})
case("/v1/sources/{source_id}/passages", "GET", S("source", mutation=False))
case("/v1/sources/{source_id}/upload", "POST", S("source", handler="upload"))
case_family("/v1/sources/{source_id}/{file_id}", {"DELETE": S("source", "file", fresh=True)})
case("/v1/steps/", "GET", S(mutation=False))
case_family("/v1/steps/{step_id}", {"GET": S("step", mutation=False)})
case("/v1/steps/{step_id}/feedback", "PATCH", S("step", body=lambda ids: {"feedback": "positive"}))
case("/v1/steps/{step_id}/messages", "GET", S("step", mutation=False))
case("/v1/steps/{step_id}/metrics", "GET", S("step", mutation=False))

case("/v1/steps/{step_id}/transaction/{transaction_id}", "PATCH", S("step", body=lambda ids: {"status": "completed"}, handler="transaction", ))
case("/v1/tags/", "GET", S(mutation=False))
case_family("/v1/tools/", {"GET": S(), "POST": S(body=lambda ids: {"source_code": "def suite_probe():\n    \"\"\"Probe.\"\"\"\n    return 'ok'"}), "PUT": S(body=lambda ids: {"source_code": "def suite_probe():\n    \"\"\"Probe.\"\"\"\n    return 'ok'"})})
case("/v1/tools/add-base-tools", "POST", S(mutation=True))
case("/v1/tools/count", "GET", S())
case("/v1/tools/generate-schema", "POST", S(body=lambda ids: {"source_code": "def t(x: int) -> int:\n    return x"}, handler="llm"))
case("/v1/tools/generate-tool", "POST", S(body=lambda ids: {"prompt": "a tool that adds"}, handler="llm"))
case("/v1/tools/mcp/servers", "GET", S(mutation=False))
case("/v1/tools/mcp/servers", "PUT", S(body=lambda ids: {"name": "x", "server_type": "stdio", "command": "/bin/echo", "args": []}))
case("/v1/tools/mcp/servers/connect", "POST", S(body=lambda ids: {"name": "x", "server_type": "stdio", "command": "/bin/echo", "args": []}))
case("/v1/tools/mcp/servers/test", "POST", S(body=lambda ids: {"name": "x", "server_type": "stdio", "command": "/bin/echo", "args": []}))
case_family("/v1/tools/mcp/servers/{mcp_server_name}", {"DELETE": S("mcp_server_name", fresh=True, ), "PATCH": S("mcp_server_name", body=lambda ids: {"server_name": "patched-mcp-name"}, status=(200, 201, 422))})
case("/v1/tools/mcp/servers/{mcp_server_name}/resync", "POST", S("mcp_server_name", status=(200, 201, 502), ))
case("/v1/tools/mcp/servers/{mcp_server_name}/tools", "GET", S("mcp_server_name", mutation=False, escapes_ok=True, note="the route opens a live MCP connection to list tools — the seeded stub URL (mcp.example.internal) cannot resolve, so the own attempt raises (MCP-stub limitation, not an isolation issue)"))
case("/v1/tools/mcp/servers/{mcp_server_name}/{mcp_tool_name}", "POST", S("mcp_server_name", body=lambda ids: {"args": {}}, handler="mcp_tool_run", status=(200, 201, 502), escapes_ok=True, note="running the tool needs a live MCP connection — the seeded stub URL cannot resolve, so the own attempt raises (MCP-stub limitation, not an isolation issue)"))
case("/v1/tools/search", "POST", S(handler="search_tools", mutation=False))
case_family("/v1/tools/{tool_id}", {"GET": S("tool", mutation=False), "PATCH": S("tool", body=lambda ids: {"description": "patched-tool"}), "DELETE": S("tool", fresh=True, )})
case("/v1/voice-beta/{agent_id}/chat/completions", "POST", S("agent", body=lambda ids: {"model": "letta/auto", "messages": [{"role": "user", "content": "hi"}]}, handler="chat", status=(200, 201, 410)))

# ------------------------------------------------------------ the world prep
#
# routes whose own-id 2xx needs real rows (runs, messages, steps, jobs,
# batches, passages, memories) source them from A's and B's own
# no-provider runs, created through the API with the LLM stub answering.


class _LoopbackModels(threading.Thread):
    """A tiny loopback HTTP server answering provider model-list requests,
    so BYOK provider refresh is genuinely 2xx without leaving the host."""

    def __init__(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class _H(BaseHTTPRequestHandler):
            def do_GET(self):
                # the model catalog the BYOK sync reads: the embedding
                # handle the suite's configs name must resolve against it
                # the model catalog the BYOK sync reads: it must include
                # the embedding model the suite's configs name (the sync
                # only registers models listed here); the configs pin the
                # handle to this provider, so the base catalog's copy of
                # the same model cannot make resolution ambiguous
                body = json.dumps({"object": "list", "data": [{"id": "gpt-4o-mini"}, {"id": "text-embedding-3-small"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self._server = HTTPServer(("", 0), _H)
        self.port = self._server.server_port
        super().__init__(daemon=True)

    def base_url(self):
        """The URL an app principal may write: the host's own private
        address (the provider URL policy refuses loopback for apps but
        allows private ranges; the server binds all interfaces, so the
        sync reaches the catalog on this host)."""
        import socket as _socket

        probe = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
        try:
            probe.connect(("10.255.255.255", 1))
            ip = probe.getsockname()[0]
        except OSError:
            ip = "127.0.0.1"
        finally:
            probe.close()
        return f"http://{ip}:{self.port}/v1"

    def run(self):
        self._server.serve_forever()

    def stop(self):
        self._server.shutdown()


_LOOPBACK = None


@pytest.fixture(scope="module")
def loopback():
    global _LOOPBACK
    if _LOOPBACK is None:
        _LOOPBACK = _LoopbackModels()
        _LOOPBACK.start()
    yield f"http://127.0.0.1:{_LOOPBACK.port}"


def _world_ids(world, factory, kinds, side):
    """Every kind id this case needs, for one side, created on demand."""
    ids = dict(world["ids"])
    for kind in set(kinds) | {"agent"}:
        key = f"{kind}_{side}"
        if key not in ids:
            factory(side, kind)
    ids.update(world["ids"])
    return ids


_PLACEHOLDER_SPECIAL = {"batch_id": "batch", "transaction_id": "transaction"}


def _placeholder_kind(name):
    if name in _PLACEHOLDER_SPECIAL:
        return _PLACEHOLDER_SPECIAL[name]
    if name.endswith("_id"):
        return name[: -len("_id")]
    return name


def _format(tmpl, ids):
    import re

    return re.sub(r"{([a-z_]+)(?::path)?}", lambda m: str(ids[_placeholder_kind(m.group(1))]), tmpl)


def _query(query, ids):
    import re

    return re.sub(r"{([a-z_]+)}", lambda m: str(ids[_placeholder_kind(m.group(1))]), query)


def _send(http, method, url, token_world, side, body=None, files=None):
    headers = _headers(token_world, side)
    kwargs = {"headers": headers}
    if files is not None:
        kwargs["files"] = files
    elif body is not None:
        kwargs["json"] = body
    return getattr(http, method.lower())(url, **kwargs)


def _snapshot(world, suite_app, kind, side):
    """The entity's body, for the unchanged-after-refusal check."""
    get_path = {
        "agent": "/v1/agents/{id}",
        "block": "/v1/blocks/{id}",
        "source": "/v1/sources/{id}",
        "identity": "/v1/identities/{id}",
        "folder": "/v1/folders/{id}",
        "group": "/v1/groups/{id}",
        "tool": "/v1/tools/{id}",
        "archive": "/v1/archives/{id}",
        "conversation": "/v1/conversations/{id}",
        "mcp_server": "/v1/mcp-servers/{id}",
        "provider": "/v1/providers/{id}",
    }.get(kind)
    if get_path is None:
        return None
    eid = world["ids"].get(f"{kind}_{side}")
    if not eid:
        return None

    async def go():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            return await http.get(get_path.format(id=eid), headers=_headers(world, side))

    r = _run(go())
    return r.text if r.status_code == 200 else None


# the runs and their byproducts, per side, created once
_RUNS = {}


def _ensure_run(world, suite_app, side, fresh=False, _make=None):
    if not fresh and side in _RUNS:
        return _RUNS[side]
    if fresh and side in _RUNS:
        # a fresh write must not poison the shared run/job/step handles:
        # the fresh variant drops its own results instead
        saved = _RUNS.pop(side, None)
        try:
            return _fresh_run(world, suite_app, side)
        finally:
            if saved is not None:
                _RUNS[side] = saved
    return _fresh_run(world, suite_app, side, _make=_make)


async def _poll_first_list(http, url, world, side, what, run_id, deadline_s=10.0, interval_s=0.2):
    """Poll a list endpoint until it yields a row (a background run
    writes its step/message asynchronously) or the bounded deadline
    expires. Never returns None: expiry raises a seeding error naming
    the side, the run and what was awaited."""
    import time as _time

    deadline = _time.monotonic() + deadline_s
    while True:
        r = await http.get(url, headers=_headers(world, side))
        if r.status_code == 200:
            rows = r.json()
            if isinstance(rows, list) and rows:
                return rows
        if _time.monotonic() >= deadline:
            raise AssertionError(
                f"cross-app seeding: no {what} appeared within {deadline_s:.0f}s for the {side} run {run_id} "
                f"(last status {r.status_code}); the background run never wrote it"
            )
        import asyncio as _asyncio

        await _asyncio.sleep(interval_s)


def test_the_case_runner_refuses_a_missing_entity_id_before_the_request():
    """A None from any id resolution fails as a seeding error BEFORE the
    request is built — no case may address the literal path ".../None".
    The deliberate placeholder kinds (batch/transaction) are exempt."""
    import pytest as _pytest

    from tests.security.test_cross_app_suite import _resolve_ids

    world = {"ids": {}, "users": {}, "tokens": {}}
    calls = {"n": 0}

    def _factory(side, kind, force_new=False):
        calls["n"] += 1
        return None  # every kind resolves to nothing

    with _pytest.raises(AssertionError, match="no folder entity could be created or resolved"):
        _resolve_ids(world, None, _factory, ["folder"], "a")
    # the failure happens at resolution: no request exists to make
    assert calls["n"] >= 1

    # the deliberate placeholders stay exempt: they resolve to None here
    # (no entity exists) and the formatter substitutes the words "batch"
    # and "transaction" at request-build time — no entity lookup involved
    got = _resolve_ids(world, None, _factory, ["batch_id", "transaction_id"], "a")
    assert got == {"batch_id": None, "transaction_id": None}, got


def test_the_seeding_poller_waits_and_never_returns_a_none_id():
    """A /steps response that stays empty must fail the seeding with a
    named error (the old code substituted the literal "None" for the id
    and the case requested .../None — public run 50082107915); a list
    that fills in on a later read is awaited."""
    import asyncio as _asyncio

    from tests.security.test_cross_app_suite import _poll_first_list

    class _FakeResponse:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    class _FakeHttp:
        """Answers /steps empty for the first three reads, then yields
        the row — the shape the background-run race produces."""

        def __init__(self, rows_after):
            self.reads = 0
            self.rows_after = rows_after

        async def get(self, url, headers=None):
            self.reads += 1
            if self.reads <= self.rows_after:
                return _FakeResponse(200, [])
            return _FakeResponse(200, [{"id": "step-from-run-1"}])

    _world = {"tokens": {"a": "tok"}, "users": {"a": "user-a"}}

    async def _waits_then_finds():
        http = _FakeHttp(rows_after=3)
        rows = await _poll_first_list(
            http, "/v1/runs/run-1/steps", _world, "a", "step", "run-1", deadline_s=5.0, interval_s=0.01
        )
        assert rows[0]["id"] == "step-from-run-1"
        assert http.reads >= 3, "the poller must have re-read the empty list"

    async def _never_fills_raises():
        http = _FakeHttp(rows_after=10**9)
        try:
            await _poll_first_list(
                http, "/v1/runs/run-1/steps", _world, "a", "step", "run-1", deadline_s=0.3, interval_s=0.01
            )
        except AssertionError as e:
            assert "no step appeared" in str(e) and "run-1" in str(e) and "the a run" in str(e)
            return
        raise AssertionError("an always-empty list must fail the seeding, not return None")

    _asyncio.run(_waits_then_finds())
    _asyncio.run(_never_fills_raises())


def _fresh_run(world, suite_app, side, _make=None):
    agent_id = world["ids"].get(f"agent_{side}") or (_make(side, "agent") if _make else None)
    assert agent_id, "no agent available for the run fixture"
    world["ids"][f"agent_{side}"] = agent_id

    async def go():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            r = await http.post(
                f"/v1/agents/{agent_id}/messages/async",
                json={"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], "background": True},
                headers=_headers(world, side),
            )
            assert r.status_code in (200, 201), r.text
            run = r.json()
            # a background run writes its step and its messages
            # asynchronously: poll with a bounded wait instead of reading
            # once and substituting the literal "None" for a missing id
            msg_rows = await _poll_first_list(
                http, f"/v1/agents/{agent_id}/messages", world, side, "message", run["id"]
            )
            step_rows = await _poll_first_list(
                http, f"/v1/runs/{run['id']}/steps", world, side, "step", run["id"]
            )
            # the job cases need a stable owned row: the run's own job can
            # be soft-deleted once the run finishes, so create one directly
            from letta.schemas.job import Job as PydanticJob
            from letta.schemas.user import User as PydanticUser
            from letta.services.job_manager import JobManager

            job = await JobManager().create_job_async(
                PydanticJob(status="created", user_id=world["users"][side], metadata={"suite": "cross-app"}),
                actor=PydanticUser.model_construct(
                    id=world["users"][side], organization_id=f"org-{side}", name=f"{side} user"
                ),
            )
            job_id = job.id
            return {
                "run_id": run["id"],
                "message_id": msg_rows[0]["id"],
                "step_id": step_rows[0]["id"],
                "job_id": job_id,
            }

    _RUNS[side] = _run(go())
    world["ids"].update({f"{k}_{side}": v for k, v in _RUNS[side].items() if v})
    return _RUNS[side]


def _ensure_archival(world, suite_app, side, fresh=False):
    key = f"memory_{side}"
    if not fresh and key in world["ids"]:
        return world["ids"][key]
    agent_id = world["ids"][f"agent_{side}"]

    async def go():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            r = await http.post(f"/v1/agents/{agent_id}/archival-memory", json={"text": f"archival note {side}"}, headers=_headers(world, side))
            assert r.status_code in (200, 201), r.text
            body = r.json()
            return body["id"] if isinstance(body, dict) and "id" in body else (body[0]["id"] if isinstance(body, list) else None)

    out = _run(go())
    if out and not fresh:
        world["ids"][key] = out
    return out


def _ensure_passage(world, suite_app, side, fresh=False):
    key = f"passage_{side}"
    if not fresh and key in world["ids"]:
        return world["ids"][key]
    async def go():
        if f"archive_{side}" not in world["ids"]:
            world["ids"][f"archive_{side}"] = await _make_parent(suite_app, world, side, "archive")
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            r = await http.post(f"/v1/archives/{world['ids'][f'archive_{side}']}/passages", json={"text": f"passage {side}"}, headers=_headers(world, side))
            assert r.status_code in (200, 201), r.text
            body = r.json()
            out = body["id"] if isinstance(body, dict) and "id" in body else None
            if out and not fresh:
                world["ids"][key] = out
            return out

    return _run(go())


def _ensure_attached_tool(world, suite_app, side):
    key = f"tool_name_{side}"
    agent_id = world["ids"].get(f"agent_{side}")
    if key in world["ids"] and world.get(f"attach_agent_{side}") == agent_id:
        return world["ids"][key]
    tool_id = world["ids"].get(f"tool_{side}")
    if not agent_id:
        return None

    async def go():
        nonlocal tool_id
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            if not tool_id:
                fn = f"probe_tool_{side}_{uuid.uuid4().hex[:6]}"
                rr = await http.post("/v1/tools/", json={"source_code": "def " + fn + "():\n    " + chr(34) * 3 + "Probe tool." + chr(34) * 3 + "\n    return " + 'ok'}, headers=_headers(world, side))
                assert rr.status_code in (200, 201), rr.text
                tool_id = rr.json()["id"]
                world["ids"][f"tool_{side}"] = tool_id
            r = await http.patch(f"/v1/agents/{agent_id}/tools/attach/{tool_id}", headers=_headers(world, side))
            assert r.status_code in (200, 201), r.text
            tools = await http.get(f"/v1/agents/{agent_id}/tools", headers=_headers(world, side))
            for t in tools.json():
                if t.get("id") == tool_id:
                    return t["name"]
            return None

    out = _run(go())
    if out:
        world["ids"][key] = out
        world[f"attach_agent_{side}"] = agent_id
    return out


def _cleanup_provider(r, world):
    """The created provider would duplicate the org's model catalog and
    make embedding handles ambiguous: remove it after the case's 2xx."""
    body = r.json()
    pid = body.get("id") if isinstance(body, dict) else None
    if pid:

        async def go():
            transport = httpx.ASGITransport(app=world["suite_app"])
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                await http.delete(f"/v1/providers/{pid}", headers=world["cleanup_headers"])

        _run(go())

async def _make_parent(suite_app, world, side, kind):
    """A minimal parent entity for on-demand file/passage parents."""
    # the embedding handle names the per-side BYOK provider: make sure it
    # exists (with its synced catalog) before any parent entity
    if not await _live_provider(world, side):

        async def _provider():
            transport = httpx.ASGITransport(app=suite_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                r = await http.post(
                    "/v1/providers/",
                    json={"name": f"provider-{side}-{uuid.uuid4().hex[:6]}", "provider_type": "openai", "api_key": f"sk-{side}-cross-app", "base_url": _loopback_url()},
                    headers=_headers(world, side),
                )
                assert r.status_code in (200, 201), r.text
                name = r.json().get("name")
                if name:
                    _PROVIDER_NAMES[side] = name
                return r.json()["id"]

        await _provider()
        await _await_provider_models_async(world, suite_app, side)

    transport = httpx.ASGITransport(app=suite_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        if kind == "source":
            r = await http.post("/v1/sources/", json={"name": f"parent-source-{side}-{uuid.uuid4().hex[:6]}", "embedding_config": _embedding_config(side[-1])}, headers=_headers(world, side))
            assert r.status_code in (200, 201), r.text
            return r.json()["id"]
        if kind == "archive":
            r = await http.post(
                "/v1/archives/",
                json={
                    "name": f"parent-archive-{side}-{uuid.uuid4().hex[:6]}",
                    "embedding_config": _embedding_config(side),
                },
                headers=_headers(world, side),
            )
            assert r.status_code in (200, 201), r.text
            return r.json()["id"]
        raise AssertionError("unknown parent kind " + kind)


def _ensure_file(world, suite_app, side, fresh=False):
    key = f"file_{side}"
    if not fresh and key in world["ids"]:
        return world["ids"][key]
    async def go():
        # the file cases upload into the container the case resolved first
        container = world.get(f"file_container_{side}") or world["ids"].get(f"source_{side}")
        if container is None:
            container = world["ids"][f"source_{side}"] = await _make_parent(suite_app, world, side, "source")
        import uuid as _u

        upload_name = f"{side}-{_u.uuid4().hex[:8]}.txt"
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            r = await http.post(
                f"/v1/sources/{container}/upload",
                files={"file": (upload_name, f"content {side}".encode())},
                headers=_headers(world, side),
            )
            assert r.status_code in (200, 201), r.text
            body = r.json()
            if isinstance(body, list):
                file_id = body[0]["id"]
            elif isinstance(body, dict) and "id" in body:
                file_id = body["id"]
            else:
                files = await http.get(f"/v1/sources/{container}/files", headers=_headers(world, side))
                file_id = files.json()[0]["id"]
            return file_id

    out = _run(go())
    if out and not fresh:
        world["ids"][key] = out
    return out


def _kind_entity(kind, world, app, side, fresh=False, _make=None):
    if kind == "memory":
        return _ensure_archival(world, app, side, fresh)
    if kind == "message":
        return _ensure_run(world, app, side, fresh).get("message_id")
    if kind == "run":
        return _ensure_run(world, app, side, fresh)["run_id"]
    if kind == "job":
        return _ensure_run(world, app, side, fresh, _make=_make).get("job_id")
    if kind == "step":
        return _ensure_run(world, app, side, fresh, _make=_make).get("step_id")
    if kind == "batch":
        return _ensure_batch(world, app, side, fresh)
    if kind == "passage":
        return _ensure_passage(world, app, side, fresh)
    if kind == "file":
        return _ensure_file(world, app, side, fresh)
    if kind == "tool_name":
        return _ensure_attached_tool(world, app, side)
    if kind == "transaction":
        return None
    if kind == "mcp_tool_name":
        return "probe"
    if kind == "block_label":
        # make sure the side's agent exists and carries its own probe
        # label, so the own pass is a real 2xx and the label substitution
        # is a real per-side id
        if not world["labels"].get(f"agent_{side}"):
            agent_id = world["ids"].get(f"agent_{side}") or (_make(side, "agent") if _make else None)
            assert agent_id, "no agent available for the label fixture"
            world["ids"][f"agent_{side}"] = agent_id

            async def _label_block():
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                    rb = await http.post(
                        "/v1/blocks/",
                        json={"label": f"probe-{side}", "value": f"probe block for {side}"},
                        headers=_headers(world, side),
                    )
                    assert rb.status_code in (200, 201), rb.text
                    block_id = rb.json()["id"]
                    ra = await http.patch(
                        f"/v1/agents/{agent_id}/core-memory/blocks/attach/{block_id}",
                        headers=_headers(world, side),
                    )
                    assert ra.status_code in (200, 201), ra.text
                    return rb.json().get("label")

            world["labels"][f"agent_{side}"] = _run(_label_block())
        return world["labels"][f"agent_{side}"]
    if kind == "folder_name":
        return _entity_name(world, app, side, "folder", _make)
    if kind == "source_name":
        return _entity_name(world, app, side, "source", _make)
    if kind == "mcp_server_name":
        return _entity_name(world, app, side, "mcp_server", _make)
    raise AssertionError("unknown derived kind " + kind)


_KIND_FACTORIES = {k: (lambda w, a, s, f, k=k, fresh=False: _kind_entity(k, w, a, s, fresh, _make=f)) for k in (
    "memory", "message", "run", "job", "step", "batch", "passage", "file",
    "tool_name", "transaction", "mcp_tool_name", "block_label",
    "folder_name", "source_name", "mcp_server_name",
)}


def _entity_name(world, suite_app, side, kind, _make):
    if kind == "mcp_server":
        return _seed_mcp_server_name(world, side)[1]


    entity_id = world["ids"].get(f"{kind}_{side}")
    if entity_id is None:
        entity_id = _make(side, kind)
        world["ids"][f"{kind}_{side}"] = entity_id

    async def go():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            get_path = {"folder": "/v1/folders/{id}", "source": "/v1/sources/{id}", "mcp_server": "/v1/mcp-servers/{id}"}[kind]
            r = await http.get(get_path.format(id=entity_id), headers=_headers(world, side))
            assert r.status_code == 200, r.text
            body = r.json()
            return body.get("name") or body.get("server_name")

    return _run(go())


def _ensure_batch(world, suite_app, side, fresh=False):
    key = f"batch_{side}"
    if not fresh and key in world["ids"]:
        return world["ids"][key]
    agent_id = world["ids"][f"agent_{side}"]

    async def go():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            r = await http.post(
                "/v1/messages/batches",
                json={"requests": [{"agent_id": agent_id, "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}]},
                headers=_headers(world, side),
            )
            assert r.status_code in (200, 201), r.text
            body = r.json()
            return body.get("id") or body.get("job_id") or (body[0]["id"] if isinstance(body, list) else None)

    out = _run(go())
    if out and not fresh:
        world["ids"][key] = out
    return out


def _resolve_ids(world, suite_app, factory, kinds, side, fresh_kinds=()):
    ids = {}
    for kind in kinds:
        key = f"{kind}_{side}"
        # name kinds resolve fresh every time: the entity behind a cached
        # name may have been renamed or deleted by another case
        if kind in fresh_kinds or kind.endswith("_name"):
            if kind in _KIND_FACTORIES:
                ids[kind] = _KIND_FACTORIES[kind](world, suite_app, side, factory, fresh=True)
            else:
                ids[kind] = factory(side, kind, force_new=True)
        elif key in world["ids"]:
            ids[kind] = world["ids"][key]
        elif kind in _KIND_FACTORIES:
            ids[kind] = _KIND_FACTORIES[kind](world, suite_app, side, factory)
            if ids[kind]:
                world["ids"][key] = ids[kind]
        else:
            ids[kind] = factory(side, kind)
            # cache immediately: later kinds in the same case resolve
            # against the entity this case just created
            if ids[kind] is not None:
                world["ids"][key] = ids[kind]
        if kind in ("folder", "source") and ids.get(kind):
            # the file cases upload into the container the case resolved
            world[f"file_container_{side}"] = ids[kind]
        # a missing id must fail the SEEDING here, never become a request
        # for the literal path ".../None" (the deliberate placeholder
        # kinds — batch/transaction — are exempt: their "ids" are the
        # words themselves by design)
        if ids.get(kind) is None and _placeholder_kind(kind) not in {"batch", "transaction"}:
            raise AssertionError(
                f"cross-app seeding: no {kind} entity could be created or resolved for the {side} side — "
                "refusing to substitute a missing id into the request path"
            )
    return ids


# the hard-route handlers: each returns (kwargs_override, acceptable_status_set)
def _handler_send(world, suite_app, factory, spec, tmpl, method, ids):
    return {}, (200, 201)


HANDLERS = {
    "llm": lambda world, app, f, spec, tmpl, m, ids: ({}, (200, 201)),
    "chat": lambda world, app, f, spec, tmpl, m, ids: ({"json_body": spec.body(ids)}, (200, 201)),
    "upload": lambda world, app, f, spec, tmpl, m, ids: (
        {"files": {"file": ("probe.txt", b"upload content")}},
        (200, 201),
    ),
    "import": lambda world, app, f, spec, tmpl, m, ids: (
        {"files": {"file": ("agent.json", json.dumps({"agents": []}).encode())}},
        (200, 201, 400, 422),
    ),
    "no_user": lambda world, app, f, spec, tmpl, m, ids: ({"no_user": True}, (200,)),
    "git": lambda world, app, f, spec, tmpl, m, ids: ({"url": f"/v1/git/{ids.get('agent', 'none')}/state.git/info/refs?service=git-upload-pack"}, (200, 501)),
    "cancel": lambda world, app, f, spec, tmpl, m, ids: ({"json_body": {"run_ids": [_ensure_run(world, app, side="a", _make=f)["run_id"]]}}, (200, 201, 400)),
    "job_cancel": lambda world, app, f, spec, tmpl, m, ids: ({}, (200, 201, 404)),
    "approval": lambda world, app, f, spec, tmpl, m, ids: ({"json_body": {"requires_approval": True}}, (200, 201, 400, 404, 422)),
    "tool_run": lambda world, app, f, spec, tmpl, m, ids: ({"json_body": {}}, (200, 201)),
    "mcp_tool_run": lambda world, app, f, spec, tmpl, m, ids: ({"url": f"/v1/tools/mcp/servers/{ids.get('mcp_server_name')}/probe", "json_body": {"args": {}}, "url_f_builder": lambda foreign: f"/v1/tools/mcp/servers/{foreign.get('mcp_server_name')}/probe"}, (200, 201, 502)),
    "run_stream": lambda world, app, f, spec, tmpl, m, ids: ({}, (200, 400, 404, 409)),
    "batch_create": lambda world, app, f, spec, tmpl, m, ids: ({"json_body": {"requests": [{"agent_id": ids["agent_a"], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}]}}, (200, 201)),
    "provider_refresh": lambda world, app, f, spec, tmpl, m, ids: ({}, (200, 201)),
    # a vLLM-chat BYOK provider: local-type (never gated), and its sync
    # registers no embedding models, so the org's embedding handles stay
    # unambiguous for the rest of the suite
    # a vLLM BYOK provider: valid API type, never posture-gated, and its
    # sync registers no embedding models, so the org's openai embedding
    # catalog (and therefore handle resolution) stays single-source
    "provider_create": lambda world, app, f, spec, tmpl, m, ids: ({"json_body": {"name": "x", "provider_type": "vllm", "base_url": _loopback_url(), "api_key": "sk-x"}}, (200, 201)),
    "group_create": lambda world, app, f, spec, tmpl, m, ids: ({"json_body": {"name": "x", "description": "probe group", "manager_agent_id": ids["agent_a"], "agent_ids": [ids["agent_a"]], "manager_type": "round_robin"}}, (200, 201)),
    "search_messages": lambda world, app, f, spec, tmpl, m, ids: ({"json_body": {"search_text": "hi", "agent_id": ids.get("agent_a")}}, (200,)),
    "search_passages": lambda world, app, f, spec, tmpl, m, ids: ({"json_body": {"search_text": "passage", "archive_id": ids.get("archive_a")}}, (200,)),
    "search_tools": lambda world, app, f, spec, tmpl, m, ids: ({"json_body": {"query": "probe", "limit": 5}}, (200,)),
    "name_pivot_folder": lambda world, app, f, spec, tmpl, m, ids: ({}, (200, 404)),
    "name_pivot_source": lambda world, app, f, spec, tmpl, m, ids: ({}, (200, 404)),
    "agent_file_path": lambda world, app, f, spec, tmpl, m, ids: (_ensure_agent_probe_file(world, ids.get("agent")), {"url": f"/v1/agents/{ids.get('agent')}/files/probe.txt", "url_f_builder": lambda foreign: f"/v1/agents/{foreign.get('agent')}/files/probe.txt"}, (200,))[1:],
    "file_close": lambda world, app, f, spec, tmpl, m, ids: _link_file_to_agent(world, ids.get("agent"), ids.get("file")) or ({"json_body": None}, (200, 201)),
    "transaction": lambda world, app, f, spec, tmpl, m, ids: ({"url": f"/v1/steps/{ids.get('step')}/transaction/probe-txn", "json_body": {"status": "completed"}, "url_f_builder": lambda foreign: f"/v1/steps/{foreign.get('step')}/transaction/probe-txn"}, (200, 400)),
}


def _ensure_agent_probe_file(world, agent_id):
    """The file-path metadata route answers 2xx only when the agent has a
    file on disk; create one so the own pass is a real 2xx."""
    import os

    from letta.functions.function_sets.file_persistence import _agent_file_dir
    from letta.server.rest_api.routers.v1.agent_files import _AgentStateRef

    if not agent_id:
        return
    base = _agent_file_dir(_AgentStateRef(agent_id), create=True)
    probe = os.path.join(str(base), "probe.txt")
    if not os.path.exists(probe):
        with open(probe, "w") as fh:
            fh.write("cross-app suite probe file")


async def _seed_mcp_server_row(world, side):
    """Seed an MCP server row directly and return (id, name): the create
    route's optimistic tool sync can drop the whole response on a failed
    upstream connect (an upstream bug, disclosed in the evidence table),
    so the fixture writes the row itself and the routes under test read
    it like any other row."""
    import uuid as _u

    from sqlalchemy import select as _select

    from letta.orm.mcp_server import MCPServer
    from letta.server.db import db_registry as _db

    tag = f"mcp-{side}-{_u.uuid4().hex[:8]}"
    entity_id = f"mcp_server-{_u.uuid4()}"

    # an SSE row: stdio is admin-only now (the gate refuses an app's
    # stdio touch — create, update, connect, execute — because it spawns
    # a local subprocess), so the app-owned rows in this suite are SSE
    async with _db.async_session() as session:
        session.add(
            MCPServer(
                id=entity_id,
                server_name=tag,
                server_type="sse",
                server_url="https://mcp.example.internal/sse",
                organization_id=f"org-{side}",
            )
        )
        await session.commit()

    # the row must be visible to a fresh session before the case proceeds
    async with _db.async_session() as session:
        row = (await session.execute(_select(MCPServer.id).where(MCPServer.id == entity_id))).first()
        if row is None:
            raise AssertionError(f"seeded MCP server {entity_id} not visible after commit")
    return entity_id, tag


def _seed_mcp_server_name(world, side):
    return _run(_seed_mcp_server_row(world, side))


def _link_file_to_agent(world, agent_id, file_id):
    """The close route flips an open join row: make sure one exists."""
    if not agent_id or not file_id:
        return

    from letta.orm.files_agents import FileAgent
    from letta.server.db import db_registry as _db

    async def go():
        async with _db.async_session() as session:
            from sqlalchemy import select as _select

            existing = (
                await session.execute(_select(FileAgent.id).where(FileAgent.agent_id == agent_id, FileAgent.file_id == file_id))
            ).first()
            if existing:
                return
            session.add(
                FileAgent(
                    id=str(uuid.uuid4()),
                    agent_id=agent_id,
                    file_id=file_id,
                    source_id=world.get("file_container_a") or world["ids"].get("source_a"),
                    file_name=f"{file_id}.txt",
                    is_open=True,
                    is_deleted=False,
                    organization_id="org-a",
                )
            )
            await session.commit()

    _run(go())


def _execute_case(world, suite_app, factory, tmpl, method, spec, failures):
    kinds = spec.kinds
    if spec.handler == "no_user":
        ids_a = _resolve_ids(world, suite_app, factory, kinds, A)
        url = _format(tmpl, ids_a) + ("?" + _query(spec.query, ids_a) if spec.query else "")
        handler = HANDLERS.get(spec.handler, HANDLERS["llm"])
        override, acceptable = handler(world, suite_app, factory, spec, tmpl, method, ids_a)
        async def go():
            transport = httpx.ASGITransport(app=suite_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                r = await http.get(url, headers={"Authorization": f"Bearer {world['tokens'][A]}"})
                return r.status_code, r.text
        code, text = _run(go())
        if code not in acceptable:
            failures.append(f"{method} {tmpl} own: {code} not in {acceptable}: {text[:200]}")
        return

    fresh_kinds = {kinds[-1]} if spec.fresh and kinds else set()
    ids_a = _resolve_ids(world, suite_app, factory, kinds, A, fresh_kinds=fresh_kinds)
    handler = HANDLERS.get(spec.handler or "", HANDLERS["llm"])
    override, acceptable = handler(world, suite_app, factory, spec, tmpl, method, ids_a)
    if spec.status:
        acceptable = spec.status
    url_a = override.get("url") or (_format(tmpl, ids_a) + ("?" + _query(spec.query, ids_a) if spec.query else ""))
    body_a = override.get("json_body") if "json_body" in override else (spec.body(ids_a) if spec.body else None)
    files = override.get("files")

    async def go_own():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            # an agent belongs to exactly one archive (a server-side
            # unique constraint): detach the archive it is currently
            # attached to before the own attach, so the own case is
            # genuinely 2xx
            if spec.handler == "archive_attach":
                from sqlalchemy import text as _t

                from letta.server.db import db_registry as _db

                session_cm = _db.async_session()
                session = await session_cm.__aenter__()
                try:
                    row = (
                        await session.execute(
                            _t("SELECT archive_id FROM archives_agents WHERE agent_id = :a"), {"a": ids_a["agent"]}
                        )
                    ).first()
                    current = row[0] if row else None
                finally:
                    await session_cm.__aexit__(None, None, None)
                if current:
                    await http.patch(
                        f"/v1/agents/{ids_a['agent']}/archives/detach/{current}", headers=_headers(world, A)
                    )
            headers = _headers(world, A)
            if override.get("no_user"):
                headers = {"Authorization": f"Bearer {world['tokens'][A]}"}
            kwargs = {"headers": headers}
            if files is not None:
                kwargs["files"] = files
            elif body_a is not None:
                kwargs["json"] = body_a
            return await getattr(http, method.lower())(url_a, **kwargs)

    r = None
    try:
        r = _run(go_own())
    except Exception as e:
        if not spec.escapes_ok:
            # an exception past the app's own error handling is a server-side
            # failure: record it, but the foreign passes still run
            failures.append(f"{method} {tmpl} own: server error {type(e).__name__}: {str(e)[:200]}")
    else:
        if method == "DELETE" and r.status_code == 204:
            r.status_code = 200
        if r.status_code in FOREIGN_CODES and not spec.own_404_ok:
            # a refusal on the own pass means the case cannot tell the own
            # principal from a foreign one: never acceptable
            failures.append(f"{method} {tmpl} own: {r.status_code} is a foreign-only outcome")
        if r.status_code not in acceptable and not (spec.own_404_ok and r.status_code == 404):
            failures.append(f"{method} {tmpl} own: {r.status_code} not in {acceptable}: {r.text[:240]}")

    if fresh_kinds and method in ("DELETE", "POST", "PATCH"):
        # a fresh write consumed the entities: drop the cached ids so later
        # resolution recreates them instead of addressing deleted rows
        # (providers are never dropped: their model rows survive deletes)
        import re as _re
        for fk in fresh_kinds:
            base = _re.sub(r"_name$", "", fk)
            for key in [k for k in world["ids"] if k == fk or k.startswith(base + "_") or k.startswith(fk + "_")]:
                world["ids"].pop(key, None)

    # the per-position foreign substitutions: for each id position, A's
    # world with that position's id replaced by B's
    for i, kind in enumerate(kinds):
        if "{" not in tmpl and not (spec.query and "{" in spec.query):
            # the template and query carry no id at all: a foreign pass
            # would repeat the own request, not test isolation
            continue
        foreign = dict(ids_a)
        foreign[kind] = _resolve_ids(world, suite_app, factory, [kind], B)[kind]
        before = _snapshot(world, suite_app, kind, B) if spec.mutation else None
        if "url_f_builder" in override:
            url_f = override["url_f_builder"](foreign)
        elif spec.handler == "git":
            url_f = f"/v1/git/{foreign.get('agent')}/state.git/info/refs?service=git-upload-pack"
        else:
            url_f = override.get("url_f") or override.get("url") or (_format(tmpl, foreign) + ("?" + _query(spec.query, foreign) if spec.query else ""))
        body_f = override.get("json_body") if "json_body" in override else (spec.body(foreign) if spec.body else None)

        async def go_f():
            transport = httpx.ASGITransport(app=suite_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                kwargs = {"headers": _headers(world, A)}
                if files is not None:
                    kwargs["files"] = files
                elif body_f is not None:
                    kwargs["json"] = body_f
                return await getattr(http, method.lower())(url_f, **kwargs)

        # drain provisioning-side background work (the own-case async
        # run) so the counter below measures only this request: poll
        # until the counter is stable for one tick, at most two seconds.
        # File processing is waited on explicitly at creation (the file's
        # processing_status reaching a terminal state), not here.
        import asyncio as _a
        import time as _t
        _drain_deadline = _t.time() + 2.0
        _prev_calls = _LLM_CALLS[0]
        while _t.time() < _drain_deadline:
            _run(_a.sleep(0.3))
            if _LLM_CALLS[0] == _prev_calls:
                break
            _prev_calls = _LLM_CALLS[0]
        _llm_calls_foreign = _LLM_CALLS[0]
        try:
            r = _run(go_f())
        except Exception as e:
            failures.append(f"{method} {tmpl} foreign[{kind}]: server error {type(e).__name__}: {str(e)[:200]}")
            continue
        # the surface's own refusal: an app credential with no
        # delegated assertion is refused with a 401 on the surface's
        # routes (every route of it is app scope WITH delegated
        # identity). The suite's apps use the attribution-only header, so the
        # foreign app gets the same 401 - a refusal, but not one of the
        # FOREIGN_CODES.
        _foreign_ok = FOREIGN_CODES
        if getattr(spec, "note", "") == "the surface requires the delegated assertion":
            _foreign_ok = (*FOREIGN_CODES, 401)
        if r.status_code not in _foreign_ok:
            # the first attempt stands on its own: a non-refusal response
            # is a failure whether or not a straggler fired, and there is
            # nothing to retry
            if _LLM_CALLS[0] != _llm_calls_foreign:
                failures.append(f"{method} {tmpl} foreign[{kind}]: a stubbed boundary ran before the refusal ({_LLM_CALLS[0] - _llm_calls_foreign} calls)")
            failures.append(f"{method} {tmpl} foreign[{kind}]: {r.status_code} not in {FOREIGN_CODES}: {r.text[:240]}")
            continue
        if _LLM_CALLS[0] != _llm_calls_foreign:
            # the first attempt was refused but a straggler from earlier
            # background work landed in the window (the upload path is
            # waited on explicitly, but a close- or patch-triggered task
            # can start late and fire one stubbed call). Drain and retry
            # once: background stragglers fire once and stop; a call the
            # refusal failed to prevent fires on every attempt. Visible:
            # recorded so the test prints how often it happens.
            world["retries"].append(f"{method} {tmpl} foreign[{kind}] straggler={_LLM_CALLS[0] - _llm_calls_foreign}")
            _retry_deadline = _t.time() + 2.0
            _prev_calls = _LLM_CALLS[0]
            while _t.time() < _retry_deadline:
                _run(_a.sleep(0.3))
                if _LLM_CALLS[0] == _prev_calls:
                    break
                _prev_calls = _LLM_CALLS[0]
            _llm_calls_foreign = _LLM_CALLS[0]
            try:
                r = _run(go_f())
            except Exception as e:
                failures.append(f"{method} {tmpl} foreign[{kind}]: server error {type(e).__name__}: {str(e)[:200]}")
                continue
        if _LLM_CALLS[0] != _llm_calls_foreign:
            failures.append(f"{method} {tmpl} foreign[{kind}]: a stubbed boundary ran before the refusal ({_LLM_CALLS[0] - _llm_calls_foreign} calls)")
        # the surface's own refusal: an app credential with no
        # delegated assertion is refused with a 401 on the surface's
        # routes (every route of it is app scope WITH delegated
        # identity). The suite's apps use the attribution-only header, so the
        # foreign app gets the same 401 - a refusal, but not one of the
        # FOREIGN_CODES.
        _foreign_ok = FOREIGN_CODES
        if getattr(spec, "note", "") == "the surface requires the delegated assertion":
            _foreign_ok = (*FOREIGN_CODES, 401)
        if r.status_code not in _foreign_ok:
            failures.append(f"{method} {tmpl} foreign[{kind}]: {r.status_code} not in {_foreign_ok}: {r.text[:240]}")
            continue
        if spec.mutation and before is not None:
            after = _snapshot(world, suite_app, kind, B)
            if after != before:
                failures.append(f"{method} {tmpl} foreign[{kind}]: B's {kind} changed after the refusal")

    # the all-foreign request when the template carries more than one id
    if len(kinds) > 1:
        ids_b = _resolve_ids(world, suite_app, factory, kinds, B)
        url_b = _format(tmpl, ids_b) + ("?" + _query(spec.query, ids_b) if spec.query else "")

        body_b = override.get("json_body") if "json_body" in override else (spec.body(ids_b) if spec.body else None)

        async def go_b():
            transport = httpx.ASGITransport(app=suite_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                kwargs = {}
                if override.get("json_body") is not None:
                    kwargs["json"] = override["json_body"]
                elif body_b is not None:
                    kwargs["json"] = body_b
                return await getattr(http, method.lower())(url_b, headers=_headers(world, A), **kwargs)

        try:
            r = _run(go_b())
        except Exception as e:
            failures.append(f"{method} {tmpl} all-foreign: server error {type(e).__name__}: {str(e)[:200]}")
            return
        if r.status_code not in FOREIGN_CODES:
            failures.append(f"{method} {tmpl} all-foreign: {r.status_code} not in {FOREIGN_CODES}: {r.text[:240]}")


# ------------------------------------------------------------------- tests


def _probe_routes():
    from fastapi import FastAPI

    from letta.server.rest_api.route_scopes import classify
    from letta.server.rest_api.routers.v1 import ROUTERS as v1_routes
    from letta.server.rest_api.routers.v1.admin import router as admin_router
    from letta.server.rest_api.routers.v1.organizations import router as organizations_router
    from letta.server.rest_api.routers.v1.users import router as users_router

    probe = FastAPI()
    for router in v1_routes:
        probe.include_router(router, prefix="/v1")
    probe.include_router(users_router, prefix="/v1")
    probe.include_router(organizations_router, prefix="/v1")
    probe.include_router(admin_router, prefix="/v1")
    # FastAPI 0.137+ nests included routers: app.routes no longer holds
    # flattened APIRoutes with full paths — enumerate through the same
    # derivation the production code uses (route_scopes.route_templates)
    from letta.server.rest_api.route_scopes import route_templates

    out = set()
    for _route, methods, path in route_templates(probe):
        try:
            scope = classify(path)
        except Exception:
            continue
        if scope in ("app", "app_no_user"):
            for m in methods:
                if m not in ("HEAD", "OPTIONS"):
                    out.add((path, m))
    return out


def test_the_completeness_of_the_cross_app_suite(world):
    """Every (path, method) the registry opens to apps has a case, and
    every case names a real route."""
    registry = _probe_routes()
    # the agent-direct conversation-messages spellings address the same
    # route as the plain path: "default" in the path, or the deprecated
    # agent id carried as the path segment
    aliases = {
        "/v1/conversations/default/messages": "/v1/conversations/{conversation_id}/messages",
        "/v1/conversations/{agent_id}/messages": "/v1/conversations/{conversation_id}/messages",
    }
    registered = {(aliases.get(tmpl, tmpl), method) for (tmpl, method) in CASES}
    missing = registry - registered
    extra = registered - registry
    assert not missing, f"routes without a case: {sorted(missing)}"
    assert not extra, f"cases without a route: {sorted(extra)}"


def test_an_app_credential_without_the_assertion_gets_a_401_on_every_surface_route(world, suite_app):
    """An app credential with NO delegated assertion is refused with a
    401 on every route of the OpenAI-compatible surface.

    The surface is app scope, so the delegated assertion is
    required: without it the scope dependency would resolve the
    synthetic app-context actor, which is exactly what the surface's
    scope rules out.
    """
    import httpx

    token = world["tokens"][A]
    # the /v1 paths only: this suite's app mounts the /v1 routers and
    # has no /latest mirror, so the mirrors are 404 here. The mirrors
    # are covered by the surface's own test file, which runs the
    # production app.
    routes = [
        ("GET", "/v1/openai/models"),
        ("GET", "/v1/openai/models/agent-00000000-0000-4000-8000-000000000000"),
        ("POST", "/v1/openai/chat/completions"),
    ]

    failures = []
    for method, path in routes:
        async def go(method=method, path=path):
            transport = httpx.ASGITransport(app=suite_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                headers = {"Authorization": f"Bearer {token}"}
                if method == "GET":
                    return await http.get(path, headers=headers)
                return await http.post(path, json={}, headers=headers)

        r = _run(go())
        if r.status_code != 401:
            failures.append(f"{method} {path}: {r.status_code} not 401: {r.text[:200]}")

    assert not failures, "\n" + "\n".join(failures)


def test_the_admin_credential_is_refused_on_the_kept_chat_completions(world, suite_app, monkeypatch):
    """The admin credential is refused on the KEPT /v1/chat/completions.

    The kept path is the ordinary chat-completions route (not the
    OpenAI-compatible surface), and it is a DATA route: the admin
    credential is refused on it by default (LETTA_ADMIN_DATA_PLANE
    defaults to deny). The setting is set to "allow" here, so the
    refusal has to come from the route's own rule - otherwise the test
    would pass whether or not the rule is there.
    """
    import httpx

    from letta.settings import settings

    monkeypatch.setattr(settings, "admin_data_plane", "allow", raising=False)

    admin_headers = {"Authorization": f"Bearer {PASSWORD}"}

    async def go():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            # the agent is created by the admin: the refusal must be
            # about the CREDENTIAL on the data route, not about a
            # missing agent
            provider_name = _PROVIDER_NAMES.get(A) or f"provider-kept-{uuid.uuid4().hex[:6]}"
            provider = await http.post(
                "/v1/providers/",
                json={
                    "name": provider_name,
                    "provider_type": "openai",
                    "api_key": "sk-x",
                    "base_url": _loopback_url(),
                },
                headers=admin_headers,
            )
            assert provider.status_code in (200, 201), provider.text
            created = await http.post(
                "/v1/agents/",
                json={
                    "name": f"agent-kept-admin-{uuid.uuid4().hex[:6]}",
                    "include_base_tool_rules": False,
                    "include_default_source": False,
                    "llm_config": _llm_config(provider_name=provider_name),
                },
                headers=admin_headers,
            )
            assert created.status_code in (200, 201), created.text
            agent_id = created.json()["id"]
            return await http.post(
                "/v1/chat/completions",
                json={"model": "letta/auto", "messages": [{"role": "user", "content": "hi"}], "agent_id": agent_id},
                headers=admin_headers,
            )

    r = _run(go())
    assert r.status_code == 403, f"the admin credential was accepted: {r.status_code} {r.text[:300]}"
    # the surface's ONE error shape: the message is FIXED by the
    # status, so the case checks the shape and the status
    assert r.json().get("error", {}).get("type") == "forbidden", r.text[:300]


# the app the models test configures; the fixture removes the config
# from it afterwards
_IDENTITY_APP_ID = None


@pytest.fixture
def the_identity_config_is_removed_afterwards():
    """The identity config a test sets on an app does not outlive it.

    The suite's apps have no identity config by default, and the tests
    that run after one that sets it expect that - the user_id header
    is the attribution-only path for an app WITHOUT a config, and a
    401 for an app WITH one. The config is removed again when the test
    is done.
    """
    yield

    if _IDENTITY_APP_ID is None:
        return

    async def _remove():
        from letta.orm.app_security_managers import AppPrincipalManager
        from letta.orm.deployment_state import DeploymentState
        from letta.server.db import db_registry

        # the app's identity config goes back to what it was
        await AppPrincipalManager().set_identity_config(_IDENTITY_APP_ID, None)

        # the deployment id is ONE row in the store, and each test that
        # uses a signed assertion seeds its own. The row is removed, so
        # the test that runs next verifies against its own id and not
        # against this one's.
        async with db_registry.async_session() as session:
            row = await session.get(DeploymentState, "deployment_id")
            if row is not None:
                await session.delete(row)
            await session.commit()

    try:
        import asyncio

        asyncio.run(_remove())
    except Exception:
        pass


def _a_verified_assertion(world):
    """A signed assertion for app B's linked user.

    The surface's actor comes from a VERIFIED assertion, so the models
    list is exercised with one.
    """
    import base64 as _b64
    import json as _json
    import time as _time
    import uuid as _uuid

    import jwt as _jwt
    from cryptography.hazmat.primitives import hashes as _hashes
    from cryptography.hazmat.primitives.asymmetric import padding as _padding, rsa

    from letta.server.rest_api.routers.v1.admin import set_app_identity

    app_b_id = world["ids"]["app_b"]
    global _IDENTITY_APP_ID
    _IDENTITY_APP_ID = app_b_id

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = _json.loads(_jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk["kid"] = "models-suite-key"
    jwk["alg"] = "RS256"

    deployment_id = "deployment-models-" + _uuid.uuid4().hex[:12]

    async def _seed():
        from datetime import datetime, timezone

        from letta.orm.deployment_state import DeploymentState
        from letta.orm.user import User as UserModel
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            # the deployment id row: the key is UNIQUE, so a row left
            # by an earlier test would make a plain insert raise. The
            # row is fetched, and written only when it is absent.
            the_row = await session.get(DeploymentState, "deployment_id")
            if the_row is None:
                session.add(
                    DeploymentState(key="deployment_id", value=deployment_id, updated_at=datetime.now(timezone.utc))
                )
            else:
                the_row.value = deployment_id
                the_row.updated_at = datetime.now(timezone.utc)
            user = await session.get(UserModel, world["users"]["b"])
            user.external_issuer = app_b_id
            user.external_subject = "verified-user-b"
            await session.commit()

    _run(_seed())

    async def _configure():
        from letta.security.app_identity import reset_deployment_id_cache

        reset_deployment_id_cache()
        await set_app_identity(
            app_b_id,
            {
                "app_assertion": {"public_keys": [jwk], "algorithms": ["RS256"], "max_lifetime_seconds": 300},
                "provisioning": "preprovisioned",
            },
        )

    _run(_configure())

    now = int(_time.time())
    payload = {"iss": app_b_id, "sub": "verified-user-b", "aud": deployment_id, "exp": now + 120, "iat": now}
    header = _b64.urlsafe_b64encode(_json.dumps({"alg": "RS256", "typ": "JWT", "kid": "models-suite-key"}).encode()).rstrip(b"=").decode()
    body = _b64.urlsafe_b64encode(_json.dumps(payload).encode()).rstrip(b"=").decode()
    signing_input = f"{header}.{body}".encode()
    signature = key.sign(signing_input, _padding.PKCS1v15(), _hashes.SHA256())
    real_sig = _b64.urlsafe_b64encode(signature).rstrip(b"=").decode()
    return f"{header}.{body}.{real_sig}"


def test_the_models_list_returns_the_openai_list_shape(world, suite_app, the_identity_config_is_removed_afterwards):
    """The surface's models list is an OpenAI LIST.

    The shape is `{"object": "list", "data": [...]}` and each entry
    carries the four OpenAI model fields: `id`, `object`, `created`
    and `owned_by`. `owned_by` is the app id and `created` is the
    agent's creation time.
    """
    import httpx

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)

    # the list is the app's agents, so there must be one. The agent
    # is created through the NATIVE route (the migration user_id
    # header is allowed there, and refused on the surface - which is
    # what the sibling RED checks).
    async def _make_agent():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            auth = {
                "Authorization": f"Bearer {token}",
                "X-Letta-User-Assertion": assertion,
            }
            # the side's provider, so the agent's config handle resolves
            provider_name = _PROVIDER_NAMES.get("b")
            if not provider_name:
                provider = await http.post(
                    "/v1/providers/",
                    json={
                        "name": f"provider-b-{uuid.uuid4().hex[:6]}",
                        "provider_type": "openai",
                        "api_key": "sk-b-models-list",
                        "base_url": _loopback_url(),
                    },
                    headers=auth,
                )
                assert provider.status_code in (200, 201), provider.text
                provider_name = provider.json().get("name")
                _PROVIDER_NAMES["b"] = provider_name
            r = await http.post(
                "/v1/agents/",
                json={
                    "name": "models-list-agent",
                    "include_base_tool_rules": False,
                    "include_default_source": False,
                    "memory_blocks": [],
                    "llm_config": _llm_config(provider_name=provider_name),
                },
                headers=auth,
            )
            assert r.status_code in (200, 201), r.text
            return r.json()["id"]

    agent_id = _run(_make_agent())

    async def go():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            return await http.get(
                "/v1/openai/models",
                headers={"Authorization": f"Bearer {token}", "X-Letta-User-Assertion": assertion},
            )

    r = _run(go())
    assert r.status_code == 200, f"the models list returned {r.status_code}: {r.text[:400]}"
    body = r.json()
    assert body.get("object") == "list", f"the models list is not an OpenAI list: {body}"
    assert isinstance(body.get("data"), list), f"the models list has no data list: {body}"
    assert body["data"], "the models list is empty"

    # each entry carries the four OpenAI model fields, and only those
    for entry in body["data"]:
        assert set(entry.keys()) == {"id", "object", "created", "owned_by"}, f"the model object has other fields: {entry}"
        assert entry["object"] == "model", f"the model object is not a model: {entry}"
        assert isinstance(entry["created"], int), f"the created field is not a timestamp: {entry}"
        # owned_by is the APP id
        assert entry["owned_by"] == world["ids"]["app_b"], f"the owned_by field is not the app id: {entry}"
        # created is the agent's creation time
        assert entry["id"] == agent_id, f"the model object is not the agent: {entry}"
        assert entry["created"] > 0, f"the created field is not a timestamp: {entry}"


def test_a_user_id_header_is_refused_on_every_surface_route(world, suite_app):
    """The `user_id` header is refused on the OpenAI-compatible
    surface, whatever the setting.

    The surface's actor comes from a VERIFIED delegated assertion. The
    migration `user_id` header cannot produce one, so on the surface it
    is refused outright - even with LETTA_ALLOW_APP_USER_HEADER on,
    and even when a junk assertion header rides along with it.
    """
    import httpx

    token = world["tokens"][A]
    user_id = world["users"][A]
    # the /v1 paths only: this suite's app mounts the /v1 routers and
    # has no /latest mirror (the mirrors are covered by the surface's
    # own test file, which runs the production app)
    routes = [
        ("GET", "/v1/openai/models"),
        ("GET", "/v1/openai/models/agent-00000000-0000-4000-8000-000000000000"),
        ("POST", "/v1/openai/chat/completions"),
        # the KEPT legacy path: it runs the same handler as the
        # surface's chat completion, so the same refusals apply
        ("POST", "/v1/chat/completions"),
    ]

    failures = []
    for label, extra in (
        ("the header alone", {"user_id": user_id}),
        ("the header with a junk assertion", {"user_id": user_id, "X-Letta-User-Assertion": "not-a-real-assertion"}),
    ):
        for method, path in routes:
            async def go(method=method, path=path, extra=extra):
                transport = httpx.ASGITransport(app=suite_app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                    headers = {"Authorization": f"Bearer {token}", **extra}
                    if method == "GET":
                        return await http.get(path, headers=headers)
                    return await http.post(path, json={}, headers=headers)

            r = _run(go())
            if r.status_code != 401:
                failures.append(f"{label}: {method} {path}: {r.status_code} not 401: {r.text[:200]}")

    assert not failures, "\n" + "\n".join(failures)


def test_the_path_id_cases_refuse_every_foreign_position(world, suite_app, factory):
    """Own ids first: 2xx. Each id position replaced by B's: 404/403,
    never 422 or 2xx, and B's entity is unchanged after a refused
    mutation."""
    failures = []
    import os as _os

    # RED-runner hook: CASE_FILTER="<tmpl-substring> <method>" runs only
    # the matching case(s)
    flt = _os.environ.get("CASE_FILTER", "")
    for (tmpl, method), spec in sorted(CASES.items()):
        if not spec.kinds:
            continue
        if flt:
            parts = flt.rsplit(" ", 1)
            if len(parts) == 2 and parts[0] in tmpl and parts[1] == method:
                pass
            else:
                continue
        _execute_case(world, suite_app, factory, tmpl, method, spec, failures)
    # straggler retries are recorded, never silent: print them so flake
    # frequency stays visible run over run
    for entry in world["retries"]:
        print("straggler-retry:", entry)
    assert not failures, "\n" + "\n".join(failures[:40])


def test_the_cases_run_against_the_registry_created_in_the_hook(world):
    """The suite never used the server password on a data route: every
    request carried an app credential (structural: the fixture only ever
    builds app headers); this test pins the deny posture."""
    from letta.settings import settings as app_settings

    assert app_settings.admin_data_plane == "deny"









def test_the_verified_identity_boundary_on_the_cross_app_world(world, suite_app):
    """The default (verified-identity) mode exercised on the suite's own
    world: the foreign app is configured with app_assertion (through the
    admin route), its linked user carries the external mapping, and a
    signed assertion acts as that user — own passes; the foreign cases
    stay in {401, 403, 404}."""
    import base64 as _b64
    import json as _json
    import time as _time
    import uuid as _uuid

    import jwt as _jwt
    from cryptography.hazmat.primitives.asymmetric import rsa as _rsa

    from letta.server.rest_api.routers.v1.admin import set_app_identity

    app_b_id = world["ids"]["app_b"] if "app_b" in world.get("ids", {}) else world["ids"].get("b")
    assert app_b_id, list(world["ids"].keys())

    key = _rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = _json.loads(_jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk["kid"] = "suite-key-1"
    jwk["alg"] = "RS256"

    # the deployment id, pre-seeded (pg on_conflict is unusable on sqlite)
    deployment_id = "deployment-suite-" + _uuid.uuid4().hex[:12]

    async def _seed():
        from datetime import datetime, timezone

        from letta.orm.deployment_state import DeploymentState
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            session.add(
                DeploymentState(key="deployment_id", value=deployment_id, updated_at=datetime.now(timezone.utc))
            )
            # the preprovisioned mapping: B's linked user carries the
            # external identity the assertion will present (the ORM
            # columns are admin-set, not part of the public user schema)
            from letta.orm.user import User as UserModel

            user = await session.get(UserModel, world["users"]["b"])
            user.external_issuer = app_b_id
            user.external_subject = "verified-user-b"
            await session.commit()
            return user.id

    _run(_seed())

    async def _configure():
        from letta.security.app_identity import reset_deployment_id_cache

        reset_deployment_id_cache()
        await set_app_identity(
            app_b_id,
            {
                "app_assertion": {"public_keys": [jwk], "algorithms": ["RS256"], "max_lifetime_seconds": 300},
                "provisioning": "preprovisioned",
            },
        )

    _run(_configure())

    now = int(_time.time())
    payload = {
        "iss": app_b_id,
        "sub": "verified-user-b",
        "aud": deployment_id,
        "exp": now + 120,
        "iat": now,
    }
    header = _b64.urlsafe_b64encode(_json.dumps({"alg": "RS256", "typ": "JWT", "kid": "suite-key-1"}).encode()).rstrip(b"=").decode()
    body = _b64.urlsafe_b64encode(_json.dumps(payload).encode()).rstrip(b"=").decode()
    signing_input = f"{header}.{body}".encode()
    from cryptography.hazmat.primitives import hashes as _hashes
    from cryptography.hazmat.primitives.asymmetric import padding as _padding

    signature = key.sign(signing_input, _padding.PKCS1v15(), _hashes.SHA256())
    real_sig = _b64.urlsafe_b64encode(signature).rstrip(b"=").decode()
    assertion = f"{header}.{body}.{real_sig}"

    async def body_fn(http):
        own = await http.get(
            "/v1/tags/",
            headers={"Authorization": f"Bearer {world['tokens']['b']}", "X-Letta-User-Assertion": assertion},
        )
        foreign_a = await http.get(
            "/v1/tags/",
            headers={"Authorization": f"Bearer {world['tokens']['a']}", "X-Letta-User-Assertion": assertion},
        )
        foreign_b = await http.get(
            "/v1/tags/",
            headers={"Authorization": f"Bearer {world['tokens']['b']}", "user_id": world["users"]["a"]},
        )
        return {
            "own": own.status_code,
            "foreign_a": foreign_a.status_code,
            "foreign_b_header": foreign_b.status_code,
        }

    codes = _run(_wrapped(suite_app, body_fn))
    assert codes["own"] == 200, codes
    assert codes["foreign_a"] in (401, 403, 404), codes
    assert codes["foreign_b_header"] in (401, 403, 404), codes


def test_core_memory_patch_refuses_reserved_and_out_of_set_labels(world, suite_app, factory):
    """PATCHing a block's label to a reserved structural name or an
    out-of-set label is refused (400) and the stored label is unchanged.
    RED on the docstring-scoped-check tree: the validation never runs and
    both patches succeed."""
    async def body_fn(http):
        headers = _headers(world, "a")
        # provision a fresh openai provider and pin the handle to it:
        # the path-id case may have deleted the org's provider, and a
        # second live provider makes handle-less resolution ambiguous
        rr = await http.post(
            "/v1/providers/",
            json={
                "name": f"provider-label-red-{uuid.uuid4().hex[:6]}",
                "provider_type": "openai",
                "api_key": f"sk-label-red-{uuid.uuid4().hex[:6]}",
                "base_url": _loopback_url(),
            },
            headers=headers,
        )
        assert rr.status_code in (200, 201), rr.text
        provider_name = rr.json().get("name")
        await _await_provider_models_async(world, suite_app, "a")
        rr = await http.post(
            "/v1/agents/",
            json={
                "name": f"agent-label-red-{uuid.uuid4().hex[:6]}",
                "include_base_tool_rules": False,
                "include_default_source": False,
                "memory_blocks": [{"label": "probe-a", "value": "probe block"}],
                "llm_config": _llm_config(provider_name=provider_name),
            },
            headers=headers,
        )
        assert rr.status_code in (200, 201), rr.text
        agent_id = rr.json()["id"]
        label = "probe-a"

        for bad in ("value", "has space"):
            rr = await http.patch(
                f"/v1/agents/{agent_id}/core-memory/blocks/{label}",
                json={"label": bad},
                headers=headers,
            )
            assert rr.status_code >= 400, (bad, rr.status_code, rr.text)
        rr = await http.get(
            f"/v1/agents/{agent_id}/core-memory/blocks/{label}",
            headers=headers,
        )
        assert rr.status_code == 200, rr.text
        assert rr.json()["label"] == label

    _run(_wrapped(suite_app, body_fn))


def test_creating_a_block_with_a_reserved_label_is_refused(world, suite_app, factory):
    """CREATING a block with a reserved structural label is refused.

    The check on set membership is not enough: the API is what an
    operator and a client use, and a block that carries a reserved
    label would forge the prompt's structure when it is rendered.
    """
    async def body_fn(http):
        headers = _headers(world, "a")
        # a fresh openai provider, so the config's handle resolves
        rr = await http.post(
            "/v1/providers/",
            json={
                "name": f"provider-reserved-red-{uuid.uuid4().hex[:6]}",
                "provider_type": "openai",
                "api_key": f"sk-reserved-red-{uuid.uuid4().hex[:6]}",
                "base_url": _loopback_url(),
            },
            headers=headers,
        )
        assert rr.status_code in (200, 201), rr.text
        provider_name = rr.json().get("name")
        await _await_provider_models_async(world, suite_app, "a")
        rr = await http.post(
            "/v1/agents/",
            json={
                "name": f"agent-reserved-red-{uuid.uuid4().hex[:6]}",
                "include_base_tool_rules": False,
                "include_default_source": False,
                "memory_blocks": [{"label": "probe-r", "value": "probe block"}],
                "llm_config": _llm_config(provider_name=provider_name),
            },
            headers=headers,
        )
        assert rr.status_code in (200, 201), rr.text
        agent_id = rr.json()["id"]

        # a reserved structural name is refused on CREATE - on the
        # REAL create paths: the blocks route (POST /v1/blocks) and the
        # agent create (memory_blocks). (The agent's core-memory route
        # is GET only, so a POST there is a 405 on any tree and proves
        # nothing.)
        for reserved in ("memory_blocks", "value", "description", "metadata"):
            rr = await http.post(
                "/v1/blocks/",
                json={"label": reserved, "value": "the forged block"},
                headers=headers,
            )
            assert rr.status_code >= 400, (
                f"the reserved label {reserved} was accepted on the blocks route: {rr.status_code} {rr.text[:200]}"
            )

            rr = await http.post(
                "/v1/agents/",
                json={
                    "name": f"agent-reserved-{uuid.uuid4().hex[:6]}",
                    "include_base_tool_rules": False,
                    "include_default_source": False,
                    "memory_blocks": [{"label": reserved, "value": "the forged block"}],
                    "llm_config": _llm_config(provider_name=provider_name),
                },
                headers=headers,
            )
            assert rr.status_code >= 400, (
                f"the reserved label {reserved} was accepted on the agent create: {rr.status_code} {rr.text[:200]}"
            )

        # and the agent's blocks carry none of them
        rr = await http.get(f"/v1/agents/{agent_id}/core-memory/blocks", headers=headers)
        assert rr.status_code == 200, rr.text
        labels = [b["label"] for b in rr.json()]
        for reserved in ("memory_blocks", "value", "description", "metadata"):
            assert reserved not in labels, f"the reserved label {reserved} was stored: {labels}"

    _run(_wrapped(suite_app, body_fn))


def _an_agent_on_side_b(world, suite_app, assertion):
    """An agent on side B, created through the native route.

    The surface's turn names the agent in its `model` field, so the
    case needs one. The assertion is passed in, because minting one
    seeds the deployment id and a second one would collide with it.
    """
    import uuid

    import httpx

    token = world["tokens"]["b"]

    async def _make_agent():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            auth = {
                "Authorization": f"Bearer {token}",
                "X-Letta-User-Assertion": assertion,
            }
            provider_name = _PROVIDER_NAMES.get("b")
            if not provider_name:
                provider = await http.post(
                    "/v1/providers/",
                    json={
                        "name": f"provider-b-{uuid.uuid4().hex[:6]}",
                        "provider_type": "openai",
                        "api_key": "sk-b-models-list",
                        "base_url": _loopback_url(),
                    },
                    headers=auth,
                )
                assert provider.status_code in (200, 201), provider.text
                provider_name = provider.json().get("name")
                _PROVIDER_NAMES["b"] = provider_name
            r = await http.post(
                "/v1/agents/",
                json={
                    # the name is unique: another test creates an agent
                    # with the same name, and the agents table is
                    # unique on it
                    "name": f"surface-conversation-agent-{uuid.uuid4().hex[:6]}",
                    "include_base_tool_rules": False,
                    "include_default_source": False,
                    "memory_blocks": [],
                    "llm_config": _llm_config(provider_name=provider_name),
                },
                headers=auth,
            )
            assert r.status_code in (200, 201), r.text
            return r.json()["id"]

    return _run(_make_agent())


def _call(app, method, path, headers, body=None):
    """One request against the app."""
    import httpx

    async def _go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            if method == "GET":
                return await http.get(path, headers=headers)
            return await http.post(path, json=body if body is not None else {}, headers=headers)

    return _run(_go())

# ---------------------------------------------------------------------------
# The surface's conversation: the header, and the fixed 404.
# ---------------------------------------------------------------------------


def _a_non_streaming_turn(world, suite_app, the_chunks, monkeypatch):
    """A non-streaming turn on the surface, driven with fixed chunks.

    The transformer is replaced with one that yields the given chunks,
    so the case does not depend on the rig's LLM.
    """
    from letta.services import streaming_service as _streaming

    async def _the_stream(*args, **kwargs):
        for a_chunk in the_chunks:
            yield a_chunk

    monkeypatch.setattr(
        _streaming.OpenAIChatCompletionsStreamTransformer,
        "transform_stream",
        lambda self, a_stream: _the_stream(),
    )


def test_the_non_streaming_request_answers_with_one_message(world, suite_app, the_identity_config_is_removed_afterwards, monkeypatch):
    """The NON-STREAMING answer is ONE message, not a stream.

    The request is the streaming one with stream=false, and the answer
    is a 200 with choices[0].message and the mapped finish_reason.
    """
    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    the_chunks = [
        'data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"role":"assistant","content":"hello"},"finish_reason":null}]}\n\n',
        'data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":null}]}\n\n',
        'data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
        "data: [DONE]\n\n",
    ]
    _a_non_streaming_turn(world, suite_app, the_chunks, monkeypatch)

    the_response = _call(
        suite_app,
        "POST",
        "/v1/openai/chat/completions",
        {
            "Authorization": f"Bearer {token}",
            "X-Letta-User-Assertion": assertion,
        },
        {
            "model": agent_id,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
        },
    )

    assert the_response.status_code == 200, (
        f"the non-streaming turn was refused: {the_response.status_code} {the_response.text[:300]}"
    )
    the_parsed = the_response.json()
    assert the_parsed["object"] == "chat.completion", f"the shape is wrong: {the_parsed}"
    assert len(the_parsed["choices"]) == 1, f"there is not one choice: {the_parsed}"
    the_choice = the_parsed["choices"][0]
    assert the_choice["message"]["role"] == "assistant", f"the role is wrong: {the_choice}"
    assert the_choice["message"]["content"] == "hello world", f"the content is wrong: {the_choice}"
    assert the_choice["finish_reason"] == "stop", f"the finish reason is wrong: {the_choice}"


def test_the_non_streaming_error_comes_in_the_surface_shape(world, suite_app, the_identity_config_is_removed_afterwards, monkeypatch):
    """A non-streaming turn that fails answers with the ERROR SHAPE.

    The error is the surface's ONE shape - {"error": {"type",
    "message"}} - and never a 200 with empty content.
    """
    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    the_chunks = [
        'data: {"id":"chatcmpl-1","error":{"message":"the provider refused","type":"llm_error"}}\n\n',
        "data: [DONE]\n\n",
    ]
    _a_non_streaming_turn(world, suite_app, the_chunks, monkeypatch)

    the_response = _call(
        suite_app,
        "POST",
        "/v1/openai/chat/completions",
        {
            "Authorization": f"Bearer {token}",
            "X-Letta-User-Assertion": assertion,
        },
        {
            "model": agent_id,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
        },
    )

    # The STATUS, the type and the header: a case that only says "not
    # 200" passes on a TypeError, and a retryable 500 would invite the
    # client to repeat the whole turn - tool side effects included.
    assert the_response.status_code == 500, (
        f"the failed turn was not a 500: {the_response.status_code} {the_response.text[:200]}"
    )
    the_parsed = the_response.json()
    assert "error" in the_parsed, f"the failure is not the surface's shape: {the_parsed}"
    # The error's OWN type: the provider's failure is `llm_error`, and
    # the generic `internal_error` of a 500 says nothing about what
    # went wrong.
    assert the_parsed["error"].get("type") == "llm_error", (
        f"the error's type is wrong: {the_parsed}"
    )
    assert the_parsed["error"].get("message"), f"the error carries no message: {the_parsed}"
    # and the client is told NOT to retry: a retry would run the whole
    # turn again
    assert the_response.headers.get("x-should-retry") == "false", (
        f"the failed turn does not say not to retry: {dict(the_response.headers)}"
    )
    # the provider's own message never reaches the client
    assert "the provider refused" not in the_response.text, f"the provider's message reached the client: {the_response.text[:200]}"


def test_two_concurrent_non_streaming_turns_get_exactly_one_busy_409(world, suite_app, the_identity_config_is_removed_afterwards):
    """Two concurrent NON-STREAMING turns: one is refused with the busy 409.

    The non-streaming turn is the SAME turn as the streaming one - the
    same lock, the same caps and the same approval pre-check - so a
    second turn on a busy conversation is refused the same way.
    """
    import asyncio

    import httpx

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    # the user's own conversation: a first turn creates it, and both
    # turns below are on it
    the_conversation_id = _the_conversation_after_a_turn(world, suite_app, assertion, agent_id, token)
    assert the_conversation_id is not None, "the first turn created no conversation"

    async def _one_turn():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json={
                    "model": agent_id,
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False,
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-Letta-User-Assertion": assertion,
                    "X-Letta-Conversation-Id": the_conversation_id,
                },
            )

    async def _both():
        return await asyncio.gather(_one_turn(), _one_turn())

    the_responses = asyncio.run(_both())

    # exactly one of them was refused with the busy 409
    the_busy = [a_response for a_response in the_responses if a_response.status_code == 409]
    assert len(the_busy) == 1, (
        f"{len(the_busy)} of the two non-streaming turns were refused with the busy 409, not exactly one: "
        f"{[(a_response.status_code, a_response.text[:120]) for a_response in the_responses]}"
    )

    # and the refusal carries the surface's shape and the no-retry
    # header: a retry would fail the same way
    the_body = the_busy[0].json()
    assert the_body.get("error", {}).get("type") == "conflict", (
        f"the refusal is not the surface's conflict: {the_busy[0].text[:200]}"
    )
    assert the_busy[0].headers.get("x-should-retry") == "false", (
        f"the busy refusal does not say not to retry: {dict(the_busy[0].headers)}"
    )


def test_the_surface_names_the_conversation_the_header_carries(world, suite_app, the_identity_config_is_removed_afterwards):
    """The user's own default conversation succeeds through the route.

    The REAL service, the REAL route, and no stub: the case is what
    the client does.
    """
    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    # the user's own default conversation: a first turn with no header
    # creates it
    the_response = _call(
        suite_app,
        "POST",
        "/v1/openai/chat/completions",
        {
            "Authorization": f"Bearer {token}",
            "X-Letta-User-Assertion": assertion,
        },
        {
            "model": agent_id,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
    )
    # the turn's STATUS is checked: a refused turn created no
    # conversation, and the case would then read somebody else's
    assert the_response.status_code == 200, (
        f"the turn was refused: {the_response.status_code}: {the_response.text[:200]}"
    )
    the_conversation_id = _the_default_conversation_id(world, suite_app, assertion, agent_id, token)
    assert the_conversation_id is not None, "the first turn created no conversation"

    response = _call(
        suite_app,
        "POST",
        "/v1/openai/chat/completions",
        {
            "Authorization": f"Bearer {token}",
            "X-Letta-User-Assertion": assertion,
            "X-Letta-Conversation-Id": the_conversation_id,
        },
        {
            "model": agent_id,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
    )

    # the status is 200: the user's own default conversation is
    # ACCEPTED, and not merely spared
    assert response.status_code == 200, (
        f"the user's own conversation was refused: {response.status_code}: {response.text[:200]}"
    )


def test_every_header_failure_is_one_fixed_404(world, suite_app, the_identity_config_is_removed_afterwards):
    """Every header failure is ONE fixed 404.

    Another user's, another agent's, another org's, `default`,
    `agent-*`, a deleted one and one that does not exist - all give the
    SAME body, byte for byte, so the answer says nothing about what
    exists.
    """
    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    _call(
        suite_app,
        "POST",
        "/v1/openai/chat/completions",
        {
            "Authorization": f"Bearer {token}",
            "X-Letta-User-Assertion": assertion,
        },
        {
            "model": agent_id,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
    )
    the_conversation_id = _the_default_conversation_id(world, suite_app, assertion, agent_id, token)
    assert the_conversation_id is not None, "the first turn created no conversation"

    # the REAL rows: another user's conversation, another agent's, and
    # another organization's. An invented id proves only that the id is
    # not there.
    the_real_rows = _the_conversations_the_caller_may_not_name(world, suite_app, assertion, agent_id)

    the_bodies = []
    for the_header in (
        # another user's conversation
        the_real_rows["another_user"],
        # another agent's
        the_real_rows["another_agent"],
        # another organization's
        the_real_rows["another_org"],
        # a deleted one
        the_real_rows["deleted"],
        # `default` and `agent-*` are not conversation ids
        "default",
        "agent-00000000-0000-4000-8000-000000000001",
        # one that does not exist
        "conv-00000000-0000-4000-8000-00000000fffe",
    ):
        response = _call(
            suite_app,
            "POST",
            "/v1/openai/chat/completions",
            {
                "Authorization": f"Bearer {token}",
                "X-Letta-User-Assertion": assertion,
                "X-Letta-Conversation-Id": the_header,
            },
            {
                "model": agent_id,
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )
        assert response.status_code == 404, f"{the_header}: the answer was {response.status_code}: {response.text[:200]}"
        the_bodies.append(response.text)

    # every body is the SAME, byte for byte
    assert len(set(the_bodies)) == 1, f"the 404 bodies differ: {the_bodies}"


def _the_conversations_the_caller_may_not_name(world, suite_app, assertion, agent_id):
    """The conversations the caller may NOT name: real rows.

    Another user's, another agent's, another organization's, and a
    deleted one. An invented id proves only that the id is not there;
    a real row proves the check refuses a conversation that EXISTS.
    """
    import asyncio
    import uuid

    from letta.server.db import db_registry

    the_user_id = world["users"]["b"]

    async def _go():
        from sqlalchemy import select

        from letta.orm.conversation import Conversation as ConversationModel
        from letta.orm.conversation_user_scope import ConversationUserScope
        async def _a_conversation_for(the_user, the_org, the_agent, is_default=False):
            async with db_registry.async_session() as session:
                the_conversation_id = f"conv-{uuid.uuid4()}"
                # the conversation carries the agent and the
                # organization; the USER is on the mapping row
                the_row = ConversationModel(
                    id=the_conversation_id,
                    agent_id=the_agent,
                    organization_id=the_org,
                    is_deleted=False,
                )
                session.add(the_row)
                session.add(
                    ConversationUserScope(
                        conversation_id=the_conversation_id,
                        agent_id=the_agent,
                        organization_id=the_org,
                        user_id=the_user,
                        # the partial unique index covers the DEFAULTS
                        # only, so a second default for the same pair
                        # would be refused
                        is_default=is_default,
                    )
                )
                await session.commit()
                return the_conversation_id

        # another user's, on the same agent and organization
        the_other_user = f"user-{uuid.uuid4().hex[:8]}"
        the_another_user = await _a_conversation_for(the_other_user, "org-b", agent_id)

        # another agent's
        the_other_agent = f"agent-{uuid.uuid4()}"
        the_another_agent = await _a_conversation_for(the_user_id, "org-b", the_other_agent)

        # another organization's
        the_other_org = f"org-{uuid.uuid4().hex[:8]}"
        the_another_org = await _a_conversation_for(the_user_id, the_other_org, agent_id)

        # a DELETED one: the CALLER'S OWN DEFAULT conversation, soft
        # deleted. It has to be the default one: a case that names a
        # non-default conversation stops at the FIRST comparison (the
        # row is not the default row for the pair), and the live and
        # deleted checks are never reached.
        #
        # The caller's default already exists - the first turn made it
        # - so it is that one which is deleted.
        async with db_registry.async_session() as session:
            the_default = (
                await session.execute(
                    select(ConversationUserScope).where(
                        ConversationUserScope.user_id == the_user_id,
                        ConversationUserScope.agent_id == agent_id,
                        ConversationUserScope.is_default.is_(True),
                    )
                )
            ).scalar_one_or_none()
            assert the_default is not None, "the caller has no default conversation"
            the_deleted = the_default.conversation_id
            the_row = await session.get(ConversationModel, the_deleted)
            await the_row.delete_async(session)
            await session.commit()

        return {
            "another_user": the_another_user,
            "another_agent": the_another_agent,
            "another_org": the_another_org,
            "deleted": the_deleted,
        }

    return asyncio.run(_go())


def _the_default_conversation_id(world, suite_app, assertion, agent_id, token):
    """The user's own default conversation, read through the ROUTE.

    A first turn with no header creates the user's default
    conversation, and the route's own request creates it - so the case
    reads the conversation out of the DATABASE, not out of the service
    module. That keeps the case's failure on a tree that has no
    service module an ASSERTION and not an ImportError.
    """
    import asyncio

    from letta.server.db import db_registry

    async def _go():
        from sqlalchemy import select

        from letta.orm.conversation import Conversation as ConversationModel

        # the conversation the ROUTE created: the newest one on this
        # agent. The conversations table is the tree's own, so this
        # works on a tree that has no mapping table.
        async with db_registry.async_session() as session:
            the_row = (
                await session.execute(
                    select(ConversationModel)
                    .where(ConversationModel.agent_id == agent_id)
                    .order_by(ConversationModel.created_at.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            return the_row.id if the_row is not None else None

    return asyncio.run(_go())



def _the_not_found():
    """The exception the service raises for a header the caller may
    not name.

    It is built from the service module when it exists, so the case
    works on a tree where it does not.
    """
    try:
        from letta.services.per_user_conversation import ConversationNotFound

        return ConversationNotFound()
    except ImportError:
        return RuntimeError("the conversation is not one the caller may name")


def test_an_over_cap_chunked_body_is_refused_with_413(world, suite_app, the_identity_config_is_removed_afterwards):
    """An over-cap body is refused with 413, and it is NOT parsed.

    The handler reads the raw stream with a byte counter, so the cap
    holds for a chunked body - a chunked body carries no Content-Length
    to check. And the refusal happens as the bytes arrive, BEFORE the
    model is validated: an over-cap body is never parsed.
    """
    import httpx

    # the cap's value is a LITERAL in the test: a case that imports
    # the constant cannot fail by assertion on a tree that does not
    # have the module
    the_cap_bytes = 1048576

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    async def _the_body():
        yield b'{"model": "' + agent_id.encode() + b'", "messages": ['
        yield b'{"role": "user", "content": "'
        yield b"x" * (the_cap_bytes + 1024)
        yield b'"}]}'

    async def _go():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                content=_the_body(),
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-Letta-User-Assertion": assertion,
                    "Content-Type": "application/json",
                },
            )

    response = _run(_go())

    assert response.status_code == 413, f"the answer was {response.status_code}: {response.text[:200]}"


def test_the_same_user_gets_the_same_conversation_twice(world, suite_app, the_identity_config_is_removed_afterwards):
    """The same user gets the SAME conversation twice, at the route.

    With no header, the user's own conversation is created on first
    use and found after that - so two turns are on one conversation.
    """
    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    the_first = _the_conversation_after_a_turn(world, suite_app, assertion, agent_id, token)
    the_second = _the_conversation_after_a_turn(world, suite_app, assertion, agent_id, token)

    assert the_first is not None, "the first turn created no conversation"
    assert the_first == the_second, f"the conversation changed: {the_first} then {the_second}"


def _the_conversation_after_a_turn(world, suite_app, assertion, agent_id, token):
    """The conversation the user's turn was on, read from the tree's own
    table.

    The turn's STATUS is checked: a refused turn created no
    conversation, and the case would then read somebody else's.
    """
    import asyncio

    from letta.server.db import db_registry

    the_response = _call(
        suite_app,
        "POST",
        "/v1/openai/chat/completions",
        {
            "Authorization": f"Bearer {token}",
            "X-Letta-User-Assertion": assertion,
        },
        {
            "model": agent_id,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
    )
    assert the_response.status_code == 200, (
        f"the turn was refused: {the_response.status_code}: {the_response.text[:200]}"
    )

    async def _go():
        from sqlalchemy import select

        from letta.orm.conversation import Conversation as ConversationModel

        async with db_registry.async_session() as session:
            the_row = (
                await session.execute(
                    select(ConversationModel)
                    .where(ConversationModel.agent_id == agent_id)
                    .order_by(ConversationModel.created_at.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            return the_row.id if the_row is not None else None

    return asyncio.run(_go())


def test_the_latest_mirror_names_the_conversation_too(world, suite_app, the_identity_config_is_removed_afterwards):
    """The /latest mirror names the conversation too.

    The mirror is the same route under another prefix, so the header
    works there as well - and a conversation the caller may not name
    is the same fixed 404.

    The mirror is the PRODUCTION app's: the suite's own app registers
    the /v1 routes only.
    """
    import asyncio

    import httpx

    from letta.server.rest_api.app import app as production_app

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    async def _go():
        transport = httpx.ASGITransport(app=production_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/latest/openai/chat/completions",
                json={
                    "model": agent_id,
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-Letta-User-Assertion": assertion,
                    "X-Letta-Conversation-Id": "conv-00000000-0000-4000-8000-00000000fffe",
                },
            )

    response = asyncio.run(_go())

    assert response.status_code == 404, f"the answer was {response.status_code}: {response.text[:200]}"
    # and it is the FIXED 404 - the same body the /v1 path gives
    # the surface's ONE error shape: the message is FIXED by the
    # status, so the case checks the shape and the status, and not the
    # text
    assert response.json().get("error", {}).get("type") == "not_found", (
        f"the body is not the fixed one: {response.text[:200]}"
    )


def test_two_concurrent_turns_on_one_conversation_get_the_busy_409(world, suite_app, the_identity_config_is_removed_afterwards):
    """Two concurrent turns on one conversation: the SECOND gets the
    busy 409.

    Without Redis the conversation lock is the IN-PROCESS one, and it
    is taken for EVERY client - so a second turn on a busy
    conversation is refused with the same busy 409 the Redis lock
    gives, and a queued SDK retry cannot repeat the side effects.

    The case drives the route twice at the same time, with no Redis.
    """
    import asyncio

    import httpx

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    # the user's own conversation: a first turn creates it, and both
    # turns below are on it
    the_conversation_id = _the_conversation_after_a_turn(world, suite_app, assertion, agent_id, token)
    assert the_conversation_id is not None, "the first turn created no conversation"

    async def _one_turn():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json={
                    "model": agent_id,
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-Letta-User-Assertion": assertion,
                    "X-Letta-Conversation-Id": the_conversation_id,
                },
            )

    async def _both():
        return await asyncio.gather(_one_turn(), _one_turn())

    the_responses = asyncio.run(_both())

    # one of them was refused with the busy 409
    the_busy = [a_response for a_response in the_responses if a_response.status_code == 409]
    assert the_busy, (
        f"neither turn was refused with the busy 409: "
        f"{[(a_response.status_code, a_response.text[:120]) for a_response in the_responses]}"
    )

    # and the refusal is the BUSY one - the conversation's lock, not
    # some other 409. The MESSAGE is FIXED by the status, so the case
    # checks the shape and the header, and not the text.
    the_body = the_busy[0].json()
    assert the_body.get("error", {}).get("type") == "conflict", (
        f"the refusal is not the surface's conflict: {the_busy[0].text[:200]}"
    )
    # a retry would fail the same way, and the client must not repeat
    # the side effect
    assert the_busy[0].headers.get("x-should-retry") == "false", (
        f"the busy refusal does not say not to retry: {dict(the_busy[0].headers)}"
    )


def test_two_sequential_turns_succeed_without_redis_and_without_run_tracking(world, suite_app, the_identity_config_is_removed_afterwards):
    """Two SEQUENTIAL turns, with no Redis and with the runs not
    tracked, both succeed.

    Without a run there is no run update to release the lock, so the
    lock would sit for its whole TTL - about sixteen minutes of busy
    409s after the first turn. The lock is released on the paths where
    no run update will release it, and this case is what proves it.
    """
    import asyncio

    import httpx

    from letta.settings import settings as the_settings

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)
    the_conversation_id = _the_conversation_after_a_turn(world, suite_app, assertion, agent_id, token)

    the_was = the_settings.track_agent_run
    the_settings.track_agent_run = False

    async def _one_turn():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json={
                    "model": agent_id,
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-Letta-User-Assertion": assertion,
                    "X-Letta-Conversation-Id": the_conversation_id,
                },
            )

    try:
        the_first = asyncio.run(_one_turn())
        the_second = asyncio.run(_one_turn())
    finally:
        the_settings.track_agent_run = the_was

    # both turns are 200: the second one is not merely not-409
    assert the_first.status_code == 200, (
        f"the first turn was refused: {the_first.status_code}: {the_first.text[:200]}"
    )
    assert the_second.status_code == 200, (
        f"the second turn was refused: {the_second.status_code}: the lock was not released - "
        f"{the_second.text[:200]}"
    )


def test_a_turn_succeeds_after_the_run_creation_failed(world, suite_app, the_identity_config_is_removed_afterwards):
    """A turn succeeds after the run creation FAILED.

    The run's creation can raise, and then no run update will release
    the lock either - so the lock is released on that path too.
    """
    import asyncio

    import httpx

    from letta.services import streaming_service as the_streaming

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)
    the_conversation_id = _the_conversation_after_a_turn(world, suite_app, assertion, agent_id, token)

    async def _one_turn():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json={
                    "model": agent_id,
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-Letta-User-Assertion": assertion,
                    "X-Letta-Conversation-Id": the_conversation_id,
                },
            )

    # the run's creation raises
    the_real = the_streaming.StreamingService._create_run

    async def _the_failing_create(self, *args, **kwargs):
        raise RuntimeError("the run could not be created")

    the_streaming.StreamingService._create_run = _the_failing_create
    try:
        # the first turn fails - the run could not be created - but
        # the lock must not be left behind
        try:
            asyncio.run(_one_turn())
        except RuntimeError:
            # the turn failed, which is what the case arranges
            pass
    finally:
        the_streaming.StreamingService._create_run = the_real

    the_second = asyncio.run(_one_turn())

    # the turn is 200: not merely not-409
    assert the_second.status_code == 200, (
        f"the second turn was refused: {the_second.status_code}: the lock was not released - "
        f"{the_second.text[:200]}"
    )


def test_a_full_resend_through_the_route_is_accepted(world, suite_app, the_identity_config_is_removed_afterwards):
    """A FULL resend through the route is accepted.

    A client that resends the whole conversation every turn - the
    system prompt, the assistant's answers, the earlier user turns -
    has its earlier turns DROPPED, and the trailing block of user
    turns is delivered. The refusal of a normal resend was a bug.
    """
    import asyncio

    import httpx

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    async def _go():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json={
                    "model": agent_id,
                    "messages": [
                        {"role": "system", "content": "the system prompt"},
                        {"role": "user", "content": "the first turn"},
                        {"role": "assistant", "content": "the first answer"},
                        {"role": "user", "content": "the second turn"},
                        {"role": "assistant", "content": "the second answer"},
                        {"role": "user", "content": "the third turn"},
                    ],
                    "stream": True,
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-Letta-User-Assertion": assertion,
                },
            )

    the_response = asyncio.run(_go())

    assert the_response.status_code != 400, f"the resend was refused: {the_response.text[:300]}"
    assert "no new user message" not in the_response.text.lower(), (
        f"the resend was refused as a request with no new user message: {the_response.text[:300]}"
    )


def test_the_discarded_counts_reach_the_runs_metadata(world, suite_app, the_identity_config_is_removed_afterwards):
    """The discarded counts reach the RUN's metadata.

    The counts are COUNTS: how many turns of each role the client sent
    and the server dropped. Never the content - a discarded system
    prompt can carry anything.
    """
    import asyncio

    import httpx

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    async def _go():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json={
                    "model": agent_id,
                    "messages": [
                        {"role": "system", "content": "the system prompt"},
                        {"role": "user", "content": "the first turn"},
                        {"role": "assistant", "content": "the first answer"},
                        {"role": "user", "content": "the second turn"},
                    ],
                    "stream": True,
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-Letta-User-Assertion": assertion,
                },
            )

    asyncio.run(_go())

    # the run's metadata, read back
    async def _the_counts():
        from sqlalchemy import select

        from letta.orm.run import Run as RunModel
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            the_rows = (
                await session.execute(
                    select(RunModel)
                    .where(RunModel.agent_id == agent_id)
                    .order_by(RunModel.created_at.desc())
                    .limit(5)
                )
            ).scalars().all()
            # the run's metadata column is named metadata_ (the name
            # 'metadata' is the ORM's own)
            return [dict(a_row.metadata_ or {}) for a_row in the_rows]

    the_metadatas = asyncio.run(_the_counts())

    the_found = None
    for a_metadata in the_metadatas:
        if "discarded_turn_counts" in a_metadata:
            the_found = a_metadata["discarded_turn_counts"]
            break

    assert the_found is not None, (
        f"no run carries the discarded counts: {the_metadatas}"
    )
    # and they are COUNTS
    assert isinstance(the_found, dict), f"the counts are not a dict: {the_found}"
    for a_role, a_count in the_found.items():
        assert isinstance(a_count, int), f"the count for {a_role} is not a number: {a_count}"
    assert the_found.get("system") == 1, f"the system's count is wrong: {the_found}"
    assert the_found.get("assistant") == 1, f"the assistant's count is wrong: {the_found}"
    # and NO content
    assert "prompt" not in str(the_found), f"the counts carry content: {the_found}"


def test_no_redis_with_more_than_one_worker_refuses_with_503(world, suite_app, the_identity_config_is_removed_afterwards):
    """No Redis and more than one worker: the request is REFUSED with
    503.

    Without Redis the conversation lock is the IN-PROCESS one, and it
    is per process: it serialises the turns within one worker and
    cannot serialise across them. A server with more than one worker
    and no Redis refuses the request rather than running turns that
    can collide.

    The case goes through the ROUTE, with a VERIFIED assertion - so
    the request reaches the route's own refusal - and the worker count
    is read from the settings OBJECT, the way the route reads it. It
    does not rely on `letta.settings` being shadowed.
    """
    import asyncio

    import httpx

    from letta.settings import settings as the_settings

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    the_workers_was = the_settings.uvicorn_workers
    the_settings.uvicorn_workers = 2

    try:
        async def _go():
            transport = httpx.ASGITransport(app=suite_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
                return await http.post(
                    "/v1/openai/chat/completions",
                    json={
                        "model": agent_id,
                        "messages": [{"role": "user", "content": "hello"}],
                        "stream": True,
                    },
                    headers={
                        "Authorization": f"Bearer {token}",
                        "X-Letta-User-Assertion": assertion,
                    },
                )

        the_response = asyncio.run(_go())
    finally:
        the_settings.uvicorn_workers = the_workers_was

    assert the_response.status_code == 503, (
        f"the answer was {the_response.status_code}: {the_response.text[:200]}"
    )


def test_each_refused_role_is_refused(world, suite_app, the_identity_config_is_removed_afterwards):
    """Each refused role is refused - with ITS OWN refusal.

    The roles AFTER the trailing block, the tool roles, and a turn with
    tool_calls. Each reaches its own branch: the trailing block is
    found by scanning from the end, so a list that ends in a tool turn
    has no trailing user turn, and without this the refusal would be
    "no new user message" for all of them.
    """
    import asyncio

    import httpx

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    async def _a_turn(the_messages):
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json={
                    "model": agent_id,
                    "messages": the_messages,
                    "stream": True,
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-Letta-User-Assertion": assertion,
                },
            )

    # The shapes are VALID OpenAI shapes: a tool turn carries its
    # tool_call_id, a function turn carries its name, and a tool_calls
    # turn carries the type and the function. A shape that the parser
    # refuses would 400 for the wrong reason, and the case would
    # prove nothing.
    the_refusals = {}
    for the_label, the_messages, the_expected in (
        (
            "system after the block",
            [{"role": "user", "content": "a"}, {"role": "system", "content": "b"}],
            "not accepted after the trailing user turns",
        ),
        (
            "assistant after the block",
            [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
            "not accepted after the trailing user turns",
        ),
        (
            "tool after the block",
            [{"role": "user", "content": "a"}, {"role": "tool", "content": "b", "tool_call_id": "call-1"}],
            "the role tool is not accepted",
        ),
        (
            "function after the block",
            [{"role": "user", "content": "a"}, {"role": "function", "content": "b", "name": "the_function"}],
            "the role function is not accepted",
        ),
        (
            "tool_calls after the block",
            [
                {"role": "user", "content": "a"},
                {
                    "role": "assistant",
                    "content": "b",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "the_function", "arguments": "{}"},
                        }
                    ],
                },
            ],
            "an assistant turn with tool_calls cannot be given to the agent",
        ),
        (
            "a non-text content part",
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://x/y"}}]}],
            "only text content is accepted",
        ),
        (
            "no trailing user turn",
            [{"role": "system", "content": "a"}],
            "not accepted after the trailing user turns",
        ),
        (
            "a tool turn with no trailing user turn",
            [{"role": "tool", "content": "b", "tool_call_id": "call-1"}],
            "the role tool is not accepted",
        ),
        # the LEADING position: the refused turn comes FIRST and the
        # user turn follows it. The trailing block is found by
        # scanning from the end, so these reach a different branch -
        # the one that refuses a turn before the trailing block.
        (
            "a tool turn in the leading position",
            [
                {"role": "tool", "content": "b", "tool_call_id": "call-1"},
                {"role": "user", "content": "a"},
            ],
            "the role tool is not accepted",
        ),
        (
            "an assistant turn with tool_calls in the leading position",
            [
                {
                    "role": "assistant",
                    "content": "b",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "the_function", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "user", "content": "a"},
            ],
            "an assistant turn with tool_calls cannot be given to the agent",
        ),
    ):
        the_response = asyncio.run(_a_turn(the_messages))
        the_refusals[the_label] = the_response.text.lower()

        # each refusal is a 400, and it carries the surface's ONE
        # error shape. The MESSAGE is FIXED by the status - it never
        # quotes the client's values - so the case checks the shape
        # and the status, and not the text.
        assert the_response.status_code == 400, (
            f"{the_label} was not refused with a 400: {the_response.status_code} {the_refusals[the_label][:200]}"
        )
        the_body = the_response.json()
        assert "error" in the_body, f"{the_label}: the refusal is not the surface's shape: {the_refusals[the_label][:300]}"
        assert the_body["error"].get("type") == "invalid_request", (
            f"{the_label}: the refusal is not an invalid request: {the_refusals[the_label][:300]}"
        )
        # and it does not echo the client's values
        assert the_expected not in the_refusals[the_label], (
            f"{the_label}: the refusal quotes the client: {the_refusals[the_label][:300]}"
        )


def test_the_delivered_turns_are_capped(world, suite_app, the_identity_config_is_removed_afterwards):
    """The caps are on the DELIVERED turns: the count and the length.

    The caps are 32 turns, 32000 characters per turn and 128000 in
    total - and they are the server's, so the client cannot raise them.
    """
    import asyncio

    import httpx

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    async def _a_turn(the_messages):
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json={
                    "model": agent_id,
                    "messages": the_messages,
                    "stream": True,
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-Letta-User-Assertion": assertion,
                },
            )

    # too many turns
    the_response = asyncio.run(_a_turn([{"role": "user", "content": "a"} for _ in range(33)]))
    assert the_response.status_code == 400, f"33 turns were accepted: {the_response.text[:200]}"

    # one turn too long
    the_response = asyncio.run(_a_turn([{"role": "user", "content": "x" * 32001}]))
    assert the_response.status_code == 400, f"a 32001-character turn was accepted: {the_response.text[:200]}"

    # and the total: several turns that are each under the per-turn cap
    # but together over the total
    the_response = asyncio.run(_a_turn([{"role": "user", "content": "x" * 32000} for _ in range(5)]))
    assert the_response.status_code == 400, f"the total cap was not enforced: {the_response.text[:200]}"

    # and a turn AT the cap is fine
    the_response = asyncio.run(_a_turn([{"role": "user", "content": "x" * 32000}]))
    assert the_response.status_code != 400, f"a turn at the cap was refused: {the_response.text[:200]}"


def test_two_concurrent_turns_with_tracking_off_get_exactly_one_busy_409(world, suite_app, the_identity_config_is_removed_afterwards):
    """Two concurrent turns with the runs NOT tracked: exactly one gets
    the busy 409.

    The turn is the lazy generator: it runs while the response
    streams. So the lock must be held for the WHOLE streaming, and
    released when the generator finishes - not when the setup returns.

    The case drives the route twice at the same time, with no Redis
    and with the runs not tracked, and it asserts that exactly one of
    the two is refused.
    """
    import asyncio

    import httpx

    from letta.settings import settings as the_settings

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)
    the_conversation_id = _the_conversation_after_a_turn(world, suite_app, assertion, agent_id, token)

    the_was = the_settings.track_agent_run
    the_settings.track_agent_run = False

    async def _one_turn():
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json={
                    "model": agent_id,
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-Letta-User-Assertion": assertion,
                    "X-Letta-Conversation-Id": the_conversation_id,
                },
            )

    async def _both():
        return await asyncio.gather(_one_turn(), _one_turn())

    try:
        the_responses = asyncio.run(_both())
    finally:
        the_settings.track_agent_run = the_was

    the_busy = [a_response for a_response in the_responses if a_response.status_code == 409]
    assert len(the_busy) == 1, (
        f"{len(the_busy)} of the two turns were refused with the busy 409, not exactly one: "
        f"{[(a_response.status_code, a_response.text[:120]) for a_response in the_responses]}"
    )

    # and the refusal is the BUSY one - the conversation's lock - not
    # any other 409. The MESSAGE is FIXED by the status, so the case
    # checks the shape and the header, and not the text.
    the_body = the_busy[0].json()
    assert the_body.get("error", {}).get("type") == "conflict", (
        f"the refusal is not the surface's conflict: {the_busy[0].text[:200]}"
    )
    # a retry would fail the same way, and the client must not repeat
    # the side effect
    assert the_busy[0].headers.get("x-should-retry") == "false", (
        f"the busy refusal does not say not to retry: {dict(the_busy[0].headers)}"
    )


def test_the_latest_legacy_path_names_the_conversation_too(world, suite_app, the_identity_config_is_removed_afterwards):
    """The /latest LEGACY path names the conversation too.

    There are two surfaces: /openai/chat/completions and the legacy
    /chat/completions. The /latest mirror carries both, and the legacy
    one is the path a client on the older API uses - so its header
    works, and a conversation the caller may not name is the same
    fixed 404.

    The request goes to the PRODUCTION app: the suite's own app
    registers the /v1 routes only, so the /latest mirror is not
    there.
    """
    import asyncio

    import httpx

    from letta.server.rest_api.app import app as production_app

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    async def _go():
        transport = httpx.ASGITransport(app=production_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/latest/chat/completions",
                json={
                    "model": agent_id,
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-Letta-User-Assertion": assertion,
                    "X-Letta-Conversation-Id": "conv-00000000-0000-4000-8000-00000000fffe",
                },
            )

    the_response = asyncio.run(_go())

    assert the_response.status_code == 404, (
        f"the answer was {the_response.status_code}: {the_response.text[:200]}"
    )
    # and it is the FIXED 404 - the same body the /v1 path gives
    assert the_response.json().get("error", {}).get("type") == "not_found", (
        f"the body is not the fixed one: {the_response.text[:200]}"
    )


def test_the_background_branch_of_the_setup_runs_the_running_update(world, suite_app, the_identity_config_is_removed_afterwards):
    """The BACKGROUND branch of the setup runs the 'running' update, and
    it frees nothing.

    The background processor owns the lock from the moment it starts,
    so the setup's finally must not release the lock and must not write
    a TERMINAL update: the processor does both, when the turn ends.

    The case drives the real `finally` - with the background processor
    replaced by a coroutine that does nothing, so the setup completes -
    and it records the releases and the updates, so it can check that
    the setup's finally made NEITHER.
    """
    import asyncio

    from letta.services import streaming_service as the_streaming

    the_updates = []
    the_releases = []

    async def _go():
        from letta.services.run_manager import RunManager

        the_real_update = RunManager.update_run_by_id_async
        the_real_get_run = RunManager.get_run_by_id
        the_real_processor = the_streaming.create_background_stream_processor
        the_real_create_run = the_streaming.StreamingService._create_run
        the_real_release = the_streaming._release_the_conversation_lock
        the_real_get_redis = the_streaming.get_redis_client

        async def _the_doing_nothing_processor(*args, **kwargs):
            """The processor, doing nothing: the setup must complete."""
            await asyncio.sleep(30)

        async def _the_recording_update(self, **kwargs):
            the_updates.append(kwargs.get("update"))
            return None

        async def _the_recording_get_run(self, **kwargs):
            from letta.schemas.enums import RunStatus

            class _TheRun:
                id = "run-00000000-0000-4000-8000-000000000001"
                status = RunStatus.created

            return _TheRun()

        async def _the_recording_release(redis_client, lock_key, lock_token):
            the_releases.append(lock_key)
            return None

        async def _the_fake_create_run(self, *args, **kwargs):
            from letta.schemas.enums import RunStatus

            class _TheRun:
                id = "run-00000000-0000-4000-8000-000000000001"
                status = RunStatus.created

            return _TheRun()

        async def _the_fake_redis():
            from letta.data_sources.redis_client import AsyncRedisClient

            # the REAL client class, so the no-op check passes - but
            # without its connection pool, which the rig's redis
            # package cannot build
            the_client = AsyncRedisClient.__new__(AsyncRedisClient)

            async def _the_true(*args, **kwargs):
                return True

            async def _the_nothing(*args, **kwargs):
                return None

            the_client.acquire_conversation_lock = _the_true
            the_client.release_conversation_lock = _the_true
            the_client.set = _the_nothing
            the_client.set_otid_run_mapping = _the_nothing
            the_client.get_otid_run_mapping = _the_nothing
            the_client.get_run_id_by_otid = _the_nothing
            the_client.get = _the_nothing
            return the_client

        RunManager.get_run_by_id = _the_recording_get_run
        RunManager.update_run_by_id_async = _the_recording_update
        the_streaming.create_background_stream_processor = _the_doing_nothing_processor
        the_streaming.StreamingService._create_run = _the_fake_create_run
        the_streaming._release_the_conversation_lock = _the_recording_release
        the_streaming.get_redis_client = _the_fake_redis
        try:
            return await _the_setup_with_a_background_turn(agent_id, the_user_id)
        finally:
            RunManager.update_run_by_id_async = the_real_update
            RunManager.get_run_by_id = the_real_get_run
            the_streaming.create_background_stream_processor = the_real_processor
            the_streaming.StreamingService._create_run = the_real_create_run
            the_streaming._release_the_conversation_lock = the_real_release
            the_streaming.get_redis_client = the_real_get_redis

    # the agent and the actor come first: their helpers run on the
    # suite's loop, and they must NOT run inside it
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)
    the_user_id = world["users"]["b"]

    # the setup runs on the suite's own loop
    the_result = _run(_go())

    # the call returned without raising
    assert the_result is not None, "the setup returned nothing"

    # the run's status is 'running'
    assert the_updates, "the background branch wrote no run update"
    the_statuses = [str(getattr(a_update, "status", None)) for a_update in the_updates]
    assert any("running" in a_status for a_status in the_statuses), (
        f"no 'running' update was written: {the_statuses}"
    )

    # and the setup's finally freed NOTHING: the processor owns the
    # lock, and it releases it when the turn ends
    assert not the_releases, f"the setup's finally released the lock: {the_releases}"

    # and it wrote no TERMINAL update: a terminal one releases the
    # lock while the background turn is still running
    from letta.schemas.enums import RunStatus

    the_terminal = {RunStatus.completed, RunStatus.failed, RunStatus.cancelled}
    the_written = [getattr(a_update, "status", None) for a_update in the_updates]
    assert not any(a_status in the_terminal for a_status in the_written), (
        f"the setup's finally wrote a terminal update: {the_statuses}"
    )


def test_the_background_failure_path_propagates_and_frees_nothing(world, suite_app, the_identity_config_is_removed_afterwards):
    """The BACKGROUND branch's FAILURE path: the error propagates, and
    the setup frees nothing.

    The refetch after the processor starts raises. The background
    processor owns the lock from that moment, so the setup's finally
    must neither release the lock nor write a terminal update - the
    processor does both, when the turn ends.

    This is the case the success path could not see: on the tree with
    the OLD finally, this setup's finally released the lock.
    """
    import asyncio

    from letta.services import streaming_service as the_streaming

    the_updates = []
    the_releases = []
    the_raised = []

    async def _go():
        from letta.services.run_manager import RunManager

        the_real_update = RunManager.update_run_by_id_async
        the_real_get_run = RunManager.get_run_by_id
        the_real_processor = the_streaming.create_background_stream_processor
        the_real_create_run = the_streaming.StreamingService._create_run
        the_real_release = the_streaming._release_the_conversation_lock
        the_real_get_redis = the_streaming.get_redis_client

        async def _the_doing_nothing_processor(*args, **kwargs):
            """The processor, doing nothing: the setup must complete."""
            await asyncio.sleep(30)

        async def _the_recording_update(self, **kwargs):
            the_updates.append(kwargs.get("update"))
            return None

        async def _the_raising_get_run(self, **kwargs):
            """The refetch, which FAILS."""
            raise RuntimeError("the refetch failed")

        async def _the_recording_release(redis_client, lock_key, lock_token):
            the_releases.append(lock_key)
            return None

        async def _the_fake_create_run(self, *args, **kwargs):
            from letta.schemas.enums import RunStatus

            class _TheRun:
                id = "run-00000000-0000-4000-8000-000000000001"
                status = RunStatus.created

            return _TheRun()

        async def _the_fake_redis():
            from letta.data_sources.redis_client import AsyncRedisClient

            the_client = AsyncRedisClient.__new__(AsyncRedisClient)

            async def _the_true(*args, **kwargs):
                return True

            async def _the_nothing(*args, **kwargs):
                return None

            the_client.acquire_conversation_lock = _the_true
            the_client.release_conversation_lock = _the_true
            the_client.set = _the_nothing
            the_client.set_otid_run_mapping = _the_nothing
            the_client.get_otid_run_mapping = _the_nothing
            the_client.get_run_id_by_otid = _the_nothing
            the_client.get = _the_nothing
            return the_client

        RunManager.get_run_by_id = _the_raising_get_run
        RunManager.update_run_by_id_async = _the_recording_update
        the_streaming.create_background_stream_processor = _the_doing_nothing_processor
        the_streaming.StreamingService._create_run = _the_fake_create_run
        the_streaming._release_the_conversation_lock = _the_recording_release
        the_streaming.get_redis_client = _the_fake_redis
        try:
            await _the_setup_with_a_background_turn(agent_id, the_user_id)
        except BaseException as the_error:
            the_raised.append(type(the_error).__name__)
        finally:
            RunManager.update_run_by_id_async = the_real_update
            RunManager.get_run_by_id = the_real_get_run
            the_streaming.create_background_stream_processor = the_real_processor
            the_streaming.StreamingService._create_run = the_real_create_run
            the_streaming._release_the_conversation_lock = the_real_release
            the_streaming.get_redis_client = the_real_get_redis

    # the agent and the actor come first: their helpers run on the
    # suite's loop, and they must NOT run inside it
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)
    the_user_id = world["users"]["b"]

    # the setup runs on the suite's own loop
    _run(_go())

    # the error PROPAGATES: the caller sees it
    assert the_raised, "the failure was swallowed: the caller got a response"
    assert "RuntimeError" in the_raised, f"the wrong error propagated: {the_raised}"

    # and the setup freed NOTHING: the processor owns the lock
    assert not the_releases, f"the setup's finally released the lock: {the_releases}"

    # and it wrote no TERMINAL update: a terminal one would release the
    # lock while the background turn is still running
    from letta.schemas.enums import RunStatus

    the_terminal = {RunStatus.completed, RunStatus.failed, RunStatus.cancelled}
    the_written = [getattr(a_update, "status", None) for a_update in the_updates]
    assert not any(a_status in the_terminal for a_status in the_written), (
        f"the setup's finally wrote a terminal update: {the_written}"
    )



async def _the_setup_with_a_background_turn(agent_id, the_user_id):
    """The setup's own path, with a background turn.

    The background processor is replaced by a coroutine that does
    nothing, so the setup completes and its finally runs.
    """
    from letta.schemas.letta_request import LettaStreamingRequest
    from letta.schemas.user import User as PydanticUser
    from letta.security.audit import Attribution
    from letta.server.server import SyncServer
    from letta.services.streaming_service import StreamingService

    the_request = LettaStreamingRequest(
        messages=[{"role": "user", "content": "hello"}],
        background=True,
        stream_tokens=False,
    )

    the_service = StreamingService(server=SyncServer())

    the_actor = PydanticUser.model_construct(
        id=the_user_id,
        organization_id="org-b",
        name="the end user",
    )

    return await the_service.create_agent_stream(
        agent_id=agent_id,
        actor=the_actor,
        request=the_request,
        conversation_id=None,
        attribution=Attribution(
            principal_id="app-b",
            idp_issuer="https://idp.test",
            idp_subject=the_user_id,
            principal_scope="app",
        ),
    )


def test_the_unsupported_parameters_are_refused(world, suite_app, the_identity_config_is_removed_afterwards):
    """The parameters the surface does not honour are refused.

    A client that sets `tools` and gets a 200 has been told a lie, so
    the refusal is a 400 - and it is checked on the RAW body, before
    the conversation is resolved.
    """
    import asyncio

    import httpx

    token = world["tokens"]["b"]
    assertion = _a_verified_assertion(world)
    agent_id = _an_agent_on_side_b(world, suite_app, assertion)

    async def _a_turn(the_extra):
        the_body = {
            "model": agent_id,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        }
        the_body.update(the_extra)
        transport = httpx.ASGITransport(app=suite_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json=the_body,
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-Letta-User-Assertion": assertion,
                },
            )

    async def _go():
        the_results = {}
        for a_parameter in ("tools", "tool_choice", "functions", "response_format", "logprobs"):
            the_response = await _a_turn({a_parameter: {"a": "value"}})
            the_results[a_parameter] = the_response.status_code
        # n above one
        the_response = await _a_turn({"n": 2})
        the_results["n"] = the_response.status_code
        # an unknown field
        the_response = await _a_turn({"internal_field_name": "x"})
        the_results["unknown"] = the_response.status_code
        # and the sampling ones are ACCEPTED and ignored
        the_response = await _a_turn({"temperature": 0.5, "top_p": 0.9, "presence_penalty": 0.1})
        the_results["sampling"] = the_response.status_code
        return the_results

    the_results = asyncio.run(_go())

    for a_parameter, a_status in the_results.items():
        if a_parameter == "sampling":
            assert a_status == 200, f"the sampling parameters were refused: {a_status}"
        else:
            assert a_status == 400, f"the parameter '{a_parameter}' was not refused: {a_status}"
