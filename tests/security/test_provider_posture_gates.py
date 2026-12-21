"""The provider-posture gates: host normalization, the save-time
callback judgment, the count_tokens cloud-provider gate, and the
embedding-handle gate at agent create/update.
"""

import ast
import pathlib
import textwrap

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
ENV = "LETTA_CLOUD_PROVIDERS"

PONY = "abcdefghijklmnopqrstuvwxyz"


@pytest.fixture(autouse=True)
def _no_setting(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


# --- the shared host normalizer ---


def _posture():
    from letta.llm_api import provider_posture

    return provider_posture


def test_normalize_strips_one_trailing_dot():
    p = _posture()
    assert p.normalize_cloud_host("api.openai.com.") == "api.openai.com"
    assert p.normalize_cloud_host("api.openai.com") == "api.openai.com"


def test_normalize_uts46():
    # the Unicode form of api.openai.com (ÄPI with a fullwidth colon is not
    # valid IDNA; use the real UTS-46 mapping path instead: uppercase and
    # the ASCII-compatibiilty mappings)
    p = _posture()
    assert p.normalize_cloud_host("API.OPENAI.COM") == "api.openai.com"
    # an actual IDN: dùng a real Unicode label — the encoded form is ASCII
    out = p.normalize_cloud_host("(buttons.example)" if False else "ÄPİ.example")
    assert out.startswith("xn--")
    assert out.endswith(".example")


def test_normalize_refuses_userinfo():
    p = _posture()
    with pytest.raises(ValueError, match="userinfo"):
        p.normalize_cloud_host("https://user:secret@api.openai.com/v1")
    with pytest.raises(ValueError, match="userinfo"):
        p.normalize_cloud_host("user@api.openai.com")


def test_normalize_refuses_empty():
    p = _posture()
    with pytest.raises(ValueError):
        p.normalize_cloud_host("")
    with pytest.raises(ValueError):
        p.normalize_cloud_host("https:///v1")


def test_normalize_accepts_ordinary_local_hosts():
    # ASCII hosts pass through (lowercased, one trailing dot stripped);
    # only a non-ASCII host goes through UTS-46
    p = _posture()
    assert p.normalize_cloud_host("my_vllm") == "my_vllm"
    assert p.normalize_cloud_host("gw.example:8080") == "gw.example"
    assert p.normalize_cloud_host("gw.example/path") == "gw.example"


def test_normalize_classifies_idn_and_punycode_forms():
    p = _posture()
    assert p.normalize_cloud_host("ａｐｉ．ｏｐｅｎａｉ．ｃｏｍ") == "api.openai.com"
    out = p.normalize_cloud_host("ÄPİ.example")
    assert out.startswith("xn--")


def test_cloud_name_uts46_and_trailing_dot():
    p = _posture()
    assert p.cloud_name("openai", "https://api.openai.com./v1") == "openai"
    assert p.cloud_name("openai", "https://API.OPENAI.COM/v1") == "openai"
    # an IDN host must not crash and is not OpenAI's host
    assert p.cloud_name("openai", "https://ÄPİ.example/v1") is None


def test_cloud_name_refuses_userinfo():
    p = _posture()
    with pytest.raises(ValueError, match="userinfo"):
        p.cloud_name("openai", "https://user:secret@api.openai.com/v1")


def test_provider_inputs_refuse_userinfo():
    from letta.schemas.enums import ProviderType
    from letta.schemas.providers.base import ProviderCreate, ProviderUpdate

    with pytest.raises(ValueError, match="userinfo"):
        ProviderCreate(
            provider_type=ProviderType.openai_compatible,
            name="gw",
            api_key="k",
            base_url="https://user:secret@gw.example/v1",
        )
    with pytest.raises(ValueError, match="userinfo"):
        ProviderUpdate(api_key="k", base_url="https://user:secret@gw.example/v1")


def test_provider_read_model_does_not_refuse_userinfo():
    # a stored provider with an old-style userinfo base_url still reads
    from letta.schemas.enums import ProviderCategory, ProviderType
    from letta.schemas.providers.base import Provider

    prov = Provider(
        provider_type=ProviderType.openai_compatible,
        provider_category=ProviderCategory.base,
        name="gw",
        base_url="https://user:secret@gw.example/v1",
    )
    assert prov.base_url.endswith("/v1")


def test_provider_inputs_allow_a_plain_host():
    from letta.schemas.enums import ProviderType
    from letta.schemas.providers.base import ProviderCreate, ProviderUpdate

    prov = ProviderCreate(
        provider_type=ProviderType.openai_compatible,
        name="gw",
        api_key="k",
        base_url="https://gw.example.com./v1",
    )
    assert prov.base_url.endswith("/v1")
    upd = ProviderUpdate(api_key="k", base_url="https://gw.example.com./v1")
    assert upd.base_url.endswith("/v1")


# --- the save-time callback judgment ---


def _callback_validator():
    from letta.helpers.url_validation import validate_callback_url

    return validate_callback_url


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/callback",
        "http://localhost./callback",
        "http://127.0.0.1/callback",
        "http://10.0.0.5/callback",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/callback",
        "http://metadata.google.internal/computeMetadata/v1/",
        "ftp://example.com/callback",
    ],
)
def test_validate_callback_url_refuses(url):
    with pytest.raises(ValueError):
        _callback_validator()(url)


def test_validate_callback_url_allows_public():
    _callback_validator()("https://example.com/callback")
    _callback_validator()("http://hooks.example.com:8080/cb")


def test_job_schema_refuses_internal_callback():
    from letta.schemas.job import JobUpdate

    with pytest.raises(ValueError):
        JobUpdate(callback_url="http://localhost/callback")


def test_job_schema_allows_public_callback():
    from letta.schemas.job import JobUpdate

    JobUpdate(callback_url="https://example.com/callback")


def test_run_models_do_not_refuse_at_read():
    # the refusal moved to the send-time guard: a run constructed (or
    # stored) with an internal callback still constructs and reads —
    # the guard refuses it when it is dispatched
    from letta.schemas.run import Run, RunUpdate

    assert "callback_url" not in RunUpdate.model_fields  # an update cannot set it
    Run(callback_url="http://127.0.0.1/secret", agent_id="agent-00000000")
    Run(callback_url="https://example.com/callback", agent_id="agent-00000000")


def test_letta_request_schema_refuses_localhost():
    from letta.schemas.letta_request import LettaRequest

    with pytest.raises(ValueError):
        LettaRequest(callback_url="http://localhost/callback", agent_id="agent-00000000")


# --- the count_tokens cloud-provider gate ---


def test_check_config_refuses_google_without_the_setting():
    p = _posture()
    from letta.schemas.llm_config import LLMConfig

    cfg = LLMConfig(model="g", model_endpoint_type="google_ai", model_endpoint=None, context_window=8192)
    with pytest.raises(p.ProviderDisabled, match=ENV):
        p.check_config(cfg)


def test_check_config_allows_google_with_the_setting(monkeypatch):
    monkeypatch.setenv(ENV, "google_ai")
    p = _posture()
    from letta.schemas.llm_config import LLMConfig

    cfg = LLMConfig(model="g", model_endpoint_type="google_ai", model_endpoint=None, context_window=8192)
    p.check_config(cfg)


def test_vertex_count_tokens_refused_when_disabled():
    from letta.llm_api.google_vertex_client import GoogleVertexClient

    client = GoogleVertexClient()
    with pytest.raises(_posture().ProviderDisabled, match=ENV):
        import asyncio

        asyncio.run(client.count_tokens(messages=[]))


def test_ai_count_tokens_refused_when_disabled():
    from letta.llm_api.google_ai_client import GoogleAIClient

    client = GoogleAIClient()
    with pytest.raises(_posture().ProviderDisabled, match=ENV):
        import asyncio

        asyncio.run(client.count_tokens(messages=[]))


def test_count_tokens_allowed_when_enabled(monkeypatch):
    monkeypatch.setenv(ENV, "google_ai,google_vertex")
    from letta.llm_api.google_ai_client import GoogleAIClient

    client = GoogleAIClient()
    import asyncio

    # with the providers allowed, the gate passes and the call proceeds to
    # the (unreachable) network — only the gate outcome is asserted here
    try:
        asyncio.run(client.count_tokens(messages=[]))
    except _posture().ProviderDisabled:
        pytest.fail("the gate refused an allowed provider")
    except Exception:
        pass  # the network call itself is not this test's concern


# --- the embedding-handle gate at create and update ---


def test_check_config_refuses_a_disabled_embedding_provider():
    p = _posture()
    from letta.schemas.embedding_config import EmbeddingConfig

    cfg = EmbeddingConfig(embedding_endpoint_type="openai", embedding_endpoint="https://api.openai.com/v1", embedding_model="e", embedding_dim=8)
    with pytest.raises(p.ProviderDisabled, match=ENV):
        p.check_config(cfg)


def test_check_config_allows_a_local_embedding_provider():
    p = _posture()
    from letta.schemas.embedding_config import EmbeddingConfig

    cfg = EmbeddingConfig(embedding_endpoint_type="ollama", embedding_endpoint="http://ollama:11434", embedding_model="e", embedding_dim=8)
    p.check_config(cfg)


def _server_source():
    return (ROOT / "letta" / "server" / "server.py").read_text()


def _creation_texts(source):
    tree = ast.parse(source)
    texts = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)) and node.name in ("create_agent_async", "update_agent_async"):
            texts.append(ast.get_source_segment(source, node) or "")
    assert len(texts) == 2, "both server seams must exist"
    return texts


def _resolve(config):
    """A resolver that returns the config the handle names."""

    async def _resolver(handle, actor):
        return config

    return _resolver

def test_the_update_seam_gates_the_resolved_embedding_config():
    """The UPDATE path gates the resolved embedding config.

    The seam is driven, not grepped: a source assertion says the call
    is TEXTUALLY there, which is not the same as the code refusing a
    bad config. So the update seam is called with a config the
    posture refuses, and the refusal must come out of it.
    """
    import asyncio

    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.server.server import SyncServer

    # a config the posture REFUSES: a CLOUD provider that the
    # operator has not enabled. LettaLocal uses local models by
    # default, so the cloud providers are off.
    bad = EmbeddingConfig(
        embedding_endpoint_type="openai",
        embedding_endpoint="https://api.openai.com/v1",
        embedding_model="text-embedding-3-small",
        embedding_dim=1536,
    )

    class _AgentManager:
        async def update_agent_async(self, *args, **kwargs):  # pragma: no cover - not reached
            raise AssertionError("the update seam did not gate the resolved config")

    server = SyncServer.__new__(SyncServer)
    server.agent_manager = _AgentManager()

    from letta.schemas.agent import UpdateAgent

    # the request carries the HANDLE (the update path's own field);
    # the seam resolves it to the config and gates THAT
    request = UpdateAgent(embedding="openai/text-embedding-3-small")

    async def _resolve(handle, actor):
        return bad

    server.get_embedding_config_from_handle_async = _resolve

    with pytest.raises(Exception) as caught:
        asyncio.run(server.update_agent_async(agent_id="agent-1", request=request, actor=None))

    # the refusal is the posture's, not something else
    message = str(caught.value).lower()
    # the refusal is the POSTURE's: it names the provider that is off
    assert "off on this server" in message or "is disabled" in message or "cloud provider" in message, message


def test_both_agent_seams_gate_the_resolved_embedding_config():
    for text in _creation_texts(_server_source()):
        assert "check_config(request.embedding_config)" in textwrap.dedent(text), "the seam must gate the resolved config"
        assert "get_embedding_config_from_handle_async" in text, "the seam must be the handle resolution"


def test_the_gate_is_not_removed_from_either_seam_by_reordering():
    for text in _creation_texts(_server_source()):
        dedented = textwrap.dedent(text)
        resolve_at = dedented.find("get_embedding_config_from_handle_async")
        gate_at = dedented.find("check_config(request.embedding_config)")
        assert gate_at > resolve_at >= 0, "the gate must follow the resolution"



# --- the count_tokens gate, with the client stubbed so the mutated call
# --- returns instead of dying in the SDK constructor


def test_vertex_count_tokens_gate_fires_before_the_client(monkeypatch):
    import asyncio
    import types

    from letta.llm_api.google_vertex_client import GoogleVertexClient

    client = GoogleVertexClient()

    class _StubModels:
        async def count_tokens(self, model, contents):
            class _R:
                total_tokens = 5

            return _R()

    stub = types.SimpleNamespace(aio=types.SimpleNamespace(models=_StubModels()))
    monkeypatch.setattr(GoogleVertexClient, "_get_client", lambda self, llm_config=None: stub)
    with pytest.raises(_posture().ProviderDisabled, match=ENV):
        asyncio.run(client.count_tokens(messages=[]))


# --- route-level behavior: the save-time gates through the routers ---


def _cross():
    from tests.security import test_cross_org_ids as m

    return m


@pytest.fixture()
def creg(monkeypatch, tmp_path):
    """A trimmed sibling of the cross-org registry: a file-backed sqlite
    database, the patched db_registry, org-b with a user, an agent and the
    memory tools the v1 create path resolves."""
    import asyncio
    import importlib
    import pkgutil
    import sys
    import uuid

    import letta.server.db as dbmod
    from letta.settings import settings as app_settings

    m = _cross()
    monkeypatch.setattr(app_settings, "app_allow_user_header", True, raising=False)

    from letta.schemas.llm_config import LLMConfig
    from letta.settings import model_settings

    monkeypatch.setattr(model_settings, "auto_mode_enabled", True)

    from sqlalchemy.ext.asyncio import create_async_engine

    from letta.orm.base import Base
    from letta.schemas.agent import CreateAgent
    from letta.schemas.user import User as PydanticUser

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/gates.db", connect_args={"check_same_thread": False})

    async def create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(create())
    fake = m._FakeRegistry(engine)
    m._FakeRegistry._current = fake
    monkeypatch.setattr(dbmod, "db_registry", fake)

    import letta.services

    for info in pkgutil.iter_modules(letta.services.__path__):
        name = f"letta.services.{info.name}"
        module = sys.modules.get(name) or importlib.import_module(name)
        if hasattr(module, "db_registry"):
            monkeypatch.setattr(module, "db_registry", fake)

    async def seed():
        from letta.orm import Tool as ToolModel
        from letta.orm.organization import Organization
        from letta.server.db import db_registry
        from letta.services.agent_manager import AgentManager
        from letta.services.organization_manager import OrganizationManager
        from letta.services.user_manager import UserManager

        await OrganizationManager().create_default_organization_async()
        async with db_registry.async_session() as session:
            session.add(Organization(id="org-b", name="org b", privileged_tools=False))
            await session.flush()
        async with db_registry.async_session() as session:
            for tool_name in ("memory_insert", "memory_replace", "conversation_search"):
                session.add(ToolModel(id=f"tool-{uuid.uuid4()}", name=tool_name, tool_type="custom", tags=[], return_char_limit=10000, organization_id="org-b"))
            await session.flush()
        user_b = await UserManager().create_actor_async(PydanticUser(name="org b user", organization_id="org-b"))
        agent_b = await AgentManager().create_agent_async(
            CreateAgent(name="org b agent", llm_config=LLMConfig(model="letta-auto", model_endpoint_type="openai", model_endpoint="", context_window=8192, handle="letta/auto")),
            actor=user_b,
        )
        return {"user_b": user_b.id, "ids": {"agent_b": agent_b.id}, "agents_initial": 1}

    # the read routes are app-scoped: the admin credential may cross the
    # data plane only with the opt-in
    monkeypatch.setattr(app_settings, "admin_data_plane", "allow")

    seeded = asyncio.run(seed())
    yield seeded


def _pwd_headers(user_id=None):
    m = _cross()
    headers = {"Authorization": f"Bearer {m.PASSWORD}"}
    if user_id:
        headers["user_id"] = user_id
    return headers


def _msg_app(monkeypatch):
    m = _cross()
    return m._make_app_e(monkeypatch)


def _read_app():
    """The jobs/runs/providers routers over the real managers (the stub
    only carries the manager attributes the list routes reach)."""
    from fastapi import Depends, FastAPI

    from letta.server.rest_api.dependencies import get_letta_server
    from letta.server.rest_api.routers.v1.jobs import router as jobs_router
    from letta.server.rest_api.routers.v1.providers import router as providers_router
    from letta.server.rest_api.routers.v1.runs import router as runs_router

    m = _cross()

    class _ReadServer:
        def __init__(self):
            from letta.services.job_manager import JobManager
            from letta.services.provider_manager import ProviderManager
            from letta.services.run_manager import RunManager
            from letta.services.user_manager import UserManager

            self.job_manager = JobManager()
            self.run_manager = RunManager()
            self.provider_manager = ProviderManager()
            self.user_manager = UserManager()

    app = FastAPI(dependencies=[Depends(m.enforce_principal)])
    app.add_middleware(m.AuthMiddleware, password=m.PASSWORD, insecure=False)
    app.include_router(jobs_router, prefix="/v1")
    app.include_router(runs_router, prefix="/v1")
    app.include_router(providers_router, prefix="/v1")

    async def _server():
        return _ReadServer()

    app.dependency_overrides[get_letta_server] = _server
    return app


def test_async_message_localhost_callback_is_422_and_stores_no_run(creg, monkeypatch):
    import asyncio

    app = _msg_app(monkeypatch)
    m = _cross()
    agent_id = creg["ids"]["agent_b"]
    app_id, token = m._seed_app_for_org_b()
    headers = m._app_headers(token, creg)

    async def body(http):
        response = await http.post(
            f"/v1/agents/{agent_id}/messages/async",
            json={
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                "callback_url": "http://localhost/callback",
            },
            headers=headers,
        )
        return response.status_code

    code = _run_helper()(m._wrapped(app, body))
    assert code == 422, f"expected the request-model refusal, got {code}"


    from sqlalchemy import text as _text

    from letta.server.db import db_registry as _db

    async def count():
        async with _db.async_session() as session:
            return (
                await session.execute(_text("SELECT COUNT(*) FROM runs WHERE agent_id = :a"), {"a": agent_id})
            ).scalar_one()

    assert asyncio.run(count()) == 0, "no run may be stored"


def _run_helper():
    m = _cross()
    return m._run


def test_batch_public_callback_is_stored(creg, monkeypatch):
    app = _msg_app(monkeypatch)
    m = _cross()
    app_id, token = m._seed_app_for_org_b()
    headers = m._app_headers(token, creg)

    async def body(http):
        response = await http.post(
            "/v1/messages/batches",
            json={
                "requests": [{"agent_id": creg["ids"]["agent_b"], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}],
                "callback_url": "https://example.com/callback",
            },
            headers=headers,
        )
        return response.status_code

    code = _run_helper()(m._wrapped(app, body))
    assert code in (200, 201), code

    import asyncio

    from sqlalchemy import text as _text

    from letta.server.db import db_registry as _db

    async def latest():
        async with _db.async_session() as session:
            return (
                await session.execute(
                    _text("SELECT callback_url FROM jobs WHERE user_id = :u ORDER BY created_at DESC, id DESC LIMIT 1"),
                    {"u": creg["user_b"]},
                )
            ).scalar_one()

    assert asyncio.run(latest()) == "https://example.com/callback"


def test_batch_absent_callback_stores_null(creg, monkeypatch):
    app = _msg_app(monkeypatch)
    m = _cross()
    app_id, token = m._seed_app_for_org_b()
    headers = m._app_headers(token, creg)

    async def body(http):
        response = await http.post(
            "/v1/messages/batches",
            json={
                "requests": [{"agent_id": creg["ids"]["agent_b"], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}],
            },
            headers=headers,
        )
        return response.status_code

    code = _run_helper()(m._wrapped(app, body))
    assert code in (200, 201), code

    import asyncio

    from sqlalchemy import text as _text

    from letta.server.db import db_registry as _db

    async def latest():
        async with _db.async_session() as session:
            return (
                await session.execute(
                    _text("SELECT callback_url FROM jobs WHERE user_id = :u ORDER BY created_at DESC, id DESC LIMIT 1"),
                    {"u": creg["user_b"]},
                )
            ).scalar_one()

    assert asyncio.run(latest()) is None


def test_batch_private_literal_is_422(creg, monkeypatch):
    app = _msg_app(monkeypatch)
    m = _cross()
    app_id, token = m._seed_app_for_org_b()
    headers = m._app_headers(token, creg)

    async def body(http):
        response = await http.post(
            "/v1/messages/batches",
            json={
                "requests": [{"agent_id": creg["ids"]["agent_b"], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}],
                "callback_url": "http://10.0.0.5/callback",
            },
            headers=headers,
        )
        return response.status_code

    assert _run_helper()(m._wrapped(app, body)) == 422


# --- the real SyncServer seams refuse a disabled embedding handle ---
# (only the handle resolution is patched, to return a cloud config with the
# setting off; the agent manager is an AsyncMock so nothing reaches it)


def _disabled_embedding_server(monkeypatch):
    from unittest.mock import AsyncMock

    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.server.server import SyncServer

    server = SyncServer(init_with_default_org_and_user=False)

    async def resolve(actor=None, handle=None, embedding_chunk_size=None):
        return EmbeddingConfig(
            embedding_endpoint_type="openai",
            embedding_endpoint="https://api.openai.com/v1",
            embedding_model="e",
            embedding_dim=8,
        )

    monkeypatch.setattr(server, "get_embedding_config_from_handle_async", resolve)
    server.agent_manager = AsyncMock()
    return server


def test_sync_server_create_refuses_a_disabled_embedding_handle(monkeypatch):
    import asyncio

    import pytest

    from letta.errors import LettaInvalidArgumentError
    from letta.schemas.agent import CreateAgent
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.user import User as PydanticUser

    server = _disabled_embedding_server(monkeypatch)
    request = CreateAgent(
        name="posture probe",
        embedding="letta/disabled",
        memory_blocks=[],
        llm_config=LLMConfig(model="letta-auto", model_endpoint_type="openai", model_endpoint="", context_window=8192),
    )
    actor = PydanticUser.model_construct(id="user-00000000", organization_id="org-b")
    with pytest.raises(LettaInvalidArgumentError, match=ENV) as excinfo:
        asyncio.run(server.create_agent_async(request, actor))
    assert excinfo.value.details.get("argument_name") == "embedding"
    server.agent_manager.create_agent_async.assert_not_called()


def test_sync_server_update_refuses_a_disabled_embedding_handle(monkeypatch):
    import asyncio

    import pytest

    from letta.errors import LettaInvalidArgumentError
    from letta.schemas.agent import UpdateAgent
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.user import User as PydanticUser

    server = _disabled_embedding_server(monkeypatch)
    request = UpdateAgent(
        embedding="letta/disabled",
        llm_config=LLMConfig(model="letta-auto", model_endpoint_type="openai", model_endpoint="", context_window=8192),
    )
    actor = PydanticUser.model_construct(id="user-00000000", organization_id="org-b")
    with pytest.raises(LettaInvalidArgumentError, match=ENV) as excinfo:
        asyncio.run(server.update_agent_async("agent-00000000", request, actor))
    assert excinfo.value.details.get("argument_name") == "embedding"
    server.agent_manager.update_agent_async.assert_not_called()


# --- stored rows with refused values still read (no upgrade break) ---


def test_a_stored_job_with_a_refused_callback_still_reads(creg, monkeypatch):
    import asyncio

    from letta.schemas.job import Job
    from letta.services.job_manager import JobManager

    m = _cross()
    from letta.schemas.user import User as PydanticUser

    actor = PydanticUser.model_construct(id=creg["user_b"], organization_id="org-b")
    asyncio.run(JobManager().create_job_async(Job(callback_url="http://localhost/callback", user_id=creg["user_b"]), actor))
    app = _read_app()

    async def body(http):
        response = await http.get("/v1/jobs/", headers=_pwd_headers(creg["user_b"]))
        return response.status_code

    assert _run_helper()(m._wrapped(app, body)) == 200


def test_a_stored_run_with_a_refused_callback_still_reads(creg, monkeypatch):
    import asyncio
    import sys

    from letta.schemas.run import Run
    from letta.services.run_manager import RunManager

    m = _cross()
    from letta.schemas.user import User as PydanticUser

    actor = PydanticUser.model_construct(id=creg["user_b"], organization_id="org-b")
    run = asyncio.run(RunManager().create_run(Run(agent_id=creg["ids"]["agent_b"], callback_url="http://127.0.0.1/x"), actor))
    print("RUN-STORED:", run.id, file=sys.stderr)
    app = _read_app()

    async def body(http):
        response = await http.get("/v1/runs/", headers=_pwd_headers(creg["user_b"]))
        return response.status_code

    assert _run_helper()(m._wrapped(app, body)) == 200


def test_a_stored_provider_with_userinfo_base_url_still_reads(creg, monkeypatch):
    import asyncio
    import uuid as _uuid

    from sqlalchemy import text as _text

    from letta.server.db import db_registry as _db

    async def insert():
        async with _db.async_session() as session:
            await session.execute(
                _text(
                    "INSERT INTO providers (id, name, provider_type, provider_category, base_url, organization_id) "
                    "VALUES (:i, :n, :pt, :pc, :bu, :o)"
                ),
                {
                    "i": f"provider-{_uuid.uuid4()}",
                    "n": "legacy gateway",
                    "pt": "openai_compatible",
                    "pc": "base",
                    "bu": "https://user:secret@gw.example/v1",
                    "o": "org-b",
                },
            )
            await session.commit()

    asyncio.run(insert())
    app = _read_app()
    m = _cross()

    async def body(http):
        response = await http.get("/v1/providers/", headers=_pwd_headers(creg["user_b"]))
        return response.status_code

    assert _run_helper()(m._wrapped(app, body)) == 200


def _the_disabled_embedding_config():
    """An embedding config that names a DISABLED cloud provider.

    It is the config a handle resolves to when the operator has turned
    the provider off.
    """
    from letta.schemas.embedding_config import EmbeddingConfig

    return EmbeddingConfig(
        handle="openai/text-embedding-3-small",
        embedding_endpoint_type="openai",
        embedding_endpoint="https://api.openai.com/v1",
        embedding_model="text-embedding-3-small",
        embedding_dim=1536,
    )


def test_the_stored_embedding_config_obeys_the_posture():
    """The config that is STORED obeys the provider posture.

    The embedding config is rebuilt from its handle by the one function
    every write goes through (validate_embedding_config_routing), and
    the rebuilt config is the one that is stored. So the gate is
    there: a handle that resolves to a disabled cloud provider is
    refused, on every path that writes an embedding config.

    The test drives the validator itself - not the create seam - so
    it pins the STORED config.
    """
    from letta.llm_api.provider_posture import ProviderDisabled, check_config
    from letta.services.provider_manager import ProviderManager

    # a handle that resolves to a disabled cloud provider
    disabled = _the_disabled_embedding_config()

    # the posture refuses it
    try:
        check_config(disabled)
    except ProviderDisabled:
        pass
    else:
        raise AssertionError("the posture did not refuse the disabled provider")

    # and the validator - the one function every write goes through -
    # REFUSES the disabled provider, so the stored one cannot be a
    # disabled provider. The validator is DRIVEN: it is not read.
    import asyncio

    from letta.errors import LettaInvalidArgumentError

    class _TheManager(ProviderManager):
        async def get_embedding_config_from_handle(self, handle, actor=None):
            return disabled

    async def _run():
        try:
            await _TheManager().validate_embedding_config_routing(disabled, actor=None)
        except LettaInvalidArgumentError as exc:
            assert "off on this server" in str(exc).lower() or "disabled" in str(exc).lower(), f"the refusal says nothing: {exc}"
            return
        raise AssertionError("the validator stored a disabled provider")

    asyncio.run(_run())


def test_the_embedding_update_stores_the_gated_config():
    """The UPDATE path stores the gated config.

    The update rebuilds the embedding config from its handle, and that
    rebuild is what lands in the row. The rebuild happens in the
    resolver the update calls, which gates it - so the stored config
    is a permitted provider's.

    The UPDATE'S OWN RESOLVER is driven, not the validator: the
    resolver the update calls is the one that rebuilds the config
    from the handle, and it is the one that refuses a disabled
    provider. The test before this one drives the validator, so this
    one has to drive something else.
    """
    import asyncio

    from letta.errors import LettaInvalidArgumentError
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.services.agent_manager import AgentManager
    from letta.services.provider_manager import ProviderManager

    current = EmbeddingConfig(
        handle="openai/text-embedding-3-small",
        embedding_endpoint_type="openai",
        embedding_endpoint="https://api.openai.com/v1",
        embedding_model="text-embedding-3-small",
        embedding_dim=1536,
    )

    class _TheProviderManager(ProviderManager):
        async def get_embedding_config_from_handle(self, handle, actor=None):
            # the handle resolves to a DISABLED provider
            return _the_disabled_embedding_config()

    async def _run():
        import unittest.mock

        import letta.services.agent_manager as agent_manager_module
        from letta.orm.base import Base
        from sqlalchemy.ext.asyncio import create_async_engine
        from tests.security.test_audit_attribution import _FakeRegistry
        import tempfile

        # the update's gate runs INSIDE the transaction, so the case
        # needs a database: the same file-backed sqlite the other
        # cases use
        _db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        _db.close()
        engine = create_async_engine(f"sqlite+aiosqlite:///{_db.name}", connect_args={"check_same_thread": False})

        async def _create():
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

        await _create()
        fake = _FakeRegistry(engine)
        _FakeRegistry._current = fake

        # the update's gate calls ProviderManager, which it imports
        # INSIDE the function - so the class is patched where it is
        # defined, and the import inside the function picks it up.
        import letta.services.provider_manager as provider_manager_module

        _real_provider_manager = provider_manager_module.ProviderManager
        provider_manager_module.ProviderManager = _TheProviderManager
        try:
            # the AGENT UPDATE path: the update's embedding config
            # goes through the gate, and a disabled provider is
            # refused - so the update cannot store one.
            manager = AgentManager.__new__(AgentManager)
            manager.server = None

            # the registry the update's transaction uses
            import letta.services.agent_manager as _am

            # the update object: the REAL UpdateAgent, carrying the
            # embedding config the update is asked to store
            from letta.schemas.agent import UpdateAgent

            the_update = UpdateAgent(embedding_config=current)

            async def _the_update(manager):
                await manager.update_agent_async(
                    agent_id="agent-00000000-0000-4000-8000-000000000001",
                    agent_update=the_update,
                    actor=the_actor,
                )

            from letta.schemas.user import User

            the_actor = User(
                id="user-00000000-0000-4000-8000-000000000001",
                name="a user",
                organization_id="org-a",
            )

            # the agent the update is for: the update reads it before
            # it gates the config
            from letta.orm.agent import Agent as AgentModel

            async def _persist():
                async with fake.async_session() as session:
                    session.add(
                        AgentModel(
                            id="agent-00000000-0000-4000-8000-000000000001",
                            name="the agent under test",
                            agent_type="letta_v1_agent",
                            created_by_id=the_actor.id,
                            organization_id="org-a",
                            message_buffer_autoclear=True,
                        )
                    )
                    await session.commit()

            await _persist()

            with unittest.mock.patch.object(_am, "db_registry", fake, create=True):
                try:
                    await _the_update(manager)
                except LettaInvalidArgumentError:
                    return
            raise AssertionError("the agent update stored a disabled provider")
        finally:
            provider_manager_module.ProviderManager = _real_provider_manager
            _FakeRegistry._current = None
            await engine.dispose()

    asyncio.run(_run())
