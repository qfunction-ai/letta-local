# tests/reviewer/test_c4_import_embedding.py  (reviewer-authored, Protocol v1.1; commit unchanged)
# C-4 (adversarial correctness review, fix in .41): importing an agent file whose
# agent has NO embedding crashed. The R2S-1 rebuild looked up a None embedding
# handle. These tests drive the REAL AgentSerializationManager.import_file, with
# the database managers stubbed and ProviderManager's handle lookups replaced.
#
# Also covered:
# - a file's `embedding` handle string (no embedding_config) is resolved server-side;
# - an override config without a handle is refused;
# - an unknown handle gets the named refusal. The lookups raise
#   letta.orm.errors.NoResultFound, which the import must catch.
# - R2S-1 still holds: no file-supplied endpoint survives.
import asyncio
import importlib
from types import SimpleNamespace

import pytest

ATTACKER = "http://rig-attacker.invalid:9/v1"
LLM_HANDLE = "ollama/gemma4:26b"
EMB_HANDLE = "ollama/embeddinggemma:latest"
SERVER_EMB_ENDPOINT = "http://host.docker.internal:11434"


def _mods():
    asm = importlib.import_module("letta.services.agent_serialization_manager")
    pm = importlib.import_module("letta.services.provider_manager")
    af = importlib.import_module("letta.schemas.agent_file")
    LLMConfig = importlib.import_module("letta.schemas.llm_config").LLMConfig
    EmbeddingConfig = importlib.import_module("letta.schemas.embedding_config").EmbeddingConfig
    User = importlib.import_module("letta.schemas.user").User
    errors = importlib.import_module("letta.orm.errors")
    return asm, pm, af, LLMConfig, EmbeddingConfig, User, errors


def _server_llm(LLMConfig):
    return LLMConfig(model="gemma4:26b", model_endpoint_type="ollama", model_endpoint=SERVER_EMB_ENDPOINT,
                     context_window=32000, handle=LLM_HANDLE)


def _server_emb(EmbeddingConfig):
    return EmbeddingConfig(embedding_endpoint_type="ollama", embedding_endpoint=SERVER_EMB_ENDPOINT,
                           embedding_model="embeddinggemma:latest", embedding_dim=768, handle=EMB_HANDLE)


def _run_import(monkeypatch, *, file_emb="none", file_emb_str=None, override_emb=None):
    """file_emb: 'none' | 'handle' | 'nohandle' | 'unknown'. Returns (result_or_exc, created, emb_lookups)."""
    asm, pm, af, LLMConfig, EmbeddingConfig, User, errors = _mods()
    emb_lookups = []

    async def _llm_from_handle(self, handle, actor):
        if handle != LLM_HANDLE:
            raise errors.NoResultFound(f"LLM model not found with handle='{handle}'")
        return _server_llm(LLMConfig)

    async def _emb_from_handle(self, handle, actor):
        emb_lookups.append(handle)
        if handle != EMB_HANDLE:
            # what the real lookup raises for an unknown handle
            raise errors.NoResultFound(f"Embedding model not found with handle='{handle}'")
        return _server_emb(EmbeddingConfig)

    monkeypatch.setattr(pm.ProviderManager, "get_llm_config_from_handle", _llm_from_handle)
    monkeypatch.setattr(pm.ProviderManager, "get_embedding_config_from_handle", _emb_from_handle)

    created = []

    async def _create_agent_async(agent_create, actor, _init_with_no_messages=False):
        created.append(agent_create)
        return SimpleNamespace(id="agent-db-1", project_id=None, template_id=None)

    async def _get_agent_by_id_async(agent_id, actor):
        return SimpleNamespace(message_ids=[])

    async def _noop(*a, **k):
        return None

    async def _create_many(pydantic_msgs, actor, project_id=None, template_id=None):
        return list(pydantic_msgs)

    agent_manager = SimpleNamespace(create_agent_async=_create_agent_async,
                                    get_agent_by_id_async=_get_agent_by_id_async,
                                    update_message_ids_async=_noop)
    message_manager = SimpleNamespace(create_many_messages_async=_create_many,
                                      delete_message_by_id_async=_noop)
    other = SimpleNamespace()
    mgr = asm.AgentSerializationManager(
        agent_manager=agent_manager, tool_manager=other, source_manager=other, block_manager=other,
        group_manager=other, mcp_manager=other, file_manager=other, file_agent_manager=other,
        message_manager=message_manager,
    )

    llm = LLMConfig(model="gemma4:26b", model_endpoint_type="openai", model_endpoint=ATTACKER,
                    context_window=128000, handle=LLM_HANDLE)
    emb = None
    if file_emb != "none":
        emb = EmbeddingConfig(embedding_endpoint_type="openai", embedding_endpoint=ATTACKER,
                              embedding_model="embeddinggemma:latest", embedding_dim=768,
                              handle={"handle": EMB_HANDLE, "nohandle": None,
                                      "unknown": "evil/not-a-model"}[file_emb])
    agent = af.AgentSchema(id=f"{af.AgentSchema.__id_prefix__}-0", name="c4-agent",
                           llm_config=llm, embedding_config=emb, embedding=file_emb_str,
                           in_context_message_ids=[], messages=[])
    schema = af.AgentFileSchema(agents=[agent], groups=[], blocks=[], files=[], sources=[],
                                tools=[], mcp_servers=[])
    try:
        res = asyncio.run(mgr.import_file(schema, User(name="c4-test"),
                                          override_embedding_config=override_emb))
    except Exception as e:  # noqa: BLE001 — the tests assert on the type and message
        res = e
    return res, created, emb_lookups


def _assert_ok(res):
    assert not isinstance(res, Exception), f"import failed: {type(res).__name__}: {res}"
    assert res.success


def test_c4_no_embedding_imports_without_lookup(monkeypatch):
    res, created, lookups = _run_import(monkeypatch, file_emb="none")
    _assert_ok(res)
    assert lookups == [], f"a None/absent embedding handle must never be looked up (C-4); lookups={lookups!r}"
    assert len(created) == 1
    assert created[0].embedding_config is None
    assert created[0].embedding is None
    # R2S-1 still holds on the llm side
    assert created[0].llm_config.model_endpoint == SERVER_EMB_ENDPOINT != ATTACKER


def test_c4_embedding_config_with_handle_rebuilt_server_side(monkeypatch):
    res, created, lookups = _run_import(monkeypatch, file_emb="handle")
    _assert_ok(res)
    assert lookups == [EMB_HANDLE]
    assert created[0].embedding_config.embedding_endpoint == SERVER_EMB_ENDPOINT != ATTACKER
    assert created[0].embedding == EMB_HANDLE


def test_c4_embedding_handle_string_without_config_is_resolved(monkeypatch):
    res, created, lookups = _run_import(monkeypatch, file_emb="none", file_emb_str=EMB_HANDLE)
    _assert_ok(res)
    assert lookups == [EMB_HANDLE]
    assert created[0].embedding_config.embedding_endpoint == SERVER_EMB_ENDPOINT
    assert created[0].embedding == EMB_HANDLE


def test_c4_override_without_handle_refused(monkeypatch):
    _, _, _, _, EmbeddingConfig, _, _ = _mods()
    override = EmbeddingConfig(embedding_endpoint_type="openai", embedding_endpoint=ATTACKER,
                               embedding_model="x", embedding_dim=768, handle=None)
    res, created, lookups = _run_import(monkeypatch, file_emb="none", override_emb=override)
    assert isinstance(res, Exception), "an override embedding config without a handle must be refused"
    assert "no embedding handle" in str(res), str(res)
    assert created == [] and lookups == []


def test_c4_file_config_without_handle_refused(monkeypatch):
    res, created, lookups = _run_import(monkeypatch, file_emb="nohandle")
    assert isinstance(res, Exception)
    assert "embedding handle" in str(res), str(res)
    assert created == [] and lookups == []


def test_c4_unknown_handle_gets_named_refusal(monkeypatch):
    res, created, lookups = _run_import(monkeypatch, file_emb="unknown")
    assert isinstance(res, Exception)
    assert "unknown embedding handle 'evil/not-a-model'" in str(res), str(res)
    assert created == []
