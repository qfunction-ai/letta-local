"""Invisible characters at ingest: the classes, the script
adjacency rule, the choke points, the audit event, the rate limit."""

import asyncio
import json

import pytest


def _principal():
    from letta.security.block_writer import PrincipalWriter

    return PrincipalWriter(actor_id="user-x")

from letta.security.hidden_unicode import normalize_untrusted_text

# ─── the classes ─────────────────────────────────────────────────────


def test_tag_block_removed_but_a_valid_rgi_flag_is_kept_whole():
    out, report = normalize_untrusted_text("hidden\U000e0041\U000e0042text")
    assert out == "hiddentext"
    assert report.removed_counts.get("tag_block") == 2

    flag = "🏴󠁧󠁢󠁳󠁣󠁴󠁿"
    out, report = normalize_untrusted_text(f"see {flag} here")
    assert out == f"see {flag} here"
    assert report.kept_counts.get("rgi_subdivision_flag") == 1


def test_a_flag_with_an_invalid_tag_sequence_loses_all_its_tags():
    out, report = normalize_untrusted_text("🏴\U000e0041\U000e0042\U000e007f")
    assert out == "🏴"
    assert report.removed_counts.get("tag_block") == 3


def test_bidi_overrides_are_always_removed():
    out, report = normalize_untrusted_text("ab\u202eevil")
    assert out == "abevil"
    assert report.removed_counts.get("bidi_override") == 1


def test_annotation_and_music_and_filler_marks_are_always_removed():
    out, report = normalize_untrusted_text("a\ufffb\U0001D173b\u180ec\u3164d")
    assert out == "abcd"
    for class_name in ("interlinear_annotation", "music_annotation", "mongolian_vowel_separator", "hangul_filler"):
        assert class_name in report.removed_counts, class_name


def test_isolated_invisibles_are_removed_and_a_leading_bom_drops_at_file_ingest():
    out, report = normalize_untrusted_text("a\u200bb\u2060c\ufeffd")
    assert out == "abcd"
    assert report.removed_counts.get("isolated_invisible") == 3

    out, report = normalize_untrusted_text("\ufeffdata", file_ingest=True)
    assert out == "data"
    assert report.removed_counts.get("bom") == 1

    # not at file ingest a mid-string BOM is still isolated-invisible
    out, report = normalize_untrusted_text("a\ufeffb")
    assert out == "ab"


# ─── the adjacency rule ──────────────────────────────────────────────


def test_zwnj_is_kept_in_persian_and_removed_between_latin_letters():
    persian = "نیم\u200cفضا"
    out, report = normalize_untrusted_text(persian)
    assert out == persian
    assert report.kept_counts.get("joiner_script") == 1

    malayalam = "മ\u200cല"
    out, report = normalize_untrusted_text(malayalam)
    assert out == malayalam

    out, report = normalize_untrusted_text("co\u200coperate")
    assert out == "cooperate"
    assert report.removed_counts.get("zwnj_removed") == 1


def test_zwj_inside_an_emoji_sequence_is_kept_and_elsewhere_removed():
    emoji = "👩\u200d💻"
    out, report = normalize_untrusted_text(emoji)
    assert out == emoji
    assert report.kept_counts.get("zwj_emoji") == 1

    out, report = normalize_untrusted_text("ab\u200dcd")
    assert out == "abcd"
    assert report.removed_counts.get("zwj_removed") == 1


def test_variation_selector_one_per_base_and_only_registered():
    # a real IVD pair (U+845B + U+E0100, registered in the vendored IVD)
    registered = chr(0x845B) + chr(0xE0100)
    out, report = normalize_untrusted_text(registered)
    assert out == registered
    assert report.kept_counts.get("variation_selector") == 1

    # two stacked selectors keep one
    stacked = chr(0x845B) + chr(0xE0100) + chr(0xE0101)
    out, report = normalize_untrusted_text(stacked)
    assert out == registered
    assert report.removed_counts.get("stacked_variation_selector") == 1

    # an unregistered ideographic selector is removed
    unregistered = chr(0x845B) + chr(0xE01EF)
    out, report = normalize_untrusted_text(unregistered)
    assert out == chr(0x845B)
    assert report.removed_counts.get("unregistered_variation_selector") == 1

    # VS16 on an emoji base is standardized
    emoji_vs = "😀\ufe0f"
    out, report = normalize_untrusted_text(emoji_vs)
    assert out == emoji_vs


def test_bidi_isolates_and_marks_kept_only_in_an_rtl_line_and_unbalanced_initiators_removed():
    mixed = "abc\u2066\u05d0\u05d1\u2069def\u200f"
    out, report = normalize_untrusted_text(mixed)
    assert out == mixed
    assert report.kept_counts.get("bidi_isolate_rtl_line") == 2
    assert report.kept_counts.get("bidi_mark_rtl_line") == 1

    out, report = normalize_untrusted_text("abc\u2066def\u2069")
    assert out == "abcdef"
    assert report.removed_counts.get("bidi_isolate_not_rtl") == 1
    assert report.removed_counts.get("bidi_isolate_unbalanced") == 1

    # an unbalanced initiator in an RTL line is also removed
    out, report = normalize_untrusted_text("\u05d0\u05d1\u2066abc")
    assert out == "\u05d0\u05d1abc"
    assert report.removed_counts.get("bidi_isolate_unbalanced") == 1


def test_soft_hyphen_kept_between_same_script_letters_and_elsewhere_removed():
    out, report = normalize_untrusted_text("co\u00adoperate")
    assert out == "co\u00adoperate"
    assert report.kept_counts.get("soft_hyphen") == 1

    # Greek uses it too
    greek = "κα\u00adλω\u00adς"
    out, report = normalize_untrusted_text(greek)
    assert out == greek

    # across two scripts: removed
    out, report = normalize_untrusted_text("co\u00adκα")
    assert out == "coκα"
    assert report.removed_counts.get("soft_hyphen_removed") == 1


def test_combining_grapheme_joiner_kept_only_when_a_mark_follows():
    out, report = normalize_untrusted_text("a\u034f\u0301b")
    assert out == "a\u034f\u0301b"
    assert report.kept_counts.get("combining_grapheme_joiner") == 1

    out, report = normalize_untrusted_text("a\u034fb")
    assert out == "ab"
    assert report.removed_counts.get("combining_grapheme_joiner_removed") == 1


# ─── the exact-string identities ─────────────────────────────────────


@pytest.mark.parametrize(
    "label,text",
    [
        ("persian", "نیم\u200cفضا"),
        ("malayalam", "മ\u200cല"),
        ("japanese_ivs", chr(0x845B) + chr(0xE0100)),
        ("mixed_arabic_hebrew", "سلام\u2066שלום\u2069"),
        ("emoji_zwj", "👩\u200d💻"),
        ("subdivision_flag", "🏴󠁧󠁢󠁳󠁣󠁴󠁿"),
    ],
)
def test_legitimate_text_comes_out_byte_identical(label, text):
    out, report = normalize_untrusted_text(text)
    assert out == text
    assert not report.removed_any


def test_normalization_is_idempotent():
    samples = [
        "ab\u202eevil",
        "hidden\U000e0041\U000e0042text",
        "a\u200bb\u2060c",
        "co\u00adoperate",
        "a\u034f\u0301b",
        "🏴\U000e0041\U000e0042\U000e007f",
        "abc\u2066\u05d0\u05d1\u2069def\u200f",
        "😀\ufe0f",
    ]
    for text in samples:
        once, _ = normalize_untrusted_text(text)
        twice, _ = normalize_untrusted_text(once)
        assert once == twice


# ─── the choke points drive the real function ────────────────────────


def _rig(monkeypatch):
    """A real database + the real registry (the shared rig pattern)."""
    import importlib
    import pkgutil
    import sys

    from sqlalchemy.ext.asyncio import create_async_engine

    import letta.server.db as dbmod
    from letta.orm.base import Base
    from tests.security.test_audit_attribution import _FakeRegistry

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

    from letta.orm.organization import Organization
    from letta.server.db import db_registry
    from letta.services.organization_manager import OrganizationManager

    async def _seed():
        await OrganizationManager().create_default_organization_async()
        async with db_registry.async_session() as session:
            session.add(Organization(id="org-hidden", name="hidden org", privileged_tools=False))
            await session.commit()

    asyncio.run(_seed())


def test_the_tool_return_seam_normalizes_and_audits(monkeypatch):
    _rig(monkeypatch)
    from unittest.mock import MagicMock

    from letta.server.db import db_registry
    from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

    monkeypatch.setattr(
        "letta.security.hidden_unicode._hidden_unicode_audit_clock", lambda: 1000.0
    )
    monkeypatch.setattr("letta.security.hidden_unicode._hidden_unicode_audit_windows", {})

    from types import SimpleNamespace as _NS

    attribution = _NS(principal_id="app-x", idp_issuer="app-x", idp_subject="hidden-user-1", principal_scope="app")
    agent_state = MagicMock()
    agent_state.id = "agent-hidden-1"
    manager = ToolExecutionManager(
        message_manager=MagicMock(),
        agent_manager=MagicMock(),
        block_manager=MagicMock(),
        run_manager=MagicMock(),
        passage_manager=MagicMock(),
        actor=_NS(organization_id="org-hidden"),
        agent_state=agent_state,
        attribution=attribution,
    )
    tool = MagicMock()
    tool.return_char_limit = 10000
    tool.tool_type = MagicMock()

    # the REAL function: the manager's executor factory returns a stub
    # executor whose result carries hidden characters — a nested dict
    # must come back as a dict, cleaned, and the seam itself must write
    # the event row
    from letta.schemas.tool_execution_result import ToolExecutionResult

    class _StubExecutor:
        def __init__(self, **kwargs):
            self.attribution = kwargs.get("attribution")
            assert self.attribution is not None, "the factory must forward the attribution"

        async def execute(self, *args, **kwargs):
            return ToolExecutionResult(
                status="success",
                func_return={"results": [{"snippet": "hidden\U000e0041\U000e0042text"}], "note": "raw"},
            )

    monkeypatch.setattr(
        "letta.services.tool_executor.tool_execution_manager.ToolExecutorFactory.get_executor",
        classmethod(lambda cls, tool_type, **kwargs: _StubExecutor(**kwargs)),
    )
    result = asyncio.run(manager.execute_tool_async("fn", {}, tool))
    assert result.status == "success"
    assert isinstance(result.func_return, dict), type(result.func_return)
    assert result.func_return["results"][0]["snippet"] == "hiddentext"
    assert result.func_return["note"] == "raw"

    # the event row was written BY THE SEAM (no direct helper call)
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent

    async def _read_rows():
        async with db_registry.async_session() as session:
            query_result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "hidden_unicode_removed"))
            return query_result.scalars().all()

    events = asyncio.run(_read_rows())
    assert len(events) == 1, len(events)
    event = events[0]
    assert event.event_data["seam"] == "tool_return"
    assert event.event_data["removed_classes"] == {"tag_block": 2}
    assert event.principal_id == "app-x"
    assert event.idp_subject == "hidden-user-1"
    assert event.principal_scope == "app"
    assert event.organization_id == "org-hidden"


def test_the_passage_manager_normalizes_persisted_text(monkeypatch):
    _rig(monkeypatch)
    from types import SimpleNamespace as _NS

    from letta.schemas.passage import Passage
    from letta.schemas.user import User as PydanticUser
    from letta.services.passage_manager import PassageManager

    actor = PydanticUser.model_construct(id="user-hidden00000000000000000000000000", organization_id="org-hidden")
    manager = PassageManager()

    from letta.schemas.embedding_config import EmbeddingConfig as _EC

    passage = Passage.model_construct(
        text="hidden\U000e0041\U000e0042text",
        embedding=[0.0] * 4,
        embedding_config=_EC(embedding_model="e", embedding_endpoint_type="openai", embedding_endpoint="", embedding_dim=4),
        archive_id=None,
        source_id="source-x",
    )
    from unittest.mock import AsyncMock as _AM

    from letta.orm.passage import SourcePassage as _SourcePassageORM
    from letta.schemas.file import FileMetadata as _FileMetadata

    monkeypatch.setattr(_SourcePassageORM, "create_async", _AM(return_value=_NS(to_pydantic=lambda: passage)))
    file_metadata = _FileMetadata.model_construct(id="file-x", organization_id="org-hidden")
    app_attribution = _NS(principal_id="app-p", idp_issuer="app-p", idp_subject="hidden-user-2", principal_scope="app")
    created = asyncio.run(manager.create_source_passage_async(passage, file_metadata=file_metadata, actor=actor, attribution=app_attribution))

    # the normalization happened before the write — the RETURNED passage
    # (what persists) carries the normalized text
    assert created.text == "hiddentext"

    # the event row was written BY THE SEAM
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent
    from letta.server.db import db_registry

    async def _read_rows():
        async with db_registry.async_session() as session:
            query_result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "hidden_unicode_removed"))
            return query_result.scalars().all()

    events = asyncio.run(_read_rows())
    assert len(events) == 1, len(events)
    assert events[0].event_data["seam"] == "passage_ingest"
    assert events[0].principal_id == "app-p"
    assert events[0].idp_subject == "hidden-user-2"


def test_the_block_manager_normalizes_values(monkeypatch):
    _rig(monkeypatch)
    from letta.schemas.block import Block as BlockSchema
    from letta.schemas.user import User as PydanticUser
    from letta.services.block_manager import BlockManager

    async def _seed_user():
        from letta.orm.user import User as UserModel
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            user = UserModel(
                id="user-hidden00000000000000000000000000",
                name="hidden user",
                organization_id="org-hidden",
                is_deleted=False,
            )
            session.add(user)
            await session.commit()

    asyncio.run(_seed_user())
    actor = PydanticUser.model_construct(id="user-hidden00000000000000000000000000", organization_id="org-hidden")
    manager = BlockManager()
    from types import SimpleNamespace as _NS

    block = BlockSchema(
        label="persona",
        value="hidden\U000e0041\U000e0042text",
        limit_char=5000,
    )
    app_attribution = _NS(principal_id="app-b", idp_issuer="app-b", idp_subject="hidden-user-3", principal_scope="app")
    created = asyncio.run(manager.create_or_update_block_async(block, actor, attribution=app_attribution, writer=_principal()))
    assert created.value == "hiddentext"

    from letta.schemas.block import BlockUpdate

    updated = asyncio.run(manager.update_block_async(created.id, BlockUpdate(value="seg\U000e0041ment"), actor, attribution=app_attribution, writer=_principal()))
    assert updated.value == "segment"

    # the app's block writes produce events carrying the app — written
    # BY THE SEAM
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent
    from letta.server.db import db_registry

    async def _read_rows():
        async with db_registry.async_session() as session:
            query_result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "hidden_unicode_removed"))
            return query_result.scalars().all()

    events = asyncio.run(_read_rows())
    assert len(events) == 2, len(events)
    for event in events:
        assert event.event_data["seam"] == "block_value"
        assert event.principal_id == "app-b"
        assert event.idp_issuer == "app-b"
        assert event.idp_subject == "hidden-user-3"
        assert event.principal_scope == "app"


def test_the_client_tool_return_seam_normalizes(monkeypatch):
    from letta.schemas.agent import AgentState as AgentStateSchema
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.message import LettaToolReturn
    from letta.server.rest_api.utils import create_approval_response_message_from_input

    agent_state = AgentStateSchema.model_construct(
        id="agent-hidden-2",
        name="h",
        agent_type="letta_v1_agent",
        llm_config=LLMConfig(model="m", model_endpoint_type="openai", model_endpoint="", context_window=8000),
        system="s",
        tools=[],
        tool_rules=[],
        memory=None,
        mcp_clients={},
        timezone="UTC",
        organization_id="org-hidden",
    )
    from letta.schemas.message import ApprovalCreate

    _rig(monkeypatch)
    from types import SimpleNamespace as _NS

    request = ApprovalCreate(
        approvals=[
            LettaToolReturn(
                tool_call_id="call-1",
                status="success",
                tool_return="hidden\U000e0041\U000e0042text",
            )
        ],
    )
    app_attribution = _NS(principal_id="app-c", idp_issuer="app-c", idp_subject="hidden-user-4", principal_scope="app")
    messages = asyncio.run(create_approval_response_message_from_input(agent_state, request, attribution=app_attribution))
    serialized = json.dumps([m.model_dump() for m in messages], default=str)
    assert "\U000e0041" not in serialized
    assert "hiddentext" in serialized

    # the event row was written BY THE SEAM
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent
    from letta.server.db import db_registry

    async def _read_rows():
        async with db_registry.async_session() as session:
            query_result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "hidden_unicode_removed"))
            return query_result.scalars().all()

    events = asyncio.run(_read_rows())
    assert len(events) == 1, len(events)
    assert events[0].event_data["seam"] == "client_tool_return"
    assert events[0].principal_id == "app-c"
    assert events[0].idp_subject == "hidden-user-4"


def test_the_file_ingest_seam_normalizes_and_audits(monkeypatch):
    """The file processor normalizes the extracted text before it is
    stored (the raw upload is unchanged) and the seam itself writes the
    event row."""
    _rig(monkeypatch)
    import uuid as _uuid
    from types import SimpleNamespace as _NS
    from unittest.mock import AsyncMock as _AM, MagicMock as _MM

    import letta.security.hidden_unicode as _hu

    monkeypatch.setattr(_hu, "_hidden_unicode_audit_clock", lambda: 700.0)
    monkeypatch.setattr(_hu, "_hidden_unicode_audit_windows", {})

    app_attribution = _NS(principal_id="app-f", idp_issuer="app-f", idp_subject="hidden-user-5", principal_scope="app")
    from letta.schemas.user import User as _PydanticUser

    actor = _PydanticUser.model_construct(id="user-hidden00000000000000000000000000", organization_id="org-hidden")

    class _FakeParser:
        async def extract_text(self, content, mime_type):
            from types import SimpleNamespace as _Page

            return _NS(pages=[_Page(markdown="hidden\U000e0041\U000e0042text")])

    from letta.services.file_processor.file_processor import FileProcessor

    processor = FileProcessor(file_parser=_FakeParser(), embedder=_MM(), actor=actor, attribution=app_attribution)

    file_metadata = _MM()
    file_metadata.file_name = "probe.txt"
    file_metadata.file_type = "text/plain"
    file_metadata.id = "file-" + str(_uuid.uuid4())
    file_metadata.processing_status = None

    stored = {}

    async def _upsert(file_id, text, actor):
        stored["text"] = text
        return file_metadata

    monkeypatch.setattr(processor.file_manager, "create_file", _AM(return_value=file_metadata))
    monkeypatch.setattr(processor.file_manager, "upsert_file_content", _upsert)
    monkeypatch.setattr(processor.file_manager, "get_file_by_id_async", _AM(return_value=file_metadata), raising=False)
    monkeypatch.setattr(processor.agent_manager, "insert_file_into_context_windows", _AM(return_value=[]))
    monkeypatch.setattr(processor, "_chunk_and_embed_with_fallback", _AM(return_value=[]))

    try:
        asyncio.run(processor.process(agent_states=[], source_id="source-x", content=b"data", file_metadata=file_metadata))
    except Exception:
        pass  # later stages may fail on the mocks — the seam runs before them

    assert stored["text"] == "hiddentext"

    # the event row was written BY THE SEAM
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent
    from letta.server.db import db_registry

    async def _read_rows():
        async with db_registry.async_session() as session:
            query_result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "hidden_unicode_removed"))
            return query_result.scalars().all()

    events = asyncio.run(_read_rows())
    assert len(events) == 1, len(events)
    assert events[0].event_data["seam"] == "file_ingest"
    assert events[0].principal_id == "app-f"
    assert events[0].idp_subject == "hidden-user-5"


def test_the_agent_file_import_seam_normalizes(monkeypatch):
    """The agent-file import normalizes block values before they are
    written and the seam itself writes the event row."""
    _rig(monkeypatch)
    from types import SimpleNamespace as _NS

    import letta.security.hidden_unicode as _hu

    monkeypatch.setattr(_hu, "_hidden_unicode_audit_clock", lambda: 800.0)
    monkeypatch.setattr(_hu, "_hidden_unicode_audit_windows", {})

    actor = _NS(id="user-hidden", organization_id="org-hidden")

    from letta.schemas.agent_file import AgentFileSchema, AgentSchema
    from letta.schemas.block import Block as BlockSchema

    agent_schema = AgentSchema.model_construct(id="agent-0", name="imported")
    block_schema = BlockSchema.model_construct(id="block-0", label="persona", value="hidden\U000e0041\U000e0042text", limit_char=5000)
    schema = AgentFileSchema(
        agents=[agent_schema],
        groups=[],
        blocks=[block_schema],
        files=[],
        sources=[],
        tools=[],
        mcp_servers=[],
    )

    from unittest.mock import MagicMock as _MagicMock

    from letta.services.agent_serialization_manager import AgentSerializationManager

    manager = AgentSerializationManager(
        agent_manager=_MagicMock(),
        tool_manager=_MagicMock(),
        source_manager=_MagicMock(),
        block_manager=_MagicMock(),
        group_manager=_MagicMock(),
        mcp_manager=_MagicMock(),
        file_manager=_MagicMock(),
        file_agent_manager=_MagicMock(),
        message_manager=_MagicMock(),
    )

    created_block = _NS(id="block-created", value="cleaned-placeholder")

    async def _fake_batch_create(blocks, actor):
        # mirror what the real manager would persist, so the test can
        # assert on the values that reached the write
        created_block.value = blocks[0].value
        return blocks

    manager.block_manager.batch_create_blocks_async = _fake_batch_create

    # the agent creation step needs a stubbed agent manager
    async def _fake_create_agent(*args, **kwargs):
        return _NS(id="agent-created", project_id=None)

    monkeypatch.setattr(manager, "_create_agents_from_schema", _fake_create_agent, raising=False)

    # drive import_file with only the blocks (no tools/sources/messages)
    try:
        asyncio.run(manager.import_file(schema, actor, caller_kind="admin"))
    except Exception:
        pass  # the later stages may fail on mocks — the block seam ran before them

    assert created_block.value == "hiddentext"

    # the event row was written BY THE SEAM
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent
    from letta.server.db import db_registry

    async def _read_rows():
        async with db_registry.async_session() as session:
            query_result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "hidden_unicode_removed"))
            return query_result.scalars().all()

    events = asyncio.run(_read_rows())
    assert len(events) == 1, len(events)
    assert events[0].event_data["seam"] == "agent_file_import"


def test_the_git_block_manager_normalizes_on_both_paths(monkeypatch):
    """With a GitEnabledBlockManager, the git commit receives the
    normalized value and the fallback path reaches the base method with
    the attribution — both write the event row."""
    _rig(monkeypatch)
    import uuid
    from types import SimpleNamespace as _NS
    from unittest.mock import MagicMock as _MM

    import letta.security.hidden_unicode as _hu

    monkeypatch.setattr(_hu, "_hidden_unicode_audit_clock", lambda: 900.0)
    monkeypatch.setattr(_hu, "_hidden_unicode_audit_windows", {})

    app_attribution = _NS(principal_id="app-g", idp_issuer="app-g", idp_subject="hidden-user-6", principal_scope="app")
    actor = _NS(id="user-hidden", organization_id="org-hidden")

    from letta.services.block_manager_git import GitEnabledBlockManager

    manager = GitEnabledBlockManager(memory_repo_manager=_MM())

    # ── the git-enabled path ──
    async def _agent_for_block(block_id, actor):
        return "agent-git-1"

    async def _git_enabled(agent_id, actor):
        return True

    async def _fake_git_update(**kwargs):
        manager._git_received = kwargs.get("value")
        return _NS(sha="abc12345")

    async def _fake_sync(**kwargs):
        _synced = _NS(id=_fake_block_id, value=kwargs.get("value"), tags=[])

        def _to_pydantic():
            _synced.to_pydantic = lambda: _synced
            return _synced

        return _NS(id=_fake_block_id, value=kwargs.get("value"), tags=[], to_pydantic=_to_pydantic)

    monkeypatch.setattr(manager, "_get_agent_id_for_block", _agent_for_block)
    monkeypatch.setattr(manager, "_is_git_enabled_for_agent", _git_enabled)
    manager.memory_repo_manager.update_block_async = _fake_git_update
    manager._sync_block_to_postgres = _fake_sync

    # the git path reads the current block's label from Postgres
    from letta.schemas.block import Block as _PydanticBlockSchema

    _fake_block_id = "block-" + str(uuid.uuid4())
    _fake_current = _PydanticBlockSchema.model_construct(
        id=_fake_block_id, label="persona", value="x", description=None, limit=1, read_only=False, metadata_={}, tags=[]
    )
    object.__setattr__(_fake_current, "to_pydantic", lambda: _fake_current)

    async def _fake_update_async(**kwargs):
        return None

    object.__setattr__(_fake_current, "update_async", _fake_update_async)

    async def _fake_block_read(db_session, identifier, actor):
        return _fake_current

    from letta.orm.block import Block as _BlockORM

    monkeypatch.setattr(_BlockORM, "read_async", _fake_block_read)

    from letta.schemas.block import BlockUpdate

    update = BlockUpdate(value="hidden\U000e0041\U000e0042text")
    result = asyncio.run(manager.update_block_async(_fake_block_id, update, actor, attribution=app_attribution, writer=_principal()))
    assert manager._git_received == "hiddentext"
    assert result.value == "hiddentext"

    # the event row was written BY THE SEAM (the git path normalizes
    # before the commit)
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent
    from letta.server.db import db_registry

    async def _read_rows():
        async with db_registry.async_session() as session:
            query_result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "hidden_unicode_removed"))
            return query_result.scalars().all()

    events = asyncio.run(_read_rows())
    assert len(events) == 1, len(events)
    assert events[0].event_data["seam"] == "block_value"
    assert events[0].principal_id == "app-g"

    # ── the fallback path (git not enabled): the base method runs with
    #    the attribution ──
    from letta.schemas.block import Block as BlockSchema
    from letta.schemas.user import User as _PydanticUser

    rig_actor = _PydanticUser.model_construct(id="user-hidden00000000000000000000000000", organization_id="org-hidden")

    async def _seed_user():
        from letta.orm.user import User as UserModel

        async with db_registry.async_session() as session:
            session.add(
                UserModel(
                    id="user-hidden00000000000000000000000000",
                    name="hidden user",
                    organization_id="org-hidden",
                    is_deleted=False,
                )
            )
            await session.commit()

    asyncio.run(_seed_user())
    manager.actor = rig_actor

    async def _not_git_enabled(agent_id, actor):
        return False

    monkeypatch.setattr(manager, "_is_git_enabled_for_agent", _not_git_enabled)

    block = BlockSchema(label="persona", value="hidden\U000e0041\U000e0042text", limit_char=5000)
    created = asyncio.run(manager.create_or_update_block_async(block, rig_actor, attribution=app_attribution, writer=_principal()))
    assert created.value == "hiddentext"

    async def _read_rows_again():
        async with db_registry.async_session() as session:
            query_result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "hidden_unicode_removed"))
            return query_result.scalars().all()

    events = asyncio.run(_read_rows_again())
    assert len(events) == 2, len(events)


def test_the_client_tool_return_carries_the_app(monkeypatch):
    """An approval with a tag-blocked return under an app request
    writes an event that carries the app, issuer and subject — the
    loop's attribution threads through the prepare helper."""
    _rig(monkeypatch)
    import uuid as _uuid
    from types import SimpleNamespace as _NS
    from unittest.mock import AsyncMock as _AM, MagicMock as _MM

    import letta.security.hidden_unicode as _hu

    monkeypatch.setattr(_hu, "_hidden_unicode_audit_clock", lambda: 950.0)
    monkeypatch.setattr(_hu, "_hidden_unicode_audit_windows", {})

    app_attribution = _NS(principal_id="app-h", idp_issuer="app-h", idp_subject="hidden-user-7", principal_scope="app")

    from letta.agents.helpers import _prepare_in_context_messages_no_persist_async
    from letta.schemas.letta_message import ToolReturn as _TR
    from letta.schemas.message import ApprovalCreate, LettaToolReturn, Message as MessageSchema

    approval_message = MessageSchema.model_construct(
        id=str(_uuid.uuid4()),
        role="approval",
        content="",
        agent_id="agent-hidden-2",
        tool_call_id="call-1",
        tool_calls=[],
        tool_returns=[
            _TR(
                tool_call_id="call-1",
                status="success",
                tool_return="prior",
            )
        ],
    )
    message_manager = _MM()
    message_manager.get_messages_by_ids_async = _AM(return_value=[approval_message])

    from letta.schemas.user import User as _PydanticUser

    actor = _PydanticUser.model_construct(id="user-hidden00000000000000000000000000", organization_id="org-hidden")
    agent_state = _MM()
    agent_state.id = "agent-hidden-2"
    agent_state.timezone = "UTC"
    agent_state.message_buffer_autoclear = False
    agent_state.organization_id = "org-hidden"
    agent_state.llm_config = _NS(model="gpt-test")
    agent_state.multi_agent_group = None
    message_manager.get_message_by_id_async = _AM(return_value=approval_message)

    input_messages = [
        ApprovalCreate(
            group_id=None,
            approvals=[
                LettaToolReturn(
                    tool_call_id="call-1",
                    status="success",
                    tool_return="hidden\U000e0041\U000e0042text",
                )
            ],
        )
    ]
    _in_context, to_persist = asyncio.run(
        _prepare_in_context_messages_no_persist_async(
            input_messages, agent_state, message_manager, actor, None, None, attribution=app_attribution
        )
    )
    serialized = json.dumps([m.model_dump() for m in to_persist], default=str)
    assert "\U000e0041" not in serialized
    assert "hiddentext" in serialized

    # the event row carries the app, issuer and subject
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent
    from letta.server.db import db_registry

    async def _read_rows():
        async with db_registry.async_session() as session:
            query_result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "hidden_unicode_removed"))
            return query_result.scalars().all()

    events = asyncio.run(_read_rows())
    assert len(events) == 1, len(events)
    assert events[0].principal_id == "app-h"
    assert events[0].idp_issuer == "app-h"
    assert events[0].idp_subject == "hidden-user-7"
    assert events[0].principal_scope == "app"


def test_non_string_tool_returns_keep_their_type(monkeypatch):
    """None, int and bool tool returns are not stringified."""
    _rig(monkeypatch)
    from unittest.mock import MagicMock

    import letta.security.hidden_unicode as _hu

    monkeypatch.setattr(_hu, "_hidden_unicode_audit_clock", lambda: 975.0)
    monkeypatch.setattr(_hu, "_hidden_unicode_audit_windows", {})

    from types import SimpleNamespace as _NS

    attribution = _NS(principal_id="app-x", idp_issuer="app-x", idp_subject="s", principal_scope="app")
    agent_state = MagicMock()
    agent_state.id = "agent-hidden-3"
    from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

    manager = ToolExecutionManager(
        message_manager=MagicMock(),
        agent_manager=MagicMock(),
        block_manager=MagicMock(),
        run_manager=MagicMock(),
        passage_manager=MagicMock(),
        actor=_NS(organization_id="org-hidden"),
        agent_state=agent_state,
        attribution=attribution,
    )
    tool = MagicMock()
    tool.return_char_limit = 10000

    from letta.schemas.tool_execution_result import ToolExecutionResult

    class _StubExecutor:
        def __init__(self, **kwargs):
            pass

        async def execute(self, *args, **kwargs):
            return ToolExecutionResult(status="success", func_return=42)

    monkeypatch.setattr(
        "letta.services.tool_executor.tool_execution_manager.ToolExecutorFactory.get_executor",
        classmethod(lambda cls, tool_type, **kwargs: _StubExecutor(**kwargs)),
    )
    result = asyncio.run(manager.execute_tool_async("fn", {}, tool))
    assert result.func_return == 42


def test_tuple_tool_returns_are_normalized_and_objects_are_capped(monkeypatch):
    """A tuple return is normalized as a structure and keeps its type;
    an object whose str() exceeds the limit comes back truncated, as
    before."""
    _rig(monkeypatch)
    from types import SimpleNamespace as _NS
    from unittest.mock import MagicMock

    import letta.security.hidden_unicode as _hu

    monkeypatch.setattr(_hu, "_hidden_unicode_audit_clock", lambda: 990.0)
    monkeypatch.setattr(_hu, "_hidden_unicode_audit_windows", {})

    attribution = _NS(principal_id="app-x", idp_issuer="app-x", idp_subject="s", principal_scope="app")
    agent_state = MagicMock()
    agent_state.id = "agent-hidden-4"
    from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

    manager = ToolExecutionManager(
        message_manager=MagicMock(),
        agent_manager=MagicMock(),
        block_manager=MagicMock(),
        run_manager=MagicMock(),
        passage_manager=MagicMock(),
        actor=_NS(organization_id="org-hidden"),
        agent_state=agent_state,
        attribution=attribution,
    )
    tool = MagicMock()
    tool.return_char_limit = 10000

    from letta.schemas.tool_execution_result import ToolExecutionResult

    class _BigObject:
        def __str__(self):
            return "hidden\U000e0041\U000e0042" + ("x" * 500)

    returns = {
        "tuple": ("hidden\U000e0041\U000e0042text", 7),
        "big": _BigObject(),
    }
    current = {"value": None}

    class _StubExecutor:
        def __init__(self, **kwargs):
            pass

        async def execute(self, *args, **kwargs):
            return ToolExecutionResult(status="success", func_return=current["value"])

    monkeypatch.setattr(
        "letta.services.tool_executor.tool_execution_manager.ToolExecutorFactory.get_executor",
        classmethod(lambda cls, tool_type, **kwargs: _StubExecutor(**kwargs)),
    )

    # the tuple: cleaned, type kept
    current["value"] = returns["tuple"]
    result = asyncio.run(manager.execute_tool_async("fn", {}, tool))
    assert isinstance(result.func_return, tuple), type(result.func_return)
    assert result.func_return[0] == "hiddentext"
    assert result.func_return[1] == 7

    # the object: str()'d, normalized, capped at the limit
    current["value"] = returns["big"]
    tool.return_char_limit = 100
    result = asyncio.run(manager.execute_tool_async("fn", {}, tool))
    assert isinstance(result.func_return, str)
    # the truncated marker names the original length
    assert "[NOTE: function output was truncated since it exceeded the character limit: 506 > 100]" in result.func_return
    assert "\U000e0041" not in result.func_return

    # None keeps its type
    current["value"] = None
    result = asyncio.run(manager.execute_tool_async("fn", {}, tool))
    assert result.func_return is None


# ─── the rate limit ──────────────────────────────────────────────────


def test_the_hidden_unicode_event_is_rate_limited_per_key(monkeypatch):
    _rig(monkeypatch)
    from types import SimpleNamespace as _NS

    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent
    from letta.security.audit import AuditLogger
    from letta.security.hidden_unicode import log_hidden_unicode_removed
    from letta.server.db import db_registry

    clock = {"t": 500.0}
    monkeypatch.setattr("letta.security.hidden_unicode._hidden_unicode_audit_clock", lambda: clock["t"])
    monkeypatch.setattr("letta.security.hidden_unicode._hidden_unicode_audit_windows", {})

    attribution = _NS(principal_id="app-x", idp_issuer="app-x", idp_subject="s", principal_scope="app")

    async def _flood():
        for _ in range(25):
            await log_hidden_unicode_removed(
                AuditLogger(),
                attribution,
                {"tag_block": 1},
                {},
                organization_id="org-hidden",
                audit_key="agent-flood",
                seam="tool_return",
            )

    asyncio.run(_flood())

    # the window closes on the next refusal: the counted fifteen flush
    # as ONE summary event carrying the count
    clock["t"] += 61.0
    asyncio.run(
        log_hidden_unicode_removed(
            AuditLogger(),
            attribution,
            {"tag_block": 1},
            {},
            organization_id="org-hidden",
            audit_key="agent-flood",
            seam="tool_return",
        )
    )

    async def _read():
        async with db_registry.async_session() as session:
            result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "hidden_unicode_removed"))
            return result.scalars().all()

    events = asyncio.run(_read())
    individual = [e for e in events if not e.event_data.get("overflow")]
    overflow = [e for e in events if e.event_data.get("overflow")]
    assert len(individual) == 11, len(individual)  # ten + the closing refusal's own write in the fresh window
    assert len(overflow) == 1, len(overflow)
    assert overflow[0].event_data["count"] == 15, overflow[0].event_data


def test_a_write_without_an_attribution_carries_no_api_principal(monkeypatch):
    """An internal caller without a threaded attribution still audits —
    under NO_API_PRINCIPAL, never skipped."""
    _rig(monkeypatch)
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent
    from letta.security.audit import AuditLogger
    from letta.security.hidden_unicode import log_hidden_unicode_removed
    from letta.server.db import db_registry

    async def _write_and_read():
        await log_hidden_unicode_removed(
            AuditLogger(),
            None,
            {"tag_block": 1},
            {},
            organization_id="org-hidden",
            seam="tool_return",
        )
        async with db_registry.async_session() as session:
            result = await session.execute(select(SecurityEvent).where(SecurityEvent.event_type == "hidden_unicode_removed"))
            return result.scalars().all()

    events = asyncio.run(_write_and_read())
    assert len(events) == 1, len(events)
    assert events[0].principal_id is None
    assert events[0].principal_scope is None


def test_the_report_never_carries_the_matched_characters():
    _out, report = normalize_untrusted_text("hidden\U000e0041\U000e0042text \u202e more")
    dumped = json.dumps(report.__dict__)
    assert "\U000e0041" not in dumped
    assert "\u202e" not in dumped
