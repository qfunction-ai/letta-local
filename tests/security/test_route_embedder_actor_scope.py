"""A regression: the file-upload routes build their embedder with the
request's actor. The routes construct OpenAIEmbedder locally, so the
patch target is the embedder module itself; the route functions run for
real (auth stubbed, managers patched) and the fake records kwargs.

The RR2 fake covers the import path; this covers folders.py and
sources.py."""

import asyncio

import pytest

import letta.server.rest_api.routers.v1.folders as folders_router
import letta.server.rest_api.routers.v1.sources as sources_router


class _Kwargs:
    def __init__(self):
        self.calls = []


@pytest.fixture()
def record(monkeypatch):
    rec = _Kwargs()

    class FakeEmbedder:
        def __init__(self, *args, **kwargs):
            rec.calls.append(kwargs)

    # the routes import the class at module level — patch each route
    # module's own binding
    monkeypatch.setattr(folders_router, "OpenAIEmbedder", FakeEmbedder)
    monkeypatch.setattr(sources_router, "OpenAIEmbedder", FakeEmbedder)
    return rec


@pytest.fixture()
def routed(monkeypatch):
    """Stub everything the route touches except the embedder block. The
    patch targets are the names the route modules actually import."""
    from letta.schemas.user import User

    actor = User(id="user-00000000-0000-0000-0000-000000000001", name="route-actor")

    monkeypatch.setattr(folders_router, "should_use_tpuf", lambda: False)
    monkeypatch.setattr(folders_router, "should_use_pinecone", lambda: False)
    monkeypatch.setattr(sources_router, "should_use_tpuf", lambda: False)
    monkeypatch.setattr(sources_router, "should_use_pinecone", lambda: False)
    monkeypatch.setattr(folders_router.settings, "mistral_api_key", None)
    monkeypatch.setattr(sources_router.settings, "mistral_api_key", None)

    class _FakeParser:
        pass

    # the routes choose the parser through the shared factory
    import letta.services.file_processor.parser as parser_pkg

    monkeypatch.setattr(parser_pkg, "build_file_parser", lambda env=None: _FakeParser())

    class _FakeProcessor:
        def __init__(self, *a, **kw):
            pass

        async def process(self, *a, **kw):
            pass

    monkeypatch.setattr(folders_router, "FileProcessor", _FakeProcessor)
    monkeypatch.setattr(sources_router, "FileProcessor", _FakeProcessor)
    return actor


def _emb_cfg():
    from letta.schemas.embedding_config import EmbeddingConfig

    return EmbeddingConfig(
        embedding_model="letta",
        embedding_endpoint_type="openai",
        embedding_endpoint="https://api.openai.com/v1",
        embedding_dim=1536,
        batch_size=32,
    )


def test_folders_route_passes_the_request_actor(record, routed, monkeypatch):
    asyncio.run(
        folders_router.load_file_to_source_cloud(
            server=None,
            agent_states=[],
            content=b"hello",
            source_id="src-1",
            actor=routed,
            embedding_config=_emb_cfg(),
            file_metadata={"id": "f-1", "source_id": "src-1"},
        )
    )
    assert record.calls, "the route never built an embedder"
    for kwargs in record.calls:
        assert kwargs.get("actor") is routed, f"folders: embedder actor != request actor: {kwargs}"


def test_sources_route_passes_the_request_actor(record, routed, monkeypatch):
    asyncio.run(
        sources_router.load_file_to_source_cloud(
            server=None,
            agent_states=[],
            content=b"hello",
            source_id="src-1",
            actor=routed,
            embedding_config=_emb_cfg(),
            file_metadata={"id": "f-1", "source_id": "src-1"},
        )
    )
    assert record.calls, "the route never built an embedder"
    for kwargs in record.calls:
        assert kwargs.get("actor") is routed, f"sources: embedder actor != request actor: {kwargs}"
