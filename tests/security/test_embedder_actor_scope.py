"""The file-upload embedding path must carry the calling actor: BYOK
handle resolution is org-scoped (the SSRF hole), so a file embedding with a
handle-carrying config runs the resolver with the caller's identity — and
a client without an actor is refused explicitly, never silently."""

import pytest

from letta.llm_api.key_binding import KeyBindingRefused
from letta.schemas.embedding_config import EmbeddingConfig
from letta.schemas.user import User as PydanticUser


def _actor(org="org-1"):
    return PydanticUser(
        id="user-00000000-0000-0000-0000-000000000001",
        organization_id=org,
        name="test-user",
    )


def _handle_config():
    return EmbeddingConfig(
        embedding_endpoint_type="openai",
        embedding_model="text-embedding-3-small",
        # a non-OpenAI-host endpoint: the posture check treats it as a
        # generic/local endpoint (not the gated 'openai' cloud name), so the
        # test exercises the actor path without enabling a cloud provider
        embedding_endpoint="http://localhost:8399/v1",
        embedding_dim=1536,
        embedding_chunk_size=300,
        handle="byok-openai/text-embedding-3-small",
    )


@pytest.mark.asyncio
async def test_embedder_carries_actor_into_client_resolution(monkeypatch):
    """generate_embedded_passages must rebind the embedder's actor so the
    client's BYOK resolver runs org-scoped for the caller (RED at
    38cde045: the embedder constructed its client with actor=None)."""
    from letta.services.file_processor.embedder.openai_embedder import OpenAIEmbedder

    seen = {}

    async def _fake_resolve(self, embedding_config):
        seen["actor"] = self.actor
        return None

    import letta.llm_api.openai_client as oc

    monkeypatch.setattr(oc.OpenAIClient, "_resolve_byok_embed_kwargs_async", _fake_resolve)

    embedder = OpenAIEmbedder(embedding_config=_handle_config())
    assert embedder.actor is None  # constructed without an actor (the file-upload shape)
    from letta.llm_api.key_binding import KeyBindingRefused as KBR

    try:
        await embedder.generate_embedded_passages(
            file_id="file-1", source_id="src-1", chunks=["hello"], actor=_actor()
        )
    except KBR:
        # expected here: the faked resolver returns None and the server-key
        # builder refuses the non-server test URL — the embedding itself is
        # not this test's subject
        pass
    assert seen.get("actor") is not None, (
        f"the resolver never ran or ran without an actor — org scope lost; seen={seen}"
    )
    assert seen["actor"].id == "user-00000000-0000-0000-0000-000000000001"


@pytest.mark.asyncio
async def test_byok_resolver_refuses_without_actor_explicitly():
    """A client with actor=None must be refused with KeyBindingRefused by
    the resolver itself — never rely on a type decorator to enforce an
    identity requirement."""
    from letta.llm_api.openai_client import OpenAIClient

    client = OpenAIClient.__new__(OpenAIClient)
    client.actor = None
    with pytest.raises(KeyBindingRefused):
        await client._resolve_byok_embed_kwargs_async(_handle_config())


@pytest.mark.asyncio
async def test_byok_resolver_runs_org_scoped_with_actor(monkeypatch):
    """With an actor, the provider lookup is org-scoped to that actor's
    organisation (the list call receives exactly it)."""
    from letta.llm_api.openai_client import OpenAIClient

    observed = {}

    class _FakeProviders:
        async def list_providers_async(self, actor, name):
            observed["actor"] = actor
            observed["name"] = name
            return []

    monkeypatch.setattr(
        "letta.services.provider_manager.ProviderManager.list_providers_async",
        _FakeProviders.list_providers_async,
    )
    client = OpenAIClient.__new__(OpenAIClient)
    client.actor = _actor(org="org-77")
    with pytest.raises(KeyBindingRefused):
        # the provider does not exist in org-77 -> refuse (the existing rule)
        await client._resolve_byok_embed_kwargs_async(_handle_config())
    assert observed["actor"].organization_id == "org-77"
    assert observed["name"] == "byok-openai"
