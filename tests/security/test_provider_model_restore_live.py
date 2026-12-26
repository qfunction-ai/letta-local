"""A model that comes back can be used again.

RED on the old code by assertion: the model server starts with
model A, later with model B, later with A again - and A stays deleted,
because the soft-deleted row blocks the insert of a new one and the
insert is skipped. Every request for A gets a 404.

These tests are from the caller's side: the real start code, on the
database of the live suite, and then the questions. Is the model in the
list? Can a new agent use it? Does the agent that used it before
answer again?

The database is shared by all the tests of a file, so each test gives
its provider a name of its own.
"""

import pytest

# The live suite's own database, on its own sqlite file: the same
# fixture the live tests use, so this runs wherever they run.
from tests.security.test_openai_surface_live import the_live_registry  # noqa: F401

from letta.orm.provider_model import ProviderModel as ProviderModelORM
from letta.schemas.embedding_config import EmbeddingConfig
from letta.schemas.enums import ProviderCategory, ProviderType
from letta.schemas.llm_config import LLMConfig
from letta.schemas.providers import ProviderCreate
from letta.services.provider_manager import ProviderManager


async def _the_manager(the_registry):
    """The provider manager, with the database of the live suite."""
    return ProviderManager()


async def _the_provider(the_manager, default_user, the_name):
    """A provider of our own, with a name of its own."""
    the_request = ProviderCreate(
        name=the_name,
        provider_type=ProviderType.ollama,
        api_key="",
        access_key=None,
        region=None,
        base_url="http://localhost:11434",
        api_version=None,
    )
    return await the_manager.create_provider_async(the_request, actor=default_user)


def _the_llm(the_provider_name, the_model_name, context_window=8192):
    return LLMConfig(
        model=the_model_name,
        model_endpoint_type="ollama",
        model_endpoint="http://localhost:11434",
        context_window=context_window,
        handle=f"{the_provider_name}/{the_model_name}",
        provider_name=the_provider_name,
        provider_category=ProviderCategory.base,
    )


def _the_embedding(the_provider_name, the_model_name):
    return EmbeddingConfig(
        embedding_model=the_model_name,
        embedding_endpoint_type="ollama",
        embedding_endpoint="http://localhost:11434",
        embedding_dim=1536,
        embedding_chunk_size=300,
        handle=f"{the_provider_name}/{the_model_name}",
    )


async def _the_sync(the_manager, the_provider, llm_models, embedding_models, organization_id):
    await the_manager.sync_provider_models_async(
        provider=the_provider,
        llm_models=llm_models,
        embedding_models=embedding_models,
        organization_id=organization_id,
    )


async def _the_model(the_registry, the_handle, organization_id, model_type="llm", only_alive=True):
    """The model, as the list shows it.

    `check_is_deleted=True` filters OUT the soft-deleted rows, so it is
    the ALIVE ones that are found with it - and the deleted ones
    without it.
    """
    async with the_registry.async_session() as session:
        return await ProviderModelORM.list_async(
            db_session=session,
            handle=the_handle,
            organization_id=organization_id,
            model_type=model_type,
            check_is_deleted=only_alive,
        )


async def test_a_model_that_comes_back_is_in_the_list_again(the_live_registry, default_user):
    """A, then B, then A again: A is in the list again."""
    from letta.services.organization_manager import OrganizationManager

    the_org = (await OrganizationManager().create_default_organization_async()).id
    the_manager = ProviderManager()
    the_provider = await _the_provider(the_manager, default_user, "restore-provider-a")
    the_name = the_provider.name

    # the first start: A and B
    await _the_sync(
        the_manager,
        the_provider,
        [_the_llm(the_name, "model-a"), _the_llm(the_name, "model-b")],
        [],
        the_org,
    )

    # the second start: only B - A is not listed any more
    await _the_sync(the_manager, the_provider, [_the_llm(the_name, "model-b")], [], the_org)

    the_deleted = await _the_model(the_live_registry, f"{the_name}/model-a", the_org, only_alive=False)
    assert the_deleted, "model-a should be there"
    assert the_deleted[0].is_deleted is True, "model-a should be marked deleted"

    # the third start: A is listed again
    await _the_sync(
        the_manager,
        the_provider,
        [_the_llm(the_name, "model-a"), _the_llm(the_name, "model-b")],
        [],
        the_org,
    )

    the_alive = await _the_model(the_live_registry, f"{the_name}/model-a", the_org)
    assert the_alive, "model-a must be usable again"
    assert the_alive[0].is_deleted is False, "model-a must not be deleted"


async def test_a_model_with_a_slash_in_its_name_restores_the_right_row(the_live_registry, default_user):
    """A model named `x` and a model named `org/x` are two models.

    The restore must not take the last part of the handle for the
    name: `vllm/x` and `vllm/org/x` would be the same row.
    """
    from letta.services.organization_manager import OrganizationManager

    the_org = (await OrganizationManager().create_default_organization_async()).id
    the_manager = ProviderManager()
    the_provider = await _the_provider(the_manager, default_user, "restore-provider-b")
    the_name = the_provider.name

    # the first start: the model `x`
    await _the_sync(the_manager, the_provider, [_the_llm(the_name, "x")], [], the_org)

    # the second start: the model `org/x` - and `x` is not listed any more
    await _the_sync(the_manager, the_provider, [_the_llm(the_name, "org/x")], [], the_org)

    # the third start: both are listed again
    await _the_sync(
        the_manager,
        the_provider,
        [_the_llm(the_name, "x"), _the_llm(the_name, "org/x")],
        [],
        the_org,
    )

    the_alive_x = await _the_model(the_live_registry, f"{the_name}/x", the_org)
    assert the_alive_x, "the model x must be usable again"
    assert the_alive_x[0].is_deleted is False, "the model x must not be deleted"

    the_alive_org_x = await _the_model(the_live_registry, f"{the_name}/org/x", the_org)
    assert the_alive_org_x, "the model org/x must be usable again"
    assert the_alive_org_x[0].is_deleted is False, "the model org/x must not be deleted"

    # and they are two different rows
    assert the_alive_x[0].id != the_alive_org_x[0].id, "the two models are one row"


async def test_a_model_that_comes_back_can_be_used(the_live_registry, default_user):
    """The handle of the model that comes back resolves again."""
    from letta.services.organization_manager import OrganizationManager

    the_org = (await OrganizationManager().create_default_organization_async()).id
    the_manager = ProviderManager()
    the_provider = await _the_provider(the_manager, default_user, "restore-provider-c")
    the_name = the_provider.name

    await _the_sync(the_manager, the_provider, [_the_llm(the_name, "model-a")], [], the_org)
    await _the_sync(the_manager, the_provider, [], [], the_org)
    await _the_sync(the_manager, the_provider, [_the_llm(the_name, "model-a")], [], the_org)

    the_config = await the_manager.get_llm_config_from_handle(
        handle=f"{the_name}/model-a",
        actor=default_user,
    )
    assert the_config is not None, "the model must be usable again"
    assert the_config.model == "model-a"


async def test_a_model_that_comes_back_with_another_window_takes_the_new_one(the_live_registry, default_user):
    """The window the model server reports now is the one that is used."""
    from letta.services.organization_manager import OrganizationManager

    the_org = (await OrganizationManager().create_default_organization_async()).id
    the_manager = ProviderManager()
    the_provider = await _the_provider(the_manager, default_user, "restore-provider-d")
    the_name = the_provider.name

    await _the_sync(the_manager, the_provider, [_the_llm(the_name, "model-a", context_window=8192)], [], the_org)
    await _the_sync(the_manager, the_provider, [], [], the_org)
    await _the_sync(the_manager, the_provider, [_the_llm(the_name, "model-a", context_window=32768)], [], the_org)

    the_config = await the_manager.get_llm_config_from_handle(
        handle=f"{the_name}/model-a",
        actor=default_user,
    )
    assert the_config is not None
    assert the_config.context_window == 32768, "the new window must be the one that counts"


async def test_an_embedding_model_that_comes_back_is_in_the_list_again(the_live_registry, default_user):
    """The same for an embedding model."""
    from letta.services.organization_manager import OrganizationManager

    the_org = (await OrganizationManager().create_default_organization_async()).id
    the_manager = ProviderManager()
    the_provider = await _the_provider(the_manager, default_user, "restore-provider-e")
    the_name = the_provider.name

    await _the_sync(the_manager, the_provider, [], [_the_embedding(the_name, "embed-a")], the_org)
    await _the_sync(the_manager, the_provider, [], [], the_org)
    await _the_sync(the_manager, the_provider, [], [_the_embedding(the_name, "embed-a")], the_org)

    the_alive = await _the_model(the_live_registry, f"{the_name}/embed-a", the_org, model_type="embedding")
    assert the_alive, "the embedding model must be usable again"
    assert the_alive[0].is_deleted is False, "the embedding model must not be deleted"

    the_config = await the_manager.get_embedding_config_from_handle(
        handle=f"{the_name}/embed-a",
        actor=default_user,
    )
    assert the_config is not None, "the embedding model must be usable again"
    assert the_config.embedding_model == "embed-a"


async def test_a_base_provider_that_comes_back_is_restored(the_live_registry, default_user):
    """A base provider that was switched off for one start and is on
    again is restored."""
    from letta.orm.provider import Provider as ProviderModel
    from letta.schemas.providers import Provider

    the_manager = ProviderManager()
    the_base = Provider(
        name="restore-provider-base",
        provider_type=ProviderType.ollama,
        provider_category=ProviderCategory.base,
        base_url="http://localhost:11434",
    )

    # the first start: it is there
    await the_manager.sync_base_providers([the_base], actor=default_user)

    # the second start: it is switched off, so it is marked deleted
    async with the_live_registry.async_session() as session:
        the_row = await ProviderModel.list_async(
            db_session=session,
            name="restore-provider-base",
            organization_id=None,
            limit=1,
        )
        assert the_row, "the base provider should be there"
        await the_row[0].delete_async(session)
        await session.commit()

    # the third start: it is on again
    await the_manager.sync_base_providers([the_base], actor=default_user)

    async with the_live_registry.async_session() as session:
        the_row = await ProviderModel.list_async(
            db_session=session,
            name="restore-provider-base",
            organization_id=None,
            limit=1,
        )
        assert the_row, "the base provider should be there"
        assert the_row[0].is_deleted is False, "the base provider must not be deleted"


async def test_a_base_provider_follows_a_new_address_in_the_settings(the_live_registry, default_user, default_organization, monkeypatch):
    """The model server moves, for example behind a proxy. The key goes to
    the configured address only, so an old address in the database means
    that every request of every agent is refused."""
    from letta.llm_api.key_binding import resolve_api_key
    from letta.schemas.providers import VLLMProvider
    from letta.settings import model_settings

    the_name = "moved-provider-base"
    the_manager = ProviderManager()

    def the_settings_say(an_address):
        monkeypatch.setattr(model_settings, "vllm_api_base", an_address)
        return VLLMProvider(name=the_name, provider_category=ProviderCategory.base, base_url=an_address)

    # a customer's own provider of the same name keeps its address
    the_customers = await the_manager.create_provider_async(
        ProviderCreate(name=the_name, provider_type=ProviderType.vllm, api_key="its-own", base_url="http://customer.example:8000/v1"),
        actor=default_user,
    )

    await the_manager.sync_base_providers([the_settings_say("http://old-place:8000/v1")], actor=default_user)
    the_first = await _the_base_row(the_live_registry, the_name)
    the_model = _the_llm(the_name, "model-a")
    the_model.model_endpoint_type = "openai"
    await _the_sync(the_manager, the_first.to_pydantic(), [the_model], [], None)

    await the_manager.sync_base_providers([the_settings_say("https://new-place:8443/v1")], actor=default_user)

    the_second = await _the_base_row(the_live_registry, the_name)
    assert the_second.id == the_first.id, "its models and agents belong to this row"
    assert the_second.base_url == "https://new-place:8443/v1"
    the_config = await the_manager.get_llm_config_from_handle(handle=f"{the_name}/model-a", actor=default_user)
    assert the_config.model_endpoint == "https://new-place:8443/v1"
    assert resolve_api_key("vllm", the_config.model_endpoint), "the key must be allowed to go there"
    assert (await the_manager.get_provider_async(provider_id=the_customers.id, actor=default_user)).base_url == (
        "http://customer.example:8000/v1"
    )


async def _the_base_row(the_registry, the_name):
    from letta.orm.provider import Provider as ProviderModel

    async with the_registry.async_session() as session:
        (the_row,) = await ProviderModel.list_async(db_session=session, name=the_name, organization_id=None, limit=2)
        return the_row
