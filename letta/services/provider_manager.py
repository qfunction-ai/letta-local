import hashlib
from typing import List, Optional, Tuple, Union

from sqlalchemy import and_, select

from letta.log import get_logger
from letta.model_aliases import get_deprecated_google_handle_replacement
from letta.orm.provider import Provider as ProviderModel
from letta.orm.provider_model import ProviderModel as ProviderModelORM
from letta.otel.tracing import trace_method
from letta.schemas.embedding_config import EmbeddingConfig
from letta.schemas.enums import PrimitiveType, ProviderCategory, ProviderType
from letta.schemas.llm_config import LLMConfig
from letta.schemas.provider_model import ProviderModel as PydanticProviderModel
from letta.schemas.providers import Provider as PydanticProvider, ProviderCheck, ProviderCreate, ProviderUpdate
from letta.schemas.secret import Secret
from letta.schemas.user import User as PydanticUser
from letta.utils import enforce_types
from letta.validators import raise_on_invalid_id

logger = get_logger(__name__)

# Auto mode model handles
AUTO_MODE_HANDLES = ["letta/auto", "letta/auto-fast", "letta/auto-chat"]

# handle prefixes that name server (base) providers' models even when no base
# provider has that name ("openai-proxy" for any custom OpenAI base URL, "baseten"). A BYOK
# provider may not take one of these, or any prefix a base provider's models already use, as its
# name: its handles are "<name>/<model>", and a shared handle would take over the server's model.
RESERVED_HANDLE_PREFIXES = frozenset({"openai-proxy", "baseten", "letta"})


def byok_name_conflict(name: str, base_provider_names, base_handle_prefixes) -> Optional[str]:
    """Why a BYOK provider may not be called `name`, or None when it may."""
    # A handle is "<provider name>/<model>" and is split at the first "/": a name containing "/" makes
    # its own handles ambiguous.
    if "/" in name:
        return f"Provider name '{name}' contains '/', which model handles use as a separator. Please choose a different name."
    if name in base_provider_names:
        return f"Provider name '{name}' conflicts with an existing base provider. Please choose a different name."
    if name in RESERVED_HANDLE_PREFIXES or name in base_handle_prefixes:
        return f"Provider name '{name}' is used by server model handles ('{name}/...'). Please choose a different name."
    return None


def pick_model_for_handle(models, organization_id):
    """The model a handle resolves to: a server (global) model before an org's own.

    Before this change the org's own model won, so a BYOK provider whose models shared a server handle
    took over every agent on that handle, on its next run. A BYOK handle now starts with the
    provider's own name and can't collide; this ordering keeps the server's model if one ever does.
    """
    global_model = next((m for m in models if m.organization_id is None), None)
    if global_model is not None:
        return global_model
    return next((m for m in models if m.organization_id == organization_id), None)

# (v0.16.41 ersarial review): validate_llm_config_routing keeps the
# USER's settings and takes only the ROUTING/server-derived fields from the
# config the server rebuilds from the handle. Every LLMConfig field must be in
# exactly one of these sets: tests/security/test_model_settings_survive_routing.py
# fails on an unclassified field, so a new upstream field is classified
# before it ships. An unclassified field is taken from the server (fail
# closed).
_LLM_SERVER_FIELDS = frozenset({
    "model", "display_name", "model_endpoint_type", "model_endpoint",
    "provider_name", "provider_category", "model_wrapper", "handle",
    "compatibility_type", "constraints", "tier",
    # runtime-only (exclude=True): set by the agent loop, never from a request
    "resolved_tool_calling_mode", "valid_tool_names",
    # derived by the server from the provider type (sglang routing)
    "return_token_ids",
})
_LLM_USER_FIELDS = frozenset({
    "temperature", "tool_calling_mode", "max_tokens", "enable_reasoner",
    "reasoning_effort", "max_reasoning_tokens", "effort", "frequency_penalty",
    "put_inner_thoughts_in_kwargs", "verbosity", "parallel_tool_calls",
    "response_format", "strict", "return_logprobs", "top_logprobs", "tool_call_parser",
    # the thinking level is the user's choice: low, medium or high, and
    # empty when nobody chose one
    "thinking_level",
})
# capped at the server's resolved value: a requested or imported
# window must not exceed what the server-configured model supports
_LLM_CAPPED_FIELDS = frozenset({"context_window"})
# an embedding config's user fields; everything else (endpoint, endpoint type, model,
# dimension, handle, Azure routing) always comes from the server's handle lookup.
_EMBEDDING_USER_FIELDS = ("embedding_chunk_size", "batch_size")


def provider_endpoint(typed_provider, provider_type: ProviderType) -> Optional[str]:
    """The endpoint a model handle resolves to (v0.16.42).

    From the provider record (its OpenAI-compatible base for Ollama/vLLM-style providers, else its
    base_url), then the server's configured base for that provider type, else None. Never a URL
    guessed from the provider type (the old `https://api.{type}.com/v1`): SDK-based providers
    (Google, Bedrock) don't use the endpoint, and a guessed host is neither configured nor owned.
    """
    if hasattr(typed_provider, "openai_compat_base_url"):
        # For providers like ollama/vllm/lmstudio that need /v1 appended for OpenAI compatibility
        return typed_provider.openai_compat_base_url
    if typed_provider.base_url:
        return typed_provider.base_url
    if provider_type == ProviderType.chatgpt_oauth:
        # ChatGPT OAuth uses the ChatGPT backend API, not a generic endpoint pattern
        from letta.schemas.providers.chatgpt_oauth import CHATGPT_CODEX_ENDPOINT

        return CHATGPT_CODEX_ENDPOINT
    from letta.llm_api.key_binding import server_base_url

    return server_base_url(provider_type.value)


from letta.server.db import db_registry  # noqa: F401  (the module's own name, for the tests that patch it)


def _the_registry():
    """The tree's current database registry.

    It is read at CALL time, and from THIS module's own name - so the
    tests that patch `letta.services.provider_manager.db_registry`
    reach it. The module's name is bound at import, so it holds
    whatever `letta.server.db.db_registry` held then; the fixture
    patches the module names for the tests that need a different one.
    """
    import sys

    the_module = sys.modules[__name__]
    the_registry = getattr(the_module, "db_registry", None)
    if the_registry is not None:
        return the_registry

    from letta.server import db as _db_module

    return _db_module.db_registry





async def _the_restore_a_model(
    session,
    handle: str,
    name: str,
    provider_id: str,
    organization_id: str,
    model_type: str,
):
    """A model that comes back is restored, or None if it was never there.

    The model server may list a model now that it did not list at the
    last start: the server was switched to another model and back. The
    model was marked deleted then, and the unique constraint on the
    table does not know about `is_deleted` - so the soft-deleted row
    blocks the creation of a new one, the insert is skipped, and the
    model stays deleted for good. Every request for it gets a 404.

    So the row is found, including the soft-deleted ones, and restored
    with the values the model server reports now. The caller updates
    the values that changed - the window, the endpoint type - as it
    does for a model that was never deleted.
    """
    from sqlalchemy import and_, select, update

    # The DELETED rows only: a living row is not to be restored, and
    # .first() could take either.
    the_query = select(ProviderModelORM).where(
        and_(
            ProviderModelORM.organization_id == organization_id,
            ProviderModelORM.model_type == model_type,
            ProviderModelORM.is_deleted == True,
        )
    )
    the_result = await session.execute(the_query)
    the_rows = the_result.scalars().all()

    # the handle first, then the name. The name is the model's OWN
    # name, which may itself carry a slash ("google/gemma-..."): the
    # last part of the handle is not the name.
    the_row = next((a_row for a_row in the_rows if a_row.handle == handle), None)
    if the_row is None:
        the_row = next((a_row for a_row in the_rows if a_row.name == name and a_row.provider_id == provider_id), None)
    if the_row is None:
        return None

    the_update = (
        update(ProviderModelORM).where(ProviderModelORM.id == the_row.id).values(is_deleted=False, enabled=True)
    )
    await session.execute(the_update)
    await session.commit()
    await session.refresh(the_row)
    logger.info(f"Restored the soft-deleted {model_type} model {handle}")
    return the_row


class ProviderManager:
    @enforce_types
    @trace_method
    async def create_provider_async(self, request: ProviderCreate, actor: PydanticUser, is_byok: bool = True) -> PydanticProvider:
        """Create a new provider if it doesn't already exist.

        Args:
            request: ProviderCreate object with provider details
            actor: User creating the provider
            is_byok: If True, creates a BYOK provider (default). If False, creates a base provider.
        """
        if is_byok:
            # v0.16.43: an org member can't add a cloud provider the operator hasn't turned on
            from letta.llm_api.provider_posture import check_allowed

            check_allowed(request.provider_type, request.base_url)
        async with _the_registry().async_session() as session:
            # Check for name conflicts
            if is_byok:
                # BYOK providers cannot use the same name as base providers, nor a prefix that
                # the server's model handles use: the BYOK provider's handles start with its name)
                existing_base_providers = await ProviderModel.list_async(
                    db_session=session,
                    name=request.name,
                    organization_id=None,  # Base providers have NULL organization_id
                    limit=1,
                )
                base_prefix_rows = await session.execute(
                    select(ProviderModelORM.id).where(
                        and_(
                            ProviderModelORM.organization_id.is_(None),
                            ProviderModelORM.is_deleted == False,
                            ProviderModelORM.handle.startswith(f"{request.name}/", autoescape=True),
                        )
                    ).limit(1)
                )
                conflict = byok_name_conflict(
                    request.name,
                    {request.name} if existing_base_providers else set(),
                    {request.name} if base_prefix_rows.first() is not None else set(),
                )
                if conflict:
                    raise ValueError(conflict)
            else:
                # Base providers must have unique names among themselves
                # (the DB constraint won't catch this because NULL != NULL)
                existing_base_providers = await ProviderModel.list_async(
                    db_session=session,
                    name=request.name,
                    organization_id=None,  # Base providers have NULL organization_id
                    limit=1,
                )
                if existing_base_providers:
                    raise ValueError(f"Base provider name '{request.name}' already exists. Please choose a different name.")

            # Check if there's a soft-deleted provider with the same name that we can restore
            org_id = actor.organization_id if is_byok else None
            if org_id is not None:
                stmt = select(ProviderModel).where(
                    and_(
                        ProviderModel.name == request.name,
                        ProviderModel.organization_id == org_id,
                        ProviderModel.is_deleted == True,
                    )
                )
            else:
                stmt = select(ProviderModel).where(
                    and_(
                        ProviderModel.name == request.name,
                        ProviderModel.organization_id.is_(None),
                        ProviderModel.is_deleted == True,
                    )
                )
            result = await session.execute(stmt)
            deleted_provider = result.scalar_one_or_none()

            if deleted_provider:
                # Restore the soft-deleted provider and update its fields
                logger.info(f"Restoring soft-deleted provider '{request.name}' with id: {deleted_provider.id}")
                deleted_provider.is_deleted = False
                deleted_provider.provider_type = request.provider_type
                deleted_provider.provider_category = ProviderCategory.byok if is_byok else ProviderCategory.base
                deleted_provider.base_url = request.base_url
                deleted_provider.region = request.region
                deleted_provider.api_version = request.api_version

                # Update encrypted fields (async to avoid blocking event loop)
                if request.api_key is not None:
                    api_key_secret = await Secret.from_plaintext_async(request.api_key)
                    deleted_provider.api_key_enc = api_key_secret.get_encrypted()
                if request.access_key is not None:
                    access_key_secret = await Secret.from_plaintext_async(request.access_key)
                    deleted_provider.access_key_enc = access_key_secret.get_encrypted()

                await deleted_provider.update_async(session, actor=actor)

                # Also restore any soft-deleted models associated with this provider
                # This is needed because the unique constraint on provider_models doesn't include is_deleted,
                # so soft-deleted models would block creation of new models with the same handle
                from sqlalchemy import update

                restore_models_stmt = (
                    update(ProviderModelORM)
                    .where(
                        and_(
                            ProviderModelORM.provider_id == deleted_provider.id,
                            ProviderModelORM.is_deleted == True,
                        )
                    )
                    .values(is_deleted=False)
                )
                result = await session.execute(restore_models_stmt)
                if result.rowcount > 0:
                    logger.info(f"Restored {result.rowcount} soft-deleted model(s) for provider '{request.name}'")

                # Commit the provider and model restoration before syncing
                # This is needed because _sync_default_models_for_provider opens a new session
                # that can't see uncommitted changes from this session
                await session.commit()

                provider_pydantic = deleted_provider.to_pydantic()

                # For BYOK providers, automatically sync available models
                # This will add any new models and remove any that are no longer available
                if is_byok:
                    await self._sync_default_models_for_provider(provider_pydantic, actor)

                return provider_pydantic

            # Create provider with the appropriate category
            provider_data = request.model_dump()

            # Unset deprecated api_key and access_key as to not write plaintext values, api_key_enc and access_key_enc will be set below
            provider_data.pop("api_key", None)
            provider_data.pop("access_key", None)

            provider_data["provider_category"] = ProviderCategory.byok if is_byok else ProviderCategory.base
            provider = PydanticProvider(**provider_data)

            # if provider.name == provider.provider_type.value:
            #     raise ValueError("Provider name must be unique and different from provider type")

            # Fill in schema-default base_url if not provided
            # This ensures providers like ZAI get their default endpoint persisted to DB
            # rather than relying on cast_to_subtype() at read time
            if provider.base_url is None:
                typed_provider = provider.cast_to_subtype()
                if typed_provider.base_url is not None:
                    provider.base_url = typed_provider.base_url

            # Only assign organization id for non-base providers
            # Base providers should be globally accessible (org_id = None)
            if is_byok:
                provider.organization_id = actor.organization_id

            # Lazily create the provider id prior to persistence
            provider.resolve_identifier()

            # Explicitly populate encrypted fields from plaintext (async to avoid blocking event loop)
            if request.api_key is not None:
                provider.api_key_enc = await Secret.from_plaintext_async(request.api_key)
            if request.access_key is not None:
                provider.access_key_enc = await Secret.from_plaintext_async(request.access_key)

            new_provider = ProviderModel(**provider.model_dump(to_orm=True, exclude_unset=True))
            await new_provider.create_async(session, actor=actor)
            provider_pydantic = new_provider.to_pydantic()

            # For BYOK providers, automatically sync available models
            if is_byok:
                await self._sync_default_models_for_provider(provider_pydantic, actor)

            return provider_pydantic

    @enforce_types
    @raise_on_invalid_id(param_name="provider_id", expected_prefix=PrimitiveType.PROVIDER)
    @trace_method
    async def update_provider_async(self, provider_id: str, provider_update: ProviderUpdate, actor: PydanticUser) -> PydanticProvider:
        """Update provider details."""
        async with _the_registry().async_session() as session:
            # Retrieve the existing provider by ID
            existing_provider = await ProviderModel.read_async(
                db_session=session, identifier=provider_id, actor=actor, check_is_deleted=True
            )

            # Update only the fields that are provided in ProviderUpdate
            update_data = provider_update.model_dump(to_orm=True, exclude_unset=True, exclude_none=True)

            # Handle encryption for api_key if provided
            # Only re-encrypt if the value has actually changed
            if "api_key" in update_data and update_data["api_key"] is not None:
                # Check if value changed
                existing_api_key = None
                if existing_provider.api_key_enc:
                    existing_secret = Secret.from_encrypted(existing_provider.api_key_enc)
                    existing_api_key = await existing_secret.get_plaintext_async()

                # Only re-encrypt if different (async to avoid blocking event loop)
                if existing_api_key != update_data["api_key"]:
                    api_key_secret = await Secret.from_plaintext_async(update_data["api_key"])
                    existing_provider.api_key_enc = api_key_secret.get_encrypted()

                # Remove from update_data since we set directly on existing_provider
                update_data.pop("api_key", None)
                update_data.pop("api_key_enc", None)

            # Handle encryption for access_key if provided
            # Only re-encrypt if the value has actually changed
            if "access_key" in update_data and update_data["access_key"] is not None:
                # Check if value changed
                existing_access_key = None
                if existing_provider.access_key_enc:
                    existing_secret = Secret.from_encrypted(existing_provider.access_key_enc)
                    existing_access_key = await existing_secret.get_plaintext_async()

                # Only re-encrypt if different (async to avoid blocking event loop)
                if existing_access_key != update_data["access_key"]:
                    access_key_secret = await Secret.from_plaintext_async(update_data["access_key"])
                    existing_provider.access_key_enc = access_key_secret.get_encrypted()

                # Remove from update_data since we set directly on existing_provider
                update_data.pop("access_key", None)
                update_data.pop("access_key_enc", None)

            # Apply remaining updates
            for key, value in update_data.items():
                setattr(existing_provider, key, value)

            # Commit the updated provider
            await existing_provider.update_async(session, actor=actor)
            return existing_provider.to_pydantic()

    @enforce_types
    @raise_on_invalid_id(param_name="provider_id", expected_prefix=PrimitiveType.PROVIDER)
    async def update_provider_last_synced_async(self, provider_id: str, actor: Optional[PydanticUser] = None) -> None:
        """Update the last_synced timestamp for a provider.

        Note: actor is optional to support system-level operations (e.g., during server initialization
        for global providers). When actor is provided, org-scoping is enforced.
        """
        from datetime import datetime, timezone

        async with _the_registry().async_session() as session:
            provider = await ProviderModel.read_async(db_session=session, identifier=provider_id, actor=actor)
            provider.last_synced = datetime.now(timezone.utc)
            await session.commit()

    @enforce_types
    @raise_on_invalid_id(param_name="provider_id", expected_prefix=PrimitiveType.PROVIDER)
    @trace_method
    async def delete_provider_by_id_async(self, provider_id: str, actor: PydanticUser):
        """Delete a provider and its associated models."""
        async with _the_registry().async_session() as session:
            # Clear api key field
            existing_provider = await ProviderModel.read_async(
                db_session=session, identifier=provider_id, actor=actor, check_is_deleted=True
            )
            existing_provider.api_key_enc = None
            existing_provider.access_key_enc = None

            # Only accessing these deprecated fields to clear, which may trigger a warning
            existing_provider.api_key = None
            existing_provider.access_key = None

            logger.info("Soft deleting provider with id: %s", provider_id)

            await existing_provider.update_async(session, actor=actor)

            # Soft delete all models associated with this provider
            provider_models = await ProviderModelORM.list_async(
                db_session=session,
                provider_id=provider_id,
                check_is_deleted=True,
            )
            for model in provider_models:
                await model.delete_async(session, actor=actor)

            # Soft delete in provider table
            await existing_provider.delete_async(session, actor=actor)

            # context manager now handles commits
            # await session.commit()

    @enforce_types
    @trace_method
    async def list_providers_async(
        self,
        actor: PydanticUser,
        name: Optional[str] = None,
        provider_type: Optional[ProviderType] = None,
        provider_category: Optional[List[ProviderCategory]] = None,
        before: Optional[str] = None,
        after: Optional[str] = None,
        limit: Optional[int] = 50,
        ascending: bool = False,
    ) -> List[PydanticProvider]:
        """
        List all providers with pagination support.
        Returns both global providers (organization_id=NULL) and organization-specific providers.
        """
        filter_kwargs = {}
        if name:
            filter_kwargs["name"] = name
        if provider_type:
            filter_kwargs["provider_type"] = provider_type
        async with _the_registry().async_session() as session:
            # Get organization-specific providers
            org_providers = await ProviderModel.list_async(
                db_session=session,
                before=before,
                after=after,
                limit=limit,
                actor=actor,
                ascending=ascending,
                check_is_deleted=True,
                **filter_kwargs,
            )

            # Get global providers (base providers with organization_id=NULL)
            global_filter_kwargs = {**filter_kwargs, "organization_id": None}
            global_providers = await ProviderModel.list_async(
                db_session=session,
                before=before,
                after=after,
                limit=limit,
                ascending=ascending,
                check_is_deleted=True,
                **global_filter_kwargs,
            )

            # Combine both lists
            all_providers = []
            if not provider_category:
                all_providers = org_providers + global_providers
            else:
                if ProviderCategory.byok in provider_category:
                    all_providers += org_providers
                if ProviderCategory.base in provider_category:
                    all_providers += global_providers

            # Remove deprecated api_key and access_key fields from the response
            for provider in all_providers:
                provider.api_key = None
                provider.access_key = None

            return [provider.to_pydantic() for provider in all_providers]

    @enforce_types
    @trace_method
    def list_providers(
        self,
        actor: PydanticUser,
        name: Optional[str] = None,
        provider_type: Optional[ProviderType] = None,
        before: Optional[str] = None,
        after: Optional[str] = None,
        limit: Optional[int] = 50,
        ascending: bool = False,
    ) -> List[PydanticProvider]:
        """
        List all providers with pagination support (synchronous version).
        Returns both global providers (organization_id=NULL) and organization-specific providers.
        """
        filter_kwargs = {}
        if name:
            filter_kwargs["name"] = name
        if provider_type:
            filter_kwargs["provider_type"] = provider_type
        with _the_registry().get_session() as session:
            # Get organization-specific providers
            org_providers = ProviderModel.list(
                db_session=session,
                before=before,
                after=after,
                limit=limit,
                actor=actor,
                ascending=ascending,
                check_is_deleted=True,
                **filter_kwargs,
            )

            # Get global providers (base providers with organization_id=NULL)
            global_filter_kwargs = {**filter_kwargs, "organization_id": None}
            global_providers = ProviderModel.list(
                db_session=session,
                before=before,
                after=after,
                limit=limit,
                ascending=ascending,
                check_is_deleted=True,
                **global_filter_kwargs,
            )

            # Combine both lists
            all_providers = org_providers + global_providers

            return [provider.to_pydantic() for provider in all_providers]

    @enforce_types
    @raise_on_invalid_id(param_name="provider_id", expected_prefix=PrimitiveType.PROVIDER)
    @trace_method
    async def get_provider_async(self, provider_id: str, actor: PydanticUser) -> PydanticProvider:
        async with _the_registry().async_session() as session:
            # First try to get as organization-specific provider
            try:
                provider_model = await ProviderModel.read_async(db_session=session, identifier=provider_id, actor=actor)
                return provider_model.to_pydantic()
            except Exception:
                # If not found, try to get as global provider (organization_id=NULL)
                from sqlalchemy import select

                stmt = select(ProviderModel).where(
                    ProviderModel.id == provider_id,
                    ProviderModel.organization_id.is_(None),
                    ProviderModel.is_deleted == False,
                )
                result = await session.execute(stmt)
                provider_model = result.scalar_one_or_none()
                if provider_model:
                    # Remove deprecated api_key and access_key fields from the response
                    provider_model.api_key = None
                    provider_model.access_key = None
                    return provider_model.to_pydantic()
                else:
                    from letta.orm.errors import NoResultFound

                    raise NoResultFound(f"Provider not found with id='{provider_id}'")

    @enforce_types
    @trace_method
    def get_provider_id_from_name(self, provider_name: Union[str, None], actor: PydanticUser) -> Optional[str]:
        providers = self.list_providers(name=provider_name, actor=actor)
        return providers[0].id if providers else None

    @enforce_types
    @trace_method
    def get_override_key(self, provider_name: Union[str, None], actor: PydanticUser) -> Optional[str]:
        providers = self.list_providers(name=provider_name, actor=actor)
        if providers:
            # Decrypt the API key before returning
            api_key_secret = providers[0].api_key_enc
            return api_key_secret.get_plaintext() if api_key_secret else None
        return None

    @enforce_types
    @trace_method
    async def get_override_key_async(self, provider_name: Union[str, None], actor: PydanticUser) -> Optional[str]:
        providers = await self.list_providers_async(name=provider_name, actor=actor)
        if providers:
            # Decrypt the API key before returning
            api_key_secret = providers[0].api_key_enc
            return await api_key_secret.get_plaintext_async() if api_key_secret else None
        return None

    @enforce_types
    @trace_method
    async def get_bedrock_credentials_async(
        self, provider_name: Union[str, None], actor: PydanticUser
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        providers = await self.list_providers_async(name=provider_name, actor=actor)
        if providers:
            # Decrypt the credentials before returning
            access_key_secret = providers[0].access_key_enc
            api_key_secret = providers[0].api_key_enc
            access_key = await access_key_secret.get_plaintext_async() if access_key_secret else None
            secret_key = await api_key_secret.get_plaintext_async() if api_key_secret else None
            region = providers[0].region
            return access_key, secret_key, region
        return None, None, None

    @enforce_types
    @trace_method
    def get_azure_credentials(
        self, provider_name: Union[str, None], actor: PydanticUser
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        providers = self.list_providers(name=provider_name, actor=actor)
        if providers:
            # Decrypt the API key before returning
            api_key_secret = providers[0].api_key_enc
            api_key = api_key_secret.get_plaintext() if api_key_secret else None
            base_url = providers[0].base_url
            api_version = providers[0].api_version
            return api_key, base_url, api_version
        return None, None, None

    @enforce_types
    @trace_method
    async def get_azure_credentials_async(
        self, provider_name: Union[str, None], actor: PydanticUser
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        providers = await self.list_providers_async(name=provider_name, actor=actor)
        if providers:
            # Decrypt the API key before returning
            api_key_secret = providers[0].api_key_enc
            api_key = await api_key_secret.get_plaintext_async() if api_key_secret else None
            base_url = providers[0].base_url
            api_version = providers[0].api_version
            return api_key, base_url, api_version
        return None, None, None

    @enforce_types
    @trace_method
    async def check_provider_api_key(self, provider_check: ProviderCheck) -> None:
        provider = PydanticProvider(
            name=provider_check.provider_type.value,
            provider_type=provider_check.provider_type,
            api_key_enc=Secret.from_plaintext(provider_check.api_key),
            provider_category=ProviderCategory.byok,
            access_key_enc=Secret.from_plaintext(provider_check.access_key) if provider_check.access_key else None,
            region=provider_check.region,
            base_url=provider_check.base_url,
            api_version=provider_check.api_version,
        ).cast_to_subtype()

        # TODO: add more string sanity checks here before we hit actual endpoints
        if not provider.api_key_enc or not await provider.api_key_enc.get_plaintext_async():
            raise ValueError("API key is required!")

        await provider.check_api_key()

    async def _sync_default_models_for_provider(self, provider: PydanticProvider, actor: PydanticUser) -> None:
        """Sync models for a newly created BYOK provider by querying the provider's API."""
        try:
            # Use cast_to_subtype() which properly handles all provider types and preserves api_key_enc
            typed_provider = provider.cast_to_subtype()
            llm_models = await typed_provider.list_llm_models_async()
            embedding_models = await typed_provider.list_embedding_models_async()

            await self.sync_provider_models_async(
                provider=provider,
                llm_models=llm_models,
                embedding_models=embedding_models,
                organization_id=actor.organization_id,
            )
            await self.update_provider_last_synced_async(provider.id, actor=actor)

        except Exception as e:
            logger.error(f"Failed to sync models for provider '{provider.name}': {e}")
            # Don't fail provider creation if model sync fails

    @enforce_types
    @trace_method
    async def sync_base_providers(self, base_providers: list[PydanticProvider], actor: PydanticUser) -> None:
        """
        Sync base providers (from environment) to database (idempotent).

        This method is safe to call from multiple pods simultaneously as it:
        1. Checks if provider exists before creating
        2. Handles race conditions with UniqueConstraintViolationError
        3. Creates providers that don't exist. Of those that do, only the address follows the environment:
           every worker has the same one, so they can't disagree

        Args:
            base_providers: List of base provider instances from environment variables
            actor: User actor for database operations
        """
        from letta.log import get_logger
        from letta.orm.errors import UniqueConstraintViolationError

        logger = get_logger(__name__)
        logger.info(f"Syncing {len(base_providers)} base providers to database")

        async with _the_registry().async_session() as session:
            for provider in base_providers:
                try:
                    # Check if base provider already exists (base providers have organization_id=None)
                    existing_providers = await ProviderModel.list_async(
                        db_session=session,
                        name=provider.name,
                        organization_id=None,  # Base providers are global
                        limit=1,
                    )

                    if existing_providers:
                        # The base provider may be there but SOFT-DELETED:
                        # it was switched off for one start and is on
                        # again now. A base provider that stays deleted
                        # cannot be used, so it is restored.
                        _the_base = existing_providers[0]
                        _is_the_servers_own = _the_base.organization_id is None and _the_base.provider_category == ProviderCategory.base.value
                        if _is_the_servers_own and provider.base_url and _the_base.base_url != provider.base_url:
                            # An agent's model gets its address from here each time. With the old one,
                            # every request would be refused: the server's key goes to the configured address only.
                            _the_base.base_url = provider.base_url
                            await _the_base.update_async(session, actor=actor)
                            await session.commit()
                            logger.info(f"The base provider '{provider.name}' has a new address now, as the settings say")
                        if getattr(_the_base, "is_deleted", False):
                            _the_base.is_deleted = False
                            await _the_base.update_async(session, actor=actor)
                            await session.commit()
                            logger.info(f"Restored the base provider '{provider.name}' that had been deleted")
                        else:
                            logger.debug(f"Base provider '{provider.name}' already exists in database, skipping")
                        continue

                    # Convert Provider to ProviderCreate
                    # NOTE: Do NOT store API keys for base providers in the database.
                    # Base providers should always use environment variables for API keys.
                    # This ensures keys stay in sync with env vars and aren't duplicated in DB.
                    provider_create = ProviderCreate(
                        name=provider.name,
                        provider_type=provider.provider_type,
                        api_key="",  # Base providers use env vars, not DB-stored keys
                        access_key=None,
                        region=provider.region,
                        base_url=provider.base_url,
                        api_version=provider.api_version,
                    )

                    # Create the provider in the database as a base provider
                    await self.create_provider_async(request=provider_create, actor=actor, is_byok=False)
                    logger.info(f"Successfully initialized base provider '{provider.name}' to database")

                except UniqueConstraintViolationError:
                    # Race condition: another pod created this provider between our check and create
                    # This is expected and safe - just log and continue
                    logger.debug(f"Provider '{provider.name}' was created by another pod, skipping")
                except Exception as e:
                    # Log error but don't fail startup - provider initialization is not critical
                    logger.error(f"Failed to sync provider '{provider.name}' to database: {e}", exc_info=True)

    @enforce_types
    @trace_method
    async def sync_provider_models_async(
        self,
        provider: PydanticProvider,
        llm_models: List[LLMConfig],
        embedding_models: List[EmbeddingConfig],
        organization_id: Optional[str] = None,
    ) -> None:
        """Sync models from a provider to the database - adds new models and removes old ones."""
        from letta.log import get_logger

        logger = get_logger(__name__)
        logger.info(f"=== Starting sync for provider '{provider.name}' (ID: {provider.id}) ===")
        logger.info(f"  Organization ID: {organization_id}")
        logger.info(f"  LLM models to sync: {[m.handle for m in llm_models]}")
        logger.info(f"  Embedding models to sync: {[m.handle for m in embedding_models]}")

        async with _the_registry().async_session() as session:
            # Get all existing models for this provider and organization
            # We need to handle None organization_id specially for SQL NULL comparisons
            from sqlalchemy import and_, select

            # Build the query conditions
            if organization_id is None:
                # For global models (organization_id IS NULL), excluding soft-deleted
                stmt = select(ProviderModelORM).where(
                    and_(
                        ProviderModelORM.provider_id == provider.id,
                        ProviderModelORM.organization_id.is_(None),
                        ProviderModelORM.is_deleted == False,  # Filter out soft-deleted models
                    )
                )
                result = await session.execute(stmt)
                existing_models = list(result.scalars().all())
            else:
                # For org-specific models
                existing_models = await ProviderModelORM.list_async(
                    db_session=session,
                    check_is_deleted=True,  # Filter out soft-deleted models
                    **{
                        "provider_id": provider.id,
                        "organization_id": organization_id,
                    },
                )

            # Build sets of handles for incoming models
            incoming_llm_handles = {llm.handle for llm in llm_models}
            incoming_embedding_handles = {emb.handle for emb in embedding_models}
            all_incoming_handles = incoming_llm_handles | incoming_embedding_handles

            # Determine which models to remove (existing models not in the incoming list)
            models_to_remove = []
            for existing_model in existing_models:
                if existing_model.handle not in all_incoming_handles:
                    models_to_remove.append(existing_model)

            # Remove models that are no longer in the sync list
            for model_to_remove in models_to_remove:
                await model_to_remove.delete_async(session)
                logger.debug(f"Removed model {model_to_remove.handle} from provider {provider.name}")

            # Commit the deletions
            await session.commit()

            # Process LLM models - add new ones
            logger.info(f"Processing {len(llm_models)} LLM models for provider {provider.name}")
            for llm_config in llm_models:
                logger.info(f"  Checking LLM model: {llm_config.handle} (name: {llm_config.model})")

                # Check if model already exists by handle (excluding soft-deleted ones)
                existing = await ProviderModelORM.list_async(
                    db_session=session,
                    limit=1,
                    check_is_deleted=True,  # Filter out soft-deleted models
                    **{
                        "handle": llm_config.handle,
                        "organization_id": organization_id,
                        "model_type": "llm",  # Must check model_type since handle can be same for LLM and embedding
                    },
                )

                # Also check by name+provider_id (covers unique_model_per_provider_and_type constraint)
                if not existing:
                    existing = await ProviderModelORM.list_async(
                        db_session=session,
                        limit=1,
                        check_is_deleted=True,
                        **{
                            "name": llm_config.model,
                            "provider_id": provider.id,
                            "model_type": "llm",
                        },
                    )

                if not existing:
                    # The model may be there but SOFT-DELETED: the model
                    # server did not list it at the last start, and now
                    # it lists it again. The unique constraint on the
                    # table does not know about is_deleted, so a
                    # soft-deleted row blocks the creation of a new one
                    # and the model would stay deleted for good.
                    #
                    # So it is restored, with the values the model
                    # server reports now.
                    _the_restored = await _the_restore_a_model(
                        session=session,
                        handle=llm_config.handle,
                        name=llm_config.model,
                        provider_id=provider.id,
                        organization_id=organization_id,
                        model_type="llm",
                    )
                    if _the_restored is not None:
                        existing = [_the_restored]
                        logger.info(f"    Restored the LLM model {llm_config.handle} that had been deleted")

                if not existing:
                    logger.info(f"    Creating new LLM model {llm_config.handle}")
                    # Create new model entry
                    pydantic_model = PydanticProviderModel(
                        handle=llm_config.handle,
                        display_name=llm_config.model,
                        name=llm_config.model,
                        provider_id=provider.id,
                        organization_id=organization_id,
                        model_type="llm",
                        enabled=True,
                        model_endpoint_type=llm_config.model_endpoint_type,
                        max_context_window=llm_config.context_window,
                        supports_token_streaming=True,  # All OpenAI-compatible endpoints support streaming
                        supports_tool_calling=True,  # Assume true for LLMs for now
                    )

                    logger.info(
                        f"    Model data: handle={pydantic_model.handle}, name={pydantic_model.name}, "
                        f"model_type={pydantic_model.model_type}, provider_id={pydantic_model.provider_id}, "
                        f"org_id={pydantic_model.organization_id}"
                    )

                    model = ProviderModelORM(**pydantic_model.model_dump(to_orm=True))
                    result = await model.create_async(session, ignore_conflicts=True)
                    if result:
                        logger.info(f"    ✓ Successfully created LLM model {llm_config.handle}")
                    else:
                        logger.info(f"    LLM model {llm_config.handle} already exists (concurrent insert), skipping")
                else:
                    # Check if max_context_window or model_endpoint_type needs to be updated
                    existing_model = existing[0]
                    needs_update = False

                    if existing_model.max_context_window != llm_config.context_window:
                        logger.info(
                            f"    Updating LLM model {llm_config.handle} max_context_window: "
                            f"{existing_model.max_context_window} -> {llm_config.context_window}"
                        )
                        existing_model.max_context_window = llm_config.context_window
                        needs_update = True

                    if existing_model.model_endpoint_type != llm_config.model_endpoint_type:
                        logger.info(
                            f"    Updating LLM model {llm_config.handle} model_endpoint_type: "
                            f"{existing_model.model_endpoint_type} -> {llm_config.model_endpoint_type}"
                        )
                        existing_model.model_endpoint_type = llm_config.model_endpoint_type
                        needs_update = True

                    if needs_update:
                        await existing_model.update_async(session)
                    else:
                        logger.info(f"    LLM model {llm_config.handle} already exists (ID: {existing[0].id}), skipping")

            # Process embedding models - add new ones
            logger.info(f"Processing {len(embedding_models)} embedding models for provider {provider.name}")
            for embedding_config in embedding_models:
                logger.info(f"  Checking embedding model: {embedding_config.handle} (name: {embedding_config.embedding_model})")

                # Check if model already exists by handle (excluding soft-deleted ones)
                existing = await ProviderModelORM.list_async(
                    db_session=session,
                    limit=1,
                    check_is_deleted=True,  # Filter out soft-deleted models
                    **{
                        "handle": embedding_config.handle,
                        "organization_id": organization_id,
                        "model_type": "embedding",  # Must check model_type since handle can be same for LLM and embedding
                    },
                )

                # Also check by name+provider_id (covers unique_model_per_provider_and_type constraint)
                if not existing:
                    existing = await ProviderModelORM.list_async(
                        db_session=session,
                        limit=1,
                        check_is_deleted=True,
                        **{
                            "name": embedding_config.embedding_model,
                            "provider_id": provider.id,
                            "model_type": "embedding",
                        },
                    )

                if not existing:
                    # A model that comes back is restored, the same way
                    # as an LLM model.
                    _the_restored = await _the_restore_a_model(
                        session=session,
                        handle=embedding_config.handle,
                        name=embedding_config.embedding_model,
                        provider_id=provider.id,
                        organization_id=organization_id,
                        model_type="embedding",
                    )
                    if _the_restored is not None:
                        existing = [_the_restored]
                        logger.info(f"    Restored the embedding model {embedding_config.handle} that had been deleted")

                if not existing:
                    logger.info(f"    Creating new embedding model {embedding_config.handle}")
                    # Create new model entry
                    pydantic_model = PydanticProviderModel(
                        handle=embedding_config.handle,
                        display_name=embedding_config.embedding_model,
                        name=embedding_config.embedding_model,
                        provider_id=provider.id,
                        organization_id=organization_id,
                        model_type="embedding",
                        enabled=True,
                        model_endpoint_type=embedding_config.embedding_endpoint_type,
                        embedding_dim=embedding_config.embedding_dim if hasattr(embedding_config, "embedding_dim") else None,
                    )

                    logger.info(
                        f"    Model data: handle={pydantic_model.handle}, name={pydantic_model.name}, "
                        f"model_type={pydantic_model.model_type}, provider_id={pydantic_model.provider_id}, "
                        f"org_id={pydantic_model.organization_id}"
                    )

                    model = ProviderModelORM(**pydantic_model.model_dump(to_orm=True))
                    result = await model.create_async(session, ignore_conflicts=True)
                    if result:
                        logger.info(f"    ✓ Successfully created embedding model {embedding_config.handle}")
                    else:
                        logger.info(f"    Embedding model {embedding_config.handle} already exists (concurrent insert), skipping")
                else:
                    # Check if model_endpoint_type needs to be updated
                    existing_model = existing[0]
                    if existing_model.model_endpoint_type != embedding_config.embedding_endpoint_type:
                        logger.info(
                            f"    Updating embedding model {embedding_config.handle} model_endpoint_type: "
                            f"{existing_model.model_endpoint_type} -> {embedding_config.embedding_endpoint_type}"
                        )
                        existing_model.model_endpoint_type = embedding_config.embedding_endpoint_type
                        await existing_model.update_async(session)
                    else:
                        logger.info(f"    Embedding model {embedding_config.handle} already exists (ID: {existing[0].id}), skipping")

    @enforce_types
    @trace_method
    async def get_model_by_handle_async(
        self,
        handle: str,
        actor: PydanticUser,
        model_type: Optional[str] = None,
    ) -> Optional[PydanticProviderModel]:
        """Get a model by its handle. Handles are unique per organization."""
        async with _the_registry().async_session() as session:
            from sqlalchemy import and_, or_, select

            # Build conditions for the query
            conditions = [
                ProviderModelORM.handle == handle,
                ProviderModelORM.is_deleted == False,  # Filter out soft-deleted models
            ]

            if model_type:
                conditions.append(ProviderModelORM.model_type == model_type)

            # Search for models that are either:
            # 1. Organization-specific (matching actor's org)
            # 2. Global (organization_id is NULL)
            conditions.append(or_(ProviderModelORM.organization_id == actor.organization_id, ProviderModelORM.organization_id.is_(None)))

            stmt = select(ProviderModelORM).where(and_(*conditions))
            result = await session.execute(stmt)
            models = list(result.scalars().all())

            # a server (global) model wins over an org's own model on the same handle
            model = pick_model_for_handle(models, actor.organization_id)
            return model.to_pydantic() if model is not None else None

    @enforce_types
    @trace_method
    async def list_models_async(
        self,
        actor: PydanticUser,
        model_type: Optional[str] = None,
        provider_id: Optional[str] = None,
        enabled: Optional[bool] = True,
        limit: Optional[int] = None,
    ) -> List[PydanticProviderModel]:
        """List models available to an actor (both global and org-scoped)."""
        async with _the_registry().async_session() as session:
            # Build filters
            filters = {}
            if model_type:
                filters["model_type"] = model_type
            if provider_id:
                filters["provider_id"] = provider_id
            if enabled is not None:
                filters["enabled"] = enabled

            # Get org-scoped models (excluding soft-deleted ones)
            org_filters = {**filters, "organization_id": actor.organization_id}
            org_models = await ProviderModelORM.list_async(
                db_session=session,
                limit=limit,
                check_is_deleted=True,  # Filter out soft-deleted models
                **org_filters,
            )

            # Get global models - need to handle NULL organization_id specially
            from sqlalchemy import and_, select

            # Build conditions for global models query
            conditions = [
                ProviderModelORM.organization_id.is_(None),
                ProviderModelORM.is_deleted == False,  # Filter out soft-deleted models
            ]
            if model_type:
                conditions.append(ProviderModelORM.model_type == model_type)
            if provider_id:
                conditions.append(ProviderModelORM.provider_id == provider_id)
            if enabled is not None:
                conditions.append(ProviderModelORM.enabled == enabled)

            stmt = select(ProviderModelORM).where(and_(*conditions))
            if limit:
                stmt = stmt.limit(limit)
            result = await session.execute(stmt)
            global_models = list(result.scalars().all())

            # Combine and deduplicate by handle AND model_type (org-scoped takes precedence)
            # Use (handle, model_type) tuple as key since same handle can exist for LLM and embedding
            all_models = {(m.handle, m.model_type): m for m in global_models}
            all_models.update({(m.handle, m.model_type): m for m in org_models})

            models = [m.to_pydantic() for m in all_models.values()]

            from letta.settings import model_settings

            if model_settings.auto_mode_enabled and not provider_id and (model_type is None or model_type == "llm"):
                for handle in AUTO_MODE_HANDLES:
                    # Generate deterministic 8-char hex ID from handle
                    handle_hash = hashlib.sha256(handle.encode()).hexdigest()[:8]
                    models.append(
                        PydanticProviderModel(
                            id=f"model-{handle_hash}",
                            handle=handle,
                            name=handle.split("/")[1],
                            display_name=handle.split("/")[1],
                            provider_id="letta",
                            model_type="llm",
                            model_endpoint_type="openai",
                            enabled=True,
                            max_context_window=180000,
                            supports_token_streaming=True,
                            supports_tool_calling=True,
                        )
                    )

            return models

    @enforce_types
    @trace_method
    async def validate_llm_config_routing(self, llm_config: LLMConfig, actor: PydanticUser) -> LLMConfig:
        """ shared helper): ensure a config's endpoint/provider
        binding points at a SERVER-held endpoint whenever a server-held key
        would be attached.

        Semantics: rebuild from the handle (or refuse if unknown), then copy
        back the USER fields the incoming config carries:
        _LLM_USER_FIELDS) and the capped context_window; the routing and
        server-derived fields (_LLM_SERVER_FIELDS: endpoint, endpoint type,
        provider, handle, ...) always come from the server.
        Callers: create (agent_manager.create_agent_async), PATCH
        (agent_manager.update_agent_async) and import:
        agent_serialization_manager.import_file, after stripping the file's
        endpoint/provider); group/sleeptime copies route through
        create_agent_async and are covered transitively.:
        docstring corrected — the earlier claim listed callers that
        weren't wired.)"""
        rebuilt = await self.get_llm_config_from_handle(handle=llm_config.handle, actor=actor)
        # start from the server's config (routing, endpoint, provider,
        # handle, server-derived fields) and copy back every USER field the
        # incoming config actually carries. The old copy-back list (only
        # temperature, plus tool_calling_mode) silently reset
        # reasoning, max_tokens, parallel_tool_calls and the rest to defaults
        # on create, PATCH and every load. max_tokens / max_reasoning_tokens
        # are user choices, not caps: the rebuilt values are provider
        # DEFAULTS (16384 / 0), so min() against them was wrong.
        import warnings

        incoming_set = llm_config.model_fields_set
        # model_fields_set also counts values that LLMConfig's own
        # validators inject (put_inner_thoughts_in_kwargs, the max_tokens
        # "slot insurance" for local-looking endpoints, verbosity/max_tokens
        # by model name), and a config reloaded from a dump has every field
        # set. A value equal to what the validators derive for the incoming
        # config on their own is not a user choice: the server's value wins.
        try:
            baseline = LLMConfig(
                model=llm_config.model,
                model_endpoint_type=llm_config.model_endpoint_type,
                model_endpoint=llm_config.model_endpoint,
                context_window=llm_config.context_window,
                handle=llm_config.handle,
            )
        except Exception:
            baseline = None
        updates = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # parallel_tool_calls is deprecated
            for field in _LLM_USER_FIELDS:
                if field not in incoming_set:
                    continue
                value = getattr(llm_config, field)
                # the baseline was built from the routing fields only,
                # so any OTHER field in its model_fields_set was put there by
                # a validator. An incoming value equal to that injected value
                # is treated as injected, not as a user choice. (A user value
                # that happens to equal the injected one is indistinguishable
                # here; tracked for .42.)
                if baseline is not None and field in baseline.model_fields_set and value == getattr(baseline, field, object()):
                    continue
                updates[field] = value
            for field in _LLM_CAPPED_FIELDS:
                incoming = getattr(llm_config, field, None)
                server_value = getattr(rebuilt, field, None)
                if incoming is not None and server_value is not None:
                    updates[field] = min(incoming, server_value)
                elif incoming is not None:
                    updates[field] = incoming
        return rebuilt.model_copy(update=updates)

    async def resolve_handle_embedding(self, embedding_config: EmbeddingConfig, actor: PydanticUser) -> str:
        """resolve a handle for an embedding config with no handle, matching embedding
        models on name == embedding_model AND model_endpoint_type == embedding_endpoint_type.
        Exactly one match required; zero or ambiguous raises NoResultFound."""
        candidates = await self.list_models_async(actor, model_type="embedding")
        matches = [
            c
            for c in candidates
            if getattr(c, "name", None) == embedding_config.embedding_model
            and getattr(c, "model_endpoint_type", None) == embedding_config.embedding_endpoint_type
        ]
        if len(matches) == 1:
            return matches[0].handle
        from letta.orm.errors import NoResultFound

        raise NoResultFound(
            f"no embedding handle for model='{embedding_config.embedding_model}' "
            f"embedding_endpoint_type='{embedding_config.embedding_endpoint_type}' (matches={len(matches)})"
        )

    @trace_method
    async def validate_embedding_config_routing(self, embedding_config: EmbeddingConfig, actor: PydanticUser) -> EmbeddingConfig:
        """ v0.16.42: the one function every write of an embedding config goes through
        (agents create/PATCH, sources and folders create/PATCH, archives create; imports use the
        same handle rule in agent_serialization_manager). The config is rebuilt from its handle
        (resolved from model + endpoint type when absent) so the endpoint is always server-configured;
        only the user fields (_EMBEDDING_USER_FIELDS) are copied back. Unknown or ambiguous: refused."""
        from sqlalchemy.exc import NoResultFound as _SANoResultFound

        from letta.errors import LettaInvalidArgumentError
        from letta.orm.errors import NoResultFound

        handle = embedding_config.handle
        try:
            if not handle:
                handle = await self.resolve_handle_embedding(embedding_config, actor)
            rebuilt = await self.get_embedding_config_from_handle(handle=handle, actor=actor)
        except (NoResultFound, _SANoResultFound) as exc:
            raise LettaInvalidArgumentError(
                f"Embedding config refused: the server cannot resolve it to a configured embedding model ({exc}).",
                argument_name="embedding_config",
            ) from None
        # The POSTURE gate: the config that is about to be STORED
        # obeys the provider posture. This is the one function every
        # write of an embedding config goes through (agents
        # create/PATCH, sources and folders create/PATCH, archives
        # create), so gating here gates every path - and the config
        # gated is the REBUILT one, which is the one that is stored.
        from letta.llm_api.provider_posture import ProviderDisabled, check_config

        try:
            check_config(rebuilt)
        except ProviderDisabled as exc:
            raise LettaInvalidArgumentError(str(exc), argument_name="embedding_config") from None

        updates = {
            field: getattr(embedding_config, field)
            for field in _EMBEDDING_USER_FIELDS
            if field in embedding_config.model_fields_set and getattr(embedding_config, field) is not None
        }
        return rebuilt.model_copy(update=updates)

    @trace_method
    async def embedding_config_for_update(
        self,
        current: Optional[EmbeddingConfig],
        embedding_config: Optional[EmbeddingConfig],
        handle: Optional[str],
        actor: PydanticUser,
    ) -> Optional[EmbeddingConfig]:
        """v0.16.42: the embedding config to store on a source, folder or archive update, or None
        when the update doesn't touch it. A handle (the repair route) or a supplied config is resolved to
        the server's config for that model. Existing passages were embedded with the current model and
        dimension, so only a config with the same model and dimension is accepted, and there must be a
        current one to repair. The user fields (chunk size, batch size) are kept from the current config
        on a handle repair, or taken from the supplied config."""
        from sqlalchemy.exc import NoResultFound as _SANoResultFound

        from letta.errors import LettaInvalidArgumentError
        from letta.orm.errors import NoResultFound

        if handle is None and embedding_config is None:
            return None
        if current is None:
            raise LettaInvalidArgumentError(
                "There is no embedding model to repair here; the embedding model is set at creation.",
                argument_name="embedding",
            )
        if handle is not None:
            try:
                rebuilt = await self.get_embedding_config_from_handle(handle=handle, actor=actor)
            except (NoResultFound, _SANoResultFound):
                raise LettaInvalidArgumentError(f"Unknown embedding handle '{handle}'.", argument_name="embedding") from None
            rebuilt = rebuilt.model_copy(update={field: getattr(current, field) for field in _EMBEDDING_USER_FIELDS})
            # the REBUILT config obeys the posture: a handle that
            # resolves to a disabled cloud provider is refused here too,
            # so the repair route cannot store one.
            from letta.llm_api.provider_posture import ProviderDisabled, check_config

            try:
                check_config(rebuilt)
            except ProviderDisabled as exc:
                raise LettaInvalidArgumentError(str(exc), argument_name="embedding") from None
        else:
            rebuilt = await self.validate_embedding_config_routing(embedding_config, actor)
        if (rebuilt.embedding_model, rebuilt.embedding_dim) != (current.embedding_model, current.embedding_dim):
            raise LettaInvalidArgumentError(
                "The embedding model and dimension can't change on update (existing passages use them).",
                argument_name="embedding",
            )
        return rebuilt

    async def resolve_handle_llm(self, llm_config: LLMConfig, actor: PydanticUser) -> str:
        """resolve a handle for a config with no handle —
        match ProviderModel rows on name == model AND model_endpoint_type ==
        model_endpoint_type, LLM models only. Exactly one match required;
        zero or ambiguous raises (the caller converts to a named error)."""
        candidates = await self.list_models_async(actor, model_type="llm")
        matches = [
            c
            for c in candidates
            if getattr(c, "name", None) == llm_config.model
            and getattr(c, "model_endpoint_type", None) == llm_config.model_endpoint_type
        ]
        if len(matches) == 1:
            return matches[0].handle
        from letta.orm.errors import NoResultFound

        handles = [getattr(c, "handle", "?") for c in matches]
        raise NoResultFound(
            f"no handle resolution for model='{llm_config.model}' "
            f"model_endpoint_type='{llm_config.model_endpoint_type}' "
            f"(matches={len(matches)}: {handles})"
        )

    async def get_llm_config_from_handle(
        self,
        handle: str,
        actor: PydanticUser,
    ) -> LLMConfig:
        """Get an LLMConfig from a model handle.

        Args:
            handle: The model handle to look up
            actor: The user actor for permission checking

        Returns:
            LLMConfig constructed from the provider and model data

        Raises:
            NoResultFound: If the handle doesn't exist in the database or BYOK provider
        """
        from letta.llm_api.provider_posture import check_allowed
        from letta.orm.errors import NoResultFound
        from letta.settings import model_settings

        # Auto mode handles return a placeholder config for storage/persistence
        if handle in AUTO_MODE_HANDLES:
            if not model_settings.auto_mode_enabled:
                raise NoResultFound(f"Auto mode not enabled for handle='{handle}'")
            if handle == "letta/auto":
                model_name = "auto"
            elif handle == "letta/auto-fast":
                model_name = "auto-fast"
            else:
                model_name = "auto-chat"
            return LLMConfig(
                model=model_name,
                model_endpoint_type="openai",
                model_endpoint="",
                context_window=180000,
                handle=handle,
                max_tokens=8192,
                provider_name="letta",
                provider_category=ProviderCategory.base,
            )

        # Look up the model by handle in the database (for base providers)
        model = await self.get_model_by_handle_async(handle=handle, actor=actor, model_type="llm")

        if not model:
            redirected_handle = get_deprecated_google_handle_replacement(handle)
            if redirected_handle != handle:
                logger.warning(
                    "Model handle '%s' has been discontinued by Google; automatically using '%s' instead.",
                    handle,
                    redirected_handle,
                )
                handle = redirected_handle
                model = await self.get_model_by_handle_async(handle=handle, actor=actor, model_type="llm")

        if not model:
            # Model not in DB - check if it's from a BYOK provider
            # Handle format is "provider_name/model_name"
            if "/" in handle:
                provider_name, model_name = handle.split("/", 1)
                byok_providers = await self.list_providers_async(
                    actor=actor,
                    name=provider_name,
                    provider_category=[ProviderCategory.byok],
                )
                if byok_providers:
                    # Fetch models dynamically from BYOK provider
                    provider = byok_providers[0]
                    # the posture gate applies to handle resolution too: an
                    # operator-off provider's config is not handed out (its
                    # token-count API would otherwise receive message text).
                    # Judge the PROVIDER'S OWN endpoint: a BYOK openai
                    # provider pointing at a generic gateway is not the
                    # OpenAI cloud (with no base_url the fallback would
                    # otherwise consult the server's OPENAI_API_BASE).
                    check_allowed(provider.provider_type, provider.base_url)
                    typed_provider = provider.cast_to_subtype()
                    try:
                        all_llm_configs = await typed_provider.list_llm_models_async()
                        # Match by handle first (original logic)
                        llm_configs = [config for config in all_llm_configs if config.handle == handle]
                        # Fallback to match by model name (original logic)
                        if not llm_configs:
                            llm_configs = [config for config in all_llm_configs if config.model == model_name]
                        if llm_configs:
                            return llm_configs[0]
                    except Exception as e:
                        logger.warning(f"Failed to fetch models from BYOK provider {provider_name}: {e}")

            raise NoResultFound(f"LLM model not found with handle='{handle}'")

        # Get the provider for this model and cast to subtype to access provider-specific methods
        provider = await self.get_provider_async(provider_id=model.provider_id, actor=actor)
        # the posture gate applies here too, judged by the provider's own
        # endpoint (see the BYOK branch above)
        check_allowed(provider.provider_type, provider.base_url)
        typed_provider = provider.cast_to_subtype()

        # Get the default max_output_tokens from the provider (provider-specific logic)
        max_tokens = typed_provider.get_default_max_output_tokens(model.name)

        # Determine the model endpoint (v0.16.42: one helper for LLM and embedding handles)
        model_endpoint = provider_endpoint(typed_provider, provider.provider_type)

        # Construct the LLMConfig from the model and provider data.
        # SGLang providers get return_token_ids/return_logprobs=True so the native
        # adapter is used and token IDs are returned for RL training.
        is_sglang = provider.provider_type == ProviderType.sglang
        llm_config = LLMConfig(
            model=model.name,
            model_endpoint_type=model.model_endpoint_type,
            model_endpoint=model_endpoint,
            context_window=model.max_context_window or 16384,  # Default if not set
            handle=model.handle,
            provider_name=provider.name,
            provider_category=provider.provider_category,
            max_tokens=max_tokens,
            return_token_ids=is_sglang,
            return_logprobs=is_sglang,
        )

        return llm_config

    @enforce_types
    @trace_method
    async def get_embedding_config_from_handle(
        self,
        handle: str,
        actor: PydanticUser,
    ) -> EmbeddingConfig:
        """Get an EmbeddingConfig from a model handle.

        Args:
            handle: The model handle to look up
            actor: The user actor for permission checking

        Returns:
            EmbeddingConfig constructed from the provider and model data

        Raises:
            NoResultFound: If the handle doesn't exist in the database or BYOK provider
        """
        from letta.orm.errors import NoResultFound

        # Look up the model by handle in the database (for base providers)
        model = await self.get_model_by_handle_async(handle=handle, actor=actor, model_type="embedding")

        if not model:
            # Model not in DB - check if it's from a BYOK provider
            # Handle format is "provider_name/model_name"
            if "/" in handle:
                provider_name, _model_name = handle.split("/", 1)
                byok_providers = await self.list_providers_async(
                    actor=actor,
                    name=provider_name,
                    provider_category=[ProviderCategory.byok],
                )
                if byok_providers:
                    # Fetch models dynamically from BYOK provider
                    provider = byok_providers[0]
                    typed_provider = provider.cast_to_subtype()
                    try:
                        all_embedding_configs = await typed_provider.list_embedding_models_async()
                        # Match by handle (original logic - no model_name fallback for embeddings)
                        embedding_configs = [config for config in all_embedding_configs if config.handle == handle]
                        if embedding_configs:
                            return embedding_configs[0]
                    except Exception as e:
                        logger.warning(f"Failed to fetch embedding models from BYOK provider {provider_name}: {e}")

            raise NoResultFound(f"Embedding model not found with handle='{handle}'")

        # Get the provider for this model
        provider = await self.get_provider_async(provider_id=model.provider_id, actor=actor)
        typed_provider = provider.cast_to_subtype()

        # Construct the EmbeddingConfig from the model and provider data. v0.16.42: the same
        # endpoint the LLM path uses (Ollama: its OpenAI-compatible /v1 base, as Ollama's own
        # embedding listing does), never a URL guessed from the provider type.
        embedding_config = EmbeddingConfig(
            embedding_model=model.name,
            embedding_endpoint_type=model.model_endpoint_type,
            embedding_endpoint=provider_endpoint(typed_provider, provider.provider_type),
            embedding_dim=model.embedding_dim or 1536,  # Use model's dimension or default
            embedding_chunk_size=300,  # Default chunk size
            handle=model.handle,
        )

        return embedding_config
