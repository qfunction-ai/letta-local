import asyncio
from collections import OrderedDict
from typing import List, Optional

from sqlalchemy import select

from letta.constants import DEFAULT_ORG_ID
from letta.data_sources.redis_client import get_redis_client
from letta.helpers.decorators import async_redis_cache
from letta.log import get_logger
from letta.orm.errors import NoResultFound
from letta.orm.organization import Organization as OrganizationModel
from letta.orm.user import User as UserModel
from letta.otel.tracing import trace_method
from letta.schemas.user import User as PydanticUser, UserUpdate
from letta.server import db as _db_module

db_registry = _db_module.db_registry
from letta.settings import settings
from letta.utils import enforce_types

logger = get_logger(__name__)


# the JIT single-flight locks: one lock per (organization, issuer,
# subject), so concurrent first requests of DIFFERENT subjects never
# serialize behind each other. The map is bounded: past _JIT_LOCK_MAP_MAX
# entries the oldest lock is dropped (an OrderedDict), and eviction is
# safe by construction — a waiter holding a dropped lock still serializes
# its own create attempt, and the database's unique index remains the
# cross-replica guarantee either way.
_jit_lock_map: "OrderedDict[tuple, asyncio.Lock]" = OrderedDict()
_JIT_LOCK_MAP_MAX = 1024
_jit_lock_map_guard = asyncio.Lock()


async def _jit_lock_for(organization_id: str, external_issuer: str, external_subject: str) -> asyncio.Lock:
    key = (organization_id, external_issuer, external_subject)
    async with _jit_lock_map_guard:
        lock = _jit_lock_map.get(key)
        if lock is None:
            while len(_jit_lock_map) >= _JIT_LOCK_MAP_MAX:
                _jit_lock_map.popitem(last=False)
            lock = asyncio.Lock()
            _jit_lock_map[key] = lock
        else:
            _jit_lock_map.move_to_end(key)
    return lock


class UserManager:
    """Manager class to handle business logic related to Users."""

    DEFAULT_USER_NAME = "default_user"
    DEFAULT_USER_ID = "user-00000000-0000-4000-8000-000000000000"

    @enforce_types
    @trace_method
    async def create_default_actor_async(self, org_id: str = DEFAULT_ORG_ID) -> PydanticUser:
        """Create the default user."""
        async with db_registry.async_session() as session:
            # Make sure the org id exists
            try:
                await OrganizationModel.read_async(db_session=session, identifier=org_id)
            except NoResultFound:
                raise ValueError(f"No organization with {org_id} exists in the organization table.")

            # Try to retrieve the user
            try:
                actor = await UserModel.read_async(db_session=session, identifier=self.DEFAULT_USER_ID)
            except NoResultFound:
                # If it doesn't exist, make it
                actor = UserModel(id=self.DEFAULT_USER_ID, name=self.DEFAULT_USER_NAME, organization_id=org_id)
                await actor.create_async(session)
                await self._invalidate_actor_cache(self.DEFAULT_USER_ID)

            return actor.to_pydantic()

    @enforce_types
    @trace_method
    async def create_actor_async(self, pydantic_user: PydanticUser) -> PydanticUser:
        """Create a new user if it doesn't already exist (async version)."""
        async with db_registry.async_session() as session:
            new_user = UserModel(**pydantic_user.model_dump(to_orm=True))
            await new_user.create_async(session)
            await self._invalidate_actor_cache(new_user.id)
            return new_user.to_pydantic()

    @enforce_types
    @trace_method
    async def update_actor_async(self, user_update: UserUpdate) -> PydanticUser:
        """Update user details (async version). Raises NoResultFound if not found."""
        async with db_registry.async_session() as session:
            # Retrieve the existing user by ID
            existing_user = await UserModel.read_async(db_session=session, identifier=user_update.id)

            # Update only the fields that are provided in UserUpdate
            update_data = user_update.model_dump(to_orm=True, exclude_unset=True, exclude_none=True)
            for key, value in update_data.items():
                setattr(existing_user, key, value)

            # Commit the updated user
            await existing_user.update_async(session)
            await self._invalidate_actor_cache(user_update.id)
            return existing_user.to_pydantic()

    @enforce_types
    @trace_method
    async def delete_actor_by_id_async(self, user_id: str):
        """Delete a user and their associated records (agents, sources, mappings) asynchronously. Raises NoResultFound if not found."""
        async with db_registry.async_session() as session:
            # Delete from user table
            user = await UserModel.read_async(db_session=session, identifier=user_id)
            await user.hard_delete_async(session)
            await self._invalidate_actor_cache(user_id)

    @enforce_types
    @trace_method
    @async_redis_cache(key_func=lambda self, actor_id: f"actor_id:{actor_id}", model_class=PydanticUser)
    async def get_actor_by_id_async(self, actor_id: str) -> PydanticUser:
        """Fetch a user by ID asynchronously."""
        async with db_registry.async_session() as session:
            stmt = select(UserModel).where(UserModel.id == actor_id)
            result = await session.execute(stmt)
            user = result.scalar_one_or_none()

            if not user:
                raise NoResultFound(f"User not found with id={actor_id}")

            return user.to_pydantic()

    async def get_actor_by_external_identity_async(self, organization_id: str, external_issuer: str, external_subject: str) -> PydanticUser:
        """Fetch the user mapped to (org, external_issuer, external_subject)
        — the  verified-identity subject mapping, keyed on the
        `uq_users_external_identity` unique index."""
        async with db_registry.async_session() as session:
            stmt = select(UserModel).where(
                UserModel.organization_id == organization_id,
                UserModel.external_issuer == external_issuer,
                UserModel.external_subject == external_subject,
            )
            result = await session.execute(stmt)
            user = result.scalar_one_or_none()
            if not user:
                raise NoResultFound(f"User not found for external identity ({external_issuer}, {external_subject})")
            return user.to_pydantic()

    async def upsert_actor_by_external_identity_async(
        self, organization_id: str, external_issuer: str, external_subject: str, name: Optional[str] = None
    ) -> PydanticUser:
        """JIT provisioning: create the mapped user on the unique index,
        tolerating a concurrent creator. Two layers of serialization:
        a process-local single-flight lock (one event loop, many
        concurrent first requests) and the database's unique index
        itself — the cross-replica guarantee. A loser of the index race
        re-reads instead of racing."""
        import uuid as _uuid

        async def _read():
            async with db_registry.async_session() as session:
                stmt = select(UserModel).where(
                    UserModel.organization_id == organization_id,
                    UserModel.external_issuer == external_issuer,
                    UserModel.external_subject == external_subject,
                )
                result = await session.execute(stmt)
                user = result.scalar_one_or_none()
                return user.to_pydantic() if user else None

        lock = await _jit_lock_for(organization_id, external_issuer, external_subject)
        async with lock:
            existing = await _read()
            if existing:
                return existing
            async with db_registry.async_session() as session:
                user = UserModel(
                    id=f"user-{_uuid.uuid4()}",
                    organization_id=organization_id,
                    external_issuer=external_issuer,
                    external_subject=external_subject,
                    name=name or f"{external_subject} (provisioned)",
                    is_deleted=False,
                )
                session.add(user)
                try:
                    await session.commit()
                    await session.refresh(user)
                    return user.to_pydantic()
                except Exception:
                    await session.rollback()
            # lost the index race (another replica won): re-read
            existing = await _read()
            if existing:
                return existing
            raise RuntimeError(f"JIT provisioning could not resolve the concurrent create for ({external_issuer}, {external_subject})")

    @enforce_types
    @trace_method
    async def get_default_actor_async(self) -> PydanticUser:
        """Fetch the default user asynchronously. If it doesn't exist, create it."""
        try:
            return await self.get_actor_by_id_async(self.DEFAULT_USER_ID)
        except NoResultFound:
            return await self.create_default_actor_async(org_id=DEFAULT_ORG_ID)

    @enforce_types
    @trace_method
    async def get_actor_or_default_async(self, actor_id: Optional[str] = None):
        """Fetch the user or default user asynchronously.

        Args:
            actor_id: The actor ID to fetch. If None and no_default_actor is True, raises NoResultFound.

        Raises:
            NoResultFound: If actor_id is None and no_default_actor setting is True.
        """
        # Security check: if no_default_actor is enabled and actor_id is None, raise error
        if settings.no_default_actor and (actor_id is None or actor_id == self.DEFAULT_USER_ID):
            raise NoResultFound("Non-default Actor ID is required when no_default_actor is enabled")

        target_id = actor_id or self.DEFAULT_USER_ID

        try:
            return await self.get_actor_by_id_async(target_id)
        except NoResultFound:
            if not settings.no_default_actor:
                user = await self.create_default_actor_async(org_id=DEFAULT_ORG_ID)
                return user
            else:
                raise

    @enforce_types
    @trace_method
    async def list_actors_async(self, after: Optional[str] = None, limit: Optional[int] = 50) -> List[PydanticUser]:
        """List all users with optional pagination (async version)."""
        async with db_registry.async_session() as session:
            users = await UserModel.list_async(
                db_session=session,
                after=after,
                limit=limit,
            )
            return [user.to_pydantic() for user in users]

    async def _invalidate_actor_cache(self, actor_id: str) -> bool:
        """Invalidates the actor cache on CRUD operations.
        TODO (cliandy): see notes on redis cache decorator
        """
        try:
            redis_client = await get_redis_client()
            cache_key = self.get_actor_by_id_async.cache_key_func(self, actor_id)
            return (await redis_client.delete(cache_key)) > 0
        except Exception as e:
            logger.error(f"Failed to invalidate cache: {e}")
            return False
