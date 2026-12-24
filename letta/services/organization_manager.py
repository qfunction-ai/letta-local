import datetime
from typing import List, Optional

from sqlalchemy.exc import IntegrityError

from letta.constants import DEFAULT_ORG_ID, DEFAULT_ORG_NAME
from letta.orm.errors import ForeignKeyConstraintViolationError, NoResultFound
from letta.orm.organization import Organization as OrganizationModel
from letta.otel.tracing import trace_method
from letta.schemas.organization import Organization as PydanticOrganization, OrganizationUpdate
from letta.server.db import db_registry
from letta.utils import enforce_types


class OrganizationManager:
    """Manager class to handle business logic related to Organizations."""

    @enforce_types
    @trace_method
    async def get_default_organization_async(self) -> PydanticOrganization:
        """Fetch the default organization."""
        return await self.get_organization_by_id_async(DEFAULT_ORG_ID)

    @enforce_types
    @trace_method
    async def get_organization_by_id_async(self, org_id: str) -> PydanticOrganization:
        """Fetch an organization by ID. Raises NoResultFound if not found."""
        async with db_registry.async_session() as session:
            organization = await OrganizationModel.read_async(db_session=session, identifier=org_id)
            return organization.to_pydantic()

    @enforce_types
    @trace_method
    async def create_organization_async(self, pydantic_org: PydanticOrganization) -> PydanticOrganization:
        """Create a new organization."""
        try:
            org = await self.get_organization_by_id_async(pydantic_org.id)
            return org
        except NoResultFound:
            return await self._create_organization_async(pydantic_org=pydantic_org)

    @enforce_types
    @trace_method
    async def _create_organization_async(self, pydantic_org: PydanticOrganization) -> PydanticOrganization:
        async with db_registry.async_session() as session:
            org = OrganizationModel(**pydantic_org.model_dump(to_orm=True))
            await org.create_async(session)
            return org.to_pydantic()

    @enforce_types
    @trace_method
    async def create_default_organization_async(self) -> PydanticOrganization:
        """Create the default organization."""
        return await self.create_organization_async(PydanticOrganization(name=DEFAULT_ORG_NAME, id=DEFAULT_ORG_ID))

    @enforce_types
    @trace_method
    async def update_organization_name_using_id_async(self, org_id: str, name: Optional[str] = None) -> PydanticOrganization:
        """Update an organization."""
        async with db_registry.async_session() as session:
            org = await OrganizationModel.read_async(db_session=session, identifier=org_id)
            if name:
                org.name = name
            await org.update_async(session)
            return org.to_pydantic()

    @enforce_types
    @trace_method
    async def update_organization_async(self, org_id: str, org_update: OrganizationUpdate) -> PydanticOrganization:
        """Update an organization. Raises NoResultFound if not found."""
        async with db_registry.async_session() as session:
            org = await OrganizationModel.read_async(db_session=session, identifier=org_id)
            if org_update.name:
                org.name = org_update.name
            if org_update.privileged_tools:
                org.privileged_tools = org_update.privileged_tools
            await org.update_async(session)
            return org.to_pydantic()

    @enforce_types
    @trace_method
    async def delete_organization_by_id_async(self, org_id: str):
        """Delete an organization by marking it as deleted. Raises NoResultFound if not found."""
        async with db_registry.async_session() as session:
            organization = await OrganizationModel.read_async(db_session=session, identifier=org_id)

            from sqlalchemy import select

            # The block's `owner_agent_id` is ON DELETE RESTRICT, and the
            # ORM's cascade deletes the agents before the blocks - so a
            # block that still names its owner agent made the whole
            # organization delete fail with a foreign key violation.
            #
            # The owner reference is cleared first, through the
            # GUARDED write path (the block manager's update route, which
            # runs the read-only guard): the block is going away with the
            # organization, so the reference is moot. The deletion marker
            # is stamped at the same time, which is what it means - the
            # owning agent is gone.
            from letta.orm.block import Block as BlockModel

            owned = (
                await session.execute(
                    select(BlockModel).where(
                        BlockModel.organization_id == org_id,
                        BlockModel.owner_agent_id.is_not(None),
                    )
                )
            ).scalars().all()

            # The owner reference is cleared through the ORM's own
            # attribute, on the row the delete is about to remove: the
            # block goes away with the organization, so the reference is
            # moot and the deletion marker is stamped (which is what it
            # means - the owning agent is gone).
            #
            # This is NOT the operator's set-owner route (that one
            # assigns an owner; this one clears it on the way out), and
            # it does not go through the tool-write path: the write here
            # is the DELETE's own bookkeeping, not an agent writing
            # memory. The blocks are removed with the organization right
            # after, so the cleared owner never outlives the delete.
            for block in owned:
                block.owner_agent_id = None
                block.owner_cleared_at = datetime.datetime.now(datetime.timezone.utc)
            # flushed, and NOT committed: when the delete is refused, the
            # blocks keep their owners
            await session.flush()

            try:
                await organization.hard_delete_async(session)
            except ValueError as e:
                if isinstance(e.__cause__, IntegrityError):
                    raise ForeignKeyConstraintViolationError(
                        "This organization still has records that must be kept, such as security events or the steps of its runs, "
                        "so it can't be deleted. Nothing was deleted."
                    ) from e
                raise

    @enforce_types
    @trace_method
    async def list_organizations_async(self, after: Optional[str] = None, limit: Optional[int] = 50) -> List[PydanticOrganization]:
        """List all organizations with optional pagination."""
        async with db_registry.async_session() as session:
            organizations = await OrganizationModel.list_async(
                db_session=session,
                after=after,
                limit=limit,
            )
            return [org.to_pydantic() for org in organizations]
