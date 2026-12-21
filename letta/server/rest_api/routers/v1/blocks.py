from typing import TYPE_CHECKING, List, Literal, Optional

from fastapi import APIRouter, Body, Depends, Query

from letta.orm.block import Block as BlockModel
from letta.orm.errors import NoResultFound
from letta.schemas.agent import AgentRelationships, AgentState
from letta.schemas.block import Block, BlockResponse, BlockUpdate, CreateBlock
from letta.server.rest_api.dependencies import HeaderParams, get_headers, get_letta_server
from letta.server.server import SyncServer
from letta.services.helpers.id_scope_helper import assert_id_in_organization_async
from letta.utils import is_1_0_sdk_version
from letta.validators import (
    BlockDescriptionSearchQuery,
    BlockId,
    BlockLabelQuery,
    BlockLabelSearchQuery,
    BlockNameQuery,
    BlockValueSearchQuery,
    IdentityIdQuery,
)

if TYPE_CHECKING:
    pass

router = APIRouter(prefix="/blocks", tags=["blocks"])




def _refuse_a_reserved_label(exc: ValueError) -> "HTTPException":
    """A reserved label is a client error: answer 422, not 500.

    The check raises a ValueError naming the reserved label; letting it
    escape the route makes it a 500, which reads as a server fault.
    """
    from fastapi import HTTPException

    return HTTPException(status_code=422, detail=str(exc))

@router.get("/", response_model=List[BlockResponse], operation_id="list_blocks")
async def list_blocks(
    # query parameters
    label: BlockLabelQuery = None,
    templates_only: bool = Query(False, description="Whether to include only templates"),
    name: BlockNameQuery = None,
    identity_id: IdentityIdQuery = None,
    identifier_keys: Optional[List[str]] = Query(None, description="Search agents by identifier keys"),
    project_id: Optional[str] = Query(None, description="Search blocks by project id"),
    tags: Optional[List[str]] = Query(None, description="List of tags to filter blocks by"),
    match_all_tags: bool = Query(
        False,
        description="If True, only returns blocks that match ALL given tags. Otherwise, return blocks that have ANY of the passed-in tags.",
    ),
    limit: Optional[int] = Query(50, description="Number of blocks to return"),
    before: Optional[str] = Query(
        None,
        description="Block ID cursor for pagination. Returns blocks that come before this block ID in the specified sort order",
    ),
    after: Optional[str] = Query(
        None,
        description="Block ID cursor for pagination. Returns blocks that come after this block ID in the specified sort order",
    ),
    order: Literal["asc", "desc"] = Query(
        "asc", description="Sort order for blocks by creation time. 'asc' for oldest first, 'desc' for newest first"
    ),
    order_by: Literal["created_at"] = Query("created_at", description="Field to sort by"),
    label_search: BlockLabelSearchQuery = None,
    description_search: BlockDescriptionSearchQuery = None,
    value_search: BlockValueSearchQuery = None,
    connected_to_agents_count_gt: Optional[int] = Query(
        None,
        description=(
            "Filter blocks by the number of connected agents. "
            "If provided, returns blocks that have more than this number of connected agents."
        ),
    ),
    connected_to_agents_count_lt: Optional[int] = Query(
        None,
        description=(
            "Filter blocks by the number of connected agents. "
            "If provided, returns blocks that have less than this number of connected agents."
        ),
    ),
    connected_to_agents_count_eq: Optional[List[int]] = Query(
        None,
        description=(
            "Filter blocks by the exact number of connected agents. "
            "If provided, returns blocks that have exactly this number of connected agents."
        ),
    ),
    show_hidden_blocks: bool | None = Query(
        False,
        include_in_schema=False,
        description="If set to True, include blocks marked as hidden in the results.",
    ),
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    return await server.block_manager.get_blocks_async(
        actor=actor,
        label=label,
        is_template=templates_only,
        value_search=value_search,
        label_search=label_search,
        description_search=description_search,
        template_name=name,
        identity_id=identity_id,
        identifier_keys=identifier_keys,
        project_id=project_id,
        before=before,
        connected_to_agents_count_gt=connected_to_agents_count_gt,
        connected_to_agents_count_lt=connected_to_agents_count_lt,
        connected_to_agents_count_eq=connected_to_agents_count_eq,
        limit=limit,
        after=after,
        ascending=(order == "asc"),
        show_hidden_blocks=show_hidden_blocks,
        tags=tags,
        match_all_tags=match_all_tags,
    )


@router.get("/count", response_model=int, operation_id="count_blocks")
async def count_blocks(
    label: BlockLabelQuery = None,
    templates_only: bool = Query(False, description="Whether to include only templates"),
    name: BlockNameQuery = None,
    tags: Optional[List[str]] = Query(None, description="List of tags to filter blocks by"),
    match_all_tags: bool = Query(
        False,
        description="If True, only counts blocks that match ALL given tags. Otherwise, counts blocks that have ANY of the passed-in tags.",
    ),
    project_id: Optional[str] = Query(None, description="Search blocks by project id"),
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """
    Count all blocks with optional filtering.
    Supports the same filters as list_blocks for consistent querying.
    """
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)

    # If no filters are provided, use the simpler size_async method
    if all(param is None or param is False for param in [label, templates_only, name, tags, project_id]):
        return await server.block_manager.size_async(actor=actor)

    return await server.block_manager.count_blocks_async(
        actor=actor,
        label=label,
        is_template=templates_only,
        template_name=name,
        tags=tags,
        match_all_tags=match_all_tags,
        project_id=project_id,
    )


@router.post("/", response_model=BlockResponse, operation_id="create_block")
async def create_block(
    create_block: CreateBlock = Body(...),
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    block = Block(**create_block.model_dump())
    from letta.security.block_writer import PrincipalWriter

    try:
        return await server.block_manager.create_or_update_block_async(
            actor=actor, block=block, attribution=getattr(headers, "attribution", None), writer=PrincipalWriter(actor_id=actor.id)
        )
    except ValueError as exc:
        # a reserved label is a client error, not a server fault
        raise _refuse_a_reserved_label(exc) from exc


@router.patch("/{block_id}", response_model=BlockResponse, operation_id="modify_block")
async def modify_block(
    block_id: BlockId,
    block_update: BlockUpdate = Body(...),
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    from letta.security.block_writer import PrincipalWriter

    try:
        return await server.block_manager.update_block_async(
            block_id=block_id,
            block_update=block_update,
            actor=actor,
            attribution=getattr(headers, "attribution", None),
            writer=PrincipalWriter(actor_id=actor.id),
        )
    except ValueError as exc:
        # a reserved label is a client error, not a server fault
        raise _refuse_a_reserved_label(exc) from exc


@router.delete("/{block_id}", operation_id="delete_block")
async def delete_block(
    block_id: BlockId,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    from letta.security.block_writer import PrincipalWriter

    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    await server.block_manager.delete_block_async(block_id=block_id, actor=actor, writer=PrincipalWriter(actor_id=actor.id))


@router.get("/{block_id}", response_model=BlockResponse, operation_id="retrieve_block")
async def retrieve_block(
    block_id: BlockId,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    block = await server.block_manager.get_block_by_id_async(block_id=block_id, actor=actor)
    if block is None:
        raise NoResultFound(f"Block with id '{block_id}' not found")
    return block


@router.get("/{block_id}/agents", response_model=List[AgentState], operation_id="list_agents_for_block")
async def list_agents_for_block(
    block_id: BlockId,
    before: Optional[str] = Query(
        None,
        description="Agent ID cursor for pagination. Returns agents that come before this agent ID in the specified sort order",
    ),
    after: Optional[str] = Query(
        None,
        description="Agent ID cursor for pagination. Returns agents that come after this agent ID in the specified sort order",
    ),
    limit: Optional[int] = Query(50, description="Maximum number of agents to return"),
    order: Literal["asc", "desc"] = Query(
        "desc", description="Sort order for agents by creation time. 'asc' for oldest first, 'desc' for newest first"
    ),
    order_by: Literal["created_at"] = Query("created_at", description="Field to sort by"),
    include_relationships: list[str] | None = Query(
        None,
        description=(
            "Specify which relational fields (e.g., 'tools', 'sources', 'memory') to include in the response. "
            "If not provided, all relationships are loaded by default. "
            "Using this can optimize performance by reducing unnecessary joins."
            "This is a legacy parameter, and no longer supported after 1.0.0 SDK versions."
        ),
        deprecated=True,
    ),
    include: List[AgentRelationships] = Query(
        [],
        description=("Specify which relational fields to include in the response. No relationships are included by default."),
    ),
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """
    Retrieves all agents associated with the specified block.
    Raises a 404 if the block does not exist.
    """
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    # the block must belong to the caller's organization
    await assert_id_in_organization_async(BlockModel, block_id, actor.organization_id, "block")
    if include_relationships is None and is_1_0_sdk_version(headers):
        include_relationships = []  # don't default include all if using new SDK version
    agents = await server.block_manager.get_agents_for_block_async(
        block_id=block_id,
        before=before,
        after=after,
        limit=limit,
        ascending=(order == "asc"),
        include_relationships=include_relationships,
        include=include,
        actor=actor,
    )
    return agents


@router.patch("/{block_id}/identities/attach/{identity_id}", response_model=BlockResponse, operation_id="attach_identity_to_block")
async def attach_identity_to_block(
    identity_id: str,
    block_id: BlockId,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """
    Attach an identity to a block.
    """
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    await server.identity_manager.attach_block_async(
        identity_id=identity_id,
        block_id=block_id,
        actor=actor,
    )
    return await server.block_manager.get_block_by_id_async(block_id=block_id, actor=actor)


@router.patch("/{block_id}/identities/detach/{identity_id}", response_model=BlockResponse, operation_id="detach_identity_from_block")
async def detach_identity_from_block(
    identity_id: str,
    block_id: BlockId,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """
    Detach an identity from a block.
    """
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    await server.identity_manager.detach_block_async(
        identity_id=identity_id,
        block_id=block_id,
        actor=actor,
    )
    return await server.block_manager.get_block_by_id_async(block_id=block_id, actor=actor)


@router.patch("/{block_id}/owner", response_model=Block, operation_id="set_block_owner")
async def set_block_owner(
    block_id: str,
    owner_agent_id: Optional[str] = Body(None, embed=True, description="The agent whose tool calls may write this block (must be in the same organization). Pass null to clear the owner."),
    server: "SyncServer" = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """The audited operator operation that sets or clears a block's owner.

    The ONLY way an owner changes after the structural attach: a person
    or app assigns it, organization-checked, and the assignment is
    audited. Tools can never set it (the field is absent from
    BlockUpdate). Owner deletion clears the owner and stamps
    owner_cleared_at instead."""
    from fastapi import HTTPException

    from letta.orm.agent import Agent as AgentModel
    from letta.security.audit import AuditLogger, SecurityEventType

    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)

    async def _apply():
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            from sqlalchemy import select

            block = (await session.execute(select(BlockModel).where(BlockModel.id == block_id))).scalar_one_or_none()
            if block is None:
                raise HTTPException(status_code=404, detail=f"Block {block_id} not found")
            if owner_agent_id is not None:
                await assert_id_in_organization_async(AgentModel, owner_agent_id, actor.organization_id, "owner agent")
                # the target block must be visible from this actor's org too
                await assert_id_in_organization_async(BlockModel, block_id, actor.organization_id, "block")
            else:
                await assert_id_in_organization_async(BlockModel, block_id, actor.organization_id, "block")

            # the audited set-owner operation is a principal write: the
            # owner change is applied directly here (the schemas never
            # carry the field), then audited
            block.owner_agent_id = owner_agent_id
            if owner_agent_id is not None:
                # an operator ASSIGN clears the deletion marker: the
                # marker records that the owning agent was deleted and
                # the block was left ownerless. A new owner is a new
                # grant, so the marker goes.
                block.owner_cleared_at = None
            await session.commit()

            await AuditLogger().log(
                agent_id=owner_agent_id,
                organization_id=actor.organization_id,
                event_type=SecurityEventType.BLOCK_OWNER_SET.value,
                scope="organization",
                principal_id=actor.id,
                principal_scope="user",
                event_data={
                    "block_id": block_id,
                    "owner_agent_id": owner_agent_id,
                },
                actor_id=actor.id,
            )
            return block

    await _apply()
    result = await server.block_manager.get_block_by_id_async(block_id=block_id, actor=actor)
    if result is None:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail=f"Block {block_id} not found")
    return result
