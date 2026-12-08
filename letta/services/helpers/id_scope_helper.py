"""Organization-scoped id checks for request-supplied id lists.

Every manager path that takes ids from a request body must look each one
up WITH `organization_id == actor.organization_id`; one foreign or
missing id refuses the whole request (404 via NoResultFound) and nothing
is written. The error names no ids — a count only — so ids from another
organization are never echoed back.
"""

from typing import List, Type

from sqlalchemy import select

from letta.orm.errors import NoResultFound


async def assert_ids_in_organization_async(session, model: Type, ids: List[str], organization_id: str, label: str) -> None:
    """Assert every id in `ids` names a row of `model` inside
    `organization_id`; otherwise raise NoResultFound (→ 404) with the
    count of the offenders, never the ids themselves. A no-op for an
    empty list. Soft-deleted rows do not count: where the model carries
    `is_deleted`, a soft-deleted id is refused like a missing one."""
    ids = [i for i in ids if i]
    if not ids:
        return
    query = select(model.id).where(model.id.in_(ids), model.organization_id == organization_id)
    if hasattr(model, "is_deleted"):
        query = query.where(model.is_deleted == False)  # noqa: E712 — soft-deleted rows do not resolve
    result = await session.execute(query)
    found = {row[0] for row in result.all()}
    missing = [i for i in ids if i not in found]
    if missing:
        raise NoResultFound(f"{len(missing)} {label} id(s) not found in this organization")
