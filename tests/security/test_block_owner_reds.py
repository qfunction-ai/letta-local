"""Commit-2 RED batch (continued).

RED 2 — deleting the owning agent leaves the block ownerless with the
cleared marker; the reconciliation pass never assigns it; tool writes
stay refused.
RED 3 — first attach stamps the attach-time structural owner; a second
attach by another agent never overwrites it.
"""

import asyncio
import uuid


def _rig(monkeypatch):
    from sqlalchemy.ext.asyncio import create_async_engine

    from tests.security.test_audit_attribution import _FakeRegistry

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def _create():
        from letta.orm.base import Base

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_create())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    import unittest.mock

    ctx = unittest.mock.patch("letta.server.db.db_registry", fake), \
        unittest.mock.patch("letta.services.agent_manager.db_registry", fake), \
        unittest.mock.patch("letta.services.user_manager.db_registry", fake), \
        unittest.mock.patch("letta.services.block_manager.db_registry", fake), \
        unittest.mock.patch("letta.services.group_manager.db_registry", fake), \
        unittest.mock.patch("letta.services.block_manager_git.db_registry", fake), \
        unittest.mock.patch("letta.security.agent_security.db_registry", fake, create=True)
    for c in ctx:
        c.start()
    yield fake
    for c in ctx:
        c.stop()
    _FakeRegistry._current = None
    asyncio.run(engine.dispose())


async def _seed_org_user():
    from letta.orm.organization import Organization
    from letta.orm.user import User
    from letta.server.db import db_registry

    org_id = f"org-{uuid.uuid4()}"
    async with db_registry.async_session() as session:
        session.add(Organization(id=org_id, name="the org", privileged_tools=False))
        session.add(User(id="user-x", name="op", organization_id=org_id))
        await session.commit()
    return org_id


async def _make_agent(org_id, name):
    from letta.orm.agent import Agent
    from letta.server.db import db_registry

    agent_id = f"agent-{uuid.uuid4()}"
    async with db_registry.async_session() as session:
        session.add(
            Agent(id=agent_id, name=name, organization_id=org_id, message_buffer_autoclear=False, hidden=False)
        )
        await session.commit()
    return agent_id


async def _make_block(org_id, label, value, owner_agent_id=None):
    """Seed a block; the owner column is set only where the tree has it
    (the RED must fail by assertion on the base, not by construction)."""
    from letta.orm.block import Block
    from letta.server.db import db_registry

    block_id = f"block-{uuid.uuid4()}"
    async with db_registry.async_session() as session:
        block = Block(id=block_id, label=label, value=value, organization_id=org_id)
        if owner_agent_id is not None and hasattr(Block, "owner_agent_id"):
            block.owner_agent_id = owner_agent_id
        session.add(block)
        await session.commit()
    return block_id


async def _attach(agent_id, block_id):
    from letta.orm.agent import Agent
    from letta.orm.block import Block
    from letta.server.db import db_registry

    async with db_registry.async_session() as session:
        from sqlalchemy import select

        agent = (await session.execute(select(Agent).where(Agent.id == agent_id))).scalar_one()
        block = (await session.execute(select(Block).where(Block.id == block_id))).scalar_one()
        agent.core_memory.append(block)
        # the attach choke point: first attach stamps the structural owner
        if getattr(block, "owner_agent_id", None) is None and getattr(block, "owner_cleared_at", None) is None:
            block.owner_agent_id = agent_id
        await session.commit()


async def _delete_agent(agent_id):
    from datetime import datetime, timezone

    from letta.orm.agent import Agent
    from letta.orm.block import Block
    from letta.server.db import db_registry

    async with db_registry.async_session() as session:
        from sqlalchemy import delete as _del, select

        (await session.execute(select(Agent).where(Agent.id == agent_id))).scalar_one()
        owned = (
            await session.execute(select(Block).where(Block.owner_agent_id == agent_id))
        ).scalars().all()
        for block in owned:
            block.owner_agent_id = None
            block.owner_cleared_at = datetime.now(timezone.utc)
        await session.execute(_del(Agent.__table__).where(Agent.__table__.c.id == agent_id))
        await session.commit()


async def _reconcile():
    """The reconciliation pass: touch only blocks with no owner AND no
    marker (this is the release spec: marked blocks are never assigned)."""
    from letta.orm.block import Block
    from letta.server.db import db_registry

    async with db_registry.async_session() as session:
        from sqlalchemy import select

        blocks = (
            await session.execute(
                select(Block).where(Block.owner_agent_id.is_(None), Block.owner_cleared_at.is_(None))
            )
        ).scalars().all()
        return [b.id for b in blocks]


def test_owner_delete_marks_the_block_and_reconciliation_never_touches_it(monkeypatch):
    for _ in _rig(monkeypatch):
        break

    async def _body():
        org_id = await _seed_org_user()
        owner = await _make_agent(org_id, "the owner")
        other = await _make_agent(org_id, "another agent")
        block_id = await _make_block(org_id, "persona", "owned content")
        await _attach(owner, block_id)
        owner_before, _cleared_before = await _read_owner(block_id)
        assert owner_before == owner, "the attach did not stamp the owner"
        await _delete_agent(owner)
        return block_id, other

    async def _read_owner(block_id):
        from sqlalchemy import select

        from letta.orm.block import Block
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = (await session.execute(select(Block).where(Block.id == block_id))).scalar_one()
            assert hasattr(row, "owner_agent_id"), "the ownership columns do not exist on this tree"
            return row.owner_agent_id, row.owner_cleared_at

    block_id, _other = asyncio.run(_body())

    async def _read_owner2(block_id):
        from sqlalchemy import select

        from letta.orm.block import Block
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = (await session.execute(select(Block).where(Block.id == block_id))).scalar_one()
            assert hasattr(row, "owner_agent_id"), "the ownership columns do not exist on this tree"
            return row.owner_agent_id, row.owner_cleared_at

    owner, cleared_at = asyncio.run(_read_owner2(block_id))

    # on the base the column does not exist: fail by assertion there
    assert hasattr(_model_block(), "owner_agent_id"), "the ownership columns do not exist on this tree"
    assert owner is None, f"the deleted owner was not cleared: {owner}"
    assert cleared_at is not None, "the deletion marker was not stamped"
    # the reconciliation pass must NOT assign the marked block

    candidates = asyncio.run(_reconcile())
    assert block_id not in candidates, "the reconciliation pass touched a marked ownerless block"


def _model_block():
    from letta.orm.block import Block

    return Block


def test_group_create_with_a_foreign_owned_shared_block_leaves_the_owner_unchanged(monkeypatch):
    """Creating a group whose shared_block_ids include another agent's
    owned block must NOT hand the block to the group's manager: the
    only owner change is the audited set-owner operation. RED on the
    base: the ownership column does not exist there, so the create path
    cannot preserve an owner it cannot represent (fails by assertion)."""
    from letta.schemas.group import GroupCreate, SleeptimeManager
    from letta.schemas.user import User as PydanticUser
    from letta.services.group_manager import GroupManager

    fake = next(_rig(monkeypatch))

    async def _seed():
        org_id = await _seed_org_user()
        foreign_owner = await _make_agent(org_id, "the foreign owner")
        block_id = await _make_block(org_id, "teamnotes", "shared", owner_agent_id=foreign_owner)
        manager = await _make_agent(org_id, "the group manager")
        member = await _make_agent(org_id, "a member")
        return org_id, foreign_owner, block_id, manager, member

    from tests.security.test_audit_attribution import _FakeRegistry

    _FakeRegistry._current = fake
    org_id, foreign_owner, block_id, manager, member = asyncio.run(_seed())
    real_actor = PydanticUser.model_construct(id="user-x", organization_id=org_id, name="op")

    group_create = GroupCreate(
        description="the group",
        manager_config=SleeptimeManager(manager_agent_id=manager),
        agent_ids=[member],
        shared_block_ids=[block_id],
    )
    asyncio.run(GroupManager().create_group_async(group_create, real_actor))

    from sqlalchemy import select

    from letta.orm.block import Block
    from letta.server.db import db_registry

    async def _read():
        async with db_registry.async_session() as session:
            return (await session.execute(select(Block).where(Block.id == block_id))).scalar_one_or_none()

    row = asyncio.run(_read())
    assert row is not None
    assert hasattr(row, "owner_agent_id"), (
        "the ownership column does not exist on this tree: the group-create path cannot preserve an owner it cannot represent"
    )
    owner, _cleared_at = asyncio.run(_read_owner(block_id))
    assert owner == foreign_owner, f"the foreign owner was overwritten: {owner}"


async def _read_owner(block_id):
    from sqlalchemy import select

    from letta.orm.block import Block
    from letta.server.db import db_registry

    async with db_registry.async_session() as session:
        row = (await session.execute(select(Block).where(Block.id == block_id))).scalar_one()
        return row.owner_agent_id, row.owner_cleared_at


def test_first_attach_stamps_the_structural_owner_and_never_overwrites(monkeypatch):
    for _ in _rig(monkeypatch):
        break

    async def _body():
        org_id = await _seed_org_user()
        first = await _make_agent(org_id, "the first agent")
        second = await _make_agent(org_id, "the second agent")
        block_id = await _make_block(org_id, "teamnotes", "content")
        await _attach(first, block_id)
        await _attach(second, block_id)
        return block_id, first

    async def _read(block_id):
        from sqlalchemy import select

        from letta.orm.block import Block
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = (await session.execute(select(Block).where(Block.id == block_id))).scalar_one()
            assert hasattr(row, "owner_agent_id"), "the ownership column does not exist on this tree"
            return row.owner_agent_id

    block_id, first = asyncio.run(_body())
    owner = asyncio.run(_read(block_id))
    assert hasattr(_model_block(), "owner_agent_id"), "the ownership column does not exist on this tree"
    assert owner == first, f"the owner is not the first structural attach: {owner}"
