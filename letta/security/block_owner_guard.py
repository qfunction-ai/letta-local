"""The owner check for agent tool writes.

Called from the block write functions with the block loaded in the
same session: the owner is read from the database, never from
tool-returned memory.
"""

from __future__ import annotations

from sqlalchemy import select

from letta.security.block_writer import AgentToolWriter

_PENDING: set = set()


async def check_tool_write_allowed(session, block, writer, tool_name: str = "memory_tool") -> None:
    """Refuse an AgentToolWriter write unless the caller owns the block
    or is the owner's sleeptime companion.

    The owner is read from the database in the same session. Refusal
    raises ValueError; the caller rolls back the in-memory block and
    surfaces the refusal to the tool.
    """
    if not isinstance(writer, AgentToolWriter):
        return  # PrincipalWriter keeps today's checks

    def _record_refusal(reason: str):
        """One tool_denied event per refusal (audit- best-effort: a
        refused write must still refuse if the event write fails)."""
        import asyncio

        from letta.security.audit import AuditLogger, SecurityEventType

        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():

                async def _safe_log():
                    # the audit write is best-effort: a refusal must still
                    # refuse even when the event write fails (a closed or
                    # wrong engine after a suite-order teardown included)
                    try:
                        await AuditLogger().log(
                            agent_id=writer.agent_id,
                            organization_id=block.organization_id,
                            event_type=SecurityEventType.TOOL_DENIED.value,
                            scope="agent",
                            principal_id=writer.agent_id,
                            principal_scope="agent",
                            event_data={"block_id": block.id, "label": block.label, "tool_name": tool_name, "reason": reason},
                        )
                    except Exception:
                        pass

                task = loop.create_task(_safe_log())
                _PENDING.add(task)
                task.add_done_callback(_PENDING.discard)
        except Exception:
            pass

    owner_id = block.owner_agent_id
    if owner_id is None:
        _record_refusal("block has no owner")
        raise ValueError(
            f"Write refused: block '{block.label}' has no owner. Tool writes require an owner (operator-assignable)."
        )
    if writer.agent_id == owner_id:
        return

    # NOTE: no denial event here — the companion exemption below may
    # still ALLOW this write; record only at each actual raise.

    # the companion exemption: the caller is the sleeptime-role member
    # of a sleeptime/voice_sleeptime group whose manager is the owner,
    # with the caller's agent type matching the group type and both in
    # the same organization — resolved from the database.
    from letta.orm.agent import Agent as AgentModel
    from letta.orm.group import Group

    caller = (
        await session.execute(select(AgentModel).where(AgentModel.id == writer.agent_id))
    ).scalar_one_or_none()
    if caller is None:
        _record_refusal(f"caller {writer.agent_id} not found")
        raise ValueError(f"Write refused: caller agent '{writer.agent_id}' not found.")

    owner_agent = (
        await session.execute(select(AgentModel).where(AgentModel.id == owner_id))
    ).scalar_one_or_none()
    if owner_agent is None:
        _record_refusal(f"block '{block.label}' owner not found")
        raise ValueError(f"Write refused: block '{block.label}' has no owner.")

    if caller.organization_id != owner_agent.organization_id:
        _record_refusal("the caller and the block owner are in different organizations")
        raise ValueError("Write refused: the caller and the block owner are in different organizations.")

    group_rows = (
        await session.execute(
            select(Group).where(
                Group.manager_agent_id == owner_id,
                Group.manager_type.in_(["sleeptime", "voice_sleeptime"]),
            )
        )
    ).scalars().all()
    for group in group_rows:
        expected_type = "sleeptime_agent" if group.manager_type == "sleeptime" else "voice_sleeptime_agent"
        # the membership is read from the groups_agents join (an async
        # session cannot lazy-load the relationship)
        from letta.orm.groups_agents import GroupsAgents

        member_rows = (
            await session.execute(select(GroupsAgents.agent_id).where(GroupsAgents.group_id == group.id))
        ).all()
        member_ids = {r[0] for r in member_rows}
        if caller.id in member_ids and caller.agent_type == expected_type:
            return

    _record_refusal(f"caller {writer.agent_id} is not the owner {owner_id} nor a companion")
    raise ValueError(
        f"Write refused: block '{block.label}' is owned by agent '{owner_id}', and agent '{writer.agent_id}' "
        "is neither the owner nor the owner's sleeptime companion."
    )
