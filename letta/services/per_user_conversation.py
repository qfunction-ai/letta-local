"""The per-user conversation.

On the OpenAI-compatible surface each (agent, delegated end user) pair
has its own conversation: created on first use, stable after that, and
named by a header when the client wants a specific one.

The marker is the `conversation_user_scope` table, and its partial
unique index is what settles the first-use race: two concurrent first
requests for the same pair race on the index, the loser's insert rolls
back, and both end up on the winner's conversation.

Three things this module does NOT do:
- it does not use `created_by_id`. A native fork sets that to whoever
  forked it (`conversation_manager.py:124-140`), after reading the
  source by organization only - so it does not name the conversation's
  owner.
- it does not write a non-default row. Nothing in the tree forks on
  the surface yet, so every row is a default row and the header can
  only name the user's default conversation.
- it does not trust the client. The header's conversation must match
  `conv-<uuid4>`, must have a LIVE mapping row for (organization,
  agent, end user, conversation), and must not be deleted.
"""

import re
import uuid
from typing import Optional, Tuple

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from letta.orm.conversation import Conversation as ConversationModel
from letta.orm.conversation_user_scope import ConversationUserScope

# A conversation id is `conv-<uuid4>` - the prefix the ORM's default
# gives it. `default` and `agent-*` are the native routes' forms and
# are refused: the header names a CONVERSATION on the model agent.
_CONVERSATION_ID = re.compile(r"^conv-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def is_a_conversation_id(value: str) -> bool:
    """Whether the value is a conversation id the surface accepts."""
    return bool(value) and bool(_CONVERSATION_ID.match(value))


async def _the_actor(actor, organization_id: str, user_id: str):
    """The actor the conversation is created for.

    The caller MUST pass the resolved end user. There is no fallback:
    the default user of the organization is not the caller's, and
    resolving it here would create that user and hand back a
    conversation for the wrong end user.

    So a caller without an actor is a caller that gets nothing.
    """
    if actor is not None:
        return actor

    raise ConversationNotFound(
        "the conversation's end user is not resolved: a conversation is never resolved without the caller's actor"
    )


def _the_registry():
    """The tree's current database registry.

    It is read at CALL time, not bound at import: the tests patch
    `letta.server.db.db_registry`, and a module that bound it at
    import would keep the old one.
    """
    from letta.server import db as _db_module

    return _db_module.db_registry


class ConversationNotFound(Exception):
    """The header's conversation is not one the caller may name.

    ONE exception for every failure - a wrong shape, another user's
    conversation, another org's, a deleted one, a conversation on
    another agent - so the answer is always the same 404 with the same
    body. The message never says WHICH check failed.
    """


class PerUserConversationService:
    """The per-(agent, end user) conversation."""

    @staticmethod
    async def _the_default_row(
        session,
        organization_id: str,
        agent_id: str,
        user_id: str,
    ) -> Optional[ConversationUserScope]:
        """The user's default conversation on the agent, or None."""
        stmt = select(ConversationUserScope).where(
            ConversationUserScope.organization_id == organization_id,
            ConversationUserScope.agent_id == agent_id,
            ConversationUserScope.user_id == user_id,
            ConversationUserScope.is_default.is_(True),
        )
        row = (await session.execute(stmt)).scalar_one_or_none()
        return row

    @staticmethod
    async def _the_live_conversation(session, conversation_id: str) -> Optional[ConversationModel]:
        """The conversation, if it exists and is not deleted."""
        stmt = select(ConversationModel).where(
            ConversationModel.id == conversation_id,
            ConversationModel.is_deleted.is_(False),
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    @classmethod
    async def resolve(
        cls,
        organization_id: str,
        agent_id: str,
        user_id: str,
        conversation_id: Optional[str],
        actor=None,
        agent_state=None,
    ) -> Tuple[str, bool]:
        """The conversation the request is on, and whether it is new.

        With no header, the user's default conversation on the agent is
        created on first use and found after that.

        With a header, the conversation must be one the caller may
        name: it must match `conv-<uuid4>`, must have a live mapping
        row for (organization, agent, end user, conversation), and must
        not be deleted. Every failure raises the SAME exception, so the
        answer is one fixed 404.

        Returns the conversation's id and whether this call created it.
        """
        if conversation_id:
            return await cls._resolve_named(
                organization_id=organization_id,
                agent_id=agent_id,
                user_id=user_id,
                conversation_id=conversation_id,
                actor=actor,
                agent_state=agent_state,
            )
        return await cls._resolve_default(
            organization_id=organization_id,
            agent_id=agent_id,
            user_id=user_id,
            actor=actor,
            agent_state=agent_state,
        )

    @classmethod
    async def _resolve_named(
        cls,
        organization_id: str,
        agent_id: str,
        user_id: str,
        conversation_id: str,
        actor=None,
        agent_state=None,
    ) -> Tuple[str, bool]:
        """The header's conversation, if the caller may name it."""
        if not is_a_conversation_id(conversation_id):
            raise ConversationNotFound()

        async with _the_registry().async_session() as session:
            row = await cls._the_default_row(session, organization_id, agent_id, user_id)
            if row is None or row.conversation_id != conversation_id:
                raise ConversationNotFound()

            conversation = await cls._the_live_conversation(session, conversation_id)
            if conversation is None or conversation.agent_id != agent_id:
                raise ConversationNotFound()

        return conversation_id, False

    @classmethod
    async def _resolve_default(
        cls,
        organization_id: str,
        agent_id: str,
        user_id: str,
        actor=None,
        agent_state=None,
    ) -> Tuple[str, bool]:
        """The user's default conversation, created on first use."""
        async with _the_registry().async_session() as session:
            row = await cls._the_default_row(session, organization_id, agent_id, user_id)
            if row is not None:
                conversation = await cls._the_live_conversation(session, row.conversation_id)
                if conversation is not None:
                    return row.conversation_id, False
                # The conversation was DELETED (the delete is soft, so
                # the mapping row stays). The next request RE-POINTS
                # the row at a new conversation, as a compare-and-set -
                # it never 404s forever.
                return await cls._repoint(
                    session=session,
                    organization_id=organization_id,
                    agent_id=agent_id,
                    user_id=user_id,
                    stale_row=row,
                    actor=actor,
                    agent_state=agent_state,
                )

            return await cls._create(
                session=session,
                organization_id=organization_id,
                agent_id=agent_id,
                user_id=user_id,
                actor=actor,
                agent_state=agent_state,
            )

    @classmethod
    async def _repoint(
        cls,
        session,
        organization_id: str,
        agent_id: str,
        user_id: str,
        stale_row: ConversationUserScope,
        actor=None,
        agent_state=None,
    ) -> Tuple[str, bool]:
        """Point the mapping row at a NEW conversation.

        The update names the OLD conversation and the new one together,
        so two concurrent requests cannot both claim the row: the
        loser's update matches no row, and it rolls back its own
        conversation too - the row, the conversation and its system
        message - so no orphan is left behind.
        """
        from letta.services.conversation_manager import ConversationManager

        new_conversation_id = f"conv-{uuid.uuid4()}"

        # The new conversation gets its system message, in the SAME
        # transaction as the row and the mapping: a conversation with
        # no system message is not a conversation. And the whole write
        # is guarded, because the index is checked when the session
        # flushes - which happens inside the message's write.
        try:
            await ConversationManager()._create_the_conversation_row(
                session=session,
                agent_id=agent_id,
                organization_id=organization_id,
                conversation_id=new_conversation_id,
            )

            await ConversationManager()._save_the_system_message(
                session=session,
                conversation_id=new_conversation_id,
                agent_id=agent_id,
                actor=await _the_actor(actor, organization_id, user_id),
                agent_state=agent_state,
            )
        except IntegrityError:
            # Another request won the race. This transaction's
            # conversation and its system message roll back with it, so
            # no orphan is left - and the request CONTINUES on the
            # conversation the winner made.
            await session.rollback()
            return await cls._the_winners_conversation(
                organization_id=organization_id,
                agent_id=agent_id,
                user_id=user_id,
            )

        updated = await session.execute(
            ConversationUserScope.__table__.update()
            .where(
                ConversationUserScope.id == stale_row.id,
                ConversationUserScope.conversation_id == stale_row.conversation_id,
            )
            .values(conversation_id=new_conversation_id)
        )
        if updated.rowcount != 1:
            # Another request claimed the row first: the update matched
            # no row. This transaction's conversation and its system
            # message roll back with it, so no orphan is left - and the
            # request CONTINUES on the conversation the winner made.
            await session.rollback()
            return await cls._the_winners_conversation(
                organization_id=organization_id,
                agent_id=agent_id,
                user_id=user_id,
            )

        try:
            await session.commit()
        except IntegrityError:
            # The PARTIAL UNIQUE INDEX refused the update: another
            # request already pointed a row at this (organization,
            # agent, user), and the index is checked at the COMMIT.
            # This transaction's conversation and its system message
            # roll back with it, so no orphan is left - and the request
            # CONTINUES on the conversation the winner made. A 404 here
            # would refuse a request that the conversation it named is
            # perfectly good for.
            await session.rollback()
            return await cls._the_winners_conversation(
                organization_id=organization_id,
                agent_id=agent_id,
                user_id=user_id,
            )

        return new_conversation_id, True

    @classmethod
    async def _the_winners_conversation(
        cls,
        organization_id: str,
        agent_id: str,
        user_id: str,
    ) -> Tuple[str, bool]:
        """The conversation the winner made, read fresh.

        The loser of the race does not fail the request: it continues
        on the conversation the winner's request made, which is the
        conversation the pair is on.
        """
        async with _the_registry().async_session() as other:
            row = await cls._the_default_row(other, organization_id, agent_id, user_id)
            if row is None:
                raise ConversationNotFound()
            conversation = await cls._the_live_conversation(other, row.conversation_id)
            if conversation is None:
                raise ConversationNotFound()
            return row.conversation_id, False

    @classmethod
    async def _create(
        cls,
        session,
        organization_id: str,
        agent_id: str,
        user_id: str,
        actor=None,
        agent_state=None,
    ) -> Tuple[str, bool]:
        """Create the user's default conversation.

        The row, the mapping row and the conversation's system message
        go in ONE transaction. The insert races with a concurrent first
        request on the partial unique index; the loser's insert raises
        the integrity error, its transaction is rolled back, and it
        re-reads the row that won.

        The insert is the tree's dialect-neutral pattern - insert,
        catch the integrity error, roll back, re-read - because every
        `ON CONFLICT DO NOTHING` in the tree is a Postgres insert and
        SQLite is supported.
        """
        from letta.services.conversation_manager import ConversationManager

        conversation_id = f"conv-{uuid.uuid4()}"

        # The whole write is guarded: the partial unique index is
        # checked when the session FLUSHES, which happens inside the
        # message's write - so the guard has to be around the whole
        # thing, not around the commit alone.
        try:
            await ConversationManager()._create_the_conversation_row(
                session=session,
                agent_id=agent_id,
                organization_id=organization_id,
                conversation_id=conversation_id,
            )

            session.add(
                ConversationUserScope(
                    conversation_id=conversation_id,
                    agent_id=agent_id,
                    organization_id=organization_id,
                    user_id=user_id,
                    is_default=True,
                )
            )
            await session.flush()
        except IntegrityError:
            # The concurrent create won the index. This transaction
            # rolls back - the conversation row with it - and the
            # winner's row is read.
            await session.rollback()
            return await cls._the_winners_conversation(
                organization_id=organization_id,
                agent_id=agent_id,
                user_id=user_id,
            )
        # The system message goes in the SAME transaction as the row
        # and the mapping, and the whole thing commits ONCE: a failure
        # anywhere leaves nothing behind - not a conversation with no
        # system message, and not a mapping row with no conversation.
        await ConversationManager()._save_the_system_message(
            session=session,
            conversation_id=conversation_id,
            agent_id=agent_id,
            actor=await _the_actor(actor, organization_id, user_id),
            agent_state=agent_state,
        )

        try:
            await session.commit()
        except IntegrityError:
            # The concurrent create won the index - and the index is
            # checked at the COMMIT. This transaction rolls back - the
            # conversation row and the system message with it - and the
            # winner's row is read.
            await session.rollback()
            async with _the_registry().async_session() as other:
                row = await cls._the_default_row(other, organization_id, agent_id, user_id)
                if row is None:
                    raise
                conversation = await cls._the_live_conversation(other, row.conversation_id)
                if conversation is None:
                    raise
                return row.conversation_id, False

        return conversation_id, True
