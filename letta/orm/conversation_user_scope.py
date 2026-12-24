import uuid

from sqlalchemy import Boolean, ForeignKey, Index, String, text
from sqlalchemy.orm import Mapped, mapped_column

from letta.orm.sqlalchemy_base import SqlalchemyBase


class ConversationUserScope(SqlalchemyBase):
    """Which end user a conversation belongs to on the surface.

    The surface gives each (agent, end user) pair its own conversation,
    created on first use and stable after that. The marker is this
    table: one row per conversation that is a user's default on an
    agent.

    The row is org-scoped - the owner's rule is that a conversation
    belongs to the organization - and the partial unique index makes
    the "one default per (org, agent, user)" rule a database
    invariant rather than an application convention. Two concurrent
    first requests race on the index, and the loser rolls back.

    `is_default` is kept because the index needs it: a fork carries
    `is_default = false`, never matches the index, and so can never
    become the per-user conversation.

    The index is declared with BOTH `postgresql_where` and
    `sqlite_where`, as `letta/orm/user.py` does for its own partial
    index: with only the Postgres one, SQLite would build a FULL
    unique index - and a full unique index on (organization_id,
    agent_id, user_id) would refuse a fork.
    """

    __tablename__ = "conversation_user_scope"

    __table_args__ = (
        Index(
            "uq_conversation_user_scope_default",
            "organization_id",
            "agent_id",
            "user_id",
            unique=True,
            postgresql_where=text("is_default"),
            sqlite_where=text("is_default"),
        ),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: f"cus-{uuid.uuid4()}")
    conversation_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        doc="The conversation this row names.",
    )
    agent_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("agents.id", ondelete="CASCADE"),
        nullable=False,
        doc="The agent the conversation is on.",
    )
    organization_id: Mapped[str] = mapped_column(String, nullable=False, doc="The organization the scope is in.")
    user_id: Mapped[str] = mapped_column(String, nullable=False, doc="The delegated end user.")
    is_default: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
        doc="True for the user's default conversation on the agent; a fork is False and never matches the index.",
    )
