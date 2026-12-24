"""Block-write writer identities.

Every block write function takes a required ``writer`` argument:

- :class:`AgentToolWriter` — an agent writing through a tool call. The
  id comes only from the trusted executor parameter (the sandbox path
  returns a tool-controlled agent_state, so the full object is never
  carried). Owner-checked: the write is refused unless the block's
  owner is the caller or the caller is the owner's sleeptime
  companion.
- :class:`PrincipalWriter` — a person or app writing through the API.
  Keeps today's checks (organization scoping, read-only guards).

Constructing a ``PrincipalWriter`` under agent, group, tool-executor or
functions code is forbidden (enforced by a source-level test).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentToolWriter:
    """An agent writing a block through a tool call. Only the trusted
    agent id is carried."""

    agent_id: str


@dataclass(frozen=True)
class PrincipalWriter:
    """A person or app writing a block through the API."""

    actor_id: str

    def __post_init__(self):
        # the audited set-owner operation and the API routers are the only
        # legitimate construction sites; the source-level test forbids
        # construction under agent/group/tool-executor/functions code
        pass


def is_agent_writer(writer) -> bool:
    return isinstance(writer, AgentToolWriter)
