"""Agent-to-agent messaging is disabled in this release.

The multi-agent tools (`send_message_to_agent_and_wait_for_reply`,
`send_message_to_agent_async`, `send_message_to_agents_matching_tags`)
are refused in-process, before the tool runs, on every execution path.
There is no setting, no opt-in and no way to turn the capability on: the
server-side delivery with opt-in is planned for a later release.

This module is the ONE place that knows the names, so the execution
refusal, the schema exclusion and the attach refusal cannot drift apart.
"""

from __future__ import annotations

from typing import Optional

# the three multi-agent tool names (the constant list lives in
# letta.constants; it is copied here so the gate has no import cycle
# with the tool manager)
MULTI_AGENT_TOOL_NAMES: frozenset = frozenset(
    {
        "send_message_to_agent_and_wait_for_reply",
        "send_message_to_agent_async",
        "send_message_to_agents_matching_tags",
    }
)

# the tool TYPE of the multi-agent tools: a custom copy imported under
# another name still carries this type
MULTI_AGENT_TOOL_TYPE = "letta_multi_agent_core"

# the stable reason code recorded on the refusal event
REFUSAL_REASON_CODE = "agent_to_agent_messaging_disabled"

# the constant refusal message. It is identical for every target — an
# existing agent, an agent in another organization and a nonexistent one
# — so the response cannot be used to probe for agent ids.
REFUSAL_MESSAGE = "Agent-to-agent messaging is disabled in this release."


def is_multi_agent_tool(name: Optional[str], tool_type: Optional[str] = None) -> bool:
    """True when the tool is one of the multi-agent tools, by name or by
    type (a custom copy imported under another name keeps the type)."""
    if name and name in MULTI_AGENT_TOOL_NAMES:
        return True
    if tool_type and str(getattr(tool_type, "value", tool_type)) == MULTI_AGENT_TOOL_TYPE:
        return True
    return False


def is_multi_agent_tool_name(name: Optional[str]) -> bool:
    """True for the three names only (used where only the NAME is
    meaningful — the tool-rule solver's allowed set and the schema
    exclusion)."""
    return bool(name) and name in MULTI_AGENT_TOOL_NAMES
