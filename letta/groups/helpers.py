import json
from typing import Dict, Optional, Union

from letta.agents.letta_agent import LettaAgent
from letta.interface import AgentInterface
from letta.orm.group import Group
from letta.orm.user import User
from letta.schemas.agent import AgentState
from letta.schemas.group import ManagerType
from letta.schemas.letta_message_content import ImageContent, ReasoningContent, TextContent
from letta.schemas.message import Message
from letta.services.mcp.base_client import AsyncBaseMCPClient


def load_multi_agent(
    group: Group,
    agent_state: Optional[AgentState],
    actor: User,
    interface: Union[AgentInterface, None] = None,
    mcp_clients: Optional[Dict[str, AsyncBaseMCPClient]] = None,
) -> LettaAgent:
    if len(group.agent_ids) == 0:
        raise ValueError("Empty group: group must have at least one agent")

    if not agent_state:
        raise ValueError("Empty manager agent state: manager agent state must be provided")

    match group.manager_type:
        case ManagerType.round_robin:
            from letta.groups.round_robin_multi_agent import RoundRobinMultiAgent

            return RoundRobinMultiAgent(
                agent_state=agent_state,
                interface=interface,
                user=actor,
                group_id=group.id,
                agent_ids=group.agent_ids,
                description=group.description,
                max_turns=group.max_turns,
            )
        case ManagerType.dynamic:
            from letta.groups.dynamic_multi_agent import DynamicMultiAgent

            return DynamicMultiAgent(
                agent_state=agent_state,
                interface=interface,
                user=actor,
                group_id=group.id,
                agent_ids=group.agent_ids,
                description=group.description,
                max_turns=group.max_turns,
                termination_token=group.termination_token,
            )
        case ManagerType.supervisor:
            from letta.groups.supervisor_multi_agent import SupervisorMultiAgent

            return SupervisorMultiAgent(
                agent_state=agent_state,
                interface=interface,
                user=actor,
                group_id=group.id,
                agent_ids=group.agent_ids,
                description=group.description,
            )
        case ManagerType.sleeptime:
            if not agent_state.enable_sleeptime:
                return LettaAgent(
                    agent_state=agent_state,
                    interface=interface,
                    user=actor,
                    mcp_clients=mcp_clients,
                )

            from letta.groups.sleeptime_multi_agent import SleeptimeMultiAgent

            return SleeptimeMultiAgent(
                agent_state=agent_state,
                interface=interface,
                user=actor,
                group_id=group.id,
                agent_ids=group.agent_ids,
                description=group.description,
                sleeptime_agent_frequency=group.sleeptime_agent_frequency,
            )
        case _:
            raise ValueError(f"Type {group.manager_type} is not supported.")


from letta.security.block_text import escape_block_text


def _escape_transcript_text(text: str) -> str:
    """Make transcript text inert: a forged "</turn>" inside content
    must not close a turn, and a forged "role:" line inside content
    must not open a fake turn. Entity escaping is owned by
    escape_block_text (the single escaper for &, <, >); on top of it
    embedded newlines are escaped so one content blob cannot add
    lines."""
    escaped = escape_block_text(str(text))
    return escaped.replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\r")


def _transcript_turn(role_label: str, text: str) -> str:
    """One turn = ONE line: <turn role="...">escaped content</turn>."""
    return f'<turn role="{role_label}">{_escape_transcript_text(text)}</turn>'


def stringify_message(message: Message) -> str | None:
    # The label comes from the message's ROLE only — never from
    # message.name, which a client controls (a name containing quotes
    # or angle brackets must not become structure). The content is
    # escaped so forged turn delimiters and forged role lines inside
    # content stay inert text.

    if message.role == "user":
        try:
            messages = []
            for content in message.content:
                if isinstance(content, TextContent):
                    messages.append(_transcript_turn("user", content.text))
                elif isinstance(content, ImageContent):
                    messages.append(_transcript_turn("user", "[Image Here]"))
            return "\n".join(messages)
        except Exception:
            if message.content and len(message.content) > 0:
                return _transcript_turn("user", message.content[0].text)
            return None
    elif message.role == "assistant":
        messages = []
        if message.content:
            for content in message.content:
                if isinstance(content, TextContent):
                    messages.append(_transcript_turn("assistant", content.text))
                elif isinstance(content, ReasoningContent):
                    messages.append(_transcript_turn("assistant", f"<thinking>{content.reasoning}</thinking>"))
        if message.tool_calls:
            for tool_call in message.tool_calls:
                if tool_call.function.name == "send_message":
                    messages.append(_transcript_turn("assistant", json.loads(tool_call.function.arguments)["message"]))
                else:
                    messages.append(_transcript_turn("assistant", f"Calling tool {tool_call.function.name}"))
        return "\n".join(messages) if messages else None
    elif message.role == "approval":
        # role == "approval" has two cases:
        # 1. Approval REQUEST: has tool_calls (assistant calling tool that needs HITL)
        # 2. Approval RESPONSE: no tool_calls, has approve field (user's decision)

        # Check if this is an approval request (has tool_calls)
        if hasattr(message, "tool_calls") and message.tool_calls:
            # Treat like assistant message calling a tool
            messages = []
            if message.content:
                for content in message.content:
                    if isinstance(content, TextContent):
                        messages.append(_transcript_turn("assistant", content.text))
                    elif isinstance(content, ReasoningContent):
                        messages.append(_transcript_turn("assistant", f"<thinking>{content.reasoning}</thinking>"))
            for tool_call in message.tool_calls:
                if tool_call.function.name == "send_message":
                    messages.append(_transcript_turn("assistant", json.loads(tool_call.function.arguments)["message"]))
                else:
                    messages.append(_transcript_turn("assistant", f"Calling tool {tool_call.function.name}"))
            return "\n".join(messages) if messages else None
        else:
            # Approval response - user approved/rejected
            if hasattr(message, "approve") and message.approve is not None:
                status = "approved" if message.approve else "rejected"
                reason = f": {message.denial_reason}" if hasattr(message, "denial_reason") and message.denial_reason else ""
                return _transcript_turn("user", f"[User {status}{reason}]")
            return None
    elif message.role == "tool":
        if message.content:
            content = json.loads(message.content[0].text)
            if str(content["message"]) != "None":
                return _transcript_turn("tool", f"Tool call returned {content['message']}")
        return None
    elif message.role == "system":
        return None
    else:
        if message.content and len(message.content) > 0:
            # Handle different content types
            content_item = message.content[0]
            if isinstance(content_item, TextContent):
                return _transcript_turn("user", content_item.text)
            elif isinstance(content_item, ReasoningContent):
                return _transcript_turn("user", f"<thinking>{content_item.reasoning}</thinking>")
            elif isinstance(content_item, ImageContent):
                return _transcript_turn("user", "[Image Here]")
        return None
