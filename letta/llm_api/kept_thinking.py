"""The model's own thinking, between two tool calls of one turn.

A model that thinks loses the thread if it doesn't get back what it thought
before it called a tool. For vLLM, this file decides whose thinking goes into a
request, and what is left out when the window gets tight. The request and the
counters of tokens both ask here.
"""

import json
from typing import Any, Dict, Iterable, List, Optional, Tuple

from letta.errors import LettaInvalidArgumentError
from letta.llm_api.vllm_fields import is_listed
from letta.schemas.enums import MessageRole
from letta.schemas.letta_message_content import (
    OmittedReasoningContent,
    ReasoningContent,
    RedactedReasoningContent,
    SummarizedReasoningContent,
)
from letta.schemas.llm_config import LLMConfig
from letta.schemas.message import Message

THE_FIELD = "reasoning"  # the name that vLLM reads
_THE_KINDS = (ReasoningContent, RedactedReasoningContent, OmittedReasoningContent, SummarizedReasoningContent)


def refuse_thinking_from_a_caller(the_messages: Optional[Iterable[Any]]) -> None:
    """Only the model writes its thinking. An agent file isn't checked here: it can hold some, and none of it is ever sent."""
    for a_message in the_messages or []:
        the_content = getattr(a_message, "content", None)
        if isinstance(the_content, list) and any(isinstance(a_part, _THE_KINDS) for a_part in the_content):
            raise LettaInvalidArgumentError("A message can't hold the model's thinking. Leave those parts out.", argument_name="messages")


def _where_the_turn_begins(the_messages: List[Message]) -> int:
    """After the last message of a caller, whatever its role, or after a summary.

    A message that the server writes inside a turn names the agent's model. A
    caller can't set that field. The text says nothing: a caller can write the same.
    """
    for i in range(len(the_messages) - 1, -1, -1):
        a_message = the_messages[i]
        if a_message.role == MessageRole.summary:
            return i + 1
        if a_message.model is None and a_message.role in (MessageRole.user, MessageRole.system, MessageRole.assistant):
            return i + 1
    return 0


async def _who_thought_it(the_steps: Iterable[Optional[str]], the_actor: Any) -> Dict[str, Tuple[Optional[str], Optional[str]]]:
    """The model and the address of each step."""
    from sqlalchemy import select

    from letta.orm.step import Step
    from letta.server.db import db_registry

    the_ids = {a_step for a_step in the_steps if a_step}
    if not the_ids:
        return {}
    the_query = select(Step.id, Step.model, Step.model_endpoint).where(Step.id.in_(the_ids))
    if the_actor is not None:
        the_query = the_query.where(Step.organization_id == the_actor.organization_id)
    async with db_registry.async_session() as session:
        return {the_id: (the_model, the_address) for the_id, the_model, the_address in await session.execute(the_query)}


def _has_thinking(a_message: Message) -> bool:
    return a_message is not None and isinstance(a_message.content, list) and any(isinstance(a_part, _THE_KINDS) for a_part in a_message.content)


def _without_its_thinking(a_message: Message) -> Message:
    """A copy. One with nothing else in it stays: such a message is never sent anyway."""
    the_rest = [a_part for a_part in a_message.content if not isinstance(a_part, _THE_KINDS)]
    return a_message.model_copy(update={"content": the_rest}) if the_rest or a_message.tool_calls else a_message


async def with_the_thinking_that_is_sent(the_messages: List[Message], llm_config: LLMConfig, the_actor: Any = None) -> List[Message]:
    """The messages of a request, as copies where something changes. What is stored stays as it is.

    vLLM gets the thinking of this turn, and only what the same model at the
    same address thought. Every other server gets what it got before, except
    what another model is known to have thought.
    """
    the_thinkers = [a_message for a_message in the_messages if _has_thinking(a_message)]
    if not the_thinkers:
        return the_messages
    the_same = (llm_config.model, llm_config.model_endpoint)

    if llm_config.model_endpoint_type != "vllm":
        who = await _who_thought_it((a_message.step_id for a_message in the_thinkers), the_actor)
        return [
            _without_its_thinking(a_message) if _has_thinking(a_message) and who.get(a_message.step_id, the_same) != the_same else a_message
            for a_message in the_messages
        ]

    the_turn = the_messages[_where_the_turn_begins(the_messages) :]
    if None in the_same or is_listed(llm_config.model, "vllm_models_without_kept_thinking"):
        the_turn = []
    the_turns_thinkers = [a_message for a_message in the_turn if _has_thinking(a_message) and a_message.model is not None]
    who = await _who_thought_it((a_message.step_id for a_message in the_turns_thinkers), the_actor)
    the_senders = {id(a_message) for a_message in the_turns_thinkers if who.get(a_message.step_id) == the_same}

    the_new_messages = []
    for a_message in the_messages:
        if _has_thinking(a_message):
            the_thoughts = [a_part.reasoning for a_part in a_message.content if isinstance(a_part, ReasoningContent) and a_part.reasoning]
            the_copy = _without_its_thinking(a_message)
            if id(a_message) in the_senders and the_copy is not a_message:
                the_copy.sent_with_the_thinking("\n\n".join(the_thoughts))
            a_message = the_copy
        the_new_messages.append(a_message)
    return the_new_messages


# --- how much of it fits ---

_BYTES_IN_A_TOKEN = 4
# What a model server counted, for each estimate of ours. Each worker has its own.
_THE_RATIOS: Dict[tuple, float] = {}
_THE_SIZE = 256
# No text is further away. Other numbers come from a short prompt in a long template, or a server that doesn't count.
_THE_LOWEST, _THE_HIGHEST = 0.4, 3.0


def _is_an_image(a_part: Any) -> bool:
    return isinstance(a_part, dict) and a_part.get("type") in ("image_url", "input_image")


def _has_an_image(the_messages: List[dict]) -> bool:
    return any(isinstance(a_message.get("content"), list) and any(map(_is_an_image, a_message["content"])) for a_message in the_messages)


def _the_tokens_in(a_value: Any) -> int:
    return len(json.dumps(a_value, default=str, ensure_ascii=False).encode("utf-8", "replace")) // _BYTES_IN_A_TOKEN


def _the_tokens_of(a_message: dict) -> int:
    the_content = a_message.get("content")
    if isinstance(the_content, list):  # an image isn't counted by its bytes
        a_message = {**a_message, "content": [a_part for a_part in the_content if not _is_an_image(a_part)]}
    return _the_tokens_in(a_message)


def _the_ratio(llm_config: LLMConfig) -> float:
    return _THE_RATIOS.get((llm_config.model_endpoint, llm_config.model), 1.0)


def leave_out_what_does_not_fit(
    the_messages: List[dict], llm_config: LLMConfig, *, beside: int = 0, the_ratio: Optional[float] = None
) -> None:
    """The oldest thinking goes first, until the rest is below the limit at which a summary is made.

    `beside` is what the tools need, in tokens as `the_ratio` counts them.
    """
    from letta.services.summarizer.thresholds import get_compaction_trigger_threshold

    the_thinkers = [a_message for a_message in the_messages if a_message.get(THE_FIELD)]
    if not the_thinkers:
        return
    the_ratio = _the_ratio(llm_config) if the_ratio is None else the_ratio
    the_tokens = beside + the_ratio * sum(_the_tokens_of(a_message) for a_message in the_messages)
    the_limit = get_compaction_trigger_threshold(llm_config)
    for a_message in the_thinkers:
        if the_tokens <= the_limit:
            return
        the_tokens -= the_ratio * _the_tokens_in(a_message.pop(THE_FIELD))


def make_it_fit(request_data: dict, llm_config: LLMConfig, not_even_the_last: bool = False) -> None:
    if not_even_the_last:  # the model server refused the prompt as too long
        for a_message in request_data["messages"]:
            a_message.pop(THE_FIELD, None)
        return
    the_tools = _the_ratio(llm_config) * _the_tokens_in(request_data.get("tools") or [])
    leave_out_what_does_not_fit(request_data["messages"], llm_config, beside=int(the_tools))


def carries_thinking(request_data: Optional[dict]) -> bool:
    return any(isinstance(a_message, dict) and a_message.get(THE_FIELD) for a_message in (request_data or {}).get("messages") or [])


def what_must_stay(llm_config: LLMConfig, request_data: Optional[dict], the_prompt_tokens: Optional[int]) -> Optional[int]:
    """The size of the last prompt, as the model server counted it, without the thinking that can go.

    That number decides about a summary. It also teaches how far our estimate is off.
    """
    if llm_config.model_endpoint_type != "vllm" or not the_prompt_tokens or not (request_data or {}).get("messages"):
        return the_prompt_tokens
    the_messages = request_data["messages"]
    if not _has_an_image(the_messages):
        the_estimate = sum(map(_the_tokens_of, the_messages)) + _the_tokens_in(request_data.get("tools") or [])
        the_key = (llm_config.model_endpoint, llm_config.model)
        _THE_RATIOS.pop(the_key, None)
        _THE_RATIOS[the_key] = min(max(the_prompt_tokens / max(the_estimate, 1), _THE_LOWEST), _THE_HIGHEST)
        while len(_THE_RATIOS) > _THE_SIZE:  # the oldest goes first
            _THE_RATIOS.pop(next(iter(_THE_RATIOS)))
    the_thinking = sum(_the_tokens_in(a_message[THE_FIELD]) for a_message in the_messages if a_message.get(THE_FIELD))
    return max(int(the_prompt_tokens - _the_ratio(llm_config) * the_thinking), 0)
