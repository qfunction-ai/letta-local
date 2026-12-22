from typing import Optional, Union

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion_message_param import ChatCompletionMessageParam
from pydantic import BaseModel, Field

from letta.errors import LettaInvalidArgumentError
from letta.log import get_logger
from letta.schemas.enums import MessageRole
from letta.schemas.letta_request import LettaStreamingRequest
from letta.schemas.message import MessageCreate
from letta.server.rest_api.dependencies import HeaderParams, get_headers, get_letta_server
from letta.server.rest_api.principal import principal_storage_id
from letta.server.server import SyncServer
from letta.services.streaming_service import StreamingService

logger = get_logger(__name__)

# The OpenAI-compatible surface. The router carries the "/openai" prefix
# and the routes inside it carry the "/v1/..." segment themselves, the
# same shape as the anthropic router (APIRouter(prefix="/anthropic")
# + "/v1/messages"): the full path is /v1/openai/chat/completions.
#
# The LEGACY path /v1/chat/completions is kept and served by the SAME
# handler: an existing client keeps working, and the two paths cannot
# drift because they are one function.
router = APIRouter(prefix="/openai", tags=["chat"])

# the legacy mount: the same handler under the old path
legacy_router = APIRouter(tags=["chat"])


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request - exactly matching OpenAI's schema."""

    model: str = Field(..., description="ID of the model to use")
    messages: list[ChatCompletionMessageParam] = Field(..., description="Messages comprising the conversation so far")

    # optional parameters
    temperature: Optional[float] = Field(None, ge=0, le=2, description="Sampling temperature")
    top_p: Optional[float] = Field(None, ge=0, le=1, description="Nucleus sampling parameter")
    n: Optional[int] = Field(1, ge=1, description="Number of chat completion choices to generate")
    stream: Optional[bool] = Field(False, description="Whether to stream back partial progress")
    stop: Optional[Union[str, list[str]]] = Field(None, description="Sequences where the API will stop generating")
    max_tokens: Optional[int] = Field(None, description="Maximum number of tokens to generate")
    presence_penalty: Optional[float] = Field(None, ge=-2, le=2, description="Presence penalty")
    frequency_penalty: Optional[float] = Field(None, ge=-2, le=2, description="Frequency penalty")
    user: Optional[str] = Field(None, description="A unique identifier representing your end-user")


def _the_worker_count() -> int:
    """The server's worker count."""
    try:
        from letta.settings import settings

        return int(getattr(settings, "uvicorn_workers", 1))
    except Exception:
        return 1


async def _there_is_redis() -> bool:
    """Whether this server has a Redis to lock with.

    The client is the noop one when Redis is not configured, and the
    noop client is the one that holds the in-process lock.
    """
    try:
        from letta.data_sources.redis_client import NoopAsyncRedisClient, get_redis_client

        return not isinstance(await get_redis_client(), NoopAsyncRedisClient)
    except Exception:
        return False


async def _the_conversation_for_the_request(
    server: SyncServer,
    headers: HeaderParams,
    agent_id: str,
) -> str:
    """The conversation the request is on.

    With no header: the end user's own conversation on the agent,
    created on first use and stable after that.

    With a header: the conversation it names - and every failure is the
    SAME 404, so the answer never says which check failed.
    """
    from letta.services.per_user_conversation import ConversationNotFound, PerUserConversationService

    actor = headers.actor
    organization_id = getattr(actor, "organization_id", None) or ""
    user_id = getattr(actor, "id", None) or ""

    # Without Redis the conversation lock is the IN-PROCESS one, and it
    # is per process: it serialises the turns within one worker and
    # cannot serialise across them. So a deployment with more than one
    # worker and no Redis refuses the request rather than running
    # turns that can collide.
    #
    # The worker count is the setting the server's own launchers use
    # (letta/settings.py:699, uvicorn_workers; app.py passes it to
    # uvicorn.run).
    if _the_worker_count() > 1 and not await _there_is_redis():
        raise HTTPException(
            status_code=503,
            detail="this deployment has more than one worker and no Redis; the conversation lock needs Redis",
        )

    try:
        the_conversation_id, _is_new = await PerUserConversationService.resolve(
            organization_id=organization_id,
            agent_id=agent_id,
            user_id=user_id,
            conversation_id=headers.conversation_id,
            actor=actor,
        )
    except ConversationNotFound:
        raise HTTPException(status_code=404, detail="conversation not found")

    return the_conversation_id


async def _handle_chat_completion(
    request: ChatCompletionRequest,
    server: SyncServer,
    headers: HeaderParams,
    raw_request: Request | None = None,
) -> Union[ChatCompletion, StreamingResponse]:
    """
    Internal handler for chat completion logic.

    Args:
        request: OpenAI-compatible chat completion request
        server: Letta server instance
        headers: Request headers with user info

    Returns:
        Streaming or non-streaming chat completion response
    """
    actor = headers.actor

    resolved_agent_id = request.model
    if not resolved_agent_id.startswith("agent-"):
        raise LettaInvalidArgumentError(
            f"For this endpoint, the 'model' field should contain an agent ID (format: 'agent-...'). Received: '{resolved_agent_id}'",
            argument_name="model",
        )
    await server.agent_manager.validate_agent_exists_async(resolved_agent_id, actor)

    # The conversation this turn is on.
    #
    # With no header, the end user's own conversation on the `model`
    # agent - created on first use, and the same one after that. With a
    # header, the conversation it names, which the caller may only name
    # if it is on the `model` agent and belongs to the same end user.
    #
    # Every failure of the header's check is the SAME 404: a wrong
    # shape, another user's conversation, another organization's, a
    # deleted one and one on another agent all answer the same way, so
    # the answer says nothing about what exists.
    the_conversation_id = await _the_conversation_for_the_request(
        server=server,
        headers=headers,
        agent_id=resolved_agent_id,
    )

    # convert OpenAI messages to Letta MessageCreate format
    # NOTE: we only process the last user message
    if len(request.messages) > 1:
        logger.warning(
            f"Chat completions endpoint received {len(request.messages)} messages. "
            "Letta maintains conversation state internally, so only the last user message will be processed. "
            "Previous messages are already stored in the agent's memory."
        )

    last_user_message = None
    for msg in reversed(request.messages):
        role = msg.get("role", "user")
        if role == "user":
            last_user_message = msg
            break

    if not last_user_message:
        raise LettaInvalidArgumentError(
            "No user message found in the request. Please include at least one message with role='user'.",
            argument_name="messages",
        )

    letta_messages = [
        MessageCreate(
            role=MessageRole.user,
            content=last_user_message.get("content", ""),
        )
    ]

    letta_request = LettaStreamingRequest(
        messages=letta_messages,
        stream_tokens=True,
    )

    if request.stream:
        streaming_service = StreamingService(server)
        return await streaming_service.create_agent_stream_openai_chat_completions(
            agent_id=resolved_agent_id,
            actor=actor,
            request=letta_request,
            billing_context=headers.billing_context,
            conversation_id=the_conversation_id,
            # the run carries the request's principal, so resumed work is
            # checked against a revoked or detached app
            attribution=getattr(headers, "attribution", None),
            principal_id=principal_storage_id(raw_request) if raw_request is not None else None,
        )
    else:
        raise LettaInvalidArgumentError(
            "Non-streaming chat completions not yet implemented. Please set stream=true.",
            argument_name="stream",
        )


@router.post(
    "/chat/completions",
    response_model=ChatCompletion,
    responses={
        200: {
            "description": "Successful response",
            "content": {
                "application/json": {"schema": {"$ref": "#/components/schemas/ChatCompletion"}},
                "text/event-stream": {"description": "Server-Sent Events stream (when stream=true)"},
            },
        }
    },
    operation_id="create_chat_completion",
)
# The legacy path: the SAME handler, registered on the legacy router, so
# an existing client keeps working. It is out of the OpenAPI schema (the
# new path is the documented one) but it is a real, classified route.
@legacy_router.post(
    "/chat/completions",
    response_model=ChatCompletion,
    include_in_schema=False,
    operation_id="create_chat_completion_legacy",
)
async def create_chat_completion(
    raw_request: Request,
    request: ChatCompletionRequest = Body(...),
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
) -> Union[ChatCompletion, StreamingResponse]:
    """
    Create a chat completion using a Letta agent (OpenAI-compatible).

    This endpoint provides full OpenAI API compatibility. The agent is selected based on:
    - The 'model' parameter in the request (should contain an agent ID in format 'agent-...')

    When streaming is enabled (stream=true), the response will be Server-Sent Events
    with ChatCompletionChunk objects.
    """
    return await _handle_chat_completion(request, server, headers, raw_request)
