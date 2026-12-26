import json
from typing import Annotated, Any, Dict, List, Optional, Tuple, Union

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion_message_param import ChatCompletionMessageParam
from pydantic import BaseModel, FailFast, Field

from letta.errors import LettaInvalidArgumentError
from letta.log import get_logger
from letta.schemas.enums import MessageRole
from letta.schemas.letta_request import LettaStreamingRequest, SecondsForTheModel
from letta.schemas.message import MessageCreate
from letta.schemas.openai.chat_completion_response import the_surface_error_response
from letta.server.rest_api.dependencies import HeaderParams, get_headers, get_letta_server
from letta.server.rest_api.principal import principal_storage_id
from letta.server.rest_api.routers.v1.surface_messages import the_message_turns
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
    # FailFast: a body with many invalid items would otherwise make
    # the validator build an error for EVERY one of them, and the
    # memory and the time grow with the body. The first error is
    # enough.
    messages: Annotated[list[ChatCompletionMessageParam], FailFast()] = Field(..., description="Messages comprising the conversation so far")

    # optional parameters
    temperature: Optional[float] = Field(None, ge=0, le=2, description="Sampling temperature")
    top_p: Optional[float] = Field(None, ge=0, le=1, description="Nucleus sampling parameter")
    n: Optional[int] = Field(1, ge=1, description="Number of chat completion choices to generate")
    stream: Optional[bool] = Field(False, description="Whether to stream back partial progress")
    llm_timeout_seconds: Optional[SecondsForTheModel] = Field(
        None, description="The time limit for each request to a local model server in this turn"
    )
    # the client's stream options: `include_usage` asks for the token
    # counts in the stream, and the surface honours it
    stream_options: Optional[Dict[str, Any]] = Field(None, description="The client's stream options")
    # the list form fails fast too: a body with many invalid items
    # would otherwise make the validator build an error for EVERY one
    # of them
    stop: Optional[Union[str, Annotated[list[str], FailFast()]]] = Field(None, description="Sequences where the API will stop generating")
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


async def _the_request_from_the_raw_body(raw_request: Request) -> Tuple[ChatCompletionRequest, List[Dict[str, Any]]]:
    """The request, read from the raw body with a byte counter.

    The cap is on the WHOLE body - resent history included - and it
    is enforced as the bytes arrive, so an over-cap body is refused
    with 413 before it is parsed.
    """
    the_chunks = []
    the_size = 0
    async for a_chunk in raw_request.stream():
        the_size += len(a_chunk)
        if the_size > BODY_CAP_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"the request body is too large (the cap is {BODY_CAP_BYTES} bytes)",
            )
        the_chunks.append(a_chunk)

    the_body = b"".join(the_chunks)
    _the_unsupported_parameters_are_refused(the_body)
    try:
        the_parsed = ChatCompletionRequest.model_validate_json(the_body)
    except Exception as the_error:
        # The error's own text carries the body: pydantic's message
        # quotes the offending VALUE. So the message here is a FIXED
        # one, plus the field's PATH - where it went wrong, not what
        # it said.
        raise LettaInvalidArgumentError(
            f"the request body is not a valid chat completion request: {_the_field_path(the_error)}",
            argument_name="body",
        )

    return the_parsed, _the_raw_messages(the_body)


# The parameters the surface ACCEPTS AND IGNORES: they ask for
# nothing the surface cannot give, and an ordinary OpenAI client
# sends them. Refusing them would refuse a client that did nothing
# wrong.
#
# The SAMPLING parameters are here too: the surface accepts them and
# ignores them, which is what an OpenAI-compatible endpoint does.
_THE_IGNORED_PARAMETERS = (
    "stream_options",
    "max_completion_tokens",
    "seed",
    "store",
    "metadata",
    "parallel_tool_calls",
    "service_tier",
    "reasoning_effort",
    "temperature",
    "top_p",
    "stop",
    "max_tokens",
    "presence_penalty",
    "frequency_penalty",
    "user",
)

# The roles a message may carry. A message with any other role (or
# with no role at all) is refused HERE: pydantic would try every
# message type in turn, and each one builds its own errors - so a
# message with a long list inside it costs hundreds of megabytes.
_THE_MESSAGE_ROLES = ("developer", "system", "user", "assistant", "tool", "function")

# The parameters the surface does NOT honour, with the values that ask
# for nothing. A value that DOES ask for something - a tool, a tool
# choice, a logprobs request - is refused, and the message NAMES the
# parameter, so the caller knows what to change.
#
# The values are the ones that ask for nothing:
#   tools: [] or null, functions: [] or null, tool_choice: "none" or
#   null, response_format: {"type": "text"} or null, logprobs: false
#   or null.
_THE_NO_OP_VALUES = {
    "tools": ([], None),
    "functions": ([], None),
    "tool_choice": ("none", None),
    "response_format": ({"type": "text"}, None),
    "logprobs": (False, None),
}


def _the_is_a_no_op_value(the_value: Any, the_no_op_values: Tuple[Any, ...]) -> bool:
    """Whether the value asks for nothing.

    The comparison is BY TYPE and by VALUE: `0 == False` and
    `1 == True` in Python, so a plain equality would accept
    `logprobs: 0` and `logprobs: 1` as the no-op value.
    """
    for a_no_op in the_no_op_values:
        if a_no_op is None:
            if the_value is None:
                return True
            continue
        if type(the_value) is not type(a_no_op):
            continue
        if the_value == a_no_op:
            return True
    return False


def _the_unsupported_parameters_are_refused(the_body: bytes) -> None:
    """Refuse a body that carries a parameter the surface does not
    honour.

    The check is on the RAW body: the request's own shape drops
    unknown fields, so a parameter that is not in the shape would
    reach the client as a 200.
    """
    import json as _json

    try:
        the_parsed = _json.loads(the_body)
    except Exception:
        # a body that is not JSON is the parser's problem, and the
        # parser's error is the fixed one
        return
    if not isinstance(the_parsed, dict):
        return

    # A message without a known role is refused BEFORE the validator
    # sees it: the validator would try every message type in turn, and
    # each one builds its own errors - so a message with a long list
    # inside it costs hundreds of megabytes.
    the_messages = the_parsed.get("messages")
    if isinstance(the_messages, list):
        for a_message in the_messages:
            if not isinstance(a_message, dict) or a_message.get("role") not in _THE_MESSAGE_ROLES:
                raise LettaInvalidArgumentError("a message has no known role", argument_name="body")

    # `n` above one asks for several choices, and the surface makes
    # one. The value is turned into a number first, so `n: 2.0` and
    # `n: "2"` are caught too, and one that cannot be a number
    # (`n: Infinity`) is refused. `n: null` asks for nothing.
    the_n = the_parsed.get("n")
    if the_n is not None:
        try:
            the_n_number = int(the_n)
        except (TypeError, ValueError, OverflowError):
            raise LettaInvalidArgumentError(
                "the request carries the parameter 'n', and its value is not a number",
                argument_name="n",
            )
        if the_n_number > 1:
            raise LettaInvalidArgumentError(
                "the request asks for more than one choice, and this endpoint makes one",
                argument_name="n",
            )

    for a_parameter, the_no_op_values in _THE_NO_OP_VALUES.items():
        if a_parameter not in the_parsed:
            continue
        the_value = the_parsed[a_parameter]
        # the value is compared BY TYPE: in Python 0 == False and
        # 1 == True, so a comparison by equality would accept
        # `logprobs: 0` and `logprobs: 1` as the no-op value
        if _the_is_a_no_op_value(the_value, the_no_op_values):
            # the value asks for nothing: it is accepted and ignored
            continue
        raise LettaInvalidArgumentError(
            f"the request carries the parameter '{a_parameter}', and this endpoint does not support it",
            argument_name=a_parameter,
        )

    # a key the request's own shape does NOT know is a typo or an
    # internal field name: the shape drops unknown fields, so it would
    # reach the client as a 200 that silently ignored it. A key the
    # shape DOES know and the surface accepts-and-ignores - the
    # sampling ones and the ordinary OpenAI ones - is fine.
    the_known = (
        set(ChatCompletionRequest.model_fields.keys())
        | set(_THE_IGNORED_PARAMETERS)
        # the parameters whose NO-OP values are accepted: they are in
        # the no-op list above, and a key the shape does not know would
        # otherwise be refused by the loop below
        | set(_THE_NO_OP_VALUES.keys())
    )
    for a_key in the_parsed:
        if a_key not in the_known:
            # the key is NOT echoed: it may be the client's own value
            # and not a name the caller can act on
            raise LettaInvalidArgumentError(
                "the request carries a field this endpoint does not know",
                argument_name="body",
            )


def _the_include_usage(the_request: Any) -> bool:
    """Whether the client asked for the usage.

    The client asks with `stream_options: {"include_usage": true}` at
    the request's top level. The usage chunk has no choices, and a
    client that reads choices[0] breaks on it - so it goes out ONLY
    when it was asked for.
    """
    the_options = getattr(the_request, "stream_options", None)
    if isinstance(the_options, dict):
        return the_options.get("include_usage") is True
    return False


def _the_raw_messages(the_body: bytes) -> List[Dict[str, Any]]:
    """The messages as the client sent them.

    The OpenAI SDK's message type validates LAZILY: the parsed model's
    content is an iterator that has not been read, and reading it
    again fails. So the messages are read from the RAW body - which is
    what the client sent, and what the surface's rules are about.
    """
    try:
        the_parsed = json.loads(the_body.decode("utf-8"))
    except Exception:
        return []
    if not isinstance(the_parsed, dict):
        return []
    the_messages = the_parsed.get("messages")
    if not isinstance(the_messages, list):
        return []
    return [a_message for a_message in the_messages if isinstance(a_message, dict)]


def _the_field_path(the_error: Exception) -> str:
    """Where the body is wrong, and not what it says.

    The path is the field's location - "messages.0.role" - and the
    path is not content. Anything else about the body stays out of
    the message.
    """
    try:
        from pydantic import ValidationError

        if isinstance(the_error, ValidationError):
            the_locations = [
                ".".join(str(a_part) for a_part in an_error.get("loc", ()))
                for an_error in the_error.errors()
            ]
            if the_locations:
                return "; ".join(the_locations)
    except Exception:
        pass
    return "the body does not match the chat completion request"


# The BODY cap: the whole body, resent history included. It is
# enforced by reading the raw stream, so it holds for a chunked body
# that carries no Content-Length.
BODY_CAP_BYTES = 1_048_576  # 1 MiB


def _the_per_user_conversation_service():
    """The per-user conversation service.

    A module-level name, so the route resolves the conversation
    through something a test can replace.
    """
    from letta.services.per_user_conversation import PerUserConversationService

    return PerUserConversationService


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
    from letta.services.per_user_conversation import ConversationNotFound

    # the service is a module-level name, so a test can replace it -
    # and the route's own behaviour is what the case checks.
    the_service = _the_per_user_conversation_service()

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
        the_conversation_id, _is_new = await the_service.resolve(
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
    the_raw_messages: List[Dict[str, Any]] | None = None,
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

    # The client's messages, separated into the DELIVERED turns (the
    # trailing block of user turns) and the discarded ones.
    #
    # The content is the server's own string, built from the text
    # parts only: the client's list admits tool-call, tool-return and
    # reasoning parts, and those are not the content of a user turn.
    #
    # This happens BEFORE the conversation is resolved, so a request
    # that is refused here leaves no conversation row behind.
    the_contents, the_discarded = the_message_turns(the_raw_messages or [])

    # The conversation the turn is on. With no header, the end user's
    # own conversation on the `model` agent - created on first use, and
    # the same one after that. With a header, the conversation it
    # names, which the caller may only name if it is on the `model`
    # agent and belongs to the same end user.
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

    # The internal message is built FIELD BY FIELD. Nothing is passed
    # through: the role, the content, the sender and the otid are the
    # server's, and the request-level fields stay at the server's
    # defaults - the client cannot set override_model, client_tools,
    # client_skills, max_steps or background.
    letta_messages = [
        MessageCreate(
            role=MessageRole.user,
            content=a_content,
            name=None,
            sender_id=None,
        )
        for a_content in the_contents
    ]

    letta_request = LettaStreamingRequest(
        messages=letta_messages,
        stream_tokens=True,
        llm_timeout_seconds=request.llm_timeout_seconds,
    )
    letta_request._is_answered_whole = not request.stream

    streaming_service = StreamingService(server)
    if request.stream:
        return await streaming_service.create_agent_stream_openai_chat_completions(
            agent_id=resolved_agent_id,
            actor=actor,
            request=letta_request,
            # the USAGE goes out only if the client asked for it
            include_usage=_the_include_usage(request),
            billing_context=headers.billing_context,
            conversation_id=the_conversation_id,
            # the discarded turns, as COUNTS - the run records how many
            # turns of each role were dropped, and no content
            discarded_turn_counts=the_discarded,
            # the run carries the request's principal, so resumed work is
            # checked against a revoked or detached app
            attribution=getattr(headers, "attribution", None),
            principal_id=principal_storage_id(raw_request) if raw_request is not None else None,
        )

    # The NON-STREAMING answer: one message, not a series of chunks.
    # It is the SAME turn - the same lock, the same caps, the same
    # approval pre-check and the same run - so a second turn on a busy
    # conversation is refused the same way.
    return await streaming_service.create_agent_openai_chat_completion(
        agent_id=resolved_agent_id,
        actor=actor,
        request=letta_request,
        billing_context=headers.billing_context,
        conversation_id=the_conversation_id,
        discarded_turn_counts=the_discarded,
        attribution=getattr(headers, "attribution", None),
        principal_id=principal_storage_id(raw_request) if raw_request is not None else None,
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
        },
        413: {"description": "The request body is over the cap"},
    },
    operation_id="create_chat_completion",
    # The handler does not declare the body - it reads the raw stream,
    # so the cap is enforced before the body is parsed. The published
    # schema is the same one the body parameter produced, so the
    # OpenAPI shape does not change.
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/ChatCompletionRequest"},
                },
            },
        },
    },
)
# The legacy path: the SAME handler, registered on the legacy router, so
# an existing client keeps working. It is out of the OpenAPI schema (the
# new path is the documented one) but it is a real, classified route.
@legacy_router.post(
    "/chat/completions",
    response_model=ChatCompletion,
    include_in_schema=False,
    operation_id="create_chat_completion_legacy",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/ChatCompletionRequest"},
                },
            },
        },
    },
)
async def create_chat_completion(
    raw_request: Request,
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
    # The body is read HERE, with a byte counter, and the cap is
    # enforced BEFORE the model is validated.
    #
    # The handler does not take `Body(...)`: with that parameter
    # FastAPI has already consumed and parsed the body before any
    # counter could run, so an over-cap body would be parsed before it
    # was refused. Reading the raw stream holds for a chunked body
    # too - a chunked body carries no Content-Length to check.
    try:
        request, the_raw_messages = await _the_request_from_the_raw_body(raw_request)
        return await _handle_chat_completion(request, server, headers, raw_request, the_raw_messages)
    except Exception as the_error:
        # the surface's ONE error shape: a FIXED message and the
        # error's type, and never the exception's own text - which
        # quotes the client's values and the provider's messages.
        #
        # The route's own refusals (the cap, a bad credential) are
        # HTTPExceptions, and they keep the tree's shape.
        from fastapi import HTTPException

        if isinstance(the_error, HTTPException):
            raise

        # The exception is LOGGED, or an error that never reaches the
        # log is an error nobody can see. The log carries the
        # exception's TYPE and the run id - and NOT the message,
        # which is the provider's or the client's own text.
        import logging as _logging

        # the log's level follows the status: a 4xx is the client's
        # own refusal and not the service's failure, so it is an INFO
        # - and it is not called a FAILED TURN, because the turn was
        # refused and not failed.
        from letta.schemas.openai.chat_completion_response import the_surface_status

        the_status = the_surface_status(the_error)
        the_logger = _logging.getLogger("letta.surface")
        if the_status < 500:
            the_logger.info(
                "the surface's request was refused: %s (run %s)",
                type(the_error).__name__,
                getattr(the_error, "run_id", None),
            )
        else:
            the_logger.error(
                "the surface's turn failed: %s (run %s)",
                type(the_error).__name__,
                getattr(the_error, "run_id", None),
            )
        return the_surface_error_response(the_error)
