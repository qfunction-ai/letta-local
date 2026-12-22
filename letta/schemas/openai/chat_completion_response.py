import datetime
from typing import List, Literal, Optional, Union

from pydantic import BaseModel

# class ToolCallFunction(BaseModel):
#     name: str
#     arguments: str


class FunctionCall(BaseModel):
    arguments: str
    name: str


class ToolCall(BaseModel):
    id: str
    # "Currently, only function is supported"
    type: Literal["function"] = "function"
    # function: ToolCallFunction
    function: FunctionCall


class ToolCallDenial(ToolCall):
    reason: Optional[str] = None


class LogProbToken(BaseModel):
    token: str
    logprob: float
    bytes: Optional[List[int]]


# Legacy?
class MessageContentLogProb(BaseModel):
    token: str
    logprob: float
    bytes: Optional[List[int]]
    top_logprobs: Optional[List[LogProbToken]]


class TopLogprob(BaseModel):
    token: str
    bytes: Optional[List[int]] = None
    logprob: float


class ChatCompletionTokenLogprob(BaseModel):
    token: str
    bytes: Optional[List[int]] = None
    logprob: float
    top_logprobs: List[TopLogprob]


class ChoiceLogprobs(BaseModel):
    content: Optional[List[ChatCompletionTokenLogprob]] = None

    refusal: Optional[List[ChatCompletionTokenLogprob]] = None


class Message(BaseModel):
    content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    role: str
    function_call: Optional[FunctionCall] = None  # Deprecated
    reasoning_content: Optional[str] = None  # Used in newer reasoning APIs, e.g. DeepSeek
    reasoning_content_signature: Optional[str] = None  # NOTE: for Anthropic
    redacted_reasoning_content: Optional[str] = None  # NOTE: for Anthropic
    omitted_reasoning_content: bool = False  # NOTE: for OpenAI o1/o3


class Choice(BaseModel):
    finish_reason: Optional[str] = None
    index: int
    message: Message
    logprobs: Optional[ChoiceLogprobs] = None
    seed: Optional[int] = None  # found in TogetherAI


class UsageStatisticsPromptTokenDetails(BaseModel):
    # None means provider didn't report this field, 0 means provider reported 0
    cached_tokens: Optional[int] = None  # OpenAI/Gemini: tokens served from cache
    cache_read_tokens: Optional[int] = None  # Anthropic: tokens read from cache
    cache_creation_tokens: Optional[int] = None  # Anthropic: tokens written to cache
    # NOTE: OAI specific
    # audio_tokens: int = 0

    def __add__(self, other: "UsageStatisticsPromptTokenDetails") -> "UsageStatisticsPromptTokenDetails":
        # Helper to add optional ints (None + None = None, None + N = N, N + M = N+M)
        def add_optional(a: Optional[int], b: Optional[int]) -> Optional[int]:
            if a is None and b is None:
                return None
            return (a or 0) + (b or 0)

        return UsageStatisticsPromptTokenDetails(
            cached_tokens=add_optional(self.cached_tokens, other.cached_tokens),
            cache_read_tokens=add_optional(self.cache_read_tokens, other.cache_read_tokens),
            cache_creation_tokens=add_optional(self.cache_creation_tokens, other.cache_creation_tokens),
        )


class UsageStatisticsCompletionTokenDetails(BaseModel):
    # None means provider didn't report this field, 0 means provider reported 0
    reasoning_tokens: Optional[int] = None
    # NOTE: OAI specific
    # audio_tokens: int = 0
    # accepted_prediction_tokens: int = 0
    # rejected_prediction_tokens: int = 0

    def __add__(self, other: "UsageStatisticsCompletionTokenDetails") -> "UsageStatisticsCompletionTokenDetails":
        # Helper to add optional ints (None + None = None, None + N = N, N + M = N+M)
        def add_optional(a: Optional[int], b: Optional[int]) -> Optional[int]:
            if a is None and b is None:
                return None
            return (a or 0) + (b or 0)

        return UsageStatisticsCompletionTokenDetails(
            reasoning_tokens=add_optional(self.reasoning_tokens, other.reasoning_tokens),
        )


class UsageStatistics(BaseModel):
    completion_tokens: int = 0
    prompt_tokens: int = 0
    total_tokens: int = 0

    prompt_tokens_details: Optional[UsageStatisticsPromptTokenDetails] = None
    completion_tokens_details: Optional[UsageStatisticsCompletionTokenDetails] = None

    def __add__(self, other: "UsageStatistics") -> "UsageStatistics":
        if self.prompt_tokens_details is None and other.prompt_tokens_details is None:
            total_prompt_tokens_details = None
        elif self.prompt_tokens_details is None:
            total_prompt_tokens_details = other.prompt_tokens_details
        elif other.prompt_tokens_details is None:
            total_prompt_tokens_details = self.prompt_tokens_details
        else:
            total_prompt_tokens_details = self.prompt_tokens_details + other.prompt_tokens_details

        if self.completion_tokens_details is None and other.completion_tokens_details is None:
            total_completion_tokens_details = None
        elif self.completion_tokens_details is None:
            total_completion_tokens_details = other.completion_tokens_details
        elif other.completion_tokens_details is None:
            total_completion_tokens_details = self.completion_tokens_details
        else:
            total_completion_tokens_details = self.completion_tokens_details + other.completion_tokens_details

        return UsageStatistics(
            completion_tokens=self.completion_tokens + other.completion_tokens,
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            prompt_tokens_details=total_prompt_tokens_details,
            completion_tokens_details=total_completion_tokens_details,
        )


# The surface's ONE error shape: the status map the design fixes, and
# the FIXED message for each one. The exception's own text never
# reaches the client - it quotes the client's values and the
# provider's messages.
#
# It lives here, and not in the route, because the route and the
# service both answer with it, and the service must not import the
# route.
_THE_SURFACE_ERRORS = {
    400: ("invalid_request", "the request could not be processed"),
    401: ("unauthorized", "the request is not authenticated"),
    402: ("insufficient_credits", "the request ran out of credits"),
    403: ("forbidden", "the request is not allowed"),
    404: ("not_found", "the resource was not found"),
    409: ("conflict", "the request conflicts with the current state"),
    413: ("payload_too_large", "the request body is over the cap"),
    422: ("unprocessable", "the request could not be processed"),
    429: ("rate_limited", "the request was rate limited"),
    499: ("client_closed_request", "the client closed the request"),
    500: ("internal_error", "the service could not complete the request"),
    502: ("bad_gateway", "the service could not reach the model provider"),
    503: ("service_unavailable", "the service is unavailable"),
    504: ("gateway_timeout", "the model provider did not answer in time"),
}

# The statuses a retry cannot fix: the conversation is busy, the run
# needs an approval, or the credits are gone. The header says so, so
# the client does not repeat the side effect.
_THE_NO_RETRY_STATUSES = (402, 409)


def the_surface_status(exc: Exception) -> int:
    """The status for an exception on the surface.

    Each exception gets the status the TREE'S OWN handler gives it
    (app.py): a 429 for the rate limit, a 404 for an unknown agent, a
    400 for a bad request, and so on. A status that invites a retry
    where a retry cannot work wastes the caller's time - so the rate
    limit is a 429 and the unknown agent is a 404.

    An exception with no status of its own is a 500: the service
    failed in a way nobody planned for, and the client must be told
    that a retry is not what it wants.
    """
    from letta.errors import (
        ConversationBusyError,
        InsufficientCreditsError,
        LettaInvalidArgumentError,
        LLMInsufficientCreditsError,
        MemoryRepoBusyError,
        PendingApprovalError,
    )
    from letta.services.in_process_lock import InProcessLockBusy

    # the tree's own handlers, by the exception they handle
    the_tree_status = _the_tree_status(exc)
    if the_tree_status is not None:
        return the_tree_status

    the_code = getattr(exc, "status_code", None)
    if isinstance(the_code, int) and the_code in _THE_SURFACE_ERRORS:
        return the_code

    if isinstance(exc, (ConversationBusyError, MemoryRepoBusyError, PendingApprovalError, InProcessLockBusy)):
        return 409
    if isinstance(exc, (InsufficientCreditsError, LLMInsufficientCreditsError)):
        return 402
    if isinstance(exc, LettaInvalidArgumentError):
        return 400
    return 500


def _the_tree_status(exc: Exception) -> Optional[int]:
    """The status the TREE'S OWN handler gives this exception.

    The tree's handlers are the truth, and they are READ from the app
    itself: the app registers a handler per exception, and the status
    is the one that handler answers with. So the table cannot drift
    from the tree - a handler the app adds is a status the surface
    gets, and a handler the app changes is a status the surface
    changes with it.

    The LLM errors are the exception: they are not registered by the
    app, and their statuses are the ones the LLM layer gives them - a
    429 for the rate limit, a 400 for a bad request, a 401 for an
    authentication failure, a 402 for the credits, a 403 for a denied
    permission, a 502 for a broken MCP connection, a 503 for a
    database timeout and a 504 for a timeout.
    """
    the_from_the_app = _the_status_from_the_app(exc)
    if the_from_the_app is not None:
        return the_from_the_app

    from letta.errors import (
        BedrockPermissionError,
        LettaMCPConnectionError,
        LLMAuthenticationError,
        LLMBadRequestError,
        LLMInsufficientCreditsError,
        LLMRateLimitError,
        LLMTimeoutError,
    )
    from letta.orm.errors import DatabaseTimeoutError

    if isinstance(exc, LLMRateLimitError):
        return 429
    if isinstance(exc, LLMBadRequestError):
        return 400
    if isinstance(exc, LLMAuthenticationError):
        # the MODEL PROVIDER refused the server's key: that is an
        # upstream failure and not the caller's. A 401 would tell the
        # caller that its OWN key is wrong.
        return 502
    if isinstance(exc, LLMInsufficientCreditsError):
        return 402
    if isinstance(exc, BedrockPermissionError):
        return 403
    if isinstance(exc, LLMTimeoutError):
        return 504
    if isinstance(exc, LettaMCPConnectionError):
        return 502
    if isinstance(exc, DatabaseTimeoutError):
        return 503
    return None


def _the_status_from_the_app(exc: Exception) -> Optional[int]:
    """The status the app's OWN handler gives this exception.

    The app registers a handler per exception, and the handler is a
    partial with the status it answers with. So the app is the source
    of truth, and the surface cannot drift from it.
    """
    try:
        from letta.server.rest_api.app import app
    except Exception:
        return None

    # the MOST SPECIFIC handler wins: an exception may subclass
    # another one the app also handles (a constraint violation is a
    # ValueError), and the app registers the specific one with the
    # specific status
    the_best = None
    the_best_depth = -1
    for the_exception, the_handler in app.exception_handlers.items():
        if not isinstance(the_exception, type) or not isinstance(exc, the_exception):
            continue
        the_depth = len(the_exception.__mro__)
        if the_depth <= the_best_depth:
            continue
        the_status = getattr(the_handler, "keywords", {}).get("code")
        if the_status is None:
            # the app WRAPS every handler once, and the wrapper keeps
            # the status the handler it wraps gives
            the_status = getattr(the_handler, "_the_status", None)
        if the_status is None:
            the_status = getattr(the_handler, "status_code", None)
        if isinstance(the_status, int):
            the_best = the_status
            the_best_depth = the_depth
    return the_best


def the_surface_error_response(exc: Exception, the_status: Optional[int] = None, the_message: Optional[str] = None):
    """The surface's error response: the shape, with a FIXED message.

    The body is `{"error": {"type": ..., "message": ...}}` - the same
    on every route, so a client parses one thing. The message is FIXED
    by the status; the exception's own text never reaches the client.

    The status may be given, for the errors the surface builds itself
    - the ones that happen after the turn has started, where the
    status comes from the error's type and not from an exception.
    """
    from fastapi.responses import JSONResponse

    if the_status is None:
        the_status = the_surface_status(exc)
    the_type, the_fixed_message = _THE_SURFACE_ERRORS.get(the_status, ("error", "the request could not be processed"))

    # the PARAMETER the surface does not support: the exception names
    # it, and the client needs to know which one. The message is
    # still FIXED - it carries the parameter's NAME and not the value,
    # and not the client's own text.
    the_argument = getattr(exc, "argument_name", None)
    if the_argument is None:
        # the exception carries the parameter's name in its details
        the_details = getattr(exc, "details", None)
        if isinstance(the_details, dict):
            the_argument = the_details.get("argument_name")
    if the_argument:
        the_fixed_message = f"the request carries the parameter '{the_argument}', and this endpoint does not support it"

    the_headers = {}
    if the_status in _THE_NO_RETRY_STATUSES:
        # a retry would fail the same way
        the_headers["x-should-retry"] = "false"

    return JSONResponse(
        status_code=the_status,
        content={"error": {"type": the_type, "message": the_message or the_fixed_message}},
        headers=the_headers,
    )


class ChatCompletionResponse(BaseModel):
    """https://platform.openai.com/docs/api-reference/chat/object"""

    id: str
    choices: List[Choice]
    created: Union[datetime.datetime, int]
    model: Optional[str] = None  # NOTE: this is not consistent with OpenAI API standard, however is necessary to support local LLMs
    # system_fingerprint: str  # docs say this is mandatory, but in reality API returns None
    system_fingerprint: Optional[str] = None
    # object: str = Field(default="chat.completion")
    object: Literal["chat.completion"] = "chat.completion"
    usage: UsageStatistics

    def __str__(self):
        return self.model_dump_json(indent=4)


class FunctionCallDelta(BaseModel):
    # arguments: Optional[str] = None
    name: Optional[str] = None
    arguments: Optional[str] = None
    # name: str


class ToolCallDelta(BaseModel):
    index: int
    id: Optional[str] = None
    # "Currently, only function is supported"
    type: Literal["function"] = "function"
    # function: ToolCallFunction
    function: Optional[FunctionCallDelta] = None


class MessageDelta(BaseModel):
    """Partial delta stream of a Message

    Example ChunkResponse:
    {
        'id': 'chatcmpl-9EOCkKdicNo1tiL1956kPvCnL2lLS',
        'object': 'chat.completion.chunk',
        'created': 1713216662,
        'model': 'gpt-4-0613',
        'system_fingerprint': None,
        'choices': [{
            'index': 0,
            'delta': {'content': 'User'},
            'logprobs': None,
            'finish_reason': None
        }]
    }
    """

    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    reasoning_content_signature: Optional[str] = None  # NOTE: for Anthropic
    redacted_reasoning_content: Optional[str] = None  # NOTE: for Anthropic
    tool_calls: Optional[List[ToolCallDelta]] = None
    role: Optional[str] = None
    function_call: Optional[FunctionCallDelta] = None  # Deprecated


class ChunkChoice(BaseModel):
    finish_reason: Optional[str] = None  # NOTE: when streaming will be null
    index: int
    delta: MessageDelta
    logprobs: Optional[ChoiceLogprobs] = None


class ChatCompletionChunkResponse(BaseModel):
    """https://platform.openai.com/docs/api-reference/chat/streaming"""

    id: str
    choices: List[ChunkChoice]
    created: Union[datetime.datetime, int]
    model: str
    # system_fingerprint: str  # docs say this is mandatory, but in reality API returns None
    system_fingerprint: Optional[str] = None
    # object: str = Field(default="chat.completion")
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    output_tokens: int = 0
