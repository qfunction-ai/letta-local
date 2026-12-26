"""What an app reads about a failure, in the server's own words.

The text of a model server's error can repeat a part of the conversation or name an address inside the
network. So can the text of an exception of a library. Neither is passed on: not to the app, and not to
the records of the run and the step. What happened is said here, with the status that the model server
answered with. An error of the server itself keeps its text, because an app can act on it.
"""

import re
import traceback
from typing import Iterator, Optional

from letta.errors import ContextWindowExceededError, LettaError, LLMConnectionError, LLMEmptyResponseError, LLMTimeoutError
from letta.log import describe_error

# the libraries that speak with a model server
_THE_LIBRARIES = {"openai", "anthropic", "google", "httpx", "httpcore", "botocore", "mistralai"}


def _all_errors_behind(an_error: BaseException) -> Iterator[BaseException]:
    the_seen: list = []
    while an_error is not None and an_error not in the_seen:
        the_seen.append(an_error)
        yield an_error
        an_error = an_error.__cause__ or an_error.__context__


def _the_status_of(an_error: BaseException) -> Optional[int]:
    """The status that the model server answered with. An error of ours that was made from its answer has it behind it."""
    for a_cause in _all_errors_behind(an_error):
        the_response = getattr(a_cause, "response", None)
        for a_status in (getattr(a_cause, "status_code", None), getattr(the_response, "status_code", None), getattr(a_cause, "code", None)):
            if type(a_status) is int and 400 <= a_status <= 599:
                return a_status
    return None


def where_it_happened(an_error: Optional[BaseException]) -> str:
    """The places in the code and the types of all errors behind it, without their texts."""
    if an_error is None:
        return ""
    the_types = " from ".join(type(a_cause).__name__ for a_cause in _all_errors_behind(an_error))
    return "".join(traceback.format_tb(an_error.__traceback__)) + the_types


def the_sentence(an_error: BaseException) -> str:
    from letta.llm_api.vllm_fields import the_refused_field

    if isinstance(an_error, LettaError):
        if an_error.the_text_is_our_own:
            return str(an_error)
    elif type(an_error).__module__.split(".")[0] not in _THE_LIBRARIES:
        return f"The server had an error: {describe_error(an_error)}."
    the_status = _the_status_of(an_error)
    if isinstance(an_error, ContextWindowExceededError):
        the_window = re.search(r"maximum context length is (\d{1,9})\b", str(an_error))
        return f"The conversation is too long for the model{f', which takes {the_window[1]} tokens' if the_window else ''}."
    if the_status == 400 and (the_field := the_refused_field(str(an_error))):
        return f"The model server refused the field {the_field}."
    if the_status is not None:
        return f"The model server answered with the status {the_status}."
    if isinstance(an_error, LLMTimeoutError):
        return "The request to the model took too long."
    if isinstance(an_error, LLMConnectionError):
        return "The model server couldn't be reached, or the connection broke."
    if isinstance(an_error, LLMEmptyResponseError):
        return "The model's answer was empty."
    return "The request to the model failed."
