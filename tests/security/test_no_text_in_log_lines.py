"""No chat text and no provider text in the log lines of a model call.

A provider's error can quote the request it refused, and a summary IS
the conversation. So the lines written around a model call say what
happened (the error's type, its status, its code, a length) and never
the text itself.
"""

import ast
import asyncio
import logging
import pathlib
import re
import types

import pytest

THE_TEXT = "the-private-text-of-the-chat"
THE_TREE = pathlib.Path(__file__).resolve().parents[2]

# The code that sees a provider's error or the conversation itself.
THE_FILES = [
    *sorted((THE_TREE / "letta/llm_api").glob("*.py")),
    *sorted((THE_TREE / "letta/adapters").glob("*.py")),
    *sorted((THE_TREE / "letta/interfaces").glob("*.py")),
    *sorted((THE_TREE / "letta/services/summarizer").glob("*.py")),
    *sorted((THE_TREE / "letta/agents").glob("*.py")),
    THE_TREE / "letta/jobs/llm_batch_job_polling.py",
    THE_TREE / "letta/server/rest_api/streaming_response.py",
    THE_TREE / "letta/services/telemetry_manager.py",
]
THE_LEVELS = {"debug", "info", "warning", "warn", "error", "exception", "critical"}

# What a log line may write. A value that is on neither list fails the
# test: look at what it can hold before you add it, and write a length,
# an id, describe_error() or describe_code() instead when it is text.
THE_SAFE_CALLS = {"len", "type", "bool", "describe_error", "describe_code"}
THE_SAFE_NAMES = re.compile(
    r"id|ids|handle|model|mode|role|status|index|idx|otid|status_code|stop_reason|temperature"
    r"|\w*_(id|ids|handle|model|type|status|count|counts|index|idx|tokens|size|limit|threshold|estimate|window|duration|chars|retries)"
    r"|(MAX|ANTHROPIC_MAX)_[A-Z_]+"
)
THE_REVIEWED = {
    "'cache_control' in last_block",
    "1",
    "[m['role'] for m in openai_msgs]",
    "[type(m).__name__ for m in skipped]",
    "_ah.get_circuit_breaker_counts(self).get('llm_api_error', 0)",
    "_display_url_or(endpoint)",
    "_hard.get_circuit_breaker_counts(self).get('context_window_overflow', 0)",
    "_hard.get_circuit_breaker_counts(self).get('llm_api_error', 0)",
    "_request_excerpt(request_data)",  # withheld unless the operator turns the provider trace on
    "_trip",
    "allowed_formats",
    "attempt + 1",
    "backend.__class__.__name__",
    "batch_id_str",
    "budget_decision.reason",
    "cap",
    "capabilities",
    "constraints.max_tools",
    "data.get('model')",
    "dropped_messages",
    "e.code",
    "elapsed",
    "empty_blocks_removed",
    "event.response.usage.output_tokens if event.response.usage else 'N/A'",
    "force_tool_call",
    "getattr(e, 'status_code', None)",
    "is_serverless",
    "key_to_remove",
    "last_block.get('type')",
    "last_block['cache_control']",
    "last_msg.get('role')",
    "len(chunk_inputs[0]) if chunk_inputs else 0",
    "len(essential) + len(non_essential)",
    "len(in_context_messages) - 2",
    "llm_config.handle if llm_config else None",
    "llm_config.model if llm_config else None",
    "llm_config.model_dump_json(indent=4)",
    "llm_request_attempt + 1",
    "max_stream_silence",
    "model_name",
    "original_len",
    "reason",
    "ref",
    "resolved",
    "response_dict['id']",
    "response_dict['usage']['input_tokens']",
    "response_dict['usage']['output_tokens']",
    "schema_part['format']",
    "self._provider_name()",
    "self._provider_prefix()",
    "self._watchdog_run_len",
    "self.actor.name",
    "self.anthropic_batches",
    "self.circuit_breaker.get_counts().get('context_window_overflow', 0)",
    "self.circuit_breaker.get_counts().get('llm_api_error', 0)",
    "self.final_response is not None",
    "self.response_started",
    "self.stream_was_cancelled",
    "self.total_batches",
    "self.total_events_received",
    "silence",
    "step_progression",
    "step_progression.name",
    "summarizer_settings.max_summarizer_retries + 1",
    "thinking_budget",
    "tool.function.name",
    "tool_call_parser",
    "tool_rules_solver.previously_called_tools",
    "total_message_count - target_message_start",
    "wait",
}

def _is_safe(the_value) -> bool:
    """A single safe call, or a plain dotted name that ends in a safe word."""
    if ast.unparse(the_value) in THE_REVIEWED:
        return True
    if isinstance(the_value, ast.Attribute) and the_value.attr == "__name__":
        the_value = the_value.value
        return isinstance(the_value, ast.Call) and ast.unparse(the_value.func) == "type"
    if isinstance(the_value, ast.Call):
        return ast.unparse(the_value.func) in THE_SAFE_CALLS
    if not isinstance(the_value, (ast.Name, ast.Attribute)) or not THE_SAFE_NAMES.fullmatch(ast.unparse(the_value).rsplit(".", 1)[-1]):
        return False
    while isinstance(the_value, (ast.Attribute, ast.Subscript)):
        the_value = the_value.value
    return isinstance(the_value, ast.Name)


def _the_values(the_call):
    """Each value the call writes: a plain argument, or a {value} in an f-string."""
    the_keywords = [a_keyword.value for a_keyword in the_call.keywords if a_keyword.arg not in ("exc_info", "stack_info", "stacklevel")]
    for an_argument in the_call.args + the_keywords:
        if isinstance(an_argument, ast.JoinedStr):
            for a_part in an_argument.values:
                if not isinstance(a_part, ast.FormattedValue):
                    continue
                # a tool's name, quoted: the model may have made it up, and
                # quoted it can't become a line of its own
                if a_part.conversion == ord("r") and ast.unparse(a_part.value).endswith("name"):
                    continue
                yield a_part.value
        elif not isinstance(an_argument, ast.Constant):
            yield an_argument


def _the_unknown_values(the_source: str):
    """The line and the text of each value that is on neither list."""
    for a_node in ast.walk(ast.parse(the_source)):
        if not isinstance(a_node, ast.Call):
            continue
        the_function = a_node.func
        if isinstance(the_function, ast.Attribute):
            is_a_log_line = the_function.attr in THE_LEVELS and "log" in ast.unparse(the_function.value).lower()
        else:
            is_a_log_line = isinstance(the_function, ast.Name) and the_function.id in ("print", "printd")
        for a_value in _the_values(a_node) if is_a_log_line else ():
            if not _is_safe(a_value):
                yield a_node.lineno, ast.unparse(a_value)


def test_the_scan_sees_each_way_to_write_text():
    the_source = """
logger.error(f"a {e}")
logger.error(f"b {str(e)}")
logger.warn("c %s", message)
self.logger.error("d %s", traceback.format_exc())
logger.debug("e:", block)
print(f"f {response_data}")
logger.error(f"g {str(e) or run.id}")
logger.error("h", extra={"text": text})
logger.error(f"i {parse(text).id}")
logger.error(f"fine {type(e).__name__} {describe_error(e)} {len(text)} {run.id} {tool_name!r}")
"""
    assert [a_line for a_line, _ in _the_unknown_values(the_source)] == [2, 3, 4, 5, 6, 7, 8, 9, 10]


def test_every_value_in_a_log_line_around_a_model_call_is_known():
    the_found = [
        f"{a_file.relative_to(THE_TREE)}:{a_line} writes {a_text}"
        for a_file in THE_FILES
        for a_line, a_text in _the_unknown_values(a_file.read_text())
    ]
    assert not the_found, "\n".join(the_found)


class _TheProviderError(Exception):
    status_code = 400
    code = "context_length_exceeded"


def test_an_error_is_described_without_its_text():
    from letta.errors import ErrorCode
    from letta.log import describe_code, describe_error

    the_error = _TheProviderError(f"the request was: {THE_TEXT}")
    the_error.__cause__ = ValueError(THE_TEXT)
    the_error.request_id = "req_011CQ-x"
    assert describe_error(the_error) == "_TheProviderError status=400 code=context_length_exceeded request=req_011CQ-x cause=ValueError"
    # what isn't a short plain word is text, or a line of its own, or a key
    the_error.request_id = THE_TEXT
    for a_code in (f"bad request: {THE_TEXT}", "ok\nERROR forged", "sk-proj-abc"):
        the_error.code = a_code
        assert describe_error(the_error) == "_TheProviderError status=400 code=(not a plain code) cause=ValueError"
    # our own codes are enums
    the_error.code = ErrorCode.RATE_LIMIT_EXCEEDED
    assert describe_error(the_error) == "_TheProviderError status=400 code=RATE_LIMIT_EXCEEDED cause=ValueError"
    assert describe_error(None) == "None"
    assert describe_code({"message": THE_TEXT}) == "(not a plain code)"


def test_an_error_raised_while_another_was_handled_names_that_one_too():
    from letta.log import describe_error

    try:
        try:
            raise ValueError(THE_TEXT)
        except ValueError:
            raise RuntimeError(THE_TEXT)
    except RuntimeError as the_error:
        assert describe_error(the_error) == "RuntimeError cause=ValueError"


def test_the_status_of_an_httpx_error_is_kept():
    import httpx

    from letta.log import describe_error

    the_request = httpx.Request("GET", f"http://localhost/?key={THE_TEXT}")
    the_error = httpx.HTTPStatusError(THE_TEXT, request=the_request, response=httpx.Response(429, request=the_request))
    assert describe_error(the_error) == "HTTPStatusError status=429"


class _TheClient:
    """A model client that fails a number of times, and then summarizes."""

    def __init__(self, the_failures):
        self.the_failures = the_failures

    def set_telemetry_context(self, **kwargs):
        """The case has no telemetry."""

    async def prepare_request_data(self, *args, **kwargs):
        return {"messages": [{"role": "user", "content": THE_TEXT}]}

    def handle_llm_error(self, e, llm_config=None):
        from letta.errors import ContextWindowExceededError

        return ContextWindowExceededError(message=f"too long: {THE_TEXT}")


@pytest.mark.parametrize("the_failures", [0, 1, 2, 3])
def test_a_compaction_writes_no_text_at_any_level(monkeypatch, caplog, the_failures):
    """The summary, and every fallback it can take, with DEBUG on."""
    from letta.schemas.enums import MessageRole
    from letta.schemas.letta_message_content import TextContent
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.message import Message
    from letta.services.summarizer import summarizer as the_module

    the_client = _TheClient(the_failures)
    monkeypatch.setattr(the_module.LLMClient, "create", lambda *args, **kwargs: the_client)
    the_calls = []

    async def _the_request(*args, **kwargs):
        the_calls.append(1)
        if len(the_calls) <= the_failures:
            raise _TheProviderError(f"the request was: {THE_TEXT}")
        return f"a summary of {THE_TEXT}"

    monkeypatch.setattr(the_module, "_run_summarizer_request", _the_request)
    the_messages = [Message(role=MessageRole.user, content=[TextContent(text=THE_TEXT)], agent_id="agent-1") for _ in range(3)]
    the_lines = []

    class _TheHandler(logging.Handler):
        def emit(self, record):
            the_lines.append(record.getMessage())

    the_handler = _TheHandler(level=logging.DEBUG)
    the_level = the_module.logger.level
    the_module.logger.addHandler(the_handler)
    the_module.logger.setLevel(logging.DEBUG)
    try:
        the_actor = types.SimpleNamespace(id="user-1", organization_id="org-1")
        the_turn = the_module.simple_summary(the_messages, LLMConfig.default_config("gpt-4o-mini"), the_actor)
        if the_failures < 3:
            assert THE_TEXT in asyncio.run(the_turn), "the summary itself must still carry the text"
        else:
            with pytest.raises(Exception, match="too long"):
                asyncio.run(the_turn)
    finally:
        the_module.logger.removeHandler(the_handler)
        the_module.logger.setLevel(the_level)
    assert len(the_calls) == min(the_failures + 1, 3), "the fallbacks did not run, so this case proves nothing"
    assert the_lines, "nothing was logged, so this case proves nothing"
    assert not [a_line for a_line in the_lines if THE_TEXT in a_line]


def test_the_server_downloads_nothing_when_it_starts():
    """The sentence data ships with the library that uses it."""
    the_app = (THE_TREE / "letta/server/rest_api/app.py").read_text()
    assert "nltk" not in the_app


@pytest.mark.parametrize("the_type", ["memgpt_v2_agent", "voice_convo_agent"])
def test_sleeptime_without_an_embedding_model_is_refused_before_anything_is_created(the_type):
    from letta.errors import LettaInvalidArgumentError
    from letta.schemas.agent import CreateAgent
    from letta.schemas.llm_config import LLMConfig
    from letta.server.server import SyncServer

    the_created = []

    class _TheAgents:
        async def create_agent_async(self, **kwargs):
            the_created.append(kwargs)
            raise AssertionError("an agent was created before the refusal")

    the_server = SyncServer.__new__(SyncServer)
    the_server.agent_manager = _TheAgents()
    the_request = CreateAgent(
        name="a", agent_type=the_type, enable_sleeptime=True, llm_config=LLMConfig.default_config("gpt-4o-mini"), embedding_config=None
    )
    with pytest.raises(LettaInvalidArgumentError, match="needs an embedding model"):
        asyncio.run(the_server.create_agent_async(the_request, actor=types.SimpleNamespace(id="user-1", organization_id="org-1")))
    assert not the_created
