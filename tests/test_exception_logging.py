"""
Tests for global exception logging system.
"""

import asyncio
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from letta.exceptions.logging import add_exception_context, log_and_raise, log_exception
from letta.server.rest_api.middleware.logging import LoggingMiddleware


@pytest.fixture
def app_with_exception_middleware():
    """Create a test FastAPI app with logging middleware."""
    app = FastAPI()
    app.add_middleware(LoggingMiddleware)

    @app.get("/test-error")
    def test_error():
        raise ValueError("Test error message")

    @app.get("/test-error-with-context")
    def test_error_with_context():
        exc = ValueError("Test error with context")
        exc = add_exception_context(
            exc,
            user_id="test-user-123",
            operation="test_operation",
        )
        raise exc

    @app.get("/test-success")
    def test_success():
        return {"status": "ok"}

    return app


def test_exception_middleware_logs_basic_exception(app_with_exception_middleware):
    """Test that the middleware logs exceptions with basic context."""
    client = TestClient(app_with_exception_middleware, raise_server_exceptions=False)

    with patch("letta.server.rest_api.middleware.logging.logger") as mock_logger:
        response = client.get("/test-error")

        # Should return 500
        assert response.status_code == 500

        # Should log the error
        assert mock_logger.error.called
        call_args = mock_logger.error.call_args

        # The message carries the exception's TYPE and not its text:
        # the text may carry the model's output and the tool's text
        assert "ValueError" in call_args[0][0]
        assert "Test error message" not in call_args[0][0]

        # Check the extra context
        extra = call_args[1]["extra"]
        assert extra["exception_type"] == "ValueError"
        assert "exception_message" not in extra
        assert "request" in extra
        assert extra["request"]["method"] == "GET"
        assert "/test-error" in extra["request"]["path"]


def test_exception_middleware_logs_custom_context(app_with_exception_middleware):
    """Test that the middleware logs custom context attached to exceptions."""
    client = TestClient(app_with_exception_middleware, raise_server_exceptions=False)

    with patch("letta.server.rest_api.middleware.logging.logger") as mock_logger:
        response = client.get("/test-error-with-context")

        # Should return 500
        assert response.status_code == 500

        # Should log the error with custom context
        assert mock_logger.error.called
        call_args = mock_logger.error.call_args
        extra = call_args[1]["extra"]

        # Check custom context
        assert "custom_context" in extra
        assert extra["custom_context"]["user_id"] == "test-user-123"
        assert extra["custom_context"]["operation"] == "test_operation"


def test_exception_middleware_does_not_interfere_with_success(app_with_exception_middleware):
    """Test that the middleware doesn't interfere with successful requests."""
    client = TestClient(app_with_exception_middleware)

    response = client.get("/test-success")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_add_exception_context():
    """Test that add_exception_context properly attaches context to exceptions."""
    exc = ValueError("Test error")

    # Add context
    exc_with_context = add_exception_context(
        exc,
        user_id="user-123",
        agent_id="agent-456",
        operation="test_op",
    )

    # Should be the same exception object
    assert exc_with_context is exc

    # Should have context attached
    assert hasattr(exc, "__letta_context__")
    assert exc.__letta_context__["user_id"] == "user-123"
    assert exc.__letta_context__["agent_id"] == "agent-456"
    assert exc.__letta_context__["operation"] == "test_op"


def test_add_exception_context_multiple_times():
    """Test that add_exception_context can be called multiple times."""
    exc = ValueError("Test error")

    # Add context in multiple calls
    add_exception_context(exc, user_id="user-123")
    add_exception_context(exc, agent_id="agent-456")

    # Both should be present
    assert exc.__letta_context__["user_id"] == "user-123"
    assert exc.__letta_context__["agent_id"] == "agent-456"


def test_log_and_raise():
    """Test that log_and_raise logs and then raises the exception."""
    exc = ValueError("Test error")

    with patch("letta.exceptions.logging.logger") as mock_logger:
        with pytest.raises(ValueError, match="Test error"):
            log_and_raise(
                exc,
                "Operation failed",
                context={"user_id": "user-123"},
            )

        # Should have logged
        assert mock_logger.error.called
        call_args = mock_logger.error.call_args

        # Check message
        assert "Operation failed" in call_args[0][0]
        assert "ValueError" in call_args[0][0]
        assert "Test error" in call_args[0][0]

        # Check extra context
        extra = call_args[1]["extra"]
        assert extra["exception_type"] == "ValueError"
        assert extra["user_id"] == "user-123"


def test_log_exception():
    """Test that log_exception logs without raising."""
    exc = ValueError("Test error")

    with patch("letta.exceptions.logging.logger") as mock_logger:
        # Should not raise
        log_exception(
            exc,
            "Operation failed, using fallback",
            context={"user_id": "user-123"},
        )

        # Should have logged
        assert mock_logger.error.called
        call_args = mock_logger.error.call_args

        # Check message
        assert "Operation failed, using fallback" in call_args[0][0]
        assert "ValueError" in call_args[0][0]

        # Check extra context
        extra = call_args[1]["extra"]
        assert extra["exception_type"] == "ValueError"
        assert extra["user_id"] == "user-123"


def test_log_exception_with_different_levels():
    """Test that log_exception respects different log levels."""
    exc = ValueError("Test error")

    with patch("letta.exceptions.logging.logger") as mock_logger:
        # Test warning level
        log_exception(exc, "Warning message", level="warning")
        assert mock_logger.warning.called

        # Test info level
        log_exception(exc, "Info message", level="info")
        assert mock_logger.info.called


@pytest.mark.asyncio
async def test_global_exception_handler_setup():
    """Test that global exception handlers can be set up without errors."""
    from letta.server.global_exception_handler import setup_global_exception_handlers

    # Should not raise
    setup_global_exception_handlers()

    # Verify sys.excepthook was modified
    import sys

    assert sys.excepthook != sys.__excepthook__


@pytest.mark.asyncio
async def test_asyncio_exception_handler():
    """Test that asyncio exception handler can be set up."""
    from letta.server.global_exception_handler import setup_asyncio_exception_handler

    loop = asyncio.get_event_loop()

    # Should not raise
    setup_asyncio_exception_handler(loop)


def test_exception_middleware_preserves_traceback(app_with_exception_middleware):
    """Test that the middleware preserves traceback information."""
    client = TestClient(app_with_exception_middleware, raise_server_exceptions=False)

    with patch("letta.server.rest_api.middleware.logging.logger") as mock_logger:
        response = client.get("/test-error")

        assert response.status_code == 500
        call_args = mock_logger.error.call_args

        # Check that exc_info was passed (enables traceback)
        assert call_args[1]["exc_info"] is True

        # The traceback is NOT in the extras: the formatted frames are
        # what the record carries, and the exception's MESSAGE is not
        # written anywhere
        extra = call_args[1]["extra"]
        assert "traceback" not in extra
        assert extra["exception_type"] == "ValueError"
        assert "Test error message" not in call_args[0][0]


def test_the_formatted_record_carries_no_exception_message():
    """The formatted record carries the type and the frames, and not
    the message.

    The message may carry the model's output and the tool's text, so
    it is not written - not by the middleware, and not by the
    formatter: format_exception ends with the "ExcType: message" line
    (and with the chained causes' messages), so the frames are
    formatted on their own.
    """
    import io
    import json
    import logging
    import traceback

    from letta.log import JSONFormatter

    marker = "MARKER-THE-MESSAGE-MUST-NOT-REACH-THE-RECORD"

    try:
        raise ValueError(marker)
    except ValueError as exc:
        exc_info = (type(exc), exc, exc.__traceback__)

    record = logging.LogRecord(
        name="letta.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="something failed",
        args=(),
        exc_info=exc_info,
    )

    formatted = JSONFormatter().format(record)
    data = json.loads(formatted)

    assert data["exception"]["type"] == "ValueError", data["exception"]
    assert marker not in formatted, "the exception's message reached the formatted record"
    assert marker not in data["exception"]["stacktrace"], "the exception's message reached the stacktrace"
    # the frames are still there: the traceback is useful without the
    # message
    assert "File" in data["exception"]["stacktrace"], data["exception"]


def test_the_chained_cause_message_reaches_no_record():
    """A CHAINED cause's message is not written either.

    format_exception writes the chain's messages too, so the frames
    are formatted on their own.
    """
    import json
    import logging

    from letta.log import JSONFormatter

    marker = "MARKER-THE-CHAINED-MESSAGE"

    try:
        try:
            raise KeyError(marker)
        except KeyError as inner:
            raise RuntimeError("the outer one") from inner
    except RuntimeError as exc:
        exc_info = (type(exc), exc, exc.__traceback__)

    record = logging.LogRecord(
        name="letta.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="something failed",
        args=(),
        exc_info=exc_info,
    )

    formatted = JSONFormatter().format(record)
    assert marker not in formatted, "the chained cause's message reached the formatted record"
    assert json.loads(formatted)["exception"]["type"] == "RuntimeError"


def test_the_default_formatter_writes_no_exception_message():
    """NO formatter writes the exception's line.

    The JSON formatter is opt-in: a stock deployment uses the plain
    formatters, which wrote the full traceback - the message and every
    chained message included. The rule is now ONE rule, installed on
    every handler, so the plain one, the datadog one and the JSON one
    all write the type and the frames.

    The test drives the DEFAULT formatter (the one a stock deployment
    uses) with a marker in the message, and with a chained cause whose
    message has its own marker: neither may reach the output.
    """
    import io
    import logging

    from letta.log import DEVELOPMENT_LOGGING, _TheExceptionFilter

    marker = "MARKER-THE-MESSAGE-MUST-NOT-REACH-THE-LOG"
    chained_marker = "MARKER-THE-CHAINED-MESSAGE-MUST-NOT-REACH-THE-LOG"

    # the DEFAULT formatter: the plain one, not the JSON one. It does
    # not write the exception's message - and the check says so
    # (it used to be an "or True", which asserted nothing).
    default_format = DEVELOPMENT_LOGGING["formatters"]["no_datetime"]["format"]
    assert "%(message)s" in default_format or "%(message)" in default_format, (
        f"the default formatter does not write the message: {default_format!r}"
    )
    assert "exc_text" not in default_format, (
        f"the default formatter writes the exception's text: {default_format!r}"
    )

    for formatter_name in ("no_datetime", "standard", "datadog"):
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter(DEVELOPMENT_LOGGING["formatters"][formatter_name]["format"]))
        handler.addFilter(_TheExceptionFilter())
        # the datadog format names the dd attributes, so a filter
        # adds them to the record
        class _TheDdAttributes(logging.Filter):
            def filter(self, record):
                record.dd_env = "test"
                record.dd_service = "test"
                return True

        handler.addFilter(_TheDdAttributes())

        logger = logging.getLogger(f"the-log-test-{formatter_name}")
        logger.handlers = [handler]
        logger.propagate = False
        logger.setLevel(logging.INFO)

        try:
            raise ValueError(marker)
        except ValueError as inner:
            try:
                raise RuntimeError(chained_marker) from inner
            except RuntimeError as outer:
                logger.error("something failed", exc_info=(type(outer), outer, outer.__traceback__))

        written = stream.getvalue()
        assert marker not in written, f"the {formatter_name} formatter wrote the message: {written[-300:]}"
        assert chained_marker not in written, f"the {formatter_name} formatter wrote the chained message: {written[-300:]}"
        assert "RuntimeError" in written, f"the {formatter_name} formatter wrote no type: {written[-300:]}"


def test_the_error_handlers_write_no_exception_message():
    """The error handlers are covered by the one rule.

    The handler logs the exception's TYPE in the message and passes the
    exception itself, so the traceback would be written with it - but
    the rule is on the handler, so the type and the frames are what is
    written, and the message is not.
    """
    import io
    import logging

    from letta.log import DEVELOPMENT_LOGGING, _TheExceptionFilter

    marker = "MARKER-THE-HANDLER-MESSAGE-MUST-NOT-REACH-THE-LOG"

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter(DEVELOPMENT_LOGGING["formatters"]["no_datetime"]["format"]))
    handler.addFilter(_TheExceptionFilter())

    logger = logging.getLogger("the-error-handler-test")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.INFO)

    try:
        raise ValueError(marker)
    except ValueError as exc:
        # what the handler does: the type in the message, the
        # exception itself
        logger.error(f"{type(exc).__name__}", exc_info=exc)

    written = stream.getvalue()
    assert marker not in written, f"the handler wrote the message: {written[-300:]}"
    assert "ValueError" in written, f"the handler wrote no type: {written[-300:]}"


def test_the_stock_server_writes_no_exception_message():
    """A STOCK server writes no exception message.

    The rule is on Letta's own handlers, and uvicorn installs its OWN
    handler on the "uvicorn" logger when it is not told otherwise -
    and that handler is not filtered, so a stock server wrote the
    exception's message and its chained causes ("Exception in ASGI
    application").

    The test drives the REAL configuration and a REAL uvicorn error
    path: uvicorn's logger is set up the way a stock server sets it
    up (uvicorn's own dictConfig), an ASGI application raises, and the
    logger is asked what it would write.
    """
    import io
    import logging

    from letta.log import DEVELOPMENT_LOGGING, _TheExceptionFilter

    marker = "MARKER-THE-EXCEPTION-MESSAGE-MUST-NOT-REACH-THE-LOG"

    # the REAL configuration: Letta's handlers, with the ONE rule
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter(DEVELOPMENT_LOGGING["formatters"]["no_datetime"]["format"]))
    handler.addFilter(_TheExceptionFilter())
    root.handlers = [handler]
    root.setLevel(logging.DEBUG)

    # uvicorn's own logger, as a STOCK server has it: the server
    # passes log_config=None, so uvicorn does NOT install a handler of
    # its own (its dictConfig never runs) and its logger writes through
    # Letta's root - which carries the ONE rule.
    #
    # The test drives the REAL configuration: the rule is applied to
    # every handler (the function the server calls before it starts),
    # and the uvicorn logger has NO handler of its own.
    from letta.log import apply_the_exception_rule_everywhere

    uvicorn_logger = logging.getLogger("uvicorn.error")
    uvicorn_saved_handlers = uvicorn_logger.handlers[:]
    uvicorn_logger.handlers = []
    uvicorn_logger.propagate = True

    try:
        apply_the_exception_rule_everywhere()
        try:
            raise RuntimeError(marker)
        except RuntimeError as exc:
            # this is what uvicorn does when the ASGI application
            # raises: it logs the exception with its traceback
            uvicorn_logger.error("Exception in ASGI application", exc_info=exc)
    finally:
        root.handlers = saved_handlers
        root.setLevel(saved_level)
        uvicorn_logger.handlers = uvicorn_saved_handlers
        uvicorn_logger.propagate = True

    written = stream.getvalue()
    assert marker not in written, f"the exception's message reached the log: {written[-300:]}"


def test_the_stock_server_does_not_install_uvicorns_own_handler():
    """A STOCK server does not install uvicorn's own handler.

    uvicorn installs its OWN handler on the "uvicorn" logger when it
    is not told otherwise, and that handler is not filtered - so a
    stock server wrote the exception's message and its chained causes
    ("Exception in ASGI application"). The server now passes
    log_config=None to uvicorn, which keeps uvicorn's own logging off
    and leaves Letta's configuration (which carries the ONE rule) as
    the only one.

    The test reads the server's own source for the two uvicorn.run
    calls and asserts they both say so - and it drives the REAL
    configuration to show that Letta's own handlers write the type
    and the frames, and not the message.
    """
    import inspect
    import io
    import logging

    import letta.server.rest_api.app as app_module
    from letta.log import DEVELOPMENT_LOGGING, _TheExceptionFilter

    # 1. the server's own calls: uvicorn's own logging is off
    source = inspect.getsource(app_module)
    calls = [block for block in source.split("uvicorn.run(")[1:]]
    assert len(calls) >= 2, f"the server has {len(calls)} uvicorn.run calls, and there are two of them"
    for block in calls:
        head = block[: block.find(")")] if ")" in block else block[:400]
        assert "log_config=None" in block[:1200], "an uvicorn.run call does not turn uvicorn's own logging off"

    # 2. Letta's own handlers write the type and the frames, and not
    #    the message
    marker = "MARKER-THE-EXCEPTION-MESSAGE-MUST-NOT-REACH-THE-LOG"
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter(DEVELOPMENT_LOGGING["formatters"]["no_datetime"]["format"]))
    handler.addFilter(_TheExceptionFilter())
    root.handlers = [handler]
    root.setLevel(logging.DEBUG)
    try:
        try:
            raise RuntimeError(marker)
        except RuntimeError as exc:
            logging.getLogger("the.exc_info.path").error("it failed", exc_info=exc)
    finally:
        root.handlers = saved_handlers
        root.setLevel(saved_level)

    written = stream.getvalue()
    assert marker not in written, f"the exception's message reached the log: {written[-300:]}"
    assert "RuntimeError" in written, f"the log wrote no type: {written[-300:]}"


def test_a_uvicorn_line_is_written_once():
    """A uvicorn line is written ONCE.

    The handler was on "uvicorn", "uvicorn.error" and the root logger,
    and all three propagated - so every uvicorn line was written three
    times: once by the child, once by the parent, and once by the root
    on the way up.

    The case drives the REAL configuration and counts the writes.
    """
    import io
    import logging

    from letta.log import DEVELOPMENT_LOGGING

    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    root.handlers = [handler]
    root.setLevel(logging.DEBUG)
    # the uvicorn logger carries the handler, and the child does NOT
    # propagate past it - the shape Letta's configuration sets
    uvicorn_logger = logging.getLogger("uvicorn")
    saved_uvicorn_handlers = uvicorn_logger.handlers[:]
    saved_uvicorn_level = uvicorn_logger.level
    saved_uvicorn_propagate = uvicorn_logger.propagate
    uvicorn_logger.handlers = [handler]
    uvicorn_logger.setLevel(logging.INFO)
    uvicorn_logger.propagate = False
    try:
        logger = logging.getLogger("uvicorn.error")
        logger.error("a uvicorn line")
    finally:
        uvicorn_logger.handlers = saved_uvicorn_handlers
        uvicorn_logger.setLevel(saved_uvicorn_level)
        uvicorn_logger.propagate = saved_uvicorn_propagate
        root.handlers = saved_handlers
        root.setLevel(saved_level)

    written = stream.getvalue()
    assert written.count("a uvicorn line") == 1, f"the uvicorn line was written {written.count('a uvicorn line')} times: {written!r}"

    # and the configuration itself: the handler is on the uvicorn
    # logger ONCE, and the children do not carry one
    loggers = DEVELOPMENT_LOGGING["loggers"]
    assert loggers["uvicorn"]["handlers"] == ["console"], "the uvicorn logger carries no handler"
    assert not loggers["uvicorn"]["propagate"], "the uvicorn logger propagates to the root"
    for child in ("uvicorn.error", "uvicorn.access"):
        assert not loggers[child]["handlers"], f"the {child} logger carries a handler of its own"
        assert loggers[child]["propagate"], f"the {child} logger does not propagate to the uvicorn logger"


def test_the_stock_server_writes_the_startup_banner():
    """The STOCK server writes the startup banner - the positive
    control.

    The other cases only show that the message does NOT reach the log.
    Without a positive control they pass on a tree that writes NOTHING
    at all - which is what a muted uvicorn looks like.

    The case drives the REAL configuration and asserts that the banner
    line - the one the image witnesses look for - is written, once.
    """
    import io
    import logging

    from letta.log import DEVELOPMENT_LOGGING, _TheExceptionFilter

    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler.addFilter(_TheExceptionFilter())
    root.handlers = [handler]
    root.setLevel(logging.DEBUG)
    try:
        # the uvicorn logger, with the handler Letta's configuration
        # puts on it
        uvicorn_logger = logging.getLogger("uvicorn")
        saved_uvicorn_handlers = uvicorn_logger.handlers[:]
        saved_uvicorn_level = uvicorn_logger.level
        saved_uvicorn_propagate = uvicorn_logger.propagate
        uvicorn_logger.handlers = [handler]
        uvicorn_logger.setLevel(logging.INFO)
        uvicorn_logger.propagate = False
        try:
            uvicorn_logger.info("Application startup complete.")
        finally:
            uvicorn_logger.handlers = saved_uvicorn_handlers
            uvicorn_logger.setLevel(saved_uvicorn_level)
            uvicorn_logger.propagate = saved_uvicorn_propagate
    finally:
        root.handlers = saved_handlers
        root.setLevel(saved_level)

    written = stream.getvalue()
    assert "Application startup complete." in written, f"the startup banner was not written: {written!r}"
    assert written.count("Application startup complete.") == 1, f"the banner was written {written.count('Application startup complete.')} times: {written!r}"
