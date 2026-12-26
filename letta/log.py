import enum
import json
import logging
import os
import re
import traceback
from datetime import datetime, timezone
from logging.config import dictConfig
from pathlib import Path
from sys import stdout
from typing import Any, Optional

from letta.log_context import get_log_context
from letta.settings import log_settings, settings, telemetry_settings

selected_log_level = logging.DEBUG if settings.debug else logging.INFO


# A short plain word. No dash: a key such as `sk-...` is not a code.
_A_CODE = re.compile(r"[A-Za-z0-9_.]{1,64}")
_A_REQUEST_ID = re.compile(r"req[A-Za-z0-9_-]{1,64}")


def describe_code(code: Any) -> str:
    """A provider's code, type or reason for a log line.

    The provider chooses it, so it is written only when it is a short
    plain word: anything else could be text, or a second log line.
    """
    if isinstance(code, enum.Enum):
        code = code.value
    if code is None:
        return "None"
    return str(code) if isinstance(code, (int, str)) and _A_CODE.fullmatch(str(code)) else "(not a plain code)"


def describe_error(error: Optional[BaseException]) -> str:
    """An error for a log line: its type, status, code and request id.

    A provider's error text can quote the request, so it can carry the
    conversation. The rest cannot, and it is what an operator needs to
    act on the error or to ask the provider about it. The text itself
    is never part of the result.
    """
    if error is None:
        return "None"
    the_parts = [type(error).__name__]
    the_status = getattr(error, "status_code", None)
    if the_status is None:
        # httpx keeps it on the response
        the_status = getattr(getattr(error, "response", None), "status_code", None)
    if isinstance(the_status, int):
        the_parts.append(f"status={the_status}")
    the_code = getattr(error, "code", None)
    if isinstance(the_code, (int, str, enum.Enum)):
        the_parts.append(f"code={describe_code(the_code)}")
    the_request = getattr(error, "request_id", None)
    if isinstance(the_request, str) and _A_REQUEST_ID.fullmatch(the_request):
        the_parts.append(f"request={the_request}")
    the_cause = error.__cause__ or error.__context__
    if the_cause is not None:
        the_parts.append(f"cause={type(the_cause).__name__}")
    return " ".join(the_parts)


def _the_exception_info(exc_info) -> dict:
    """The exception's TYPE and FRAMES, and not its message.

    The message may carry the model's output and the tool's text, and
    so may the CHAINED causes' messages. So the message is not written:
    the type is, and the traceback's FRAMES are (the values in a
    frame's locals are not part of the formatted traceback).

    format_tb, NOT format_exception: format_exception ends with the
    "ExcType: message" line and with the chained causes' messages.
    """
    exc_type = exc_info[0] if exc_info else None
    tb = exc_info[2] if exc_info and len(exc_info) > 2 else None
    return {
        "type": exc_type.__name__ if exc_type else None,
        "stacktrace": "".join(traceback.format_tb(tb)) if tb else "",
    }


def _format_the_exception(exc_info) -> str:
    """The exception's type and frames, as the TEXT every handler writes.

    This is the ONE rule: the plain formatters, the datadog one and
    the JSON one all write the exception through it, so no formatter
    writes the exception's line - with its message, and with every
    chained cause's message.
    """
    if not exc_info:
        return ""
    exc_type = exc_info[0] if exc_info else None
    tb = exc_info[2] if exc_info and len(exc_info) > 2 else None
    name = exc_type.__name__ if exc_type else "Exception"
    frames = "".join(traceback.format_tb(tb)) if tb else ""
    return f"{name}\n{frames}" if frames else name


class _TheExceptionFilter(logging.Filter):
    """Strip the exception's MESSAGE from every record.

    The filter is installed on EVERY handler, so the rule is one rule:
    the record's exc_info is replaced with one whose traceback is
    rendered as the type and the frames - and with no message, and with
    no chained cause's message.

    The message may carry the model's output and the tool's text, and
    it is not written anywhere.
    """

    def filter(self, record):
        exc_info = getattr(record, "exc_info", None)
        if not exc_info:
            return True
        exc_type = exc_info[0] if exc_info else None
        tb = exc_info[2] if exc_info and len(exc_info) > 2 else None
        # the frames are rendered on their own, and the type is the
        # only description of the failure
        frames = "".join(traceback.format_tb(tb)) if tb else ""
        name = exc_type.__name__ if exc_type else "Exception"
        record.exc_text = f"{name}\n{frames}" if frames else name
        # the type and the frames travel in the record, so the JSON
        # formatter's "exception" field still carries them - the
        # exception itself (with its MESSAGE and its chained causes)
        # is what must not be written
        record.the_exception = {"type": name, "stacktrace": frames}
        # the formatter writes the record's own field and not the
        # exception itself
        record.exc_info = None
        return True



class _TheExceptionFormatter(logging.Formatter):
    """The formatter that writes the exception's type and frames only.

    It is installed on EVERY handler, so the stock deployment (which
    uses the plain formatters) writes the same thing as the JSON one:
    the type and the frames, and never the exception's line with its
    message.
    """

    def formatException(self, ei):
        return _format_the_exception(ei)



class JSONFormatter(logging.Formatter):
    """
    Custom JSON formatter for structured logging with Datadog integration.

    Outputs logs in JSON format with fields compatible with Datadog log ingestion.
    Automatically includes trace correlation fields when Datadog tracing is enabled.

    Usage:
        Enable JSON logging by setting the environment variable:
            LETTA_LOGGING_JSON_LOGGING=true

        Add custom structured fields to logs using the 'extra' parameter:
            logger.info("User action", extra={"user_id": "123", "action": "login"})

        These fields will be automatically included in the JSON output and
        indexed by Datadog for filtering and analysis.

    Output format:
        {
            "timestamp": "2025-10-23T18:34:24.931739+00:00",
            "level": "INFO",
            "logger": "Letta.module",
            "message": "Log message",
            "module": "module_name",
            "function": "function_name",
            "line": 123,
            "dd.trace_id": "1234567890",  # Added when Datadog tracing is enabled
            "dd.span_id": "9876543210",   # Added when Datadog tracing is enabled
            "custom_field": "custom_value" # Any extra fields you provide
        }
    """

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON with Datadog-compatible fields."""
        # Base log structure
        log_data: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Add Datadog trace correlation if available
        # ddtrace automatically injects these attributes when logging is patched
        if hasattr(record, "dd.trace_id"):
            log_data["dd.trace_id"] = getattr(record, "dd.trace_id")
        if hasattr(record, "dd.span_id"):
            log_data["dd.span_id"] = getattr(record, "dd.span_id")
        if hasattr(record, "dd.service"):
            log_data["dd.service"] = getattr(record, "dd.service")
        if hasattr(record, "dd.env"):
            log_data["dd.env"] = getattr(record, "dd.env")
        if hasattr(record, "dd.version"):
            log_data["dd.version"] = getattr(record, "dd.version")

        # Add OpenTelemetry trace correlation (for OTEL → Datadog integration)
        try:
            from opentelemetry import trace

            span = trace.get_current_span()
            if span and span.get_span_context().is_valid:
                ctx = span.get_span_context()
                # Format trace_id and span_id as Datadog expects (decimal strings)
                log_data["dd.trace_id"] = str(ctx.trace_id)
                log_data["dd.span_id"] = str(ctx.span_id)
        except Exception:
            # Fail silently if OTEL is not available
            pass

        # Add exception info if present: the type and the frames, by
        # the ONE rule (the same one every other handler uses). The
        # filter put them in the record, so the JSON field still
        # carries them - the exception itself (with its MESSAGE and
        # its chained causes) is not written.
        if record.exc_info:
            log_data["exception"] = _the_exception_info(record.exc_info)
        elif getattr(record, "the_exception", None):
            log_data["exception"] = dict(record.the_exception)

        # Add any extra fields from the log record
        # These are custom fields passed via logging.info("msg", extra={...})
        for key, value in record.__dict__.items():
            if key not in [
                "name",
                "msg",
                "args",
                "created",
                "filename",
                "funcName",
                "levelname",
                "levelno",
                "lineno",
                "module",
                "msecs",
                "message",
                "pathname",
                "process",
                "processName",
                "relativeCreated",
                "thread",
                "threadName",
                "exc_info",
                "exc_text",
                "stack_info",
                "dd_env",
                "dd_service",
            ] and not key.startswith("dd."):
                log_data[key] = value

        return json.dumps(log_data, default=str)


class DatadogEnvFilter(logging.Filter):
    """
    Logging filter that adds Datadog-specific attributes to log records.

    This enables log-trace correlation by injecting environment and service metadata
    that Datadog can use to link logs with traces and other telemetry data.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Add Datadog attributes to log record if Datadog is enabled."""
        if telemetry_settings.enable_datadog:
            record.dd_env = settings.environment or "development"
            record.dd_service = telemetry_settings.datadog_service_name
        else:
            # Provide defaults to prevent attribute errors if filter is applied incorrectly
            record.dd_env = ""
            record.dd_service = ""
        return True


class LogContextFilter(logging.Filter):
    """
    Logging filter that enriches log records with request context.

    Injects context-specific attributes like actor_id, agent_id, org_id, etc.
    into log records. These attributes are stored in a context variable
    and automatically included in all log messages within that context.

    This enables correlation of logs with specific requests, agents, and users
    in monitoring systems like Datadog.

    Usage:
        from letta.log_context import set_log_context, update_log_context

        # Set a single context value
        set_log_context("agent_id", "agent-123")

        # Set multiple context values
        update_log_context(agent_id="agent-123", actor_id="user-456")

        # All subsequent logs will include these attributes
        logger.info("Processing request")
        # Output: {"message": "Processing request", "agent_id": "agent-123", "actor_id": "user-456", ...}
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Add request context attributes to log record."""
        context = get_log_context()
        for key, value in context.items():
            if not hasattr(record, key):
                setattr(record, key, value)
        return True


def _setup_logfile() -> "Path":
    """ensure the logger filepath is in place

    Returns: the logfile Path
    """
    logfile = Path(settings.letta_dir / "logs" / "Letta.log")
    logfile.parent.mkdir(parents=True, exist_ok=True)
    logfile.touch(exist_ok=True)
    return logfile


# Sandboxed tool-execution children (Landlock sandbox et al.) must not
# configure the FILE logging handler: `import letta` inside the sandbox runs
# dictConfig at module import, and opening /root/.letta/logs/Letta.log under
# Landlock (writes denied outside the exec dir) raises PermissionError,
# killing the import BEFORE any tool code runs ("Unable to configure handler
# 'file'"). Tool subprocess stdout/stderr is captured via markers anyway —
# a sandboxed tool has no business writing the server's log file.
_SANDBOXED_TOOL_EXECUTION = os.environ.get("LETTA_SANDBOXED_TOOL_EXECUTION", "").lower() in ("1", "true", "yes")


# Determine which formatter to use based on configuration
def _get_console_formatter() -> str:
    """Determine the appropriate console formatter based on settings."""
    if log_settings.json_logging:
        return "json"
    elif telemetry_settings.enable_datadog:
        return "datadog"
    else:
        return "no_datetime"


def _get_file_formatter() -> str:
    """Determine the appropriate file formatter based on settings."""
    if log_settings.json_logging:
        return "json"
    elif telemetry_settings.enable_datadog:
        return "datadog"
    else:
        return "standard"


# Logging configuration with optional Datadog integration and JSON support
DEVELOPMENT_LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,  # Allow capturing from all loggers
    "formatters": {
        "standard": {"format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"},
        "no_datetime": {"format": "%(name)s - %(levelname)s - %(message)s"},
        "datadog": {
            # Datadog-compatible format with key=value pairs for better parsing
            # ddtrace's log injection will add dd.trace_id, dd.span_id automatically when logging is patched
            "format": "%(asctime)s - %(name)s - %(levelname)s - [dd.env=%(dd_env)s dd.service=%(dd_service)s] - %(message)s"
        },
        "json": {
            # JSON formatter for structured logging with full Datadog integration
            "()": JSONFormatter,
        },
    },
    "filters": {
        "datadog_env": {
            "()": DatadogEnvFilter,
        },
        "log_context": {
            "()": LogContextFilter,
        },
        # the ONE exception rule: every handler writes the type and the
        # frames, and never the exception's line with its message
        "the_exception": {
            "()": _TheExceptionFilter,
        },
    },
    "handlers": {
        "console": {
            "level": selected_log_level,
            "class": "logging.StreamHandler",
            "stream": stdout,
            "formatter": _get_console_formatter(),
            "filters": (["datadog_env"] if telemetry_settings.enable_datadog and not log_settings.json_logging else []) + ["log_context", "the_exception"],
        },
    },
    "root": {  # Root logger handles all logs
        "level": logging.DEBUG if settings.debug else logging.INFO,
        "handlers": ["console"] + ([] if _SANDBOXED_TOOL_EXECUTION else ["file"]),
    },
    "loggers": {
        "Letta": {
            "level": logging.DEBUG if settings.debug else logging.INFO,
            "propagate": True,  # Let logs bubble up to root
        },
        # uvicorn's own lines: the startup banner and the error
        # lines are wanted, so the level is INFO - and they go through
        # the ONE handler, which carries the exception rule, so an
        # ASGI exception is written as its type and its frames and
        # never as its message.
        #
        # The level was CRITICAL, which muted every uvicorn line:
        # the startup banner was gone (and with it the image
        # witnesses' "the server started" check), and an ASGI
        # exception was logged as nothing at all.
        #
        # The handler is on the uvicorn logger ONCE, and the two
        # children do NOT propagate: with the handler on all three and
        # every one propagating, a uvicorn line was written THREE
        # times - once by uvicorn.error, once by uvicorn, and once by
        # the root logger on the way up.
        "uvicorn": {
            "level": "INFO",
            "handlers": ["console"],
            "propagate": False,
        },
        "uvicorn.error": {
            "level": "INFO",
            "handlers": [],
            "propagate": True,
        },
        "uvicorn.access": {
            "level": "INFO",
            "handlers": [],
            "propagate": True,
        },
        # one line for each request, with the whole address: some servers
        # take a token there
        "httpx": {"level": "WARNING", "propagate": True},
        "httpx2": {"level": "WARNING", "propagate": True},
        # Reduce noise from ddtrace internal logging
        "ddtrace": {
            "level": "WARNING",
            "propagate": True,
        },
    },
}

# File handler: server processes only. Sandboxed tool-execution children
# (LETTA_SANDBOXED_TOOL_EXECUTION=1) get console-only logging — opening the
# logfile under Landlock raises PermissionError at import time (see the
# comment above _SANDBOXED_TOOL_EXECUTION), and tool stdout/stderr is
# captured via markers anyway.
if not _SANDBOXED_TOOL_EXECUTION:
    DEVELOPMENT_LOGGING["handlers"]["file"] = {
        "level": "DEBUG",
        "class": "logging.handlers.RotatingFileHandler",
        "filename": _setup_logfile(),
        "maxBytes": 1024**2 * 10,  # 10 MB per file
        "backupCount": 3,  # Keep 3 backup files
        "formatter": _get_file_formatter(),
        "filters": (["datadog_env"] if telemetry_settings.enable_datadog and not log_settings.json_logging else []) + ["log_context", "the_exception"],
    }

# Configure logging once at module initialization to avoid performance overhead
dictConfig(DEVELOPMENT_LOGGING)


def apply_the_exception_rule_everywhere() -> None:
    """Put the ONE rule on EVERY handler, whoever installed it.

    Letta's own handlers carry the rule (the configuration says so).
    But a handler that something ELSE installed - uvicorn installs one
    on its "uvicorn" logger when it is not told otherwise - does not,
    and that handler writes the exception's message.

    So every handler on every logger gets the rule. The rule is the
    same rule: the record's exc_info is replaced with the type and the
    frames.
    """
    for logger in [logging.getLogger()] + [
        logging.getLogger(name) for name in list(logging.root.manager.loggerDict.keys())
    ]:
        for handler in list(getattr(logger, "handlers", []) or []):
            if not any(isinstance(f, _TheExceptionFilter) for f in handler.filters):
                handler.addFilter(_TheExceptionFilter())
        # a logger with no handler of its own writes through the root's
        for handler in list(getattr(logging.getLogger(), "handlers", []) or []):
            if not any(isinstance(f, _TheExceptionFilter) for f in handler.filters):
                handler.addFilter(_TheExceptionFilter())




# the loud startup warning when LOCAL (unsandboxed) execution
# is opted in — logged once at logging-setup time, not per tool run.
if os.environ.get("LETTA_ALLOW_UNSANDBOXED", "").lower() in ("1", "true", "yes") and not _SANDBOXED_TOOL_EXECUTION:
    import logging as _logging

    _logging.getLogger("Letta.security").warning(
        "LETTA_ALLOW_UNSANDBOXED=true: the LOCAL sandbox executor is opted in — "
        "tools may run WITHOUT Landlock/seccomp isolation. This is loud "
        "by design; disable the flag or use the Landlock sandbox."
    )

def get_logger(name: Optional[str] = None) -> "logging.Logger":
    """returns the project logger, scoped to a child name if provided
    Args:
        name: will define a child logger
    """
    parent_logger = logging.getLogger("Letta")
    if name:
        return parent_logger.getChild(name)
    return parent_logger
