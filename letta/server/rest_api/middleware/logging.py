"""
Unified logging middleware that enriches log context and ensures exceptions are logged.
"""

from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from letta.log import get_logger
from letta.log_context import clear_log_context, update_log_context
from letta.otel.tracing import tracer
from letta.schemas.enums import PrimitiveType
from letta.validators import PRIMITIVE_ID_PATTERNS

logger = get_logger(__name__)


class LoggingMiddleware(BaseHTTPMiddleware):
    """
    Middleware that enriches log context with request-specific attributes and logs exceptions.

    Automatically extracts and sets:
    - actor_id: From the 'user_id' header
    - org_id: From organization-related endpoints
    - Letta primitive IDs: agent_id, tool_id, block_id, etc. from URL paths

    Also catches all exceptions and logs them with structured context before re-raising.
    """

    async def dispatch(self, request: Request, call_next: Callable):
        clear_log_context()

        try:
            # The span must not carry the exception's MESSAGE: the
            # API's default status description is 'ExcType: <message>',
            # and the message may carry the model's output and the
            # tool's text. So the status is set off and the exception
            # is recorded by hand, with its type only.
            with tracer.start_as_current_span(
                "middleware.logging",
                record_exception=False,
                set_status_on_exception=False,
            ):
                # Extract and set log context
                context = {}
                with tracer.start_as_current_span(
                    "middleware.logging.context",
                    record_exception=False,
                    set_status_on_exception=False,
                ):
                    # v0.16.44: the actor and principal kind come from
                    # request.state.principal (resolved by AuthMiddleware),
                    # never from a user_id header — and never a token.
                    principal = getattr(request.state, "principal", None)
                    if principal is not None:
                        context["principal_kind"] = principal.kind
                        if principal.kind == "app":
                            context["actor_id"] = principal.app_id
                        elif principal.kind == "admin":
                            context["actor_id"] = "admin"

                    project_id = request.headers.get("x-project-id")
                    if project_id:
                        context["project_id"] = project_id

                    org_id = request.headers.get("x-organization-id")
                    if org_id:
                        context["org_id"] = org_id

                    user_agent = request.headers.get("x-agent-id")
                    if user_agent:
                        context["agent_id"] = user_agent

                    run_id_header = request.headers.get("x-run-id") or request.headers.get("run-id")
                    if run_id_header:
                        context["run_id"] = run_id_header

                    path = request.url.path
                    path_parts = [p for p in path.split("/") if p]

                    # Path
                    matched_parts = set()
                    for part in path_parts:
                        if part in matched_parts:
                            continue

                        for primitive_type in PrimitiveType:
                            prefix = primitive_type.value
                            pattern = PRIMITIVE_ID_PATTERNS.get(prefix)

                            if pattern and pattern.match(part):
                                context_key = f"{primitive_type.name.lower()}_id"

                                if primitive_type == PrimitiveType.ORGANIZATION:
                                    context_key = "org_id"
                                elif primitive_type == PrimitiveType.USER:
                                    context_key = "user_id"

                                context[context_key] = part
                                matched_parts.add(part)
                                break

                    # Query Parameters
                    for param_value in request.query_params.values():
                        if param_value in matched_parts:
                            continue

                        for primitive_type in PrimitiveType:
                            prefix = primitive_type.value
                            pattern = PRIMITIVE_ID_PATTERNS.get(prefix)

                            if pattern and pattern.match(param_value):
                                context_key = f"{primitive_type.name.lower()}_id"

                                if primitive_type == PrimitiveType.ORGANIZATION:
                                    context_key = "org_id"
                                elif primitive_type == PrimitiveType.USER:
                                    context_key = "user_id"

                                # Only set if not already set from path (path takes precedence over query params)
                                # Query params can overwrite headers, but path values take precedence
                                if context_key not in context:
                                    context[context_key] = param_value
                                    matched_parts.add(param_value)
                                break

                    if context:
                        update_log_context(**context)

                    logger.debug(
                        f"Incoming request: {request.method} {request.url.path}",
                        extra={
                            "method": request.method,
                            "url": str(request.url),
                            "path": request.url.path,
                            "query_params": dict(request.query_params),
                            "client_host": request.client.host if request.client else None,
                        },
                    )

                response = await call_next(request)
                return response

        except Exception as exc:
            import anyio

            if isinstance(exc, (anyio.BrokenResourceError, anyio.ClosedResourceError)):
                logger.info(f"Client disconnected during request: {request.method} {request.url.path}")
                raise

            # Extract request context
            request_context = {
                "method": request.method,
                "url": str(request.url),
                "path": request.url.path,
                "query_params": dict(request.query_params),
                "client_host": request.client.host if request.client else None,
                "user_agent": request.headers.get("user-agent"),
            }

            # Extract user context if available
            user_context = {}
            if hasattr(request.state, "user_id"):
                user_context["user_id"] = request.state.user_id
            if hasattr(request.state, "org_id"):
                user_context["org_id"] = request.state.org_id

            # Check for custom context attached to the exception
            custom_context = {}
            if hasattr(exc, "__letta_context__"):
                custom_context = exc.__letta_context__

            # Log with structured data
            # the exception's MESSAGE may carry the model's output or
            # the tool's text, so it is NOT logged: the type is, and
            # the traceback is left to exc_info (which carries the
            # frames, not the values).
            logger.error(
                f"Unhandled exception in request: {exc.__class__.__name__}",
                exc_info=True,
                extra={
                    "exception_type": exc.__class__.__name__,
                    "exception_module": exc.__class__.__module__,
                    "request": request_context,
                    "user": user_context,
                    "custom_context": custom_context,
                },
            )

            # Re-raise to let FastAPI's exception handlers deal with it
            raise

        finally:
            clear_log_context()
