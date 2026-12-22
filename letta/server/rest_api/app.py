import faulthandler
import importlib.util
import json
import logging
import os
import platform
import sys
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Optional

import anyio
import uvicorn

# Enable Python fault handler to get stack traces on segfaults
faulthandler.enable()

import orjson
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, ORJSONResponse
from marshmallow import ValidationError
from sqlalchemy.exc import DBAPIError, IntegrityError, OperationalError
from starlette.middleware.cors import CORSMiddleware

from letta.__init__ import __version__ as letta_version
from letta.agents.exceptions import IncompatibleAgentType
from letta.constants import ADMIN_PREFIX, API_PREFIX
from letta.errors import (
    AgentExportIdMappingError,
    AgentExportProcessingError,
    AgentFileImportError,
    AgentNotFoundForExportError,
    BedrockPermissionError,
    ConcurrentUpdateError,
    ContextWindowExceededError,
    ConversationBusyError,
    EmbeddingConfigRequiredError,
    HandleNotFoundError,
    InsufficientCreditsError,
    LettaAgentNotFoundError,
    LettaExpiredError,
    LettaImageFetchError,
    LettaInvalidArgumentError,
    LettaInvalidMCPSchemaError,
    LettaMCPConnectionError,
    LettaMCPTimeoutError,
    LettaServiceUnavailableError,
    LettaToolCreateError,
    LettaToolNameConflictError,
    LettaUnsupportedFileUploadError,
    LettaUserNotFoundError,
    LLMAuthenticationError,
    LLMBadRequestError,
    LLMError,
    LLMInsufficientCreditsError,
    LLMProviderOverloaded,
    LLMRateLimitError,
    LLMTimeoutError,
    MemoryRepoBusyError,
    NoActiveRunsToCancelError,
    PendingApprovalError,
)
from letta.helpers.json_helpers import sanitize_unicode_surrogates
from letta.helpers.pinecone_utils import get_pinecone_indices, should_use_pinecone, upsert_pinecone_indices
from letta.jobs.scheduler import start_scheduler_with_leader_election
from letta.log import apply_the_exception_rule_everywhere, get_logger
from letta.orm.errors import (
    DatabaseDeadlockError,
    DatabaseLockNotAvailableError,
    DatabaseTimeoutError,
    ForeignKeyConstraintViolationError,
    NoResultFound,
    UniqueConstraintViolationError,
)
from letta.otel.tracing import get_trace_id
from letta.schemas.letta_message import create_letta_error_message_schema, create_letta_message_union_schema
from letta.schemas.letta_message_content import (
    create_letta_assistant_message_content_union_schema,
    create_letta_message_content_union_schema,
    create_letta_tool_return_content_union_schema,
    create_letta_user_message_content_union_schema,
)
from letta.server.constants import REST_DEFAULT_PORT


class SafeORJSONResponse(ORJSONResponse):
    """ORJSONResponse that handles Python strings containing UTF-8 surrogates.

    LLM responses or user input can occasionally contain surrogate characters
    (U+D800–U+DFFF) which are valid in Python str but illegal in UTF-8.
    Standard orjson serialisation rejects them with:
        TypeError: str is not valid UTF-8: surrogates not allowed
    This subclass catches that error, strips the surrogates, and retries.
    """

    def render(self, content) -> bytes:
        try:
            return super().render(content)
        except TypeError as exc:
            if "surrogates" not in str(exc):
                raise
            sanitized = sanitize_unicode_surrogates(content)
            return orjson.dumps(
                sanitized,
                option=orjson.OPT_NON_STR_KEYS | orjson.OPT_SERIALIZE_NUMPY,
            )


from letta.server.global_exception_handler import setup_global_exception_handlers

# NOTE(charles): these are extra routes that are not part of v1 but we still need to mount to pass tests
from letta.server.rest_api.interface import StreamingServerInterface
from letta.server.rest_api.middleware import AuthMiddleware, LoggingMiddleware, RequestIdMiddleware
from letta.server.rest_api.principal import enforce_principal
from letta.server.rest_api.routers.v1 import ROUTERS as v1_routes
from letta.server.rest_api.routers.v1.organizations import router as organizations_router
from letta.server.rest_api.routers.v1.users import router as users_router  # TODO: decide on admin
from letta.server.rest_api.static_files import mount_static_files
from letta.server.rest_api.utils import SENTRY_ENABLED
from letta.server.server import SyncServer
from letta.settings import settings, telemetry_settings
from letta.validators import PATH_VALIDATORS, PRIMITIVE_ID_PATTERNS

if SENTRY_ENABLED:
    import sentry_sdk

IS_WINDOWS = platform.system() == "Windows"

# NOTE(charles): @ethan I had to add this to get the global as the bottom to work
interface: type = StreamingServerInterface
server = SyncServer(default_interface_factory=lambda: interface())
logger = get_logger(__name__)


def generate_openapi_schema(app: FastAPI):
    # Update the OpenAPI schema
    if not app.openapi_schema:
        app.openapi_schema = app.openapi()

    letta_docs = app.openapi_schema.copy()
    letta_docs["paths"] = {k: v for k, v in letta_docs["paths"].items() if not k.startswith("/openai")}
    letta_docs["info"]["title"] = "Letta API"
    letta_docs["components"]["schemas"]["LettaMessageUnion"] = create_letta_message_union_schema()
    letta_docs["components"]["schemas"]["LettaMessageContentUnion"] = create_letta_message_content_union_schema()
    letta_docs["components"]["schemas"]["LettaAssistantMessageContentUnion"] = create_letta_assistant_message_content_union_schema()
    letta_docs["components"]["schemas"]["LettaToolReturnContentUnion"] = create_letta_tool_return_content_union_schema()
    letta_docs["components"]["schemas"]["LettaUserMessageContentUnion"] = create_letta_user_message_content_union_schema()
    letta_docs["components"]["schemas"]["LettaErrorMessage"] = create_letta_error_message_schema()

    # The surface's chat completion request: the handler reads the raw
    # body, so FastAPI never sees the model and never generates its
    # component - and the `$ref` the route publishes would DANGLE. The
    # component is added here, so the published schema carries the
    # request the surface expects.
    from letta.server.rest_api.routers.v1.chat_completions import ChatCompletionRequest

    # the request's schema, with its NESTED definitions HOISTED to the
    # top level: a `$ref` inside the component points at
    # `#/components/schemas/...`, so a definition that stays inside
    # the component is a ref that points at nothing.
    the_request_schema = ChatCompletionRequest.model_json_schema(ref_template="#/components/schemas/{model}")
    the_nested = the_request_schema.pop("$defs", {})
    the_components = letta_docs["components"]["schemas"]
    for a_name, a_schema in the_nested.items():
        the_components.setdefault(a_name, a_schema)
    the_components["ChatCompletionRequest"] = the_request_schema

    # Update the app's schema with our modified version
    app.openapi_schema = letta_docs

    for name, docs in [
        (
            "letta",
            letta_docs,
        ),
    ]:
        if settings.cors_origins:
            docs["servers"] = [{"url": host} for host in settings.cors_origins]
        try:
            Path(f"openapi_{name}.json").write_text(json.dumps(docs, indent=2))
        except OSError:
            pass  # Read-only filesystem — skip schema file write


# v0.16.38: password resolution lives in server_credentials so the
# scrub/validate layer can compare against it. Registered module-level here.
from letta.security.server_credentials import check_encryption_at_startup, resolve_server_password

random_password = resolve_server_password()


@asynccontextmanager
async def lifespan(app_: FastAPI):
    """
    FastAPI lifespan context manager with setup before the app starts pre-yield and on shutdown after the yield.
    """
    worker_id = os.getpid()
    from letta.monitoring.readiness_state import initialize_readiness_state, set_readiness_state

    initialize_readiness_state(reason="warming", source="lifespan_startup")

    # an operator disabling a run-limit default explicitly (0) is
    # a deliberate act — warn once at startup so it is never silent
    from letta.settings import settings as _settings

    if _settings.default_token_budget_run <= 0:
        logging.getLogger(__name__).warning("default_token_budget_run=0: the per-run token budget is DISABLED")
    if _settings.run_wall_clock_seconds <= 0:
        logging.getLogger(__name__).warning("run_wall_clock_seconds=0: the run wall clock is DISABLED")
    if not _settings.content_validation_default:
        logging.getLogger(__name__).warning("content_validation_default=false: content/tool validation is DISABLED deployment-wide")
    if _settings.arg_validation_mode != "audit":
        logging.getLogger(__name__).warning(f"arg_validation_mode={_settings.arg_validation_mode}: flagged tool calls are REFUSED, not just recorded")

    # v0.16.44: connecting with the known compose default DB
    # password is a visible warning — the value is never logged
    from letta.security.server_credentials import db_password_is_legacy_default

    if db_password_is_legacy_default():
        logging.getLogger(__name__).warning(
            "database password is the known compose default; rotate it (README: Keys and passwords) — the value is never logged"
        )

    #  migration aid: the trusted app user_id header is restored for
    # unconfigured apps only — warned once at startup
    if settings.app_allow_user_header:
        logging.getLogger(__name__).warning(
            "LETTA_ALLOW_APP_USER_HEADER is on: the trusted app user_id header is restored for apps without identity config — migrate to verified identity; it never applies to apps with identity config"
        )

    # the env var no longer grants network: warn the operator once
    if os.environ.get("LETTA_LANDLOCK_ALLOW_TCP_CONNECT", "").strip():
        logging.getLogger(__name__).warning(
            "LETTA_LANDLOCK_ALLOW_TCP_CONNECT no longer grants network: sandbox network egress comes only from a per-tool network grant"
        )

    # v0.16.44: the number of network grants on the books at startup —
    # counts only, never tool ids
    try:
        from letta.orm.app_security_managers import ToolNetworkGrantManager

        _grants = await ToolNetworkGrantManager().list()
        logging.getLogger(__name__).info(f"tool_network_grants={len(_grants)}")
    except Exception as _e:
        logging.getLogger(__name__).warning(f"tool_network_grants=unavailable ({type(_e).__name__})")

    # Initialize event loop watchdog
    try:
        import asyncio

        from letta.monitoring.event_loop_watchdog import start_watchdog

        loop = asyncio.get_running_loop()
        start_watchdog(loop, check_interval=5.0, timeout_threshold=15.0)
        logger.info(f"[Worker {worker_id}] Event loop watchdog started")
    except Exception as e:
        logger.warning(f"[Worker {worker_id}] Failed to start watchdog: {type(e).__name__}")

    # Pre-download NLTK data to avoid blocking during requests (fallback if Docker build failed)
    try:
        import asyncio

        import nltk

        logger.info(f"[Worker {worker_id}] Checking NLTK data availability...")
        await asyncio.to_thread(nltk.download, "punkt_tab", quiet=True)
        logger.info(f"[Worker {worker_id}] NLTK data ready")
    except Exception as e:
        logger.warning(f"[Worker {worker_id}] Failed to download NLTK data: {type(e).__name__}")

    # Log effective database timeout settings for debugging
    try:
        from sqlalchemy import text

        from letta.otel.db_pool_monitoring import setup_pool_monitoring
        from letta.server.db import db_registry, engine as db_engine

        if settings.enable_db_pool_monitoring:
            setup_pool_monitoring(db_engine.sync_engine, engine_name="core")
            logger.info(f"[Worker {worker_id}] DB pool monitoring initialized")

        async with db_registry.async_session() as session:
            result = await session.execute(text("SHOW statement_timeout"))
            statement_timeout = result.scalar()
            logger.warning(f"[Worker {worker_id}] PostgreSQL statement_timeout: {statement_timeout}")
    except Exception as e:
        logger.warning(f"[Worker {worker_id}] Failed to query statement_timeout: {type(e).__name__}")

    if should_use_pinecone():
        if settings.upsert_pinecone_indices:
            logger.info(f"[Worker {worker_id}] Upserting pinecone indices: {get_pinecone_indices()}")
            await upsert_pinecone_indices()
            logger.info(f"[Worker {worker_id}] Upserted pinecone indices")
        else:
            logger.info(f"[Worker {worker_id}] Enabled pinecone")
    else:
        logger.info(f"[Worker {worker_id}] Disabled pinecone")

    logger.info(f"[Worker {worker_id}] Starting scheduler with leader election")
    # v0.16.44: read-only key check, before the server becomes ready — with
    # the check row present it must decrypt with the resolved key (a
    # mismatch refuses to serve with the preflight exit-2 message); without
    # it, one WARNING. Never writes (the check row is written only by
    # `letta deployment preflight`).
    from letta.cli.deployment_cli import verify_key_check_async

    await verify_key_check_async()
    global server
    await server.init_async(init_with_default_org_and_user=not settings.no_default_actor)

    # Set server instance for git HTTP endpoints
    try:
        from letta.server.rest_api.routers.v1.git_http import set_server_instance

        set_server_instance(server)
        logger.info(f"[Worker {worker_id}] Git HTTP server instance set")
    except Exception as e:
        logger.warning(f"[Worker {worker_id}] Failed to set git HTTP server instance: {type(e).__name__}")

    try:
        await start_scheduler_with_leader_election(server)
        logger.info(f"[Worker {worker_id}] Scheduler initialization completed")
    except Exception as e:
        logger.error(f"[Worker {worker_id}] Scheduler initialization failed: {type(e).__name__}", exc_info=True)

    # The provider-trace retention has its OWN schedule and its OWN
    # leader lock, independent of the batch-polling scheduler (which
    # returns immediately unless batch polling is enabled — a default
    # deployment would never run a job housed there). The first purge is
    # SCHEDULED, not awaited: startup does not wait for it, and a
    # transient lock error never fails startup.
    try:
        from letta.jobs.provider_trace_retention import start_retention_scheduler

        await start_retention_scheduler(server)
        logger.info(f"[Worker {worker_id}] Provider trace retention initialized")
    except Exception as e:
        logger.error(f"[Worker {worker_id}] Provider trace retention initialization failed: {type(e).__name__}", exc_info=True)

    # provider trace capture is OFF by default. Say so, loudly,
    # when it is ON: the raw provider request and response are recorded.
    if settings.track_provider_trace:
        logger.warning(
            "[Worker %s] Provider trace capture is ON: the raw provider request and response are recorded for every step.",
            worker_id,
        )

    # Initialize EcoLogits for emissions tracking (optional dependency)
    try:
        from letta.emissions.ecologits_bridge import init_ecologits
        from letta.settings import emissions_settings

        if emissions_settings.track_emissions and init_ecologits(zone=emissions_settings.ecologits_default_zone):
            logger.info(f"[Worker {worker_id}] EcoLogits initialized (zone={emissions_settings.ecologits_default_zone})")
        else:
            logger.info(f"[Worker {worker_id}] EcoLogits not available, falling back to size-class estimator")
    except Exception as e:
        logger.warning(f"[Worker {worker_id}] EcoLogits initialization failed: {type(e).__name__}")

    # v0.16.40: report-only count of unmarked secret rows (legacy
    # plaintext / pre-.40 ciphertext), gated on a configured key. Runs HERE —
    # the DB is migrated and ready; the app-module init was too early (the
    # count silently failed during migrations).
    try:
        from letta.cli.secrets_cli import report_unmarked_secret_rows

        report_unmarked_secret_rows()
    except Exception as e:
        logger.warning(f"[Worker {worker_id}] unmarked-secret-row report failed: {type(e).__name__}")

    # v0.16.42: report-only count of stored configs whose endpoint isn't server-configured
    # (they are refused by the key binding until repaired). Logs ids, never endpoints.
    try:
        from letta.services.endpoint_report import report_unconfigured_endpoints

        await report_unconfigured_endpoints()
    except Exception as e:
        logger.warning(f"[Worker {worker_id}] endpoint report failed: {type(e).__name__}")

    # v0.16.43: background scan of stored tool-facing values that carry a
    # server secret (sandbox env vars, agents' tool_exec_environment_variables /
    # "secrets"). Scheduled as a task — never awaited — so it cannot delay
    # startup; the scan itself is time-budgeted and swallows its own errors.
    # Placed next to the endpoint report (NOT inside the statement_timeout block,
    # which is Postgres-only and raises on SQLite). lifespan runs once per
    # worker, so each worker scans and warns; acceptable, the budget bounds it.
    _stored_secret_scan_task = None
    try:
        import asyncio

        from letta.security.server_credentials import scan_stored_values_for_secrets

        _stored_secret_scan_task = asyncio.create_task(
            scan_stored_values_for_secrets(), name="stored-secret-scan"
        )
    except Exception as e:
        logger.warning(f"[Worker {worker_id}] stored-secret scan could not be scheduled: {type(e).__name__}")

    set_readiness_state(reason="ready", source="lifespan_startup_complete")
    logger.info(f"[Worker {worker_id}] Lifespan startup completed")
    yield

    # cancel the scan task on shutdown (strong reference held above).
    if _stored_secret_scan_task is not None and not _stored_secret_scan_task.done():
        _stored_secret_scan_task.cancel()

    # Cleanup on shutdown
    set_readiness_state(reason="draining", source="lifespan_shutdown")
    logger.info(f"[Worker {worker_id}] Starting lifespan shutdown")

    # Stop watchdog thread (important for clean test/worker shutdown)
    try:
        from letta.monitoring.event_loop_watchdog import stop_watchdog

        stop_watchdog()
        logger.info(f"[Worker {worker_id}] Event loop watchdog stopped")
    except Exception as e:
        logger.warning(f"[Worker {worker_id}] Failed to stop watchdog: {type(e).__name__}")

    try:
        from letta.jobs.scheduler import shutdown_scheduler_and_release_lock

        await shutdown_scheduler_and_release_lock()
        logger.info(f"[Worker {worker_id}] Scheduler shutdown completed")
    except Exception as e:
        logger.error(f"[Worker {worker_id}] Scheduler shutdown failed: {type(e).__name__}", exc_info=True)

    # Cleanup SQLAlchemy instrumentation
    if not settings.disable_tracing and settings.sqlalchemy_tracing:
        try:
            from letta.otel.sqlalchemy_instrumentation_integration import teardown_letta_db_instrumentation

            teardown_letta_db_instrumentation()
            logger.info(f"[Worker {worker_id}] SQLAlchemy instrumentation shutdown completed")
        except Exception as e:
            logger.warning(f"[Worker {worker_id}] SQLAlchemy instrumentation shutdown failed: {type(e).__name__}")

    logger.info(f"[Worker {worker_id}] Lifespan shutdown completed")


def _disable_the_datadog_llm_capture() -> None:
    """Turn the Datadog LLM capture OFF, before ddtrace is imported.

    ddtrace reads these switches when it is IMPORTED, so an
    assignment after the import is too late. The assignment is by
    ASSIGNMENT and not by setdefault: an operator's own
    DD_LLMOBS_ENABLED=true must not turn the capture back on.

    The two integrations that can sample the model's prompt and
    completion are switched off in the patch_all call too, so nothing
    depends on the version's default.
    """
    os.environ["DD_LLMOBS_ENABLED"] = "false"
    os.environ["DD_TRACE_OPENAI_ENABLED"] = "false"
    os.environ["DD_TRACE_ANTHROPIC_ENABLED"] = "false"


# The switches are set at import time: ddtrace reads them when IT is
# imported, and anything that imports ddtrace first would see the
# operator's own values.
_disable_the_datadog_llm_capture()


# The surface's error shape: the status map the design fixes, and the
# FIXED message for each one. The exception's own text never reaches
# the client - it quotes the client's values and the provider's
# messages.
_THE_SURFACE_ERRORS = {
    400: ("invalid_request", "the request could not be processed"),
    401: ("unauthorized", "the request is not authenticated"),
    402: ("insufficient_credits", "the request ran out of credits"),
    403: ("forbidden", "the request is not allowed"),
    404: ("not_found", "the resource was not found"),
    409: ("conflict", "the request conflicts with the current state"),
    422: ("unprocessable", "the request could not be processed"),
    429: ("rate_limited", "the request was rate limited"),
    499: ("client_closed_request", "the client closed the request"),
    503: ("service_unavailable", "the service is unavailable"),
}


async def _the_tree_s_own_handler(request: Request, exc: Exception):
    """The tree's own error handler, for the routes that are not the
    surface's.

    The surface's handler is registered app-wide, so a route that is
    not the surface's needs the tree's own answer: the generic 500,
    with a FIXED message. The exception's text goes to the log and to
    Sentry, and not to the client.
    """
    logger.error(f"{type(exc).__name__}", exc_info=exc)

    if SENTRY_ENABLED:
        sentry_sdk.capture_exception(exc)

    return JSONResponse(
        status_code=500,
        content={"detail": "An unknown error occurred"},
    )


def _the_surface_template(request: Request) -> Optional[str]:
    """The path template for a request, for the surface's check.

    The scope's route is used when it is there - it is the template
    the route was registered with. Otherwise the request's path is
    normalised: the /latest mirror is the /v1 path, and the
    application's prefix is stripped.
    """
    the_route = request.scope.get("route")
    if the_route is not None and getattr(the_route, "path_template", None):
        return the_route.path_template

    # the request's path IS the template's shape: the routes are
    # mounted under /v1 (or /latest), and the check takes the whole
    # path. A path parameter is not a template, but the surface's
    # routes have no path parameters of their own.
    the_path = request.url.path
    if not the_path:
        return None
    # the /latest mirror is the /v1 path
    if the_path.startswith("/latest/"):
        the_path = "/v1/" + the_path[len("/latest/") :]
    return the_path


def _the_surface_status(exc: Exception) -> int:
    """The status for an exception on the surface.

    The map is the design's: 400, 401, 402, 403, 404, 409, 422, 429,
    499 and 503. An exception with no status of its own is a 503 - the
    service could not do it - and never a 500 carrying the message.
    """
    the_code = getattr(exc, "status_code", None)
    if isinstance(the_code, int) and the_code in _THE_SURFACE_ERRORS:
        return the_code

    from letta.errors import (
        ConversationBusyError,
        InsufficientCreditsError,
        LettaInvalidArgumentError,
        LLMInsufficientCreditsError,
        MemoryRepoBusyError,
        PendingApprovalError,
    )
    from letta.services.in_process_lock import InProcessLockBusy

    if isinstance(exc, (ConversationBusyError, MemoryRepoBusyError, PendingApprovalError, InProcessLockBusy)):
        return 409
    if isinstance(exc, (InsufficientCreditsError, LLMInsufficientCreditsError)):
        return 402
    if isinstance(exc, LettaInvalidArgumentError):
        return 400
    return 503


def _the_surface_error(exc: Exception, the_status: int) -> tuple[str, str]:
    """The type and the FIXED message for an exception.

    The message is FIXED by the status: the exception's own text
    quotes the client's values and the provider's messages, and it
    never reaches the client.
    """
    return _THE_SURFACE_ERRORS.get(the_status, ("error", "the request could not be processed"))


def create_application() -> "FastAPI":
    """the application start routine"""
    # global server
    # server = SyncServer(default_interface_factory=lambda: interface())
    print(f"\n[[ Letta server // v{letta_version} ]]")

    if SENTRY_ENABLED:
        sentry_sdk.init(
            dsn=os.getenv("SENTRY_DSN"),
            environment=os.getenv("LETTA_ENVIRONMENT", "undefined"),
            traces_sample_rate=1.0,
            _experiments={
                "continuous_profiling_auto_start": True,
            },
        )

    if telemetry_settings.enable_datadog:
        try:
            dd_env = settings.environment or "development"
            print(f"▶ Initializing Datadog tracing (env={dd_env})")

            # Configure environment variables before importing ddtrace (must be set in environment before importing ddtrace)
            os.environ.setdefault("DD_ENV", dd_env)
            os.environ.setdefault("DD_SERVICE", telemetry_settings.datadog_service_name)
            os.environ.setdefault("DD_VERSION", letta_version)
            os.environ.setdefault("DD_AGENT_HOST", telemetry_settings.datadog_agent_host)
            os.environ.setdefault("DD_TRACE_AGENT_PORT", str(telemetry_settings.datadog_agent_port))
            os.environ.setdefault("DD_PROFILING_ENABLED", str(telemetry_settings.datadog_profiling_enabled).lower())
            os.environ.setdefault("DD_PROFILING_MEMORY_ENABLED", str(telemetry_settings.datadog_profiling_memory_enabled).lower())
            os.environ.setdefault("DD_PROFILING_HEAP_ENABLED", str(telemetry_settings.datadog_profiling_heap_enabled).lower())

            # Note: DD_LOGS_INJECTION, DD_APPSEC_ENABLED, DD_IAST_ENABLED, DD_APPSEC_SCA_ENABLED
            # are set via deployment configs and automatically picked up by ddtrace

            # Initialize Datadog tracer for APM (distributed tracing)
            #
            # ddtrace reads its switches when it is IMPORTED, so the
            # switches are set BEFORE the import below - by assignment,
            # so an operator's own value does not win.
            _disable_the_datadog_llm_capture()

            import ddtrace

            # The two LLM integrations are turned OFF explicitly:
            # they are the ones that can sample the model's prompt and
            # completion, and their defaults differ between ddtrace
            # versions. Switching them off here does not depend on
            # which version is installed, so no prompt leaves through
            # them whatever the version's default is.
            #
            # The LLMObs LLM capture is OFF in this release. It
            # recorded the model's prompt and completion on the OpenAI
            # integration, and it was enabled by an ENVIRONMENT VARIABLE
            # (DD_LLMOBS_ENABLED) — so it sat outside every Letta
            # setting, and DD_LLMOBS_ENABLED=false turned it ON (only a
            # non-empty string was checked). The LLM capture is now off
            # with no setting to turn it on; the APM tracer above stays.
            # The Datadog provider detection patch goes with it (it
            # only existed for the LLM capture).
            try:
                ddtrace.settings._llmobs_enabled = False
            except Exception:
                # the attribute is not there in this version: the
                # environment variable above is the switch
                pass

            # The integrations that can carry the model's prompt or
            # completion are switched off: openai and anthropic (the
            # LLM capture), and google_genai, botocore, langchain,
            # mistralai, langgraph and mcp - they wrap the model
            # clients and the agent frameworks too, and an operator
            # who has not turned the capture on must not get the
            # prompt in a span through a different library.
            ddtrace.patch_all(  # Auto-instrument FastAPI, HTTP, DB, etc.
                openai=False,
                anthropic=False,
                google_genai=False,
                botocore=False,
                langchain=False,
                mistralai=False,
                langgraph=False,
                mcp=False,
            )

            logger.info(
                f"Datadog tracer initialized: env={dd_env}, "
                f"service={telemetry_settings.datadog_service_name}, "
                f"agent={telemetry_settings.datadog_agent_host}:{telemetry_settings.datadog_agent_port}"
            )

            if telemetry_settings.datadog_profiling_enabled:
                from ddtrace.profiling import Profiler

                # Initialize and start profiler
                profiler = Profiler(
                    env=dd_env,
                    service=telemetry_settings.datadog_service_name,
                    version=letta_version,
                )
                profiler.start()

                # Log Git metadata for source code integration
                git_info = ""
                if telemetry_settings.datadog_git_commit_sha:
                    git_info = f", commit={telemetry_settings.datadog_git_commit_sha[:8]}"
                if telemetry_settings.datadog_git_repository_url:
                    git_info += f", repo={telemetry_settings.datadog_git_repository_url}"

                logger.info(
                    f"Datadog profiling enabled: env={dd_env}, "
                    f"service={telemetry_settings.datadog_service_name}, "
                    f"agent={telemetry_settings.datadog_agent_host}:{telemetry_settings.datadog_agent_port}{git_info}"
                )
        except Exception as e:
            logger.error(f"Failed to initialize Datadog tracing/profiling: {type(e).__name__}", exc_info=True)
            if SENTRY_ENABLED:
                sentry_sdk.capture_exception(e)
            # Don't fail application startup if Datadog initialization fails

    debug_mode = "--debug" in sys.argv
    app = FastAPI(
        # FastAPI 0.137+ ships native OpenTelemetry, on by default: turn
        # it OFF, always — letta's own instrumentation (letta.otel) is the
        # only exporter. An explicit auto_configure=False also overrides
        # the FASTAPI_OTEL_AUTO_CONFIGURE environment variable, so an
        # operator's OTLP env cannot silently enable it.
        telemetry={
            "tracing": False,
            "metrics": False,
            "logs": False,
            "operation_spans": False,
            "auto_configure": False,
        },
        swagger_ui_parameters={"docExpansion": "none"},
        # openapi_tags=TAGS_METADATA,
        title="Letta",
        summary="Create LLM agents with long-term memory and custom tools 📚🦙",
        version=letta_version,
        debug=debug_mode,  # if True, the stack trace will be printed in the response
        lifespan=lifespan,
        default_response_class=SafeORJSONResponse,  # Use orjson for 10x faster JSON serialization, with surrogate safety
        # v0.16.44: app-level, middleware-independent guard — a
        # request that reaches a route without request.state.principal is
        # 401, so a middleware-order change fails closed
        dependencies=[Depends(enforce_principal)],
    )

    # === Global Exception Handlers ===
    # Set up handlers for exceptions outside of request context (background tasks, threads, etc.)
    setup_global_exception_handlers()

    # === Exception Handlers ===
    # TODO (cliandy): move to separate file

    @app.exception_handler(anyio.BrokenResourceError)
    @app.exception_handler(anyio.ClosedResourceError)
    async def client_disconnect_handler(request: Request, exc: Exception):
        logger.info(f"Client disconnected: {request.method} {request.url.path}")
        return JSONResponse(status_code=499, content={"detail": "Client disconnected"})

    @app.exception_handler(Exception)
    async def generic_error_handler(request: Request, exc: Exception):
        # Log with structured context
        request_context = {
            "method": request.method,
            "url": str(request.url),
            "path": request.url.path,
        }

        # Extract user context if available
        user_context = {}
        if hasattr(request.state, "user_id"):
            user_context["user_id"] = request.state.user_id
        if hasattr(request.state, "org_id"):
            user_context["org_id"] = request.state.org_id

        # the exception's MESSAGE may carry the model's output and the
        # tool's text, so it is not logged: the type is
        logger.error(
            f"Unhandled error: {exc.__class__.__name__}",
            extra={
                "exception_type": exc.__class__.__name__,
                "exception_module": exc.__class__.__module__,
                "request": request_context,
                "user": user_context,
            },
            exc_info=True,
        )

        if SENTRY_ENABLED:
            sentry_sdk.capture_exception(exc)

        return JSONResponse(
            status_code=500,
            content={
                "detail": "An unknown error occurred",
                # Only include error details in debug/development mode
                # "debug_info": str(exc) if settings.debug else None
            },
        )

    # Reasoning for this handler is the default path validation logic returns a pretty gnarly error message
    # because of the uuid4 pattern. This handler rewrites the error message to be more user-friendly and less intimidating.
    @app.exception_handler(RequestValidationError)
    async def _the_surface_error_handler(request: Request, exc: Exception):
        """The surface's ONE error shape, keyed on the route template.

        The surface's routes answer with a FIXED message and the
        error's type - never the exception's own text, which quotes the
        client's values and the provider's messages. The shape is the
        same on every route, so a client parses one thing.

        The status map is the one the design fixes: 401, 403, 404, 409,
        422, 429, 499 and 503.
        """
        from letta.server.rest_api.route_scopes import is_openai_surface_route

        # the request's PATH, not the route template: by the time an
        # exception handler runs, the scope may not carry the route,
        # and the path is what the client asked for.
        if not is_openai_surface_route(_the_surface_template(request)):
            # NOT a surface route: the tree's own handler must run.
            # The handler is registered app-wide, so this check is what
            # keeps the tree's routes unchanged - and the tree's
            # handler is called directly, because re-raising from
            # inside a handler turns the exception into a 500 with no
            # body.
            return await _the_tree_s_own_handler(request, exc)

        the_status = _the_surface_status(exc)
        the_type, the_message = _the_surface_error(exc, the_status)

        # the log carries the TYPE, not the message
        logger.error(f"{type(exc).__name__}", exc_info=exc)

        the_headers = {}
        if the_status in (409, 402):
            # a retry would fail the same way
            the_headers["x-should-retry"] = "false"

        return JSONResponse(
            status_code=the_status,
            content={"error": {"type": the_type, "message": the_message}},
            headers=the_headers,
        )

    async def custom_request_validation_handler(request: Request, exc: RequestValidationError):
        """Generalize path `_id` validation messages and include example IDs.

        - Rewrites string pattern/length mismatches to "primitive-{uuid4}"
        - Preserves stringified `detail` and includes `trace_id`
        - Adds top-level `examples` from `PATH_VALIDATORS` for offending params
        """
        errors = exc.errors()
        examples_set: set[str] = set()
        content = {"trace_id": get_trace_id() or ""}
        for err in errors:
            fastapi_error_loc = err.get("loc", [])
            # only rewrite path param validation errors (should expand in future)
            if len(fastapi_error_loc) != 2 or fastapi_error_loc[0] != "path":
                continue

            # re-write the error message
            parameter_name = fastapi_error_loc[1]
            err_type = err.get("type")
            if (
                err_type in {"string_pattern_mismatch", "string_too_short", "string_too_long"}
                and isinstance(parameter_name, str)
                and parameter_name.endswith("_id")
            ):
                primitive = parameter_name[:-3]
                validator = PATH_VALIDATORS.get(primitive)
                if validator:
                    # simplify default error message
                    err["msg"] = f"String should match pattern '{primitive}-{{uuid4}}'"

                    # rewrite as string_pattern_mismatch even if the input length is too short or too long (more intuitive for user)
                    if err_type in {"string_too_short", "string_too_long"}:
                        # FYI: the pattern is the same as the pattern inthe validator object but for some reason the validator object
                        # doesn't let you access it directly (unless you call into pydantic layer)
                        err["ctx"] = {"pattern": PRIMITIVE_ID_PATTERNS[primitive].pattern}
                    err["type"] = "string_pattern_mismatch"

                    # collect examples for top-level examples field (prevents duplicates and allows for multiple examples for multiple primitives)
                    # e.g. if there are 2 malformed agent ids, the examples field will contain 2 examples for the agent primitive
                    # e.g. if there is a malformed agent id and malformed folder id, the examples field will contain both examples, for both the agent and folder primitives
                    try:
                        exs = getattr(validator, "examples", None)
                        if exs:
                            for ex in exs:
                                examples_set.add(ex)
                        else:
                            examples_set.add(f"{primitive}-123e4567-e89b-42d3-8456-426614174000")
                    except Exception:
                        examples_set.add(f"{primitive}-123e4567-e89b-42d3-8456-426614174000")

        # Preserve current API contract: stringified list of errors
        content["detail"] = repr(errors)
        if examples_set:
            content["examples"] = sorted(examples_set)
        return JSONResponse(status_code=422, content=content)

    async def error_handler_with_code(request: Request, exc: Exception, code: int, detail: str | None = None):
        logger.error(f"{type(exc).__name__}", exc_info=exc)

        if not detail:
            detail = str(exc)
        return JSONResponse(
            status_code=code,
            content={"detail": detail},
        )

    _error_handler_400 = partial(error_handler_with_code, code=400)
    _error_handler_404 = partial(error_handler_with_code, code=404)
    _error_handler_404_agent = partial(_error_handler_404, detail="Agent not found")
    _error_handler_404_user = partial(_error_handler_404, detail="User not found")
    _error_handler_408 = partial(error_handler_with_code, code=408)
    _error_handler_409 = partial(error_handler_with_code, code=409)
    _error_handler_410 = partial(error_handler_with_code, code=410)
    _error_handler_415 = partial(error_handler_with_code, code=415)
    _error_handler_422 = partial(error_handler_with_code, code=422)
    _error_handler_500 = partial(error_handler_with_code, code=500)
    _error_handler_503 = partial(error_handler_with_code, code=503)

    # 400 Bad Request errors
    app.add_exception_handler(LettaInvalidArgumentError, _error_handler_400)
    app.add_exception_handler(LettaToolCreateError, _error_handler_400)
    app.add_exception_handler(LettaToolNameConflictError, _error_handler_400)
    app.add_exception_handler(AgentFileImportError, _error_handler_400)
    app.add_exception_handler(EmbeddingConfigRequiredError, _error_handler_400)
    app.add_exception_handler(LettaImageFetchError, _error_handler_400)
    app.add_exception_handler(ContextWindowExceededError, _error_handler_400)
    app.add_exception_handler(ValueError, _error_handler_400)

    # 404 Not Found errors
    app.add_exception_handler(NoResultFound, _error_handler_404)
    app.add_exception_handler(LettaAgentNotFoundError, _error_handler_404_agent)
    app.add_exception_handler(LettaUserNotFoundError, _error_handler_404_user)
    app.add_exception_handler(AgentNotFoundForExportError, _error_handler_404)
    app.add_exception_handler(HandleNotFoundError, _error_handler_404)

    # 410 Expired errors
    app.add_exception_handler(LettaExpiredError, _error_handler_410)

    # 408 Timeout errors
    app.add_exception_handler(LettaMCPTimeoutError, _error_handler_408)
    app.add_exception_handler(LettaInvalidMCPSchemaError, _error_handler_400)

    # 409 Conflict errors
    app.add_exception_handler(ForeignKeyConstraintViolationError, _error_handler_409)
    app.add_exception_handler(UniqueConstraintViolationError, _error_handler_409)
    app.add_exception_handler(IntegrityError, _error_handler_409)
    app.add_exception_handler(ConcurrentUpdateError, _error_handler_409)

    async def _conversation_busy_handler(request: Request, exc: ConversationBusyError):
        logger.error(f"{type(exc).__name__}", exc_info=exc)
        # the client must NOT retry: the conversation is busy with
        # another turn, and a retry would repeat the side effect
        the_headers = {"x-should-retry": "false"}

        from letta.server.rest_api.route_scopes import is_openai_surface_route

        if is_openai_surface_route(_the_surface_template(request)):
            # the surface's shape: a FIXED message and the error's type
            return JSONResponse(
                status_code=409,
                content={"error": {"type": "conflict", "message": "the conversation is busy"}},
                headers=the_headers,
            )

        content = {"detail": str(exc)}
        if exc.run_id:
            content["run_id"] = exc.run_id
        return JSONResponse(
            status_code=409,
            content=content,
            headers=the_headers,
        )

    async def _pending_approval_handler(request: Request, exc: PendingApprovalError):
        """A pending approval is a 409 that NAMES the run, and the
        client must not retry: the run is waiting for a human."""
        logger.error(f"{type(exc).__name__}", exc_info=exc)
        the_content = {"detail": "the run is waiting for an approval"}
        the_pending_id = getattr(exc, "pending_request_id", None)
        if the_pending_id:
            the_content["pending_request_id"] = the_pending_id
        return JSONResponse(
            status_code=409,
            content=the_content,
            headers={"x-should-retry": "false"},
        )

    app.add_exception_handler(ConversationBusyError, _conversation_busy_handler)
    app.add_exception_handler(MemoryRepoBusyError, _error_handler_409)
    app.add_exception_handler(PendingApprovalError, _pending_approval_handler)
    app.add_exception_handler(NoActiveRunsToCancelError, _error_handler_409)

    # 415 Unsupported Media Type errors
    app.add_exception_handler(LettaUnsupportedFileUploadError, _error_handler_415)

    # 422 Validation errors
    app.add_exception_handler(ValidationError, _error_handler_422)

    # 500 Internal Server errors
    app.add_exception_handler(AgentExportIdMappingError, _error_handler_500)
    app.add_exception_handler(AgentExportProcessingError, _error_handler_500)

    # 503 Service Unavailable errors
    app.add_exception_handler(OperationalError, _error_handler_503)
    app.add_exception_handler(LettaServiceUnavailableError, _error_handler_503)
    app.add_exception_handler(LLMProviderOverloaded, _error_handler_503)

    @app.exception_handler(DatabaseLockNotAvailableError)
    async def database_lock_not_available_handler(request: Request, exc: DatabaseLockNotAvailableError):
        logger.warning(f"Lock not available: {type(exc).__name__}")
        return JSONResponse(
            status_code=409,
            content={"detail": "The resource is currently locked by another operation. Please retry shortly."},
            headers={"Retry-After": "1"},
        )

    @app.exception_handler(DatabaseDeadlockError)
    async def database_deadlock_error_handler(request: Request, exc: DatabaseDeadlockError):
        logger.error(f"Deadlock detected: {type(exc).__name__}")
        return JSONResponse(
            status_code=409,
            content={"detail": "A database deadlock was detected. Please retry your request."},
            headers={"Retry-After": "1"},
        )

    @app.exception_handler(DBAPIError)
    async def dbapi_error_handler(request: Request, exc: DBAPIError):
        from asyncpg.exceptions import DeadlockDetectedError

        if isinstance(exc.orig, DeadlockDetectedError):
            logger.error(f"Deadlock detected (DBAPIError wrapper): {type(exc).__name__}")
            return JSONResponse(
                status_code=409,
                content={"detail": "A database deadlock was detected. Please retry your request."},
                headers={"Retry-After": "1"},
            )

        # the type, not the message: the message carries the bound
        # SQL parameters, and those are the values the query was about
        logger.error(f"Unhandled DBAPIError: {type(exc).__name__}", exc_info=True)
        if SENTRY_ENABLED:
            sentry_sdk.capture_exception(exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "A database error occurred."},
        )

    @app.exception_handler(IncompatibleAgentType)
    async def handle_incompatible_agent_type(request: Request, exc: IncompatibleAgentType):
        logger.error("Incompatible agent types. Expected: %s, Actual: %s", exc.expected_type, exc.actual_type)
        if SENTRY_ENABLED:
            sentry_sdk.capture_exception(exc)

        return JSONResponse(
            status_code=400,
            content={
                "detail": str(exc),
                "expected_type": exc.expected_type,
                "actual_type": exc.actual_type,
            },
        )

    @app.exception_handler(DatabaseTimeoutError)
    async def database_timeout_error_handler(request: Request, exc: DatabaseTimeoutError):
        logger.error(f"Timeout occurred: {type(exc).__name__}")
        if SENTRY_ENABLED:
            sentry_sdk.capture_exception(exc)

        return JSONResponse(
            status_code=503,
            content={"detail": "The database is temporarily unavailable. Please try again later."},
        )

    @app.exception_handler(BedrockPermissionError)
    async def bedrock_permission_error_handler(request, exc: BedrockPermissionError):
        logger.error("Bedrock permission denied.")

        return JSONResponse(
            status_code=403,
            content={
                "error": {
                    "type": "bedrock_permission_denied",
                    "message": "Unable to access the required AI model. Please check your Bedrock permissions or contact support.",
                    "detail": {str(exc)},
                }
            },
        )

    @app.exception_handler(LLMTimeoutError)
    async def llm_timeout_error_handler(request: Request, exc: LLMTimeoutError):
        return JSONResponse(
            status_code=504,
            content={
                "error": {
                    "type": "llm_timeout",
                    "message": "The LLM request timed out. Please try again.",
                    "detail": str(exc),
                }
            },
        )

    @app.exception_handler(LLMRateLimitError)
    async def llm_rate_limit_error_handler(request: Request, exc: LLMRateLimitError):
        is_byok = exc.details.get("is_byok") if isinstance(exc.details, dict) else None
        if is_byok:
            message = (
                "Rate limit exceeded on your API key. Please check your provider's rate limits and billing, or reduce request frequency."
            )
        else:
            message = "Rate limit exceeded for LLM model provider. Please wait before making another request."
        return JSONResponse(
            status_code=429,
            content={
                "error": {
                    "type": "llm_rate_limit",
                    "message": message,
                    "detail": str(exc),
                }
            },
        )

    @app.exception_handler(LLMInsufficientCreditsError)
    async def llm_insufficient_credits_handler(request: Request, exc: LLMInsufficientCreditsError):
        is_byok = exc.details.get("is_byok") if isinstance(exc.details, dict) else None
        if is_byok:
            message = "Insufficient credits on your API key. Please add credits with your LLM provider."
        else:
            message = "Insufficient credits for LLM request. Please check your account."
        return JSONResponse(
            status_code=402,
            content={
                "error": {
                    "type": "llm_insufficient_credits",
                    "message": message,
                }
            },
            # the client must NOT retry: there are no credits, and a
            # retry would fail the same way
            headers={"x-should-retry": "false"},
        )

    @app.exception_handler(LLMAuthenticationError)
    async def llm_auth_error_handler(request: Request, exc: LLMAuthenticationError):
        return JSONResponse(
            status_code=401,
            content={
                "error": {
                    "type": "llm_authentication",
                    "message": "Authentication failed with the LLM model provider.",
                    "detail": str(exc),
                }
            },
        )

    @app.exception_handler(LettaMCPConnectionError)
    async def mcp_connection_error_handler(request: Request, exc: LettaMCPConnectionError):
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "type": "mcp_connection_error",
                    "message": "Failed to connect to MCP server.",
                    "detail": str(exc),
                }
            },
        )

    @app.exception_handler(LLMBadRequestError)
    async def llm_bad_request_error_handler(request: Request, exc: LLMBadRequestError):
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "type": "llm_bad_request",
                    "message": "The request to the LLM model provider was invalid.",
                    "detail": str(exc),
                }
            },
        )

    @app.exception_handler(LLMError)
    async def llm_error_handler(request: Request, exc: LLMError):
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "type": "llm_error",
                    "message": "An error occurred with the LLM request.",
                    "detail": str(exc),
                }
            },
        )

    # v0.16.38: secure mode is ON by default. Opt out explicitly with
    # LETTA_SERVER_SECURE=false (local dev only) — an insecure start logs a
    # WARNING naming the risk. The password value is NEVER printed (v0.16.38
    # container logs ship to SIEMs. If the password was generated (env
    # unset), it is written to ${LETTA_DIR}/server_password (mode 0600) and
    # only the file path is logged.
    secure = (os.getenv("LETTA_SERVER_SECURE", "true").lower() != "false") or ("--secure" in sys.argv)
    if secure:
        if os.getenv("LETTA_SERVER_PASSWORD"):
            print("▶ Secure mode ON (password from LETTA_SERVER_PASSWORD).")
        else:
            # v0.16.40: single writer — server_credentials owns the file
            # (0600 atomic create, read-side tighten). This block only reports.
            from letta.security import server_credentials as _creds

            _creds._write_password_file(random_password)
            password_file = Path(settings.letta_dir) / "server_password"
            if password_file.exists():
                print(f"▶ Secure mode ON (generated password written to {password_file}).")
            else:
                print("▶ Secure mode ON (generated password could NOT be written to disk — set LETTA_SERVER_PASSWORD to authenticate).")
    else:
        # v0.16.40: insecure mode is ONLY for loopback. An unauthenticated
        # API bound to a non-loopback address is on the network — refuse to
        # start. The error names the fix.
        from letta.security.server_credentials import check_insecure_bind_host

        check_insecure_bind_host(None)
        print(
            "▶ WARNING: insecure mode (LETTA_SERVER_SECURE=false). The REST API is UNAUTHENTICATED — "
            "any process on this machine, including sandboxed tool code, can call every endpoint "
            "(known hole, see README). Use only for local development (loopback only, v0.16.40)."
        )

    # v0.16.39: refuse to start / warn loudly when secrets would be stored
    # in plaintext. LETTA_REQUIRE_ENCRYPTION=true + no LETTA_ENCRYPTION_KEY ->
    # RuntimeError before serving; secure mode + no key -> one startup WARNING.
    check_encryption_at_startup(secure=secure)

    # v0.16.40: warn when a configured secret is too short for
    # containment matching (exact-match-only protection).
    from letta.security.server_credentials import warn_on_short_secrets

    warn_on_short_secrets()


    # v0.16.40: the image-fetch SSRF guard's operator escape hatch.
    # When on, image URLs may target private/loopback addresses — lab setups
    # serving images internally. Loud on purpose, every start.
    if os.getenv("LETTA_IMAGE_FETCH_ALLOW_PRIVATE", "").lower() in ("1", "true", "yes"):
        print(
            "▶ WARNING: LETTA_IMAGE_FETCH_ALLOW_PRIVATE is set — the server-side image fetch "
            "will follow URLs to private/loopback/metadata addresses (lab mode). "
            "Do not enable in production."
        )

    # Add reverse proxy middleware to handle X-Forwarded-* headers
    # app.add_middleware(ReverseProxyMiddleware, base_path=settings.server_base_path)

    # Add unified logging middleware - enriches log context and logs exceptions
    app.add_middleware(LoggingMiddleware)

    # v0.16.44: AuthMiddleware (added after LoggingMiddleware, so it
    # runs BEFORE it and the log context sees the principal) resolves every
    # request to exactly one Principal on request.state: admin (server
    # password via either header, or insecure loopback), app (a verified
    # llapp_ credential — 403 everywhere in this round), public (the exact
    # unauthenticated paths), or 401.
    app.add_middleware(AuthMiddleware, password=random_password, insecure=not secure)

    # Add request ID middleware - extracts x-api-request-log-id header and sets it in contextvar
    # This is a pure ASGI middleware to properly propagate contextvars to streaming responses
    app.add_middleware(RequestIdMiddleware)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # v0.16.40: server-enforced Origin + Host validation. CORS middleware
    # is browser-isory (foreign-Origin requests executed with 200); this
    # guard REJECTS them, plus foreign Host headers (DNS-rebinding signature).
    # Middleware order: added after CORS, so it runs BEFORE it (middleware
    # executes in reverse add order) — rejections win over CORS handling.
    from letta.security.origin_host_guard import OriginHostGuardMiddleware

    bind_host = os.getenv("HOST", "localhost").strip()
    app.add_middleware(OriginHostGuardMiddleware, allowed_origins=settings.cors_origins, bind_host=bind_host)

    # Set up OpenTelemetry tracing
    otlp_endpoint = settings.otel_exporter_otlp_endpoint
    if otlp_endpoint and not settings.disable_tracing:
        print(f"▶ Using OTLP tracing with endpoint: {otlp_endpoint}")
        env_name_suffix = os.getenv("ENV_NAME")
        service_name = f"letta-server-{env_name_suffix.lower()}" if env_name_suffix else "letta-server"
        from letta.otel.metrics import setup_metrics
        from letta.otel.tracing import setup_tracing

        setup_tracing(
            endpoint=otlp_endpoint,
            app=app,
            service_name=service_name,
        )
        setup_metrics(endpoint=otlp_endpoint, app=app, service_name=service_name)

        # Set up SQLAlchemy synchronous operation instrumentation
        if settings.sqlalchemy_tracing:
            from letta.otel.sqlalchemy_instrumentation_integration import setup_letta_db_instrumentation

            try:
                setup_letta_db_instrumentation(
                    enable_joined_monitoring=True,  # Monitor joined loading operations
                    sql_truncate_length=1500,  # Longer SQL statements for debugging
                )
                print("▶ SQLAlchemy synchronous operation instrumentation enabled")
            except Exception as e:
                logger.warning(f"Failed to setup SQLAlchemy instrumentation: {type(e).__name__}")
                # Don't fail startup if instrumentation fails

        # Ensure our validation handler overrides tracing's handler when tracing is enabled
        app.add_exception_handler(RequestValidationError, custom_request_validation_handler)

        # The surface's routes answer with ONE error shape, and the
        # exceptions the surface can raise go through it. The handler
        # checks the route template: a route that is not the surface's
        # gets the tree's own handler.
        from letta.services.in_process_lock import InProcessLockBusy

        for the_surface_exception in (
            LettaInvalidArgumentError,
            ConversationBusyError,
            MemoryRepoBusyError,
            PendingApprovalError,
            InsufficientCreditsError,
            InProcessLockBusy,
        ):
            app.add_exception_handler(the_surface_exception, _the_surface_error_handler)

        # the refusals the DEPENDENCIES make - a missing assertion, a
        # bad credential - are HTTPExceptions, and the surface answers
        # with its own shape on those too
        from letta.server.rest_api.routers.v1.chat_completions import _the_surface_http_exception_handler

        app.add_exception_handler(HTTPException, _the_surface_http_exception_handler)

    # the tracing attributes dependency rides the include (a documented
    # FastAPI feature that behaves the same under nested routers); the
    # dependency itself does the exclusion matching against the identity
    # map's template
    from fastapi import Depends as _FastDepends

    from letta.otel.tracing import _update_trace_attributes as _update_trace_attrs

    trace_deps = [_FastDepends(_update_trace_attrs)]
    for route in v1_routes:
        app.include_router(route, prefix=API_PREFIX, dependencies=trace_deps)
        # this gives undocumented routes for "latest" and bare api calls.
        # we should always tie this to the newest version of the api.
        # app.include_router(route, prefix="", include_in_schema=False)
        app.include_router(route, prefix="/latest", include_in_schema=False, dependencies=trace_deps)

    # admin/users
    app.include_router(users_router, prefix=ADMIN_PREFIX)
    app.include_router(organizations_router, prefix=ADMIN_PREFIX)

    # the app-admin API (/v1/admin): every route gates on require_admin
    # (registered under /v1 only — never mirrored under /latest)
    from letta.server.rest_api.routers.v1.admin import router as admin_router

    app.include_router(admin_router, prefix=API_PREFIX, dependencies=trace_deps)

    # / static files
    mount_static_files(app)

    # the route identity map: route object -> full template, built once
    # at startup from the same derivation every template reader uses
    from letta.server.rest_api.route_scopes import build_route_identity_map

    build_route_identity_map(app)

    no_generation = "--no-generation" in sys.argv

    # Generate OpenAPI schema after all routes are mounted
    if not no_generation:
        generate_openapi_schema(app)

    return app


app = create_application()


def start_server(
    port: Optional[int] = None,
    host: Optional[str] = None,
    debug: bool = False,
    reload: bool = False,
):
    """Convenience method to start the server from within Python"""
    # v0.16.40: insecure mode + non-loopback bind refuses to start.
    # (Runs FIRST: a refused start must not touch the environment.)
    if os.getenv("LETTA_SERVER_SECURE", "true").lower() == "false":
        from letta.security.server_credentials import check_insecure_bind_host

        check_insecure_bind_host(host)
    # v0.16.40.1: record the effective bind host BEFORE the workers
    # import app.py. The Origin/Host guard is constructed at import time
    # and reads os.getenv("HOST"); `letta server --host 0.0.0.0` used to
    # never reach it, so the guard misclassified the bind as loopback and
    # 403'd every LAN client (same class as the container bind bug).
    # Only when we will actually serve — the refusal path above must
    # leave the environment untouched (a refused start recording HOST
    # leaks into any in-process test/middleware constructed afterwards).
    if host:
        os.environ["HOST"] = host
    if debug:
        from letta.server.server import logger as server_logger

        # Set the logging level
        server_logger.setLevel(logging.DEBUG)
        # Create a StreamHandler
        stream_handler = logging.StreamHandler()
        # Set the formatter (optional)
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        stream_handler.setFormatter(formatter)
        # the ONE rule, on the debug handler too: without it this
        # handler writes the exception's message
        from letta.log import _TheExceptionFilter

        stream_handler.addFilter(_TheExceptionFilter())
        # Add the handler to the logger
        server_logger.addHandler(stream_handler)

    # Experimental UV Loop Support
    try:
        if settings.use_uvloop:
            print("Running server asyncio loop on uvloop...")
            import asyncio

            import uvloop

            asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
    except Exception:
        pass

    if (os.getenv("LOCAL_HTTPS") == "true") or "--localhttps" in sys.argv:
        from letta.server.rest_api.local_tls import local_tls_paths

        ssl_keyfile, ssl_certfile = local_tls_paths()  # v0.16.42: no shipped key; named error if missing
        print(f"▶ Server running at: https://{host or 'localhost'}:{port or REST_DEFAULT_PORT}")
        if importlib.util.find_spec("granian") is not None and settings.use_granian:
            from granian import Granian

            # Experimental Granian engine
            Granian(
                target="letta.server.rest_api.app:app",
                # factory=True,
                interface="asgi",
                address=host or "127.0.0.1",  # Note granian address must be an ip address
                port=port or REST_DEFAULT_PORT,
                workers=settings.uvicorn_workers,
                # runtime_blocking_threads=
                # runtime_threads=
                reload=reload or settings.uvicorn_reload,
                reload_paths=["letta/"],
                reload_ignore_worker_failure=True,
                reload_tick=4000,  # set to 4s to prevent crashing on weird state
                # log_level="info"
                ssl_keyfile=ssl_keyfile,
                ssl_cert=ssl_certfile,
            ).serve()
        else:
            # the ONE rule, on every handler that exists now
            apply_the_exception_rule_everywhere()
            uvicorn.run(
                "letta.server.rest_api.app:app",
                host=host or "localhost",
                port=port or REST_DEFAULT_PORT,
                workers=settings.uvicorn_workers,
                reload=reload or settings.uvicorn_reload,
                timeout_keep_alive=settings.uvicorn_timeout_keep_alive,
                # uvicorn installs its OWN handler on the "uvicorn"
                # logger when it is not told otherwise, and that
                # handler is not filtered - so a stock server writes
                # the exception's message and its chained causes
                # ("Exception in ASGI application"). None keeps
                # uvicorn's own logging OFF, so Letta's configuration
                # (which carries the ONE rule) is the only one.
                log_config=None,
                ssl_keyfile=ssl_keyfile,
                ssl_certfile=ssl_certfile,
                access_log=False,
            )

    else:
        if IS_WINDOWS:
            # Windows doesn't those the fancy unicode characters
            print(f"Server running at: http://{host or 'localhost'}:{port or REST_DEFAULT_PORT}")
        else:
            print(f"▶ Server running at: http://{host or 'localhost'}:{port or REST_DEFAULT_PORT}")

        if importlib.util.find_spec("granian") is not None and settings.use_granian:
            # Experimental Granian engine
            from granian import Granian

            Granian(
                target="letta.server.rest_api.app:app",
                # factory=True,
                interface="asgi",
                address=host or "127.0.0.1",  # Note granian address must be an ip address
                port=port or REST_DEFAULT_PORT,
                workers=settings.uvicorn_workers,
                # runtime_blocking_threads=
                # runtime_threads=
                reload=reload or settings.uvicorn_reload,
                reload_paths=["letta/"],
                reload_ignore_worker_failure=True,
                reload_tick=4000,  # set to 4s to prevent crashing on weird state
                # log_level="info"
            ).serve()
        else:
            # the ONE rule, on every handler that exists now
            apply_the_exception_rule_everywhere()
            uvicorn.run(
                "letta.server.rest_api.app:app",
                host=host or "localhost",
                port=port or REST_DEFAULT_PORT,
                workers=settings.uvicorn_workers,
                reload=reload or settings.uvicorn_reload,
                timeout_keep_alive=settings.uvicorn_timeout_keep_alive,
                # uvicorn's own handler is not filtered - see the other
                # call
                log_config=None,
                access_log=False,
            )
