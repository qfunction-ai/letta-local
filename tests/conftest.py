import logging
import os
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from typing import Generator

# ---------------------------------------------------------------------------
# Redirect LETTA_DIR to a disposable temp dir BEFORE any letta module that
# reads it is imported.
#
# letta/constants.py hardcodes LETTA_DIR to ~/.letta, which on developer
# machines belongs to the Letta Code CLI. On macOS, ~/.letta/agents is
# TCC-protected: os.path.exists() returns False (permission denied is
# indistinguishable from missing) and os.makedirs() then raises
# FileExistsError inside LettaConfig.load() — which runs at
# `import letta.server.server`. Redirecting here keeps server-side imports
# (e.g. tests/test_policy_validation.py) testable on those machines.
# ---------------------------------------------------------------------------
import letta.constants as _letta_constants

_LETTA_DIR_OVERRIDE = os.environ.get("LETTA_TESTS_LETTA_DIR") or tempfile.mkdtemp(prefix="letta-tests-")
_letta_constants.LETTA_DIR = _LETTA_DIR_OVERRIDE
# letta.config imports LETTA_DIR by value; patch its copy too if it was
# already imported by something else.
if "letta.config" in sys.modules:
    sys.modules["letta.config"].LETTA_DIR = _LETTA_DIR_OVERRIDE

import pytest
import requests

from anthropic.types.beta.messages import BetaMessageBatch, BetaMessageBatchRequestCounts
from dotenv import load_dotenv
from letta_client import Letta

from letta.server.db import db_registry
from letta.services.organization_manager import OrganizationManager
from letta.services.user_manager import UserManager

# A fixed key for the whole suite: ≥32 characters from [A-Za-z0-9_-], the
# same charset the real key validation enforces. Tests that exercise the
# no-key or plaintext paths must set their own state explicitly
# (monkeypatch settings.encryption_key to None); see the individual tests.
TEST_ENCRYPTION_KEY = "letta-test-suite-encryption-key-0123456789abcdef"


# ---------------------------------------------------------------------------
# Resource-limit guard: the sandbox wrapper sets RLIMIT_CORE/NOFILE/FSIZE/CPU
# on the process that runs it. Tests drive the wrapper's main() in-process
# with apply_rlimits stubbed out; if a driver ever forgets the stub, these
# limits land on the pytest process itself and silently break later tests
# (a 65 MiB sparse write failing with EFBIG was the first symptom). Record
# at session start, fail at teardown naming the change.
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session", autouse=True)
def _rlimit_guard():
    import resource

    names = {
        resource.RLIMIT_CORE: "RLIMIT_CORE",
        resource.RLIMIT_NOFILE: "RLIMIT_NOFILE",
        resource.RLIMIT_CPU: "RLIMIT_CPU",
        resource.RLIMIT_FSIZE: "RLIMIT_FSIZE",
    }
    before = {res: resource.getrlimit(res) for res in names}
    yield
    after = {res: resource.getrlimit(res) for res in names}
    changed = {
        names[res]: (before[res], after[res])
        for res in names
        if before[res] != after[res]
    }
    assert not changed, (
        "The test run changed process resource limits — an in-process "
        f"wrapper main() driver is missing its apply_rlimits stub: {changed}"
    )


@pytest.fixture(scope="session", autouse=True)
def _suite_encryption_key():
    """Every test runs with a fixed encryption key, set through both the
    environment and the settings object so either read path sees it. This
    makes the suite deterministic when code paths start encrypting by
    default, and mirrors what a real deployment sets."""
    os.environ["LETTA_ENCRYPTION_KEY"] = TEST_ENCRYPTION_KEY
    from letta.settings import settings

    original = settings.encryption_key
    settings.encryption_key = TEST_ENCRYPTION_KEY
    yield
    settings.encryption_key = original
    os.environ.pop("LETTA_ENCRYPTION_KEY", None)


def pytest_configure(config):
    logging.basicConfig(level=logging.DEBUG)


@pytest.fixture(scope="session")
def server_url() -> str:
    """
    Provides the URL for the Letta server.
    If LETTA_SERVER_URL is not set, starts the server in a background thread
    and polls until it's accepting connections.
    """

    def _run_server() -> None:
        load_dotenv()
        from letta.server.rest_api.app import start_server

        start_server(debug=True)

    url: str = os.getenv("LETTA_SERVER_URL", "http://localhost:8283")

    if not os.getenv("LETTA_SERVER_URL"):
        thread = threading.Thread(target=_run_server, daemon=True)
        thread.start()

        # Poll until the server is up (or timeout)
        timeout_seconds = 60
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            try:
                resp = requests.get(url + "/v1/health")
                if resp.status_code < 500:
                    break
            except requests.exceptions.RequestException:
                pass
            time.sleep(0.1)
        else:
            raise RuntimeError(f"Could not reach {url} within {timeout_seconds}s")

    return url


@pytest.fixture(scope="session")
def client(server_url: str) -> Letta:
    """
    Creates and returns a synchronous Letta REST client for testing.
    """
    client_instance = Letta(base_url=server_url)
    yield client_instance


@pytest.fixture(autouse=True)
async def cleanup_db_connections():
    """Cleanup database connections after each test."""
    yield
    try:
        if hasattr(db_registry, "_async_engines"):
            for engine in db_registry._async_engines.values():
                if engine:
                    try:
                        await engine.dispose()
                    except Exception:
                        # Suppress common teardown errors that don't affect test validity
                        pass
        db_registry._initialized["async"] = False
        db_registry._async_engines.clear()
        db_registry._async_session_factories.clear()
    except Exception:
        # Suppress all cleanup errors to avoid confusing test failures
        pass


@pytest.fixture
def disable_e2b_api_key() -> Generator[None, None, None]:
    """
    Temporarily disables the E2B API key by setting `tool_settings.e2b_api_key` to None
    for the duration of the test. Restores the original value afterward.
    """
    from letta.settings import tool_settings

    original_api_key = tool_settings.e2b_api_key
    tool_settings.e2b_api_key = None
    yield
    tool_settings.e2b_api_key = original_api_key


@pytest.fixture
def e2b_sandbox_mode(request) -> Generator[None, None, None]:
    """
    Parametrizable fixture to enable/disable E2B sandbox mode.

    Usage:
        @pytest.mark.parametrize("e2b_sandbox_mode", [True, False], indirect=True)
        def test_function(e2b_sandbox_mode, ...):
            # Test runs twice - once with E2B enabled, once disabled
    """
    from letta.settings import tool_settings

    enable_e2b = request.param
    original_api_key = tool_settings.e2b_api_key

    if not enable_e2b:
        # Disable E2B by setting API key to None
        tool_settings.e2b_api_key = None
    # If enable_e2b is True, leave the original API key unchanged

    yield

    # Restore original API key
    tool_settings.e2b_api_key = original_api_key


@pytest.fixture
def disable_pinecone() -> Generator[None, None, None]:
    """
    Temporarily disables Pinecone by setting `settings.enable_pinecone` to False
    and `settings.pinecone_api_key` to None for the duration of the test.
    Restores the original values afterward.
    """
    from letta.settings import settings

    original_enable_pinecone = settings.enable_pinecone
    original_pinecone_api_key = settings.pinecone_api_key
    settings.enable_pinecone = False
    settings.pinecone_api_key = None
    yield
    settings.enable_pinecone = original_enable_pinecone
    settings.pinecone_api_key = original_pinecone_api_key


@pytest.fixture
def disable_turbopuffer() -> Generator[None, None, None]:
    """
    Temporarily disables Turbopuffer by setting `settings.use_tpuf` to False
    and `settings.tpuf_api_key` to None for the duration of the test.
    Also sets environment to DEV for testing.
    Restores the original values afterward.
    """
    from letta.settings import settings

    original_use_tpuf = settings.use_tpuf
    original_tpuf_api_key = settings.tpuf_api_key
    original_environment = settings.environment
    settings.use_tpuf = False
    settings.tpuf_api_key = None
    settings.environment = "DEV"
    yield
    settings.use_tpuf = original_use_tpuf
    settings.tpuf_api_key = original_tpuf_api_key
    settings.environment = original_environment


@pytest.fixture
def turbopuffer_mode(request) -> Generator[None, None, None]:
    """
    Parametrizable fixture to enable/disable Turbopuffer mode.

    Usage:
        @pytest.mark.parametrize("turbopuffer_mode", [True, False], indirect=True)
        def test_function(turbopuffer_mode, ...):
            # Test runs twice - once with Turbopuffer enabled, once disabled
    """
    from letta.settings import settings

    enable_tpuf = request.param
    original_use_tpuf = settings.use_tpuf
    original_tpuf_api_key = settings.tpuf_api_key
    original_environment = settings.environment

    # Set environment to DEV for testing
    settings.environment = "DEV"

    if not enable_tpuf:
        # Disable Turbopuffer by setting use_tpuf to False
        settings.use_tpuf = False
        settings.tpuf_api_key = None
    # If enable_tpuf is True, leave the original settings unchanged

    yield

    # Restore original settings
    settings.use_tpuf = original_use_tpuf
    settings.tpuf_api_key = original_tpuf_api_key
    settings.environment = original_environment


@pytest.fixture
def check_e2b_key_is_set():
    from letta.settings import tool_settings

    original_api_key = tool_settings.e2b_api_key
    assert original_api_key is not None, "Missing e2b key! Cannot execute these tests."
    yield


@pytest.fixture
def check_modal_key_is_set():
    from letta.settings import tool_settings

    assert tool_settings.modal_token_id is not None, "Missing modal token id! Cannot execute these tests."
    assert tool_settings.modal_token_secret is not None, "Missing modal token secret! Cannot execute these tests."
    yield


@pytest.fixture
async def default_organization():
    """Fixture to create and return the default organization."""
    manager = OrganizationManager()
    org = await manager.create_default_organization_async()
    yield org


@pytest.fixture
async def default_user(default_organization):
    """Fixture to create and return the default user within the default organization."""
    manager = UserManager()
    user = await manager.create_default_actor_async(org_id=default_organization.id)
    yield user


# --- Tool Fixtures ---
@pytest.fixture
def weather_tool_func():
    def get_weather(location: str) -> str:
        """
        Fetches the current weather for a given location.

        Args:
            location (str): The location to get the weather for.

        Returns:
            str: A formatted string describing the weather in the given location.

        Raises:
            RuntimeError: If the request to fetch weather data fails.
        """
        import requests

        url = f"https://wttr.in/{location}?format=%C+%t"

        response = requests.get(url)
        if response.status_code == 200:
            weather_data = response.text
            return f"The weather in {location} is {weather_data}."
        else:
            raise RuntimeError(f"Failed to get weather data, status code: {response.status_code}")

    yield get_weather


@pytest.fixture
def print_tool_func():
    """Fixture to create a tool with default settings and clean up after the test."""

    def print_tool(message: str):
        """
        Args:
            message (str): The message to print.

        Returns:
            str: The message that was printed.
        """
        print(message)
        return message

    yield print_tool


@pytest.fixture
def roll_dice_tool_func():
    def roll_dice():
        """
        Rolls a 6 sided die.

        Returns:
            str: The roll result.
        """
        import time

        time.sleep(1)
        return "Rolled a 10!"

    yield roll_dice


@pytest.fixture
def dummy_beta_message_batch() -> BetaMessageBatch:
    return BetaMessageBatch(
        id="msgbatch_013Zva2CMHLNnXjNJJKqJ2EF",
        archived_at=datetime(2024, 8, 20, 18, 37, 24, 100435, tzinfo=timezone.utc),
        cancel_initiated_at=datetime(2024, 8, 20, 18, 37, 24, 100435, tzinfo=timezone.utc),
        created_at=datetime(2024, 8, 20, 18, 37, 24, 100435, tzinfo=timezone.utc),
        ended_at=datetime(2024, 8, 20, 18, 37, 24, 100435, tzinfo=timezone.utc),
        expires_at=datetime(2024, 8, 20, 18, 37, 24, 100435, tzinfo=timezone.utc),
        processing_status="in_progress",
        request_counts=BetaMessageBatchRequestCounts(
            canceled=10,
            errored=30,
            expired=10,
            processing=100,
            succeeded=50,
        ),
        results_url="https://api.anthropic.com/v1/messages/batches/msgbatch_013Zva2CMHLNnXjNJJKqJ2EF/results",
        type="message_batch",
    )
