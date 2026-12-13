"""The sandboxed interpreter environment: refused keys at write, the
strip at spawn, and the isolated interpreter.

The tool environment must not carry keys that change how an interpreter
starts or which code it loads (PYTHON*, LD_*, DYLD_*, NODE_OPTIONS,
NODE_PATH, the proxy families, the CA-bundle overrides). The write
routes refuse them; the spawn strip removes them from stored rows too;
the sandbox runs Python with -I so a planted PYTHONPATH entry cannot
load code into the tool process.
"""

import asyncio
import subprocess
import sys
import tempfile
import types

import pytest

try:
    from letta.security.interpreter_env import (
        INTERPRETER_ENV_PATTERNS,
        interpreter_env_dropped_keys,
        is_interpreter_env_key,
        refuse_interpreter_env_key,
    )

    _MODULE_PRESENT = True
except ImportError:
    _MODULE_PRESENT = False

_SKIP_WITHOUT_MODULE = pytest.mark.skipif(not _MODULE_PRESENT, reason="the interpreter-env rule module is not present at this commit")


@_SKIP_WITHOUT_MODULE
def test_every_family_is_detected():
    assert is_interpreter_env_key("PYTHONPATH")
    assert is_interpreter_env_key("pythonhome")
    assert is_interpreter_env_key("PYTHONSTARTUP")
    assert is_interpreter_env_key("LD_PRELOAD")
    assert is_interpreter_env_key("ld_library_path")
    assert is_interpreter_env_key("DYLD_INSERT_LIBRARIES")
    assert is_interpreter_env_key("NODE_OPTIONS")
    assert is_interpreter_env_key("NODE_PATH")
    assert is_interpreter_env_key("HTTP_PROXY")
    assert is_interpreter_env_key("https_proxy")
    assert is_interpreter_env_key("ALL_PROXY")
    assert is_interpreter_env_key("NO_PROXY")
    assert is_interpreter_env_key("SSL_CERT_FILE")
    assert is_interpreter_env_key("SSL_CERT_DIR")
    assert is_interpreter_env_key("REQUESTS_CA_BUNDLE")
    assert is_interpreter_env_key("CURL_CA_BUNDLE")
    assert not is_interpreter_env_key("RES_OPTIONS")
    assert not is_interpreter_env_key("LETTA_AGENT_ID")
    assert not is_interpreter_env_key("MY_PROXYLESS_VALUE")


@_SKIP_WITHOUT_MODULE
def test_spawn_strip_drops_every_family():
    env = {
        "PATH": "/usr/bin",
        "PYTHONPATH": "/ planted",
        "PYTHONSTARTUP": "/planted/x.py",
        "LD_PRELOAD": "/planted/so",
        "DYLD_LIBRARY_PATH": "/planted",
        "NODE_OPTIONS": "--require /planted",
        "NODE_PATH": "/planted",
        "HTTP_PROXY": "http://x",
        "NO_PROXY": "*",
        "SSL_CERT_FILE": "/planted/cert",
        "REQUESTS_CA_BUNDLE": "/planted/ca",
        "RES_OPTIONS": "use-vc",
    }
    dropped = interpreter_env_dropped_keys(env)
    assert dropped == sorted(
        k for k in env if is_interpreter_env_key(k)
    )
    assert dropped == [
        "DYLD_LIBRARY_PATH",
        "HTTP_PROXY",
        "LD_PRELOAD",
        "NODE_OPTIONS",
        "NODE_PATH",
        "NO_PROXY",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "REQUESTS_CA_BUNDLE",
        "SSL_CERT_FILE",
    ]
    assert "PATH" not in dropped
    assert "RES_OPTIONS" not in dropped
    assert INTERPRETER_ENV_PATTERNS  # the rule is non-empty


@_SKIP_WITHOUT_MODULE
def test_write_refusal_names_the_key_and_maps_to_400():
    from letta.errors import LettaInvalidArgumentError

    for key in ("PYTHONPATH", "LD_PRELOAD", "NODE_OPTIONS", "HTTP_PROXY", "REQUESTS_CA_BUNDLE"):
        with pytest.raises(LettaInvalidArgumentError) as e:
            refuse_interpreter_env_key(key)
        assert "refused" in str(e.value)
        assert key in str(e.value)
    refuse_interpreter_env_key("ALLOWED_KEY")


import unittest.mock


@pytest.fixture()
def registry():
    from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
    from sqlalchemy.orm import sessionmaker
    from letta.orm.base import Base
    from letta.server import db as dbmod

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def _make():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_make())
    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    class _FakeRegistry:
        _current = None

        def __init__(self, engine):
            self.engine = engine
            self.async_session_factory = factory

        @staticmethod
        def async_session():
            return factory()

    fake = types.SimpleNamespace(
        async_session_factory=factory,
        async_session=lambda: factory(),
    )
    _FakeRegistry._current = fake
    yield engine, fake
    _FakeRegistry._current = None
    asyncio.run(engine.dispose())


def test_the_sandbox_env_var_route_answers_400_with_the_named_message(registry):
    engine, fake = registry

    async def _seed():
        from letta.orm.user import User as UserModel
        from letta.orm.organization import Organization as OrganizationModel

        async_engine = engine

        from sqlalchemy.ext.asyncio import AsyncSession as _AS
        from sqlalchemy.orm import sessionmaker as _sm

        session_factory = _sm(async_engine, class_=_AS, expire_on_commit=False)
        async with session_factory() as session:
            session.add(OrganizationModel(id="org-00000000-0000-4000-8000-000000000000", name="t-org", privileged_tools=0))
            session.add(
                UserModel(
                    id="user-00000000-0000-4000-8000-000000000000",
                    organization_id="org-00000000-0000-4000-8000-000000000000",
                    name="t",
                )
            )
            await session.commit()

    asyncio.run(_seed())
    """The real sandbox-config router, driven through ASGI: an env var
    named PYTHONPATH gets a 400 whose detail names the key."""
    import httpx
    from fastapi import Depends, FastAPI

    from letta.schemas.environment_variables import SandboxEnvironmentVariableCreate
    from letta.schemas.user import User as PydanticUser
    from letta.server.rest_api.routers.v1.sandbox_configs import router as sandbox_router

    app = FastAPI()
    app.include_router(sandbox_router, prefix="/v1")
    # the real app's mapping: LettaInvalidArgumentError answers 400
    from fastapi import Request
    from fastapi.responses import JSONResponse
    from letta.errors import LettaInvalidArgumentError

    async def _error_handler_400(request: Request, exc: Exception):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    app.add_exception_handler(LettaInvalidArgumentError, _error_handler_400)

    from letta.server.rest_api.dependencies import get_letta_server
    from letta.services.sandbox_config_manager import SandboxConfigManager
    from letta.services.user_manager import UserManager

    class _RealServer:
        sandbox_config_manager = SandboxConfigManager()
        user_manager = UserManager()

    async def _server():
        return _RealServer()

    app.dependency_overrides[get_letta_server] = _server
    # the route's admin gate is not under test here (it is its own
    # review item); neutralize it so the request reaches the refusal,
    # scoped to this test so the patch cannot leak into other files
    import unittest.mock as _mock
    import letta.server.rest_api.routers.v1.sandbox_configs as _sc
    import letta.services.sandbox_config_manager as _scm
    import letta.services.user_manager as _um

    with _mock.patch.object(_sc, "refuse_non_admin_sandbox_write", lambda request: None), \
            _mock.patch.object(_scm, "db_registry", fake), \
            _mock.patch.object(_um, "db_registry", fake):



        async def body():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                return await http.post(
                    "/v1/sandbox-config/sandbox-00000000-0000-4000-8000-000000000000/environment-variable",
                    json={"key": "PYTHONPATH", "value": "/planted"},
                )

        response = asyncio.run(body())
        assert response.status_code == 400, response.text
        assert "PYTHONPATH" in response.text


def test_sandbox_manager_refuses_the_key():
    """The sandbox env-var create path refuses before any write."""
    import asyncio

    from letta.schemas.environment_variables import SandboxEnvironmentVariableCreate
    from letta.services.sandbox_config_manager import SandboxConfigManager

    manager = SandboxConfigManager()
    create = SandboxEnvironmentVariableCreate(key="PYTHONPATH", value="/planted")
    from letta.schemas.user import User as PydanticUser

    actor = PydanticUser(id="user-00000000-0000-0000-0000-000000000000", organization_id="org-00000000-0000-0000-0000-000000000000", name="t")
    with pytest.raises(Exception) as e:
        asyncio.run(manager.create_sandbox_env_var_async(env_var_create=create, sandbox_config_id="sandbox-00000000-0000-4000-8000-000000000000", actor=actor))
    assert "PYTHONPATH" in str(e.value)


def test_spawn_argv_carries_isolated_flag():
    """The landlock spawn builds the Python argv with -I (isolated) and
    never -P."""
    import pathlib

    src = pathlib.Path(__file__).resolve().parents[2] / "letta" / "services" / "tool_sandbox" / "landlock_sandbox.py"
    text = src.read_text()
    assert '"-I",' in text, "the sandboxed interpreter must run with -I"
    assert '"-P",' not in text, "-P must not remain in the spawn argv"


def test_isolated_interpreter_ignores_pythonpath_sitecustomize():
    """A real interpreter: with a sitecustomize.py on a PYTHONPATH entry,
    -I does not run it (and a plain run does — the control)."""
    with tempfile.TemporaryDirectory() as d:
        import pathlib

        (pathlib.Path(d) / "sitecustomize.py").write_text("import sys\nsys.exit(47)\n")
        code = "print('clean')"
        plain = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env={"PYTHONPATH": d, "PATH": "/usr/bin:/bin"},
        )
        isolated = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            env={"PYTHONPATH": d, "PATH": "/usr/bin:/bin"},
        )
    assert isolated.returncode == 0 and "clean" in isolated.stdout, isolated.stderr
    # the control: without -I the same PYTHONPATH entry runs sitecustomize
    # (SystemExit 47 propagates — the process never reaches the tool code)
    assert plain.returncode != 0 and plain.stdout == ""
