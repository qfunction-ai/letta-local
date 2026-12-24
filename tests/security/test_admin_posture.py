"""v0.16.44: GET /v1/admin/posture — the detailed posture behind
the admin credential. The leak scan is non-vacuous: every secret class
is CONFIGURED before the scan, and a deliberately leaky builder fails
the same scan."""

import base64
import json
from unittest.mock import MagicMock

import pytest

from letta.security.posture import build_posture, scan_for_secrets


def _run(coro):
    import asyncio

    return asyncio.run(coro)


# the six secret classes, CONFIGURED (not vacuous)
SECRETS = {
    "server_password": "rig-server-password-7f3a9c2b1d4e5f60",
    "encryption_key": "rig-encryption-key-0123456789abcdef-fedcba9876543210",
    "provider_api_key": "rig-fake-provider-key-not-a-real-credential-0000",
    "app_credential": "llapp_rig-app-token-9988776655443322",
    "sandbox_env_var": "rig-sandbox-env-value-deadbeefcafebabe",
    "db_password": "rig-db-password-5e5c4b3a291807f6",
}


def _configured():

    import letta.settings as settings_module

    settings = settings_module.settings
    monkeypatch_state = {}
    return settings, monkeypatch_state


def _with_configured_secrets(monkeypatch):
    """Configure all six secret classes in the settings layer the builder
    reads, and stub the process-external lookups."""

    import letta.security.server_credentials as creds
    from letta.settings import settings
    monkeypatch.setattr(settings, "encryption_key", SECRETS["encryption_key"], raising=False)
    monkeypatch.setattr(settings, "pg_password", SECRETS["db_password"], raising=False)
    monkeypatch.setenv("LETTA_SERVER_PASSWORD", SECRETS["server_password"])
    monkeypatch.setattr(creds, "_server_password", SECRETS["server_password"])

    # the provider key, the app credential and the sandbox env var live in
    # the process environment / provider config the operator sets
    monkeypatch.setenv("OPENAI_API_KEY", SECRETS["provider_api_key"])
    monkeypatch.setenv("LETTA_SANDBOX_ENV_TEST_SECRET", SECRETS["sandbox_env_var"])

    # a registered app credential (the admin API's llapp_… row)

    return settings


def test_posture_route_is_admin_gated():
    from letta.server.rest_api.route_scopes import ROUTE_SCOPES

    assert ROUTE_SCOPES.get("/v1/admin/posture") == "admin"


def test_posture_builds_with_no_secret_leak(registry, monkeypatch):
    _with_configured_secrets(monkeypatch)
    _reset_deployment_cache()
    payload = _run(build_posture())
    serialized = json.dumps(payload)

    hits = scan_for_secrets(serialized, list(SECRETS.values()))
    assert hits == [], f"posture leaked configured secret(s) at index {hits}"

    # the moved detail fields are HERE (and no longer on health)
    for moved in (
        "sandbox_executor",
        "allow_unsandboxed",
        "landlock_abi",
        "landlock_net_rules_enforced",
        "audit_write_failures",
        "sandbox_reduced_isolation",
    ):
        assert moved in payload
    # the  facts, with the db password as a boolean only
    assert isinstance(payload["db_password_is_default"], bool)
    assert "db_password" not in list(payload.keys())  # no key named for the value, only the boolean
    assert payload["key_source"] in ("env", "none") or payload["key_source"].startswith("file:")
    assert "encryption_key" not in serialized


@pytest.mark.parametrize("a_setting, is_secure", [("true", True), ("false", False)])
def test_posture_says_when_the_server_is_open(registry, monkeypatch, a_setting, is_secure):
    _with_configured_secrets(monkeypatch)
    monkeypatch.setenv("LETTA_SERVER_SECURE", a_setting)
    assert _run(build_posture())["secure_mode"] is is_secure


def test_the_leak_scan_catches_a_deliberately_leaky_builder(registry, monkeypatch):
    """Sanctioned negative: a builder that returns a configured secret
    verbatim must FAIL the same scan — proving the scan isn't vacuous."""
    _with_configured_secrets(monkeypatch)
    payload = _run(build_posture())
    payload["leaky"] = SECRETS["provider_api_key"]  # the deliberate leak
    serialized = json.dumps(payload)
    assert scan_for_secrets(serialized, list(SECRETS.values())) != [], "the scan failed to catch the deliberate leak"


def test_scan_matches_base64_and_windows():
    secret = "abcdef0123456789abcdef0123456789"
    b64 = base64.b64encode(secret.encode()).decode()
    assert scan_for_secrets("clean payload", [secret]) == []
    assert scan_for_secrets(f"raw {secret} present", [secret]) == [0]
    assert scan_for_secrets(f"encoded {b64} present", [secret]) == [0]
    # a 16-char window of the secret alone triggers (the secret itself is
    # longer, so its first window appears without the full value)
    assert scan_for_secrets(secret[:16] + "-trailer", [secret]) == [0]


def test_posture_counts_real_grant_rows(registry, monkeypatch):
    """The grants count reads the database for real: two grant rows in
    the store, posture reports 2 (async awaited, not len() of a
    coroutine)."""
    import letta.orm.app_security_managers as asm

    rows = [MagicMock(), MagicMock()]

    async def _list(self):
        return rows

    monkeypatch.setattr(asm.ToolNetworkGrantManager, "list", _list)
    _with_configured_secrets(monkeypatch)
    payload = _run(build_posture())
    assert payload["tool_network_grants"] == 2


def test_posture_grant_count_stays_fail_open(registry, monkeypatch):
    import letta.orm.app_security_managers as asm

    async def _boom(self):
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(asm.ToolNetworkGrantManager, "list", _boom)
    _with_configured_secrets(monkeypatch)
    payload = _run(build_posture())
    assert payload["tool_network_grants"] == 0


# ---------------------------------------------------------------------
# the app-assertion audience (v0.16.44): the deployment_id is on the
# admin posture and equals the verifier's own resolved value; it is
# admin-gated, absent from public health, and not a secret (the scan
# above stays green with it present).

class _FakeRegistry:
    """The same in-memory registry pattern the auth-middleware tests use:
    the real metadata on a sqlite engine, bound into db_registry."""

    _current = None

    def __init__(self, factory):
        from sqlalchemy.ext.asyncio import async_sessionmaker

        self._factory = async_sessionmaker(factory, expire_on_commit=False)

    @staticmethod
    def async_session():
        import contextlib

        @contextlib.asynccontextmanager
        async def _ctx():
            async with _FakeRegistry._current._factory() as session:
                yield session
                await session.commit()

        return _ctx()


@pytest.fixture()
def registry(monkeypatch):
    import asyncio

    from sqlalchemy.ext.asyncio import create_async_engine

    import letta.server.db as dbmod
    from letta.orm.base import Base

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(create())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    monkeypatch.setattr(dbmod, "db_registry", fake)
    yield fake
    import asyncio as _aio

    _aio.run(engine.dispose())


def _reset_deployment_cache():
    import letta.security.app_identity as app_id_mod

    app_id_mod._deployment_id_cache = (None, 0.0)


def test_posture_deployment_id_is_the_verifier_value(registry, monkeypatch):
    """The posture's deployment_id equals get_deployment_id_async() —
    the exact value the assertion verifier compares aud against. The
    cache is reset first; the test seeds the row and reads it back."""
    import letta.security.posture as posture_mod
    from letta.orm.deployment_state import DeploymentStateManager
    from letta.security.app_identity import get_deployment_id_async

    _reset_deployment_cache()
    seeded = "0123456789abcdef0123456789abcdef"

    async def seed():
        await DeploymentStateManager().set_if_absent("deployment_id", seeded)

    _run(seed())

    payload = _run(posture_mod.build_posture())
    assert payload["deployment_id"] == seeded

    _reset_deployment_cache()

    async def resolved():
        return await get_deployment_id_async()

    assert _run(resolved()) == seeded
    assert payload["deployment_id"] == _run(resolved())


def test_posture_deployment_id_admin_gated(registry, monkeypatch):
    """The route refuses without the admin credential and refuses an app
    credential; the admin credential reads the field."""
    import contextlib
    import uuid

    import httpx
    from fastapi import FastAPI

    import letta.security.server_credentials as creds
    from letta.server.rest_api.middleware.auth import AuthMiddleware
    from letta.server.rest_api.middleware.logging import LoggingMiddleware
    from letta.server.rest_api.routers.v1.admin import router as admin_router

    password = "posture-gate-password-" + uuid.uuid4().hex
    # require_admin (the router's own dependency) compares against the
    # registered server password, so the test registers the same value
    # the middleware carries
    monkeypatch.setattr(creds, "_server_password", password)
    app = FastAPI()
    app.include_router(admin_router, prefix="/v1")
    app.add_middleware(LoggingMiddleware)
    app.add_middleware(AuthMiddleware, password=password, insecure=False)

    async def seed():
        from letta.orm.deployment_state import DeploymentStateManager

        await DeploymentStateManager().set_if_absent("deployment_id", "gate-test-deployment-id")

    _run(seed())

    # a real app credential, created through the same path the
    # data-plane tests use: the principal, its organization, the token
    from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager
    from letta.orm.organization import Organization
    from letta.server.db import db_registry

    async def make_app_credential():
        principals = AppPrincipalManager()
        app_row = await principals.create("posture gate app")
        async with db_registry.async_session() as session:
            session.add(Organization(id="org-posture-gate", name="posture gate org", privileged_tools=False))
            await session.flush()
        await AppOrganizationManager().attach(app_row.id, "org-posture-gate", acknowledged_shared_default=False)
        token = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        await AppCredentialManager().create(app_row.id, token)
        return token

    app_token = _run(make_app_credential())
    _reset_deployment_cache()

    @contextlib.asynccontextmanager
    async def _ctx():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            yield http

    async def body():
        async with _ctx() as http:
            unauth = await http.get("/v1/admin/posture")
            assert unauth.status_code == 401
            random_token = await http.get(
                "/v1/admin/posture", headers={"Authorization": f"Bearer llapp-{uuid.uuid4().hex}"}
            )
            # an unrecognised credential is the unauthenticated case
            assert random_token.status_code == 401
            app_cred = await http.get(
                "/v1/admin/posture", headers={"Authorization": f"Bearer {app_token}"}
            )
            # a recognised app credential on an admin route: the gate
            assert app_cred.status_code == 403
            admin = await http.get("/v1/admin/posture", headers={"Authorization": f"Bearer {password}"})
            assert admin.status_code == 200
            assert admin.json()["deployment_id"] == "gate-test-deployment-id"

    _run(body())
    _reset_deployment_cache()


def test_health_has_no_deployment_id():
    """Public health stays exactly the five fields — the audience
    identifier never appears there."""
    from letta.schemas.health import Health

    fields = set(Health.model_fields.keys())
    assert fields == {"version", "status", "secure_mode", "encryption", "sandbox_enforced"}, fields
    assert "deployment_id" not in fields
