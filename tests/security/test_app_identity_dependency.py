"""The dependency layer's identity path
on a REAL database with the REAL `Principal` — the app row is loaded by
`principal.app_id`, identity is set through the admin route, and an
assertion verifies end to end through `get_headers`. No fake
principals: the fake-principal bug (a `MagicMock` carrying an attribute
the real `Principal` lacks) is what round 1 got wrong."""

import asyncio
import json
import sys
import time
import uuid
from unittest.mock import MagicMock

import jwt as pyjwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException

from letta.security.app_identity import reset_deployment_id_cache

APP_ID_HOLDER = {}


def _make_token(subject="user-external-1", org_claim_name=None, org_claim_value=None):
    now = int(time.time())
    claims = {
        "iss": APP_ID_HOLDER["app_id"],
        "sub": subject,
        "aud": APP_ID_HOLDER["deployment_id"],
        "exp": now + 120,
        "iat": now,
    }
    if org_claim_name:
        claims[org_claim_name] = org_claim_value
    return pyjwt.encode(claims, _RSA_KEY, algorithm="RS256", headers={"kid": "key-1", "typ": "JWT"})


_RSA_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_RSA_PUB = _RSA_KEY.public_key()

_RSA_JWK = json.loads(pyjwt.algorithms.RSAAlgorithm.to_jwk(_RSA_PUB))
_RSA_JWK["kid"] = "key-1"
_RSA_JWK["alg"] = "RS256"

IDENTITY_CONFIG_DICT = {
    "app_assertion": {"public_keys": [_RSA_JWK], "algorithms": ["RS256"], "max_lifetime_seconds": 300},
    "provisioning": "preprovisioned",
}


@pytest.fixture()
def real_identity_world(monkeypatch):
    """A real database (in-memory sqlite via the fake registry), a real
    organization, a real app row + credential, and the REAL Principal —
    the same rig test_app_data_plane uses, pointed at identity."""
    import importlib
    import pkgutil

    from sqlalchemy.ext.asyncio import create_async_engine

    from letta.orm.base import Base
    import letta.server.db as dbmod

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(create())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    monkeypatch.setattr(dbmod, "db_registry", fake)

    import letta.services

    for info in pkgutil.iter_modules(letta.services.__path__):
        name = f"letta.services.{info.name}"
        module = sys.modules.get(name) or importlib.import_module(name)
        if hasattr(module, "db_registry"):
            monkeypatch.setattr(module, "db_registry", fake)

    from letta.orm.organization import Organization
    from letta.server.db import db_registry

    async def seed():
        from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager

        await OrganizationManagerSeed.run()

        async with db_registry.async_session() as session:
            session.add(Organization(id="org-identity", name="identity org", privileged_tools=False))
            await session.flush()
            principals = AppPrincipalManager()
            app = await principals.create("identity app", session=session)
            await AppOrganizationManager().attach(app.id, "org-identity", acknowledged_shared_default=False, session=session)
            token = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
            await AppCredentialManager().create(app.id, token, session=session)
            await session.commit()
            return app.id, token

    class OrganizationManagerSeed:
        @staticmethod
        async def run():
            from letta.services.organization_manager import OrganizationManager

            await OrganizationManager().create_default_organization_async()

    app_id, token = asyncio.run(seed())

    from letta.server.rest_api.principal import Principal
    from letta.settings import settings

    monkeypatch.setattr(settings, "app_allow_user_header", False, raising=False)

    # the deployment-state manager uses postgres on_conflict syntax,
    # unusable on the sqlite test engine — a dict-backed stand-in for the
    # same contract (set_if_absent serializes; get reads)
    stored = {}

    class _FakeDeploymentManager:
        async def set_if_absent(self, key, value):
            if key not in stored:
                stored[key] = value
                return True
            return False

        async def get(self, key):
            return stored.get(key)

    import letta.orm.deployment_state as ds

    monkeypatch.setattr(ds, "DeploymentStateManager", _FakeDeploymentManager)
    reset_deployment_id_cache()

    world = {
        "app_id": app_id,
        "token": token,
        "principal": Principal(kind="app", app_id=app_id, credential_id="cred-test"),
    }
    APP_ID_HOLDER["app_id"] = app_id
    APP_ID_HOLDER["world"] = world
    yield world
    reset_deployment_id_cache()


class _FakeRegistry:
    _current = None

    def __init__(self, engine):
        from sqlalchemy.ext.asyncio import async_sessionmaker

        self._factory = async_sessionmaker(engine, expire_on_commit=False)

    @staticmethod
    def async_session():
        import contextlib

        @contextlib.asynccontextmanager
        async def _ctx():
            async with _FakeRegistry._current._factory() as session:
                yield session

        return _ctx()


def _call_get_headers(principal, path="/v1/agents", actor_id=None, assertion=None, orgs=("org-identity",)):
    import asyncio
    from types import SimpleNamespace

    import letta.server.rest_api.dependencies as deps

    async def _attached_orgs_patch(p):
        return [SimpleNamespace(organization_id=o) for o in orgs]

    request = MagicMock()
    request.state.principal = principal
    # the gate reads the route template through the app's identity map:
    # give the mock request an app whose map contains this route
    from types import SimpleNamespace as _NS

    import letta.server.rest_api.route_scopes as _rs

    mock_route = _NS(path=path)

    class _MockApp:
        pass

    mock_app = _MockApp()
    _rs._ROUTE_IDENTITY_MAPS[mock_app] = {id(mock_route): [(mock_route, path)]}
    request.scope = {"route": mock_route, "app": mock_app}
    request.headers = {"X-Letta-User-Assertion": assertion} if assertion is not None else {}
    kwargs = dict(
        actor_id=actor_id,
        user_agent=None,
        project_id=None,
        letta_source=None,
        sdk_version=None,
        message_async=None,
        letta_v1_agent=None,
        letta_v1_agent_message_async=None,
        modal_sandbox=None,
        openai_responses_websocket=None,
        letta_organization=None,
        billing_plan_type=None,
        billing_cost_source=None,
        billing_customer_id=None,
    )
    return asyncio.run(deps.get_headers(request=request, **kwargs))


def test_identity_set_through_the_route_verifies_end_to_end(real_identity_world, monkeypatch):
    """Set identity_config through the admin ROUTE, then an assertion
    verifies end to end through get_headers with the real Principal and
    the real app row."""
    import letta.server.rest_api.routers.v1.admin as admin
    from letta.services.user_manager import UserManager

    result = asyncio_run(admin.set_app_identity(real_identity_world["app_id"], dict(IDENTITY_CONFIG_DICT)))
    assert result["id"] == real_identity_world["app_id"]

    from letta.orm.app_security_managers import AppPrincipalManager

    row = asyncio_run(AppPrincipalManager().get(real_identity_world["app_id"]))
    assert row.identity_config is not None and "app_assertion" in row.identity_config

    preprovisioned = MagicMock()
    preprovisioned.id = "user-mapped-1"

    async def _by_external(self, org_id, issuer, subject):
        assert issuer == real_identity_world["app_id"]
        return preprovisioned

    monkeypatch.setattr(UserManager, "get_actor_by_external_identity_async", _by_external)

    deployment_id = _read_deployment_id()
    APP_ID_HOLDER["deployment_id"] = deployment_id
    token = _make_token(subject="user-external-1")
    headers = _call_get_headers(real_identity_world["principal"], assertion=token)
    assert headers.actor is preprovisioned


def test_the_route_refuses_an_invalid_config_with_422(real_identity_world):
    import letta.server.rest_api.routers.v1.admin as admin
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        asyncio_run(admin.set_app_identity(real_identity_world["app_id"], {"app_assertion": {"public_keys": [], "algorithms": ["RS256"]}}))
    assert exc.value.status_code == 422


def test_the_route_clears_identity(real_identity_world):
    import letta.server.rest_api.routers.v1.admin as admin
    from letta.orm.app_security_managers import AppPrincipalManager

    asyncio_run(admin.set_app_identity(real_identity_world["app_id"], dict(IDENTITY_CONFIG_DICT)))
    asyncio_run(admin.clear_app_identity(real_identity_world["app_id"]))
    row = asyncio_run(AppPrincipalManager().get(real_identity_world["app_id"]))
    assert row.identity_config is None


def test_a_configured_app_is_verified_not_header_trusted(real_identity_world, monkeypatch):
    """With identity_config set (through the route) and the migration
    switch ON, the configured app STILL refuses the trusted header."""
    from letta.settings import settings

    monkeypatch.setattr(settings, "app_allow_user_header", True, raising=False)
    import letta.server.rest_api.routers.v1.admin as admin

    asyncio_run(admin.set_app_identity(real_identity_world["app_id"], dict(IDENTITY_CONFIG_DICT)))
    with pytest.raises(HTTPException) as exc:
        _call_get_headers(real_identity_world["principal"], actor_id="user-123e4567-e89b-42d3-8456-426614174000")
    assert exc.value.status_code == 401


def test_an_unconfigured_app_under_the_switch_trusts_the_header(real_identity_world, monkeypatch):
    from letta.settings import settings

    monkeypatch.setattr(settings, "app_allow_user_header", True, raising=False)
    from letta.services.user_manager import UserManager

    resolved = MagicMock()
    resolved.id = "user-123e4567-e89b-42d3-8456-426614174000"
    resolved.organization_id = "org-identity"

    async def _by_id(self, actor_id):
        return resolved

    monkeypatch.setattr(UserManager, "get_actor_by_id_async", _by_id)
    headers = _call_get_headers(real_identity_world["principal"], actor_id="user-123e4567-e89b-42d3-8456-426614174000")
    assert headers.actor is resolved


def test_an_unconfigured_app_under_the_default_refuses_the_header(real_identity_world):
    with pytest.raises(HTTPException) as exc:
        _call_get_headers(real_identity_world["principal"], actor_id="user-123e4567-e89b-42d3-8456-426614174000")
    assert exc.value.status_code == 401


def test_jit_concurrency_makes_one_row(real_identity_world, monkeypatch):
    """Two concurrent first requests for the same subject: the unique
    index serializes the upserts — exactly one user row results, and
    both calls return it."""
    import asyncio
    import letta.server.rest_api.routers.v1.admin as admin
    from letta.services.user_manager import UserManager

    asyncio_run(admin.set_app_identity(real_identity_world["app_id"], {**IDENTITY_CONFIG_DICT, "provisioning": "jit"}))

    deployment_id = _read_deployment_id()
    APP_ID_HOLDER["deployment_id"] = deployment_id

    async def _both():
        token = _make_token(subject="jit-concurrent-subject")
        return await asyncio.gather(
            _verify_and_map(token),
            _verify_and_map(token),
        )

    async def _verify_and_map(token):
        from letta.security.app_identity import verify_user_assertion, get_deployment_id_async
        from letta.schemas.app_identity import AppIdentityConfig
        from letta.orm.app_security_managers import AppPrincipalManager

        row = await AppPrincipalManager().get(real_identity_world["app_id"])
        config = AppIdentityConfig(**row.identity_config)
        verified = verify_user_assertion(token, config, real_identity_world["app_id"], await get_deployment_id_async())
        manager = UserManager()
        return await manager.upsert_actor_by_external_identity_async("org-identity", verified.issuer, verified.subject)

    actor_a, actor_b = asyncio_run(_both())
    assert actor_a.id == actor_b.id


def _read_deployment_id():
    import asyncio

    from letta.security.app_identity import get_deployment_id_async

    return asyncio.run(get_deployment_id_async())


def asyncio_run(coro):
    import asyncio

    return asyncio.run(coro)
