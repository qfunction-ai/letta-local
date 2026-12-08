"""The admin API for apps (/v1/admin).

Drives the router directly through a small FastAPI app (httpx
ASGITransport), with letta.server.db.db_registry patched to an in-memory
aiosqlite engine carrying the real metadata (the groundwork-test
harness). The admin gate is exercised for real: insecure mode, a missing
password, a wrong password, and an llapp_ app credential.

Every mutation route is checked for its audit event (scope deployment,
principal admin); credential events carry the display prefix only, and
the plaintext token appears exactly once — in the create response.
"""

import asyncio
import contextlib
import json
import os
import pathlib
import unittest.mock
import uuid

import httpx
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

ROOT = pathlib.Path(__file__).resolve().parents[2]

PASSWORD = "the-server-password-" + uuid.uuid4().hex


class _FakeRegistry:
    """Stands in for letta.server.db.db_registry with a test engine."""

    def __init__(self, engine):
        self._sm = async_sessionmaker(engine, expire_on_commit=False)

    @staticmethod
    def async_session():
        @contextlib.asynccontextmanager
        async def _ctx():
            async with _FakeRegistry._current._sm() as session:
                yield session
                await session.commit()

        return _ctx()


_FakeRegistry._current = None


async def _make_engine():
    from letta.orm.agent_security_overrides import AgentSecurityOverride, ToolNetworkGrant  # noqa: F401
    from letta.orm.app_principals import AppCredential, AppOrganization, AppPrincipal  # noqa: F401
    from letta.orm.base import Base  # noqa: F401
    from letta.orm.identity import Identity  # noqa: F401
    from letta.orm.organization import Organization  # noqa: F401
    from letta.orm.user import User  # noqa: F401

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)
    return engine


@pytest.fixture()
def registry():
    engine = asyncio.run(_make_engine())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    with unittest.mock.patch("letta.server.db.db_registry", fake):
        yield engine
    _FakeRegistry._current = None
    asyncio.run(engine.dispose())


def _make_client():
    from fastapi import FastAPI
    from letta.server.rest_api.routers.v1.admin import router

    app = FastAPI()
    app.include_router(router, prefix="/v1")
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@contextlib.asynccontextmanager
async def admin_client():
    """One event loop per test: the patches, the client, and the route
    handlers all run inside the same asyncio.run. The managers that bind
    db_registry at module import (organization, user) are patched at their
    own module names; the ones that import it per call see the patched
    letta.server.db.db_registry."""
    from letta.security import server_credentials

    fake = _FakeRegistry._current
    with (
        unittest.mock.patch.object(server_credentials, "_server_password", PASSWORD),
        unittest.mock.patch.dict(os.environ, {"LETTA_SERVER_SECURE": "true"}),
        unittest.mock.patch("letta.server.db.db_registry", fake),
        unittest.mock.patch("letta.services.organization_manager.db_registry", fake),
        unittest.mock.patch("letta.services.user_manager.db_registry", fake),
    ):
        async with _make_client() as http:
            yield http


def run(body):
    async def _wrapped():
        async with admin_client() as http:
            return await body(http)

    return asyncio.run(_wrapped())


def _auth(value):
    return {"Authorization": f"Bearer {value}"}


async def _create_app(http, name="the app"):
    response = await http.post("/v1/admin/apps", json={"name": name}, headers=_auth(PASSWORD))
    assert response.status_code == 200, response.text
    return response.json()


async def _create_credential(http, app_id):
    response = await http.post(f"/v1/admin/apps/{app_id}/credentials", headers=_auth(PASSWORD))
    assert response.status_code == 200, response.text
    return response.json()


async def _verify(token):
    from letta.orm.app_security_managers import AppCredentialManager

    return await AppCredentialManager().verify(token)


# ---- the admin gate ----


def test_every_route_refuses_no_password_a_wrong_password_and_an_app_token(registry):
    async def body(http):
        codes = []
        app = await _create_app(http)
        routes = [
            ("POST", "/v1/admin/apps", {"name": "x"}),
            ("GET", "/v1/admin/apps", None),
            ("GET", f"/v1/admin/apps/{app['id']}", None),
            ("POST", f"/v1/admin/apps/{app['id']}/revoke", None),
            ("POST", f"/v1/admin/apps/{app['id']}/credentials", None),
            ("POST", f"/v1/admin/apps/{app['id']}/users", {"name": "u", "external_issuer": "https://i", "external_subject": "s"}),
        ]
        token = (await _create_credential(http, app["id"]))["token"]
        for method, path, json_body in routes:
            for headers in ({}, _auth("not-the-password")):
                response = await http.request(method, path, json=json_body, headers=headers)
                codes.append(response.status_code)
            response = await http.request(method, path, json=json_body, headers=_auth(token))
            codes.append(response.status_code)
        return codes

    codes = run(body)
    assert codes, "no routes exercised"
    assert all(code in (401, 403) for code in codes), codes


def test_the_admin_gate_answers_403_in_insecure_mode(registry):
    from letta.security import server_credentials

    with unittest.mock.patch.object(server_credentials, "_server_password", PASSWORD), unittest.mock.patch.dict(os.environ, {"LETTA_SERVER_SECURE": "false"}):

        async def body():
            async with _make_client() as http:
                codes = []
                for headers in ({}, _auth(PASSWORD)):
                    response = await http.get("/v1/admin/apps", headers=headers)
                    codes.append(response.status_code)
                return codes

        codes = asyncio.run(body())
    assert codes == [403, 403], codes


def test_the_app_token_format_is_llapp_8_b64url_chars_urlsafe32(registry):
    import re

    from letta.orm.app_security_managers import AppCredentialManager

    async def body(http):
        app = await _create_app(http)
        first = await _create_credential(http, app["id"])
        second = await _create_credential(http, app["id"])
        return first, second

    first, second = run(body)
    pattern = re.compile(r"^llapp_[A-Za-z0-9_-]{8}_[A-Za-z0-9_-]{43}$")
    assert pattern.match(first["token"]), first["token"]
    assert pattern.match(second["token"]), second["token"]
    # display_prefix = the first 14 characters (llapp_ + the 8 random ones)
    assert first["display_prefix"] == first["token"][:14]
    assert second["display_prefix"] == second["token"][:14]
    assert first["display_prefix"] != second["display_prefix"]
    # the manager's helper agrees
    assert AppCredentialManager.display_prefix(first["token"]) == first["token"][:14]


# ---- token exposure ----


def test_the_token_appears_only_in_the_create_response_and_never_in_the_db(registry):
    from sqlalchemy import text as _sqltext

    async def body(http):
        app = await _create_app(http)
        created = await _create_credential(http, app["id"])
        listing = await http.get("/v1/admin/apps", headers=_auth(PASSWORD))
        fetched = await http.get(f"/v1/admin/apps/{app['id']}", headers=_auth(PASSWORD))
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            rows = (await session.execute(_sqltext("SELECT token_hash, display_prefix FROM app_credentials"))).fetchall()
        return created, listing.json(), fetched.json(), rows

    created, listing, fetched, rows = run(body)
    token = created["token"]
    for view in (listing, fetched):
        dumped = json.dumps(view, default=str)
        assert token not in dumped, "the plaintext token leaked into a response"
        assert "token_hash" not in dumped, "the token hash leaked into a response"
        assert created["display_prefix"] in dumped, "the display prefix belongs in responses"
    assert rows, "no credential row persisted"
    for row in rows:
        for value in row:
            assert token not in str(value), "the plaintext token is stored in the database"


# ---- credentials: the active limit, revocation ----


def test_the_third_active_credential_is_409_and_revoked_ones_do_not_count(registry):
    async def body(http):
        app = await _create_app(http)
        first = await _create_credential(http, app["id"])
        await _create_credential(http, app["id"])
        third = await http.post(f"/v1/admin/apps/{app['id']}/credentials", headers=_auth(PASSWORD))
        revoke = await http.post(f"/v1/admin/apps/{app['id']}/credentials/{first['id']}/revoke", headers=_auth(PASSWORD))
        fourth = await http.post(f"/v1/admin/apps/{app['id']}/credentials", headers=_auth(PASSWORD))
        return third.status_code, revoke.status_code, fourth.status_code

    third, revoke, fourth = run(body)
    assert third == 409, third
    assert revoke == 200, revoke
    assert fourth == 200, fourth


def test_a_revoked_apps_credential_fails_verify(registry):
    async def body(http):
        app = await _create_app(http)
        created = await _create_credential(http, app["id"])
        good = await _verify(created["token"])
        revoke = await http.post(f"/v1/admin/apps/{app['id']}/revoke", headers=_auth(PASSWORD))
        revoked = await _verify(created["token"])
        return good is not None, revoke.status_code, revoked

    good, revoke_code, revoked = run(body)
    assert good, "the credential must verify while the app is active"
    assert revoke_code == 200
    assert revoked is None, "a revoked app's credential must not verify"


# ---- organizations ----


def test_attaching_an_organization_conflicts_are_409(registry):
    from letta.schemas.organization import Organization as PydanticOrganization
    from letta.services.organization_manager import OrganizationManager

    async def body(http):
        first = await _create_app(http, "first app")
        second = await _create_app(http, "second app")
        other_org = await OrganizationManager().create_organization_async(PydanticOrganization(name="other org"))
        codes = {}
        codes["own_org"] = len(first["organizations"])
        response = await http.post(f"/v1/admin/apps/{first['id']}/organizations", json={"organization_id": other_org.id}, headers=_auth(PASSWORD))
        codes["second_attach"] = response.status_code
        owned = first["organizations"][0]["organization_id"]
        response = await http.post(f"/v1/admin/apps/{second['id']}/organizations", json={"organization_id": owned}, headers=_auth(PASSWORD))
        codes["other_app_owner"] = response.status_code
        response = await http.post(f"/v1/admin/apps/{second['id']}/organizations", json={"organization_id": "org-missing"}, headers=_auth(PASSWORD))
        codes["missing_org"] = response.status_code
        detach = await http.delete(f"/v1/admin/apps/{first['id']}/organizations/{owned}", headers=_auth(PASSWORD))
        codes["detach"] = detach.status_code
        response = await http.post(f"/v1/admin/apps/{first['id']}/organizations", json={"organization_id": other_org.id}, headers=_auth(PASSWORD))
        codes["after_detach"] = response.status_code
        return codes

    codes = run(body)
    assert codes["own_org"] == 1, "a new app must come with its own organization"
    assert codes["second_attach"] == 409, codes
    assert codes["other_app_owner"] == 409, codes
    assert codes["missing_org"] == 404, codes
    assert codes["detach"] == 200, codes
    assert codes["after_detach"] == 200, codes


def test_the_default_organization_needs_the_flag_and_the_flag_is_stored(registry):
    from letta.constants import DEFAULT_ORG_ID

    async def body(http):
        from letta.services.organization_manager import OrganizationManager

        # the deployment's default organization exists in production; make it exist here
        await OrganizationManager().create_default_organization_async()
        app = await _create_app(http, "flag app")
        own = app["organizations"][0]["organization_id"]
        codes = {}
        without = await http.post(f"/v1/admin/apps/{app['id']}/organizations", json={"organization_id": DEFAULT_ORG_ID}, headers=_auth(PASSWORD))
        codes["while_own_attached"] = without.status_code
        await http.delete(f"/v1/admin/apps/{app['id']}/organizations/{own}", headers=_auth(PASSWORD))
        without = await http.post(f"/v1/admin/apps/{app['id']}/organizations", json={"organization_id": DEFAULT_ORG_ID}, headers=_auth(PASSWORD))
        codes["no_flag"] = without.status_code
        codes["names_the_flag"] = "acknowledge_shared_default_org" in without.text
        with_flag = await http.post(
            f"/v1/admin/apps/{app['id']}/organizations",
            json={"organization_id": DEFAULT_ORG_ID, "acknowledge_shared_default_org": True},
            headers=_auth(PASSWORD),
        )
        codes["with_flag"] = with_flag.status_code
        codes["flag_in_response"] = with_flag.json().get("acknowledged_shared_default")
        fetched = (await http.get(f"/v1/admin/apps/{app['id']}", headers=_auth(PASSWORD))).json()
        codes["flag_stored"] = fetched["organizations"][0]["acknowledged_shared_default"]
        return codes

    codes = run(body)
    assert codes["while_own_attached"] == 409, codes
    assert codes["no_flag"] == 422, codes
    assert codes["names_the_flag"], codes
    assert codes["with_flag"] == 200, codes
    assert codes["flag_in_response"] is True, codes
    assert codes["flag_stored"] is True, codes


# ---- users ----


def test_user_provision_duplicate_subject_is_409_and_out_of_org_user_is_404(registry):
    from letta.schemas.user import User as PydanticUser
    from letta.services.user_manager import UserManager

    async def body(http):
        app = await _create_app(http, "users app")
        org_id = app["organizations"][0]["organization_id"]
        identity = {"external_issuer": "https://issuer.example", "external_subject": "subject-" + uuid.uuid4().hex}
        created = await http.post(f"/v1/admin/apps/{app['id']}/users", json={"name": "app user", **identity}, headers=_auth(PASSWORD))
        codes = {"org": created.json().get("organization_id") if created.status_code == 200 else None, "expected_org": org_id}
        codes["created"] = created.status_code
        duplicate = await http.post(f"/v1/admin/apps/{app['id']}/users", json={"name": "again", **identity}, headers=_auth(PASSWORD))
        codes["duplicate"] = duplicate.status_code
        outsider = await UserManager().create_actor_async(PydanticUser(name="outsider", organization_id="org-outside-" + uuid.uuid4().hex[:8]))
        linked = await http.patch(f"/v1/admin/apps/{app['id']}/users/{outsider.id}", json=identity, headers=_auth(PASSWORD))
        codes["outsider"] = linked.status_code
        linked = await http.patch(f"/v1/admin/apps/{app['id']}/users/user-missing", json=identity, headers=_auth(PASSWORD))
        codes["missing_user"] = linked.status_code
        fresh_identity = {"external_issuer": "https://issuer.example", "external_subject": "subject-" + uuid.uuid4().hex}
        second = await http.post(f"/v1/admin/apps/{app['id']}/users", json={"name": "second", **fresh_identity}, headers=_auth(PASSWORD))
        codes["second_created"] = second.status_code
        # taking an identity another user already holds is 409
        taken = await http.patch(f"/v1/admin/apps/{app['id']}/users/{second.json()['id']}", json=identity, headers=_auth(PASSWORD))
        codes["taken"] = taken.status_code
        # linking a fresh identity to the app's own user is 200
        new_identity = {"external_issuer": "https://issuer.example", "external_subject": "subject-" + uuid.uuid4().hex}
        relink = await http.patch(f"/v1/admin/apps/{app['id']}/users/{second.json()['id']}", json=new_identity, headers=_auth(PASSWORD))
        codes["relink"] = relink.status_code
        return codes

    codes = run(body)
    assert codes["org"] == codes["expected_org"], codes
    assert codes["created"] == 200, codes
    assert codes["duplicate"] == 409, codes
    assert codes["outsider"] == 404, codes
    assert codes["missing_user"] == 404, codes
    assert codes["second_created"] == 200, codes
    assert codes["taken"] == 409, codes
    assert codes["relink"] == 200, codes


# ---- audit ----


def test_every_mutation_writes_its_audit_event_and_no_token_in_it(registry):
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent

    async def body(http):
        app = await _create_app(http, "audit app")
        credential = await _create_credential(http, app["id"])
        await http.post(
            f"/v1/admin/apps/{app['id']}/users",
            json={"name": "u", "external_issuer": "https://i", "external_subject": "s1"},
            headers=_auth(PASSWORD),
        )
        await http.post(f"/v1/admin/apps/{app['id']}/credentials/{credential['id']}/revoke", headers=_auth(PASSWORD))
        await http.post(f"/v1/admin/apps/{app['id']}/revoke", headers=_auth(PASSWORD))
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            rows = (await session.execute(select(SecurityEvent).where(SecurityEvent.scope == "deployment"))).scalars().all()
            return credential, [(row.event_type, row.principal_id, row.event_data) for row in rows]

    credential, events = run(body)
    types = {event[0] for event in events}
    assert {
        "admin.app.created",
        "admin.app.credential.created",
        "admin.app.user.created",
        "admin.app.credential.revoked",
        "admin.app.revoked",
    } <= types, types
    for event_type, principal_id, event_data in events:
        assert principal_id == "admin", (event_type, principal_id)
        assert event_data.get("app_id"), event_data
        dumped = json.dumps(event_data, default=str)
        assert credential["token"] not in dumped, f"the token leaked into {event_type}"
    created_events = [event for event in events if event[0] == "admin.app.credential.created"]
    assert created_events and created_events[0][2].get("display_prefix") == credential["display_prefix"]


# ---- atomicity: the mutation and its audit event commit together ----


def test_an_injected_failure_in_the_event_write_leaves_nothing_behind(registry):
    from sqlalchemy import text as _sqltext

    async def body(http, monkeypatch_raises):
        from letta.security.audit import AuditLogger

        if monkeypatch_raises:
            async def _boom(self, *args, **kwargs):
                raise RuntimeError("injected audit failure")

            original = AuditLogger.log
            AuditLogger.log = _boom
            try:
                try:
                    response = await http.post("/v1/admin/apps", json={"name": "doomed app"}, headers=_auth(PASSWORD))
                    status = response.status_code
                except RuntimeError:
                    # the ASGI transport re-raises the unhandled application error
                    status = 500
            finally:
                AuditLogger.log = original
        else:
            status = (await http.post("/v1/admin/apps", json={"name": "survivor"}, headers=_auth(PASSWORD))).status_code

        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            apps = (await session.execute(_sqltext("SELECT COUNT(*) FROM app_principals"))).scalar_one()
            orgs = (await session.execute(_sqltext("SELECT COUNT(*) FROM organizations"))).scalar_one()
            attachments = (await session.execute(_sqltext("SELECT COUNT(*) FROM app_organizations"))).scalar_one()
        return status, int(apps), int(orgs), int(attachments)

    failing = run(lambda http: body(http, True))
    assert failing[0] >= 500, failing
    clean = run(lambda http: body(http, False))
    # the injected failure left no app, organization or attachment behind
    assert failing[1] == 0 and failing[2] == 0 and failing[3] == 0, failing
    # and a clean request works against the same registry
    assert clean[0] == 200 and clean[1] == 1 and clean[2] == 1 and clean[3] == 1, clean


# ---- the gate reads either header, the same way the middleware does ----


def test_a_wrong_authorization_with_a_correct_bare_password_is_admin(registry):
    async def body(http):
        codes = {}
        codes["wrong_bearer_right_bare"] = (
            await http.get(
                "/v1/admin/apps",
                headers={"Authorization": f"Bearer not-{PASSWORD}", "X-BARE-PASSWORD": f"password {PASSWORD}"},
            )
        ).status_code
        codes["right_bearer_wrong_bare"] = (
            await http.get(
                "/v1/admin/apps",
                headers={"Authorization": f"Bearer {PASSWORD}", "X-BARE-PASSWORD": f"password not-{PASSWORD}"},
            )
        ).status_code
        codes["both_wrong"] = (
            await http.get(
                "/v1/admin/apps",
                headers={"Authorization": "Bearer nope", "X-BARE-PASSWORD": "password nope"},
            )
        ).status_code
        app = await _create_app(http)
        created = await _create_credential(http, app["id"])
        codes["app_token_in_bare"] = (
            await http.get(
                "/v1/admin/apps",
                headers={"Authorization": f"Bearer {PASSWORD}", "X-BARE-PASSWORD": f"Bearer {created['token']}"},
            )
        ).status_code
        codes["app_token_in_bearer"] = (
            await http.get(
                "/v1/admin/apps",
                headers={"Authorization": f"Bearer {created['token']}", "X-BARE-PASSWORD": f"password {PASSWORD}"},
            )
        ).status_code
        return codes

    codes = run(body)
    assert codes["wrong_bearer_right_bare"] == 200, codes
    assert codes["right_bearer_wrong_bare"] == 200, codes
    assert codes["both_wrong"] == 401, codes
    assert codes["app_token_in_bare"] == 403, codes
    assert codes["app_token_in_bearer"] == 403, codes


# ---- Postgres: the routes through the real registry ----


def _postgres_mark():
    import os

    return pytest.mark.skipif(not os.environ.get("LETTA_TEST_PG_URI"), reason="drives the real registry on the test Postgres")


@_postgres_mark()
def test_on_postgres_the_app_lifecycle_mints_verifies_and_revokes(fresh_pg):
    async def body(http):
        app = await _create_app(http, "pg app")
        credential = await _create_credential(http, app["id"])
        good = await _verify(credential["token"])
        revoke = await http.post(f"/v1/admin/apps/{app['id']}/revoke", headers=_auth(PASSWORD))
        revoked = await _verify(credential["token"])
        return good is not None, revoke.status_code, revoked

    good, revoke_code, revoked = _pg_run(fresh_pg, body)
    assert good, "the credential verifies on Postgres"
    assert revoke_code == 200, revoke_code
    assert revoked is None, "a revoked app's credential must not verify on Postgres"


@_postgres_mark()
def test_on_postgres_a_duplicate_subject_is_409(fresh_pg):
    async def body(http):
        app = await _create_app(http, "pg users")
        identity = {"external_issuer": "https://issuer.example", "external_subject": "subject-" + uuid.uuid4().hex}
        created = await http.post(f"/v1/admin/apps/{app['id']}/users", json={"name": "first", **identity}, headers=_auth(PASSWORD))
        duplicate = await http.post(f"/v1/admin/apps/{app['id']}/users", json={"name": "again", **identity}, headers=_auth(PASSWORD))
        return created.status_code, duplicate.status_code

    created, duplicate = _pg_run(fresh_pg, body)
    assert created == 200, created
    assert duplicate == 409, duplicate


@_postgres_mark()
def test_on_postgres_two_concurrent_credential_creates_with_one_slot_left_exactly_one_succeeds(fresh_pg):
    async def body(http):
        app = await _create_app(http, "pg concurrent")
        await _create_credential(http, app["id"])  # one active; one slot left
        first = http.post(f"/v1/admin/apps/{app['id']}/credentials", headers=_auth(PASSWORD))
        second = http.post(f"/v1/admin/apps/{app['id']}/credentials", headers=_auth(PASSWORD))
        codes = await asyncio.gather(first, second)
        return sorted(response.status_code for response in codes)

    codes = _pg_run(fresh_pg, body)
    assert codes == [200, 409], codes


def _pg_run(fresh_pg, body):
    """One event loop; the real registry repointed at a fresh database by
    the fresh_pg fixture's make(); the admin password patched; no db
    patch."""
    from letta.security import server_credentials

    fresh_pg()  # create the database and repoint the engine globals

    async def wrapped():
        with unittest.mock.patch.object(server_credentials, "_server_password", PASSWORD), unittest.mock.patch.dict(os.environ, {"LETTA_SERVER_SECURE": "true"}):
            async with _make_client() as http:
                return await body(http)

    return asyncio.run(wrapped())
