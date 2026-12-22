"""The OpenAI-compatible surface's route-level refusals.

The surface's routes are `/v1/openai/chat/completions`,
`/v1/openai/models` and `/v1/openai/models/{agent_id}`, with their
`/latest/openai/...` mirrors. Every route is `app` scope.

The refusals pinned here, each on EVERY route of the surface:

- the **admin credential is always refused with a 403**, including
  under LETTA_ADMIN_DATA_PLANE=allow;
- the **server password is refused** on the data plane.

The third refusal - an **app credential without the delegated
assertion gets a 401** - needs a real app credential bound to the app's
own registry, so it lives in the cross-app suite (which builds one).

The routes are exercised through the REAL app over ASGI, so the
middleware, the scope table and the dependencies all take part.
"""

import asyncio
import os
import uuid

import httpx
import pytest

# the production app module resolves its auth password AT IMPORT
# (random_password = resolve_server_password()), so the password is
# pinned here, at the import of THIS module, before any test can
# trigger the production import
# a made-up test password, built at run time: the value is never a
# real credential
PASSWORD = "test-" + uuid.uuid4().hex
os.environ.setdefault("LETTA_SERVER_PASSWORD", PASSWORD)
os.environ.setdefault("LETTA_ENCRYPTION_KEY", "openai-surface-routes-key-" + uuid.uuid4().hex)

SURFACE_ROUTES = [
    ("GET", "/v1/openai/models"),
    ("GET", "/v1/openai/models/agent-00000000-0000-4000-8000-000000000000"),
    ("POST", "/v1/openai/chat/completions"),
    ("GET", "/latest/openai/models"),
    ("GET", "/latest/openai/models/agent-00000000-0000-4000-8000-000000000000"),
    ("POST", "/latest/openai/chat/completions"),
]

# the placeholder path segment, mapped back to the route TEMPLATE
# (classify takes a template, not a concrete path)
_AGENT_ID = "agent-00000000-0000-4000-8000-000000000000"

def _a_real_app_token() -> str:
    """A real app credential, minted through the manager.

    The auth middleware resolves the bearer to an app principal, so
    the request has to carry a credential that EXISTS. An empty (or
    made-up) bearer is refused by the middleware before the surface's
    own rule runs, which would make the test pass on any tree.
    """
    import uuid

    from letta.orm.app_security_managers import AppCredentialManager, AppPrincipalManager

    async def _mint():
        from letta.orm.app_security_managers import AppOrganizationManager
        from letta.orm.organization import Organization
        from letta.server.db import db_registry

        app_row = await AppPrincipalManager().create("the surface test app")
        # the app needs an attached organization: a DETACHED app is
        # refused by the auth middleware (401) before the surface's own
        # rule runs, which would make the test prove nothing
        async with db_registry.async_session() as session:
            session.add(Organization(id="org-surface-test", name="the surface test org", privileged_tools=False))
            await session.flush()
        await AppOrganizationManager().attach(app_row.id, "org-surface-test", acknowledged_shared_default=False)
        token = "llapp_" + uuid.uuid4().hex[:8] + "_" + uuid.uuid4().hex
        await AppCredentialManager().create(app_row.id, token)
        return token

    return asyncio.run(_mint())


@pytest.fixture()
def registry():
    """The sqlite registry, so a real app credential can be minted.

    The shared rig's own fixture, unwrapped so this fixture can be
    the one that yields it.
    """
    from tests.security.test_opt_out_routes_real_registry import registry as _registry

    gen = _registry.__wrapped__()
    engine = next(gen)
    try:
        yield engine
    finally:
        try:
            next(gen)
        except StopIteration:
            pass


def _record_denial_reasons(monkeypatch, sink: list):
    """Record the reasons the auth denial path writes.

    The refusal says WHICH rule refused: the surface's own rule
    ("user_id_header_refused_on_openai_surface") or the general one.
    A request with a real app credential is refused by the surface's
    rule; a request with a bad bearer is refused by the middleware.
    """
    import letta.server.rest_api.dependencies as _deps

    _real = getattr(_deps, "_write_auth_denial_event", None)
    if _real is None:
        sink.append("NO_HELPER")
        return


    async def _recording(app_id, reason, route=None, config=None, windows=None):
        sink.append(str(reason))
        return await _real(app_id, reason, route, config, windows or {})

    monkeypatch.setattr(_deps, "_write_auth_denial_event", _recording, raising=False)


def _app():
    """The production app.

    The module-level singleton, so the identity map the scope table
    reads is the one built for THIS app - a second instance would have
    its own map, and the route template would not resolve.
    """
    from letta.server.rest_api.app import app as production_app

    return production_app


def _call(app, method, path, headers, body=None):
    async def _go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            if method == "GET":
                return await http.get(path, headers=headers)
            return await http.post(path, json=body if body is not None else {}, headers=headers)

    return asyncio.run(_go())


def _admin_headers():
    """The server password (the admin credential).

    The app resolves its password at import, so the test reads the
    value the app actually uses - another module may have pinned a
    different one before the app was built.
    """
    import os

    # the bare header carries the literal "password " prefix (the
    # middleware compares the whole header value)
    return {"X-BARE-PASSWORD": "password " + os.environ.get("LETTA_SERVER_PASSWORD", PASSWORD)}


@pytest.mark.parametrize("method,path", SURFACE_ROUTES)
def test_the_admin_credential_is_refused_on_every_route_of_the_surface(method, path, monkeypatch):
    """The admin credential is always refused with a 403 on this
    surface - including under LETTA_ADMIN_DATA_PLANE=allow.

    The default refusal already says "admin credential", so a test
    that runs with the default setting passes whether or not the new
    code is there. The setting is set to "allow" here, so the refusal
    has to come from the SURFACE's own rule.
    """
    from letta.settings import settings

    monkeypatch.setattr(settings, "admin_data_plane", "allow", raising=False)
    app = _app()

    from letta.server.rest_api.route_scopes import classify

    template = path.replace(_AGENT_ID, "{agent_id}")
    scope = classify(template)
    assert scope == "app", f"{template} is not app scope: {scope}"

    response = _call(app, method, path, _admin_headers())
    assert response.status_code == 403, f"{method} {path}: {response.status_code} {response.text[:200]}"
    assert "admin credential" in response.text.lower(), response.text[:200]


def test_the_user_id_and_junk_assertion_are_refused_on_the_latest_mirror(registry, monkeypatch):
    """The `user_id` header and a junk assertion are refused on the
    /latest mirror of the surface too.

    The surface's actor comes from a VERIFIED delegated assertion.
    The migration `user_id` header cannot produce one, so it is
    refused outright - on the /v1 paths AND on the /latest mirror -
    and a junk assertion header rides along with it to no effect.
    """
    app = _app()

    # A REAL app credential: the surface refuses an APP's request too,
    # but the refusal we assert here is about the missing assertion,
    # so the request must be a well-formed app request. An empty
    # bearer would be refused by the auth middleware (401) on any
    # tree, which would prove nothing.
    app_token = _a_real_app_token()

    routes = [
        ("GET", "/latest/openai/models"),
        ("GET", "/latest/openai/models/agent-00000000-0000-4000-8000-000000000000"),
        ("POST", "/latest/openai/chat/completions"),
    ]

    # The refusals must be the SURFACE's own rule, not the auth
    # middleware's: the surface refuses the `user_id` header and
    # records why, and the reason says which rule refused.
    reasons = []
    _record_denial_reasons(monkeypatch, reasons)

    failures = []
    for label, extra in (
        ("the user_id header alone", {"user_id": "user-00000000-0000-4000-8000-000000000000"}),
        (
            "the user_id header with a junk assertion",
            {
                "user_id": "user-00000000-0000-4000-8000-000000000000",
                "X-Letta-User-Assertion": "not-a-real-assertion",
            },
        ),
        ("a junk assertion alone", {"X-Letta-User-Assertion": "not-a-real-assertion"}),
    ):
        for method, path in routes:
            reasons.clear()
            headers = {"Authorization": f"Bearer {app_token}", **extra}
            response = _call(app, method, path, headers)
            if response.status_code != 401:
                failures.append(f"{label}: {method} {path}: {response.status_code} not 401: {response.text[:200]}")
                continue
            # the request carried a REAL app credential, so the 401 is
            # the surface's own refusal - and it says so
            if not any("_on_openai_surface" in reason for reason in reasons):
                failures.append(
                    f"{label}: {method} {path}: the refusal was not the surface's own rule: {reasons}"
                )


    assert not failures, "\n" + "\n".join(failures)


def test_the_insecure_mode_is_exempt_from_the_admin_refusal():
    """INSECURE loopback mode (LETTA_SERVER_SECURE=false) is exempt
    from the surface's admin refusal.

    In that mode there is no password at all and every request is the
    admin - the mode is already unauthenticated by design, so the
    refusal would break the local development mode without adding
    anything. This is the other side of the refusal's two sides: the
    SECURE mode refuses, the INSECURE mode does not.

    The REAL dependency decides: a lambda that restates the
    condition proves nothing about the code that runs.
    """
    import asyncio

    from letta.server.rest_api.principal import Principal, enforce_principal

    async def _refused(principal):
        """The dependency's own answer, through the real code.

        The dependency reads the principal from the request and the
        route's template from the app's identity map, so the REAL
        request goes through: a lambda that restates the condition
        proves nothing about the code that runs.
        """
        from starlette.requests import Request

        app = _app()

        # the route the request matched is in the scope, so the
        # template resolves from the identity map
        template = "/v1/openai/models"
        scope = {
            "type": "http",
            "method": "GET",
            "path": template,
            "raw_path": template.encode(),
            "root_path": "",
            "scheme": "http",
            "query_string": b"",
            "headers": [],
            "app": app,
            "state": {"principal": principal},
            "route": _the_route(app, template),
        }
        request = Request(scope)
        try:
            await enforce_principal(request)
        except Exception as e:
            return getattr(e, "status_code", None), str(e)
        return None, "the request was not refused"

    def _the_route(app, template):
        """The route object the identity map holds for the template.

        The map is keyed by the route object, and the lookup checks
        that the stored route IS the request's route - so the request
        carries the same object the map has.
        """
        from letta.server.rest_api.route_scopes import build_route_identity_map

        identity_map = build_route_identity_map(app)
        for entries in identity_map.values():
            for stored_route, stored_template in entries:
                if stored_template == template:
                    return stored_route
        raise AssertionError(f"the identity map has no route for {template}")

    secure_status, secure_detail = asyncio.run(_refused(Principal(kind="admin")))
    assert secure_status == 403, f"the secure admin was not refused with a 403: {secure_status} {secure_detail}"

    insecure_status, insecure_detail = asyncio.run(_refused(Principal(kind="admin", insecure=True)))
    assert insecure_status != 403, f"the insecure admin was refused with a 403: {insecure_detail}"


def test_the_surface_rows_are_app_scope_and_the_mirrors_classify():
    """The scope rows exist for every route of the surface, and the
    /latest mirrors classify to the same scope."""
    from letta.server.rest_api.route_scopes import ROUTE_SCOPES, classify

    for path in (
        "/v1/openai/chat/completions",
        "/v1/openai/models",
        "/v1/openai/models/{agent_id}",
    ):
        assert ROUTE_SCOPES.get(path) == "app", f"{path} is not app scope: {ROUTE_SCOPES.get(path)}"

    for mirror in (
        "/latest/openai/chat/completions",
        "/latest/openai/models",
        "/latest/openai/models/{agent_id}",
    ):
        assert classify(mirror) == "app", f"{mirror} does not classify to app scope"


def test_the_duplicate_registration_is_gone():
    """The chat-completions router was registered twice; it is not any
    more."""
    from letta.server.rest_api.route_scopes import route_templates

    app = _app()
    templates = [template for _route, _methods, template in route_templates(app)]
    assert templates.count("/v1/openai/chat/completions") == 1, (
        f"the chat-completions route is registered {templates.count('/v1/openai/chat/completions')} times"
    )


# ---------------------------------------------------------------------------
# The surface's conversation: the header, and the fixed 404.
# ---------------------------------------------------------------------------


def _the_surface_app():
    from letta.server.rest_api.app import app as production_app

    return production_app


def _a_surface_turn(monkeypatch, the_conversation_id=None, the_agent_id="agent-00000000-0000-4000-8000-000000000001"):
    """A chat-completions turn on the surface, with the header.

    The route's own resolution is driven: the per-user conversation
    service is replaced by a stub that records what it was asked and
    answers with the conversation the test wants.
    """
    import letta.services.per_user_conversation as _per_user

    asked = {}

    class _TheService:
        @staticmethod
        async def resolve(organization_id, agent_id, user_id, conversation_id, actor=None, agent_state=None):
            asked["organization_id"] = organization_id
            asked["agent_id"] = agent_id
            asked["user_id"] = user_id
            asked["conversation_id"] = conversation_id
            return the_conversation_id or "conv-00000000-0000-4000-8000-000000000002", False

    monkeypatch.setattr(_per_user, "PerUserConversationService", _TheService)
    return asked


def test_the_surface_names_the_conversation_the_header_carries(registry, monkeypatch):
    """The header's conversation is the one the turn is on.

    The header is read ONLY from the header - the body cannot name a
    conversation - and the resolved conversation is the one the run
    and the lock use.
    """
    import asyncio

    import httpx

    asked = _a_surface_turn(monkeypatch, the_conversation_id="conv-00000000-0000-4000-8000-000000000009")
    app_token = _a_real_app_token()

    async def _go():
        transport = httpx.ASGITransport(app=_the_surface_app())
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json={
                    "model": "agent-00000000-0000-4000-8000-000000000001",
                    "messages": [{"role": "user", "content": "hello"}],
                },
                headers={
                    "Authorization": f"Bearer {app_token}",
                    "X-Letta-Conversation-Id": "conv-00000000-0000-4000-8000-000000000009",
                },
            )

    response = asyncio.run(_go())

    # the service was asked for the header's conversation
    assert asked.get("conversation_id") == "conv-00000000-0000-4000-8000-000000000009", (
        f"the route did not ask for the header's conversation: {asked}"
    )
    # and the answer is NOT the fixed 404 - the header named a
    # conversation the caller may name
    assert response.status_code != 404, f"a namable conversation was refused: {response.text[:200]}"


def test_a_header_the_caller_may_not_name_is_one_fixed_404(registry, monkeypatch):
    """Every header failure is ONE fixed 404.

    The service raises one exception for every failure - a wrong
    shape, another user's conversation, another organization's, a
    deleted one, one on another agent - so the answer is the same
    404 with the same body, and it says nothing about what exists.
    """
    import asyncio

    import httpx

    import letta.services.per_user_conversation as _per_user

    class _TheService:
        @staticmethod
        async def resolve(organization_id, agent_id, user_id, conversation_id, actor=None, agent_state=None):
            raise _per_user.ConversationNotFound()

    monkeypatch.setattr(_per_user, "PerUserConversationService", _TheService)
    app_token = _a_real_app_token()

    async def _go():
        transport = httpx.ASGITransport(app=_the_surface_app())
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json={
                    "model": "agent-00000000-0000-4000-8000-000000000001",
                    "messages": [{"role": "user", "content": "hello"}],
                },
                headers={
                    "Authorization": f"Bearer {app_token}",
                    "X-Letta-Conversation-Id": "conv-00000000-0000-4000-8000-00000000000f",
                },
            )

    response = asyncio.run(_go())

    assert response.status_code == 404, f"the answer was {response.status_code}: {response.text[:200]}"
    # and the body is the FIXED one - it does not carry the query
    # conditions the way the tree's NoResultFound does
    assert "conversation not found" in response.text.lower(), f"the body is not the fixed one: {response.text[:200]}"
    assert "organization_id" not in response.text, f"the body carries the query conditions: {response.text[:300]}"
    assert "user_id" not in response.text, f"the body carries the query conditions: {response.text[:300]}"
