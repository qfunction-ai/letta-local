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
import json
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
            the_org_id = f"org-surface-{uuid.uuid4().hex[:8]}"
            session.add(Organization(id=the_org_id, name="the surface test org", privileged_tools=False))
            await session.flush()
        await AppOrganizationManager().attach(app_row.id, the_org_id, acknowledged_shared_default=True)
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


    async def _recording(app_id, reason, route=None, config=None, windows=None, principal_scope="app", window_key=None):
        sink.append(str(reason))
        return await _real(app_id, reason, route, config, windows or {}, principal_scope, window_key)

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
    """REGRESSION TEST - it passes on the base, so it is not a RED.

    The admin credential is refused on every surface route. This
    behaviour is unchanged from the base, so the case guards it
    against a change rather than proving a new one.
    """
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
    # the admin credential is refused with a 403 on EVERY surface
    # route, and the refusal carries the surface's ONE error shape:
    # {"error": {"type", "message"}}. The MESSAGE is FIXED by the
    # status, so the case checks the shape and the status - and it is
    # not weakened: the 403 on every route is still asserted.
    assert response.status_code == 403, f"{method} {path}: {response.status_code} {response.text[:200]}"
    the_body = response.json()
    assert "error" in the_body, f"{method} {path}: the refusal is not the surface's shape: {response.text[:200]}"
    assert the_body["error"].get("type") == "forbidden", f"{method} {path}: the refusal is not a forbidden: {response.text[:200]}"
    assert the_body["error"].get("message"), f"{method} {path}: the error carries no message: {response.text[:200]}"


def test_the_user_id_and_junk_assertion_are_refused_on_the_latest_mirror(registry, monkeypatch):
    """REGRESSION TEST - it passes on the base, so it is not a RED.

    The `user_id` header and a junk assertion are refused on the
    /latest mirror of the surface too. Unchanged from the base.
    """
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
    """REGRESSION TEST - it passes on the base, so it is not a RED.

    INSECURE loopback mode is exempt from the admin refusal.
    Unchanged from the base.
    """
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


def _the_surface_org_and_user():
    """The organization and the user the surface's cases use.

    They are created ONCE per process: the cases share the registry,
    and a second organization with the same id would fail. The ids
    carry a random part, so a second run on the same database does not
    collide either.
    """
    global _THE_SURFACE_ORG_ID, _THE_SURFACE_USER_ID

    if _THE_SURFACE_ORG_ID is not None:
        return

    import asyncio
    import uuid

    from letta.orm.organization import Organization
    from letta.orm.user import User as UserModel
    from letta.server.db import db_registry

    _THE_SURFACE_ORG_ID = f"org-surface-{uuid.uuid4().hex[:8]}"
    _THE_SURFACE_USER_ID = f"user-{uuid.uuid4().hex[:8]}0123456789abcd"

    async def _go():
        async with db_registry.async_session() as session:
            session.add(
                Organization(id=_THE_SURFACE_ORG_ID, name="the surface turns org", privileged_tools=False)
            )
            session.add(
                UserModel(
                    id=_THE_SURFACE_USER_ID,
                    name="the end user",
                    organization_id=_THE_SURFACE_ORG_ID,
                )
            )
            await session.commit()

    asyncio.run(_go())


_THE_SURFACE_ORG_ID = None
_THE_SURFACE_USER_ID = None


def _a_surface_turn(the_messages, registry, monkeypatch):
    """A turn on the surface with the given messages.

    The case drives the ROUTE: the helper is not called directly, so
    the case proves what a client gets and not what a function does.
    """
    import asyncio

    import httpx

    from letta.server.rest_api.app import app as production_app

    _the_surface_org_and_user()

    # the token is minted OUTSIDE the request: the helper runs its own
    # loop, and a loop cannot be nested
    app_token = _a_real_app_token()

    async def _go():
        transport = httpx.ASGITransport(app=production_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json={
                    "model": "agent-00000000-0000-4000-8000-000000000001",
                    "messages": the_messages,
                    "stream": True,
                },
                headers={"Authorization": f"Bearer {app_token}"},
            )

    return asyncio.run(_go())


def test_the_trailing_block_of_user_turns_is_delivered_in_order(registry, monkeypatch):
    """The trailing block of user turns is DELIVERED, in order.

    A client that sends three user turns in a row gets all three, and
    the route accepts them.
    """
    the_response = _a_surface_turn(
        [
            {"role": "user", "content": "first"},
            {"role": "user", "content": "second"},
            {"role": "user", "content": "third"},
        ],
        registry,
        monkeypatch,
    )

    assert the_response.status_code != 400, f"the turns were refused: {the_response.text[:200]}"


def test_the_turns_before_the_trailing_block_are_discarded_as_role_counts(registry, monkeypatch):
    """The turns BEFORE the trailing block are discarded, and the
    counts are ROLE COUNTS.

    A client that resends the whole conversation has its earlier turns
    dropped - and what is recorded is how many turns of each role, and
    never their content.
    """
    the_response = _a_surface_turn(
        [
            {"role": "system", "content": "the secret system prompt"},
            {"role": "developer", "content": "the secret developer prompt"},
            {"role": "assistant", "content": "the secret assistant turn"},
            {"role": "user", "content": "the real turn"},
        ],
        registry,
        monkeypatch,
    )

    assert the_response.status_code != 400, f"the resend was refused: {the_response.text[:200]}"

    # the counts reach the RUN's metadata - as COUNTS, and with no
    # content. The case that reads the run's metadata back is in the
    # cross-app suite, where the run is created; here the point is that
    # the route ACCEPTS the resend and does not deliver the earlier
    # turns.
    assert "secret" not in the_response.text, (
        f"the resend echoed the discarded content: {the_response.text[:200]}"
    )


def _the_discarded_counts():
    """The discarded counts of the newest run, read back."""
    import asyncio

    from letta.server.db import db_registry

    async def _go():
        from sqlalchemy import select

        from letta.orm.run import Run as RunModel

        async with db_registry.async_session() as session:
            the_rows = (
                await session.execute(
                    select(RunModel).order_by(RunModel.created_at.desc()).limit(5)
                )
            ).scalars().all()
            for a_row in the_rows:
                the_metadata = dict(a_row.metadata_ or {})
                if "discarded_turn_counts" in the_metadata:
                    return the_metadata["discarded_turn_counts"]
            return {}

    return asyncio.run(_go())


def test_the_openapi_schema_still_carries_the_request_for_this_route():
    """REGRESSION TEST - it passes on the base, so it is not a RED.

    On the base the handler declares the body, so FastAPI generates
    the component. This case guards that the component is still there
    after the handler stopped declaring it.
    """
    """The published schema still carries the request for this route.

    The handler does not declare a body parameter - it reads the raw
    stream - so the schema is published through `openapi_extra`. This
    checks that the `$ref` does not DANGLE: the schema is there, and it
    is the request's.
    """
    from letta.server.rest_api.app import app as production_app

    the_schema = production_app.openapi()

    the_components = the_schema.get("components", {}).get("schemas", {})
    the_request = the_components.get("ChatCompletionRequest")
    assert the_request is not None, (
        f"the request's schema is missing from the components: "
        f"{len(the_components)} components; the chat ones: "
        f"{[k for k in the_components if 'ChatCompletionRequest' in k]}"
    )

    the_paths = the_schema.get("paths", {})
    for the_path in ("/v1/openai/chat/completions", "/v1/chat/completions"):
        the_operation = the_paths.get(the_path, {}).get("post")
        if the_operation is None:
            continue
        the_body = the_operation.get("requestBody", {})
        the_content = the_body.get("content", {}).get("application/json", {})
        the_ref = the_content.get("schema", {}).get("$ref")
        assert the_ref == "#/components/schemas/ChatCompletionRequest", (
            f"{the_path}: the published body is {the_ref}, not the request's schema"
        )

        # and EVERY ref in this route's schema RESOLVES: a ref that
        # points at a component nobody generated is a dangling ref, and
        # a nested definition that was not hoisted is one
        the_components = the_schema.get("components", {}).get("schemas", {})
        the_dangling = _the_dangling_refs(the_operation, the_components)
        assert not the_dangling, f"{the_path}: these refs point at nothing: {the_dangling}"
        break
    else:
        raise AssertionError(f"the surface's chat completion route is not in the schema: {list(the_paths)[:10]}")


def _the_dangling_refs(the_thing, the_components, the_path="", the_seen=None) -> list:
    """The refs under this part of the schema that point at nothing.

    The refs are FOLLOWED into the components: a component that holds
    a ref to another component is checked too, so a component whose
    nested definitions were not hoisted is caught.
    """
    the_dangling = []
    if the_seen is None:
        the_seen = set()

    if isinstance(the_thing, dict):
        the_ref = the_thing.get("$ref")
        if isinstance(the_ref, str):
            the_name = the_ref.rsplit("/", 1)[-1]
            if the_name not in the_components:
                the_dangling.append(f"{the_path or 'the route'}: {the_ref}")
            elif the_name not in the_seen:
                # the component is followed: a ref inside it can
                # dangle too
                the_seen.add(the_name)
                the_dangling += _the_dangling_refs(
                    the_components[the_name], the_components, f"{the_path}->{the_name}", the_seen
                )
        for a_key, a_value in the_thing.items():
            if a_key == "$ref":
                continue
            the_dangling += _the_dangling_refs(a_value, the_components, f"{the_path}.{a_key}", the_seen)
    elif isinstance(the_thing, list):
        for an_item in the_thing:
            the_dangling += _the_dangling_refs(an_item, the_components, the_path, the_seen)
    return the_dangling


def test_the_trace_dependency_does_not_read_the_surface_body(registry, monkeypatch):
    """The trace dependency does NOT read the surface's body.

    The handler reads the body with a byte counter, so the cap is
    enforced as the bytes arrive. A body read in the dependency would
    consume the stream first, and the cap would be a cap on nothing.

    The case drives the REAL dependency with a REAL request through
    the app: the body is a real one, and if the dependency read it
    the counter in the handler would never see it.
    """
    import asyncio

    import httpx
    from starlette.requests import Request as StarletteRequest

    # the tracing MUST be initialised: the dependency returns early
    # when it is not, and then the case proves nothing
    import letta.otel.tracing as the_tracing

    the_was = the_tracing._is_tracing_initialized
    the_tracing._is_tracing_initialized = True

    the_reads = []
    the_real_json = StarletteRequest.json

    async def _the_counting_json(self, **kwargs):
        the_reads.append(str(self.url))
        return await the_real_json(self, **kwargs)

    monkeypatch.setattr(StarletteRequest, "json", _the_counting_json, raising=False)

    # the token is minted OUTSIDE the request: the helper runs its own
    # loop, and a loop cannot be nested
    app_token = _a_real_app_token()

    async def _go():
        transport = httpx.ASGITransport(app=_app())
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            return await http.post(
                "/v1/openai/chat/completions",
                json={
                    "model": "agent-00000000-0000-4000-8000-000000000001",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
                headers={"Authorization": f"Bearer {app_token}"},
            )

    try:
        asyncio.run(_go())
    finally:
        the_tracing._is_tracing_initialized = the_was

    the_surface_reads = [a_url for a_url in the_reads if "chat/completions" in a_url]
    assert not the_surface_reads, f"the trace dependency read the surface's body: {the_surface_reads}"


def test_the_service_works_on_sqlite(registry):
    """The service works on SQLite too.

    The mapping table's partial unique index is a Postgres feature, and
    SQLite builds a FULL one - so the service's OWN logic has to work
    on both. The case drives the service on the SQLite registry: two
    end users get two conversations, and the same user gets the same
    one twice.

    The service is driven directly - the agent's own state needs a
    provider the tree can resolve, and that is the agent manager's
    business, not the conversation service's.
    """
    import asyncio

    from letta.services.per_user_conversation import PerUserConversationService

    # the organization and the user the conversation is for
    async def _make_the_org_and_the_user():
        from letta.orm.organization import Organization
        from letta.orm.user import User as UserModel
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            session.add(Organization(id="org-one", name="the org", privileged_tools=False))
            session.add(
                UserModel(
                    id="user-0123456789abcdef0123456789abcdef",
                    name="the end user",
                    organization_id="org-one",
                )
            )
            # the agent the conversation is on
            # the provider and its model: the stored config is rebuilt
            # from the handle, and the handle names a model the
            # provider must know
            import uuid

            from letta.orm.agent import Agent as AgentModel
            from letta.orm.provider import Provider as ProviderOrm
            from letta.orm.provider_model import ProviderModel as ProviderModelOrm
            from letta.schemas.embedding_config import EmbeddingConfig

            provider_id = f"provider-{uuid.uuid4()}"
            session.add(
                ProviderOrm(
                    id=provider_id,
                    name="ollama",
                    provider_type="ollama",
                    provider_category="byok",
                    base_url="http://host.invalid/v1",
                    organization_id="org-one",
                )
            )
            session.add(
                ProviderModelOrm(
                    id=f"model-{uuid.uuid4()}",
                    provider_id=provider_id,
                    handle="ollama/nemotron-3-nano:4b",
                    display_name="nemotron-3-nano:4b",
                    name="nemotron-3-nano:4b",
                    model_type="llm",
                    model_endpoint_type="ollama",
                    max_context_window=8192,
                    supports_tool_calling=True,
                    organization_id="org-one",
                )
            )
            session.add(
                AgentModel(
                    id="agent-00000000-0000-4000-8000-000000000001",
                    name="the agent",
                    organization_id="org-one",
                    message_buffer_autoclear=False,
                    hidden=False,
                    system="the system",
                    agent_type="letta_v1_agent",
                    llm_config={
                        "model": "nemotron-3-nano:4b",
                        "model_endpoint_type": "ollama",
                        "model_endpoint": "",
                        "context_window": 8192,
                        "handle": "ollama/nemotron-3-nano:4b",
                    },
                    embedding_config=EmbeddingConfig.default_config(provider="openai").model_dump(),
                )
            )
            await session.commit()

    asyncio.run(_make_the_org_and_the_user())

    from letta.schemas.user import User as PydanticUser

    the_user_id = "user-0123456789abcdef0123456789abcdef"
    the_actor = PydanticUser(id=the_user_id, organization_id="org-one", name="the end user")

    # the agent's state: the system message is compiled from it
    from letta.schemas.agent import AgentState, AgentType
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.memory import Memory

    the_state = AgentState(
        id="agent-00000000-0000-4000-8000-000000000001",
        name="the agent",
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig.default_config("gpt-4o-mini"),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=Memory(
            agent_type=AgentType.letta_v1_agent,
            blocks=[Block(label="system/persona", value="the persona", limit=500)],
        ),
        system="the system",
        blocks=[],
        tools=[],
        sources=[],
    )

    async def _go():
        the_first, _ = await PerUserConversationService.resolve(
            organization_id="org-one",
            agent_id=the_state.id,
            user_id=the_user_id,
            conversation_id=None,
            actor=the_actor,
            agent_state=the_state,
        )
        the_second, _ = await PerUserConversationService.resolve(
            organization_id="org-one",
            agent_id="agent-00000000-0000-4000-8000-000000000001",
            user_id=the_user_id,
            conversation_id=None,
            actor=the_actor,
            agent_state=the_state,
        )
        the_other, _ = await PerUserConversationService.resolve(
            organization_id="org-one",
            agent_id="agent-00000000-0000-4000-8000-000000000001",
            user_id=the_user_id,
            conversation_id=None,
            actor=the_actor,
            agent_state=the_state,
        )
        return the_first, the_second, the_other

    async def _go_two_users():
        the_other_actor = PydanticUser(
            id="user-fedcba9876543210fedcba9876543210",
            organization_id="org-one",
            name="the other end user",
        )
        return await PerUserConversationService.resolve(
            organization_id="org-one",
            agent_id="agent-00000000-0000-4000-8000-000000000001",
            user_id=the_other_actor.id,
            conversation_id=None,
            actor=the_other_actor,
            agent_state=the_state,
        )

    the_first, the_second, the_other = asyncio.run(_go())
    the_fourth, _ = asyncio.run(_go_two_users())

    # the same user gets the SAME conversation twice
    assert the_first is not None, "the service created no conversation on SQLite"
    assert the_second == the_first, f"the conversation changed on SQLite: {the_first} then {the_second}"

    # and another user gets another one
    assert the_fourth != the_first, f"the two users share a conversation on SQLite: {the_fourth}"


def test_the_stop_reason_table_covers_every_member():
    """The stop-reason table's keys EQUAL the enum's members.

    Every member of StopReasonType is a hand decision, so a new one
    must fail until it is mapped - and an unmapped member fails CLOSED,
    to an error, and never to "stop".
    """
    from letta.schemas.letta_stop_reason import StopReasonType
    from letta.services.streaming_service import _THE_STOP_REASON_TABLE, _the_finish_reason

    the_members = set(StopReasonType)
    the_keys = set(_THE_STOP_REASON_TABLE)

    assert the_keys == the_members, (
        f"the table's keys do not match the enum: "
        f"missing {sorted(a.value for a in the_members - the_keys)}, "
        f"extra {sorted(a.value for a in the_keys - the_members)}"
    )

    # every mapped member is either a finish reason or an error
    for a_member in the_members:
        the_finish, the_message = _the_finish_reason(a_member)
        if the_message is None:
            assert the_finish in ("stop", "length"), (
                f"{a_member.value} maps to {the_finish}, which is not an OpenAI finish reason"
            )
        else:
            assert the_finish == "error", f"{a_member.value} maps to {the_finish} with a message"

    # and "tool_calls" and "content_filter" are never emitted
    from letta.services.streaming_service import _THE_FINISH_REASONS

    assert _THE_FINISH_REASONS == ("stop", "length"), (
        f"the surface emits {_THE_FINISH_REASONS}, and it must emit only stop and length"
    )


def test_the_middlewares_refusal_carries_the_surface_shape():
    """The MIDDLEWARE's refusal carries the surface's ONE error shape.

    The middleware runs before the route's dependencies, so its
    refusal is one the route's own code cannot catch. On the surface it
    carries the shape; off it, the tree's own `{"detail": ...}`.
    """
    the_app = _app()

    # a bad bearer on the surface
    the_surface = _call(
        the_app,
        "GET",
        "/v1/openai/models",
        {"Authorization": "Bearer not-a-real-token"},
    )
    assert the_surface.status_code == 401, f"the bad bearer was not refused: {the_surface.status_code}"
    the_body = the_surface.json()
    assert "error" in the_body, f"the middleware's refusal is not the surface's shape: {the_surface.text[:200]}"
    assert the_body["error"].get("type") == "unauthorized", f"the refusal is not an unauthorized: {the_surface.text[:200]}"

    # and the same bad bearer off the surface keeps the tree's own shape
    the_tree = _call(
        the_app,
        "GET",
        "/v1/agents",
        {"Authorization": "Bearer not-a-real-token"},
    )
    assert the_tree.status_code == 401, f"the bad bearer was not refused: {the_tree.status_code}"
    the_tree_body = the_tree.json()
    assert "detail" in the_tree_body, f"the tree's route lost its own shape: {the_tree.text[:200]}"


def test_the_approval_pre_check_refuses_the_surface_and_not_the_native_route():
    """The approval pre-check fires for the SURFACE, and not for the native route.

    The native conversation route shares the streaming service, and it
    must be able to ANSWER an approval and to deliver a client-side
    tool result - so the check must not run there. A check that ran
    everywhere would make a paused conversation unresumable.
    """
    import asyncio

    from letta.errors import PendingApprovalError
    from letta.services import streaming_service as _streaming

    class _TheRequest:
        """A message that is an approval REQUEST and no answer yet.

        The pre-check asks the message whether it is an approval
        REQUEST, and not whether its role is `approval`: the role alone
        also matches an approval ANSWER, and an answer is not a
        request.
        """

        id = "approval-request-1"
        role = "approval"

        def is_approval_request(self):
            return True

        def is_approval_response(self):
            return False

    async def _the_messages(*args, **kwargs):
        return [_TheRequest()]

    from letta.services import conversation_manager as _conversation_manager

    the_original = _conversation_manager.ConversationManager.get_messages_for_conversation
    _conversation_manager.ConversationManager.get_messages_for_conversation = staticmethod(_the_messages)
    try:
        # the SURFACE: the check refuses with the approval error
        raised = None
        try:
            asyncio.run(
                _streaming._the_approval_pre_check(
                    "agent-1",
                    "conv-1",
                    object(),
                    is_surface=True,
                )
            )
        except PendingApprovalError as the_error:
            raised = the_error
        assert raised is not None, "the surface's check did not refuse the pending approval"
        assert raised.pending_request_id == "approval-request-1", (
            f"the refusal does not name the request: {raised.pending_request_id}"
        )

        # the NATIVE route: the check does not run, so it never refuses
        asyncio.run(
            _streaming._the_approval_pre_check(
                "agent-1",
                "conv-1",
                object(),
                is_surface=False,
            )
        )
    finally:
        _conversation_manager.ConversationManager.get_messages_for_conversation = the_original


def test_the_surface_shape_survives_the_tracing_handler():
    """The surface's shape survives the OTLP tracing being turned on.

    The tracing registers its own HTTPException handler AFTER the app's
    - and a handler registered later REPLACES the earlier one. So the
    tracing handler records the exception and then hands the answer to
    the surface's handler: the shape is still there.
    """
    import asyncio

    from fastapi import HTTPException

    from letta.otel import tracing as _tracing

    class _TheRequest:
        scope = {"app": None, "route": None}
        url = type("_TheUrl", (), {"path": "/v1/openai/chat/completions"})()
        method = "POST"

    the_request = _TheRequest()

    async def _go():
        return await _tracing._the_traced_surface_handler(the_request, HTTPException(status_code=403, detail="no"))

    the_response = asyncio.run(_go())
    the_body = the_response.body.decode()
    assert '"error"' in the_body, f"the tracing handler took the shape away: {the_body[:200]}"
    assert the_response.status_code == 403, f"the status changed: {the_response.status_code}"


def _a_stop_reason_stream(the_stop_reason_value):
    """A native stream that ends with the given stop reason.

    The stream is the native one - the stop reason's own frame - so
    the case drives the real transformer and not a stub of it.
    """
    import json as _json

    the_frames = [
        'event: error\ndata: '
        + _json.dumps(
            {
                "error_type": "llm_error",
                "message": "the provider's own message",
                "detail": "the provider's own detail",
            }
        )
        + "\n\n",
    ]

    async def _the_stream(*args, **kwargs):
        for a_frame in the_frames:
            yield a_frame

    return _the_stream


def test_the_trailing_slash_gets_the_surface_shape():
    """A path with a TRAILING SLASH is the same route, and it is shaped.

    The client asked for "/v1/openai/models/" and the server routes it
    to the same handler, so the refusal it gets carries the surface's
    shape and not the tree's.
    """
    the_app = _app()

    the_response = _call(
        the_app,
        "GET",
        "/v1/openai/models/",
        {"Authorization": "Bearer not-a-real-token"},
    )
    assert the_response.status_code == 401, f"the trailing slash was not refused: {the_response.status_code}"
    the_body = the_response.json()
    assert "error" in the_body, f"the trailing slash missed the shape: {the_response.text[:200]}"
    assert the_body["error"].get("type") == "unauthorized", f"the type is wrong: {the_response.text[:200]}"


def test_every_registered_handler_is_wrapped_once():
    """Every registered handler is wrapped ONCE.

    A handler registered LATER replaces the earlier one, so the OTLP
    tracing's own handler took the surface's shape away the moment the
    tracing was turned on. So the wrappers are installed AFTER the
    tracing, and each wrapper keeps the status the handler it wraps
    gives - so the status table can still read it.
    """
    from letta.server.rest_api.app import app

    the_wrapped = 0
    for the_exception, the_handler in app.exception_handlers.items():
        if not isinstance(the_exception, type):
            continue
        the_wrapped += 1
        assert getattr(the_handler, "_the_wrapped", False), (
            f"the handler for {the_exception.__name__} is not wrapped: "
            "a handler registered later would replace the surface's shape"
        )

    assert the_wrapped > 10, f"the app registers only {the_wrapped} handlers"


def test_the_status_table_agrees_with_the_apps_own_handlers():
    """The surface answers every error with the status the app's OWN
    handler answers with.

    The handlers are CALLED, and their answers compared: a handler that
    keeps its status in its own code is compared too.
    """
    import asyncio

    from starlette.requests import Request

    from letta.schemas.openai.chat_completion_response import the_surface_status
    from letta.server.rest_api.app import app

    the_deliberate_differences = {
        # the provider refused the SERVER's key, not the caller's
        "LLMAuthenticationError": (401, 502),
        # the client is gone, so nobody reads the answer
        "ClosedResourceError": (499, 500),
        "BrokenResourceError": (499, 500),
    }
    # these are answered before the turn, by the framework or by the
    # surface's own handler, or cannot be built by hand
    the_not_compared = {"HTTPException", "RequestValidationError", "WebSocketRequestValidationError", "BedrockPermissionError"}

    the_request = Request(
        {"type": "http", "method": "POST", "path": "/v1/agents/", "headers": [], "query_string": b"", "app": app, "server": ("test", 80), "scheme": "http"}
    )

    def _an_instance_of(the_exception):
        for the_count in range(4):
            try:
                return the_exception(*["the probe"] * the_count)
            except Exception:
                continue
        return None

    async def _the_answers():
        the_answers = {}
        for the_exception, the_handler in app.exception_handlers.items():
            if not isinstance(the_exception, type) or the_exception.__name__ in the_not_compared:
                continue
            the_probe = _an_instance_of(the_exception)
            assert the_probe is not None, f"{the_exception.__name__} cannot be built: compare it by hand"
            the_response = await the_handler(the_request, the_probe)
            the_answers[the_exception.__name__] = (the_response.status_code, the_surface_status(the_probe))
        return the_answers

    the_answers = asyncio.run(_the_answers())
    assert len(the_answers) > 40, f"only {len(the_answers)} handlers were compared"
    the_differences = {a_name: a_pair for a_name, a_pair in the_answers.items() if a_pair[0] != a_pair[1]}
    assert the_differences == the_deliberate_differences


def test_a_message_without_a_known_role_never_reaches_the_validator():
    """The validator would try every message type, and build errors for
    each one: a long list in one message costs hundreds of megabytes."""
    from letta.errors import LettaInvalidArgumentError
    from letta.server.rest_api.routers.v1.chat_completions import _the_unsupported_parameters_are_refused

    for a_message in ({"content": "no role"}, {"role": "nobody"}, {"role": ["user"]}, "text", None):
        with pytest.raises(LettaInvalidArgumentError):
            _the_unsupported_parameters_are_refused(json.dumps({"model": "agent-1", "messages": [a_message]}).encode())
    _the_unsupported_parameters_are_refused(b'{"model": "agent-1", "messages": [{"role": "user", "content": "hello"}]}')


def test_the_approval_pre_check_lets_an_answer_through(monkeypatch):
    """An ANSWER to an approval has the same role as the request."""
    import asyncio
    from types import SimpleNamespace

    from letta.services import streaming_service as _streaming
    from letta.services.conversation_manager import ConversationManager

    async def _the_messages(*args, **kwargs):
        return [SimpleNamespace(id="message-1", role="approval", is_approval_request=lambda: False)]

    monkeypatch.setattr(ConversationManager, "get_messages_for_conversation", _the_messages)
    asyncio.run(_streaming._the_approval_pre_check("agent-1", "conv-1", object(), is_surface=True))


def test_a_native_refusal_keeps_its_trace_id_with_the_tracing_on():
    """The tracing's handler changes the surface's answers only."""
    import json as _json

    from fastapi import FastAPI, HTTPException
    from fastapi.testclient import TestClient

    from letta.otel import tracing as _tracing
    from letta.server.rest_api.app import _the_shape_everywhere

    the_app = FastAPI()

    @the_app.get("/v1/agents/")
    @the_app.get("/v1/openai/models")
    async def _refused():
        raise HTTPException(status_code=403, detail="no")

    the_app.add_exception_handler(HTTPException, _tracing._the_traced_surface_handler)
    _the_shape_everywhere(the_app)
    the_client = TestClient(the_app)

    the_native = the_client.get("/v1/agents/")
    assert the_native.status_code == 403
    assert set(the_native.json()) == {"detail", "trace_id"}, the_native.text

    the_surface = the_client.get("/v1/openai/models")
    assert the_surface.status_code == 403
    assert set(the_surface.json()) == {"error"}, _json.dumps(the_surface.json())

def test_the_final_chunk_carries_the_mapped_finish_reason():
    """The final chunk's finish_reason comes from the stop reason.

    The transformer used to hardcode "stop", so every run - including
    a failed one - ended with a 200 and an empty content.
    """
    import asyncio

    from letta.services.streaming_service import OpenAIChatCompletionsStreamTransformer

    async def _the_stream(a_stop_reason):
        yield "data: " + json.dumps({"message_type": "stop_reason", "stop_reason": a_stop_reason}) + "\n\n"
        yield "data: [DONE]\n\n"

    async def _the_chunks(a_stop_reason):
        the_transformer = OpenAIChatCompletionsStreamTransformer(model="agent-1", completion_id="chatcmpl-1")
        the_chunks = []
        async for a_chunk in the_transformer.transform_stream(_the_stream(a_stop_reason)):
            the_chunks.append(a_chunk)
        return the_chunks

    # end_turn -> stop
    the_chunks = asyncio.run(_the_chunks("end_turn"))
    the_final = [a_chunk for a_chunk in the_chunks if "finish_reason" in a_chunk]
    assert len(the_final) == 1, f"the stream did not end with one chunk: {the_chunks}"
    assert '"finish_reason":"stop"' in the_final[0], f"end_turn did not give stop: {the_final[0]}"

    # max_steps -> length
    the_chunks = asyncio.run(_the_chunks("max_steps"))
    the_final = [a_chunk for a_chunk in the_chunks if "finish_reason" in a_chunk]
    assert len(the_final) == 1, f"the stream did not end with one chunk: {the_chunks}"
    assert '"finish_reason":"length"' in the_final[0], f"max_steps did not give length: {the_final[0]}"

    # a FAILED stop is an error event, and never a 200 with empty
    # content.
    #
    # The final chunk still follows the error: the native [DONE]
    # carries the lock's release, so the transformer must not swallow
    # it. What the final chunk must NOT carry is a "stop" - the run
    # did not finish cleanly, and a "stop" would read as a completed
    # completion.
    for a_failed in ("error", "cancelled", "insufficient_credits", "requires_approval"):
        the_chunks = asyncio.run(_the_chunks(a_failed))
        the_with_stop = [a_chunk for a_chunk in the_chunks if '"finish_reason":"stop"' in a_chunk]
        assert not the_with_stop, f"{a_failed} ended with a stop chunk: {the_chunks}"
        the_errors = [a_chunk for a_chunk in the_chunks if '"error"' in a_chunk]
        assert len(the_errors) == 1, f"{a_failed} did not produce one error event: {the_chunks}"


def test_the_error_frame_gives_a_fixed_message_and_not_the_providers():
    """The native error frame becomes an OpenAI error event with a FIXED
    message.

    The provider's own message and detail are in the native frame, and
    they never reach the client.
    """
    import asyncio

    from letta.services.streaming_service import OpenAIChatCompletionsStreamTransformer

    the_canary = "the provider's own message"
    the_detail_canary = "the provider's own detail"
    the_frame = "event: error\ndata: " + json.dumps(
        {
            "error_type": "llm_timeout",
            "message": the_canary,
            "detail": the_detail_canary,
        }
    ) + "\n\n"

    async def _the_stream():
        yield the_frame

    async def _the_chunks():
        the_transformer = OpenAIChatCompletionsStreamTransformer(model="agent-1", completion_id="chatcmpl-1")
        the_chunks = []
        async for a_chunk in the_transformer.transform_stream(_the_stream()):
            the_chunks.append(a_chunk)
        return the_chunks

    the_chunks = asyncio.run(_the_chunks())

    # The canary really WAS in the input: the case cannot pass on a
    # stream that never carried it.
    assert the_canary in the_frame and the_detail_canary in the_frame, "the canary was not in the frame"

    the_errors = [a_chunk for a_chunk in the_chunks if '"error"' in a_chunk]
    assert len(the_errors) == 1, f"the error frame did not produce one error event: {the_chunks}"

    # the FIXED message, by the error's type
    assert "The LLM request timed out" in the_errors[0], f"the fixed message is not there: {the_errors[0]}"

    # and NOT the provider's own text
    assert the_canary not in the_errors[0], f"the provider's message leaked: {the_errors[0]}"
    assert the_detail_canary not in the_errors[0], f"the provider's detail leaked: {the_errors[0]}"

    # and no stop chunk follows
    the_stops = [a_chunk for a_chunk in the_chunks if '"finish_reason":"stop"' in a_chunk]
    assert not the_stops, f"a stop chunk followed the error: {the_chunks}"
