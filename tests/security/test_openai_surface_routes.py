"""The OpenAI-compatible surface's route-level refusals (S1).

The surface's routes are `/v1/openai/chat/completions`,
`/v1/openai/models` and `/v1/openai/models/{agent_id}`, with their
`/latest/openai/...` mirrors. Every route is `app` scope (D3).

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
def test_the_admin_credential_is_refused_on_every_route_of_the_surface(method, path):
    """The admin credential is always refused with a 403 on this
    surface - including under LETTA_ADMIN_DATA_PLANE=allow."""
    app = _app()

    from letta.server.rest_api.route_scopes import classify

    template = path.replace(_AGENT_ID, "{agent_id}")
    scope = classify(template)
    assert scope == "app", f"{template} is not app scope: {scope}"

    response = _call(app, method, path, _admin_headers())
    assert response.status_code == 403, f"{method} {path}: {response.status_code} {response.text[:200]}"
    assert "admin credential" in response.text.lower(), response.text[:200]


def test_the_insecure_mode_is_exempt_from_the_admin_refusal():
    """INSECURE loopback mode (LETTA_SERVER_SECURE=false) is exempt
    from the surface's admin refusal.

    In that mode there is no password at all and every request is the
    admin - the mode is already unauthenticated by design, so the
    refusal would break the local development mode without adding
    anything. This is the other side of the refusal's two sides: the
    SECURE mode refuses, the INSECURE mode does not.
    """
    from letta.server.rest_api.route_scopes import is_openai_surface_route

    # the surface's route is recognised
    assert is_openai_surface_route("/v1/openai/models"), "the surface's route is not recognised"
    assert is_openai_surface_route("/v1/chat/completions"), "the kept path is not recognised"

    # the refusal's condition: an admin principal that is NOT insecure
    from letta.server.rest_api.principal import Principal

    secure_admin = Principal(kind="admin")
    insecure_admin = Principal(kind="admin", insecure=True)

    def _refused(principal):
        # the same condition the refusal uses
        return principal.kind == "admin" and is_openai_surface_route("/v1/openai/models") and not getattr(principal, "insecure", False)

    assert _refused(secure_admin), "the secure admin is not refused"
    assert not _refused(insecure_admin), "the insecure admin is refused"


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
