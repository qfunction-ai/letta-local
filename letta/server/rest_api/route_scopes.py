"""The route-scope registry: every API route has exactly one scope.

Keyed by the route's /v1 path template (the /latest mirrors normalize to
their /v1 entry, so they inherit the scope). Scopes:

- public: any principal, including none (exactly the middleware's
  PUBLIC_PATHS routes: health, ready, the MCP OAuth callback);
- admin: the admin principal only (an app principal gets 403);
- app and app_no_user: an app principal passes, and the actor is
  resolved through get_headers (the app's own user, or the app-context
  actor for an app_no_user route without a user header). The admin
  principal passes too, but the server password is refused on a
  data-plane route unless LETTA_ADMIN_DATA_PLANE says otherwise.
  app_no_user routes must be GET/HEAD only (a non-GET method there is
  a registry error the completeness test catches);
- unclassified (no entry): 403 for everyone, admin included - fail
  closed so a new router cannot silently inherit an access level.

Mounts that are not API routes (static files) have no matched route and
stay admin-only in the enforcement dependency.
"""


# ---- the one derivation: every reader of a route template goes through here ----
#
# route_templates() is OUR wrapper (FastAPI's own iter_route_contexts()
# arrives with the 0.137+ bump and takes over inside it). On FastAPI
# <=0.136 the included routers merge prefixes, so each APIRoute's own
# path IS the full template the registry is keyed by.
import logging
from typing import Dict
from weakref import WeakKeyDictionary

logger = logging.getLogger(__name__)

_ROUTE_IDENTITY_MAPS = WeakKeyDictionary()


def route_templates(app):
    """Yield (route_object, methods_set, full_template) for every API
    route mounted on the app. The template is the full registered path
    (/v1, /latest, /v1/admin prefixes included).

    FastAPI 0.137+ nests included routers instead of merging prefixes,
    so the flat app.routes walk loses the /v1 prefix; FastAPI's own
    iter_route_contexts() resolves the nesting. (On FastAPI <=0.136 the
    old flat walk was equivalent.)"""
    from fastapi.routing import iter_route_contexts


    for context in iter_route_contexts(app.routes):
        route = context.route
        # FastAPI 0.137+ nests included routers: context.route's path is
        # router-relative, and the FULL registered path lives on the
        # inner _route_context. RouteContext exposes no public field for
        # it (only `route` and `_route_context`) through fastapi 0.168.1
        # — keep this private read and let the fixture-set test guard it:
        # any FastAPI drift fails that test loudly.
        inner = getattr(context, "_route_context", None)
        path = getattr(inner, "path", None) or getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if path and methods:
            yield route, set(methods), path


def build_route_identity_map(app) -> dict:
    """Route object -> full template, built once per app from
    route_templates(). Enforcement, classify's callers, tracing and
    metrics all read this map; a route missing from it fails closed."""
    existing = _ROUTE_IDENTITY_MAPS.get(app)
    if existing is not None:
        return existing
    # Starlette Route objects define __eq__ without __hash__, so the
    # map is keyed by object identity; the value carries the route
    # object itself and the lookup checks `stored is route` so a
    # recycled id can never match a different object. Under 0.137+
    # nesting the SAME route object serves several mounts (/v1 and
    # /latest wrap one source router), so every mount's template is
    # kept and the lookup picks by the request's actual path. The
    # WeakKeyDictionary on the app drops the whole map (and its strong
    # references) with the app.
    m = {}
    for route_obj, _methods, template in route_templates(app):
        m.setdefault(id(route_obj), []).append((route_obj, template))
    # the prefix pick at lookup time must never decide ACCESS: verify
    # that every template registered for one route object classifies to
    # the same scope (after the /latest -> /v1 normalization — the
    # /latest mirrors inherit the /v1 scope by design). A mismatch means
    # one route object serves mounts with different access levels, and
    # the request-path prefix pick could hand an app principal an admin
    # template: refuse to start.
    for route_obj, entries in m.items():
        scopes = {classify(template) for _obj, template in entries}
        if len(scopes) > 1:
            templates = sorted(template for _obj, template in entries)
            raise RuntimeError(
                f"the route-scope registry is inconsistent: one route object serves mounts with different access scopes "
                f"({sorted(s for s in scopes if s)}); templates: {templates}. "
                f"Every mount sharing a route object must classify to the same scope."
            )
    _ROUTE_IDENTITY_MAPS[app] = m
    return m


# The OpenAI-compatible surface's routes (and their /latest mirrors).
# The admin credential is refused on them, and the delegated assertion is
# required on them: the surface is app scope WITH delegated identity, so
# neither the deployment-wide admin credential nor the synthetic
# app-context actor is one of its principals.
#
# The decision is made from the route TEMPLATE (the identity map), never
# from the raw request path - a raw path is what an attacker controls.
OPENAI_SURFACE_ROUTE_PREFIXES = ("/v1/openai/",)


def is_openai_surface_template(path_template: "str | None") -> bool:
    """Whether the route TEMPLATE is one of the OpenAI-compatible
    surface's own routes (and their /latest mirrors).

    The template comes from the app's identity map, so it is the route
    the request matched - not a string from the request.
    """
    if not path_template:
        return False
    if path_template.startswith("/latest/"):
        path_template = "/v1/" + path_template[len("/latest/") :]
    return path_template.startswith(OPENAI_SURFACE_ROUTE_PREFIXES)


# The kept legacy path: it runs the same handler as the surface's chat
# completion, so the same refusals apply to it.
OPENAI_SURFACE_KEPT_ROUTES = frozenset({"/v1/chat/completions"})


def is_openai_surface_route(path_template: "str | None") -> bool:
    """Whether the route template belongs to the OpenAI-compatible
    surface - the surface's own routes and the kept legacy path.

    A path with a TRAILING SLASH is the same route: the client asked
    for "/v1/openai/models/" and the server routes it to the same
    handler. So the refusal it gets carries the surface's shape and
    not the tree's.
    """
    if not path_template:
        return False
    if path_template != "/" and path_template.endswith("/"):
        path_template = path_template[:-1]
    if is_openai_surface_template(path_template):
        return True
    if path_template.startswith("/latest/"):
        normalised = "/v1/" + path_template[len("/latest/") :]
    else:
        normalised = path_template
    return normalised in OPENAI_SURFACE_KEPT_ROUTES




def _entries_for_a_redirect(m: dict, request_path: str, method: str | None = None) -> list:
    """The map's entries for the route a REDIRECT points at.

    Starlette registers a redirect for the slash-less form of a route
    ("/v1/agents" -> "/v1/agents/"). The redirect is not a registered
    API route, so the map has no entry for it - but the route it
    redirects to IS in the map, and the request runs that route. So the
    redirect resolves to it, and the request is classified by the route
    it will run.

    The candidate comes from the REQUEST's path, not from the route
    object's: under FastAPI 0.137+ nesting a route object's path is
    router-relative ("/agents"), while the map's templates are the
    full registered paths ("/v1/agents/").

    The METHOD is checked too: a redirect answers the slash-less form
    of a path, not a method that no route serves. So a GET on a path
    that only POST serves is NOT a redirect - it is refused.
    """
    if not request_path:
        return []
    # The route the redirect names is the OTHER trailing-slash form:
    # "/v1/agents" redirects to "/v1/agents/" and "/v1/agents/"
    # redirects to "/v1/agents". Which form is registered depends on
    # the router, so BOTH are tried.
    candidates = {request_path, request_path + "/"}
    if request_path.endswith("/"):
        candidates.add(request_path[:-1])
    else:
        candidates.add(request_path + "/")
    # the routes for the candidate templates, gathered across the
    # whole map: a template is served by SEVERAL routes ("/v1/tools/
    # {tool_id}" by DELETE, by GET and by PATCH), and the method is
    # checked against all of them
    for candidate in candidates:
        routes = [(route, template) for entries in m.values() for route, template in entries if template == candidate]
        if not routes:
            continue
        if method is not None and not _the_method_is_served(routes, method):
            # the path is served by another method: this is not a
            # redirect, it is a method no route serves
            continue
        return routes[:1]
    return []


def _the_method_is_served(routes, method: str) -> bool:
    """Whether the template is served by the method.

    A template can be served by SEVERAL routes - "/v1/tools/{tool_id}"
    by DELETE, by GET and by PATCH - so the method is checked against
    all of them: the template is served if ANY of its routes serves
    the method. A route with no methods of its own serves every
    method (the request is refused later by the route's own handling).
    """
    wanted = method.upper()
    for stored_route, _stored_template in routes:
        methods = getattr(stored_route, "methods", None)
        if not methods:
            return True
        if wanted in {str(m).upper() for m in methods}:
            return True
    return False



class _TheWalkRefused(Exception):
    """The walk REFUSED: it cannot name the route.

    It is raised, not returned, so the caller cannot fall through to
    the redirect classification - which classifies by the literal
    path, and would answer with a route that did not run.
    """


def _the_matched_template(request, app, m: dict) -> "str | None":
    """The template of the route the request will RUN.

    Starlette dispatches by walking the router's routes IN ORDER and
    taking the first route whose match is FULL - and a FULL match
    checks the METHOD too. So the route that runs is not the one the
    path most resembles: "POST /v1/tools/run" runs the admin handler,
    even though "DELETE /v1/tools/{tool_id}" is registered first and
    the path resembles it.

    FastAPI 0.137+ nests the included routers in an `_IncludedRouter`,
    and THAT is what dispatches: its own match walks the candidates in
    order and picks the first FULL match. So the walk below asks each
    included router which route it selects, and takes the template
    from the effective context it hands back - the context's path is
    the FULL registered path ("/v1/agents/{agent_id}").

    Never the request's path: the path does not name the route - the
    first route that matches does.

    The template must be in the identity map: a route the map does
    not know is refused, even when another template resembles it.

    None means no route matched FULL, or the map does not hold it:
    the request is refused.
    """
    from starlette.routing import Match

    scope = request.scope

    for candidate in getattr(app, "routes", []) or []:
        # an INCLUDED router (FastAPI 0.137+ nests the included routers
        # in one): it dispatches to the route inside it, so its own
        # match is asked which route it selects
        inner = getattr(candidate, "_match", None)
        if inner is not None:
            # A router that RAISES is the one that might have
            # dispatched the request, so the walk REFUSES: it does not
            # move on to a later candidate and answer with a route
            # that did not run.
            inner_match, _child_scope, route, context = inner(scope)
            if inner_match == Match.FULL:
                if route is None:
                    # a FULL match with NO route object: the router
                    # selected something, and the walk cannot name it.
                    # It REFUSES - it does not skip to a later
                    # candidate and answer with a route that did not
                    # run.
                    logger.warning("a route matched fully but has no route object; failing closed")
                    raise _TheWalkRefused("a route matched fully but has no route object")
                return _the_map_template(m, getattr(context, "path", None), route)
            continue

        # a plain route
        match, _child_scope = candidate.matches(scope)
        if match == Match.FULL:
            return _the_map_template(m, getattr(candidate, "path", None), candidate)

    return None


def _the_map_template(m: dict, template, route) -> "str | None":
    """The map's template for a dispatched route.

    The map holds the FULL registered path of every route, and one
    route object can serve several mounts (/v1 and /latest), so an
    entry is a LIST of (route, template) pairs. The dispatched route
    is the ORIGINAL route object; the map's key is the route the
    identity map was built from. So the template is found by the
    template the dispatch reports, and the map must hold it - a route
    the map does not know is refused.
    """
    if not template:
        return None
    for entries in m.values():
        for _stored_route, stored_template in entries:
            if stored_template == template:
                return stored_template
    return None


def request_route_template(request) -> "str | None":
    """The full template of the route that matched THIS request, from
    the app's identity map. None means the route is unknown to the map:
    the caller must fail closed (403), never classify by
    request.url.path."""
    route = request.scope.get("route")
    app = request.scope.get("app")
    if app is None:
        # no app in scope: nothing proves which route this is — fail
        # closed like every other miss
        logger.warning(f"no app in scope for route {type(route).__name__}; failing closed")
        return None
    # None is not weakref-able, and a request always carries its app
    try:
        m = _ROUTE_IDENTITY_MAPS.get(app)
    except TypeError:
        m = None
    if m is None:
        # an app that did not build its map at startup (the test apps)
        # gets the same once-per-app build lazily
        try:
            m = build_route_identity_map(app)
        except TypeError:
            m = None
    if m is None:
        logger.warning(f"no identity map could be built for route {type(route).__name__}; failing closed")
        return None
    entries = m.get(id(route)) if route is not None else []
    if not entries:
        # The request matched a NESTED route: under FastAPI 0.137+
        # nesting the inner route does not set scope["route"], so the
        # scope carries no route object.
        #
        # The route is then resolved the way Starlette DISPATCHES it:
        # the router's routes are walked IN ORDER, recursing into the
        # mounts, and the first route whose match is FULL (which
        # checks the METHOD too) is the route that will run. Its map
        # entry is the answer. Never the request's path: the path does
        # not name the route - the first route that matches does, and
        # "POST /v1/tools/run" matches the ADMIN handler while
        # "DELETE /v1/tools/{tool_id}" is registered first.
        try:
            template = _the_matched_template(request, app, m)
        except _TheWalkRefused:
            # the walk REFUSED: it cannot name the route, so the
            # request is refused. It does NOT fall through to the
            # redirect classification below - that one classifies by
            # the literal path and would answer with a route that did
            # not run.
            logger.warning("the route walk refused; failing closed")
            return None
        if template is not None:
            return template
    if not entries:
        # The request matched no route, or matched a REDIRECT route.
        # Starlette answers the slash-less form of a route with a
        # redirect ("/v1/agents" -> "/v1/agents/"), and that redirect
        # is not a registered API route, so the map has no entry for
        # it.
        #
        # The route it points at IS in the map, and the request runs
        # that route. So the redirect resolves to it, and the request
        # is classified by the route it will run - a slash-less
        # request is REDIRECTED instead of refused.
        entries = _entries_for_a_redirect(m, str(request.url.path), method=str(request.scope.get("method") or "") or None)
    if not entries:
        # the route exists but the map does not know it: refuse
        logger.warning(f"route {type(route).__name__} is not in the identity map; failing closed")
        return None
    if len(entries) == 1:
        stored_route, template = entries[0]
    else:
        # the same route object serves several mounts (/v1 and /latest
        # wrap one source router): pick the mount the actual request
        # path came through by its fixed (parameter-free) prefix
        request_path = str(request.url.path)
        best = None
        for stored_route, template in entries:
            fixed = template.split("{")[0]
            if request_path.startswith(fixed) and (best is None or len(fixed) > len(best[1].split("{")[0])):
                best = (stored_route, template)
        if best is None:
            logger.warning(f"no mount matches the request path for route {type(route).__name__}; failing closed")
            return None
        stored_route, template = best
    if stored_route is not route:
        # an id collision: refuse rather than classify a stranger
        logger.warning(f"identity-map collision for route {type(route).__name__}; failing closed")
        return None
    return template



SCOPE_PUBLIC = "public"
SCOPE_ADMIN = "admin"
SCOPE_APP = "app"
SCOPE_APP_NO_USER = "app_no_user"


ROUTE_SCOPES: Dict[str, str] = {
    "/": "admin",
    "/docs": "admin",
    "/v1/admin/orgs/": "admin",
    "/v1/admin/users/": "admin",
    "/docs/oauth2-redirect": "admin",
    "/openapi.json": "admin",
    "/redoc": "admin",
    "/v1/_internal_agents/count": "admin",
    "/v1/_internal_agents/{agent_id}/core-memory/blocks/{block_label}": "admin",
    "/v1/_internal_blocks/": "admin",
    "/v1/_internal_blocks/{block_id}": "admin",
    "/v1/_internal_blocks/{block_id}/agents": "admin",
    "/v1/_internal_runs/": "admin",
    "/v1/_internal_search/cache-warm": "admin",
    "/v1/_internal_templates/agents": "admin",
    "/v1/_internal_templates/blocks": "admin",
    "/v1/_internal_templates/blocks/batch": "admin",
    "/v1/_internal_templates/deployment/{deployment_id}": "admin",
    "/v1/_internal_templates/groups": "admin",
    "/v1/admin/apps": "admin",
    "/v1/admin/posture": "admin",
    "/v1/admin/apps/{app_id}": "admin",
    "/v1/admin/apps/{app_id}/credentials": "admin",
    "/v1/admin/apps/{app_id}/identity": "admin",
    "/v1/admin/apps/{app_id}/credentials/{credential_id}/revoke": "admin",
    "/v1/admin/apps/{app_id}/organizations": "admin",
    "/v1/admin/apps/{app_id}/organizations/{organization_id}": "admin",
    "/v1/admin/apps/{app_id}/revoke": "admin",
    "/v1/admin/apps/{app_id}/users": "admin",
    "/v1/admin/apps/{app_id}/users/{user_id}": "admin",
    "/v1/admin/tools/{tool_id}/network-grant": "admin",
    "/v1/agents/": "app",
    "/v1/agents/count": "app",
    "/v1/agents/import": "app",
    "/v1/agents/messages/search": "app",
    "/v1/agents/{agent_id}": "app",
    "/v1/agents/{agent_id}/archival-memory": "app",
    "/v1/agents/{agent_id}/archival-memory/search": "app",
    "/v1/agents/{agent_id}/archival-memory/{memory_id}": "app",
    "/v1/agents/{agent_id}/archives/attach/{archive_id}": "app",
    "/v1/agents/{agent_id}/archives/detach/{archive_id}": "app",
    "/v1/agents/{agent_id}/context": "app",
    "/v1/agents/{agent_id}/core-memory": "app",
    "/v1/agents/{agent_id}/core-memory/blocks": "app",
    "/v1/agents/{agent_id}/core-memory/blocks/attach/{block_id}": "app",
    "/v1/agents/{agent_id}/core-memory/blocks/detach/{block_id}": "app",
    "/v1/agents/{agent_id}/core-memory/blocks/{block_label}": "app",
    "/v1/agents/{agent_id}/export": "app",
    "/v1/agents/{agent_id}/files": "app",
    "/v1/agents/{agent_id}/files/close-all": "app",
    "/v1/agents/{agent_id}/files/{file_id}/close": "app",
    "/v1/agents/{agent_id}/files/{file_id}/open": "app",
    "/v1/agents/{agent_id}/files/{path:path}": "app",
    "/v1/agents/{agent_id}/folders": "app",
    "/v1/agents/{agent_id}/folders/attach/{folder_id}": "app",
    "/v1/agents/{agent_id}/folders/detach/{folder_id}": "app",
    "/v1/agents/{agent_id}/generate": "app",
    "/v1/agents/{agent_id}/groups": "app",
    "/v1/agents/{agent_id}/identities/attach/{identity_id}": "app",
    "/v1/agents/{agent_id}/identities/detach/{identity_id}": "app",
    "/v1/agents/{agent_id}/messages": "app",
    "/v1/agents/{agent_id}/messages/async": "app",
    "/v1/agents/{agent_id}/messages/cancel": "app",
    "/v1/agents/{agent_id}/messages/capture": "app",
    "/v1/agents/{agent_id}/messages/preview-raw-payload": "app",
    "/v1/agents/{agent_id}/messages/stream": "app",
    "/v1/agents/{agent_id}/messages/{message_id}": "app",
    "/v1/agents/{agent_id}/policy": "app",
    "/v1/agents/{agent_id}/policy/evaluate": "app",
    "/v1/agents/{agent_id}/content_validation_opt_out": "admin",
    "/v1/agents/{agent_id}/loop_detection_opt_out": "admin",
    "/v1/agents/{agent_id}/run_budget_increase": "admin",
    "/v1/agents/{agent_id}/recompile": "app",
    "/v1/agents/{agent_id}/reset-messages": "app",
    "/v1/agents/{agent_id}/sources": "app",
    "/v1/agents/{agent_id}/sources/attach/{source_id}": "app",
    "/v1/agents/{agent_id}/sources/detach/{source_id}": "app",
    "/v1/agents/{agent_id}/summarize": "app",
    "/v1/agents/{agent_id}/system-prompt/recompile": "app",
    "/v1/agents/{agent_id}/tools": "app",
    "/v1/agents/{agent_id}/tools/approval/{tool_name}": "app",
    "/v1/agents/{agent_id}/tools/attach/{tool_id}": "app",
    "/v1/agents/{agent_id}/tools/detach/{tool_id}": "app",
    "/v1/agents/{agent_id}/tools/{tool_name}/run": "app",
    "/v1/anthropic/v1/messages": "admin",
    "/v1/anthropic/v1/{endpoint:path}": "admin",
    "/v1/archives/": "app",
    "/v1/archives/{archive_id}": "app",
    "/v1/archives/{archive_id}/agents": "app",
    "/v1/archives/{archive_id}/passages": "app",
    "/v1/archives/{archive_id}/passages/batch": "app",
    "/v1/archives/{archive_id}/passages/{passage_id}": "app",
    "/v1/blocks/": "app",
    "/v1/blocks/count": "app",
    "/v1/blocks/{block_id}": "app",
    "/v1/blocks/{block_id}/agents": "app",
    "/v1/blocks/{block_id}/owner": "admin",
    "/v1/blocks/{block_id}/identities/attach/{identity_id}": "app",
    "/v1/blocks/{block_id}/identities/detach/{identity_id}": "app",
    "/v1/chat/completions": "app",
    # the OpenAI-compatible surface (/v1/openai/..., and its
    # /latest/openai/... mirror)
    "/v1/openai/chat/completions": "app",
    "/v1/openai/models": "app",
    "/v1/openai/models/{agent_id}": "app",
    "/v1/conversations/": "app",
    "/v1/conversations/{conversation_id}": "app",
    "/v1/conversations/{conversation_id}/cancel": "app",
    "/v1/conversations/{conversation_id}/compact": "app",
    "/v1/conversations/{conversation_id}/fork": "app",
    "/v1/conversations/{conversation_id}/messages": "app",
    "/v1/conversations/{conversation_id}/messages/preview-raw-payload": "app",
    "/v1/conversations/{conversation_id}/recompile": "app",
    "/v1/conversations/{conversation_id}/stream": "app",
    "/v1/embeddings/total_storage_size": "admin",
    "/v1/folders/": "app",
    "/v1/folders/count": "app",
    "/v1/folders/metadata": "app",
    "/v1/folders/name/{folder_name}": "app",
    "/v1/folders/{folder_id}": "app",
    "/v1/folders/{folder_id}/agents": "app",
    "/v1/folders/{folder_id}/files": "app",
    "/v1/folders/{folder_id}/files/{file_id}": "app",
    "/v1/folders/{folder_id}/passages": "app",
    "/v1/folders/{folder_id}/upload": "app",
    "/v1/folders/{folder_id}/{file_id}": "app",
    "/v1/git/{path:path}": "app",
    "/v1/groups/": "app",
    "/v1/groups/count": "app",
    "/v1/groups/{group_id}": "app",
    "/v1/groups/{group_id}/blocks/attach/{block_id}": "app",
    "/v1/groups/{group_id}/blocks/detach/{block_id}": "app",
    "/v1/groups/{group_id}/messages": "app",
    "/v1/groups/{group_id}/messages/{message_id}": "app",
    "/v1/groups/{group_id}/reset-messages": "app",
    "/v1/health/": "public",
    "/v1/identities/": "app",
    "/v1/identities/count": "app",
    "/v1/identities/{identity_id}": "app",
    "/v1/identities/{identity_id}/agents": "app",
    "/v1/identities/{identity_id}/blocks": "app",
    "/v1/identities/{identity_id}/properties": "app",
    "/v1/jobs/": "app",
    "/v1/jobs/active": "app",
    "/v1/jobs/{job_id}": "app",
    "/v1/jobs/{job_id}/cancel": "app",
    "/v1/mcp-servers/": "app",
    "/v1/mcp-servers/connect/{mcp_server_id}": "app",
    "/v1/mcp-servers/{mcp_server_id}": "app",
    "/v1/mcp-servers/{mcp_server_id}/refresh": "app",
    "/v1/mcp-servers/{mcp_server_id}/tools": "app",
    "/v1/mcp-servers/{mcp_server_id}/tools/{tool_id}": "app",
    "/v1/mcp-servers/{mcp_server_id}/tools/{tool_id}/run": "admin",
    "/v1/messages/": "app",
    "/v1/messages/batches": "app",
    "/v1/messages/batches/{batch_id}": "app",
    "/v1/messages/batches/{batch_id}/cancel": "app",
    "/v1/messages/batches/{batch_id}/messages": "app",
    "/v1/messages/search": "app",
    "/v1/messages/{message_id}": "app",
    "/v1/models/": "app_no_user",
    "/v1/models/embedding": "app_no_user",
    "/v1/observability/overview": "admin",
    "/v1/observability/tool-calls": "admin",

    "/v1/passages/search": "app",
    "/v1/providers/": "app",
    "/v1/providers/check": "admin",
    "/v1/providers/{provider_id}": "app",
    "/v1/providers/{provider_id}/check": "admin",
    "/v1/providers/{provider_id}/refresh": "app",
    "/v1/ready/": "public",
    "/v1/runs/": "app",
    "/v1/runs/active": "app",
    "/v1/runs/{run_id}": "app",
    "/v1/runs/{run_id}/abort": "app",
    "/v1/runs/{run_id}/messages": "app",
    "/v1/runs/{run_id}/metrics": "app",
    "/v1/runs/{run_id}/steps": "app",
    "/v1/runs/{run_id}/stream": "app",
    "/v1/runs/{run_id}/trace": "admin",
    "/v1/runs/{run_id}/usage": "app",
    "/v1/sandbox-config/": "admin",
    "/v1/sandbox-config/e2b/default": "admin",
    "/v1/sandbox-config/environment-variable/{env_var_id}": "admin",
    "/v1/sandbox-config/local": "admin",
    "/v1/sandbox-config/local/default": "admin",
    "/v1/sandbox-config/local/recreate-venv": "admin",
    "/v1/sandbox-config/{sandbox_config_id}": "admin",
    "/v1/sandbox-config/{sandbox_config_id}/environment-variable": "admin",
    "/v1/security/events": "admin",
    "/v1/security/events/{event_id}": "admin",
    "/v1/sources/": "app",
    "/v1/sources/count": "app",
    "/v1/sources/metadata": "app",
    "/v1/sources/name/{source_name}": "app",
    "/v1/sources/{source_id}": "app",
    "/v1/sources/{source_id}/agents": "app",
    "/v1/sources/{source_id}/files": "app",
    "/v1/sources/{source_id}/files/{file_id}": "app",
    "/v1/sources/{source_id}/passages": "app",
    "/v1/sources/{source_id}/upload": "app",
    "/v1/sources/{source_id}/{file_id}": "app",
    "/v1/steps/": "app",
    "/v1/steps/{step_id}": "app",
    "/v1/steps/{step_id}/feedback": "app",
    "/v1/steps/{step_id}/messages": "app",
    "/v1/steps/{step_id}/metrics": "app",
    "/v1/steps/{step_id}/trace": "admin",
    "/v1/steps/{step_id}/transaction/{transaction_id}": "app",
    "/v1/tags/": "app",
    "/v1/tools/": "app",
    "/v1/tools/add-base-tools": "app",
    "/v1/tools/count": "app",
    "/v1/tools/generate-schema": "app",
    "/v1/tools/generate-tool": "app",
    "/v1/tools/mcp/oauth/callback": "public",
    "/v1/tools/mcp/servers": "app",
    "/v1/tools/mcp/servers/connect": "app",
    "/v1/tools/mcp/servers/test": "app",
    "/v1/tools/mcp/servers/{mcp_server_name}": "app",
    "/v1/tools/mcp/servers/{mcp_server_name}/resync": "app",
    "/v1/tools/mcp/servers/{mcp_server_name}/tools": "app",
    "/v1/tools/mcp/servers/{mcp_server_name}/tools/{tool_name}/execute": "admin",
    "/v1/tools/mcp/servers/{mcp_server_name}/{mcp_tool_name}": "app",
    "/v1/tools/run": "admin",
    "/v1/tools/search": "app",
    "/v1/tools/{tool_id}": "app",

    "/v1/voice-beta/{agent_id}/chat/completions": "app",
    "/v1/zai/v1/messages": "admin",
    "/v1/zai/v1/{endpoint:path}": "admin",
}

def classify(path: "str | None"):
    """The scope for a request path template. A None template (the
    route is unknown to the identity map) has NO scope: fail closed.
    /latest mirrors normalize to their /v1 entry; a path without its
    trailing slash falls back to the slash form (Starlette redirects
    between the two)."""
    if path is None:
        return None
    if path.startswith("/latest/"):
        path = "/v1/" + path[len("/latest/") :]
    scope = ROUTE_SCOPES.get(path)
    if scope is None and not path.endswith("/"):
        scope = ROUTE_SCOPES.get(path + "/")
    return scope
