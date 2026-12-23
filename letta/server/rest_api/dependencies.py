import logging
from typing import TYPE_CHECKING, Any, Optional

from fastapi import Header, HTTPException, Request
from pydantic import BaseModel

from letta.errors import LettaInvalidArgumentError
from letta.otel.tracing import tracer
from letta.schemas.enums import PrimitiveType
from letta.schemas.provider_trace import BillingContext
from letta.security.audit import Attribution
from letta.validators import PRIMITIVE_ID_PATTERNS

logger = logging.getLogger(__name__)

# the denial-event rate limit: the first N denial events per window per
# app are written individually, then one summary event when the cap is
# first crossed per window. The windows dict is MODULE-LEVEL — a
# per-request dict would start a fresh window on every request and
# never limit anything.
_DENIAL_WINDOW_SECONDS = 60.0
_DENIAL_MAX_PER_WINDOW = 10
_denial_windows: dict = {}


def _configured_issuer_for(app_id: str, config) -> Optional[str]:
    """The app's CONFIGURED issuer: the OIDC issuer when OIDC is
    configured; for app_assertion the issuer IS the app (the assertion's
    `iss` must equal the app id), so that is the configured value."""
    if config is None:
        return None
    if config.oidc is not None:
        return config.oidc.issuer
    if config.app_assertion is not None:
        return app_id
    return None


def _is_openai_surface_template(path_template: Optional[str]) -> bool:
    """Whether the route template is one of the OpenAI-compatible
    surface's own routes.

    The template comes from the app's identity map, so it is the route
    the request matched - not a string from the request.
    """
    from letta.server.rest_api.route_scopes import is_openai_surface_template

    return is_openai_surface_template(path_template)


def _is_openai_surface_route(path_template: Optional[str]) -> bool:
    """Whether the route template belongs to the OpenAI-compatible
    surface - its own routes and the kept legacy path."""
    from letta.server.rest_api.route_scopes import is_openai_surface_route

    return is_openai_surface_route(path_template)


async def _write_auth_denial_event(
    app_id: str,
    reason: str,
    route: Optional[str],
    config,
    windows: dict,
    principal_scope: str = "app",
    window_key: Optional[str] = None,
) -> None:
    """Write the auth-denial audit event for one app request (or, with
    app_id "admin" and principal_scope "deployment", for the admin
    credential): principal_id is the app, idp_issuer is the app's CONFIGURED issuer,
    idp_subject is NEVER recorded (the claim is unverified by definition
    here). Rate-limited per app — the first N per window individually,
    then one overflow summary when the cap is first crossed. A reason
    that is ordinary noise gets a window of its own (window_key), so it
    does not use up the one the serious refusals share. ERROR-classed
    on write failure; the denial itself still returns 401."""
    import time as _time

    from letta.security.audit import Attribution, AuditLogger, audit_log

    window_key = window_key or app_id
    window = windows.get(window_key)
    now = _time.monotonic()
    if window is None or now - window[0] >= _DENIAL_WINDOW_SECONDS:
        window = (now, 0, 0)
        windows[window_key] = window
    count = window[1] + 1
    overflow = window[2]
    issuer = _configured_issuer_for(app_id, config)
    if count > _DENIAL_MAX_PER_WINDOW:
        overflow += 1
        windows[window_key] = (window[0], count, overflow)
        if count == _DENIAL_MAX_PER_WINDOW + 1:
            # one summary event when the cap is first crossed
            await audit_log(
                AuditLogger(),
                event_type="auth_request_denied_overflow",
                event_data={"route": route, "reason": reason},
                scope="deployment",
                attribution=Attribution(principal_id=app_id, idp_issuer=issuer, idp_subject=None, principal_scope=principal_scope),
            )
        return
    windows[window_key] = (window[0], count, overflow)
    await audit_log(
        AuditLogger(),
        event_type="auth_request_denied",
        event_data={"reason": reason, "route": route},
        scope="deployment",
        attribution=Attribution(principal_id=app_id, idp_issuer=issuer, idp_subject=None, principal_scope=principal_scope),
    )

if TYPE_CHECKING:
    from letta.server.server import SyncServer

APP_CONTEXT_ACTOR_PREFIX = "app-context-"


class ExperimentalParams(BaseModel):
    """Experimental parameters used across REST API endpoints."""

    message_async: Optional[bool] = None
    letta_v1_agent: Optional[bool] = None
    letta_v1_agent_message_async: Optional[bool] = None
    modal_sandbox: Optional[bool] = None
    openai_responses_websocket: Optional[bool] = None


def principal_storage_id_of(principal) -> Optional[str]:
    """The principal's storage id: "admin", "app:<app_id>" or None.

    It is the id the run's own principal_id carries, so a route that
    builds a mapping's scope and a route that reads it back agree.
    """
    if principal is None:
        return None
    if principal.kind == "admin":
        return "admin"
    if principal.kind == "app":
        return f"app:{principal.app_id}"
    return None


class HeaderParams(BaseModel):
    """Common header parameters used across REST API endpoints.

    `actor` is resolved once by get_headers from the request's principal
    (admin: user_id header or default user; app: a user in one of the
    app's organizations, or the synthetic app-context actor on
    app_no_user routes). Routers read `headers.actor` or
    `headers.actor_id` — never a raw id from a body or elsewhere.
    """

    actor_id: Optional[str] = None
    # the principal's kind for this request ("admin"/"app"/"public"),
    # resolved ONCE by get_headers; routes that gate on the caller kind
    # read this instead of reaching back into the request
    principal_kind: Optional[str] = None
    # the principal's STORAGE id ("admin", "app:<app_id>" or None),
    # resolved ONCE by get_headers. The scope of a run mapping is
    # built from it, so the writers and the readers must agree on it -
    # and every route reads it from here, not from the request.
    principal_id: Optional[str] = None
    # the resolved actor (a User in production; typed loosely so tests can
    # supply a stand-in) — resolved ONCE by get_headers
    actor: Optional[Any] = None
    # who caused this request, built ONCE by get_headers from the
    # principal (never a context read); the agent loops carry it into
    # their audit writes
    attribution: Optional[Any] = None
    user_agent: Optional[str] = None
    project_id: Optional[str] = None
    letta_source: Optional[str] = None
    sdk_version: Optional[str] = None
    experimental_params: Optional[ExperimentalParams] = None
    billing_context: Optional[BillingContext] = None
    # the conversation the request names, read ONLY from the header
    # (X-Letta-Conversation-Id). The surface's turns are on a
    # conversation: with no header the user's own conversation is used,
    # and with one the conversation must be one the caller may name -
    # on the `model` agent, and the same end user's.
    conversation_id: Optional[str] = None


# Admin on the data plane: the audit event is written at most once per
# hour per route template (per process).
_admin_data_plane_audit: dict[str, float] = {}


async def get_headers(
    request: Request,
    actor_id: Optional[str] = Header(None, alias="user_id"),
    letta_organization: Optional[str] = Header(None, alias="X-Letta-Organization", include_in_schema=False),
    user_agent: Optional[str] = Header(None, alias="User-Agent"),
    project_id: Optional[str] = Header(None, alias="X-Project-Id"),
    # the conversation the request names. Read ONLY from the header -
    # never from the body - and only the surface uses it.
    letta_source: Optional[str] = Header(None, alias="X-Letta-Source", include_in_schema=False),
    sdk_version: Optional[str] = Header(None, alias="X-Stainless-Package-Version", include_in_schema=False),
    message_async: Optional[str] = Header(None, alias="X-Experimental-Message-Async", include_in_schema=False),
    letta_v1_agent: Optional[str] = Header(None, alias="X-Experimental-Letta-V1-Agent", include_in_schema=False),
    letta_v1_agent_message_async: Optional[str] = Header(
        None, alias="X-Experimental-Letta-V1-Agent-Message-Async", include_in_schema=False
    ),
    modal_sandbox: Optional[str] = Header(None, alias="X-Experimental-Modal-Sandbox", include_in_schema=False),
    openai_responses_websocket: Optional[str] = Header(None, alias="X-Experimental-OpenAI-Responses-Websocket", include_in_schema=False),
    billing_plan_type: Optional[str] = Header(None, alias="X-Billing-Plan-Type", include_in_schema=False),
    billing_cost_source: Optional[str] = Header(None, alias="X-Billing-Cost-Source", include_in_schema=False),
    billing_customer_id: Optional[str] = Header(None, alias="X-Billing-Customer-Id", include_in_schema=False),
) -> HeaderParams:
    """Dependency injection function: common headers plus the actor,
    resolved once from the request's principal.

    - admin principal: on data-plane routes (app / app_no_user scopes)
      LETTA_ADMIN_DATA_PLANE=deny refuses with 403; "allow" resolves the
      user_id header (or the default user) and writes a deprecation
      warning plus a deployment-scope audit event at most once per hour
      per route. Admin-scope routes always accept admin.
    - app principal: a user_id header must name a user in one of the
      app's organizations (else 404, the same response as a user that
      does not exist); without one, app_no_user routes get the synthetic
      never-persisted app-context actor (id `app-context-<app_id>` with
      the app's single organization, or the organization named by
      X-Letta-Organization), and app routes get 401. The
      X-Letta-Organization header is accepted only on an app request
      without a user, naming one of the app's organizations (else 400).
    """
    from letta.security.audit import AuditLogger, SecurityEventType
    from letta.server.rest_api.route_scopes import SCOPE_APP, SCOPE_APP_NO_USER, classify
    from letta.settings import settings

    with tracer.start_as_current_span("dependency.get_headers"):
        if actor_id is not None and PRIMITIVE_ID_PATTERNS[PrimitiveType.USER.value].match(actor_id) is None:
            # The client's own value is NOT echoed: it may be anything,
            # and the refusal says what was wrong and not what it said.
            raise LettaInvalidArgumentError(
                message=(
                    "the user id is not in the expected format: "
                    f"'{PrimitiveType.USER.value}-<uuid4>'"
                ),
                argument_name="user_id",
            )

        principal = getattr(request.state, "principal", None)
        from letta.server.rest_api.route_scopes import request_route_template

        path_template = request_route_template(request)
        scope_kind = classify(path_template) if path_template else None
        on_data_plane = scope_kind in (SCOPE_APP, SCOPE_APP_NO_USER)

        # X-Letta-Organization is accepted only on an app request without a
        # user, on a data-plane route, naming one of the app's organizations
        if letta_organization is not None:
            if principal is None or principal.kind != "app" or actor_id is not None or not on_data_plane:
                raise HTTPException(
                    status_code=400,
                    detail="X-Letta-Organization is only accepted on an app request without a user_id header, on a data-plane route",
                )

        actor = None
        attribution = None

        # the auth-denial event rate limit, keyed per app: the first N
        # denial events per window per app are written individually,
        # then a count — a flood of bad assertions cannot fill the
        # events table. The windows live at MODULE level (a per-request
        # dict would reset on every request and never limit).
        async def _auth_denial_event(reason: str, config=None, window_key: Optional[str] = None) -> None:
            """The get_headers denial write: module-level helper (so the
            denial path is testable directly), rate-limited per app."""
            await _write_auth_denial_event(
                app_id=principal.app_id,
                reason=reason,
                route=path_template,
                config=config,
                windows=_denial_windows,
                window_key=window_key,
            )

        if principal is not None and principal.kind == "admin":
            if not getattr(principal, "insecure", False):
                # The OpenAI-compatible surface refuses the ADMIN
                # credential, whatever LETTA_ADMIN_DATA_PLANE says (the
                # decision is recorded in the audit log). The surface
                # is app scope with delegated identity, so the
                # deployment-wide admin credential is not one of its
                # principals: under LETTA_ADMIN_DATA_PLANE=allow the
                # admin would otherwise reach it as the default user.
                #
                # The decision is made from the route TEMPLATE - the
                # identity map's entry for the route the request
                # matched - never from the raw request path, which the
                # caller controls.
                #
                # INSECURE loopback mode is exempt: it has no password
                # at all and is already unauthenticated by design, so
                # the refusal would break the local development mode
                # without adding anything.
                if _is_openai_surface_route(path_template):
                    from letta.server.rest_api.principal import write_admin_refused_event

                    await write_admin_refused_event("admin_credential_refused_on_openai_surface", path_template)
                    raise HTTPException(
                        status_code=403,
                        detail="the admin credential is not accepted on the OpenAI-compatible surface; use an app credential with a delegated assertion",
                    )
                if on_data_plane and settings.admin_data_plane != "allow":
                    from letta.server.rest_api.principal import write_admin_refused_event

                    await write_admin_refused_event("admin_credential_refused_on_data_route", path_template)
                    raise HTTPException(
                        status_code=403,
                        detail="the admin credential is not accepted on data routes; use an app credential, or set LETTA_ADMIN_DATA_PLANE=allow",
                    )
                if on_data_plane:
                    import time

                    now = time.monotonic()
                    last = _admin_data_plane_audit.get(path_template)
                    if last is None or (now - last) >= 3600:
                        _admin_data_plane_audit[path_template] = now
                        logger.warning(
                            "The admin credential on a data route is deprecated: use an app credential "
                            "(the data plane is opening to apps), or keep LETTA_ADMIN_DATA_PLANE=allow explicitly."
                        )
                        try:
                            await AuditLogger().log(
                                event_type=SecurityEventType.ADMIN_DATA_PLANE.value,
                                event_data={"route": path_template},
                                scope="deployment",
                                principal_id="admin",
                                principal_scope="deployment",
                            )
                        except Exception:
                            pass  # the audit write must not break the allowed request
            # insecure loopback mode (no password): the data plane stays
            # open with no warning or event — that mode is already
            # unauthenticated and loopback only
            from letta.services.user_manager import UserManager

            actor = await UserManager().get_actor_or_default_async(actor_id=actor_id)
        elif principal is not None and principal.kind == "app":
            # an app that forgets its assertions makes many of these
            no_assertion = f"{principal.app_id}:no_assertion"
            # The OpenAI-compatible surface REQUIRES the delegated
            # assertion. Without it the actor would be resolved
            # WITHOUT the app's assertion - either the synthetic
            # app-context actor or, through the migration `user_id`
            # header, an unverified one. The surface is app scope WITH
            # delegated identity, the models list included, so
            # the check comes FIRST: before the migration header
            # branch and before the app-context actor.
            #
            # The admin credential is not this branch: it is refused on
            # the surface by enforce_principal, with a 403.
            if (
                request.headers.get("X-Letta-User-Assertion") is None
                and _is_openai_surface_route(path_template)
            ):
                await _auth_denial_event("assertion_required_on_openai_surface", window_key=no_assertion)
                raise HTTPException(status_code=401, detail="Unauthorized")
            # : the trusted client `user_id` header is ENDED for
            # apps. A header on an app request is 401 — whether or not
            # the app has identity_config — unless the operator enabled
            # LETTA_ALLOW_APP_USER_HEADER, which restores today's
            # attribution-only behaviour for apps WITHOUT identity
            # config only (a migration aid, never for configured apps).
            if actor_id is not None:
                # ON THE SURFACE the `user_id` header is refused
                # outright, whatever the setting: the surface's actor
                # comes from a VERIFIED assertion, and the migration
                # header cannot produce one. With the setting on, a
                # header on an app WITHOUT identity config produced an
                # actor that was never verified.
                if _is_openai_surface_route(path_template):
                    await _auth_denial_event("user_id_header_refused_on_openai_surface")
                    raise HTTPException(status_code=401, detail="Unauthorized")
                allow_header = False
                if settings.app_allow_user_header:
                    # the app's identity config lives on its row, loaded by
                    # id — the Principal carries only kind/app_id/
                    # credential_id. A load error counts as configured
                    # (fail closed): the header is refused.
                    from letta.orm.app_security_managers import AppPrincipalManager

                    try:
                        row = await AppPrincipalManager().get(principal.app_id)
                        configured = bool(row is not None and row.identity_config)
                    except Exception:
                        configured = True
                    allow_header = not configured
                if not allow_header:
                    await _auth_denial_event("user_id_header_refused")
                    raise HTTPException(status_code=401, detail="Unauthorized")
                from letta.orm.errors import NoResultFound
                from letta.services.user_manager import UserManager

                try:
                    resolved = await UserManager().get_actor_by_id_async(actor_id=actor_id)
                except NoResultFound:
                    raise HTTPException(status_code=404, detail="user not found")
                org_ids = {org.organization_id for org in await _attached_orgs(principal)}
                if resolved.organization_id not in org_ids:
                    raise HTTPException(status_code=404, detail="user not found")
                actor = resolved
            else:
                assertion = request.headers.get("X-Letta-User-Assertion")

                # The OpenAI-compatible surface REQUIRES the delegated
                # assertion. Without it an app request would get the
                # synthetic app-context actor - and the surface's scope
                # is app scope with delegated identity, the models
                # list included. So the assertion is required here, and
                # a request without it is refused with a 401.

                identity_config_raw = None
                if assertion is not None:
                    from letta.orm.app_security_managers import AppPrincipalManager

                    try:
                        row = await AppPrincipalManager().get(principal.app_id)
                        identity_config_raw = row.identity_config if row is not None else None
                    except Exception:
                        # fail closed: a config load error refuses
                        # verification generically
                        await _auth_denial_event("identity_config_unavailable")
                        raise HTTPException(status_code=401, detail="Unauthorized")
                    if not identity_config_raw and _is_openai_surface_route(path_template):
                        # ON THE SURFACE the assertion must be
                        # VERIFIED. An app with no identity config
                        # cannot verify one, so the request is refused:
                        # the synthetic app-context actor is not an
                        # acceptable fallback here, and a junk assertion
                        # header must not pass for a verified one.
                        await _auth_denial_event("assertion_required_on_openai_surface", window_key=no_assertion)
                        raise HTTPException(status_code=401, detail="Unauthorized")
                if assertion is not None and identity_config_raw:
                    from letta.schemas.app_identity import AppIdentityConfig
                    from letta.security.app_identity import AppIdentityError, get_deployment_id_async, verify_user_assertion
                    from letta.services.user_manager import UserManager

                    try:
                        identity_config = AppIdentityConfig(**identity_config_raw)
                    except Exception:
                        # a malformed identity config refuses verification
                        # generically, like any other failure
                        await _auth_denial_event("identity_config_invalid")
                        raise HTTPException(status_code=401, detail="Unauthorized")

                    try:
                        the_keys = await _resolve_oidc_keys(principal.app_id, identity_config)
                    except HTTPException:
                        await _auth_denial_event("assertion_keys_unavailable", identity_config)
                        raise

                    try:
                        verified = verify_user_assertion(
                            assertion,
                            identity_config,
                            principal.app_id,
                            await get_deployment_id_async(),
                            jwks_keys=the_keys,
                        )
                    except AppIdentityError as e:
                        # an unknown kid with a jwks_uri configured may
                        # trigger ONE rate-limited refresh and retry;
                        # every other failure (and a rate-limited or
                        # failed refresh) is a generic 401
                        from letta.security.app_identity import UnknownKidIdentityError
                        from letta.security.jwks import JwksFetchError

                        if isinstance(e, UnknownKidIdentityError) and identity_config.oidc is not None and identity_config.oidc.jwks_uri:
                            try:
                                fresh_keys = await _refresh_for_unknown_kid(principal.app_id, identity_config)
                                verified = verify_user_assertion(
                                    assertion,
                                    identity_config,
                                    principal.app_id,
                                    await get_deployment_id_async(),
                                    jwks_keys=fresh_keys,
                                )
                            except (AppIdentityError, JwksFetchError):
                                await _auth_denial_event("assertion_invalid", identity_config)
                                raise HTTPException(status_code=401, detail="Unauthorized")
                        else:
                            await _auth_denial_event("assertion_invalid", identity_config)
                            raise HTTPException(status_code=401, detail="Unauthorized")

                    attachments = await _attached_orgs(principal)
                    org_ids = [attachment.organization_id for attachment in attachments]
                    if not org_ids:
                        await _auth_denial_event("app_without_organization", identity_config)
                        raise HTTPException(status_code=401, detail="Unauthorized")
                    if len(org_ids) > 1 and not identity_config.organization_claim:
                        # more than one organization and no claim to
                        # disambiguate: refuse rather than guess
                        await _auth_denial_event("organization_ambiguous", identity_config)
                        raise HTTPException(status_code=401, detail="Unauthorized")
                    if identity_config.organization_claim:
                        candidates = [org for org in org_ids if verified.organization == org]
                        if len(candidates) == 0:
                            # signed and valid, but for an organization
                            # that is not one of the app's, or for none
                            await _auth_denial_event("organization_not_allowed", identity_config)
                            raise HTTPException(status_code=401, detail="Unauthorized")
                        if len(candidates) > 1:
                            # the claim matched two of the app's
                            # organizations: ambiguous, refused
                            await _auth_denial_event("organization_ambiguous", identity_config)
                            raise HTTPException(status_code=401, detail="Unauthorized")
                        target_org = candidates[0]
                    else:
                        target_org = org_ids[0]

                    manager = UserManager()
                    if identity_config.provisioning == "jit":
                        actor = await manager.upsert_actor_by_external_identity_async(
                            target_org, verified.issuer, verified.subject
                        )
                    else:
                        try:
                            actor = await manager.get_actor_by_external_identity_async(
                                target_org, verified.issuer, verified.subject
                            )
                        except Exception:
                            # unknown subject under preprovisioned is a
                            # generic 401, like every verification failure
                            await _auth_denial_event("unknown_subject", identity_config)
                            raise HTTPException(status_code=401, detail="Unauthorized")
                    attribution = Attribution(
                        principal_id=principal.app_id, idp_issuer=verified.issuer, idp_subject=verified.subject, principal_scope="app"
                    )
                elif scope_kind == SCOPE_APP_NO_USER:
                    actor = await _app_context_actor(principal, letta_organization)
                    attribution = Attribution(
                        principal_id=principal.app_id, idp_issuer=None, idp_subject=None, principal_scope="app"
                    )
                else:
                    await _auth_denial_event("assertion_required", window_key=no_assertion)
                    raise HTTPException(status_code=401, detail="Unauthorized")

        # the request attribution, built ONCE here and carried explicitly
        # (the agent loops pass it into their audit writes; never a
        # context read)
        if attribution is None:
            if principal is not None and principal.kind == "admin":
                attribution = Attribution(principal_id="admin", idp_issuer=None, idp_subject=None, principal_scope="deployment")
            elif principal is not None and principal.kind == "app":
                attribution = Attribution(principal_id=principal.app_id, idp_issuer=None, idp_subject=None, principal_scope="app")
            else:
                attribution = Attribution.NO_API_PRINCIPAL

        return HeaderParams(
            actor_id=actor.id if actor is not None else actor_id,
            actor=actor,
            principal_kind=(principal.kind if principal is not None else None),
            principal_id=(principal_storage_id_of(principal)),
            attribution=attribution,
            user_agent=user_agent,
            project_id=project_id,
            # the conversation the request names. Read ONLY from the
            # header - never from the body - and only the surface uses
            # it.
            conversation_id=request.headers.get("X-Letta-Conversation-Id"),
            letta_source=letta_source,
            sdk_version=sdk_version,
            experimental_params=ExperimentalParams(
                message_async=(message_async == "true") if message_async else None,
                letta_v1_agent=(letta_v1_agent == "true") if letta_v1_agent else None,
                letta_v1_agent_message_async=(letta_v1_agent_message_async == "true") if letta_v1_agent_message_async else None,
                modal_sandbox=(modal_sandbox == "true") if modal_sandbox else None,
                openai_responses_websocket=(openai_responses_websocket == "true") if openai_responses_websocket else None,
            ),
            billing_context=BillingContext(
                plan_type=billing_plan_type,
                cost_source=billing_cost_source,
                customer_id=billing_customer_id,
            )
            if any([billing_plan_type, billing_cost_source, billing_customer_id])
            else None,
        )


async def _attached_orgs(principal):
    from letta.orm.app_security_managers import AppOrganizationManager

    return await AppOrganizationManager().list_for_app(principal.app_id)


async def _resolve_oidc_keys(app_id: str, identity_config):
    """The key set for an OIDC-configured app: the inline `jwks` keys
    when configured inline, or the fetched-and-cached keys for a
    `jwks_uri`. A fetch failure is a generic 401 (fail closed)."""
    if identity_config.oidc is None:
        return None
    if identity_config.oidc.jwks is not None:
        inline = identity_config.oidc.jwks
        return inline.get("keys", []) if isinstance(inline, dict) and "keys" in inline else (inline or [])
    if identity_config.oidc.jwks_uri:
        from letta.security import jwks

        try:
            return await jwks.get_keys(app_id, identity_config.oidc)
        except Exception:
            # a JWKS outage (or any fetch failure) refuses generically
            raise HTTPException(status_code=401, detail="Unauthorized")
    return []


async def _refresh_for_unknown_kid(app_id: str, identity_config):
    """The unknown-kid path: one rate-limited refresh per minute per
    app. Raises on rate-limit or fetch failure (the caller renders a
    generic 401)."""
    from letta.security import jwks

    return await jwks.refresh_for_unknown_kid(app_id, identity_config.oidc)


async def _app_context_actor(principal, letta_organization):
    """The synthetic never-persisted actor for an app request without a
    user on an app_no_user route. id `app-context-<app_id>` — a reserved
    prefix no real user id can match — with the app's single organization
    (or the organization X-Letta-Organization names, which must be one of
    the app's)."""
    from letta.schemas.user import User as PydanticUser

    attachments = await _attached_orgs(principal)
    org_ids = [attachment.organization_id for attachment in attachments]
    if letta_organization is not None:
        if letta_organization not in org_ids:
            raise HTTPException(status_code=400, detail="X-Letta-Organization does not name one of the app's organizations")
        org_id = letta_organization
    elif len(org_ids) == 1:
        org_id = org_ids[0]
    elif not org_ids:
        raise HTTPException(status_code=401, detail="Unauthorized")
    else:
        raise HTTPException(status_code=400, detail="X-Letta-Organization is required: the app is attached to more than one organization")
    # model_construct: the synthetic id deliberately does not match the
    # user-id pattern (the reserved app-context prefix) — this actor is
    # never persisted, so id validation does not apply
    return PydanticUser.model_construct(
        id=f"{APP_CONTEXT_ACTOR_PREFIX}{principal.app_id}",
        organization_id=org_id,
        name=f"app-context:{principal.app_id}",
    )


# TODO: why does this double up the interface?
async def get_letta_server() -> "SyncServer":
    with tracer.start_as_current_span("dependency.get_letta_server"):
        # Check if a global server is already instantiated
        from letta.server.rest_api.app import server

        # assert isinstance(server, SyncServer)
        return server


async def enforce_provider_url_for_app(request: Request, url, field_label: str) -> None:
    """The provider URL policy: for APP principals, provider base_url,
    llm_config.model_endpoint and the embedding endpoint are judged at
    write time — the sync policy plus a resolve of every address. The
    admin principal is unchanged. A violation is a named 400."""
    principal = getattr(request.state, "principal", None)
    if principal is None or principal.kind != "app" or not url:
        return
    from letta.helpers.url_validation import resolve_provider_url_and_check

    try:
        await resolve_provider_url_and_check(url)
    except ValueError as e:
        from fastapi import HTTPException

        raise HTTPException(status_code=400, detail=f"{field_label} refused: {e}")


def refuse_app_stdio_management(request: Request, server, actor, kind_hint=None) -> None:
    """Managing or spawning a STORED stdio server outside an agent run
    needs the admin credential: the refresh, list-tools and add-tool
    management routes all start or read from the local subprocess. An
    app agent RUNNING a tool from an admin-created stdio server stays
    allowed (the admin chose the command — the consumer notice says
    so). `server` is the stored MCPServer row."""
    principal = getattr(request.state, "principal", None)
    if principal is None or principal.kind != "admin":
        # fail closed: only the exact admin principal passes a stored
        # stdio gate (an unknown principal is not the admin)
        if kind_hint is not None:
            is_stdio = kind_hint
        else:
            _raw = getattr(server, "server_type", None)
            is_stdio = getattr(_raw, "value", _raw) == "stdio"
        if is_stdio:
            from fastapi import HTTPException

            raise HTTPException(status_code=403, detail="stdio MCP servers need the admin credential: managing one runs or reads a local subprocess")
    return


def refuse_app_stdio_mcp(request: Request, config) -> None:
    """Stdio MCP runs a LOCAL subprocess — creating, updating, testing
    or connecting one needs the admin principal. Apps get a named 403.
    SSE and streamable-HTTP stay app-scoped. Fails closed like
    refuse_app_stdio_management: only the exact admin principal passes
    a stdio config (an unknown principal is not the admin)."""
    principal = getattr(request.state, "principal", None)
    if principal is not None and principal.kind == "admin":
        return
    if _is_stdio_config(config):
        from fastapi import HTTPException

        if principal is None or principal.kind != "app":
            # fail closed: a principal we cannot identify is not the admin
            raise HTTPException(status_code=403, detail="stdio MCP servers need the admin credential: the caller could not be identified as the admin")
        raise HTTPException(status_code=403, detail="stdio MCP servers need the admin credential: a stdio config runs a local subprocess")


def _is_stdio_config(config) -> bool:
    """Type-agnostic stdio detection. The routers carry three shapes:
    the client config discriminates on `type`, the mcp-server API on
    `mcp_server_type`, and the stored row adds `server_type` plus a
    non-null `stdio_config`. Update wrappers wrap a stdio config in
    `stdio_config`. All of them must trip the gate."""
    for attr in ("mcp_server_type", "type", "server_type"):
        value = getattr(config, attr, None)
        if getattr(value, "value", value) == "stdio":
            return True
    if getattr(config, "stdio_config", None) is not None:
        return True
    return isinstance(config, _stdio_config_classes())


def _stdio_config_classes():
    # the update wrappers are NOT listed here: they are all-optional, so
    # the class alone proves nothing — a wrapper trips the gate only by
    # carrying a non-null stdio_config (checked above)
    from letta.functions.mcp_client.types import StdioServerConfig as _ClientStdio
    from letta.services.mcp.types import StdioServerConfig as _InternalStdio

    return (_ClientStdio, _InternalStdio)
