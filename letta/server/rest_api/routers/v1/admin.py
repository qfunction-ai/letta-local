"""The admin API for apps (/v1/admin).

Every route depends on require_admin, which re-checks the server password
with hmac.compare_digest (independently of the password middleware),
answers 403 in insecure mode, and never accepts an app credential (a
token starting with llapp_). No data route accepts an app token yet —
that is a later round.

Responses never include token_hash. Errors are 404, 409 or 422, with no
internals. Every mutation writes a security event (scope "deployment",
principal "admin", the app id and the target ids in event_data);
credential events carry the display prefix only — the token is logged
nowhere.
"""

import hmac
import os
import secrets
import string
import sys
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select

from letta.security.audit import AuditLogger
from letta.security.server_credentials import get_registered_server_password

_APP_TOKEN_ALPHABET = string.ascii_letters + string.digits + "-_"
APP_TOKEN_PREFIX = "llapp_"
_MAX_ACTIVE_CREDENTIALS = 2


# ---- request models ----


class AppCreate(BaseModel):
    name: str = Field(..., min_length=1, description="The application's display name.")


class AttachOrganization(BaseModel):
    organization_id: str = Field(..., description="The organization to attach.")
    acknowledge_shared_default_org: bool = Field(
        False,
        description="Must be true to attach the deployment's shared default organization, acknowledging its shared posture; stored as acknowledged_shared_default.",
    )


class AppCredentialResponse(BaseModel):
    id: str
    token: str
    display_prefix: str


# ---- the admin dependency ----


def _insecure_mode() -> bool:
    """The same opt-out the app uses: LETTA_SERVER_SECURE=false and no --secure flag."""
    return os.getenv("LETTA_SERVER_SECURE", "true").lower() == "false" and "--secure" not in sys.argv


def _header_bytes(value: Optional[str]) -> bytes:
    if not value:
        return b""
    try:
        return value.encode("latin-1")
    except UnicodeEncodeError:
        return value.encode("utf-8")


async def require_admin(
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_bare_password: Optional[str] = Header(None, alias="X-BARE-PASSWORD"),
) -> None:
    """The admin gate, independent of the password middleware: insecure
    mode is 403; an app credential in either header is 403 (never an
    admin credential); either header carrying the registered server
    password (Authorization as "Bearer <pw>", X-BARE-PASSWORD as
    "password <pw>" — the same forms the middleware compares) is admin,
    compared with hmac.compare_digest; anything else is 401."""
    if _insecure_mode():
        raise HTTPException(status_code=403, detail="the admin API requires secure mode (LETTA_SERVER_SECURE=false is set)")
    presented_bearer = _header_bytes(authorization)
    presented_bare = _header_bytes(x_bare_password)
    for presented in (presented_bearer, presented_bare):
        if presented.startswith(b"Bearer llapp_") or presented.startswith(b"password llapp_") or presented.startswith(b"llapp_"):
            raise HTTPException(status_code=403, detail="an app credential is not an admin credential")
    registered = get_registered_server_password()
    if not registered:
        raise HTTPException(status_code=401, detail="Unauthorized")
    bearer_ok = hmac.compare_digest(presented_bearer, f"Bearer {registered}".encode("utf-8"))
    bare_ok = hmac.compare_digest(presented_bare, f"password {registered}".encode("utf-8"))
    if not (bearer_ok or bare_ok):
        raise HTTPException(status_code=401, detail="Unauthorized")


router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


# ---- internals ----


def _generate_app_token() -> str:
    """llapp_ + 8 random base64url characters + _ + token_urlsafe(32)."""
    middle = "".join(secrets.choice(_APP_TOKEN_ALPHABET) for _ in range(8))
    return f"{APP_TOKEN_PREFIX}{middle}_{secrets.token_urlsafe(32)}"


def _credential_view(row) -> dict:
    """The public shape of a credential: never token_hash."""
    return {
        "id": row.id,
        "display_prefix": row.display_prefix,
        "created_at": row.created_at,
        "last_used_at": row.last_used_at,
        "revoked_at": row.revoked_at,
    }


def _organization_view(row) -> dict:
    return {
        "organization_id": row.organization_id,
        "acknowledged_shared_default": row.acknowledged_shared_default,
        "created_at": row.created_at,
    }


async def _app_or_404(principals, app_id: str):
    app = await principals.get(app_id)
    if app is None:
        raise HTTPException(status_code=404, detail="app not found")
    return app


async def _write_audit(event_type: str, event_data: dict, session=None) -> None:
    """Write the audit event. With a caller session the event joins that
    transaction (the mutation and its event commit together); without
    one, the write opens its own session. These events are not fail-open:
    a failed write raises, so a route that cannot audit does not report
    success."""
    await AuditLogger().log(event_type=event_type, event_data=event_data, scope="deployment", principal_id="admin", principal_scope="deployment", session=session)


async def _active_credential_count(session, app_id: str) -> int:
    from sqlalchemy import func

    from letta.orm.app_principals import AppCredential

    result = await session.execute(
        select(func.count(AppCredential.id)).where(AppCredential.app_id == app_id, AppCredential.revoked_at.is_(None))
    )
    return int(result.scalar_one())


# ---- routes ----


class AppUserCreate(BaseModel):
    name: str = Field(..., min_length=1)
    external_issuer: str = Field(..., min_length=1)
    external_subject: str = Field(..., min_length=1)


class AppUserLink(BaseModel):
    external_issuer: str = Field(..., min_length=1)
    external_subject: str = Field(..., min_length=1)


@router.post("/apps")
async def create_app(body: AppCreate):
    """One transaction: the app, its organization, the attachment, and the
    audit event commit together — a failure part-way leaves nothing
    behind."""
    from letta.orm.app_security_managers import AppOrganizationManager, AppPrincipalManager
    from letta.orm.organization import Organization as OrganizationModel
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    principals = AppPrincipalManager()
    orgs = AppOrganizationManager()
    async with db_registry.async_session() as session:
        app = await principals.create(body.name, session=session)
        organization = OrganizationModel(id=f"org-{uuid.uuid4()}", name=body.name, privileged_tools=False)
        session.add(organization)
        await session.flush()
        await orgs.attach(app.id, organization.id, acknowledged_shared_default=False, session=session)
        await _write_audit("admin.app.created", {"app_id": app.id, "name": body.name, "organization_id": organization.id}, session=session)
    return await _app_view(app.id)


@router.get("/apps")
async def list_apps():
    from letta.orm.app_security_managers import AppPrincipalManager

    rows = await AppPrincipalManager().list()
    return [await _app_view(row.id) for row in rows]


@router.get("/apps/{app_id}")
async def get_app(app_id: str):
    from letta.orm.app_security_managers import AppPrincipalManager

    await _app_or_404(AppPrincipalManager(), app_id)
    return await _app_view(app_id)


@router.put("/apps/{app_id}/identity")
async def set_app_identity(app_id: str, config: dict):
    """Write the app's identity configuration. Validated by
    AppIdentityConfig — invalid input is a 422. The audit records the
    mechanism only, never key material."""
    from letta.orm.app_security_managers import AppPrincipalManager
    from letta.schemas.app_identity import AppIdentityConfig

    await _app_or_404(AppPrincipalManager(), app_id)
    try:
        validated = AppIdentityConfig(**config)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"invalid identity config: {e}")
    await AppPrincipalManager().set_identity_config(app_id, validated.model_dump())
    # a repointed (or newly set) jwks_uri must not keep verifying with
    # the old endpoint's cached keys — drop the app's JWKS cache
    from letta.security.jwks import clear_app

    clear_app(app_id)
    mechanism = "oidc" if validated.oidc is not None else "app_assertion"
    await _write_audit("admin.app.identity.set", {"app_id": app_id, "mechanism": mechanism})
    return await _app_view(app_id)


@router.delete("/apps/{app_id}/identity")
async def clear_app_identity(app_id: str):
    """Clear the app's identity configuration. Audited."""
    from letta.orm.app_security_managers import AppPrincipalManager

    await _app_or_404(AppPrincipalManager(), app_id)
    await AppPrincipalManager().set_identity_config(app_id, None)
    # a cleared configuration drops the app's JWKS cache too
    from letta.security.jwks import clear_app

    clear_app(app_id)
    await _write_audit("admin.app.identity.cleared", {"app_id": app_id})
    return await _app_view(app_id)


@router.post("/apps/{app_id}/revoke")
async def revoke_app(app_id: str):
    from letta.orm.app_principals import AppPrincipal
    from letta.orm.app_security_managers import AppPrincipalManager
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    await _app_or_404(AppPrincipalManager(), app_id)
    async with db_registry.async_session() as session:
        row = await session.get(AppPrincipal, app_id)
        row.status = "revoked"
        await session.flush()
        await _write_audit("admin.app.revoked", {"app_id": app_id}, session=session)
    return await _app_view(app_id)


async def _app_view(app_id: str) -> dict:
    """The public shape of an app: its organizations and credentials, never
    token_hash."""
    from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager, AppPrincipalManager

    app = await AppPrincipalManager().get(app_id)
    if app is None:
        raise HTTPException(status_code=404, detail="app not found")
    orgs = await AppOrganizationManager().list_for_app(app_id)
    creds = await AppCredentialManager().list_for_app(app_id)
    return {
        "id": app.id,
        "name": app.name,
        "status": app.status,
        "created_at": app.created_at,
        "organizations": [_organization_view(row) for row in orgs],
        "credentials": [_credential_view(row) for row in creds],
    }


@router.post("/apps/{app_id}/organizations")
async def attach_organization(app_id: str, body: AttachOrganization):
    from sqlalchemy.exc import IntegrityError

    from letta.constants import DEFAULT_ORG_ID
    from letta.orm.app_principals import AppOrganization
    from letta.orm.app_security_managers import AppOrganizationManager, AppPrincipalManager
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry
    from letta.services.organization_manager import OrganizationManager

    await _app_or_404(AppPrincipalManager(), app_id)
    orgs = AppOrganizationManager()
    # the organization must exist (404 before any conflict check)
    try:
        await OrganizationManager().get_organization_by_id_async(body.organization_id)
    except Exception:
        raise HTTPException(status_code=404, detail="organization not found")
    try:
        async with db_registry.async_session() as session:
            if await orgs.list_for_app(app_id):
                raise HTTPException(status_code=409, detail="the app already has an organization")
            # at most one app per organization: check every attachment, then
            # attach and audit in the same transaction
            result = await session.execute(select(AppOrganization).where(AppOrganization.organization_id == body.organization_id))
            for row in result.scalars().all():
                if row.app_id != app_id:
                    raise HTTPException(status_code=409, detail="the organization belongs to another app")
            is_default = body.organization_id == DEFAULT_ORG_ID
            if is_default and not body.acknowledge_shared_default_org:
                raise HTTPException(
                    status_code=422, detail="attaching the default organization requires acknowledge_shared_default_org=true"
                )
            row = await orgs.attach(app_id, body.organization_id, acknowledged_shared_default=bool(body.acknowledge_shared_default_org), session=session)
            await _write_audit(
                "admin.app.organization.attached",
                {"app_id": app_id, "organization_id": body.organization_id, "acknowledged_shared_default": row.acknowledged_shared_default},
                session=session,
            )
    except IntegrityError:
        raise HTTPException(status_code=409, detail="the organization belongs to another app")
    return _organization_view(row)


@router.delete("/apps/{app_id}/organizations/{organization_id}")
async def detach_organization(app_id: str, organization_id: str):
    from letta.orm.app_principals import AppOrganization
    from letta.orm.app_security_managers import AppPrincipalManager
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    await _app_or_404(AppPrincipalManager(), app_id)
    async with db_registry.async_session() as session:
        row = await session.get(AppOrganization, (app_id, organization_id))
        if row is None:
            raise HTTPException(status_code=404, detail="the organization is not attached to the app")
        await session.delete(row)
        await session.flush()
        await _write_audit("admin.app.organization.detached", {"app_id": app_id, "organization_id": organization_id}, session=session)
    return {"detached": True, "organization_id": organization_id}


@router.post("/apps/{app_id}/credentials", response_model=AppCredentialResponse)
async def create_credential(app_id: str):
    """One transaction: the app row is locked for update first (a no-op on
    SQLite), so two concurrent creates cannot both pass the active-count
    check; the credential row and its audit event commit together."""
    from letta.orm.app_principals import AppPrincipal
    from letta.orm.app_security_managers import AppCredentialManager, AppPrincipalManager
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    await _app_or_404(AppPrincipalManager(), app_id)
    creds = AppCredentialManager()
    async with db_registry.async_session() as session:
        locked = await session.execute(select(AppPrincipal).where(AppPrincipal.id == app_id).with_for_update())
        app_row = locked.scalar_one()
        if app_row.status != "active":
            raise HTTPException(status_code=409, detail="the app is revoked")
        active = await _active_credential_count(session, app_id)
        if active >= _MAX_ACTIVE_CREDENTIALS:
            raise HTTPException(status_code=409, detail="the app already has the maximum number of active credentials")
        token = _generate_app_token()
        row, returned = await creds.create(app_id, token, session=session)
        if returned != token:  # pragma: no cover - the manager returns what it was given
            raise HTTPException(status_code=500, detail="credential creation failed")
        await _write_audit("admin.app.credential.created", {"app_id": app_id, "credential_id": row.id, "display_prefix": row.display_prefix}, session=session)
    return AppCredentialResponse(id=row.id, token=token, display_prefix=row.display_prefix)


@router.post("/apps/{app_id}/credentials/{credential_id}/revoke")
async def revoke_credential(app_id: str, credential_id: str):
    from letta.orm.app_security_managers import AppCredentialManager, AppPrincipalManager
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    await _app_or_404(AppPrincipalManager(), app_id)
    creds = AppCredentialManager()
    async with db_registry.async_session() as session:
        row = await creds.get(credential_id)
        if row is None or row.app_id != app_id:
            raise HTTPException(status_code=404, detail="credential not found")
        if row.revoked_at is None:
            await creds.revoke(credential_id, session=session)
        await _write_audit("admin.app.credential.revoked", {"app_id": app_id, "credential_id": credential_id, "display_prefix": row.display_prefix}, session=session)
    fresh = await creds.get(credential_id)
    return _credential_view(fresh)


@router.post("/apps/{app_id}/users")
async def create_user(app_id: str, body: AppUserCreate):
    from sqlalchemy.exc import IntegrityError

    from letta.orm.app_security_managers import AppOrganizationManager, AppPrincipalManager
    from letta.orm.user import User as UserModel
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    await _app_or_404(AppPrincipalManager(), app_id)
    attachments = await AppOrganizationManager().list_for_app(app_id)
    if not attachments:
        raise HTTPException(status_code=409, detail="the app has no organization")
    organization_id = attachments[0].organization_id
    async with db_registry.async_session() as session:
        duplicate = await session.execute(
            select(UserModel).where(
                UserModel.organization_id == organization_id,
                UserModel.external_issuer == body.external_issuer,
                UserModel.external_subject == body.external_subject,
            )
        )
        if duplicate.scalar_one_or_none() is not None:
            raise HTTPException(status_code=409, detail="a user with that external identity already exists in the organization")
        user = UserModel(
            id=f"user-{uuid.uuid4()}",
            name=body.name,
            organization_id=organization_id,
            external_issuer=body.external_issuer,
            external_subject=body.external_subject,
        )
        session.add(user)
        try:
            await session.flush()
        except IntegrityError:
            # a concurrent duplicate hit the partial unique index
            raise HTTPException(status_code=409, detail="a user with that external identity already exists in the organization")
        user_id = user.id
        await _write_audit(
            "admin.app.user.created",
            {"app_id": app_id, "organization_id": organization_id, "user_id": user_id},
            session=session,
        )
    return _user_view(user_id, organization_id)


def _user_view(user_id: str, organization_id: str) -> dict:
    return {"id": user_id, "organization_id": organization_id}


@router.patch("/apps/{app_id}/users/{user_id}")
async def link_user(app_id: str, user_id: str, body: AppUserLink):
    from sqlalchemy.exc import IntegrityError

    from letta.orm.app_security_managers import AppOrganizationManager, AppPrincipalManager
    from letta.orm.user import User as UserModel
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    await _app_or_404(AppPrincipalManager(), app_id)
    attachments = await AppOrganizationManager().list_for_app(app_id)
    if not attachments:
        raise HTTPException(status_code=409, detail="the app has no organization")
    organization_id = attachments[0].organization_id
    async with db_registry.async_session() as session:
        user = await session.get(UserModel, user_id)
        if user is None or user.organization_id != organization_id:
            raise HTTPException(status_code=404, detail="user not found in the app's organization")
        duplicate = await session.execute(
            select(UserModel).where(
                UserModel.organization_id == organization_id,
                UserModel.external_issuer == body.external_issuer,
                UserModel.external_subject == body.external_subject,
                UserModel.id != user_id,
            )
        )
        if duplicate.scalar_one_or_none() is not None:
            raise HTTPException(status_code=409, detail="a user with that external identity already exists in the organization")
        user.external_issuer = body.external_issuer
        user.external_subject = body.external_subject
        try:
            await session.flush()
        except IntegrityError:
            # a concurrent duplicate hit the partial unique index
            raise HTTPException(status_code=409, detail="a user with that external identity already exists in the organization")
        await _write_audit(
            "admin.app.user.linked",
            {"app_id": app_id, "organization_id": organization_id, "user_id": user_id},
            session=session,
        )
    return _user_view(user_id, organization_id)


@router.get("/posture")
async def get_posture():
    """The deployment's detailed security posture: the sandbox/audit
    detail that moved off the public health schema plus the enforcement
    facts. No secret or key material — the response is scanned against
    every configured secret class in the tests."""
    from letta.schemas.admin_posture import AdminPosture
    from letta.security.posture import build_posture

    return AdminPosture(**(await build_posture()))


async def _tool_any_org(tool_id: str):
    """The tool row by id ACROSS the deployment — the admin is
    deployment-wide, so an org-filtered read would 404 every tool
    outside the default organization. Returns (source, organization_id)
    or None when the id is unknown."""
    from letta.orm.tool import Tool as ToolModel
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    async with db_registry.async_session() as session:
        row = await session.get(ToolModel, tool_id)
        if row is None:
            return None
        return row, row.organization_id


@router.post("/tools/{tool_id}/network-grant")
async def grant_tool_network(tool_id: str):
    """Grant network egress to a tool: a provenance row whose hash is
    taken over the tool's source, requirements and type AS THEY ARE
    NOW. The lookup is deployment-wide (the admin is not org-scoped);
    an unknown id gets 404. The audit event names the tool's
    organization."""
    from letta.orm.app_security_managers import ToolNetworkGrantManager
    from letta.security.audit import AuditLogger

    found = await _tool_any_org(tool_id)
    if found is None:
        raise HTTPException(status_code=404, detail="tool not found")
    row, organization_id = found
    grant_hash = ToolNetworkGrantManager().compute_grant_hash(row)

    await ToolNetworkGrantManager().grant(tool_id=row.id, grant_hash=grant_hash, granted_by="admin")
    await AuditLogger().log(
        event_type="tool_network_grant_recorded",
        event_data={"tool_id": row.id, "organization_id": organization_id},
        scope="deployment",
        principal_id="admin",
        principal_scope="deployment",
        organization_id=None,
    )


@router.delete("/tools/{tool_id}/network-grant")
async def revoke_tool_network(tool_id: str):
    """Revoke a tool's network grant (deployment-wide lookup; unknown id
    gets 404; the audit event names the tool's organization)."""
    from letta.orm.app_security_managers import ToolNetworkGrantManager
    from letta.security.audit import AuditLogger

    found = await _tool_any_org(tool_id)
    if found is None:
        raise HTTPException(status_code=404, detail="tool not found")
    row, organization_id = found

    await ToolNetworkGrantManager().revoke(tool_id=row.id)
    await AuditLogger().log(
        event_type="tool_network_grant_revoked",
        event_data={"tool_id": row.id, "organization_id": organization_id},
        scope="deployment",
        principal_id="admin",
        principal_scope="deployment",
        organization_id=None,
    )
