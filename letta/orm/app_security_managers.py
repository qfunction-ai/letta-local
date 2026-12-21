"""Managers for application principals, credentials, organizations, security
overrides, and network grants.

Minimal surface (create, get, list) — nothing uses these at runtime yet.
Sessions come from db_registry.async_session(), the same pattern as
AuditLogger. AppCredentialManager never stores or logs the plaintext
token: only its SHA-256 hash and a display prefix.
"""

import hashlib
import hmac
import logging
import uuid
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from pydantic import BaseModel

from letta.orm.agent_security_overrides import AgentSecurityOverride, ToolNetworkGrant
from letta.orm.app_principals import AppCredential, AppOrganization, AppPrincipal


class AppPrincipalManager:
    """Creates and reads app principals."""

    async def create(self, name: str, identity_config: Optional[dict] = None, session=None) -> AppPrincipal:
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        if session is not None:
            principal = AppPrincipal(id=f"app-{uuid.uuid4()}", name=name, identity_config=identity_config)
            session.add(principal)
            await session.flush()
            return principal

        async with db_registry.async_session() as own:
            principal = AppPrincipal(id=f"app-{uuid.uuid4()}", name=name, identity_config=identity_config)
            own.add(principal)
            await own.flush()
            return principal

    async def get(self, principal_id: str) -> Optional[AppPrincipal]:
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            return await session.get(AppPrincipal, principal_id)

    async def set_identity_config(self, principal_id: str, identity_config: Optional[dict]) -> Optional[AppPrincipal]:
        """Write (or clear) the app's identity configuration. The config
        is validated by the caller (AppIdentityConfig) — the route's
        audit records the mechanism, never the key material."""
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            principal = await session.get(AppPrincipal, principal_id)
            if principal is None:
                return None
            principal.identity_config = identity_config
            principal.updated_at = datetime.now(timezone.utc)
            await session.commit()
            await session.refresh(principal)
            return principal

    async def list(self) -> List[AppPrincipal]:
        from sqlalchemy import select

        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            result = await session.execute(select(AppPrincipal).order_by(AppPrincipal.created_at))
            return list(result.scalars().all())


class AppOrganizationManager:
    """Attaches organizations to app principals (at most one app per organization)."""

    async def attach(self, principal_id: str, organization_id: str, acknowledged_shared_default: bool = False, session=None) -> AppOrganization:
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        if session is not None:
            row = AppOrganization(
                app_id=principal_id, organization_id=organization_id, acknowledged_shared_default=acknowledged_shared_default
            )
            session.add(row)
            await session.flush()
            return row

        async with db_registry.async_session() as own:
            row = AppOrganization(
                app_id=principal_id, organization_id=organization_id, acknowledged_shared_default=acknowledged_shared_default
            )
            own.add(row)
            await own.flush()
            return row

    async def get(self, principal_id: str, organization_id: str) -> Optional[AppOrganization]:
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            return await session.get(AppOrganization, (principal_id, organization_id))

    async def list_for_app(self, principal_id: str) -> List[AppOrganization]:
        from sqlalchemy import select

        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            stmt = select(AppOrganization).where(AppOrganization.app_id == principal_id).order_by(AppOrganization.created_at)
            result = await session.execute(stmt)
            return list(result.scalars().all())


# the last_used_at throttle window (seconds): see the verify() write
LAST_USED_WRITE_WINDOW_SECONDS = 60


class AppCredentialManager:
    """Creates and verifies hashed application credentials.

    The plaintext token exists only in memory: create() returns it once,
    and nothing stores or logs it — only its SHA-256 hash and a display
    prefix.
    """

    @staticmethod
    def hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    @staticmethod
    def display_prefix(token: str) -> str:
        # the first 14 characters: the "llapp_" prefix plus the 8 random
        # middle characters — never enough to reconstruct or guess the
        # secret part
        return token[:14]

    async def create(self, principal_id: str, token: str, session=None) -> Tuple[AppCredential, str]:
        """Create a credential for the app. Returns (row, plaintext_token) —
        the token is returned once for the caller to hand out; it is not
        persisted. With a caller session, the row joins that transaction
        (flushed, not committed)."""
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        if session is not None:
            row = AppCredential(
                id=f"appcred-{uuid.uuid4()}",
                app_id=principal_id,
                token_hash=self.hash_token(token),
                display_prefix=self.display_prefix(token),
            )
            session.add(row)
            await session.flush()
            return row, token

        async with db_registry.async_session() as own:
            row = AppCredential(
                id=f"appcred-{uuid.uuid4()}",
                app_id=principal_id,
                token_hash=self.hash_token(token),
                display_prefix=self.display_prefix(token),
            )
            own.add(row)
            await own.flush()
            return row, token

    async def verify(self, token: str) -> Optional[AppCredential]:
        """Constant-time credential check: hash, look up, compare digests,
        refuse revoked credentials and credentials of revoked apps. Returns
        the row when the token is valid and its app is active, None
        otherwise."""
        from sqlalchemy import select

        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        token_hash = self.hash_token(token)
        async with db_registry.async_session() as session:
            stmt = select(AppCredential).where(AppCredential.token_hash == token_hash)
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return None
            if not hmac.compare_digest(row.token_hash, token_hash):
                return None
            if row.revoked_at is not None:
                return None
            app = await session.get(AppPrincipal, row.app_id)
            if app is None or app.status != "active":
                return None
            # the last_used_at write is throttled to one write per
            # credential per LAST_USED_WRITE_WINDOW seconds: the column is
            # display metadata (the admin's credential listing), never a
            # decision input, so a one-minute floor on its freshness is
            # invisible to any consumer while a hot credential stops
            # writing on every request
            _now = datetime.now(timezone.utc)
            stored = row.last_used_at
            if stored is not None and stored.tzinfo is None:
                # a naive stored value reads as UTC (the column is
                # timestamptz on Postgres; SQLite may hand back naive)
                stored = stored.replace(tzinfo=timezone.utc)
            if stored is None or (_now - stored).total_seconds() >= LAST_USED_WRITE_WINDOW_SECONDS:
                row.last_used_at = _now
                await session.flush()
            return row

    async def revoke(self, credential_id: str, session=None) -> None:
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        if session is not None:
            row = await session.get(AppCredential, credential_id)
            if row is not None and row.revoked_at is None:
                row.revoked_at = datetime.now(timezone.utc)
                await session.flush()
            return

        async with db_registry.async_session() as own:
            row = await own.get(AppCredential, credential_id)
            if row is not None and row.revoked_at is None:
                row.revoked_at = datetime.now(timezone.utc)
                await own.flush()

    async def get(self, credential_id: str) -> Optional[AppCredential]:
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            return await session.get(AppCredential, credential_id)

    async def list_for_app(self, principal_id: str) -> List[AppCredential]:
        from sqlalchemy import select

        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            stmt = select(AppCredential).where(AppCredential.app_id == principal_id).order_by(AppCredential.created_at)
            result = await session.execute(stmt)
            return list(result.scalars().all())


class AgentSecurityOverrideManager:
    """Records explicit per-agent security opt-outs, with who set them."""

    async def upsert(self, agent_id: str, kind: str, value: Optional[dict], set_by: str) -> AgentSecurityOverride:
        """Insert or replace the (agent_id, kind) row. A repeated write
        is a normal update, never an IntegrityError."""
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            row = AgentSecurityOverride(agent_id=agent_id, kind=kind, value=value, set_by=set_by)
            await session.merge(row)
            await session.flush()
            return row

    # older name kept: callers that mean "write the row, whatever is
    # there already" should use upsert
    async def create(self, agent_id: str, kind: str, value: Optional[dict], set_by: str) -> AgentSecurityOverride:
        return await self.upsert(agent_id, kind, value, set_by)

    async def get(self, agent_id: str, kind: str) -> Optional[AgentSecurityOverride]:
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            return await session.get(AgentSecurityOverride, (agent_id, kind))

    async def revoke(self, agent_id: str, kind: str) -> None:
        """Remove the (agent_id, kind) row if it exists."""
        from sqlalchemy import delete

        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            await session.execute(delete(AgentSecurityOverride).where(AgentSecurityOverride.agent_id == agent_id, AgentSecurityOverride.kind == kind))
            await session.commit()

    async def list_for_agent(self, agent_id: str) -> List[AgentSecurityOverride]:
        from sqlalchemy import select

        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            stmt = select(AgentSecurityOverride).where(AgentSecurityOverride.agent_id == agent_id).order_by(AgentSecurityOverride.kind)
            result = await session.execute(stmt)
            return list(result.scalars().all())


_grants_store_warned = False
logger = logging.getLogger(__name__)


class ToolNetworkGrantManager:
    """Per-tool network grants."""

    @staticmethod
    def compute_grant_hash(tool) -> str:
        """SHA-256 over a canonical JSON of the tool's source code, pip and
        npm requirements, and source type/language — sorted keys, so the
        hash changes whenever any of them change. Requirements arrive as
        pydantic models on the pydantic Tool and as JSON columns on the
        ORM row, so both normalize to the same plain structures (lists of
        dicts in stored order, strings as they are); an enum source type
        hashes as its value. The ORM row and its to_pydantic() MUST hash
        identically."""
        import json

        def _plain(value):
            items = value if isinstance(value, list) else ([] if value is None else [value])
            out = []
            for item in items:
                if isinstance(item, BaseModel):
                    # exclude_none: a stored {"name": "requests"} (JSON
                    # columns keep whatever was written) becomes
                    # PipRequirement(name=..., version=None), and the row
                    # and the model must hash identically
                    out.append(item.model_dump(exclude_none=True))
                elif isinstance(item, dict):
                    out.append({k: v for k, v in item.items() if v is not None})
                else:
                    out.append(str(item))
            return out

        def _schema_plain(value):
            # the single upsert stores {} and the bulk import stores None
            # for an absent schema (and [] for an empty list) — all three
            # must hash as one value, or switching paths voids an
            # unchanged tool's grant
            if value is None or value == {} or value == []:
                return None
            return value

        source_type = getattr(tool, "source_type", "") or ""
        source_type = source_type.value if hasattr(source_type, "value") else str(source_type)
        tool_type = getattr(tool, "tool_type", "") or ""
        tool_type = tool_type.value if hasattr(tool_type, "value") else str(tool_type)
        canonical = {
            "source_code": tool.source_code,
            "pip_requirements": _plain(tool.pip_requirements),
            "npm_requirements": _plain(tool.npm_requirements),
            "source_type": source_type,
            # the tool's TYPE is part of what a grant covers (the
            # docstrings say so): switching custom→mcp voids the grant
            "tool_type": tool_type,
            # v0.16.44 security fix: the tool's identity is part of what a
            # grant covers — renaming the tool or changing its schemas
            # voids the grant with its audit event (grant_covered in
            # tool_manager). Sorted-keys JSON keeps the ORM row and its
            # to_pydantic() identical.
            "name": getattr(tool, "name", None),
            "json_schema": _schema_plain(getattr(tool, "json_schema", None)),
            "args_json_schema": _schema_plain(getattr(tool, "args_json_schema", None)),
        }
        encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    async def grant(self, tool_id: str, grant_hash: str, granted_by: str) -> ToolNetworkGrant:
        """Upsert: granting a tool that already has a row updates the
        hash, the granter and the timestamp — never a primary-key 500."""
        from datetime import datetime, timezone

        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            row = await session.get(ToolNetworkGrant, tool_id)
            if row is None:
                row = ToolNetworkGrant(tool_id=tool_id, grant_hash=grant_hash, granted_by=granted_by)
                session.add(row)
            else:
                row.grant_hash = grant_hash
                row.granted_by = granted_by
                row.created_at = datetime.now(timezone.utc)
            await session.flush()
            return row

    async def get(self, tool_id: str) -> Optional[ToolNetworkGrant]:
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            return await session.get(ToolNetworkGrant, tool_id)

    async def list(self) -> List[ToolNetworkGrant]:
        from sqlalchemy import select

        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            result = await session.execute(select(ToolNetworkGrant).order_by(ToolNetworkGrant.created_at))
            return list(result.scalars().all())

    async def revoke(self, tool_id: str) -> None:
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            row = await session.get(ToolNetworkGrant, tool_id)
            if row is not None:
                await session.delete(row)
                await session.flush()

    async def has_valid_grant(self, tool) -> bool:
        """v0.16.44: whether this tool may promote allow_tcp_connect — a
        grant row exists for it AND its hash still matches the tool's
        source, requirements and type at run time. Fail closed: on any
        lookup error (SQLite, a missing table, a transient failure) the
        answer is no network, with a warning logged once."""
        try:
            grant = await self.get(tool.id)
            if grant is None:
                return False
            return grant.grant_hash == self.compute_grant_hash(tool)
        except Exception as e:
            global _grants_store_warned
            if not _grants_store_warned:
                logger.warning(
                    f"network grants unreadable ({type(e).__name__}) — no tool gets network egress until the grants store answers"
                )
                _grants_store_warned = True
            return False
