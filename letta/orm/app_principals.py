"""ORM models for application principals, organizations, and credentials.

Nothing uses these at runtime yet; the schema round only creates them.
Each model carries exactly the columns its migration creates — alembic
check compares the model against the migrations, and extra mixin columns
show up as drift.
"""

import uuid
from datetime import datetime
from typing import List, Optional

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, String, text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON as _CompatJSON

from letta.orm.base import Base

# JSONB on Postgres (the migration's type), plain JSON on SQLite; the
# declared type stays JSONB so alembic check sees no drift.
JsonOrJsonb = JSONB().with_variant(_CompatJSON(), "sqlite")


class AppPrincipal(Base):
    """An application principal: holds credentials and organizations."""

    __tablename__ = "app_principals"
    __table_args__ = (CheckConstraint("status IN ('active', 'revoked')", name="ck_app_principals_status"),)

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: f"app-{uuid.uuid4()}", doc="The app principal ID (app-<uuid4>).")
    name: Mapped[str] = mapped_column(String, nullable=False, doc="The application's display name.")
    status: Mapped[str] = mapped_column(
        String, nullable=False, server_default="active", doc="'active' or 'revoked'; revoked apps authenticate as nothing."
    )
    identity_config: Mapped[Optional[dict]] = mapped_column(
        JsonOrJsonb, nullable=True, doc="Identity-provider configuration for the app."
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), doc="When the app was created."
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), doc="When the app was last written."
    )

    organizations: Mapped[List["AppOrganization"]] = relationship(back_populates="app", cascade="all, delete-orphan")
    credentials: Mapped[List["AppCredential"]] = relationship(back_populates="app", cascade="all, delete-orphan")


class AppOrganization(Base):
    """An organization attached to an app. One organization belongs to at most one app."""

    __tablename__ = "app_organizations"
    __table_args__ = (
        UniqueConstraint("organization_id", name="uq_app_organizations_organization_id"),
    )

    app_id: Mapped[str] = mapped_column(
        String, ForeignKey("app_principals.id", ondelete="CASCADE"), primary_key=True, doc="The app the organization belongs to."
    )
    organization_id: Mapped[str] = mapped_column(
        String, ForeignKey("organizations.id"), primary_key=True, doc="The organization (UNIQUE: at most one app per organization)."
    )
    acknowledged_shared_default: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=text("false"),
        doc="Whether the app acknowledged the organization's shared default security posture.",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), doc="When the organization was attached."
    )

    app: Mapped["AppPrincipal"] = relationship(back_populates="organizations")


class AppCredential(Base):
    """A hashed application credential. The plaintext token is never stored."""

    __tablename__ = "app_credentials"
    __table_args__ = (UniqueConstraint("token_hash", name="uq_app_credentials_token_hash"),)

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: f"appcred-{uuid.uuid4()}", doc="The credential ID.")
    app_id: Mapped[str] = mapped_column(
        String, ForeignKey("app_principals.id", ondelete="CASCADE"), nullable=False, doc="The app this credential belongs to."
    )
    token_hash: Mapped[str] = mapped_column(
        String, nullable=False, doc="SHA-256 hex digest of the bearer token; the plaintext token is never stored."
    )
    display_prefix: Mapped[str] = mapped_column(String, nullable=False, doc="A short non-secret prefix for log-safe display.")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), doc="When the credential was created."
    )
    last_used_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, doc="When the credential last authenticated successfully."
    )
    revoked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, doc="When the credential was revoked; revoked credentials never verify."
    )

    app: Mapped["AppPrincipal"] = relationship(back_populates="credentials")
