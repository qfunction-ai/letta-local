from datetime import datetime
from typing import Dict, Optional

from sqlalchemy import JSON, DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from letta.orm.base import Base


class SandboxConfigUpgradeStrip(Base):
    """The upgrade's restore record: what the pre-.44 sandbox network
    strip removed from each config (the migration e5f6a7b8c9d0 writes
    these; the downgrade restores from them). Declared here so the
    table lives in Base.metadata — otherwise autogenerate wants to drop
    it. Columns match the migration exactly; this deliberately inherits
    the plain declarative Base, NOT SqlalchemyBase, because the latter's
    meta mixin adds created_at/updated_at/is_deleted/audit columns the
    migration does not create (autogenerate would then want to add
    them)."""

    __tablename__ = "sandbox_config_upgrade_strips"

    id: Mapped[str] = mapped_column(String, primary_key=True, nullable=False)
    sandbox_config_id: Mapped[str] = mapped_column(String, nullable=False, doc="The config the fields were stripped from.")
    organization_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, doc="The config's organization.")
    removed: Mapped[Dict] = mapped_column(JSON, nullable=False, doc="The removed fields and their values.")
    stripped_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, doc="When the strip ran.")
