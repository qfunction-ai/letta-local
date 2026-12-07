from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import CheckConstraint, Index, String, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from letta.orm.mixins import OrganizationMixin
from letta.orm.sqlalchemy_base import SqlalchemyBase
from letta.schemas.user import User as PydanticUser

if TYPE_CHECKING:
    from letta.orm import Job, Organization


class User(SqlalchemyBase, OrganizationMixin):
    """User ORM class"""

    __tablename__ = "users"
    __pydantic_model__ = PydanticUser
    __table_args__ = (
        CheckConstraint(
            "(external_issuer IS NULL AND external_subject IS NULL) "
            "OR (external_issuer IS NOT NULL AND external_subject IS NOT NULL)",
            name="ck_users_external_identity_pair",
        ),
        Index(
            "uq_users_external_identity",
            "organization_id",
            "external_issuer",
            "external_subject",
            unique=True,
            postgresql_where=text("external_issuer IS NOT NULL AND external_subject IS NOT NULL"),
            sqlite_where=text("external_issuer IS NOT NULL AND external_subject IS NOT NULL"),
        ),
    )

    name: Mapped[str] = mapped_column(nullable=False, doc="The display name of the user.")

    # v0.16.44: external identity. Both columns are set or both are NULL
    # (CHECK); within an organization the pair is unique (partial index).
    external_issuer: Mapped[Optional[str]] = mapped_column(
        String, nullable=True, doc="The identity provider's issuer URL for externally-provisioned users."
    )
    external_subject: Mapped[Optional[str]] = mapped_column(
        String, nullable=True, doc="The identity provider's subject claim for externally-provisioned users."
    )

    # relationships
    organization: Mapped["Organization"] = relationship("Organization", back_populates="users")
    jobs: Mapped[List["Job"]] = relationship(
        "Job", back_populates="user", doc="the jobs associated with this user.", cascade="all, delete-orphan"
    )

    # TODO: Add this back later potentially
    # tokens: Mapped[List["Token"]] = relationship("Token", back_populates="user", doc="the tokens associated with this user.")
