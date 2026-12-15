"""The per-app identity configuration (v0.16.44).

`AppIdentityConfig` validates what an operator writes into
`app_principals.identity_config` (JSON). Two independent mechanisms:

- `app_assertion`: the app's clients present a signed assertion
  (header `X-Letta-User-Assertion`) whose public keys are configured
  inline. The audience is the deployment id; `iss` must be the app id;
  the lifetime is capped at 300 seconds.
- `oidc`: the assertion is an OIDC ID token — issuer, audiences, keys
  from a `jwks_uri` (https, fetched and cached) or inline `jwks`.

Either may be configured (exactly one today). `provisioning` governs
subject mapping: `preprovisioned` (default — the subject's user row
must already exist) or `jit` (upsert on the unique index).
`organization_claim` is required when the app serves more than one
organization: a subject that matches in two organizations is refused
rather than guessed.
"""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

# the algorithm allowlist: asymmetric signing algorithms only — never
# `none`, never any HS* family (key confusion), per plan v4
ALLOWED_ALGORITHMS = {"RS256", "RS384", "ES256", "ES384", "EdDSA"}

ASSERTION_MAX_LIFETIME_SECONDS = 300

APP_ASSERTION_HEADER = "X-Letta-User-Assertion"


class OidcIdentityConfig(BaseModel):
    """OIDC ID-token verification settings."""

    issuer: str = Field(description="The expected `iss` (exact match).")
    audiences: List[str] = Field(description="The accepted `aud` values (any of).")
    jwks_uri: Optional[str] = Field(None, description="The JWKS URL (https only). Mutually exclusive with `jwks`.")
    jwks: Optional[Dict] = Field(None, description="An inline JWKS document. Mutually exclusive with `jwks_uri`.")
    algorithms: List[str] = Field(description="The accepted signature algorithms — a subset of the allowlist.")
    subject_claim: str = Field("sub", description="The claim carrying the external subject.")
    max_token_age_seconds: Optional[int] = Field(
        None, description="The maximum age (iat to now); older tokens are refused."
    )

    @field_validator("jwks_uri")
    @classmethod
    def _uri_must_be_https(cls, v):
        if v is not None and not v.startswith("https://"):
            raise ValueError("jwks_uri must be https")
        return v

    @field_validator("algorithms")
    @classmethod
    def _algorithms_in_allowlist(cls, v):
        if not v:
            raise ValueError("algorithms must not be empty")
        for alg in v:
            if alg not in ALLOWED_ALGORITHMS:
                raise ValueError(f"algorithm {alg!r} is not allowed; allowed: {sorted(ALLOWED_ALGORITHMS)}")
        if len(set(v)) != len(v):
            raise ValueError("algorithms must not repeat")
        return v

    @model_validator(mode="after")
    def _exactly_one_key_source(self):
        if (self.jwks_uri is None) == (self.jwks is None):
            raise ValueError("exactly one of jwks_uri or jwks must be set")
        return self


class AppAssertionIdentityConfig(BaseModel):
    """Inline-key app-assertion verification settings."""

    public_keys: List[Dict] = Field(description="The accepted public keys as inline JWK dicts.")
    algorithms: List[str] = Field(description="The accepted signature algorithms — a subset of the allowlist.")
    max_lifetime_seconds: int = Field(
        300, description="The maximum token lifetime (exp - iat); capped at 300 seconds."
    )

    @field_validator("public_keys")
    @classmethod
    def _keys_must_exist(cls, v):
        if not v:
            raise ValueError("public_keys must not be empty")
        for key in v:
            if not isinstance(key, dict) or not key.get("kty"):
                raise ValueError("each public key must be a JWK dict with at least 'kty'")
        return v

    @field_validator("algorithms")
    @classmethod
    def _algorithms_in_allowlist(cls, v):
        if not v:
            raise ValueError("algorithms must not be empty")
        for alg in v:
            if alg not in ALLOWED_ALGORITHMS:
                raise ValueError(f"algorithm {alg!r} is not allowed; allowed: {sorted(ALLOWED_ALGORITHMS)}")
        if len(set(v)) != len(v):
            raise ValueError("algorithms must not repeat")
        return v

    @field_validator("max_lifetime_seconds")
    @classmethod
    def _lifetime_capped(cls, v):
        if v > ASSERTION_MAX_LIFETIME_SECONDS:
            raise ValueError(f"max_lifetime_seconds is capped at {ASSERTION_MAX_LIFETIME_SECONDS}")
        if v <= 0:
            raise ValueError("max_lifetime_seconds must be positive")
        return v


class AppIdentityConfig(BaseModel):
    """The whole per-app identity configuration."""

    oidc: Optional[OidcIdentityConfig] = None
    app_assertion: Optional[AppAssertionIdentityConfig] = None
    provisioning: Literal["preprovisioned", "jit"] = "preprovisioned"
    organization_claim: Optional[str] = Field(
        None,
        description="The claim carrying the organization. REQUIRED when the app serves more than one organization.",
    )

    @model_validator(mode="after")
    def _exactly_one_mechanism(self):
        if (self.oidc is None) == (self.app_assertion is None):
            raise ValueError("exactly one of oidc or app_assertion must be configured")
        return self
