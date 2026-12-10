"""Verified delegated identity (v0.16.44) — verification.

`verify_user_assertion()` checks an app's `X-Letta-User-Assertion`
token against the app's `AppIdentityConfig` and returns the verified
(issuer, subject, organization) triple for subject mapping.

Hard rules (plan v4):
- required claims: exp, iat, iss, aud, sub;
- the algorithm allowlist is enforced here, and the per-config
  `algorithms` subset again at decode time (`algorithms=[...]` given to
  PyJWT) — so `none` and every HS* algorithm are refused even when a
  configured key would otherwise accept them (key confusion);
- the key is selected by `kid`; when more than one key exists `kid` is
  required; the token's `alg` must match the selected key's `alg`
  (or key-type family for inline keys without `alg`);
- leeway is 60 seconds;
- **any** exception — including PyJWT's `TypeError` paths — collapses
  to `AppIdentityError`, which the dependency layer renders as a
  generic 401;
- tokens are never logged: `kid`, `iss` and `sub` may appear in logs
  and audit events, nothing else.

The deployment id lives in `deployment_state` (shared by replicas,
created with `set_if_absent` at first startup), read through an
in-memory cache — never from a file.
"""

import base64
import time
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import jwt as pyjwt

from letta.schemas.app_identity import (
    ALLOWED_ALGORITHMS,
    ASSERTION_MAX_LIFETIME_SECONDS,
    AppAssertionIdentityConfig,
    AppIdentityConfig,
    OidcIdentityConfig,
)

_LEEWAY_SECONDS = 60
_REQUIRED_CLAIMS = ("exp", "iat", "iss", "aud", "sub")
_DEPLOYMENT_ID_KEY = "deployment_id"
_DEPLOYMENT_ID_CACHE_TTL = 60

_deployment_id_cache: Tuple[Optional[str], float] = (None, 0.0)


class AppIdentityError(Exception):
    """The assertion failed verification. The dependency layer renders
    this as a generic 401 — the reason is never in the response."""


class UnknownKidIdentityError(AppIdentityError):
    """Verification failed because the token's `kid` is not among the
    known keys. With a `jwks_uri` configured, the dependency layer may
    attempt ONE rate-limited refresh and retry; without one it is a
    generic 401 like any other failure."""


@dataclass
class VerifiedSubject:
    issuer: str
    subject: str
    organization: Optional[str]
    key_id: Optional[str]


def _b64url_decode(part: str) -> bytes:
    padded = part + "=" * (-len(part) % 4)
    return base64.urlsafe_b64decode(padded)


def _alg_matches_key(alg: str, key: Dict) -> bool:
    """The token's `alg` must match the selected key's `alg` — or, for
    inline keys without `alg`, the key-type family. This runs AFTER the
    allowlist, so it can only ever match asymmetric algorithms."""
    key_alg = key.get("alg")
    if key_alg is not None:
        return alg == key_alg
    kty = key.get("kty")
    if kty == "RSA":
        return alg.startswith("RS")
    if kty == "EC":
        return alg.startswith("ES")
    if kty == "OKP":
        return alg == "EdDSA"
    return False


def _select_key(token: str, keys: list, configured_algorithms: List[str]) -> Tuple[Dict, str]:
    """Select the key by `kid`; require `kid` when more than one key
    exists; the token's `alg` must be in the allowlist AND the config's
    subset AND match the selected key."""
    try:
        header = pyjwt.get_unverified_header(token)
    except Exception as e:
        raise AppIdentityError("unreadable token header") from e
    kid = header.get("kid")
    alg = header.get("alg")
    if alg not in ALLOWED_ALGORITHMS:
        # `none`, HS*, and anything unknown die here — before any key
        # material is considered
        raise AppIdentityError("algorithm not allowed")
    if alg not in configured_algorithms:
        raise AppIdentityError("algorithm not configured")
    if len(keys) > 1 and not kid:
        raise AppIdentityError("kid required")
    candidates = [k for k in keys if kid is None or k.get("kid") == kid]
    if not candidates:
        raise UnknownKidIdentityError("unknown kid")
    for key in candidates:
        if _alg_matches_key(alg, key):
            return key, alg
    raise AppIdentityError("alg does not match the key")


def _pyjwt_key(key: Dict):
    """A JWK dict → the key object PyJWT signs with."""
    if "kty" in key:
        return pyjwt.PyJWK(key).key
    return key


def _verify_common(alg: str, key: Dict, token: str, expected_issuer: str, expected_audiences: List[str], max_age: Optional[int], max_lifetime: Optional[int] = None) -> Dict:
    audience = expected_audiences[0] if len(expected_audiences) == 1 else expected_audiences
    try:
        payload = pyjwt.decode(
            token,
            key=_pyjwt_key(key),
            algorithms=[alg],
            audience=audience,
            issuer=expected_issuer,
            leeway=_LEEWAY_SECONDS,
            options={"require": list(_REQUIRED_CLAIMS), "verify_aud": True, "verify_iss": True, "verify_exp": True},
        )
    except Exception as e:
        raise AppIdentityError("verification failed") from e

    now = time.time()
    iat = payload.get("iat")
    exp = payload.get("exp")
    if not isinstance(iat, (int, float)) or not isinstance(exp, (int, float)):
        raise AppIdentityError("iat and exp must be numeric")
    # the 300 s lifetime cap is the app_assertion rule ONLY — OIDC ID
    # tokens legitimately live an hour, so `max_lifetime` is None there
    # and OIDC relies on `max_token_age_seconds` and the token's own exp
    if max_lifetime is not None and exp - iat > max_lifetime + _LEEWAY_SECONDS:
        raise AppIdentityError("token over the lifetime cap")
    if max_age is not None and (now - iat) > max_age + _LEEWAY_SECONDS:
        raise AppIdentityError("token over max_token_age")
    return payload


async def get_deployment_id_async() -> str:
    """The deployment id: created once in `deployment_state` (shared by
    replicas via `set_if_absent`), read through an in-memory cache with
    a short TTL."""
    global _deployment_id_cache
    cached, at = _deployment_id_cache
    now = time.monotonic()
    if cached is not None and (now - at) < _DEPLOYMENT_ID_CACHE_TTL:
        return cached

    from letta.orm.deployment_state import DeploymentStateManager

    manager = DeploymentStateManager()
    await manager.set_if_absent(_DEPLOYMENT_ID_KEY, str(uuid.uuid4()))
    value = await manager.get(_DEPLOYMENT_ID_KEY)
    if not value:
        raise AppIdentityError("deployment id unavailable")
    _deployment_id_cache = (value, now)
    return value


def reset_deployment_id_cache() -> None:
    """Test helper: drop the in-memory cache so a test sees the store."""
    global _deployment_id_cache
    _deployment_id_cache = (None, 0.0)


def verify_app_assertion(
    token: str,
    config: AppAssertionIdentityConfig,
    app_id: str,
    deployment_id: str,
    organization_claim: Optional[str] = None,
) -> VerifiedSubject:
    """Verify an inline-key app assertion: `iss` must be the app id,
    `aud` must be the deployment id, the lifetime capped by the config
    (≤ 300 s). The organization claim's name lives on the parent
    config; the claim value is carried through for mapping."""
    key, alg = _select_key(token, config.public_keys, config.algorithms)
    payload = _verify_common(alg, key, token, app_id, [deployment_id], None, max_lifetime=config.max_lifetime_seconds)
    try:
        header = pyjwt.get_unverified_header(token)
    except Exception as e:
        raise AppIdentityError("unreadable token header") from e
    organization = payload.get(organization_claim) if organization_claim else None
    return VerifiedSubject(issuer=payload["iss"], subject=str(payload["sub"]), organization=organization, key_id=header.get("kid"))


def verify_oidc(token: str, config: OidcIdentityConfig, keys: List[Dict], organization_claim: Optional[str] = None) -> VerifiedSubject:
    """Verify an OIDC ID token against the configured issuer/audiences
    and the resolved key set (inline `jwks` or fetched JWKS). The
    organization claim's name lives on the parent config."""
    key, alg = _select_key(token, keys, config.algorithms)
    payload = _verify_common(alg, key, token, config.issuer, config.audiences, config.max_token_age_seconds)
    subject = payload.get(config.subject_claim or "sub")
    if not subject:
        raise AppIdentityError("subject claim missing")
    try:
        header = pyjwt.get_unverified_header(token)
    except Exception as e:
        raise AppIdentityError("unreadable token header") from e
    organization = payload.get(organization_claim) if organization_claim else None
    return VerifiedSubject(issuer=payload["iss"], subject=str(subject), organization=organization, key_id=header.get("kid"))


def verify_user_assertion(
    token: str,
    config: AppIdentityConfig,
    app_id: str,
    deployment_id: str,
    jwks_keys: Optional[List[Dict]] = None,
) -> VerifiedSubject:
    """The entry point: dispatch on the configured mechanism. `oidc`
    receives the already-resolved key set (inline or fetched). Every
    failure — including PyJWT's `TypeError` paths — becomes
    `AppIdentityError`."""
    try:
        if config.app_assertion is not None:
            return verify_app_assertion(token, config.app_assertion, app_id, deployment_id, organization_claim=config.organization_claim)
        if config.oidc is not None:
            keys = jwks_keys
            if keys is None:
                inline = config.oidc.jwks or {}
                keys = inline.get("keys", []) if isinstance(inline, dict) and "keys" in inline else (inline or [])
            return verify_oidc(token, config.oidc, keys, organization_claim=config.organization_claim)
        raise AppIdentityError("no identity mechanism configured")
    except AppIdentityError:
        raise
    except Exception as e:
        raise AppIdentityError("verification failed") from e
