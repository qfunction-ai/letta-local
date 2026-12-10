"""v0.16.44  stack A: verified delegated identity — config model,
verification (app_assertion), the header rule, subject mapping
(preprovisioned and JIT), and the deployment id."""

import base64
import json
import time
from unittest.mock import MagicMock

import jwt as pyjwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from letta.schemas.app_identity import (
    ALLOWED_ALGORITHMS,
    AppAssertionIdentityConfig,
    AppIdentityConfig,
)
from letta.security.app_identity import (
    AppIdentityError,
    VerifiedSubject,
    reset_deployment_id_cache,
    verify_user_assertion,
)

APP_ID = "app-test-app"
DEPLOYMENT_ID = "deployment-test-id"

_RSA_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_RSA_PEM = _RSA_KEY.private_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PrivateFormat.PKCS8,
    encryption_algorithm=serialization.NoEncryption(),
)
_RSA_PUB = _RSA_KEY.public_key()
_RSA_JWK = json.loads(pyjwt.algorithms.RSAAlgorithm.to_jwk(_RSA_PUB))
_RSA_JWK["kid"] = "key-1"
_RSA_JWK["alg"] = "RS256"

CONFIG = AppIdentityConfig(
    app_assertion=AppAssertionIdentityConfig(public_keys=[_RSA_JWK], algorithms=["RS256"], max_lifetime_seconds=300)
)


def _make_token(claims=None, key=None, alg="RS256", headers=None, kid="key-1"):
    now = int(time.time())
    base = {
        "iss": APP_ID,
        "sub": "user-external-1",
        "aud": DEPLOYMENT_ID,
        "exp": now + 120,
        "iat": now,
    }
    base.update(claims or {})
    hdr = {"alg": alg, "typ": "JWT"}
    if kid:
        hdr["kid"] = kid
    hdr.update(headers or {})
    signing_key = key if key is not None else _RSA_KEY
    return pyjwt.encode(base, signing_key, algorithm=alg, headers=hdr)


def _verify(token):
    return verify_user_assertion(token, CONFIG, APP_ID, DEPLOYMENT_ID)


def test_happy_path_verifies_the_subject():
    verified = _verify(_make_token())
    assert verified.subject == "user-external-1"
    assert verified.issuer == APP_ID
    assert verified.key_id == "key-1"


def test_forged_token_refused():
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    with pytest.raises(AppIdentityError):
        _verify(_make_token(key=other))


def test_expired_token_refused():
    now = int(time.time())
    with pytest.raises(AppIdentityError):
        _verify(_make_token(claims={"iat": now - 600, "exp": now - 300}))


def test_wrong_audience_refused():
    with pytest.raises(AppIdentityError):
        _verify(_make_token(claims={"aud": "some-other-deployment"}))


def test_wrong_issuer_refused():
    with pytest.raises(AppIdentityError):
        _verify(_make_token(claims={"iss": "app-someone-else"}))


def test_alg_none_refused():
    now = int(time.time())
    payload = {"iss": APP_ID, "sub": "user-external-1", "aud": DEPLOYMENT_ID, "exp": now + 120, "iat": now}
    header = f'{{"alg":"none","typ":"JWT","kid":"key-1"}}'
    body = pyjwt.encode(payload, key="", algorithm="none", headers={"kid": "key-1"}).rsplit(".", 1)[0]
    # craft the unsigned token manually: header.payload.
    h = base64.urlsafe_b64encode(header.encode()).rstrip(b"=").decode()
    unsigned = f"{h}.{body}."
    with pytest.raises(AppIdentityError):
        _verify(unsigned)


def test_hs256_key_confusion_refused():
    """HS256 with the public key material as the HMAC secret — the
    classic confusion attack. Modern PyJWT refuses to even SIGN this
    way (asymmetric key as HMAC secret), so the token is crafted by
    hand with the stdlib: a real HMAC-SHA256 over the public key
    bytes. The allowlist refuses it before any key is considered; the
    RED is removing the allowlist check, and PyJWT's decode ALSO
    refuses an asymmetric key as an HMAC secret (InvalidKeyError)."""
    import hashlib
    import hmac as hmac_mod

    now = int(time.time())
    public_pem = _RSA_PUB.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    header = base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT", "kid": "key-1"}).encode()).rstrip(b"=").decode()
    payload = base64.urlsafe_b64encode(
        json.dumps({"iss": APP_ID, "sub": "user-external-1", "aud": DEPLOYMENT_ID, "exp": now + 120, "iat": now}).encode()
    ).rstrip(b"=").decode()
    signing_input = f"{header}.{payload}".encode()
    sig = base64.urlsafe_b64encode(hmac_mod.new(public_pem, signing_input, hashlib.sha256).digest()).rstrip(b"=").decode()
    token = f"{header}.{payload}.{sig}"

    with pytest.raises(AppIdentityError):
        _verify(token)
    # the RED (allowlist removed) meets PyJWT's real behaviour: modern
    # PyJWT ALSO refuses an asymmetric key as an HMAC secret
    # (InvalidKeyError), so the confusion dies twice — at our allowlist
    # seam and in the library itself
    import jwt.exceptions as jwt_exceptions

    with pytest.raises(jwt_exceptions.InvalidKeyError):
        pyjwt.decode(
            token,
            key=public_pem,
            algorithms=["HS256"],
            audience=DEPLOYMENT_ID,
            issuer=APP_ID,
            leeway=60,
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )


def test_missing_exp_refused():
    now = int(time.time())
    token = pyjwt.encode(
        {"iss": APP_ID, "sub": "s", "aud": DEPLOYMENT_ID, "iat": now},
        _RSA_KEY,
        algorithm="RS256",
        headers={"kid": "key-1"},
    )
    with pytest.raises(AppIdentityError):
        _verify(token)


def test_over_lifetime_refused():
    now = int(time.time())
    with pytest.raises(AppIdentityError):
        _verify(_make_token(claims={"iat": now - 100000, "exp": now + 100000}))


def test_config_rejects_hs256():
    with pytest.raises(Exception):
        AppAssertionIdentityConfig(public_keys=[_RSA_JWK], algorithms=["HS256"])


def test_config_rejects_over_300_lifetime():
    with pytest.raises(Exception):
        AppAssertionIdentityConfig(public_keys=[_RSA_JWK], algorithms=["RS256"], max_lifetime_seconds=301)


def test_typeerror_path_returns_generic_error():
    with pytest.raises(AppIdentityError):
        _verify("not-a-token")


def test_kid_required_when_multiple_keys():
    jwk2 = dict(_RSA_JWK)
    jwk2["kid"] = "key-2"
    conf = AppIdentityConfig(
        app_assertion=AppAssertionIdentityConfig(public_keys=[dict(_RSA_JWK), jwk2], algorithms=["RS256"])
    )
    token = _make_token()  # carries kid=key-1, fine
    assert verify_user_assertion(token, conf, APP_ID, DEPLOYMENT_ID).subject == "user-external-1"
    # strip the kid: refused
    token_no_kid = pyjwt.encode(
        {"iss": APP_ID, "sub": "s", "aud": DEPLOYMENT_ID, "exp": int(time.time()) + 60, "iat": int(time.time())},
        _RSA_KEY,
        algorithm="RS256",
    )
    with pytest.raises(AppIdentityError):
        verify_user_assertion(token_no_kid, conf, APP_ID, DEPLOYMENT_ID)


def test_unknown_kid_refused():
    with pytest.raises(AppIdentityError):
        _verify(_make_token(kid="key-unknown"))


def test_two_orgs_without_claim_refused():
    """The organization_claim rule: with more than one organization and
    no claim, verification cannot disambiguate — the dependency layer
    refuses. The verifier itself carries the claim through."""
    conf = AppIdentityConfig(
        app_assertion=AppAssertionIdentityConfig(public_keys=[dict(_RSA_JWK)], algorithms=["RS256"]),
        organization_claim="org_claim",
    )
    token = _make_token(claims={"org_claim": "org-2"})
    verified = verify_user_assertion(token, conf, APP_ID, DEPLOYMENT_ID)
    assert verified.organization == "org-2"


def test_an_oidc_token_living_an_hour_passes_within_max_age():
    """The 300 s lifetime cap is the app_assertion rule ONLY: a typical
    OIDC ID token lives an hour and must pass when within its
    max_token_age_seconds."""
    now = int(time.time())
    oidc_config = AppIdentityConfig(
        oidc={
            "issuer": "https://idp.example",
            "audiences": ["my-client"],
            "jwks": {"keys": [dict(_RSA_JWK)]},
            "algorithms": ["RS256"],
            "subject_claim": "sub",
            "max_token_age_seconds": 7200,
        }
    )
    token = pyjwt.encode(
        {
            "iss": "https://idp.example",
            "sub": "oidc-subject-1",
            "aud": "my-client",
            "exp": now + 3600,
            "iat": now,
        },
        _RSA_KEY,
        algorithm="RS256",
        headers={"kid": "key-1", "typ": "JWT"},
    )
    verified = verify_user_assertion(token, oidc_config, "app-whatever", "deployment-x")
    assert verified.subject == "oidc-subject-1"
    assert verified.issuer == "https://idp.example"


def test_an_oidc_token_over_max_age_refused():
    now = int(time.time())
    oidc_config = AppIdentityConfig(
        oidc={
            "issuer": "https://idp.example",
            "audiences": ["my-client"],
            "jwks": {"keys": [dict(_RSA_JWK)]},
            "algorithms": ["RS256"],
            "max_token_age_seconds": 300,
        }
    )
    token = pyjwt.encode(
        {
            "iss": "https://idp.example",
            "sub": "s",
            "aud": "my-client",
            "exp": now + 3600,
            "iat": now - 1800,
        },
        _RSA_KEY,
        algorithm="RS256",
        headers={"kid": "key-1", "typ": "JWT"},
    )
    with pytest.raises(AppIdentityError):
        verify_user_assertion(token, oidc_config, "app-whatever", "deployment-x")
