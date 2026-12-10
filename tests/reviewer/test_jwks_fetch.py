"""OIDC JWKS fetching and caching — a transport
stub at the httpx boundary (httpx.MockTransport) exercising the REAL
fetch code: the https-only check, the no-redirect rule, the 256 KB
cap, the shared egress judgment on every resolved address, the
single-flight refresh, the unknown-kid rate limit, and the stale-if-
error window. Only DNS is stubbed (resolver=) — the address judgment
always runs."""

import asyncio
import base64
import json
import time

import jwt as pyjwt
import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from letta.schemas.app_identity import AppIdentityConfig
from letta.security import jwks
from letta.security.app_identity import AppIdentityError, verify_user_assertion
from letta.security.jwks import JwksFetchError

APP_ID = "app-jwks-test"

_RSA_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_RSA_PUB = _RSA_KEY.public_key()

_RSA_JWK = json.loads(pyjwt.algorithms.RSAAlgorithm.to_jwk(_RSA_PUB))
_RSA_JWK["kid"] = "good-kid"
_RSA_JWK["alg"] = "RS256"

GOOD_JWKS = {"keys": [_RSA_JWK]}

PUBLIC_DNS = "93.184.216.34"  # a public IPv4 the judgment accepts
RESOLVER = lambda host, port: [(None, None, None, None, (PUBLIC_DNS, port))]


def _oidc_config(jwks_uri):
    return AppIdentityConfig(
        oidc={
            "issuer": "https://idp.example",
            "audiences": ["my-client"],
            "jwks_uri": jwks_uri,
            "algorithms": ["RS256"],
            "max_token_age_seconds": 7200,
        }
    )


@pytest.fixture(autouse=True)
def _clean():
    jwks.reset_cache()
    jwks.set_resolver(None)
    yield
    jwks.reset_cache()
    jwks.set_resolver(None)


def _token(kid="good-kid", sign_with=_RSA_KEY):
    now = int(time.time())
    return pyjwt.encode(
        {"iss": "https://idp.example", "sub": "subject-1", "aud": "my-client", "exp": now + 600, "iat": now},
        sign_with,
        algorithm="RS256",
        headers={"kid": kid, "typ": "JWT"},
    )


def test_a_redirect_is_refused():
    """A 302 from the endpoint is an error — redirects are never
    followed for a security-critical key document."""
    calls = []

    def handler(request):
        calls.append(request.url)
        return httpx.Response(302, headers={"Location": "https://evil.example/jwks"})

    transport = httpx.MockTransport(handler)
    with pytest.raises(JwksFetchError):
        asyncio.run(jwks.fetch_jwks("https://keys.example/jwks", transport=transport, resolver=RESOLVER))
    assert len(calls) == 1  # never followed


def test_the_metadata_address_is_refused():
    with pytest.raises(JwksFetchError) as exc:
        asyncio.run(
            jwks.fetch_jwks(
                "https://169.254.169.254/.well-known/jwks",
                transport=httpx.MockTransport(lambda request: httpx.Response(200, json=GOOD_JWKS)),
                resolver=lambda host, port: [(None, None, None, None, ("169.254.169.254", port))],
            )
        )
    assert "169.254.169.254" in str(exc.value)


def test_a_link_local_address_is_refused():
    with pytest.raises(JwksFetchError) as exc:
        asyncio.run(
            jwks.fetch_jwks(
                "https://[fe80::1]/.well-known/jwks",
                transport=httpx.MockTransport(lambda request: httpx.Response(200, json=GOOD_JWKS)),
                resolver=lambda host, port: [(None, None, None, None, ("fe80::1", port))],
            )
        )
    assert "fe80::1" in str(exc.value)


def test_an_oversized_body_is_refused():
    """A JWKS document beyond the 256 KB cap is refused mid-stream —
    the fetch aborts instead of buffering without bound."""
    big = {"keys": [_RSA_JWK, dict(_RSA_JWK, kid="pad")] }
    huge = dict(big)
    huge["padding"] = "x" * (256 * 1024 + 4096)

    def handler(request):
        return httpx.Response(200, json=huge)

    with pytest.raises(JwksFetchError) as exc:
        asyncio.run(
            jwks.fetch_jwks("https://keys.example/jwks", transport=httpx.MockTransport(handler), resolver=RESOLVER)
        )
    assert "256 KB" in str(exc.value)


def test_an_unknown_kid_refreshes_once_then_is_rate_limited():
    """An unknown `kid` triggers ONE refresh; a second unknown kid
    inside a minute is refused without a fetch (an attacker cycling
    fake kids cannot drive fetching)."""
    fetches = []

    def handler(request):
        fetches.append(request.url)
        return httpx.Response(200, json=GOOD_JWKS)

    transport = httpx.MockTransport(handler)
    cache = jwks.JwksCache()

    keys = asyncio.run(cache.get_keys(APP_ID, "https://keys.example/jwks", transport=transport, resolver=RESOLVER))
    assert len(fetches) == 1
    # a token with an unknown kid: refresh once — the endpoint still
    # does not know the kid, so verification still fails, but the fetch
    # happened exactly once
    with pytest.raises(AppIdentityError):
        verify_user_assertion(_token(kid="rogue-kid"), _oidc_config("https://keys.example/jwks"), APP_ID, "deployment-x", jwks_keys=keys)
    fresh = asyncio.run(cache.refresh_for_unknown_kid(APP_ID, "https://keys.example/jwks", transport=transport, resolver=RESOLVER))
    assert fresh is not None
    assert len(fetches) == 2
    # inside a minute: rate-limited — no fetch, an error
    with pytest.raises(JwksFetchError) as exc:
        asyncio.run(cache.refresh_for_unknown_kid(APP_ID, "https://keys.example/jwks", transport=transport, resolver=RESOLVER))
    assert "rate-limited" in str(exc.value)
    assert len(fetches) == 2


def test_an_outage_within_the_stale_window_verifies_and_beyond_refuses():
    """A fetch outage inside the 1-hour stale window serves the cached
    keys; past the window — or with nothing cached — it refuses."""
    state = {"up": True}

    def handler(request):
        if state["up"]:
            return httpx.Response(200, json=GOOD_JWKS)
        return httpx.Response(503)

    transport = httpx.MockTransport(handler)
    clock = {"t": 1000.0}

    cache = jwks.JwksCache(clock=lambda: clock["t"])
    keys = asyncio.run(cache.get_keys(APP_ID, "https://keys.example/jwks", transport=transport, resolver=RESOLVER))
    assert keys is not None

    # the provider goes down; a read INSIDE the stale window serves the
    # cache (the entry ages past fresh but within 1 hour)
    state["up"] = False
    clock["t"] += 600  # 10 minutes: past fresh (300 s), inside stale (3600 s)
    stale_keys = asyncio.run(cache.get_keys(APP_ID, "https://keys.example/jwks", transport=transport, resolver=RESOLVER))
    assert stale_keys == keys

    # past the 1-hour bound: refuse
    clock["t"] += 3600
    with pytest.raises(JwksFetchError):
        asyncio.run(cache.get_keys(APP_ID, "https://keys.example/jwks", transport=transport, resolver=RESOLVER))


def test_two_concurrent_misses_make_one_fetch():
    fetches = []

    def handler(request):
        fetches.append(request.url)
        return httpx.Response(200, json=GOOD_JWKS)

    transport = httpx.MockTransport(handler)

    # drive the shared default cache's single-flight: two concurrent
    # cold-cache reads
    jwks.reset_cache()

    async def _read():
        return await asyncio.gather(
            jwks._cache.get_keys(APP_ID + "-sf", "https://keys.example/jwks", transport=transport, resolver=RESOLVER),
            jwks._cache.get_keys(APP_ID + "-sf", "https://keys.example/jwks", transport=transport, resolver=RESOLVER),
        )

    a, b = asyncio.run(_read())
    assert a == b
    assert len(fetches) == 1
