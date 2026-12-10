"""OIDC JWKS fetching and caching (plan v4).

`fetch_jwks()` fetches an OIDC provider's key set:
- https only;
- NO redirects (follow_redirects=False; a 3xx is an error);
- a 5 second timeout;
- a 256 KB body cap, enforced by streaming;
- through the shared egress judgment: the hostname is resolved ONCE and
  EVERY resolved address is judged by `is_public_for_egress` — link-
  local (the cloud metadata address included), loopback, RFC 1918,
  unique-local, multicast and reserved are refused before any request
  is made. `resolver` is injectable so tests can pin DNS without
  weakening any judgment.

`JwksCache` keeps one entry per app:
- a fresh window of 5 minutes (the cache's lower bound);
- a cached entry never serves past 1 hour of age (the upper bound):
  older than that, even a stale-if-error read refuses;
- an outage inside the stale window serves the cached keys; beyond the
  1 hour bound it refuses;
- a refresh is single-flight per app (one fetch for many concurrent
  misses);
- an unknown-`kid` refresh is rate-limited to at most one per minute
  per app (an attacker cycling fake kids cannot drive fetching).

`clock` is injectable (monotonic seconds) so the staleness windows are
testable without sleeping.
"""

import asyncio
import ipaddress
import socket
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import httpx

from letta.helpers.url_validation import is_public_for_egress, pinned_url, request_sni_extensions

JWKS_TIMEOUT_SECONDS = 5.0
JWKS_MAX_BYTES = 256 * 1024
JWKS_FRESH_SECONDS = 300  # the cache's lower bound (5 minutes)
JWKS_STALE_MAX_SECONDS = 3600  # the upper bound: stale-if-error up to 1 hour
UNKNOWN_KID_REFRESH_MIN_SECONDS = 60

_resolver = None  # injectable DNS (tests); None = the real getaddrinfo


class JwksFetchError(Exception):
    """The JWKS could not be fetched (address refused, oversized,
    redirect, outage). Renders as a generic 401 at the verify layer."""


class UnknownKidError(Exception):
    """Verification failed because the token's `kid` is not in the
    known key set. The verify layer turns this into a rate-limited
    refresh attempt, never a fetch storm."""


@dataclass
class _Entry:
    keys: List[Dict]
    fetched_at: float


# keyed on (app_id, jwks_uri): an admin repointing the URI (rotating away
# from a compromised IdP) must not have the old endpoint's keys keep
# verifying — a new URI starts with a cold cache immediately
def _cache_key(app_id: str, jwks_uri: str):
    return (app_id, jwks_uri)


_entries: Dict = {}
_inflight: Dict = {}
_last_unknown_kid_refresh: Dict = {}


def reset_cache() -> None:
    """Test helper: drop every cache entry and rate-limit marker."""
    _entries.clear()
    _inflight.clear()
    _last_unknown_kid_refresh.clear()


def clear_app(app_id: str) -> None:
    """Drop an app's cached keys, in-flight locks and rate-limit
    markers — called when the admin identity configuration changes, so
    a repointed (or cleared) jwks_uri never keeps verifying with the
    old endpoint's keys."""
    dropped = [k for k in list(_entries.keys()) + list(_inflight.keys()) + list(_last_unknown_kid_refresh.keys()) if k[0] == app_id]
    for key in dropped:
        _entries.pop(key, None)
        _inflight.pop(key, None)
        _last_unknown_kid_refresh.pop(key, None)


def set_resolver(resolver) -> None:
    """Test helper: replace DNS. `resolver(host, port) -> addr_infos` —
    the same shape as socket.getaddrinfo. Only DNS is injectable: the
    address judgment itself always runs."""
    global _resolver
    _resolver = resolver


async def _resolve(host: str, port: int):
    if _resolver is not None:
        return _resolver(host, port)
    loop = asyncio.get_running_loop()
    return await loop.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)


async def fetch_jwks(url: str, *, transport=None, resolver=None) -> List[Dict]:
    """Fetch and parse a JWKS document. No redirects; 5 s timeout;
    256 KB cap; https only; every resolved address judged through the
    shared egress judgment."""
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise JwksFetchError("the jwks_uri must be https")
    host = parsed.hostname
    if not host:
        raise JwksFetchError("the jwks_uri has no hostname")

    if resolver is not None:
        addr_infos = resolver(host, 443)
    else:
        addr_infos = await _resolve(host, 443)

    judged: List[str] = []
    for ai in addr_infos:
        ip_text = str(ipaddress.ip_address(ai[4][0]))
        if not is_public_for_egress(ip_text):
            raise JwksFetchError(f"refusing to fetch from a non-public address ({ip_text})")
        judged.append(ip_text)
    if not judged:
        raise JwksFetchError("DNS returned no addresses")
    # pin to the judged address (the first IPv4, else the first entry):
    # the connection goes to what was judged — no second resolution can
    # rebind it. TLS still verifies the hostname (sni_hostname), and the
    # Host header keeps virtual hosts working — carrying an explicit
    # non-default port, exactly as httpx itself would send it.
    pin = next((ip for ip in judged if ":" not in ip), judged[0])
    request_url = pinned_url(url, pin)
    host_header = host if parsed.port in (None, 443) else f"{host}:{parsed.port}"

    limits = httpx.Timeout(JWKS_TIMEOUT_SECONDS)
    async with httpx.AsyncClient(
        follow_redirects=False, timeout=limits, transport=transport
    ) as client:
        try:
            async with client.stream(
                "GET", request_url, headers={"Host": host_header}, extensions=request_sni_extensions(url)
            ) as response:
                if response.status_code != 200:
                    raise JwksFetchError(f"the jwks endpoint answered {response.status_code}")
                # a redirect that the client would have followed is an
                # error here: any 3xx is refused above, and redirects
                # are never followed
                if 300 <= response.status_code < 400:
                    raise JwksFetchError("the jwks endpoint redirected")
                chunks = []
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > JWKS_MAX_BYTES:
                        raise JwksFetchError("the jwks document exceeds the 256 KB cap")
                    chunks.append(chunk)
        except httpx.HTTPError as e:
            raise JwksFetchError(f"the jwks fetch failed: {e}") from e

    body = b"".join(chunks)
    try:
        document = __import__("json").loads(body)
        keys = document["keys"]
    except Exception as e:
        raise JwksFetchError("the jwks document is unreadable") from e
    if not isinstance(keys, list) or not keys:
        raise JwksFetchError("the jwks document carries no keys")
    return keys


class JwksCache:
    """One cache per app (instantiate once per app_id usage site; the
    module also exposes a shared default)."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock

    async def get_keys(self, app_id: str, jwks_uri: str, *, transport=None, resolver=None) -> List[Dict]:
        """Cache-first read keyed on (app_id, jwks_uri): fresh
        (≤ 5 min) serves without a fetch; a miss or an expired entry
        refreshes single-flight; a refresh failure inside the 1-hour
        stale window serves the cached keys; beyond it — or with no
        cache at all — it refuses."""
        key = _cache_key(app_id, jwks_uri)
        entry = _entries.get(key)
        now = self._clock()
        if entry is not None and (now - entry.fetched_at) < JWKS_FRESH_SECONDS:
            return entry.keys

        lock = _inflight.setdefault(key, asyncio.Lock())
        async with lock:
            # single-flight: another coroutine may have refreshed while
            # this one waited
            entry = _entries.get(key)
            now = self._clock()
            if entry is not None and (now - entry.fetched_at) < JWKS_FRESH_SECONDS:
                return entry.keys
            try:
                keys = await fetch_jwks(jwks_uri, transport=transport, resolver=resolver)
            except JwksFetchError:
                age = (now - entry.fetched_at) if entry is not None else None
                if entry is not None and age is not None and age <= JWKS_STALE_MAX_SECONDS:
                    # stale-if-error, inside the 1-hour window
                    return entry.keys
                raise
            _entries[key] = _Entry(keys=keys, fetched_at=now)
            return keys

    async def refresh_for_unknown_kid(self, app_id: str, jwks_uri: str, *, transport=None, resolver=None) -> List[Dict]:
        """An unknown `kid` may trigger ONE refresh per minute per
        app+endpoint — an attacker cycling fake kids cannot drive
        fetching. The fetch itself is unconditional (it bypasses the
        fresh window)."""
        key = _cache_key(app_id, jwks_uri)
        now = self._clock()
        last = _last_unknown_kid_refresh.get(key)
        if last is not None and (now - last) < UNKNOWN_KID_REFRESH_MIN_SECONDS:
            raise JwksFetchError("unknown-kid refresh is rate-limited")
        _last_unknown_kid_refresh[key] = now
        keys = await fetch_jwks(jwks_uri, transport=transport, resolver=resolver)
        _entries[key] = _Entry(keys=keys, fetched_at=now)
        return keys


_cache = JwksCache()


async def get_keys(app_id: str, oidc_config, *, transport=None, resolver=None) -> List[Dict]:
    """The verify layer's entry point: the shared default cache."""
    return await _cache.get_keys(app_id, oidc_config.jwks_uri, transport=transport, resolver=resolver)


async def refresh_for_unknown_kid(app_id: str, oidc_config, *, transport=None, resolver=None) -> List[Dict]:
    """The verify layer's unknown-kid path: rate-limited to one refresh
    per minute per app."""
    return await _cache.refresh_for_unknown_kid(app_id, oidc_config.jwks_uri, transport=transport, resolver=resolver)
