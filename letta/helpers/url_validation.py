import ipaddress
import socket
from urllib.parse import urlparse

_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.",
    "metadata.google.internal",
    "metadata.google.internal.",
}

_BLOCKED_SUFFIXES = (
    ".local",
    ".localdomain",
    ".home.arpa",
    ".svc",
    ".cluster.local",
)


def _normalize_hostname(hostname: str) -> str:
    return hostname.rstrip(".").lower()


def _is_blocked_hostname(hostname: str) -> bool:
    normalized = _normalize_hostname(hostname)
    blocked_hostnames = {_normalize_hostname(value) for value in _BLOCKED_HOSTNAMES}
    return normalized in blocked_hostnames or any(normalized.endswith(suffix) for suffix in _BLOCKED_SUFFIXES)


def validate_mcp_server_url(url: str, *, resolve_hostname: bool = True) -> str:
    """Validate MCP HTTP(S) URLs and reject internal/private targets."""
    if not url:
        raise ValueError("server_url cannot be empty")

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"server_url must start with 'http://' or 'https://', got: '{url}'")
    if not parsed.netloc:
        raise ValueError(f"server_url must have a valid host, got: '{url}'")
    if parsed.hostname is None:
        raise ValueError("Missing hostname")

    hostname = _normalize_hostname(parsed.hostname)
    if _is_blocked_hostname(hostname):
        raise ValueError(f"Blocked internal hostname: {parsed.hostname}")

    try:
        parsed_ip = ipaddress.ip_address(hostname)
    except ValueError:
        parsed_ip = None

    if parsed_ip is not None:
        if not _is_public_for_egress(str(parsed_ip)):
            raise ValueError(f"Non-public IP not allowed: {parsed.hostname}")
        return url

    if not resolve_hostname:
        return url

    try:
        infos = socket.getaddrinfo(
            hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise ValueError(f"Cannot resolve hostname: {parsed.hostname}") from exc

    seen_ips = []
    for _, _, _, _, sockaddr in infos:
        ip_text = sockaddr[0]
        if ip_text in seen_ips:
            continue
        seen_ips.append(ip_text)
    check_resolved_addresses(hostname, seen_ips)

    return url


def _is_public_for_egress(ip_text: str) -> bool:
    """The ONE egress judgment: True iff the address (after decoding any
    embedded IPv4) is public.

    Python's ipaddress .is_global misses two IPv6 forms that embed an
    IPv4 address verbatim:
    - NAT64 (RFC 6052): 64:ff9b::/96 — e.g. 64:ff9b::7f00:1 embeds
      127.0.0.1;
    - IPv4-mapped ::/96 — e.g. ::ffff:7f00:1.
    Both look global to ipaddress, so an internal IPv4 address can walk
    past the gate encoded in IPv6. Decode and judge the embedded IPv4."""
    ip = ipaddress.ip_address(ip_text)
    if ip.version == 4:
        return ip.is_global
    # NAT64: the last 32 bits are the embedded IPv4 address
    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped.is_global
    if (
        int(ip) >> 32 == int(ipaddress.IPv6Address("64:ff9b::")) >> 32
        and (int(ip) & ((1 << 32) - 1)) >> 32 == 0
    ):
        embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        return embedded.is_global
    return ip.is_global


def check_resolved_addresses(hostname: str, ips: list) -> None:
    """Every resolved address must be public (RFC 8707-safe pinning, M-2).

    Same rules as validate_mcp_server_url's resolve step, factored out so the
    MCP pinned transport can validate every address of its ONE lookup without
    a second resolve (a second lookup reopens the rebinding window).
    """
    if not ips:
        raise ValueError(f"Cannot resolve hostname: {hostname}")
    seen_ips = set()
    for ip_text in ips:
        if ip_text in seen_ips:
            continue
        seen_ips.add(ip_text)
        if not _is_public_for_egress(ip_text):
            raise ValueError(f"Hostname resolves to non-public IP: {ip_text}")
