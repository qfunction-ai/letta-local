import asyncio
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

# IPv6 ranges that Python's is_global lets through on some versions but
# that must never be an egress destination: fec0::/10 is deprecated
# site-local (RFC 3879; is_global True on 3.11-3.13) and 3fff::/20 is
# RFC 9637 documentation space (is_global True on 3.12).
_REFUSED_V6_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in (
        "fec0::/10",
        "3fff::/20",
    )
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
        if not is_public_for_egress(str(parsed_ip)):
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


def validate_callback_url(url: str) -> None:
    """The save-time judgment for user-supplied callback URLs (jobs, runs,
    batch requests): the same static checks the egress guard makes at send
    time, WITHOUT DNS — scheme, host syntax, localhost-style names, and
    private/loopback/link-local literals are refused here, at create and
    update, before anything is stored. Resolution and the per-address
    checks stay at send time (the guard re-judges with the resolved
    addresses and pins the connection).
    """
    validate_mcp_server_url(url, resolve_hostname=False)


def _is_ipv4_compatible(ip) -> bool:
    """IPv4-compatible form (RFC 4291 s2.5.5.1, deprecated): ::/96 with
    a nonzero embedded IPv4 — bits 32-127 all zero except the embedded
    address in the low 32. Excludes :: (unspecified) and ::1
    (loopback), which are already refused via is_reserved/is_loopback
    semantics elsewhere; int(ip) > 1 keeps them out of this rule."""
    return ip.version == 6 and int(ip) >> 32 == 0 and int(ip) > 1


def is_public_for_egress(ip_text: str) -> bool:
    """The ONE egress judgment for tool-facing network calls: True iff
    the address may be contacted. Multicast and reserved are refused
    here so every site refuses them. Python's ipaddress .is_global
    misses the IPv6 forms that embed an IPv4 address:

    - IPv4-mapped ::ffff:0:0/96 (e.g. ::ffff:7f00:1): ipaddress already
      refuses via ipv4_mapped, kept here for explicitness;
    - NAT64 (RFC 6052) 64:ff9b::/96 (e.g. 64:ff9b::7f00:1 embedding
      127.0.0.1): .is_global says True — decode and judge the embedded
      IPv4;
    - IPv4-compatible ::/96 (RFC 4291 s2.5.5.1, deprecated; e.g.
      ::7f00:1 embedding 127.0.0.1 or ::a9fe:a9fe embedding the link-
      local metadata address): .is_global says True and there is no
      legitimate public use — refuse the whole ::/96 range outright."""
    ip = ipaddress.ip_address(ip_text)
    if ip.version == 4:
        return ip.is_global and not (ip.is_multicast or ip.is_reserved)
    # the EMBEDDED forms first: their v6-level flags describe the wrapper
    # prefix, not the destination (Python marks the whole NAT64 /96
    # reserved), so decode before any flag refusal and judge the
    # embedded IPv4
    if ip.ipv4_mapped is not None:
        mapped = ip.ipv4_mapped
        return mapped.is_global and not (mapped.is_multicast or mapped.is_reserved)
    if int(ip) >> 32 == int(ipaddress.IPv6Address("64:ff9b::")) >> 32:
        embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        return embedded.is_global and not (embedded.is_multicast or embedded.is_reserved)
    # IPv4-compatible ::/96 (RFC 4291 s2.5.5.1, deprecated): no
    # legitimate public use — refuse outright, BEFORE any flag refusal
    # (Python marks ::/8 reserved, but if that refusal were ever relaxed
    # the compat rule must still hold)
    if _is_ipv4_compatible(ip):
        return False
    # plain IPv6: the explicit range refusals first (is_global allows
    # these on some Python versions), then multicast/reserved, then the
    # global check
    if any(ip in net for net in _REFUSED_V6_NETWORKS):
        return False
    if ip.is_multicast or ip.is_reserved:
        return False
    return ip.is_global


# ---------------------------------------------------------------------------
# Provider URL policy (app principals): provider base_url, llm_config
# model endpoints and embedding endpoints. Refused: link-local
# (169.254/16, fe80::/10), the cloud metadata names and addresses
# (169.254.169.254, metadata.google.internal, fd00:ec2::254, and the
# Alibaba cloud metadata address 100.100.100.200), loopback
# and unspecified. Allowed: private ranges (LAN model servers) and
# public addresses. The admin principal is not subject to this policy.

_PROVIDER_REFUSED_HOSTNAMES = {"metadata.google.internal"}


def provider_address_refuse_reason(ip_text: str):
    """A named reason string when this resolved address is refused for
    an app-configured provider endpoint, else None.

    The embedded IPv4 forms (IPv4-mapped, NAT64 64:ff9b::/96,
    IPv4-compatible ::/96) are decoded to their embedded IPv4 and judged
    there, reusing is_public_for_egress's decode: the wrapper prefix's
    flags do not describe the destination, and a refused class wrapped
    in 64:ff9b:: or ::/96 passes the raw-flag check on every Python.
    The IPv4-compatible ::/96 has no legitimate provider use — refused
    outright. 0.0.0.0/8 reaches the local host on Linux, not just the
    unspecified single address."""
    ip = ipaddress.ip_address(ip_text)
    if ip.version == 6:
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif int(ip) >> 32 == int(ipaddress.IPv6Address("64:ff9b::")) >> 32:
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        elif _is_ipv4_compatible(ip):
            return "IPv4-compatible address is refused for app-configured endpoints"
    if ip in (ipaddress.ip_address("169.254.169.254"), ipaddress.ip_address("fd00:ec2::254"), ipaddress.ip_address("100.100.100.200")):
        return "cloud metadata address is refused for app-configured endpoints"
    if ip.version == 4 and ip in ipaddress.ip_network("0.0.0.0/8"):
        return "0.0.0.0/8 is refused for app-configured endpoints"
    if ip.is_link_local:
        return "link-local address is refused for app-configured endpoints"
    if ip.is_loopback:
        return "loopback address is refused for app-configured endpoints"
    if ip.is_unspecified:
        return "unspecified address is refused for app-configured endpoints"
    return None


def provider_hostname_refuse_reason(hostname: str):
    """A named reason when the HOSTNAME itself is refused (the metadata
    names), else None."""
    if _normalize_hostname(hostname) in _PROVIDER_REFUSED_HOSTNAMES:
        return "cloud metadata hostname is refused for app-configured endpoints"
    return None


def provider_url_refuse_reason(url: str):
    """A named reason when the URL is refused for an app-configured
    provider endpoint, else None. The sync half: the scheme and the
    hostname. The resolved-address half runs in
    resolve_provider_url_and_check."""
    try:
        parsed = urlparse(url)
    except ValueError as e:
        return f"unparsable URL ({e.__class__.__name__})"
    if parsed.scheme not in ("http", "https"):
        return "provider endpoint URLs must be http or https"
    if not parsed.hostname:
        return "provider endpoint URL has no hostname"
    return provider_hostname_refuse_reason(parsed.hostname)


async def resolve_provider_url_and_check(url: str) -> None:
    """Resolve the URL's hostname and check EVERY address against the
    provider policy (a rebinding answer that smuggles a refused address
    past the hostname check is caught here). Raises ValueError with the
    named reason."""
    reason = provider_url_refuse_reason(url)
    if reason:
        raise ValueError(reason)
    parsed = urlparse(url)
    hostname = parsed.hostname
    addresses = []
    try:
        literal = ipaddress.ip_address(hostname)
        addresses = [str(literal)]  # an IP literal: no DNS step
    except ValueError:
        import socket as _socket

        loop = asyncio.get_running_loop()
        try:
            infos = await loop.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80), type=_socket.SOCK_STREAM)
        except _socket.gaierror as e:
            raise ValueError(f"provider endpoint hostname does not resolve ({e.__class__.__name__})")
        addresses = [info[4][0] for info in infos]
    seen = set()
    for addr in addresses:
        if addr in seen:
            continue
        seen.add(addr)
        reason = provider_address_refuse_reason(addr)
        if reason:
            raise ValueError(f"{reason}: {addr}")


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
        if not is_public_for_egress(ip_text):
            raise ValueError(f"Hostname resolves to non-public IP: {ip_text}")


def pinned_url(url: str, ip: str) -> str:
    """Build a URL with the hostname replaced by an ALREADY-VALIDATED IP
    (the shared form of the image fetch's `_pinned_url`): the connection
    goes to the judged address so no second DNS lookup can rebind it.
    The Host header must be set separately (see
    request_sni_extensions' caller pattern)."""
    parsed = urlparse(url)
    ip_str = f"[{ip}]" if ":" in str(ip) else str(ip)
    port_part = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{ip_str}{port_part}{parsed.path}{'?' + parsed.query if parsed.query else ''}"


def request_sni_extensions(original_url: str) -> dict:
    """httpx request extensions for a pinned-IP fetch: TLS must verify
    the certificate for the ORIGINAL hostname (no IP SANs on public
    certs), while the connection itself goes to the pinned address.
    The shared form of the image fetch's `_request_extensions`."""
    parsed = urlparse(original_url)
    return {"sni_hostname": parsed.hostname} if parsed.hostname else {}
