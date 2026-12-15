"""TCP connect ports for network-enabled sandboxed tools (v0.16.42 P3-0).

Landlock network rules name a port, not an address, so an allowed port is reachable on every host,
loopback included. The default adds 53 and 443: glibc resolves over TCP in the sandbox
(RES_OPTIONS=use-vc, because the seccomp filter denies UDP), and without 53 a network-enabled tool
couldn't resolve any hostname (.41 regression, probe P3-0). Plain-HTTP 80 left the default in
v0.16.44 — https-only egress by default; an operator can re-add it via the env var.

The operator can replace the list (a proxy port, an internal API) with LETTA_LANDLOCK_TCP_CONNECT_PORTS,
a comma-separated list. Sandbox configs are admin-only in v0.16.44; a stored config's
allowed_tcp_connect_ports intersects with the operator's list at load time (v0.16.44), so a config
that named a port the operator later removed still runs — narrowed, with a warning, never adding to
the list. The ports of the container's own services are refused: the datastores, the server API
(8283, and PORT when it differs) and the OpenTelemetry collector. Allowing one would open it to
every network-enabled tool.

Kept free of other letta imports: the Landlock wrapper imports it before applying the sandbox.
"""

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_TCP_CONNECT_PORTS = (53, 443)

RESERVED_TCP_PORTS = {
    5432: "the internal PostgreSQL",
    6379: "the internal Redis",
    8283: "the Letta server API",
    4317: "the internal OpenTelemetry collector (OTLP gRPC)",
    4318: "the internal OpenTelemetry collector (OTLP HTTP)",
    8888: "the OpenTelemetry collector's metrics endpoint",
}

ENV_VAR = "LETTA_LANDLOCK_TCP_CONNECT_PORTS"


def reserved_tcp_ports(env=None):
    """RESERVED_TCP_PORTS plus the server's PORT (startup.sh serves the API on it) when it is set."""
    env = os.environ if env is None else env
    out = dict(RESERVED_TCP_PORTS)
    port = str(env.get("PORT", "")).strip()
    if port.isdigit() and 1 <= int(port) <= 65535:
        out.setdefault(int(port), "the Letta server API (PORT)")
    return out


def parse_ports(value):
    """Parse a comma-separated port list (the env var). Raises ValueError on anything but ports."""
    parts = [p.strip() for p in str(value).split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{ENV_VAR} is set but lists no ports")
    try:
        return [int(p) for p in parts]
    except ValueError:
        raise ValueError(f"{ENV_VAR} must be a comma-separated list of TCP ports, got {value!r}") from None


def validate_connect_ports(ports, env=None):
    """Return the ports as a sorted list without duplicates, or raise ValueError."""
    reserved = reserved_tcp_ports(env)
    if ports is None or len(ports) == 0:
        raise ValueError("allowed_tcp_connect_ports must list at least one port")
    out = set()
    for port in ports:
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError(f"allowed_tcp_connect_ports: {port!r} is not a TCP port (1-65535)")
        if port in reserved:
            raise ValueError(
                f"allowed_tcp_connect_ports: port {port} is refused: it is {reserved[port]}, and a Landlock "
                "port rule would open it to every network-enabled tool on every address, loopback included"
            )
        out.add(port)
    return sorted(out)


def operator_connect_ports(env=None):
    """The operator's list: LETTA_LANDLOCK_TCP_CONNECT_PORTS, or the default. Raises ValueError when the
    variable is invalid (every Landlock tool run then fails, since each config is checked against it)."""
    env = os.environ if env is None else env
    raw = str(env.get(ENV_VAR, "")).strip()
    return validate_connect_ports(parse_ports(raw) if raw else list(DEFAULT_TCP_CONNECT_PORTS), env)


def check_within_operator_ports(ports, env=None):
    """Raise ValueError when a config's ports add to the operator's list."""
    allowed = operator_connect_ports(env)
    extra = [p for p in ports if p not in allowed]
    if extra:
        raise ValueError(
            f"allowed_tcp_connect_ports: {', '.join(str(p) for p in extra)} not in the operator's list "
            f"({', '.join(str(p) for p in allowed)}; {ENV_VAR} or the default). A sandbox config can narrow "
            "the list, not add to it"
        )
    return ports


def intersect_with_operator_ports(ports, origin="stored config", env=None):
    """v0.16.44: the LOAD-time rule for stored configs — intersect with
    the operator's list, warning about what was dropped; when nothing
    survives, fall back to the operator's list (a config must always
    resolve to at least one port). The write path keeps refusing via
    check_within_operator_ports; this only softens stored data that the
    operator's change invalidated."""
    allowed = set(operator_connect_ports(env))
    kept = sorted({p for p in ports if p in allowed})
    dropped = [p for p in ports if p not in allowed]
    if dropped:
        logger.warning(
            f"{origin}: dropped allowed_tcp_connect_ports {', '.join(str(p) for p in dropped)} — "
            f"not in the operator's list ({', '.join(str(p) for p in sorted(allowed))})"
        )
    if not kept:
        logger.warning(
            f"{origin}: no allowed_tcp_connect_ports survive the operator's list — falling back to it "
            f"({', '.join(str(p) for p in sorted(allowed))})"
        )
        kept = sorted(allowed)
    return kept
