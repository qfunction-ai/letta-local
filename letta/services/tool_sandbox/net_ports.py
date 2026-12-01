"""TCP connect ports for network-enabled sandboxed tools (v0.16.42 P3-0).

Landlock network rules name a port, not an address, so an allowed port is reachable on every host,
loopback included. The default adds 53 to 80 and 443: glibc resolves over TCP in the sandbox
(RES_OPTIONS=use-vc, because the seccomp filter denies UDP), and without 53 a network-enabled tool
couldn't resolve any hostname (.41 regression, probe P3-0).

Operators can replace the list (a proxy port, an internal API) with LETTA_LANDLOCK_TCP_CONNECT_PORTS,
a comma-separated list, or a sandbox config's allowed_tcp_connect_ports. The ports of the container's
own datastores and server API are refused: allowing one would open them to every tool.

Kept free of other letta imports: the Landlock wrapper imports it before applying the sandbox.
"""

DEFAULT_TCP_CONNECT_PORTS = (53, 80, 443)

RESERVED_TCP_PORTS = {
    5432: "the internal PostgreSQL",
    6379: "the internal Redis",
    8283: "the Letta server API",
}

ENV_VAR = "LETTA_LANDLOCK_TCP_CONNECT_PORTS"


def parse_ports(value):
    """Parse a comma-separated port list (the env var). Raises ValueError on anything but ports."""
    parts = [p.strip() for p in str(value).split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{ENV_VAR} is set but lists no ports")
    try:
        return [int(p) for p in parts]
    except ValueError:
        raise ValueError(f"{ENV_VAR} must be a comma-separated list of TCP ports, got {value!r}") from None


def validate_connect_ports(ports):
    """Return the ports as a sorted list without duplicates, or raise ValueError."""
    if ports is None or len(ports) == 0:
        raise ValueError("allowed_tcp_connect_ports must list at least one port")
    out = set()
    for port in ports:
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError(f"allowed_tcp_connect_ports: {port!r} is not a TCP port (1-65535)")
        if port in RESERVED_TCP_PORTS:
            raise ValueError(
                f"allowed_tcp_connect_ports: port {port} is refused: it is {RESERVED_TCP_PORTS[port]}, and a Landlock "
                "port rule would open it to every network-enabled tool on every address, loopback included"
            )
        out.add(port)
    return sorted(out)
