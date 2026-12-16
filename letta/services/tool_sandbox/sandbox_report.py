"""v0.16.42 startup sandbox report: one log line saying what tool execution will do on this kernel.

An operator should not have to run a tool to find out that this kernel refuses it. The decisions here
follow, in the same order, the ones the Landlock wrapper (letta/bin/letta_landlock_wrapper.py,
apply_landlock) and the LOCAL executor make at run time. tests/security/test_sandbox_report.py runs the
real wrapper across the same cases and fails if the two disagree.

Report only: nothing here changes what runs.
"""

import os

from letta.services.tool_sandbox.net_ports import ENV_VAR as PORTS_ENV, operator_connect_ports

_TRUE = ("1", "true", "yes")


def _flag(env, name):
    return str(env.get(name, "")).strip().lower() in _TRUE


def _ports_text(env):
    """The operator's connect ports for network-enabled tools (a sandbox config can only narrow them)."""
    try:
        ports = operator_connect_ports(env)
    except ValueError as e:
        return None, f"refused: {e}"
    source = PORTS_ENV if str(env.get(PORTS_ENV, "")).strip() else "the default"
    return ports, f"run sandboxed, TCP connect to ports {', '.join(str(p) for p in ports)} only for tools with an admin network grant ({source}; a sandbox config can narrow the list)"


def decide(executor, abi, net_rules_ok, env):
    """What tools and network-enabled tools do. Returns (tools, network_tools), each a short phrase
    that starts with "run" or "refused".

    executor: the server's tool_settings.sandbox_type value ("landlock", "local", "e2b", "modal").
    abi: the kernel's Landlock ABI (0 = none). net_rules_ok: whether the kernel accepts Landlock
    net-port rules (None when not probed). env: the SERVER environment.
    """
    if executor in ("e2b", "modal"):
        remote = f"run in the remote {executor} sandbox (Landlock is not used)"
        return remote, remote
    unsandboxed = _flag(env, "LETTA_ALLOW_UNSANDBOXED")
    if executor == "local" or abi < 1:
        # LOCAL is chosen when the kernel has no Landlock; the wrapper makes the same call at ABI 0.
        if unsandboxed:
            run = "run WITHOUT isolation (LETTA_ALLOW_UNSANDBOXED=true)"
            return run, run
        refused = "refused: no Landlock on this kernel (LETTA_ALLOW_UNSANDBOXED=true runs tools without isolation)"
        return refused, refused
    # The wrapper checks the network boundary before the ABI 3 rule, so a network-enabled tool is
    # refused here whatever the opt-ins.
    if abi < 4:
        network = f"refused: Landlock ABI {abi}, and network rules need ABI 4"
    elif not net_rules_ok:
        network = f"refused: Landlock ABI {abi}, but this kernel rejects Landlock network rules"
    else:
        network = None
    if abi < 3:
        if _flag(env, "LETTA_ALLOW_LANDLOCK_ABI_BELOW_3"):
            tools = f"run sandboxed, except that file truncation is not restricted (Landlock ABI {abi}; LETTA_ALLOW_LANDLOCK_ABI_BELOW_3=true)"
        else:
            tools = (
                f"refused: Landlock ABI {abi} can't restrict file truncation "
                "(needs ABI 3, Linux 6.2+; LETTA_ALLOW_LANDLOCK_ABI_BELOW_3=true accepts the gap)"
            )
    else:
        tools = "run sandboxed"
    # Every Landlock config is checked against the operator's port list (F3), so an invalid
    # LETTA_LANDLOCK_TCP_CONNECT_PORTS fails every Landlock tool run, network or not.
    ports, ports_text = _ports_text(env)
    if ports is None and tools.startswith("run"):
        tools = f"{ports_text} (every Landlock tool run fails until {PORTS_ENV} is fixed)"
    if network is None:
        network = ports_text
    return tools, network


def report_line(executor, abi, net_rules_ok, env):
    """The startup log line."""
    tools, network = decide(executor, abi, net_rules_ok, env)
    if executor in ("e2b", "modal"):
        kernel = "Landlock not used"
    elif abi < 1:
        kernel = "no Landlock"
    elif abi < 4:
        kernel = f"Landlock ABI {abi}, no network rules"
    else:
        kernel = f"Landlock ABI {abi}, network rules {'enforced' if net_rules_ok else 'rejected by the kernel'}"
    return f"Tool sandbox: executor {executor}, {kernel}. Tools: {tools}. Network-enabled tools: {network}."


def startup_report(env=None):
    """Detect, decide and return the line for this process. Never raises."""
    env = os.environ if env is None else env
    try:
        from letta.services.tool_sandbox._landlock_detect import detect_sandbox_health
        from letta.settings import tool_settings

        executor = tool_settings.sandbox_type.value
        health = detect_sandbox_health()
        return report_line(executor, health.get("landlock_abi") or 0, health.get("landlock_net_rules_enforced"), env)
    except Exception as e:  # a report must not stop the server
        return f"Tool sandbox: the startup report could not be made ({type(e).__name__}: {e})."
