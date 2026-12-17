"""The startup sandbox report.

The release notes promise a startup line that says what tool execution will do on this kernel. The report
must say what actually happens, so the matrix test runs the real Landlock wrapper (apply_landlock, with only
the syscall module replaced) for every ABI, network-rule outcome and opt-in, and checks the report's
"run"/"refused" against the wrapper's own run/exit for a plain tool and a network-enabled tool.
"""

import itertools
import os
import pathlib
import sys
import types
from unittest import mock

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _fake_ctypes(abi, net_ok, probes):
    m = types.ModuleType("letta.services.tool_sandbox._landlock_ctypes")
    m.detect_landlock_abi = lambda: abi
    m.prctl_set_no_new_privs = lambda: None
    m.landlock_create_ruleset = lambda handled, net, scope: os.open(os.devnull, os.O_RDONLY)
    m.landlock_add_path_rule = lambda fd, path, rights: None

    def add_net_rule(fd, right, port=0):
        probes.append(port)
        if not net_ok:
            raise OSError(95, "net-port rules rejected")

    m.landlock_add_net_rule = add_net_rule
    m.landlock_restrict_self = lambda fd: None
    m.ABI_V1_FS_RIGHTS = 0
    m.FS_READ_FILE = m.FS_READ_DIR = m.FS_WRITE_FILE = m.FS_MAKE_REG = 1
    m.FS_REMOVE_FILE = m.FS_REMOVE_DIR = m.FS_EXECUTE = m.FS_MAKE_DIR = 2
    m.FS_REFER = m.FS_TRUNCATE = m.FS_IOCTL = 4
    m.NET_BIND_TCP = m.NET_CONNECT_TCP = 8
    m.SCOPE_ABSTRACT_UNIX_SOCKET = m.SCOPE_SIGNAL = 16
    return m


def _wrapper_runs(abi, net_ok, network, unsandboxed, below3):
    """True when the real wrapper lets the tool run, False when it exits (refuses)."""
    from letta.bin.letta_landlock_wrapper import apply_landlock

    config = {
        "allowed_read_paths": [],
        "allowed_write_paths": [],
        "allow_tcp_connect": network,
        "allow_unsandboxed": "true" if unsandboxed else "",
        "allow_landlock_abi_below_3": "true" if below3 else "",
    }
    with mock.patch.dict(sys.modules, {"letta.services.tool_sandbox._landlock_ctypes": _fake_ctypes(abi, net_ok, [])}):
        try:
            apply_landlock(config)
            return True
        except SystemExit:
            return False


CASES = [
    (abi, net_ok, unsandboxed, below3)
    for abi, net_ok, unsandboxed, below3 in itertools.product(range(0, 9), (True, False), (False, True), (False, True))
    if abi >= 4 or net_ok  # below ABI 4 the wrapper never probes, so net_ok has no meaning there
]


@pytest.mark.parametrize("abi,net_ok,unsandboxed,below3", CASES)
def test_the_report_says_what_the_wrapper_does(abi, net_ok, unsandboxed, below3, capsys):
    from letta.services.tool_sandbox.sandbox_report import decide

    env = {"LETTA_ALLOW_UNSANDBOXED": "true" if unsandboxed else "", "LETTA_ALLOW_LANDLOCK_ABI_BELOW_3": "true" if below3 else ""}
    executor = "landlock" if abi >= 1 else "local"  # tool_settings.sandbox_type's own choice
    tools, network = decide(executor, abi, net_ok if abi >= 4 else None, env)
    assert tools.startswith(("run", "refused")) and network.startswith(("run", "refused")), (tools, network)
    assert tools.startswith("run") == _wrapper_runs(abi, net_ok, False, unsandboxed, below3), (abi, net_ok, env, tools)
    assert network.startswith("run") == _wrapper_runs(abi, net_ok, True, unsandboxed, below3), (abi, net_ok, env, network)
    capsys.readouterr()


def test_the_local_executor_refuses_without_the_opt_in():
    from letta.services.tool_sandbox.sandbox_report import decide

    tools, network = decide("local", 0, None, {})
    assert tools.startswith("refused: no Landlock") and network == tools
    tools, network = decide("local", 0, None, {"LETTA_ALLOW_UNSANDBOXED": "yes"})  # the server accepts 1/true/yes
    assert tools == network == "run WITHOUT isolation (LETTA_ALLOW_UNSANDBOXED=true)"


def test_remote_executors_say_landlock_is_not_used():
    from letta.services.tool_sandbox.sandbox_report import report_line

    assert "Landlock not used. Tools: run in the remote e2b sandbox (Landlock is not used)." in report_line("e2b", 0, None, {})


def test_ports_come_from_the_same_setting_as_the_sandbox_config():
    from letta.services.tool_sandbox.sandbox_report import decide

    assert decide("landlock", 8, True, {})[1] == (
        "run sandboxed, TCP connect to ports 53, 443 only for tools with an admin network grant (the default; a sandbox config can narrow the list)"
    )
    assert "ports 443, 3128 only for tools with an admin network grant (LETTA_LANDLOCK_TCP_CONNECT_PORTS;" in decide("landlock", 8, True, {"LETTA_LANDLOCK_TCP_CONNECT_PORTS": "3128, 443"})[1]
    refused = decide("landlock", 8, True, {"LETTA_LANDLOCK_TCP_CONNECT_PORTS": "443,5432"})[1]
    assert refused.startswith("refused: ") and "5432" in refused


def test_the_line_on_the_rig_host_and_on_weaker_kernels():
    from letta.services.tool_sandbox.sandbox_report import report_line

    assert report_line("landlock", 8, True, {}) == (
        "Tool sandbox: executor landlock, Landlock ABI 8, network rules enforced. Tools: run sandboxed. "
        "Network-enabled tools: run sandboxed, TCP connect to ports 53, 443 only for tools with an admin network grant (the default; a sandbox "
        "config can narrow the list)."
    )
    assert report_line("landlock", 6, False, {}).endswith(
        "Landlock ABI 6, network rules rejected by the kernel. Tools: run sandboxed. Network-enabled tools: "
        "refused: Landlock ABI 6, but this kernel rejects Landlock network rules."
    )
    assert "Landlock ABI 2, no network rules. Tools: refused: Landlock ABI 2 can't restrict file truncation" in report_line("landlock", 2, None, {})


def test_the_startup_report_never_raises(monkeypatch):
    import letta.services.tool_sandbox._landlock_detect as detect
    from letta.services.tool_sandbox.sandbox_report import startup_report

    def boom():
        raise RuntimeError("no kernel")

    monkeypatch.setattr(detect, "detect_sandbox_health", boom)
    assert startup_report({}) == "Tool sandbox: the startup report could not be made (RuntimeError: no kernel)."


def test_the_server_logs_the_report_at_startup():
    text = (ROOT / "letta/server/server.py").read_text()
    init = text[text.index("async def init_async"):text.index("async def _report_stored_upstream_endpoints_async")]
    assert "from letta.services.tool_sandbox.sandbox_report import startup_report" in init
    assert "logger.warning(startup_report())" in init  # the console's default level is WARNING


def test_health_probes_network_rules_on_the_wrappers_port(monkeypatch):
    # /v1/health and the report must see the same probe as the wrapper (port 443, per the port rules).
    import platform

    from letta.services.tool_sandbox import _landlock_detect

    probes = []
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    with mock.patch.dict(sys.modules, {"letta.services.tool_sandbox._landlock_ctypes": _fake_ctypes(8, True, probes)}):
        fn = getattr(_landlock_detect.detect_sandbox_health, "__wrapped__", _landlock_detect.detect_sandbox_health)
        assert fn() == {"landlock_abi": 8, "landlock_net_rules_enforced": True}
    assert probes == [443]


RIG = ROOT / "scripts/smoke/smoke_test.sh"


def _verdict_33(log):
    import re
    import subprocess

    text = RIG.read_text()
    emitters = [ln for ln in text.splitlines() if re.match(r"^(ok|bad|mark_invalid)\(\)\s*\{", ln)]
    fn = re.search(r"^verdict_33\(\) \{.*?^\}\n", text, re.S | re.M).group(0)
    script = "\n".join(["set -uo pipefail", "PASS=0; FAIL=0; INVALID=0", *emitters, fn, 'verdict_33 "$1"'])
    r = subprocess.run(["bash", "-c", script, "v", log], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}, timeout=30)
    return re.findall(r"^  (PASS|FAIL|INVALID)  ", r.stdout, re.M), r.stdout


def test_rig_check_33_reads_the_line_the_server_writes():
    # The rig's verdict is judged on the report's own output, so the two can't drift apart.
    from letta.services.tool_sandbox.sandbox_report import report_line

    good = report_line("landlock", 8, True, {})
    verdicts, out = _verdict_33(f"letta-1  | Letta.letta.server.server - WARNING - {good}\nletta-1  | ready")
    assert verdicts == ["PASS"] and good in out
    assert _verdict_33(report_line("landlock", 6, False, {}))[0] == ["FAIL"]
    assert _verdict_33(report_line("landlock", 3, None, {}))[0] == ["FAIL"]
    assert _verdict_33(report_line("local", 0, None, {"LETTA_ALLOW_UNSANDBOXED": "true"}))[0] == ["FAIL"]
    assert _verdict_33("Database migration completed successfully.")[0] == ["INVALID"]
    assert _verdict_33("")[0] == ["INVALID"]


def test_rig_runs_check_33_and_counts_it():
    import re

    text = RIG.read_text()
    assert "\nEXPECTED=87\n" in text  # check 33 is the 71st
    assert 'verdict_33 "$(docker compose -f "${COMPOSE_FILE}" logs --no-color letta 2>&1)"' in text
    selftest = text[text.index('if [ "${SMOKE_SELF_TEST:-0}" = "1" ]; then'):text.index("# P0-1: refuse before anything starts")]
    assert len(re.findall(r'^  _probe_exact \w+ +"\(33-\d\)', selftest, re.M)) == 3
