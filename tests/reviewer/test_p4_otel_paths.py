"""v0.16.42 Phase 4: the in-image OTel collector and the dev compose use the current data dir (reviewer-authored).

v0.16.41 moved LETTA_DIR to /data/letta, but the collector configs still named /root/.letta/logs: the file
exporter's directory did not exist and the ClickHouse filelog receiver tailed a file the server no longer
writes. startup.sh now exports LETTA_LOG_DIR (the same directory letta/log.py writes to) before it starts the
collector, and the configs read it. development.compose.yml mounted its credentials and config at /root/.letta.
Rig check 32 checks that the collector is running with that directory.
"""

import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
STARTUP = ROOT / "letta/server/startup.sh"
OTEL = ROOT / "otel"
RIG = ROOT / "scripts/smoke/smoke_test.sh"


def test_no_collector_config_or_dev_compose_names_root_letta():
    for f in [*sorted(OTEL.glob("*.yaml")), ROOT / "development.compose.yml"]:
        assert "/root/.letta" not in f.read_text(), f.name


def test_collector_configs_read_letta_log_dir():
    assert "path: ${env:LETTA_LOG_DIR}/traces.json" in (OTEL / "otel-collector-config-file.yaml").read_text()
    for name in ("otel-collector-config-clickhouse.yaml", "otel-collector-config-clickhouse-prod.yaml"):
        assert "- ${env:LETTA_LOG_DIR}/Letta.log" in (OTEL / name).read_text(), name


def _log_dir_lines():
    text = STARTUP.read_text()
    m = re.search(r'^export LETTA_LOG_DIR=.*\n^mkdir -p "\$\{LETTA_LOG_DIR\}".*\n', text, re.M)
    assert m, "startup.sh must export LETTA_LOG_DIR and create it"
    assert m.start() < text.index('/usr/local/bin/otelcol-contrib --config "$CONFIG_FILE" &'), "before the collector starts"
    return m.group(0)


def _resolve(env):
    script = "set -eu\n" + _log_dir_lines().replace('mkdir -p "${LETTA_LOG_DIR}"', ': "${LETTA_LOG_DIR}"') + 'printf %s "$LETTA_LOG_DIR"\n'
    return subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True, timeout=30).stdout


def test_log_dir_follows_letta_dir():
    assert _resolve({"PATH": "/usr/bin:/bin", "LETTA_DIR": "/data/letta", "HOME": "/root"}) == "/data/letta/logs"
    assert _resolve({"PATH": "/usr/bin:/bin", "LETTA_DIR": "/srv/x", "HOME": "/root"}) == "/srv/x/logs"


def test_log_dir_without_letta_dir_is_where_the_app_logs():
    # the old-layout boot leaves LETTA_DIR unset; letta/constants.py then uses ~/.letta
    assert _resolve({"PATH": "/usr/bin:/bin", "HOME": "/root"}) == "/root/.letta/logs"
    assert _resolve({"PATH": "/usr/bin:/bin"}) == "/root/.letta/logs"


def test_dev_compose_mounts_the_current_data_dir():
    text = (ROOT / "development.compose.yml").read_text()
    assert "~/.letta/credentials:/data/letta/credentials" in text
    assert "./configs/server_config.yaml:/data/letta/config" in text


def test_rig_check32_and_its_canaries():
    text = RIG.read_text()
    assert "\nEXPECTED=76\n" in text
    block = text[text.index('echo "== check 32:'):]
    assert '"/usr/local/bin/otelcol-contrib --config"*)' in block  # a prefix match: the probe's own cmdline mentions it
    assert 'sed -n "s/^LETTA_LOG_DIR=//p"' in block
    selftest = text[text.index('if [ "${SMOKE_SELF_TEST:-0}" = "1" ]; then'):text.index("# P0-1: refuse before anything starts")]
    assert len(re.findall(r'^  _probe_exact \w+ +"\(32-\d\)', selftest, re.M)) == 4


def _verdict(arg):
    text = RIG.read_text()
    emitters = [ln for ln in text.splitlines() if re.match(r"^(ok|bad|mark_invalid)\(\)\s*\{", ln)]
    fn = re.search(r"^verdict_32\(\) \{.*?^\}\n", text, re.S | re.M).group(0)
    script = "\n".join(["set -uo pipefail", "PASS=0; FAIL=0; INVALID=0", *emitters, fn, 'verdict_32 "$1"'])
    r = subprocess.run(["bash", "-c", script, "v", arg], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}, timeout=30)
    return re.findall(r"^  (PASS|FAIL|INVALID)  ", r.stdout, re.M)


def test_verdict_32():
    assert _verdict("1|/data/letta/logs") == ["PASS"]
    assert _verdict("2|/data/letta/logs") == ["PASS"]
    assert _verdict("0|") == ["FAIL"]
    assert _verdict("1|/root/.letta/logs") == ["FAIL"]
    assert _verdict("1|") == ["FAIL"]
    assert _verdict("|") == ["INVALID"]
    assert _verdict("") == ["INVALID"]
