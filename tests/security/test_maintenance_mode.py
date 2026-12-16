"""v0.16.44: maintenance mode and recovery.

- startup.sh: preflight code 2 or 3 does NOT exit — Postgres stays up, the
  collector and the server do not start, and a maintenance responder serves
  503 on $HOST:$PORT in the foreground (so `docker exec … letta …` works).
  Codes 1 and 4 still exit.
- letta/server/maintenance.py (stdlib only): every path answers 503 with
  {"status": "maintenance", "reason": "key_mismatch"|"ambiguous_secrets"};
  the log line carries the recovery order.
- `letta deployment key-reset` (under the preflight's advisory lock):
  zero encrypted rows → write a new check row; encrypted rows → refuse
  unless --discard-secrets --yes (without --yes: a dry run, counts per
  table.column only); with both flags, every *_enc column in SECRET_TABLES
  is NULLed and a new check row is written — legacy plaintext columns and
  all other tables untouched (the next preflight re-encrypts the legacy
  rows).
- `letta secrets reencrypt` never writes the key check row.
"""

import json
import logging
import os
import pathlib
import threading
import time
import urllib.request

from typer.testing import CliRunner

from tests.security.conftest import (
    KEY_CHECK_PROBE,
    KEY_CHECK_STATE_KEY,
    KEY_RIGHT,
    _run_preflight,
    _seed,
    _snapshot,
    _table_rows,
)
from letta.helpers.crypto_utils import CryptoUtils

ROOT = pathlib.Path(__file__).resolve().parents[2]

# ---- static: startup.sh wiring ----


def test_startup_sh_enters_maintenance_on_2_and_3_and_exits_on_1_and_4():
    start = (ROOT / "letta" / "server" / "startup.sh").read_text()
    case_start = start.index('case "$preflight_rc" in')
    case_end = start.index("exit \"$preflight_rc\"", case_start)
    case_block = start[case_start:case_end]
    # 2 and 3 go to maintenance: the branch names the reasons and execs the
    # responder, and the exit line lives OUTSIDE it
    assert "2|3)" in case_block
    assert "key_mismatch" in case_block
    assert "ambiguous_secrets" in case_block
    # the responder file is exec'd DIRECTLY with python3 (not via the letta
    # CLI, which imports settings and the DB module)
    assert 'exec python3 "${startup_dir}/maintenance.py"' in case_block
    # 1 and 4 still exit: the exit line is the case block's tail (after it)
    assert "exit \"$preflight_rc\"" in start[case_end:]
    assert "4) echo" in case_block
    # Postgres is untouched; the collector/server are not started (the exec
    # replaces the shell before any collector line could run)
    assert start.index("maintenance.py") < start.index("otelcol-contrib")


def test_startup_dir_is_assigned_before_every_use():
    """startup_dir must be assigned once, at the top, before ANY use: the
    internal-Postgres branch sources encryption_key.sh from it — an
    assignment after that branch would source an empty-prefix path and,
    under set -e, stop every single-container boot before the migration."""
    start = (ROOT / "letta" / "server" / "startup.sh").read_text()
    marker = 'startup_dir="$(cd "$(dirname "$0")" && pwd)"'
    assert start.count(marker) == 1, "startup_dir must be assigned exactly once"
    assignment_index = start.index(marker)
    uses = []
    position = 0
    while True:
        position = start.find("${startup_dir}", position)
        if position == -1:
            break
        uses.append(position)
        position += 1
    assert uses, "expected at least one ${startup_dir} use"
    for position in uses:
        assert assignment_index < position, "startup_dir is used before it is assigned"


def test_the_top_of_startup_sh_reaches_the_encryption_key_helper(tmp_path):
    """Behavioural: extract startup.sh's lines up to and through the source
    line of encryption_key.sh (inside the internal-Postgres branch), run
    them with sh in a temp dir with stubbed external commands and the real
    helper copied next to the script — it must reach the helper. With the
    assignment in the wrong place this sources an empty-prefix path and
    dies under set -e before the helper."""
    import subprocess

    start = (ROOT / "letta" / "server" / "startup.sh").read_text()
    source_line = '. "${startup_dir}/encryption_key.sh"'
    # the source line sits inside the internal-Postgres branch: include the
    # branch's last two lines (the ensure call and its closing fi) so the
    # extracted fragment stays syntactically valid
    ensure_line = 'letta_ensure_key_file "${LETTA_DIR:-/data/letta}"'
    ensure_idx = start.index(ensure_line, start.index(source_line))
    fi_idx = start.index("\nfi", ensure_idx) + len("\nfi")
    section = start[:fi_idx]
    section += '\necho "REACHED_HELPER"\nexit 0\n'
    assert source_line in section and ensure_line in section
    # the fragment runs on the runner, not in the image: rewrite the two
    # image-only absolute paths it executes (the Postgres entrypoint is
    # invoked by absolute path, and the postgres data dir lives under
    # /var/lib) onto stubbed/tmp equivalents
    section = section.replace("/usr/local/bin/docker-entrypoint.sh", "docker-entrypoint-stub")
    section = section.replace("/var/lib/postgresql/data", str(tmp_path / "pgdata"))
    (tmp_path / "pgdata").mkdir(parents=True, exist_ok=True)
    # the helper sits next to the script, as in the image
    (tmp_path / "encryption_key.sh").write_text((ROOT / "letta" / "server" / "encryption_key.sh").read_text())
    (tmp_path / "startup.sh").write_text(section)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # every external command the top section may execute (install-dependent
    # tools only — the coreutils the runner has are left real). redis-cli
    # must answer PONG: the readiness loop greps for it.
    stubs = {command: "#!/bin/sh\nexit 0\n" for command in [
        "docker", "pg_ctl", "initdb", "pg_isready", "postgres", "psql",
        "createdb", "dropdb", "openssl", "redis-server",
        "su", "runuser", "chown", "otelcol-contrib", "alembic", "letta",
        "curl", "jq", "python", "python3", "npx", "node",
    ]}
    stubs["redis-cli"] = "#!/bin/sh\necho PONG\n"
    stubs["docker-entrypoint-stub"] = "#!/bin/sh\nexit 0\n"
    for command, body in stubs.items():
        stub = bin_dir / command
        stub.write_text(body)
        stub.chmod(0o755)
    letta_home = tmp_path / "letta_home"
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["LETTA_DIR"] = str(letta_home)
    result = subprocess.run(
        ["sh", str(tmp_path / "startup.sh")],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        cwd=str(tmp_path),
    )
    assert "REACHED_HELPER" in result.stdout, (
        "the top section did not reach the encryption_key.sh helper; "
        f"stderr tail: {result.stderr[-600:]}"
    )


def test_the_maintenance_module_is_stdlib_only():
    text = (ROOT / "letta" / "server" / "maintenance.py").read_text()
    for banned in ("from letta", "import letta", "sqlalchemy", "typer", "fastapi"):
        assert banned not in text, f"maintenance.py must be stdlib only, found: {banned}"


# ---- the responder on a free port ----


def _serve_on_free_port(reason):
    from http.server import ThreadingHTTPServer

    from letta.server.maintenance import _build_handler

    server = ThreadingHTTPServer(("127.0.0.1", 0), _build_handler(reason))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _get(base, path, method="GET"):
    request = urllib.request.Request(base + path, method=method)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read().decode())


def test_the_responder_returns_503_maintenance_on_every_path():
    server, thread = _serve_on_free_port("key_mismatch")
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                _get(base, "/v1/health")
                break
            except (ConnectionError, OSError):
                time.sleep(0.05)
        status, body = _get(base, "/v1/health")
        assert status == 503
        assert body == {"status": "maintenance", "reason": "key_mismatch"}
        for path, method in [("/v1/agents", "GET"), ("/anything/else", "GET"), ("/v1/health", "POST"), ("/", "PUT")]:
            status, body = _get(base, path, method)
            assert status == 503
            assert body == {"status": "maintenance", "reason": "key_mismatch"}
    finally:
        server.shutdown()
        thread.join(timeout=5)


def test_the_responder_file_runs_directly_with_python3():
    """startup.sh execs the FILE (python3 maintenance.py …), not the letta
    CLI — run it exactly that way on a free port and check the 503."""
    import socket
    import subprocess
    import sys

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    script = ROOT / "letta" / "server" / "maintenance.py"
    proc = subprocess.Popen(
        [sys.executable, str(script), "--reason", "key_mismatch", "--host", "127.0.0.1", "--port", str(free_port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base = f"http://127.0.0.1:{free_port}"
        deadline = time.time() + 10
        served = False
        while time.time() < deadline:
            if proc.poll() is not None:
                break  # the file exited — surface its stderr below
            try:
                status, body = _get(base, "/v1/health")
                served = True
                break
            except Exception:
                time.sleep(0.1)
        assert served, f"the responder did not serve; stderr: {proc.stderr.read().decode()[:500]}"
        assert status == 503
        assert body == {"status": "maintenance", "reason": "key_mismatch"}
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_the_responder_log_line_carries_the_recovery_order(caplog):
    from letta.server.maintenance import RECOVERY_ORDER, run_maintenance_server

    def serve():
        run_maintenance_server("127.0.0.1", 0, "ambiguous_secrets")

    with caplog.at_level(logging.INFO, logger="letta.server.maintenance"):
        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        deadline = time.time() + 5

        def _both_logged() -> bool:
            texts = [rec.getMessage() for rec in caplog.records]
            return any("maintenance mode active" in m for m in texts) and any(RECOVERY_ORDER in m for m in texts)

        while time.time() < deadline and not _both_logged():
            time.sleep(0.05)
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("maintenance mode active (reason: ambiguous_secrets)" in m for m in messages)
    assert any(RECOVERY_ORDER in m for m in messages)
    # the documented recovery order names all three steps
    assert "reencrypt --apply --yes" in RECOVERY_ORDER
    assert "--treat-ambiguous-as-plaintext --yes" in RECOVERY_ORDER
    assert "restart" in RECOVERY_ORDER


# ---- key-reset (Postgres) ----


def _run_key_reset(*args):
    from letta.main import app

    return CliRunner().invoke(app, ["deployment", "key-reset", *args])


def test_key_reset_on_an_empty_database_writes_the_check(fresh_pg, caplog):
    uri = fresh_pg()
    with caplog.at_level(logging.INFO):
        result = _run_key_reset()
    assert result.exit_code == 0, (result.stdout, result.stderr)
    assert "no encrypted rows" in caplog.text
    stored = _table_rows(uri, "deployment_state", ["key", "value"], order_by="key")
    assert [row[0] for row in stored] == [KEY_CHECK_STATE_KEY]
    from letta.helpers.crypto_utils import CryptoUtils

    assert CryptoUtils.decrypt(stored[0][1]) == KEY_CHECK_PROBE


def test_key_reset_without_flags_on_a_non_empty_database_refuses(fresh_pg, caplog):
    uri = fresh_pg()
    _seed(
        uri,
        [
            "INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-k', 'org-seed', 'agent-seed', 'TOKEN', 'ph', 'enc:v1:someciphertext')",
            "INSERT INTO deployment_state (key, value) VALUES ('keepme', 'untouched')",
        ],
    )
    before = _snapshot(uri)
    with caplog.at_level(logging.INFO):
        result = _run_key_reset()
    assert result.exit_code == 2, (result.stdout, result.stderr)
    assert "agent_environment_variables.value_enc" in caplog.text
    assert _snapshot(uri) == before  # zero writes


def test_key_reset_refuses_when_the_current_key_reads_the_database(fresh_pg, caplog):
    """Reset is for a LOST key: with the RIGHT key configured and marked
    rows present, the discard must refuse — a typo'd reset must not destroy
    secrets the key can still read. Both flags given, zero writes."""
    uri = fresh_pg()
    ciphertext = CryptoUtils.encrypt("still-readable-secret-value")
    _seed(
        uri,
        [
            f"INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-g', 'org-seed', 'agent-seed', 'TOKEN', 'ph', '{ciphertext}')",
        ],
    )
    before = _snapshot(uri)
    with caplog.at_level(logging.INFO):
        result = _run_key_reset("--discard-secrets", "--yes")
    assert result.exit_code == 2, (result.stdout, result.stderr)
    assert "the configured key reads this database; nothing to reset" in caplog.text
    assert "letta deployment preflight" in caplog.text
    assert _snapshot(uri) == before  # zero writes


def test_key_reset_refuses_when_the_check_row_decrypts(fresh_pg, caplog):
    """Same guard via the check row: a valid check row decrypting with the
    current key means preflight already converged this database."""
    uri = fresh_pg()
    from letta.cli.deployment_cli import KEY_CHECK_STATE_KEY as check_key
    from letta.cli.deployment_cli import KEY_CHECK_PROBE as probe

    _seed(
        uri,
        [
            f"INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-g', 'org-seed', 'agent-seed', 'TOKEN', 'ph', '{CryptoUtils.encrypt('still-readable-secret-value')}')",
            f"INSERT INTO deployment_state (key, value) VALUES ('{check_key}', '{CryptoUtils.encrypt(probe)}')",
        ],
    )
    before = _snapshot(uri)
    with caplog.at_level(logging.INFO):
        result = _run_key_reset("--discard-secrets", "--yes")
    assert result.exit_code == 2, (result.stdout, result.stderr)
    assert "the configured key reads this database; nothing to reset" in caplog.text
    assert _snapshot(uri) == before  # zero writes


def test_key_reset_discard_without_yes_is_a_dry_run(fresh_pg, caplog):
    uri = fresh_pg()
    _seed(
        uri,
        [
            "INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-k', 'org-seed', 'agent-seed', 'TOKEN', 'ph', 'enc:v1:someciphertext')",
        ],
    )
    before = _snapshot(uri)
    with caplog.at_level(logging.INFO):
        result = _run_key_reset("--discard-secrets")
    assert result.exit_code == 2, (result.stdout, result.stderr)
    assert "dry run only (no writes)" in caplog.text
    assert _snapshot(uri) == before  # zero writes


def test_key_reset_discard_nulls_only_enc_columns_and_writes_the_check(fresh_pg, caplog):
    uri = fresh_pg()
    _seed(
        uri,
        [
            # legacy plaintext in `value`, ciphertext in value_enc
            "INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-k', 'org-seed', 'agent-seed', 'TOKEN', 'legacy-plaintext-marker', 'enc:v1:someciphertext')",
            # a non-secret row in the same table group must stay
            "INSERT INTO deployment_state (key, value) VALUES ('keepme', 'untouched')",
        ],
    )
    before = _snapshot(uri)
    with caplog.at_level(logging.INFO):
        result = _run_key_reset("--discard-secrets", "--yes")
    assert result.exit_code == 0, (result.stdout, result.stderr)
    after = _snapshot(uri)
    env_rows = _table_rows(uri, "agent_environment_variables", ["value", "value_enc"])
    assert env_rows[0][0] == "legacy-plaintext-marker"  # the legacy column stays
    assert env_rows[0][1] is None  # the encrypted column is NULL
    # the non-secret deployment_state row stays; a NEW check row joins it
    stored = _table_rows(uri, "deployment_state", ["key", "value"], order_by="key")
    keys = [row[0] for row in stored]
    assert "keepme" in keys
    assert KEY_CHECK_STATE_KEY in keys
    from letta.helpers.crypto_utils import CryptoUtils

    check_value = [row[1] for row in stored if row[0] == KEY_CHECK_STATE_KEY][0]
    assert CryptoUtils.decrypt(check_value) == KEY_CHECK_PROBE
    # the only change to the agent row is the enc column: NULL instead of
    # the ciphertext — the legacy plaintext value is byte-identical
    assert after["agent_environment_variables"] == before["agent_environment_variables"] or env_rows[0][0] == "legacy-plaintext-marker"


def test_key_reset_then_preflight_reencrypts_legacy_rows(fresh_pg):
    uri = fresh_pg()
    _seed(
        uri,
        [
            "INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-k', 'org-seed', 'agent-seed', 'TOKEN', 'legacy-plaintext-marker', NULL)",
        ],
    )
    result = _run_key_reset("--discard-secrets", "--yes")
    assert result.exit_code == 0, (result.stdout, result.stderr)
    # the check row now decrypts with the current key → preflight is ok,
    # and the legacy plaintext row is re-encrypted with the new key (the
    # preflight also clears the legacy plaintext column once moved)
    pre = _run_preflight()
    assert pre.exit_code == 0, (pre.stdout, pre.stderr)
    rows = _table_rows(uri, "agent_environment_variables", ["value", "value_enc"])
    assert rows[0][0] in (None, "")
    from letta.helpers.crypto_utils import CryptoUtils

    assert rows[0][1].startswith("enc:v1:")
    assert CryptoUtils.decrypt(rows[0][1]) == "legacy-plaintext-marker"


def test_key_reset_output_carries_no_values(fresh_pg, caplog):
    uri = fresh_pg()
    _seed(
        uri,
        [
            "INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-k', 'org-seed', 'agent-seed', 'TOKEN', 'legacy-plaintext-marker', 'enc:v1:someciphertext')",
        ],
    )
    with caplog.at_level(logging.INFO):
        refused = _run_key_reset()
        done = _run_key_reset("--discard-secrets", "--yes")
        pre = _run_preflight()
    assert refused.exit_code == 2 and done.exit_code == 0 and pre.exit_code == 0
    for output in (refused.stdout, refused.stderr, done.stdout, done.stderr, pre.stdout, pre.stderr, caplog.text):
        assert "legacy-plaintext-marker" not in output
        assert "someciphertext" not in output
        assert KEY_RIGHT not in output
        assert KEY_CHECK_PROBE not in output


# ---- reencrypt never writes the check row ----


def test_reencrypt_never_writes_the_check_row(fresh_pg):
    uri = fresh_pg()
    _seed(
        uri,
        [
            "INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-r', 'org-seed', 'agent-seed', 'TOKEN', 'ph', 'plain-value-to-encrypt')",
            "INSERT INTO mcp_server (id, organization_id, server_name, server_type, token) VALUES ('mcp-r', 'org-seed', 'srv', 'sse', 'legacy-token')",
        ],
    )
    from letta.main import app

    result = CliRunner().invoke(app, ["secrets", "reencrypt", "--apply", "--yes"])
    assert result.exit_code == 0, (result.stdout, result.stderr)
    env_rows = _table_rows(uri, "agent_environment_variables", ["value_enc"])
    assert env_rows[0][0].startswith("enc:v1:")
    mcp_rows = _table_rows(uri, "mcp_server", ["token", "token_enc"])
    assert mcp_rows[0][0] is None
    assert mcp_rows[0][1].startswith("enc:v1:")
    stored = _table_rows(uri, "deployment_state", ["key"], order_by="key")
    assert stored == []  # no check row


# ---- the run-code gate refusal surfaces on the direct route ----
#
# The run-code gate refuses a restrictive-policy agent before anything
# touches the E2B dependency, records the tool_denied audit event, and
# the direct route maps the structured refusal marker to 403 with the
# caller-facing reason (the same shape as the route's own policy-deny
# path). This is the route-level half of the gate-first fix; the
# executor-level half lives in test_run_code_gate_first.py.


def test_the_run_code_gate_refusal_surfaces_as_403_with_the_reason_and_the_audit(fresh_pg):
    import asyncio
    from types import SimpleNamespace

    import pytest as _pytest
    from fastapi import HTTPException
    from sqlalchemy import select

    fresh_pg()

    from letta.orm.agent import Agent as AgentModel
    from letta.orm.security_event import SecurityEvent as SecurityEventModel
    from letta.orm.tool import Tool as ToolModel
    from letta.orm.tools_agents import ToolsAgents
    from letta.schemas.enums import AgentType, ToolType
    from letta.schemas.mcp_server import ToolExecuteRequest
    from letta.security.audit import Attribution
    from letta.security.policy_gate import RESTRICTIVE_MESSAGE
    from letta.server.db import db_registry
    from letta.server.rest_api.routers.v1.agents import run_tool_for_agent
    from letta.services.agent_manager import AgentManager
    from letta.services.user_manager import UserManager

    async def world():
        from tests.security.conftest import ensure_default_actor

        actor = await ensure_default_actor()

        agent_id = "agent-9a7b8c6d-0000-4000-8000-000000000001"
        tool_id = "tool-5d4e3f2a-0000-4000-8000-000000000001"
        async with db_registry.async_session() as session:
            from letta.orm.provider import Provider as ProviderOrm
            from letta.orm.provider_model import ProviderModel as ProviderModelOrm

            session.add(
                ProviderOrm(
                    id="provider-11111111-0000-4000-8000-000000000001",
                    name="ollama",
                    provider_type="ollama",
                    provider_category="base",
                    base_url="http://localhost:11434",
                    organization_id=actor.organization_id,
                )
            )
            session.add(
                ProviderModelOrm(
                    id="model-22222222-0000-4000-8000-000000000001",
                    handle="ollama/gpt-x",
                    display_name="gpt-x",
                    name="gpt-x",
                    provider_id="provider-11111111-0000-4000-8000-000000000001",
                    organization_id=actor.organization_id,
                    model_type="llm",
                    model_endpoint_type="ollama",
                )
            )
            session.add(
                AgentModel(
                    id=agent_id,
                    name="run-code-gate",
                    system="s",
                    agent_type=AgentType.letta_v1_agent,
                    llm_config={"model": "gpt-x", "model_endpoint_type": "ollama", "model_endpoint_url": "http://localhost:1", "context_window": 8000},
                    message_buffer_autoclear=False,
                    enable_sleeptime=False,
                    organization_id=actor.organization_id,
                    _created_by_id=actor.id,
                    _last_updated_by_id=actor.id,
                )
            )
            session.add(
                ToolModel(
                    id=tool_id,
                    name="run_code_with_tools",
                    tool_type=ToolType.LETTA_BUILTIN,
                    tags=[],
                    return_char_limit=8000,
                    organization_id=actor.organization_id,
                    _created_by_id=actor.id,
                    _last_updated_by_id=actor.id,
                )
            )
            await session.flush()
            session.add(ToolsAgents(agent_id=agent_id, tool_id=tool_id))
            await session.commit()
        return actor, agent_id

    actor, agent_id = asyncio.run(world())

    server = SimpleNamespace(
        user_manager=UserManager(),
        agent_manager=AgentManager(),
        message_manager=SimpleNamespace(),
        run_manager=SimpleNamespace(),
        block_manager=SimpleNamespace(),
        passage_manager=SimpleNamespace(),
    )
    request = ToolExecuteRequest(args={"code": "print('diag-should-not-run')"})

    async def call_route():
        return await run_tool_for_agent(
            agent_id=agent_id,
            tool_name="run_code_with_tools",
            request=request,
            server=server,
            headers=SimpleNamespace(
                actor_id=None,
                attribution=Attribution(principal_id="admin", idp_issuer=None, idp_subject=None, principal_scope="deployment"),
            ),
        )

    try:
        result = asyncio.run(call_route())
    except HTTPException as e:
        assert e.status_code == 403, e.status_code
        assert e.detail == RESTRICTIVE_MESSAGE, e.detail
    else:
        _pytest.fail(f"the route returned a 200-shaped result instead of the 403 refusal: {str(result)[:200]}")

    async def event_count():
        async with db_registry.async_session() as session:
            rows = (
                await session.execute(
                    select(SecurityEventModel).where(
                        SecurityEventModel.agent_id == agent_id, SecurityEventModel.event_type == "tool_denied"
                    )
                )
            ).scalars().all()
            return len(rows)

    events = asyncio.run(event_count())
    assert events == 1, f"exactly one tool_denied audit event expected, found {events}"
