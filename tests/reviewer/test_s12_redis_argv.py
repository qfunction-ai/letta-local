"""v0.16.42 S-12 and the Redis argv item (reviewer-authored).

S-12: importing an agent file defaulted to override_existing_tools=True, so an uploaded file could replace the
source code of an existing tool that other agents run. Every import entry point now defaults to False; a caller
who wants the overwrite asks for it.

Redis argv: startup.sh waited for the internal Redis with `redis-cli -a "$REDIS_PASSWORD"`, which puts the
generated password in /proc/<pid>/cmdline, readable by every uid. It now passes it in REDISCLI_AUTH.

Every subprocess gets an explicit env with no GIT_* variables (this file runs inside the pre-push hook).
"""

import ast
import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
AGENTS = ROOT / "letta/server/rest_api/routers/v1/agents.py"
SERIALIZER = ROOT / "letta/services/agent_serialization_manager.py"
STARTUP = ROOT / "letta/server/startup.sh"
FIXTURE = "redis-pw-fixture"


def _defaults(path, func_name):
    """The default of override_existing_tools in each def named func_name (AST, no import)."""
    tree = ast.parse(path.read_text())
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            args = node.args.args + node.args.kwonlyargs
            defaults = [None] * (len(node.args.args) - len(node.args.defaults)) + list(node.args.defaults) + list(node.args.kw_defaults)
            for arg, default in zip(args, defaults):
                if arg.arg == "override_existing_tools":
                    found.append(default)
    assert found, f"{func_name} has no override_existing_tools parameter"
    return found


def _value(default):
    # a plain constant, or Form(<constant>, ...)
    if isinstance(default, ast.Call):
        return default.args[0].value
    return default.value


def test_import_routes_default_to_no_override():
    for name in ("import_agent", "import_agent_legacy", "_import_agent"):
        assert [_value(d) for d in _defaults(AGENTS, name)] == [False], name


def test_serializer_defaults_to_no_override():
    assert [_value(d) for d in _defaults(SERIALIZER, "import_file")] == [False]


def test_startup_never_puts_the_redis_password_in_argv():
    text = STARTUP.read_text()
    assert not re.search(r"redis-cli[^\n]*\s-a\s", text), "redis-cli -a puts the password in argv"
    assert 'REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli ping' in text


def test_the_wait_loop_authenticates_through_the_env(tmp_path):
    # Run the startup script's own wait line against a stub redis-cli that records argv and REDISCLI_AUTH.
    line = next(ln for ln in STARTUP.read_text().splitlines() if "REDISCLI_AUTH" in ln and "until" in ln)
    stub = tmp_path / "redis-cli"
    stub.write_text('#!/bin/sh\necho "argv:$*" >> "$LOG"\necho "auth:${REDISCLI_AUTH:-}" >> "$LOG"\necho PONG\n')
    stub.chmod(0o755)
    log = tmp_path / "log"
    script = f"{line.strip()}\n  :\ndone\n"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(PATH=f"{tmp_path}{os.pathsep}{env.get('PATH', '')}", LOG=str(log), HOME=str(tmp_path))
    env.update({"REDIS_PASSWORD": FIXTURE})
    r = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    lines = log.read_text().splitlines()
    assert "argv:ping" in lines
    assert f"auth:{FIXTURE}" in lines
    assert not any(FIXTURE in ln for ln in lines if ln.startswith("argv:"))
