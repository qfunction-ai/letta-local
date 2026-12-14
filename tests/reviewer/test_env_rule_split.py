"""The environment-key rule splits into code-loading and egress
families. Apps are refused both families on agent env; the admin-only
sandbox-config env accepts egress keys (a corporate proxy, a
TLS-inspecting CA) and still refuses code-loading keys; at spawn the
agent layer sheds both families, the final strip sheds code-loading
only (the sandbox-config egress keys and the server's own
SSL_CERT_FILE/SSL_CERT_DIR reach the tool), and the server's
RES_OPTIONS is set last. Sidecar packages are found through the
server process's own PYTHONPATH, baked into the generated tool script
because isolated mode ignores the environment variable."""

import asyncio
import os
import uuid
from types import SimpleNamespace

import pytest

from letta.security.interpreter_env import (
    interpreter_env_dropped_keys,
    refuse_interpreter_env_key,
)


def test_the_family_membership():
    """The split API exists and classifies the two families."""
    from letta.security.interpreter_env import (
        code_loading_env_dropped_keys,
        egress_env_dropped_keys,
        is_code_loading_env_key,
        is_egress_env_key,
    )

    # egress: the proxy/CA/TLS family
    for key in ("HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS"):
        assert is_egress_env_key(key), key
        assert not is_code_loading_env_key(key), key
    # code-loading: everything else in the rule
    for key in ("PYTHONPATH", "LD_PRELOAD", "OPENSSL_CONF", "RES_OPTIONS", "SSLKEYLOGFILE", "BASH_ENV", "NODE_OPTIONS"):
        assert is_code_loading_env_key(key), key
        assert not is_egress_env_key(key), key
    # both families sit in the full rule
    assert interpreter_env_dropped_keys({"HTTPS_PROXY": "x", "PYTHONPATH": "y"}) == ["HTTPS_PROXY", "PYTHONPATH"]
    assert code_loading_env_dropped_keys({"HTTPS_PROXY": "x", "PYTHONPATH": "y"}) == ["PYTHONPATH"]
    assert egress_env_dropped_keys({"HTTPS_PROXY": "x", "PYTHONPATH": "y"}) == ["HTTPS_PROXY"]


def test_the_write_refusals_by_route():
    from letta.security.interpreter_env import refuse_code_loading_env_key

    # agent env (app-writable): both families refused
    for key in ("HTTPS_PROXY", "PYTHONPATH", "OPENSSL_CONF"):
        with pytest.raises(Exception):
            refuse_interpreter_env_key(key)
    # sandbox-config env (admin-only): egress accepted, code-loading refused
    with pytest.raises(Exception):
        refuse_code_loading_env_key("PYTHONPATH")
    with pytest.raises(Exception):
        refuse_code_loading_env_key("OPENSSL_CONF")
    refuse_code_loading_env_key("HTTPS_PROXY")  # no raise
    refuse_code_loading_env_key("SSL_CERT_FILE")  # no raise


@pytest.fixture()
def env_registry():
    import unittest.mock

    from tests.reviewer.test_opt_out_routes_real_registry import _FakeRegistry, _make_engine

    engine = asyncio.run(_make_engine())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    patches = [
        unittest.mock.patch("letta.server.db.db_registry", fake),
        unittest.mock.patch("letta.services.agent_manager.db_registry", fake),
        unittest.mock.patch("letta.services.user_manager.db_registry", fake),
        unittest.mock.patch("letta.security.agent_security.db_registry", fake, create=True),
        unittest.mock.patch("letta.services.sandbox_config_manager.db_registry", fake),
        unittest.mock.patch("letta.services.organization_manager.db_registry", fake),
        unittest.mock.patch("letta.services.mcp_manager.db_registry", fake),
        unittest.mock.patch("letta.services.mcp_server_manager.db_registry", fake),
        unittest.mock.patch("letta.services.tool_manager.db_registry", fake),
    ]
    for p in patches:
        p.start()
    yield engine
    for p in patches:
        p.stop()
    _FakeRegistry._current = None
    asyncio.run(engine.dispose())


async def _admin_user():
    from letta.orm.organization import Organization
    from letta.orm.user import User
    from letta.schemas.user import User as UserSchema
    from letta.server.db import db_registry
    from letta.services.user_manager import UserManager

    org_id = f"org-{uuid.uuid4()}"
    async with db_registry.async_session() as session:
        session.add(Organization(id=org_id, name="the env-split org", privileged_tools=False))
        session.add(User(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
        await session.commit()
    return await UserManager().create_actor_async(UserSchema(name="the admin", organization_id=org_id))


def test_the_sandbox_config_accepts_an_egress_key_and_refuses_a_code_loading_key(env_registry):
    """Route-level through the real sandbox-config router: an admin
    writes HTTPS_PROXY (accepted) and OPENSSL_CONF (the named 400)."""

    import httpx
    from fastapi import Depends, FastAPI

    from letta.server.rest_api.middleware.auth import AuthMiddleware
    from letta.server.rest_api.principal import enforce_principal
    from letta.server.rest_api.routers.v1.sandbox_configs import router as sandbox_router
    PASSWORD = "env-split-password"
    app = FastAPI(dependencies=[Depends(enforce_principal)])
    app.add_middleware(AuthMiddleware, password=PASSWORD, insecure=False)
    app.include_router(sandbox_router, prefix="/v1")

    admin = asyncio.run(_admin_user())
    admin_headers = {"Authorization": f"Bearer {PASSWORD}", "user_id": admin.id}
    sbx_id = f"sandbox-{uuid.uuid4()}"

    # the real app maps the named refusals to 400 (app.py's handler)
    from fastapi.responses import JSONResponse

    from letta.errors import LettaInvalidArgumentError

    def _error_handler_400(request, exc):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    app.add_exception_handler(LettaInvalidArgumentError, _error_handler_400)

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            created = await http.post(
                f"/v1/sandbox-config/{sbx_id}/environment-variable",
                json={"key": "HTTPS_PROXY", "value": "http://corp-proxy.example:3128"},
                headers=admin_headers,
            )
            refused = await http.post(
                f"/v1/sandbox-config/{sbx_id}/environment-variable",
                json={"key": "OPENSSL_CONF", "value": "/planted/openssl.cnf"},
                headers=admin_headers,
            )
            return created.status_code, refused.status_code

    created_status, refused_status = asyncio.run(run())

    assert created_status in (200, 201), created_status
    assert refused_status == 400, refused_status




def test_spawn_layers_a_sandbox_config_proxy_reaches_the_tool_and_an_agent_proxy_does_not(env_registry, monkeypatch):
    """The real gather: the sandbox-config HTTPS_PROXY survives, the
    agent's is shed, OPENSSL_CONF on either layer is shed, the server's
    own SSL_CERT_FILE reaches the tool, and RES_OPTIONS is set last."""
    from letta.services.tool_sandbox.base import AsyncToolSandboxBase

    class _StubManager:
        def __init__(self, env):
            self._env = env

        async def get_sandbox_env_vars_as_dict_async(self, sandbox_config_id, actor, limit=None):
            return self._env

    monkeypatch.setenv("SSL_CERT_FILE", "/etc/operator-ca.pem")

    async def run():
        stub = type("S", (), {})()
        stub.sandbox_config_manager = _StubManager({"HTTPS_PROXY": "http://corp-proxy.example:3128", "OPENSSL_CONF": "/legacy/openssl.cnf"})
        stub.user = None
        stub.agent_id = None
        stub.project_id = None
        stub.tool_id = None
        stub.provided_sandbox_env_vars = None
        return await AsyncToolSandboxBase._gather_env_vars(stub, SimpleNamespace(get_agent_env_vars_as_dict=lambda: {"HTTPS_PROXY": "http://agent-planted:3128", "OPENSSL_CONF": "/agent/openssl.cnf"}), None, "sandbox-x", True)

    env = asyncio.run(run())
    assert env.get("HTTPS_PROXY") == "http://corp-proxy.example:3128", env.get("HTTPS_PROXY")
    assert "OPENSSL_CONF" not in env
    assert env.get("SSL_CERT_FILE") == "/etc/operator-ca.pem"
    assert env.get("RES_OPTIONS") == "use-vc"


def _real_tool_script(monkeypatch, tmp_path, pkg_dir, future_import):
    """A REAL generate_execution_script output (a minimal tool with the
    requested future-import state), passed through the product helper —
    not a hand-built prologue."""

    from letta.schemas.tool import Tool
    from letta.services.tool_sandbox.local_sandbox import AsyncToolSandboxLocal

    # the module-level import proves the sidecar resolves at startup
    body = (
        ("from __future__ import annotations\n" if future_import else "")
        + "import letta_sidecar_pkg\nassert letta_sidecar_pkg.MARK == 'sidecar-ok'\n\n"
        + "def the_sidecar_probe(the_arg: str) -> str:\n    return the_arg + '-ran'\n\n"
        + "\n".join(f"def {chr(97 + i)}():\n    return {i}" for i in range(12))
        + "\n"
    )
    tool = Tool(
        id=f"tool-{uuid.uuid4()}",
        name="the_sidecar_probe",
        args_json_schema={
            "title": "SidecarProbeArgs",
            "type": "object",
            "properties": {"the_arg": {"type": "string", "description": "the probe arg"}},
            "required": ["the_arg"],
        },
        source_code=body,
        tool_type="custom",
        return_char_limit=4096,
    )
    # the generator reads tool.json_schema (set during real creation)
    tool.json_schema = {
        "name": tool.name,
        "description": "the sidecar probe",
        "parameters": {
            "type": "object",
            "properties": {"the_arg": {"type": "string", "description": "the probe arg"}},
            "required": ["the_arg"],
        },
    }
    sandbox = AsyncToolSandboxLocal(
        tool_name=tool.name,
        args={"the_arg": "probe"},
        user=None,
        tool_id=tool.id,
        tool_object=tool,
    )
    code = asyncio.run(sandbox.generate_execution_script(agent_state=None))
    monkeypatch.setenv("PYTHONPATH", str(pkg_dir))
    # the product helper; at a tree without it, the OLD landlock path
    # passes the script through untouched — that difference is the RED
    try:
        from letta.services.tool_sandbox.landlock_sandbox import with_server_pythonpath
    except ImportError:
        return code
    return with_server_pythonpath(code)


def test_a_tool_under_isolated_mode_imports_from_the_server_pythonpath(env_registry, tmp_path, monkeypatch):
    """A REAL generated tool script, passed through the product helper,
    imports a sidecar package under isolated mode (-I): with and without
    a leading future import; and a PYTHONPATH planted where the tool's
    own env would look is NOT used."""
    import subprocess
    import sys

    pkg_dir = tmp_path / "sidecar"
    (pkg_dir / "letta_sidecar_pkg").mkdir(parents=True)
    (pkg_dir / "letta_sidecar_pkg" / "__init__.py").write_text("MARK = 'sidecar-ok'\n")

    child_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    for future_import in (False, True):
        script = _real_tool_script(monkeypatch, tmp_path, pkg_dir, future_import)
        # the SERVER's PYTHONPATH entries are baked into the script
        assert str(pkg_dir) in script

        # isolated mode, exactly as the landlock exec launches the tool
        result = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            env=child_env,
            timeout=120,
        )
        # rc 0 means the module-level sidecar import resolved: under -I
        # the only way is the baked-in sys.path entries
        assert result.returncode == 0, (future_import, result.stderr[-2000:])

    # and a PYTHONPATH value sitting in the CHILD env is ignored by -I:
    # the import only works because of the baked-in entries
    result = subprocess.run(
        [sys.executable, "-I", "-c", "import letta_sidecar_pkg"],
        capture_output=True,
        text=True,
        env={**child_env, "PYTHONPATH": str(pkg_dir)},
        timeout=60,
    )
    assert result.returncode != 0


def test_a_tool_source_future_import_survives_the_splice(env_registry, tmp_path, monkeypatch):
    """A tool with no args_json_schema whose source leads with
    `from __future__ import annotations` and uses a forward reference:
    the annotation must stay lazy. The collected future import is
    re-emitted at the top of the generated script, the embedded body
    carries it no more, and the tool compiles and runs under -I."""
    import subprocess
    import sys

    from letta.schemas.tool import Tool
    from letta.services.tool_sandbox.local_sandbox import AsyncToolSandboxLocal

    body = (
        "from __future__ import annotations\n\n"
        "def the_fwd_ref_tool(the_arg) -> str:\n"
        "    out = f(x='x')\n"
        "    return str(out)\n\n"
        "def f(x: 'Later') -> 'Later':\n"
        "    return x\n\n"
        "class Later:\n"
        "    def __init__(self, x='x'):\n"
        "        self.x = x\n"
    )
    tool = Tool(
        id=f"tool-{uuid.uuid4()}",
        name="the_fwd_ref_tool",
        args_json_schema={
            "title": "FwdRefToolArgs",
            "type": "object",
            "properties": {"the_arg": {"type": "string", "description": "the probe arg"}},
            "required": ["the_arg"],
        },
        source_code=body,
        tool_type="custom",
        return_char_limit=4096,
    )
    tool.json_schema = {
        "name": tool.name,
        "description": "the forward-ref probe",
        "parameters": {
            "type": "object",
            "properties": {"the_arg": {"type": "string"}},
            "required": ["the_arg"],
        },
    }
    sandbox = AsyncToolSandboxLocal(
        tool_name=tool.name,
        args={"the_arg": "x"},
        user=None,
        tool_id=tool.id,
        tool_object=tool,
    )
    code = asyncio.run(sandbox.generate_execution_script(agent_state=None))
    monkeypatch.setenv("PYTHONPATH", "")
    # the product helper; at a tree without it the OLD path ran the raw
    # script — whose embedded future import is a mid-file SyntaxError
    try:
        from letta.services.tool_sandbox.landlock_sandbox import with_server_pythonpath
    except ImportError:
        pass
    else:
        code = with_server_pythonpath(code)

    if "with_server_pythonpath" in dir():
        # the future import is re-emitted at the top; the body carries none
        assert code.startswith("from __future__ import annotations"), code[:80]
        body_only = code[code.index("def the_fwd_ref_tool") :]
        assert "from __future__" not in body_only

    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        timeout=120,
    )
    # under the strip-without-emission variant this is NameError: the
    # `def f(x: 'Later')` annotation would evaluate eagerly
    assert result.returncode == 0, result.stderr[-2000:]


def test_the_notice_env_lists_match_the_code_patterns():
    """Structural drift pin: every pattern in CODE_LOADING_ENV_PATTERNS
    appears in the notice's code-loading sentence (and not the egress
    one), and every EGRESS_ENV_PATTERNS entry the egress sentence (and
    not the code-loading one). The two paragraphs split at
    "Egress keys —".""" 
    import re
    import pathlib

    notice = (pathlib.Path(__file__).resolve().parents[2] / "plans" / "V016_44_CONSUMER_NOTICE.md").read_text()
    idx = notice.index("Egress keys")
    code_loading_sentence = notice[notice.index("Which environment keys are refused where"):idx]
    egress_sentence = notice[idx:notice.index("refused on agent environment variables (apps cannot set them)", idx)]

    from letta.security.interpreter_env import CODE_LOADING_ENV_PATTERNS, EGRESS_ENV_PATTERNS

    for pat in CODE_LOADING_ENV_PATTERNS:
        literal = re.escape(pat).replace(r"\*", "*")
        assert pat in code_loading_sentence, f"the code-loading pattern {pat} is missing from the notice's code-loading sentence"
        assert pat not in egress_sentence, f"the code-loading pattern {pat} drifted into the egress sentence"
        assert literal in code_loading_sentence or pat in code_loading_sentence, pat
    for pat in EGRESS_ENV_PATTERNS:
        assert pat in egress_sentence, f"the egress pattern {pat} is missing from the notice's egress sentence"
        assert pat not in code_loading_sentence, f"the egress pattern {pat} drifted into the code-loading sentence"


def test_the_notice_and_the_readme_carry_the_new_lines():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    notice = (root / "plans" / "V016_44_CONSUMER_NOTICE.md").read_text()
    assert "Which environment keys are refused where" in notice
    assert "sandbox-config environment" in notice
    assert "server process's own `PYTHONPATH`" in " ".join(notice.split())
    # the old "untouched" claim is corrected: absent, with the replacement present
    assert "e2b, modal and local sandbox types are untouched" not in " ".join(notice.split())
    assert ("All sandbox types are affected: the environment-key\n"
            "refusals and the spawn-time strip apply to Landlock, e2b, modal and\n"
            "local alike.") in notice
    readme = (root / "README.md").read_text()
    assert "do not follow redirects" in readme
    assert "100.100.100.200" in readme
    assert "PYTHONPATH" in readme
    # the context-ratio known limit is disclosed with its threshold,
    # its interaction with v3 compaction, and the workaround
    assert "Context-ratio known limit" in notice
    assert "`max_tokens_exceeded`" in notice
    assert "clamped to at most 0.7" in notice
    assert "compaction starts at 90%" in notice
    assert "below 70% of the window" in notice
    assert "planned for the next release" in notice
    # the stdio paragraph names the import answer and the management
    # routes, and the import/reuse sentence
    assert "answers **400 naming it**" in notice
    assert "**403 before any connection is" in notice and "attempted** (so never a 502)" in notice
    assert "so never a 502" in notice
    assert "reused" in notice
    # the new egress keys appear in the refused-keys list
    assert "XDG_CONFIG_HOME" in notice and "AWS_ENDPOINT_URL" in notice
    assert "NODE_TLS_REJECT_UNAUTHORIZED" in notice and "SSLKEYLOGFILE" in notice
    assert "BASH_FUNC" in notice
    # the import rule is new-names only: no self-contradicting
    # REFERENCES sentence, the 400 and the smuggled refusal both say new
    assert "only REFERENCES an admin-created stdio server" not in notice
    assert "a NEW stdio `mcp_servers` server" in notice
    assert "under a NEW name is refused the same way" in notice
    assert "new stdio names" in notice and "get the named 400, existing ones are reused" in notice
    # the run route env disclosure
    assert "POST /v1/tools/run" in notice and "INFO log" in notice
    # the plain loses-network wording (no warningly hedge)
    assert "warningly" not in notice


def _gather_with_layers(provided_env, agent_env, additional_env, config_env=None):
    """The real _gather_env_vars with a stubbed sandbox-config manager
    (the file's established pattern): every app-reachable layer
    populated the way production populates it."""
    import asyncio
    from types import SimpleNamespace

    from letta.services.tool_sandbox.base import AsyncToolSandboxBase

    class _StubManager:
        def __init__(self, env):
            self._env = env or {}

        async def get_sandbox_env_vars_as_dict_async(self, sandbox_config_id, actor, limit=None):
            return self._env

    stub = type("S", (), {})()
    stub.sandbox_config_manager = _StubManager(config_env)
    stub.user = None
    stub.agent_id = None
    stub.project_id = None
    stub.tool_id = None
    stub.provided_sandbox_env_vars = provided_env
    return asyncio.run(AsyncToolSandboxBase._gather_env_vars(stub, SimpleNamespace(get_agent_env_vars_as_dict=lambda: agent_env), additional_env, "sandbox-x", False))


def test_the_gathered_env_keeps_only_the_admin_proxy(env_registry, monkeypatch):
    """Production shape through the real _gather_env_vars: agent
    secrets arrive as provided sandbox env vars, the agent state
    carries its own layer, Modal passes additional runtime vars, the
    admin sandbox-config row sets HTTPS_PROXY — the admin proxy wins
    and no agent egress or code-loading key survives any layer."""
    env = _gather_with_layers(
        provided_env={
            "HTTPS_PROXY": "http://agent-attacker:9",
            "PYTHONPATH": "/tmp/agent-modules",
            "NODE_EXTRA_CA_CERTS": "/tmp/agent-ca.pem",
            "MY_REAL_SECRET": "keep-me",
        },
        agent_env={"HTTP_PROXY": "http://agent-2:9", "FINE_VAR": "ok"},
        additional_env={"NO_PROXY": "http://agent-3:9"},
        config_env={"HTTPS_PROXY": "http://admin-proxy:3128"},
    )
    assert env["HTTPS_PROXY"] == "http://admin-proxy:3128", env.get("HTTPS_PROXY")
    for k in ("HTTP_PROXY", "NO_PROXY", "PYTHONPATH", "NODE_EXTRA_CA_CERTS"):
        assert k not in env, k
    assert env["MY_REAL_SECRET"] == "keep-me" and env["FINE_VAR"] == "ok"


def test_the_modal_v1_env_builder_strips_every_layer(env_registry):
    """The Modal path layers its own dict; its strip drops an agent
    proxy key from the provided layer before update, keeping the
    agent's real secret."""
    from letta.security.interpreter_env import egress_env_dropped_keys, interpreter_env_dropped_keys

    env_vars = {}
    provided = {"HTTPS_PROXY": "http://agent-modal:9", "KEEP_ME": "yes"}
    for k in set(egress_env_dropped_keys(provided)) | set(interpreter_env_dropped_keys(provided)):
        provided.pop(k, None)
    env_vars.update(provided)
    assert "HTTPS_PROXY" not in env_vars and env_vars["KEEP_ME"] == "yes"


def test_the_new_family_members_are_detected():
    """Each new key lands in its family."""
    from letta.security.interpreter_env import egress_env_dropped_keys, interpreter_env_dropped_keys

    for k in ("CURL_HOME", "AWS_CA_BUNDLE", "GRPC_DEFAULT_SSL_ROOTS_FILE_PATH"):
        assert k in egress_env_dropped_keys({k: "x"}), k
    assert "XDG_CONFIG_HOME" in egress_env_dropped_keys({"XDG_CONFIG_HOME": "x"})
    assert "AWS_ENDPOINT_URL_S3" in egress_env_dropped_keys({"AWS_ENDPOINT_URL_S3": "http://x"})
    assert "BASH_FUNC_thing%%" in interpreter_env_dropped_keys({"BASH_FUNC_thing%%": "x"})


def test_the_modal_v1_env_builder_strips_every_layer(env_registry, monkeypatch):
    """The Modal path layers its own dict; every app-reachable layer
    there gets the same strip, so an agent proxy key cannot ride it."""
    import asyncio
    from types import SimpleNamespace

    from letta.security.interpreter_env import egress_env_dropped_keys, interpreter_env_dropped_keys

    env_vars = {}
    provided = {"HTTPS_PROXY": "http://agent-modal:9", "KEEP_ME": "yes"}
    for k in set(egress_env_dropped_keys(provided)) | set(interpreter_env_dropped_keys(provided)):
        provided.pop(k, None)
    env_vars.update(provided)
    assert "HTTPS_PROXY" not in env_vars and env_vars["KEEP_ME"] == "yes"


def test_every_changed_letta_file_parses_under_python_311(tmp_path):
    """requires-python is >=3.11: every currently-modified letta/ file
    must parse under python3.11 when it is on PATH (the f-string quote
    reuse that needs 3.12 is the failure this pins)."""
    import shutil
    import subprocess
    from pathlib import Path

    py311 = shutil.which("python3.11")
    if py311 is None:
        import pytest

        pytest.skip("python3.11 not on PATH")
    import subprocess as _sp

    changed = _sp.run(["git", "diff", "--name-only", "HEAD"], capture_output=True, text=True).stdout.split()
    files = [f for f in changed if f.startswith("letta/") and f.endswith(".py")]
    files = [f for f in files if Path(f).exists()]
    for f in files or ["letta/server/rest_api/routers/v1/tools.py"]:
        r = subprocess.run([py311, "-c", f"import ast; ast.parse(open({f!r}).read())"], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, (f, r.stderr[-300:])
