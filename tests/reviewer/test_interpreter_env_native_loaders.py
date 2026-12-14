"""The new env families: native-code loaders, shell start files and
the resolver tunables join the interpreter-influence rule. Each new
key is refused at the write routes (400) and stripped at spawn; the
server's own RES_OPTIONS=use-vc — set AFTER the strip — still reaches
the tool; a planted OPENSSL_CONF (the first TLS use loads a native
module under the sandboxed interpreter) never reaches the tool
environment."""

import asyncio

import pytest

from letta.security.interpreter_env import (
    INTERPRETER_ENV_PATTERNS,
    interpreter_env_dropped_keys,
    is_interpreter_env_key,
    refuse_interpreter_env_key,
)

# every key the security review added to the rule
_NEW_ENV_KEYS = (
    "OPENSSL_CONF",
    "OPENSSL_ENGINES",
    "openssl_conf",
    "GCONV_PATH",
    "GLIBC_TUNABLES",
    "LOCPATH",
    "NLSPATH",
    "SSLKEYLOGFILE",
    "HOSTALIASES",
    "LOCALDOMAIN",
    "RES_OPTIONS",
    "NODE_EXTRA_CA_CERTS",
    "NODE_TLS_REJECT_UNAUTHORIZED",
    "BASH_ENV",
    "ENV",
    "SHELLOPTS",
    "BASHOPTS",
)


def test_every_native_loader_family_is_detected():
    for key in _NEW_ENV_KEYS:
        assert is_interpreter_env_key(key), key
    # the server's own spawn-time value is a VALUE, not a key: the rule
    # refuses the key name from writes, the server sets use-vc itself
    assert "RES_OPTIONS" in INTERPRETER_ENV_PATTERNS
    assert not is_interpreter_env_key("MY_PROXYLESS_VALUE")
    assert not is_interpreter_env_key("LETTA_AGENT_ID")


def test_every_native_loader_family_is_refused_at_the_write_route():
    for key in _NEW_ENV_KEYS:
        with pytest.raises(Exception) as excinfo:
            refuse_interpreter_env_key(key)
        assert key.lower() in str(excinfo.value).lower(), key


def test_every_native_loader_family_is_stripped_at_spawn():
    env = {key: "/planted" for key in _NEW_ENV_KEYS}
    env["PATH"] = "/usr/bin"
    dropped = interpreter_env_dropped_keys(env)
    assert "PATH" not in dropped
    for key in _NEW_ENV_KEYS:
        assert key in dropped, key


def test_the_server_res_options_reaches_the_tool_after_the_strip():
    """The planted RES_OPTIONS is stripped; the server's own use-vc is
    set after the strip and survives into the tool environment."""
    from letta.services.tool_sandbox.base import AsyncToolSandboxBase

    async def run():
        stub = type("S", (), {})()
        stub.sandbox_config_manager = _StubManager()
        stub.user = None
        stub.agent_id = None
        stub.project_id = None
        stub.tool_id = None
        stub.provided_sandbox_env_vars = {"RES_OPTIONS": "planted-by-agent", "OPENSSL_CONF": "/planted/openssl.cnf"}
        return await AsyncToolSandboxBase._gather_env_vars(stub, None, None, "sandbox-x", True)

    env = asyncio.run(run())
    assert env.get("RES_OPTIONS") == "use-vc", env.get("RES_OPTIONS")
    assert "OPENSSL_CONF" not in env, "a planted OPENSSL_CONF reached the tool environment"


class _StubManager:
    async def get_sandbox_env_vars_as_dict_async(self, sandbox_config_id, actor, limit=None):
        # a row stored before the rule can still carry a refused key:
        # the spawn strip is what removes it
        return {"OPENSSL_CONF": "/legacy-planted/openssl.cnf", "HOME": "/home/tool"}
