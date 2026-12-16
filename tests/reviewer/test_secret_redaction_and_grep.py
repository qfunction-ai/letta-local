"""Secret redaction in responses and the secret scan gate.

1. OTel redaction (adversarial M-5 = security M-1). R2S-4 redacted by name only, so environment-variable values
   (`{"key": ..., "value": ...}`), a stdio MCP server's `env` and `args`, camelCase names (`accessToken`) and
   OAuth codes reached the trace store, and the request-body dependency recorded every top-level body value.
   Now a `value` next to a `key` is redacted (models by declared fields, dicts by keys), `env` is a secret name,
   `args` next to `command` is redacted, names are matched in camelCase too, and the request body is recorded
   as its key names only.
2. grep_files (adversarial M-8 = security M-3). The loops yielded to the event loop every 500 lines, so a
   pattern that took just under the 1 s per-search cap on each line held the loop for the whole 30 s budget.
   They now yield on time (Deadline.pace), the include filters too, and the per-search cap is 0.2 s.
"""

import ast
import asyncio
import importlib.util
import pathlib
import time
from typing import List, Optional

import pytest
from pydantic import BaseModel

ROOT = pathlib.Path(__file__).resolve().parents[2]
CANARY = "canary-f4-value"


# --- 1. redaction ---


@pytest.mark.parametrize(
    "name", ["accessToken", "clientSecret", "apiToken", "apiKey", "openaiApiKey", "code_verifier", "authorization_code", "env"]
)
def test_more_secret_names(name):
    from letta.otel.redact import is_secret_name

    assert is_secret_name(name)


@pytest.mark.parametrize("name", ["maxTokens", "tokenCount", "value", "args", "key", "command", "environment"])
def test_names_that_stay_visible(name):
    from letta.otel.redact import is_secret_name

    assert not is_secret_name(name)


def test_env_var_models_have_their_value_redacted():
    from letta.otel.redact import REDACTED, redact
    from letta.schemas.environment_variables import (
        AgentEnvironmentVariableUpdate,
        SandboxEnvironmentVariableCreate,
        SandboxEnvironmentVariableUpdate,
    )

    for model in (
        SandboxEnvironmentVariableCreate(key="K", value=CANARY),
        SandboxEnvironmentVariableUpdate(value=CANARY),
        AgentEnvironmentVariableUpdate(key="K", value=CANARY),
    ):
        out = redact(model)
        assert CANARY not in repr(out), type(model).__name__
        assert out["value"] == REDACTED


def test_key_value_dicts_have_their_value_redacted():
    from letta.otel.redact import REDACTED, redact

    out = redact({"vars": [{"key": "K", "value": CANARY}, {"key": "L", "value": CANARY}], "value": 7})
    assert CANARY not in repr(out)
    assert out["vars"][0] == {"key": "K", "value": REDACTED}
    assert out["value"] == 7, "a value with no key beside it is kept"


class _Stdio(BaseModel):
    server_name: str
    command: str
    args: List[str]
    env: Optional[dict] = None


def test_stdio_server_args_and_env_are_redacted():
    from letta.otel.redact import REDACTED, redact

    out = redact(_Stdio(server_name="s", command="npx", args=["--api-key=" + CANARY], env={"DATABASE_URL": CANARY}))
    assert CANARY not in repr(out)
    assert out["command"] == "npx" and out["args"] == REDACTED and out["env"] == REDACTED
    out = redact({"command": "npx", "args": ["--token", CANARY]})
    assert CANARY not in repr(out) and out["command"] == "npx"


def test_the_real_stdio_config_is_redacted():
    from letta.functions.mcp_client.types import StdioServerConfig
    from letta.otel.redact import redact

    cfg = StdioServerConfig(server_name="s", command="npx", args=["--api-key=" + CANARY], env={"DATABASE_URL": CANARY})
    assert CANARY not in repr(redact(cfg))


class _Span:
    def __init__(self):
        self.attributes = {}

    def set_attribute(self, key, value):
        self.attributes[key] = value

    def set_attributes(self, attributes):
        self.attributes.update(attributes)

    def update_name(self, name):
        pass

    def add_event(self, *a, **k):
        pass

    def set_status(self, *a, **k):
        pass

    def record_exception(self, *a, **k):
        pass


class _Tracer:
    def start_as_current_span(self, name):
        import contextlib

        return contextlib.nullcontext()


class _MockApp:
    pass


class _Request:
    method = "POST"
    url = "http://localhost:8283/v1/sandbox-config/environment-variable"
    path_params = {}
    # the tracing dependency resolves the template through the app's
    # identity map (an unknown route skips recording) — give the mock an
    # app whose map contains this route
    scope = {"app": None, "route": None}
    headers = {"content-type": "application/json"}

    async def json(self):
        return {"key": "OPENAI_API_KEY", "value": CANARY, "description": "d"}


import letta.server.rest_api.route_scopes as _rs

_Request.__scope_route = type("_R", (), {"path": "/v1/sandbox-config/environment-variable"})()
_Request.__scope_app = _MockApp()
_Request.scope = {
    "route": _Request.__scope_route,
    "app": _Request.__scope_app,
}
_rs._ROUTE_IDENTITY_MAPS[_Request.__scope_app] = {
    id(_Request.__scope_route): [(_Request.__scope_route, "/v1/sandbox-config/environment-variable")]
}


def test_the_request_body_is_recorded_as_key_names_only(monkeypatch):
    import letta.otel.tracing as tracing

    span = _Span()
    monkeypatch.setattr(tracing, "_is_tracing_initialized", True)
    monkeypatch.setattr(tracing, "tracer", _Tracer())
    monkeypatch.setattr(tracing.trace, "get_current_span", lambda: span)
    asyncio.run(tracing._update_trace_attributes(_Request()))
    assert CANARY not in repr(span.attributes)
    assert "OPENAI_API_KEY" not in repr(span.attributes)
    assert span.attributes.get("http.request.body.keys") == "description,key,value"
    assert not [k for k in span.attributes if k.startswith("http.request.body.") and k != "http.request.body.keys"]


def test_a_traced_env_var_create_keeps_the_value_out(monkeypatch):
    import contextlib

    import letta.otel.tracing as tracing
    from letta.schemas.environment_variables import SandboxEnvironmentVariableCreate

    span = _Span()

    class _T:
        @contextlib.contextmanager
        def start_as_current_span(self, name):
            yield span

    monkeypatch.setattr(tracing, "_is_tracing_initialized", True)
    monkeypatch.setattr(tracing, "tracer", _T())

    @tracing.trace_method
    def create_sandbox_env_var(self_, env_var_create, sandbox_config_id):
        return "ok"

    assert create_sandbox_env_var(object(), SandboxEnvironmentVariableCreate(key="K", value=CANARY), "sbx-1") == "ok"
    assert CANARY not in repr(span.attributes)


# --- 2. grep_files yields on time ---


def _guard():
    spec = importlib.util.spec_from_file_location("regex_guard_f4", ROOT / "letta/services/tool_executor/regex_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Slow:
    """A compiled pattern that takes `seconds` per search without yielding (as a backtracking regex does)."""

    def __init__(self, seconds):
        self.seconds = seconds

    def search(self, text, timeout=None):
        time.sleep(min(self.seconds, timeout))
        return None


def test_the_per_search_cap_is_small():
    assert _guard().CALL_TIMEOUT_SECONDS <= 0.25


def test_pace_lets_the_event_loop_run_between_slow_searches():
    g = _guard()

    async def main():
        gaps = []

        async def heartbeat():
            last = time.monotonic()
            while True:
                await asyncio.sleep(0.005)
                now = time.monotonic()
                gaps.append(now - last)
                last = now

        hb = asyncio.create_task(heartbeat())
        await asyncio.sleep(0.02)
        deadline = g.Deadline(30)
        slow = _Slow(0.03)
        for _ in range(20):  # 0.6 s of searching; a 500-line yield would hold the loop for all of it
            await deadline.pace()
            deadline.search(slow, "x")
        hb.cancel()
        return max(gaps)

    assert asyncio.run(main()) < 0.2


def _method(name):
    tree = ast.parse((ROOT / "letta/services/tool_executor/files_tool_executor.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(name)


def _loops_with_search(fn):
    """(for-loop or comprehension, whether its body awaits deadline.pace()) for each loop that searches."""
    out = []
    for node in ast.walk(fn):
        if isinstance(node, (ast.For, ast.AsyncFor, ast.ListComp)):
            src = ast.unparse(node)
            if "deadline.search(" in src:
                out.append((type(node).__name__, src.splitlines()[0], "await deadline.pace()" in src))
    return out


@pytest.mark.parametrize("name", ["grep_files", "_grep_files_filesystem"])
def test_every_searching_loop_paces(name):
    loops = _loops_with_search(_method(name))
    assert loops, name
    assert not [l for l in loops if l[0] == "ListComp"], f"{name}: a comprehension can't yield: {loops}"
    assert all(paced for _, _, paced in loops), (name, loops)
    assert "% 500" not in ast.unparse(_method(name)), name
