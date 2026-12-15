"""Every async helper the rig exercises is awaited.

R2A-7: the V1 agent (used by group and sleeptime agents) called the async `agent_security.check_policy`
without `await`. The result was a coroutine, so every V1 tool call failed on `.allowed`.

R2S-8: with MCP_READ_FROM_CONFIG=true the add route wrote the config file before checking
MCP_DISABLE_STDIO, so a stdio server could be added with stdio disabled. And the config-file path called the
async `get_mcp_servers()` without `await`, in `add_mcp_server_to_config` and `init_mcp_clients`. The stdio
check now comes first in the route, and the server method and init loop check it too.
"""

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEC = ROOT / "letta/security/agent_security.py"
SERVER = ROOT / "letta/server/server.py"
TOOLS = ROOT / "letta/server/rest_api/routers/v1/tools.py"


def _parents(tree):
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def test_every_agent_security_coroutine_is_awaited():
    async_names = {n.name for n in ast.parse(SEC.read_text()).body if isinstance(n, ast.AsyncFunctionDef)}
    assert "check_policy" in async_names
    missing = []
    for path in sorted((ROOT / "letta").rglob("*.py")):
        tree = ast.parse(path.read_text())
        parents = _parents(tree)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "_sec"
                and node.func.attr in async_names
                and not isinstance(parents.get(node), ast.Await)
            ):
                missing.append(f"{path.relative_to(ROOT)}:{node.lineno} _sec.{node.func.attr}")
    assert not missing, missing


def test_every_syncserver_coroutine_called_on_self_is_awaited():
    tree = ast.parse(SERVER.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SyncServer")
    async_names = {n.name for n in cls.body if isinstance(n, ast.AsyncFunctionDef)}
    assert "get_mcp_servers" in async_names
    parents = _parents(tree)
    missing = [
        f"server.py:{node.lineno} self.{node.func.attr}"
        for node in ast.walk(cls)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
        and node.func.attr in async_names
        and not isinstance(parents.get(node), ast.Await)
    ]
    assert not missing, missing


def _function_source(path, name):
    tree = ast.parse(path.read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    return ast.get_source_segment(path.read_text(), node)


def test_add_route_checks_stdio_before_the_config_file_branch():
    src = _function_source(TOOLS, "add_mcp_server_to_config")
    check = src.index("isinstance(request, StdioServerConfig) and tool_settings.mcp_disable_stdio")
    branch = src.index("if tool_settings.mcp_read_from_config:")
    assert check < branch, "the stdio check must run before the config-file branch"


def test_server_config_file_paths_check_stdio():
    add = _function_source(SERVER, "add_mcp_server_to_config")
    assert "server_config.type == MCPServerType.STDIO and tool_settings.mcp_disable_stdio" in add
    assert add.index("mcp_disable_stdio") < add.index("await self.get_mcp_servers()")
    init = _function_source(SERVER, "init_mcp_clients")
    assert "server_config.type == MCPServerType.STDIO and tool_settings.mcp_disable_stdio" in init
