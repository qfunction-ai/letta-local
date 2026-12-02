"""v0.16.42 P0-7, part 1: the undefined names on live paths (reviewer-authored).

`ruff check --select F821 letta` (with the repository's config) reported six undefined names. Four were on
live paths and raised NameError when reached:
- letta_agent_v3.py, the circuit-breaker compaction: `use_summary_role` (now include_compaction_messages,
  as the two other compact() calls in _step pass);
- letta_agent_v3.py, the max_tools trim: `logger` (the module has none; now self.logger);
- agents.py, the background-run failure callback: `agent_loop` (none exists there, so the run was never
  marked failed; the background function merges its own flags);
- runs.py, run metrics: `NoResultFound` was never imported, so a missing run raised NameError, not a 404.
Two were ORM relationship annotations (`ToolCallPolicyModel`, `ToolCall`), now imported under TYPE_CHECKING.
These tests read the source with ast; they don't need ruff.
"""

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _src(rel):
    return (ROOT / rel).read_text()


def _function(rel, name):
    text = _src(rel)
    node = next(n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    return node, ast.get_source_segment(text, node)


def _loaded_names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _bound_names(node):
    bound = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            bound |= {(a.asname or a.name).split(".")[0] for a in n.names}
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
    return bound


def _top_level(stmts):
    names = set()
    for st in stmts:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(st.name)
        elif isinstance(st, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in st.names}
        elif isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = st.targets if isinstance(st, ast.Assign) else [st.target]
            names |= {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        elif isinstance(st, ast.If):
            names |= _top_level(st.body) | _top_level(st.orelse)
        elif isinstance(st, ast.Try):
            names |= _top_level(st.body) | _top_level(st.orelse) | _top_level(st.finalbody)
            for h in st.handlers:
                names |= _top_level(h.body)
    return names


def _module_names(rel):
    """Names bound at module level (including under `if TYPE_CHECKING:` and try/except), not inside functions."""
    return _top_level(ast.parse(_src(rel)).body)


def test_v3_step_names_are_defined():
    node, _ = _function("letta/agents/letta_agent_v3.py", "_step")
    assert "use_summary_role" not in _loaded_names(node) - _bound_names(node)


def test_v3_has_no_bare_logger():
    tree = ast.parse(_src("letta/agents/letta_agent_v3.py"))
    module_level = _module_names("letta/agents/letta_agent_v3.py")
    bare = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "logger" and isinstance(n.ctx, ast.Load)]
    assert "logger" in module_level or not bare, f"bare `logger` at lines {bare}"


def test_background_failure_callback_has_no_free_agent_loop():
    node, _ = _function("letta/server/rest_api/routers/v1/agents.py", "send_message_async")
    free = _loaded_names(node) - _bound_names(node) - _module_names("letta/server/rest_api/routers/v1/agents.py")
    assert "agent_loop" not in free


def test_runs_router_imports_no_result_found():
    assert "NoResultFound" in _module_names("letta/server/rest_api/routers/v1/runs.py")


def test_orm_relationship_annotations_are_imported():
    assert "ToolCallPolicyModel" in _module_names("letta/orm/agent.py")
    assert "ToolCall" in _module_names("letta/orm/step.py")
