"""Package C2: every construction of the v2-family agents and
AgentLoop.load carries an explicit attribution."""

import ast
from pathlib import Path

_LETTA_DIR = Path(__file__).resolve().parents[2] / "letta"

_AGENT_CLASSES = {"LettaAgentV2", "LettaAgentV3", "SleeptimeMultiAgentV3", "SleeptimeMultiAgentV4"}


def _flagged_calls():
    """(file, lineno, name) for every constructor/loader call in letta/
    that must carry attribution=."""
    for path in sorted(_LETTA_DIR.rglob("*.py")):
        if "__pycache__" in str(path):
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = None
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
            is_agent_load = (
                name == "load"
                and isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "AgentLoop"
            )
            if name in _AGENT_CLASSES or is_agent_load:
                yield str(path.relative_to(_LETTA_DIR)), node.lineno, name, node


def test_every_agent_construction_carries_attribution():
    missing = []
    for file, lineno, name, node in _flagged_calls():
        keywords = {kw.arg for kw in node.keywords}
        if "attribution" not in keywords:
            missing.append(f"{file}:{lineno} {name}(...)")
    assert missing == [], (
        "these constructions lack attribution= — the loader raises at "
        "runtime, so the work fails after side effects have landed: "
        + ", ".join(missing)
    )


def test_the_fixed_sites_are_among_the_flagged():
    """The two regressions from the review round (the cancel checkpoint
    and the capture path) must be present and carry the keyword."""
    found = {}
    for file, lineno, name, node in _flagged_calls():
        if name == "load":
            found.setdefault(f"{file}:load", []).append(lineno)
        if name == "SleeptimeMultiAgentV4":
            found.setdefault(f"{file}:SleeptimeMultiAgentV4", []).append(lineno)
    assert any("run_manager.py" in k for k in found), found
    assert any(k.endswith("routers/v1/agents.py:load") for k in found), found
    assert any(k.endswith("routers/v1/agents.py:SleeptimeMultiAgentV4") for k in found), found
    # and both carry attribution
    for file, lineno, name, node in _flagged_calls():
        keywords = {kw.arg for kw in node.keywords}
        if name in ("load", "SleeptimeMultiAgentV4") and (
            file.startswith("services/run_manager.py") or file.startswith("rest_api/routers/v1/agents.py")
        ):
            assert "attribution" in keywords, f"{file}:{lineno} {name}"
