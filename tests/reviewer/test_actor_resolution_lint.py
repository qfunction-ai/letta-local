"""v0.16.44  (plan v4's identity-notes closeout): an AST lint over
the v1 routers — actor resolution must go through the resolved
`headers.actor` / `headers.actor_id` from `get_headers`, never a user id
read from a request body or a bare header parameter."""

import ast
from pathlib import Path

ROUTERS = Path("letta/server/rest_api/routers/v1")

GET_ACTOR_NAMES = {"get_actor_by_id_async", "get_actor_or_default_async", "get_actor_by_external_identity_async"}


def _router_files():
    return sorted(ROUTERS.glob("*.py"))


def _calls(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, "attr", None) or getattr(func, "id", None)
            yield name, node


def test_routers_resolve_actors_through_headers_only():
    """Every `get_actor_*` call in a router must take the actor from
    `headers.actor_id` / `headers.actor` — anything else (a body field,
    a bare Header parameter) is a trust-boundary violation. The admin
    user-management router is exempt: its calls act on the id the admin
    names in the route, not on the caller's identity."""
    offenders = []
    for path in _router_files():
        if path.name == "users.py":
            continue
        tree = ast.parse(path.read_text())
        for name, node in _calls(tree):
            if name not in GET_ACTOR_NAMES:
                continue
            srcs = [ast.unparse(kw.value) for kw in node.keywords if kw.arg == "actor_id"]
            srcs += [ast.unparse(a) for a in node.args]
            if any("headers.actor_id" in s or "headers.actor" in s for s in srcs):
                continue
            offenders.append(f"{path.name}:{node.lineno} {name}")
    assert offenders == [], f"actor resolution outside headers: {offenders}"


def test_chat_completions_does_not_resolve_a_user_from_the_body():
    """chat completions carries OpenAI's optional `user` field for
    schema compatibility, but it must never feed actor resolution: the
    handler's actor comes from `headers.actor` only."""
    source = (ROUTERS / "chat_completions.py").read_text()
    tree = ast.parse(source)
    for name, node in _calls(tree):
        if name in GET_ACTOR_NAMES:
            for kw in node.keywords:
                src = ast.unparse(kw.value)
                assert "request.user" not in src, f"body user id used for actor resolution at line {node.lineno}"
    # and the handler's actor assignment is the headers actor
    assert "actor = headers.actor" in source


def test_the_user_id_header_is_not_a_router_parameter_for_apps_scope():
    """No v1 router may declare its own `user_id` Header parameter —
    the actor arrives through get_headers' resolution, never past it."""
    offenders = []
    for path in _router_files():
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg in node.args.args:
                    if arg.arg == "user_id":
                        for ann in [arg.annotation]:
                            src = ast.unparse(ann) if ann else ""
                            if "Header" in src:
                                offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == [], f"routers declaring a user_id Header parameter: {offenders}"
