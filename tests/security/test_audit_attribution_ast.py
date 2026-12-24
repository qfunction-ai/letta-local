"""The audit-attribution AST gate: every audit write names who
caused it, carried explicitly.

Fails if any call to an `audit_helpers.log_*` wrapper, `audit.audit_log`,
or `AuditLogger.log` (including its `audit_log` alias) anywhere in
`letta/` omits the REQUIRED keyword-only `attribution` (the direct
`.log` sites name `principal_scope` explicitly instead — the direct
form; both are accepted, an omitted attribution is not). Sites with no
API cause pass `Attribution.NO_API_PRINCIPAL` explicitly.
"""

import ast
import importlib
import os

import pytest

_HELPER_CALL_NAMES = set()
_HELPER_MODULE = "letta.security.audit_helpers"

# where NO_API_PRINCIPAL may appear as a VALUE: the definition, the
# resume derivation, get_headers' no-principal branch, and the no-API
# causes (the CLI, startup). Anywhere else it could silently mask a
# dropped attribution.
_NO_API_PRINCIPAL_ALLOWED_FILES = {
    "letta/security/audit.py",
    "letta/security/principal_resume.py",
    "letta/server/rest_api/dependencies.py",
    "letta/cli/deployment_cli.py",
    "letta/cli/secrets_cli.py",
    "letta/server/startup.py",
    # the hidden-unicode audit channel: a seam without a threaded
    # attribution (background ingest) writes its event under
    # NO_API_PRINCIPAL instead of skipping the write
    "letta/security/hidden_unicode.py",
}


def _collect_helper_names():
    module = importlib.import_module(_HELPER_MODULE)
    for name, obj in vars(module).items():
        if name.startswith("log_") and callable(obj):
            _HELPER_CALL_NAMES.add(name)


_collect_helper_names()


def _iter_letta_files():
    root = os.path.join(os.path.dirname(__file__), "..", "..", "letta")
    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in filenames:
            if filename.endswith(".py"):
                yield os.path.join(dirpath, filename)


def _calls(tree):
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = None
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
        if name is not None:
            yield node, name


@pytest.mark.parametrize("path", sorted(str(p) for p in _iter_letta_files()))
def test_every_audit_write_carries_attribution(path):
    """Every audit write in letta/ names the cause explicitly, and
    NO_API_PRINCIPAL appears only in the approved files."""
    rel = os.path.relpath(path, os.path.join(os.path.dirname(__file__), "..", "..")).replace(os.sep, "/")
    with open(path, "r", encoding="utf-8") as f:
        source = f.read()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        pytest.fail(f"unparsable file in the audit-attribution walk: {path}")

    for node, name in _calls(tree):
        if name == "NO_API_PRINCIPAL" and rel not in _NO_API_PRINCIPAL_ALLOWED_FILES:
            pytest.fail(
                f"{path}:{node.lineno}: NO_API_PRINCIPAL outside the approved "
                "files — a request-path audit write must carry the real attribution"
            )
        is_helper = name in _HELPER_CALL_NAMES
        is_audit_log = name == "audit_log"
        is_direct_log = name == "log"
        if not (is_helper or is_audit_log or is_direct_log):
            continue
        keywords = {kw.arg for kw in node.keywords}
        if "attribution" in keywords:
            continue
        if is_direct_log and "principal_scope" in keywords:
            # AuditLogger.log's direct form: the principal fields are
            # named explicitly at the call
            continue
        pytest.fail(
            f"{path}:{node.lineno}: a call to {name}() omits the required "
            "attribution (or, for AuditLogger.log, explicit principal_scope)"
        )
