"""Letta runs no fastmcp server and uses only its client: the Client
class with the SSE and streamable-HTTP transports and client-side OAuth.
Since 3.3 the install is `fastmcp-slim[client]` — the same `fastmcp`
import namespace with the server framework (where both 2.14.7 advisories
lived) not installed at all: the client-only claim no longer rests on
usage notes in a suppression file but on the installed distribution.
This guard still allowlists every fastmcp import statement under
letta/ — each must be exactly one of the three client forms the
codebase uses today. Anything else fails, including a bare
`import fastmcp`, any `fastmcp.<attr>` chain on a name bound from a
fastmcp import, and any string constant starting `fastmcp` (dynamic
imports). A file the scanner cannot parse is itself a finding."""

import ast
from pathlib import Path

import pytest
import yaml

REPO_LETTA_DIR = Path(__file__).resolve().parents[2] / "letta"

# the exact fastmcp import statements the codebase is allowed to carry:
# (module, imported names)
ALLOWED_IMPORTS = {
    ("fastmcp", frozenset({"Client"})),
    ("fastmcp.client.transports", frozenset({"SSETransport", "StreamableHttpTransport"})),
    ("fastmcp.client.auth.oauth", frozenset({"OAuth"})),
}


def scan_fastmcp_usage(root: Path):
    """Return (findings, allowed_sites) for the fastmcp usage under
    root: (file, reason) findings for every banned usage, and the
    (module, names) of every allowlisted import statement actually
    matched — so the real guard can prove it saw the client usage
    instead of passing vacuously on a wrong or empty tree."""
    findings = []
    allowed_sites = []
    for file_path in sorted(root.rglob("*.py")):
        try:
            tree = ast.parse(file_path.read_text())
        except SyntaxError as e:
            findings.append((str(file_path), f"SyntaxError: {e}"))
            continue
        bound = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "fastmcp" or alias.name.startswith("fastmcp."):
                        findings.append((str(file_path), f"plain import of {alias.name} is not allowlisted"))
                if any(a.name == "fastmcp" for a in node.names):
                    bound.add("fastmcp")
            elif isinstance(node, ast.ImportFrom) and node.module and (node.module == "fastmcp" or node.module.startswith("fastmcp.")):
                names = frozenset(a.name for a in node.names if a.name != "*")
                if (node.module, names) in ALLOWED_IMPORTS:
                    allowed_sites.append((node.module, names))
                else:
                    findings.append((str(file_path), f"import {node.module} {sorted(names)} is not allowlisted"))
                if node.module == "fastmcp":
                    for alias in node.names:
                        if alias.name != "*" and (node.module, frozenset({alias.name})) not in ALLOWED_IMPORTS:
                            bound.add(alias.asname or alias.name)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("fastmcp"):
                findings.append((str(file_path), f"string constant starting 'fastmcp' (dynamic import bait): {node.value[:60]!r}"))
        # any fastmcp.server attribute chain on a name bound from a
        # fastmcp import (e.g. `import fastmcp` + fastmcp.server.x)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                parts = []
                cur = node
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name) and cur.id in bound:
                    chain = ".".join(reversed([cur.id] + parts))
                    if ".server" in f".{chain}":
                        findings.append((str(file_path), f"attribute chain into fastmcp's server side: {chain}"))
    return findings, allowed_sites


def scan_for_server_side_imports(root: Path):
    """The findings half of scan_fastmcp_usage."""
    return scan_fastmcp_usage(root)[0]


def test_planted_server_side_imports_are_caught(tmp_path):
    """The guard's RED: a test copy carrying the reviewer's three banned
    forms — a top-level re-export import, a bare package import plus a
    server attribute chain, and a dynamic import string — is flagged on
    every count, while the client forms stay allowed."""
    (tmp_path / "reexport.py").write_text("from fastmcp import FastMCP\n")
    (tmp_path / "bare_import.py").write_text("import fastmcp\nx = fastmcp.server.openapi\n")
    (tmp_path / "dynamic.py").write_text("import importlib\nm = importlib.import_module('fastmcp.server.openapi')\n")
    (tmp_path / "client_ok.py").write_text(
        "from fastmcp import Client\nfrom fastmcp.client.transports import SSETransport, StreamableHttpTransport\nfrom fastmcp.client.auth.oauth import OAuth\n"
    )
    findings = scan_for_server_side_imports(tmp_path)
    flagged_files = {Path(f).name for f, _ in findings}
    assert flagged_files == {"reexport.py", "bare_import.py", "dynamic.py"}, findings
    assert not any("client_ok" in f for f, _ in findings), "client-side imports stay allowed"


def test_a_syntax_error_is_a_finding(tmp_path):
    """A file the scanner cannot parse must fail the guard, not skip."""
    (tmp_path / "broken.py").write_text("def f(:\n    pass\n")
    findings = scan_for_server_side_imports(tmp_path)
    assert any("SyntaxError" in reason for _, reason in findings), findings


def assert_only_client_forms(root: Path):
    """The guard's assertion, as the real test runs it. Returns the
    allowlisted sites the scan matched."""
    findings, allowed_sites = scan_fastmcp_usage(root)
    assert findings == [], f"letta must use only the allowlisted fastmcp client forms: {findings}"
    return allowed_sites


def test_letta_imports_only_the_fastmcp_client():
    """The real guard, non-vacuous: every fastmcp import statement under
    letta/ is exactly one of the three client forms, and each of the
    three forms is actually seen — a wrong root or a moved tree cannot
    pass on zero files."""
    allowed_sites = assert_only_client_forms(REPO_LETTA_DIR)
    seen = {}
    for module, names in allowed_sites:
        seen[(module, tuple(sorted(names)))] = seen.get((module, tuple(sorted(names))), 0) + 1
    for expected in ALLOWED_IMPORTS:
        assert (expected[0], tuple(sorted(expected[1]))) in seen, (
            f"the scan never saw the allowlisted form {expected[0]} {sorted(expected[1])} — the guard ran on the wrong tree"
        )


def test_the_guard_fails_on_a_planted_letta_copy(tmp_path):
    """The RED, end to end: a scratch copy of the real letta/ tree with
    one planted server-side import raises the guard's AssertionError;
    the same copy before the plant passes."""
    import shutil

    shutil.copytree(REPO_LETTA_DIR, tmp_path / "letta")
    assert_only_client_forms(tmp_path / "letta")  # the copy starts clean
    planted = tmp_path / "letta" / "services" / "mcp" / "fastmcp_client.py"
    with planted.open("a") as f:
        f.write("\nimport fastmcp.server.auth\n")
    with pytest.raises(AssertionError) as excinfo:
        assert_only_client_forms(tmp_path / "letta")
    assert "fastmcp.server.auth" in str(excinfo.value)


def test_the_trivyignore_ships_no_fastmcp_suppressions():
    """The two fastmcp 2.14.7 suppressions are GONE: 3.x ships via
    fastmcp-slim[client] (>=3.4.10 is past GHSA-7xgj-8392-5q4r; the
    GHSA-vqqp-x5qm-5qp4 client-credentials advisory affects only
    4.0.0-4.1.1, and the server framework the CVEs lived in is not
    installed at all). The shipped ignore file carries no fastmcp
    entries and no stale 2.14.7 dist-info paths."""
    data = yaml.safe_load((REPO_LETTA_DIR.parent / ".trivyignore.yaml").read_text())
    # the vulnerabilities section ships absent once the fastmcp pair is gone
    assert data.get("vulnerabilities") in (None, []), (
        f"the vulnerabilities section must ship empty or absent; got {data.get('vulnerabilities')}"
    )
    fastmcp_entries = [
        v
        for v in (data.get("vulnerabilities") or [])
        if "fastmcp" in " ".join(v.get("paths", [])).lower() or "fastmcp" in str(v.get("id", "")).lower()
    ]
    assert fastmcp_entries == [], (
        "no fastmcp suppression belongs in the file — the slim[client] install clears both 2.14.7 advisories; "
        f"found {fastmcp_entries}"
    )
    stale_paths = [
        v for v in (data.get("vulnerabilities") or []) if "fastmcp-2.14.7.dist-info" in " ".join(v.get("paths", []))
    ]
    assert stale_paths == [], "the 2.14.7 dist-info path must not survive anywhere in the ignore file"
