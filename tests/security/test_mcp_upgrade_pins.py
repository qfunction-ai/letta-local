"""The MCP SDK upgrade: mcp out of the redirect advisory's range, and no major jump
.

mcp 1.8.0 through 1.29.1 follow HTTP redirects to any host in their HTTP/SSE clients and OAuth providers; 1.30.0
is the fixed 1.x release. Our own guard (R2S-6, letta/services/mcp/http_guard.py) already turns redirects off and
checks every request URL; this moves the dependency out of the range too. The pins were open-ended
(`mcp[cli]>=1.9.4`, `fastmcp>=2.12.5`), and mcp 2.x and fastmcp 3.x/4.x now exist with breaking changes, so
any fresh lock could have jumped a major version. Both are now bounded to the line the code is written for.
mcp 1.30.0 required uvicorn>=0.31.1 (the server and desktop extras sat on uvicorn==0.31.1 since 2026-12-01). fastmcp
2.14 — the release fixing the 2026 MCP advisories — needs uvicorn>=0.35, so the extras now carry uvicorn>=0.35 and the
lock resolves 0.56.0 (2026-12-08). These tests read pyproject.toml and uv.lock; they import nothing.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _deps():
    text = (ROOT / "pyproject.toml").read_text()
    block = text[text.index("dependencies = ["):]
    block = block[: block.index("\n]")]
    return re.findall(r'^\s*"([^"]+)"', block, re.M)


def _locked(name):
    lock = (ROOT / "uv.lock").read_text()
    m = re.search(rf'^\[\[package\]\]\nname = "{re.escape(name)}"\nversion = "([^"]+)"', lock, re.M)
    assert m, f"{name} not in uv.lock"
    return tuple(int(p) for p in re.findall(r"\d+", m.group(1))[:3])


def test_pyproject_bounds_mcp_to_the_fixed_1x_line():
    assert "mcp[cli]>=1.30.0,<2" in _deps()


def test_pyproject_bounds_fastmcp_below_3():
    pins = [d for d in _deps() if d.startswith("fastmcp")]
    assert len(pins) == 1 and pins[0].startswith("fastmcp>=") and pins[0].endswith(",<3"), pins


def test_locked_mcp_is_out_of_the_advisory_range():
    v = _locked("mcp")
    assert (1, 30, 0) <= v < (2, 0, 0), v


def test_locked_fastmcp_stays_on_2x():
    v = _locked("fastmcp")
    assert (2, 12, 5) <= v < (3, 0, 0), v


def _extra(name):
    text = (ROOT / "pyproject.toml").read_text()
    block = text[text.index(f"\n{name} = ["):]
    block = block[: block.index("\n]")]
    return re.findall(r'^\s*"([^"]+)"', block, re.M)


def test_server_and_desktop_floor_uvicorn_at_0_35():
    for extra in ("server", "desktop"):
        pins = [d for d in _extra(extra) if d.startswith("uvicorn")]
        assert pins == ["uvicorn>=0.35"], (extra, pins)


def test_locked_uvicorn_is_at_least_0_35():
    major, minor, _patch = _locked("uvicorn")
    assert (major, minor) >= (0, 35), "fastmcp 2.14 needs uvicorn>=0.35"


def test_the_redirect_guard_is_still_wired():
    # the dependency fix does not replace our own guard (R2S-6)
    guard = (ROOT / "letta/services/mcp/http_guard.py").read_text()
    assert "client.follow_redirects = False" in guard and "validate_mcp_server_url" in guard


def test_pyproject_pins_the_tested_fastapi_minor():
    """The code reads iter_route_contexts' private _route_context and
    passes FastAPI(telemetry=...): both are minor-sensitive, so the
    range is pinned to exactly the tested minor (a source install that
    resolves an older fastapi would fail at startup; a newer minor
    could move _route_context)."""
    for extra in ("server", "desktop"):
        pins = [d for d in _extra(extra) if d.startswith("fastapi")]
        assert pins == ["fastapi>=0.168.1,<0.169"], (extra, pins)


def test_locked_fastapi_is_the_pinned_minor():
    v = _locked("fastapi")
    assert v >= (0, 168, 1) and v < (0, 169, 0), "the lock must carry the pinned tested minor"
