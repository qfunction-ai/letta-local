# tests/reviewer/test_upg1_legacy_sandbox_dir.py  (reviewer-authored, Protocol v1.1; commit unchanged)
# UPG-1 (the maintainer, 15:58 PT: fix in .41): v0.16.40.1 persisted the default Landlock /
# Local sandbox_dir as ~/.letta/tool_execution_dir (/root/.letta/... in the
# container, /root mode 700). .41 reuses the stored sandbox_config row, so after
# the documented migration every tool call hits the traversal refusal (upg2,
# 7264778967). A stored sandbox_dir that is EXACTLY the legacy default must
# resolve to the current default (tool_settings.tool_exec_dir, else
# LETTA_TOOL_EXECUTION_DIR); any other stored path is kept as the operator set it.
import importlib
import os

import pytest


@pytest.fixture
def env(monkeypatch, tmp_path):
    home = tmp_path / "root"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    m = importlib.import_module("letta.schemas.sandbox_config")
    current = str(tmp_path / "data" / "letta" / "tool_execution_dir")
    monkeypatch.setattr(m, "LETTA_TOOL_EXECUTION_DIR", current)
    monkeypatch.setattr(m.tool_settings, "tool_exec_dir", None)
    legacy = os.path.join(str(home), ".letta", "tool_execution_dir")
    SandboxType = importlib.import_module("letta.schemas.enums").SandboxType
    return m, SandboxType, legacy, current


def _resolved(m, SandboxType, kind, stored):
    cfg = {} if stored is None else {"sandbox_dir": stored}
    if kind == "landlock":
        sbx = m.SandboxConfig(type=SandboxType.LANDLOCK, config=cfg)
        out = sbx.get_landlock_config().sandbox_dir
    else:
        sbx = m.SandboxConfig(type=SandboxType.LOCAL, config=cfg)
        out = sbx.get_local_config().sandbox_dir
    return sbx, out


KINDS = ["landlock", "local"]


@pytest.mark.parametrize("kind", KINDS)
def test_upg1_stored_legacy_default_resolves_to_current(env, kind):
    m, ST, legacy, current = env
    _, out = _resolved(m, ST, kind, legacy)
    assert out == current, f"stored legacy default {legacy!r} kept as {out!r}; expected {current!r} (UPG-1)"


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("spelling", ["tilde", "trailing-slash"])
def test_upg1_legacy_default_spellings(env, kind, spelling):
    m, ST, legacy, current = env
    stored = "~/.letta/tool_execution_dir" if spelling == "tilde" else legacy + "/"
    _, out = _resolved(m, ST, kind, stored)
    assert out == current, f"{spelling} spelling {stored!r} kept as {out!r}; expected {current!r} (UPG-1)"


@pytest.mark.parametrize("kind", KINDS)
def test_upg1_legacy_default_honours_tool_exec_dir(env, monkeypatch, kind, tmp_path):
    m, ST, legacy, current = env
    op = str(tmp_path / "operator" / "exec")
    monkeypatch.setattr(m.tool_settings, "tool_exec_dir", op)
    _, out = _resolved(m, ST, kind, legacy)
    assert out == op, f"with tool_exec_dir set, the legacy default resolved to {out!r}, not {op!r} (UPG-1)"


@pytest.mark.parametrize("kind", KINDS)
def test_upg1_custom_paths_are_kept(env, kind, tmp_path):
    m, ST, legacy, current = env
    home = os.path.dirname(os.path.dirname(legacy))
    for stored in ("/srv/tools", os.path.join(legacy, "sub"), os.path.join(home, ".letta", "other_dir"),
                   os.path.join(home, "tool_execution_dir")):
        _, out = _resolved(m, ST, kind, stored)
        assert out == stored, f"custom sandbox_dir {stored!r} was rewritten to {out!r} (UPG-1 must only remap the exact legacy default)"


@pytest.mark.parametrize("kind", KINDS)
def test_upg1_unset_still_gets_current_default(env, kind):
    m, ST, legacy, current = env
    _, out = _resolved(m, ST, kind, None)
    assert out == current


@pytest.mark.parametrize("kind", KINDS)
def test_upg1_old_layout_boot_unchanged(env, monkeypatch, kind):
    # The banner path (populated /root/.letta, LETTA_DIR not exported): the current
    # default IS the legacy path, so nothing moves and the named refusal still fires.
    m, ST, legacy, current = env
    monkeypatch.setattr(m, "LETTA_TOOL_EXECUTION_DIR", legacy)
    _, out = _resolved(m, ST, kind, legacy)
    assert out == legacy


@pytest.mark.parametrize("kind", KINDS)
def test_upg1_stored_row_not_mutated_by_the_read(env, kind):
    m, ST, legacy, current = env
    sbx, _ = _resolved(m, ST, kind, legacy)
    assert sbx.config == {"sandbox_dir": legacy}
