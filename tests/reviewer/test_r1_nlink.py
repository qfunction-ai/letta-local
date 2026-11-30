# tests/reviewer/test_r1_nlink.py  (reviewer-authored, Protocol v1.1; commit unchanged)
# R-1: promotion rejects staged files with st_nlink != 1. Calls the real
# AsyncToolSandboxBase.promote_staging_files.
import asyncio
import os

import letta.helpers.agent_files as agent_files_helper
from letta.services.tool_sandbox.base import AsyncToolSandboxBase
from letta.settings import file_persistence_settings


def _sandbox(agent_id):
    # Concrete subclass with the abstract methods stubbed; __init__ is
    # skipped because promotion needs only agent_id.
    stubs = {name: (lambda *a, **k: None) for name in AsyncToolSandboxBase.__abstractmethods__}
    cls = type("_R1Sandbox", (AsyncToolSandboxBase,), stubs)
    sb = cls.__new__(cls)
    sb.agent_id = agent_id
    return sb


def test_two_link_file_rejected_one_link_sibling_promoted(tmp_path, monkeypatch):
    monkeypatch.setattr(file_persistence_settings, "agent_files_dir", str(tmp_path))
    # Isolate the nlink rule from ownership enforcement (I62-1 is its own item).
    monkeypatch.setattr(agent_files_helper, "ensure_agent_dir", lambda p: os.makedirs(p, exist_ok=True))

    agent_dir = tmp_path / "agent-r1"
    staging = agent_dir / ".staging"
    staging.mkdir(parents=True)
    outside = tmp_path / "outside-secret.txt"
    outside.write_bytes(b"root-only content\n")
    os.link(outside, staging / "linked.txt")          # st_nlink == 2
    (staging / "single.txt").write_bytes(b"ok\n")      # st_nlink == 1
    assert os.lstat(staging / "linked.txt").st_nlink == 2, "precondition"

    asyncio.run(_sandbox("agent-r1").promote_staging_files())

    assert not (agent_dir / "linked.txt").exists(), "a two-link staged file was promoted (R-1)"
    assert (agent_dir / "single.txt").read_bytes() == b"ok\n", "the one-link sibling was not promoted"
    assert outside.read_bytes() == b"root-only content\n", "the outside file was changed"

