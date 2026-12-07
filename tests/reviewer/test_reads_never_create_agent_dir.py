# tests/reviewer/test_r4_reads_never_create.py  (reviewer-authored, Protocol v1.1; commit unchanged)
# R-4: read paths never create the per-agent dir. With the dir missing:
# list -> 200 with an empty list, download -> 404, both filesystem
# fallbacks -> no result; nothing raises anything but HTTPException(404).
import asyncio

import pytest
from fastapi import HTTPException

import letta.server.rest_api.routers.v1.agent_files as route
from letta.services.tool_executor.files_tool_executor import LettaFileToolExecutor
from letta.settings import file_persistence_settings

AID = "agent-r4-missing"


class _Mgr:
    async def get_actor_or_default_async(self, actor_id=None):
        return object()

    async def get_agent_by_id_async(self, agent_id=None, actor=None):
        return object()


class _Server:
    user_manager = _Mgr()
    agent_manager = _Mgr()


class _Headers:
    actor_id = None


class _State:
    id = AID


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.delenv("LETTA_AGENT_FILES_DIR", raising=False)
    monkeypatch.setattr(file_persistence_settings, "agent_files_dir", str(tmp_path))
    return tmp_path


def _not_created(base):
    assert not (base / AID).exists(), "a read path CREATED the per-agent dir (R-4)"


def test_list_route_missing_dir_is_empty_200(base):
    resp = asyncio.run(route.list_agent_files(AID, prefix=None, server=_Server(), headers=_Headers()))
    assert list(resp.files) == [] and resp.total_size == 0
    _not_created(base)


def test_download_route_missing_dir_is_404(base):
    with pytest.raises(HTTPException) as ei:
        asyncio.run(route.get_agent_file(AID, "notes.txt", server=_Server(), headers=_Headers()))
    assert ei.value.status_code == 404
    _not_created(base)


def test_open_fallback_missing_dir_returns_none(base):
    ex = LettaFileToolExecutor.__new__(LettaFileToolExecutor)
    assert ex._open_file_from_filesystem(_State(), "notes.txt", None, None) is None
    _not_created(base)


def test_grep_fallback_missing_dir_returns_no_matches(base):
    ex = LettaFileToolExecutor.__new__(LettaFileToolExecutor)
    out = asyncio.run(ex._grep_files_filesystem(_State(), "anything"))
    assert out in (None, "No matches found."), repr(out)
    _not_created(base)
