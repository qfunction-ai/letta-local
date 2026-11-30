"""API endpoints for agent file workspace access.

Lets humans download files that agents wrote via the file_write tool.
The files live in per-agent directories on the server filesystem.
"""

import mimetypes
import os
import stat
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from letta.functions.function_sets.file_persistence import _agent_file_dir, _validate_path
from letta.server.rest_api.dependencies import HeaderParams, get_headers, get_letta_server
from letta.server.server import SyncServer

router = APIRouter(prefix="/agents", tags=["agent-files"])


class _AgentStateRef:
    """Minimal agent_state-like object for _agent_file_dir."""

    def __init__(self, aid):
        self.id = aid


class AgentFileInfo(BaseModel):
    name: str = Field(..., description="Relative file path within the agent's workspace")
    size: int = Field(..., description="File size in bytes")
    modified_at: str = Field(..., description="Last modification time (ISO 8601)")


class AgentFileListResponse(BaseModel):
    agent_id: str
    files: List[AgentFileInfo]
    total_size: int = Field(..., description="Total size of all files in bytes")


@router.get(
    "/{agent_id}/files",
    response_model=AgentFileListResponse,
    operation_id="list_agent_files",
)
async def list_agent_files(
    agent_id: str,
    prefix: Optional[str] = None,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """List files in an agent's workspace."""
    # Verify the agent exists and the user has access
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    try:
        await server.agent_manager.get_agent_by_id_async(agent_id=agent_id, actor=actor)
    except Exception:
        raise HTTPException(status_code=404, detail=f"Agent {agent_id} not found")

    # R-4: the read route must never CREATE the per-agent dir
    try:
        base_dir = _agent_file_dir(_AgentStateRef(agent_id), create=False)
    except FileNotFoundError:
        return AgentFileListResponse(agent_id=agent_id, files=[], total_size=0)

    if prefix:
        try:
            search_dir = _validate_path(base_dir, prefix)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    else:
        search_dir = base_dir

    if not search_dir.exists():
        return AgentFileListResponse(agent_id=agent_id, files=[], total_size=0)

    files = []
    total_size = 0
    for f in sorted(search_dir.rglob("*")):
        # R-3: lstat + S_ISREG — report the LINK's metadata, never the
        # target's (a symlink to /etc/shadow would otherwise leak size/
        # mtime of the target into the listing).
        import stat as _stat

        try:
            _lst = f.lstat()
        except OSError:
            continue
        if not _stat.S_ISREG(_lst.st_mode):
            continue
        rel = str(f.relative_to(base_dir))
        stat = _lst

        files.append(
            AgentFileInfo(
                name=rel,
                size=stat.st_size,
                modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            )
        )
        total_size += stat.st_size

    return AgentFileListResponse(agent_id=agent_id, files=files, total_size=total_size)


def _content_disposition(name: str) -> str:
    """R-2b: the header FileResponse used to build (starlette's rule): a name
    that needs quoting (non-ASCII, quotes, CR/LF, ...) goes out percent-encoded
    as filename*=utf-8'' so it can never break or inject into the header."""
    from urllib.parse import quote

    quoted = quote(name)
    if quoted != name:
        return f"attachment; filename*=utf-8''{quoted}"
    return f'attachment; filename="{name}"'


@router.get(
    "/{agent_id}/files/{path:path}",
    operation_id="get_agent_file",
)
async def get_agent_file(
    agent_id: str,
    path: str,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """Download a file from an agent's workspace."""
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    try:
        await server.agent_manager.get_agent_by_id_async(agent_id=agent_id, actor=actor)
    except Exception:
        raise HTTPException(status_code=404, detail=f"Agent {agent_id} not found")

    try:
        base_dir = _agent_file_dir(_AgentStateRef(agent_id), create=False)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Agent {agent_id} has no files directory")

    try:
        file_path = _validate_path(base_dir, path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # R-2b: identity from the VALIDATED path, taken BEFORE opening (a
    # symlink fails S_ISREG here).
    try:
        pre_lstat = os.lstat(file_path)
    except OSError:
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    if not stat.S_ISREG(pre_lstat.st_mode):
        raise HTTPException(status_code=404, detail=f"File not found: {path}")

    fd = None
    try:
        # O_NOFOLLOW refuses the open if the leaf was swapped to a symlink
        fd = os.open(file_path, os.O_RDONLY | os.O_NOFOLLOW)
        st = os.fstat(fd)
        if st.st_dev != pre_lstat.st_dev or st.st_ino != pre_lstat.st_ino:
            raise OSError("identity mismatch after open")
        # O_NOFOLLOW only protects the last component: check what was
        # ACTUALLY opened is still inside base_dir (Linux only).
        # Fail closed: where /proc/self/fd exists, a readlink failure refuses
        # (the OSError reaches the 404 below); only macOS dev skips this.
        # The link target is the kernel's path for the open file; it is not
        # resolve()d again, which would re-walk the current (swappable) tree.
        if os.path.isdir("/proc/self/fd"):
            real_p = Path(os.path.normpath(os.readlink(f"/proc/self/fd/{fd}")))
            base_p = Path(base_dir).resolve()
            if real_p != base_p and base_p not in real_p.parents:
                raise OSError("opened file escaped the agent dir")
        content_type, _ = mimetypes.guess_type(str(file_path))
        if content_type is None:
            content_type = "application/octet-stream"
        name = Path(file_path).name

        # Interim-129 fd-close addendum: a generator that never starts (the
        # client leaves before the body) never runs its finally, so the
        # background close covers that case. Closing twice is harmless.
        f = os.fdopen(fd, "rb")

        def _chunks():
            try:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    yield chunk
            finally:
                f.close()

        from fastapi.responses import StreamingResponse
        from starlette.background import BackgroundTask

        return StreamingResponse(
            _chunks(),
            media_type=content_type,
            headers={"Content-Disposition": _content_disposition(name)},
            background=BackgroundTask(f.close),
        )
    except OSError as e:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        raise HTTPException(status_code=404, detail=f"File not found: {path}") from e
