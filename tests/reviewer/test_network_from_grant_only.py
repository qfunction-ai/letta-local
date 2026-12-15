"""Network egress comes only from a grant: for every Landlock run the
wrapper's allow_tcp_connect is exactly "this tool has a valid grant".
A stored config's allow_tcp_connect or the environment variable no
longer gives a non-granted tool network; ports and other config
narrowing still apply to granted tools."""

import asyncio
import os
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from letta.schemas.sandbox_config import SandboxConfig, SandboxType
from letta.schemas.user import User
from letta.services.tool_executor.sandbox_tool_executor import SandboxToolExecutor
from letta.security.audit import Attribution


def _tool():
    from letta.schemas.tool import Tool

    return Tool(
        id=f"tool-{uuid.uuid4()}",
        name="web_fetch",
        tool_type="custom",
        metadata_={"requires_network": True},
        source_code="def f():\n    pass\n",
    )


def _executor():
    return SandboxToolExecutor(
        AsyncMock(), AsyncMock(), AsyncMock(), AsyncMock(),
        actor=SimpleNamespace(id="user-x", organization_id="org-x"),
        attribution=Attribution.NO_API_PRINCIPAL,
    )


def _granted_manager(tool):
    from letta.orm.app_security_managers import ToolNetworkGrantManager

    manager = ToolNetworkGrantManager()

    async def _get(tool_id):
        grant = AsyncMock()
        grant.grant_hash = manager.compute_grant_hash(tool)
        return grant

    manager.get = _get
    return manager


def _ungranted_manager():
    from letta.orm.app_security_managers import ToolNetworkGrantManager

    manager = ToolNetworkGrantManager()
    manager.get = AsyncMock(return_value=None)
    return manager


def test_the_config_flag_alone_gives_a_non_granted_tool_no_network():
    """A stored config with allow_tcp_connect: true plus a tool without
    a grant: the wrapper config's network is off."""
    tool = _tool()
    executor = _executor()
    stored = SandboxConfig(type=SandboxType.LANDLOCK, config={"allow_tcp_connect": True})
    mgr = _ungranted_manager()  # built before the patch: the lambda returns this instance
    with patch("letta.orm.app_security_managers.ToolNetworkGrantManager", lambda: mgr):
        resolved, granted = asyncio.run(executor._resolve_sandbox_network(tool, stored, User.model_construct(id="user-1", organization_id="org-1")))
    assert granted is False
    assert resolved.config["allow_tcp_connect"] is False, "the stored flag does not grant"


def test_a_granted_tool_gets_network_with_the_config_applied():
    """A tool with a valid grant: the wrapper config's network is on,
    and the config's port narrowing is still there."""
    tool = _tool()
    executor = _executor()
    stored = SandboxConfig(type=SandboxType.LANDLOCK, config={"allowed_tcp_connect_ports": [53, 443]})
    mgr = _granted_manager(tool)
    with patch("letta.orm.app_security_managers.ToolNetworkGrantManager", lambda: mgr):
        resolved, granted = asyncio.run(executor._resolve_sandbox_network(tool, stored, User.model_construct(id="user-1", organization_id="org-1")))
    assert granted is True
    assert resolved.config["allow_tcp_connect"] is True
    assert resolved.config["allowed_tcp_connect_ports"] == [53, 443], "the narrowing survives"


def test_the_env_var_changes_nothing_and_warns_at_startup():
    """LETTA_LANDLOCK_ALLOW_TCP_CONNECT set: the loaded config does not
    gain network, and the app module carries the once-only startup
    warning that it no longer grants network."""
    from letta.schemas.sandbox_config import LandlockSandboxConfig

    os.environ["LETTA_LANDLOCK_ALLOW_TCP_CONNECT"] = "true"
    try:
        cfg = LandlockSandboxConfig()
        assert cfg.allow_tcp_connect is False, "the env var no longer grants"
    finally:
        os.environ.pop("LETTA_LANDLOCK_ALLOW_TCP_CONNECT")

    import inspect

    import letta.server.rest_api.app as _app

    source = inspect.getsource(_app)
    assert "no longer grants network" in source, "the startup warning is missing"
