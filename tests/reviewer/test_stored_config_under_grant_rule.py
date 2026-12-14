"""The grant rule keeps the organization's stored landlock config.

When a tool run arrives without a sandbox config, the executor must run
it on the ORGANIZATION'S stored landlock config — its env vars, ports,
sandbox_dir and timeouts survive the grant rule — overriding only
allow_tcp_connect on a copy that keeps the stored id. A fresh,
unsaved id made the env-var lookup miss every stored variable (the
witness's regressed verdicts at 87bc80b64).
"""

import asyncio
import uuid

from sqlalchemy.ext.asyncio import async_sessionmaker

import unittest.mock

import pytest

from tests.reviewer.test_opt_out_routes_real_registry import (  # noqa: F401
    _FakeRegistry,
    registry,
)


@pytest.fixture()
def sandbox_registry(registry):
    """The shared sqlite registry, also bound where the sandbox config
    manager imports db_registry at module level."""
    fake = _FakeRegistry._current
    with unittest.mock.patch("letta.services.sandbox_config_manager.db_registry", fake):
        yield registry


async def _seed_org_and_user(engine):
    from letta.orm.organization import Organization
    from letta.orm.user import User
    from letta.schemas.user import User as UserSchema
    from letta.services.user_manager import UserManager

    org_id = f"org-{uuid.uuid4()}"
    async with async_sessionmaker(engine)() as session:
        session.add(Organization(id=org_id, name="the org", privileged_tools=False))
        session.add(User(id=f"user-{uuid.uuid4()}", name="a row user", organization_id=org_id))
        await session.commit()
    user = await UserManager().create_actor_async(
        UserSchema(name="the executor actor", organization_id=org_id)
    )
    return org_id, user


def _tool(needs_network=False):
    from letta.schemas.tool import Tool

    return Tool(
        name=f"probe_{uuid.uuid4().hex[:8]}",
        tool_type="custom",
        source_code="def probe():\n    return 'ok'\n",
        metadata_={"requires_network": needs_network},
    )


def _grant(tool, user):
    from letta.orm.app_security_managers import ToolNetworkGrantManager

    grant_hash = ToolNetworkGrantManager.compute_grant_hash(tool)
    return asyncio.run(ToolNetworkGrantManager().grant(tool.id, grant_hash, granted_by=user.id))


def test_the_stored_config_and_its_env_var_survive_a_non_granted_run(sandbox_registry):  # noqa: F811
    from letta.schemas.environment_variables import SandboxEnvironmentVariableCreate
    from letta.schemas.sandbox_config import LandlockSandboxConfig, SandboxConfigCreate
    from letta.services.sandbox_config_manager import SandboxConfigManager
    from letta.services.tool_executor.sandbox_tool_executor import SandboxToolExecutor

    org_id, user = asyncio.run(_seed_org_and_user(sandbox_registry))
    manager = SandboxConfigManager()

    stored = asyncio.run(manager.create_or_update_sandbox_config_async(
        SandboxConfigCreate(config=LandlockSandboxConfig()), actor=user,
    ))
    asyncio.run(manager.create_sandbox_env_var_async(
        SandboxEnvironmentVariableCreate(key="UPG_PROBE_ENV", value="planted-value"),
        sandbox_config_id=stored.id,
        actor=user,
    ))

    tool = _tool()
    executor = SandboxToolExecutor.__new__(SandboxToolExecutor)
    resolved, granted = asyncio.run(executor._resolve_sandbox_network(tool, None, user))
    assert granted is False
    assert resolved.id == stored.id, "the resolver minted a fresh id instead of the stored one"
    assert resolved.config.get("allow_tcp_connect") is False

    env = asyncio.run(manager.get_sandbox_env_vars_as_dict_async(sandbox_config_id=resolved.id, actor=user, limit=None))
    assert env.get("UPG_PROBE_ENV") == "planted-value", "the stored env var is missing under the resolved id"


def test_a_valid_grant_keeps_the_env_var_and_opens_tcp(sandbox_registry):  # noqa: F811
    from letta.schemas.environment_variables import SandboxEnvironmentVariableCreate
    from letta.schemas.sandbox_config import LandlockSandboxConfig, SandboxConfigCreate
    from letta.services.sandbox_config_manager import SandboxConfigManager
    from letta.services.tool_executor.sandbox_tool_executor import SandboxToolExecutor

    org_id, user = asyncio.run(_seed_org_and_user(sandbox_registry))
    manager = SandboxConfigManager()

    stored = asyncio.run(manager.create_or_update_sandbox_config_async(
        SandboxConfigCreate(config=LandlockSandboxConfig()), actor=user,
    ))
    asyncio.run(manager.create_sandbox_env_var_async(
        SandboxEnvironmentVariableCreate(key="UPG_PROBE_ENV", value="planted-value"),
        sandbox_config_id=stored.id,
        actor=user,
    ))

    tool = _tool(needs_network=True)
    _grant(tool, user)
    executor = SandboxToolExecutor.__new__(SandboxToolExecutor)
    resolved, granted = asyncio.run(executor._resolve_sandbox_network(tool, None, user))
    assert granted is True, "the recorded grant did not take effect"
    assert resolved.id == stored.id
    assert resolved.config.get("allow_tcp_connect") is True
    env = asyncio.run(manager.get_sandbox_env_vars_as_dict_async(sandbox_config_id=resolved.id, actor=user, limit=None))
    assert env.get("UPG_PROBE_ENV") == "planted-value"


def test_a_narrowed_port_stored_config_applies_to_a_granted_run(sandbox_registry):  # noqa: F811
    from letta.schemas.sandbox_config import LandlockSandboxConfig, SandboxConfigCreate
    from letta.services.sandbox_config_manager import SandboxConfigManager
    from letta.services.tool_executor.sandbox_tool_executor import SandboxToolExecutor

    org_id, user = asyncio.run(_seed_org_and_user(sandbox_registry))
    manager = SandboxConfigManager()

    stored = asyncio.run(manager.create_or_update_sandbox_config_async(
        SandboxConfigCreate(config=LandlockSandboxConfig(allowed_tcp_connect_ports=[53])), actor=user,
    ))

    tool = _tool(needs_network=True)
    _grant(tool, user)
    executor = SandboxToolExecutor.__new__(SandboxToolExecutor)
    resolved, granted = asyncio.run(executor._resolve_sandbox_network(tool, None, user))
    assert granted is True
    assert resolved.id == stored.id
    # the stored narrowing survives the override copy
    assert resolved.config.get("allowed_tcp_connect_ports") == [53]
    assert resolved.config.get("allow_tcp_connect") is True
