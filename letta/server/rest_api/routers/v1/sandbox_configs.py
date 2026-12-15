import os
import shutil
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from letta.errors import LettaInvalidArgumentError
from letta.log import get_logger
from letta.schemas.enums import SandboxType
from letta.schemas.environment_variables import (
    SandboxEnvironmentVariable as PydanticEnvVar,
    SandboxEnvironmentVariableCreate,
    SandboxEnvironmentVariableUpdate,
)
from letta.schemas.sandbox_config import (
    LocalSandboxConfig,
    SandboxConfig as PydanticSandboxConfig,
    SandboxConfigCreate,
    SandboxConfigUpdate,
)
from letta.server.rest_api.dependencies import HeaderParams, get_headers, get_letta_server
from letta.server.server import SyncServer
from letta.services.helpers.tool_execution_helper import (  # noqa: F401 — kept for the route body below
    TOOL_VENV_DISABLED_MESSAGE,
    build_pip_subprocess_env,
    create_venv_for_local_sandbox,
    install_pip_requirements_for_sandbox,
)
from letta.validators import SandboxConfigId

router = APIRouter(prefix="/sandbox-config", tags=["sandbox-config"])

logger = get_logger(__name__)


def refuse_non_admin_sandbox_write(http_request: Request) -> None:
    """v0.16.44: sandbox configs decide network egress (allow_tcp_connect)
    and filesystem reach (path grants) — writing one is an admin act. An
    app credential or an unauthenticated request gets 403; the server
    password is admin."""
    from letta.server.rest_api.principal import principal_of

    principal = principal_of(http_request)
    if principal is None or principal.kind != "admin":
        raise HTTPException(status_code=403, detail="sandbox configs need the admin credential")


### Sandbox Config Routes


@router.post("/", response_model=PydanticSandboxConfig)
async def create_sandbox_config(
    config_create: SandboxConfigCreate,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
    http_request: Request = None,
):
    if http_request is not None:
        refuse_non_admin_sandbox_write(http_request)
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)

    return await server.sandbox_config_manager.create_or_update_sandbox_config_async(config_create, actor)


@router.post("/e2b/default", response_model=PydanticSandboxConfig)
async def create_default_e2b_sandbox_config(
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
    http_request: Request = None,
):
    if http_request is not None:
        refuse_non_admin_sandbox_write(http_request)
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    return await server.sandbox_config_manager.get_or_create_default_sandbox_config_async(sandbox_type=SandboxType.E2B, actor=actor)


@router.post("/local/default", response_model=PydanticSandboxConfig)
async def create_default_local_sandbox_config(
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
    http_request: Request = None,
):
    if http_request is not None:
        refuse_non_admin_sandbox_write(http_request)
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    return await server.sandbox_config_manager.get_or_create_default_sandbox_config_async(sandbox_type=SandboxType.LOCAL, actor=actor)


@router.post("/local", response_model=PydanticSandboxConfig)
async def create_custom_local_sandbox_config(
    local_sandbox_config: LocalSandboxConfig,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
    http_request: Request = None,
):
    """
    Create or update a custom LocalSandboxConfig, including pip_requirements.
    """
    if http_request is not None:
        refuse_non_admin_sandbox_write(http_request)
    # Ensure the incoming config is of type LOCAL
    if local_sandbox_config.type != SandboxType.LOCAL:
        raise LettaInvalidArgumentError(
            f"Provided config must be of type '{SandboxType.LOCAL.value}'.", argument_name="local_sandbox_config.type"
        )

    # Retrieve the user (actor)
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)

    # Wrap the LocalSandboxConfig into a SandboxConfigCreate
    sandbox_config_create = SandboxConfigCreate(config=local_sandbox_config)

    # Use the manager to create or update the sandbox config
    sandbox_config = await server.sandbox_config_manager.create_or_update_sandbox_config_async(sandbox_config_create, actor=actor)

    return sandbox_config


@router.patch("/{sandbox_config_id}", response_model=PydanticSandboxConfig)
async def update_sandbox_config(
    config_update: SandboxConfigUpdate,
    sandbox_config_id: SandboxConfigId,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
    http_request: Request = None,
):
    if http_request is not None:
        refuse_non_admin_sandbox_write(http_request)
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    return await server.sandbox_config_manager.update_sandbox_config_async(sandbox_config_id, config_update, actor)


@router.delete("/{sandbox_config_id}", status_code=204)
async def delete_sandbox_config(
    sandbox_config_id: SandboxConfigId,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
    http_request: Request = None,
):
    if http_request is not None:
        refuse_non_admin_sandbox_write(http_request)
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    await server.sandbox_config_manager.delete_sandbox_config_async(sandbox_config_id, actor)


@router.get("/", response_model=List[PydanticSandboxConfig])
async def list_sandbox_configs(
    limit: int = Query(1000, description="Number of results to return"),
    after: Optional[str] = Query(None, description="Pagination cursor to fetch the next set of results"),
    sandbox_type: Optional[SandboxType] = Query(None, description="Filter for this specific sandbox type"),
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    return await server.sandbox_config_manager.list_sandbox_configs_async(actor, limit=limit, after=after, sandbox_type=sandbox_type)


@router.post("/local/recreate-venv", response_model=PydanticSandboxConfig)
async def force_recreate_local_sandbox_venv(
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """
    Forcefully recreate the virtual environment for the local sandbox.
    Deletes and recreates the venv, then reinstalls required dependencies.

    RR-4: refused in v0.16.41 — tool virtual environments (and installing a
    sandbox config's pip requirements as the server user) are disabled.
    """
    raise HTTPException(status_code=400, detail=TOOL_VENV_DISABLED_MESSAGE)
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)

    # Retrieve the local sandbox config
    sbx_config = await server.sandbox_config_manager.get_or_create_default_sandbox_config_async(sandbox_type=SandboxType.LOCAL, actor=actor)

    local_configs = sbx_config.get_local_config()
    sandbox_dir = os.path.expanduser(local_configs.sandbox_dir)  # Expand tilde
    venv_path = os.path.join(sandbox_dir, local_configs.venv_name)

    # Check if venv exists, and delete if necessary
    if os.path.isdir(venv_path):
        shutil.rmtree(venv_path)
        logger.info(f"Deleted existing virtual environment at: {venv_path}")

    # Recreate the virtual environment
    create_venv_for_local_sandbox(sandbox_dir_path=sandbox_dir, venv_path=str(venv_path), env=build_pip_subprocess_env(), force_recreate=True)
    logger.info(f"Successfully recreated virtual environment at: {venv_path}")

    # Install pip requirements
    install_pip_requirements_for_sandbox(local_configs=local_configs, env=build_pip_subprocess_env())
    logger.info(f"Successfully installed pip requirements for venv at: {venv_path}")

    return sbx_config


### Sandbox Environment Variable Routes


@router.post("/{sandbox_config_id}/environment-variable", response_model=PydanticEnvVar)
async def create_sandbox_env_var(
    env_var_create: SandboxEnvironmentVariableCreate,
    sandbox_config_id: SandboxConfigId,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
    http_request: Request = None,
):
    if http_request is not None:
        refuse_non_admin_sandbox_write(http_request)
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    # v0.16.38 (R-1): a sandbox env var carrying the server password reopens L-3
    try:
        from letta.security.server_credentials import validate_env_var_value

        validate_env_var_value(env_var_create.key, env_var_create.value)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return await server.sandbox_config_manager.create_sandbox_env_var_async(env_var_create, sandbox_config_id, actor)


@router.patch("/environment-variable/{env_var_id}", response_model=PydanticEnvVar)
async def update_sandbox_env_var(
    env_var_id: str,
    env_var_update: SandboxEnvironmentVariableUpdate,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
    http_request: Request = None,
):
    if http_request is not None:
        refuse_non_admin_sandbox_write(http_request)
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    # v0.16.38 (R-1): a sandbox env var carrying the server password reopens L-3
    if env_var_update.value is not None:
        try:
            from letta.security.server_credentials import validate_env_var_value

            validate_env_var_value(env_var_update.key or env_var_id, env_var_update.value)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    return await server.sandbox_config_manager.update_sandbox_env_var_async(env_var_id, env_var_update, actor)


@router.delete("/environment-variable/{env_var_id}", status_code=204)
async def delete_sandbox_env_var(
    env_var_id: str,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
    http_request: Request = None,
):
    if http_request is not None:
        refuse_non_admin_sandbox_write(http_request)
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    await server.sandbox_config_manager.delete_sandbox_env_var_async(env_var_id, actor)


@router.get("/{sandbox_config_id}/environment-variable", response_model=List[PydanticEnvVar])
async def list_sandbox_env_vars(
    sandbox_config_id: SandboxConfigId,
    limit: int = Query(1000, description="Number of results to return"),
    after: Optional[str] = Query(None, description="Pagination cursor to fetch the next set of results"),
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    return await server.sandbox_config_manager.list_sandbox_env_vars_async(sandbox_config_id, actor, limit=limit, after=after)
