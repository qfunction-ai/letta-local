"""The OpenAI-compatible models list.

The surface's model list is the app's and the user's **agents**, each
as an OpenAI model object. The list carries ONLY the four OpenAI model
fields — `id`, `object`, `created` and `owned_by` — and no LLM
configuration: the agent is not a model a client picks a context window
or a provider for.

The route is `app` scope (D3): the models list is a read of the app's
agents under the delegated user, exactly like the native `/v1/agents/`.
"""

from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, HTTPException

from letta.server.rest_api.dependencies import HeaderParams, get_headers, get_letta_server

if TYPE_CHECKING:
    from letta.server.server import SyncServer

router = APIRouter(prefix="/openai/models", tags=["openai"])


@router.get("", response_model=dict, operation_id="openai_list_models")
async def openai_list_models(
    server: "SyncServer" = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """List the agents the calling app and user can see, as OpenAI models."""
    from letta.services.agent_manager import AgentManager

    actor = headers.actor
    # list_agents_async is the agent manager's list method; limit=None
    # returns every agent the actor may see
    agents = await AgentManager().list_agents_async(actor=actor, limit=None)

    return {
        "object": "list",
        "data": [_model_object(agent, headers) for agent in agents],
    }


@router.get("/{agent_id}", response_model=dict, operation_id="openai_retrieve_model")
async def openai_retrieve_model(
    agent_id: str,
    server: "SyncServer" = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """One agent as one OpenAI model object.

    A model the caller may not see is a 404 — never a 403, which would
    tell an attacker that the agent exists.
    """
    from letta.services.agent_manager import AgentManager

    actor = headers.actor
    try:
        agent = await AgentManager().get_agent_by_id_async(agent_id, actor)
    except Exception:
        raise HTTPException(status_code=404, detail="model not found")

    return _model_object(agent, headers)


def _model_object(agent, headers) -> dict:
    """The OpenAI model object for one agent.

    Only the four OpenAI fields: `id`, `object`, `created` and
    `owned_by`. No LLM configuration.
    """
    created = getattr(agent, "created_at", None)
    created_ts = int(created.timestamp()) if created is not None and hasattr(created, "timestamp") else 0

    # `owned_by` is the APP id. The principal's app id reaches the
    # route through the attribution (the principal id for an app
    # request), not through a principal object on the headers.
    app_id = None
    if headers is not None:
        attribution = getattr(headers, "attribution", None)
        if attribution is not None and getattr(attribution, "principal_scope", None) == "app":
            app_id = getattr(attribution, "principal_id", None)

    return {
        "id": getattr(agent, "id", None),
        "object": "model",
        "created": created_ts,
        "owned_by": app_id or "",
    }
