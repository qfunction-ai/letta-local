from letta.server.rest_api.routers.v1.agent_files import router as agent_files_router
from letta.server.rest_api.routers.v1.agent_policies import router as agent_policies_router
from letta.server.rest_api.routers.v1.agents import router as agents_router
from letta.server.rest_api.routers.v1.anthropic import router as anthropic_router
from letta.server.rest_api.routers.v1.archives import router as archives_router
from letta.server.rest_api.routers.v1.blocks import router as blocks_router
from letta.server.rest_api.routers.v1.chat_completions import (
    legacy_router as chat_completions_legacy_router,
    router as chat_completions_router,
)
from letta.server.rest_api.routers.v1.conversations import router as conversations_router
from letta.server.rest_api.routers.v1.embeddings import router as embeddings_router
from letta.server.rest_api.routers.v1.folders import router as folders_router
from letta.server.rest_api.routers.v1.git_http import router as git_http_router
from letta.server.rest_api.routers.v1.groups import router as groups_router
from letta.server.rest_api.routers.v1.health import router as health_router
from letta.server.rest_api.routers.v1.identities import router as identities_router
from letta.server.rest_api.routers.v1.internal_agents import router as internal_agents_router
from letta.server.rest_api.routers.v1.internal_blocks import router as internal_blocks_router
from letta.server.rest_api.routers.v1.internal_runs import router as internal_runs_router
from letta.server.rest_api.routers.v1.internal_search import router as internal_search_router
from letta.server.rest_api.routers.v1.internal_templates import router as internal_templates_router
from letta.server.rest_api.routers.v1.jobs import router as jobs_router
from letta.server.rest_api.routers.v1.llms import router as llm_router
from letta.server.rest_api.routers.v1.mcp_servers import router as mcp_servers_router
from letta.server.rest_api.routers.v1.messages import router as messages_router
from letta.server.rest_api.routers.v1.observability import router as observability_router
from letta.server.rest_api.routers.v1.openai_models import router as openai_models_router
from letta.server.rest_api.routers.v1.passages import router as passages_router
from letta.server.rest_api.routers.v1.providers import router as providers_router
from letta.server.rest_api.routers.v1.runs import router as runs_router
from letta.server.rest_api.routers.v1.sandbox_configs import router as sandbox_configs_router
from letta.server.rest_api.routers.v1.security import router as security_router
from letta.server.rest_api.routers.v1.sources import router as sources_router
from letta.server.rest_api.routers.v1.steps import router as steps_router
from letta.server.rest_api.routers.v1.tags import router as tags_router
from letta.server.rest_api.routers.v1.tools import router as tools_router
from letta.server.rest_api.routers.v1.voice import router as voice_router
from letta.server.rest_api.routers.v1.zai import router as zai_router

ROUTERS = [
    anthropic_router,
    zai_router,
    archives_router,
    tools_router,
    sources_router,
    folders_router,
    agents_router,
    agent_files_router,
    agent_policies_router,
    conversations_router,
    chat_completions_legacy_router,
    chat_completions_router,
    openai_models_router,
    git_http_router,
    groups_router,
    identities_router,
    internal_agents_router,
    internal_blocks_router,
    internal_search_router,
    internal_runs_router,
    internal_templates_router,
    llm_router,
    mcp_servers_router,
    blocks_router,
    jobs_router,
    health_router,
    sandbox_configs_router,
    providers_router,
    runs_router,
    steps_router,
    tags_router,
    messages_router,
    passages_router,
    voice_router,
    embeddings_router,
    security_router,
    observability_router,
]
