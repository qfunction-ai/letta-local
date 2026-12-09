"""The sandbox policy loader really loads the policy, scoped to the
actor's organization.

The first version of the loader shim carried actor=None, so the loader's
organization-scoped query always failed and every agent was treated as
deny-all. These rows call the real loader chain — the executor's
``_load_policy_for_state`` and the shared
``letta/security/direct_tool_policy.load_policy_for_state`` — with the
DB session patched, and assert:

  - a stored permissive policy for the actor's organization loads with
    deny_all False and is not restrictive (the sandbox stays available);
  - a stored deny rule is restrictive (the sandbox is refused);
  - the query is scoped to the actor's organization (the fake session
    records the statement it saw).
"""

import asyncio

from letta.schemas.llm_config import LLMConfig
from letta.schemas.user import User
from letta.security.policy_gate import policy_is_restrictive
from letta.services.tool_executor.builtin_tool_executor import _load_policy_for_state


class _FakeResult:
    def __init__(self, policy_model):
        self._policy_model = policy_model

    def scalar_one_or_none(self):
        return self._policy_model


class _FakeSession:
    """Records the select statement; hands back the canned policy row."""

    def __init__(self, policy_model, seen):
        self._policy_model = policy_model
        self.seen = seen

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, stmt):
        self.seen["stmt"] = stmt
        return _FakeResult(self._policy_model)


class _FakePolicyModel:
    def __init__(self, policy: dict):
        self.policy = policy


def _actor(org_id="org-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"):
    return User(
        id="user-00000000-0000-0000-0000-000000000001",
        organization_id=org_id,
        name="loader-actor",
    )


def _agent_state():
    from datetime import datetime, timezone
    from uuid import uuid4

    from letta.schemas.agent import AgentState, AgentType
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.memory import Memory

    return AgentState(
        id=f"agent-{uuid4()}",
        name="loader-agent",
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig.default_config("gpt-4o-mini"),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=Memory(
            agent_type=AgentType.letta_v1_agent,
            blocks=[Block(label="system/persona", value="test persona", limit=500)],
        ),
        system="You are a helpful assistant.",
        tools=[],
        sources=[],
        blocks=[],
        message_ids=[f"message-{uuid4()}"],
        created_at=datetime.now(timezone.utc),
    )


def _patch_session(monkeypatch, policy_model, seen):
    from letta.server import db as db_module

    fake_session = _FakeSession(policy_model, seen)

    class _FakeRegistry:
        @staticmethod
        def async_session():
            return fake_session

    monkeypatch.setattr(db_module, "db_registry", _FakeRegistry, raising=False)


def _run_loader(monkeypatch, policy: dict, org_id="org-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"):
    seen = {}
    _patch_session(monkeypatch, _FakePolicyModel(policy), seen)
    checker = asyncio.run(_load_policy_for_state(_agent_state(), _actor(org_id)))
    return checker, seen


def test_stored_permissive_policy_loads_and_is_not_restrictive(monkeypatch):
    from letta.settings import settings

    # WP1.3 turned the deployment-default loop detection ON: a permissive
    # stored policy now loads WITH that default merged (marked as
    # default), so it reads restrictive unless the operator opened the
    # sandbox via LETTA_ALLOW_RUN_CODE_WITH_TOOLS. The loader itself
    # still succeeds and clears fail-closed either way.
    monkeypatch.setattr(settings, "allow_run_code_with_tools", True)
    checker, _ = _run_loader(monkeypatch, {"denied_tools": [], "approval_required_tools": [], "rules": []})
    assert checker.deny_all is False, "a successful load must clear the fail-closed flag"
    assert policy_is_restrictive(checker) is False, "a permissive stored policy must not restrict the sandbox when the operator opened the sandbox"
    monkeypatch.setattr(settings, "allow_run_code_with_tools", False)
    assert policy_is_restrictive(checker) is True, "the deployment-default loop detection is ON and gates the sandbox"


def test_stored_deny_rule_is_restrictive(monkeypatch):
    policy = {
        "denied_tools": [],
        "approval_required_tools": [],
        "rules": [
            {
                "name": "block-search",
                "condition": {"field": "tool_name", "operator": "eq", "value": "web_search"},
                "action": "deny",
            }
        ],
    }
    checker, _ = _run_loader(monkeypatch, policy)
    assert checker.deny_all is False, "the load itself succeeded"
    assert policy_is_restrictive(checker) is True, "a stored deny rule must restrict the sandbox"


def test_query_is_scoped_to_the_actor_organization(monkeypatch):
    org = "org-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    _, seen = _run_loader(monkeypatch, {"denied_tools": [], "approval_required_tools": [], "rules": []}, org_id=org)
    stmt = seen.get("stmt")
    assert stmt is not None, "the loader never issued a query"
    compiled = str(stmt.compile())
    params = stmt.compile().params
    assert params.get("organization_id_1") == org, (
        f"the query must bind the actor's organization: params={params}"
    )
    assert "organization_id" in compiled, f"the query must filter on organization_id: {compiled}"
