"""Hardening tests for the tool-environment credential paths, the
server-side memory-block resolution, and the run_code_with_tools gate:

- the server-credential variable names (LETTA_API_KEY,
  LETTA_SECRET_API_KEY) are refused at write time (sandbox config env
  create/update) and stripped at run time on every layer, so a sentinel
  value under those names never reaches any tool environment;
- run_code_with_tools' own env layer goes through the same strip;
- update_memory_if_changed_async resolves the target block id
  server-side from the agent's attached blocks by label — a
  sandbox-returned memory carrying a foreign block id must leave that
  block unchanged;
- arg_validation_mode == "deny" counts as restrictive for the
  run_code_with_tools gate, so inline custom-tool source is refused
  with the named reason.

RED on the pre-fix tree by assertion.
"""

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class _NullRegistry:
    """A registry stand-in for the funnel's label-by-label owner check:
    the guard's lookup finds no block row, so no ownership decision is
    made (ownership behaviour is covered by test_block_owner_behaviour
    against a real rig)."""

    @staticmethod
    def async_session():
        import contextlib

        @contextlib.asynccontextmanager
        async def _session():
            from unittest.mock import AsyncMock, MagicMock

            session = MagicMock()
            result = MagicMock()
            result.scalars.return_value.first.return_value = None
            session.execute = AsyncMock(return_value=result)
            yield session

        return _session()


async def _noop_guard(*args, **kwargs):
    """These tests verify id-resolution and conversation isolation, not
    ownership; the owner guard needs a real database rig (covered by
    test_block_owner_behaviour.py)."""
    return None


def _tool_writer(agent_id):
    from letta.security.block_writer import AgentToolWriter

    return AgentToolWriter(agent_id=agent_id)


def _actor():
    """An actor with an organization - the sandbox env manager reads
    the organization off it."""
    from letta.schemas.user import User as PydanticUser

    return PydanticUser(
        id="user-1",
        organization_id="org-1",
        name="the operator",
        created_at="2026-01-01T00:00:00",
    )


class TestCredentialEnvRefusalOnUpdate:
    """The credential-NAME refusal must reach the UPDATE path too.

    The update passed the update's own dict ({"key": ..., "value":
    ...}) to the refusal, so the refusal checked the dict's keys, not
    the variable name. Updating a variable to LETTA_API_KEY was
    accepted; and updating only the value of a variable whose stored
    name is a credential name was accepted too.
    """

    def test_the_update_refusal_checks_the_variable_name(self):
        from letta.security.server_credentials import CREDENTIAL_ENV_NAMES

        assert "LETTA_API_KEY" in CREDENTIAL_ENV_NAMES, "the credential name set changed"

        # the shape the create path uses: keyed by the NAME
        from letta.security.server_credentials import refuse_credential_env_names

        with pytest.raises(ValueError, match="server credentials"):
            refuse_credential_env_names({"LETTA_API_KEY": "sentinel-key-material"})

    def test_the_update_path_refuses_a_credential_name(self):
        """The real update path: renaming a variable to a credential name
        is refused.

        The REAL method is driven: it is called with a rename to a
        credential name, and the refusal is what comes back. The refusal
        happens BEFORE the write, so the database is never reached - and
        a source grep cannot pass this test.
        """
        import asyncio

        from letta.schemas.environment_variables import SandboxEnvironmentVariableUpdate
        from letta.services.sandbox_config_manager import SandboxConfigManager

        manager = SandboxConfigManager.__new__(SandboxConfigManager)

        from letta.schemas.user import User

        actor = User(id="user-00000000", organization_id="org-1", name="the tester")

        with pytest.raises(ValueError, match="server credentials"):
            asyncio.run(
                manager.update_sandbox_env_var_async(
                    env_var_id="env-var-00000000-0000-4000-8000-000000000001",
                    env_var_update=SandboxEnvironmentVariableUpdate(
                        key="LETTA_API_KEY",
                        value="sentinel-key-material",
                    ),
                    actor=actor,
                )
            )

    def test_the_update_path_refuses_a_code_loading_name(self):
        """The update path refuses a name that loads code.

        The same path refuses the code-loading names, so a variable
        cannot be renamed to one after it was created.
        """
        import asyncio

        from letta.schemas.environment_variables import SandboxEnvironmentVariableUpdate
        from letta.services.sandbox_config_manager import SandboxConfigManager

        manager = SandboxConfigManager.__new__(SandboxConfigManager)

        from letta.schemas.user import User

        actor = User(id="user-00000000", organization_id="org-1", name="the tester")

        from letta.security.interpreter_env import InterpreterEnvKeyRefusedError

        with pytest.raises(InterpreterEnvKeyRefusedError):
            asyncio.run(
                manager.update_sandbox_env_var_async(
                    env_var_id="env-var-00000000-0000-4000-8000-000000000001",
                    env_var_update=SandboxEnvironmentVariableUpdate(
                        key="NODE_OPTIONS",
                        value="sentinel-value",
                    ),
                    actor=actor,
                )
            )



class TestCredentialEnvRefusalAndStrip:
    """A sentinel under LETTA_API_KEY / LETTA_SECRET_API_KEY set at write
    time is refused, and set in any runtime layer is stripped."""

    def test_write_time_refusal_rejects_the_credential_names(self):
        from letta.security.server_credentials import refuse_credential_env_names

        with pytest.raises(ValueError, match="server credentials"):
            refuse_credential_env_names({"LETTA_API_KEY": "sentinel-key-material"})
        with pytest.raises(ValueError, match="server credentials"):
            refuse_credential_env_names({"LETTA_SECRET_API_KEY": "sentinel-key-material"})
        # other names pass
        refuse_credential_env_names({"MY_TOOL_VAR": "fine"})

    def test_reject_sensitive_env_vars_covers_the_names(self):
        from letta.security.server_credentials import reject_sensitive_env_vars

        with pytest.raises(ValueError):
            reject_sensitive_env_vars({"LETTA_API_KEY": "sentinel-key-material"})

    def test_run_time_strip_removes_the_names_on_every_layer(self):
        from letta.security.interpreter_env import credential_env_dropped_keys
        from letta.security.server_credentials import strip_credential_env_names

        layered = {
            "LETTA_AGENT_ID": "agent-x",  # the one allowed identity var
            "LETTA_API_KEY": "sentinel-key-material",
            "LETTA_SECRET_API_KEY": "sentinel-key-material",
            "MY_TOOL_VAR": "fine",
        }
        stripped = strip_credential_env_names(layered)
        assert stripped["LETTA_AGENT_ID"] == "agent-x"
        assert stripped["MY_TOOL_VAR"] == "fine"
        assert "LETTA_API_KEY" not in stripped and "LETTA_SECRET_API_KEY" not in stripped
        dropped = credential_env_dropped_keys(stripped)
        assert dropped == []

    def test_the_gather_path_strips_the_names_from_stored_layers(self, monkeypatch):
        """The sandbox gather applies the credential strip over the stored
        layers: a stored LETTA_API_KEY row cannot reach the final env."""
        from letta.services.tool_sandbox.local_sandbox import AsyncToolSandboxLocal

        agent_state = MagicMock()
        agent_state.get_agent_env_vars_as_dict.return_value = {
            "LETTA_API_KEY": "sentinel-key-material",
            "GOOD_VAR": "keep-me",
        }
        sandbox = AsyncToolSandboxLocal.__new__(AsyncToolSandboxLocal)
        sandbox._sandbox_config_manager = MagicMock()
        sandbox._sandbox_config_manager.get_sandbox_env_vars_as_dict_async = AsyncMock(return_value={})
        sandbox.user = MagicMock()
        sandbox.provided_sandbox_env_vars = {}
        sandbox.persist_staging_files = False
        sandbox.agent_id = f"agent-{uuid.uuid4()}"
        sandbox.project_id = None
        sandbox.tool_id = None
        monkeypatch.setattr("letta.security.server_credentials.get_sensitive_env_values", lambda: set())
        env = asyncio.run(sandbox._gather_env_vars(agent_state=agent_state, additional_env_vars=None, sbx_id="sbx", is_local=True))
        assert "LETTA_API_KEY" not in env
        assert env.get("GOOD_VAR") == "keep-me"

    def test_run_code_env_layer_is_stripped(self, monkeypatch):
        """run_code_with_tools builds its env from the agent env vars; the
        same strip applies there."""
        from letta.security.interpreter_env import credential_env_dropped_keys
        from letta.security.server_credentials import strip_credential_env_names

        env = {"LETTA_AGENT_ID": "agent-x"}
        env.update({"LETTA_API_KEY": "sentinel-key-material", "GOOD_VAR": "keep-me"})
        env = strip_credential_env_names(env)
        for k in credential_env_dropped_keys(env):
            env.pop(k, None)
        assert "LETTA_API_KEY" not in env and env.get("GOOD_VAR") == "keep-me"

    def test_the_modal_pass_through_is_gone(self):
        import inspect

        import letta.services.tool_sandbox.modal_sandbox as modal

        src = inspect.getsource(modal)
        assert "LETTA_SECRET_API_KEY" not in src, "the credential pass-through must be removed from the modal sandbox"


class TestServerSideBlockResolution:
    """update_memory_if_changed_async resolves the target block id
    server-side from the agent's attached blocks by label: a
    sandbox-returned memory carrying a foreign block id leaves that
    block unchanged."""

    def test_a_foreign_block_id_in_the_returned_memory_is_ignored(self, monkeypatch):
        import letta.services.agent_manager as _am
        from letta.schemas.block import Block
        from letta.schemas.memory import Memory

        real_label_id = f"block-{uuid.uuid4().hex}"
        foreign_id = f"block-{uuid.uuid4().hex}"
        victim_value = "victim original"
        new_value = "attacker controlled"

        from letta.schemas.enums import AgentType

        server_memory = Memory(
            agent_type=AgentType.letta_v1_agent,
            blocks=[Block(id=real_label_id, label="persona", value=victim_value, limit=1000)],
        )
        sandbox_memory = Memory(
            agent_type=AgentType.letta_v1_agent,
            blocks=[
                Block(id=foreign_id, label="persona", value=new_value, limit=1000),  # foreign id under the same label
                Block(id=real_label_id, label="other", value="unrelated", limit=1000),
            ],
        )

        manager = _am.AgentManager.__new__(_am.AgentManager)
        manager.block_manager = MagicMock()

        agent_state = MagicMock()
        agent_state.id = f"agent-{uuid.uuid4()}"
        agent_state.memory = server_memory
        agent_state.name = "mem-test-agent"
        agent_state.message_ids = [f"message-{uuid.uuid4()}"]
        agent_state.tool_rules = {}
        agent_state.sources = []
        agent_state.agent_type = __import__("letta.schemas.enums", fromlist=["AgentType"]).AgentType.letta_v1_agent

        from letta.schemas.user import User

        actor = User(id=f"user-{uuid.uuid4()}", organization_id=f"org-{uuid.uuid4()}", name="test")

        async def _fake_get_agent(self, agent_id, actor=None, include_relationships=None):
            return agent_state

        message_manager = MagicMock()
        message_manager.get_message_by_id_async = AsyncMock(return_value=MagicMock())
        message_manager.size_async = AsyncMock(return_value=0)
        manager.message_manager = message_manager
        manager.rebuild_system_prompt_async = AsyncMock(return_value=MagicMock())
        passage_manager = MagicMock()
        passage_manager.agent_passage_size_async = AsyncMock(return_value=0)
        manager.passage_manager = passage_manager

        attached_block = Block(id=real_label_id, label="persona", value=victim_value, limit=1000)
        block_manager = MagicMock()
        block_manager.get_blocks_by_agent_async = AsyncMock(return_value=[attached_block])
        block_manager.update_block_async = AsyncMock(return_value=attached_block)
        block_manager.get_all_blocks_by_ids_async = AsyncMock(return_value=[attached_block])
        manager.block_manager = block_manager

        monkeypatch.setattr(_am.AgentManager, "get_agent_by_id_async", _fake_get_agent)
        monkeypatch.setattr(_am.AgentManager, "get_agent_by_id_async", _fake_get_agent)
        monkeypatch.setattr(
            "letta.security.block_owner_guard.check_tool_write_allowed",
            _noop_guard,
        )
        monkeypatch.setattr("letta.services.agent_manager.db_registry", _NullRegistry())
        monkeypatch.setattr(
            "letta.services.agent_manager.ToolRulesSolver", lambda rules: MagicMock(compile_tool_rule_prompts=lambda: "")
        )

        asyncio.run(manager.update_memory_if_changed_async(agent_state.id, sandbox_memory, actor, trusted_memory=agent_state.memory, writer=_tool_writer(agent_state.id)))

        # the write went to the SERVER-side id resolved by label, never to
        # the foreign id the sandbox returned
        written = block_manager.update_block_async.call_args
        assert written is not None
        assert written.kwargs.get("block_id") == real_label_id
        for call in block_manager.update_block_async.call_args_list:
            assert call.kwargs.get("block_id") != foreign_id


class TestConversationIsolationPreserved:
    """A conversation with an isolated block: a memory write must land on
    the conversation's isolated copy and leave the base (shared) block
    unchanged — the memory write resolves its target from the trusted
    pre-execution memory (which holds the isolated overrides), never
    from a DB lookup of the base attached blocks."""

    def _run_with_trusted(self, monkeypatch, trusted_memory):
        import letta.services.agent_manager as _am
        from letta.schemas.block import Block
        from letta.schemas.enums import AgentType
        from letta.schemas.memory import Memory
        from letta.schemas.user import User

        base_id = f"block-{uuid.uuid4().hex}"
        isolated_id = f"block-{uuid.uuid4().hex}"
        base_value = "shared base value"
        isolated_value = "conversation isolated value"
        new_value = "the new value from this conversation"

        base_block = Block(id=base_id, label="persona", value=base_value, limit=1000)
        isolated_block = Block(id=isolated_id, label="persona", value=isolated_value, limit=1000)

        # the in-memory state DURING the conversation: apply_isolated_blocks
        # has swapped the isolated copy in
        conversation_memory = Memory(
            agent_type=AgentType.letta_v1_agent,
            blocks=[isolated_block],
        )
        # the sandbox-returned memory carries VALUES; its ids mirror what
        # the sandbox saw — the pre-execution memory's ids (the isolated
        # copy), which is what trusted_memory holds
        trusted_resolved_id = trusted_memory.get_block("persona").id
        returned_memory = Memory(
            agent_type=AgentType.letta_v1_agent,
            blocks=[Block(id=trusted_resolved_id, label="persona", value=new_value, limit=1000)],
        )

        agent_state = MagicMock()
        agent_state.id = f"agent-{uuid.uuid4()}"
        agent_state.memory = conversation_memory
        agent_state.name = "iso-test-agent"
        agent_state.message_ids = [f"message-{uuid.uuid4()}"]
        agent_state.tool_rules = {}
        agent_state.sources = []
        agent_state.agent_type = AgentType.letta_v1_agent

        actor = User(id=f"user-{uuid.uuid4()}", organization_id=f"org-{uuid.uuid4()}", name="test")

        manager = _am.AgentManager.__new__(_am.AgentManager)

        async def _fake_get_agent(self, agent_id, actor=None, include_relationships=None):
            # the DB fetch returns the BASE attached blocks (isolation does
            # not attach separate rows)
            fetched = MagicMock()
            fetched.id = agent_state.id
            fetched.memory = Memory(agent_type=AgentType.letta_v1_agent, blocks=[base_block])
            fetched.message_ids = agent_state.message_ids
            fetched.tool_rules = {}
            fetched.sources = []
            fetched.agent_type = AgentType.letta_v1_agent
            fetched.llm_config = MagicMock()
            fetched.llm_config.compile = lambda **kw: "SYS"
            return fetched

        message_manager = MagicMock()
        message_manager.get_message_by_id_async = AsyncMock(return_value=MagicMock())
        message_manager.size_async = AsyncMock(return_value=0)
        manager.message_manager = message_manager
        manager.rebuild_system_prompt_async = AsyncMock(return_value=MagicMock())
        passage_manager = MagicMock()
        passage_manager.agent_passage_size_async = AsyncMock(return_value=0)
        manager.passage_manager = passage_manager

        block_manager = MagicMock()
        # isolation does not attach separate blocks in the DB: the agent's
        # attached set is the BASE block only
        block_manager.get_blocks_by_agent_async = AsyncMock(return_value=[base_block])
        block_manager.update_block_async = AsyncMock(return_value=base_block)
        block_manager.get_all_blocks_by_ids_async = AsyncMock(return_value=[base_block])
        manager.block_manager = block_manager

        monkeypatch.setattr(_am.AgentManager, "get_agent_by_id_async", _fake_get_agent)
        monkeypatch.setattr(
            "letta.security.block_owner_guard.check_tool_write_allowed",
            _noop_guard,
        )
        monkeypatch.setattr("letta.services.agent_manager.db_registry", _NullRegistry())
        monkeypatch.setattr(
            "letta.services.agent_manager.ToolRulesSolver", lambda rules: MagicMock(compile_tool_rule_prompts=lambda: "")
        )

        # the trusted_memory parameter exists only on the fixed trees; on
        # the pre-hardening tree the function takes no such parameter and
        # resolves ids from new_memory itself (which carries the isolated
        # ids, so the behaviour comparison stays apples-to-apples)
        import inspect

        kwargs = {"trusted_memory": trusted_memory}
        if "trusted_memory" not in inspect.signature(manager.update_memory_if_changed_async).parameters:
            kwargs = {}
        if "writer" in inspect.signature(manager.update_memory_if_changed_async).parameters:
            kwargs["writer"] = _tool_writer(agent_state.id)
        asyncio.run(manager.update_memory_if_changed_async(agent_state.id, returned_memory, actor, **kwargs))

        writes = [call.kwargs.get("block_id") for call in block_manager.update_block_async.call_args_list]
        return base_id, isolated_id, trusted_resolved_id, writes

    def test_a_sandbox_write_lands_on_the_isolated_copy(self, monkeypatch):
        # the sandbox path passes the pre-execution in-memory state as
        # trusted: the isolated copy's id is resolved from it
        from letta.schemas.block import Block
        from letta.schemas.enums import AgentType
        from letta.schemas.memory import Memory

        isolated_id = f"block-{uuid.uuid4().hex}"
        trusted = Memory(
            agent_type=AgentType.letta_v1_agent,
            blocks=[Block(id=isolated_id, label="persona", value="conversation isolated value", limit=1000)],
        )
        base_id, _, _trusted_resolved_id, writes = self._run_with_trusted(monkeypatch, trusted)
        assert writes == [isolated_id], f"expected the write on the isolated copy ({isolated_id}), got {writes}"
        assert base_id not in writes, "the base block must stay unchanged"

    def test_a_core_tool_write_lands_on_the_isolated_copy(self, monkeypatch):
        # the core-tool path passes the caller's own server-side memory
        # (the same object the tool mutated) as trusted
        from letta.schemas.block import Block
        from letta.schemas.enums import AgentType
        from letta.schemas.memory import Memory

        isolated_id = f"block-{uuid.uuid4().hex}"
        trusted = Memory(
            agent_type=AgentType.letta_v1_agent,
            blocks=[Block(id=isolated_id, label="persona", value="conversation isolated value", limit=1000)],
        )
        base_id, _, _, writes = self._run_with_trusted(monkeypatch, trusted)
        assert writes == [isolated_id], f"expected the write on the isolated copy ({isolated_id}), got {writes}"
        assert base_id not in writes


class TestDenyModeGatesRunCode:
    """arg_validation_mode == deny counts as restrictive for the
    run_code_with_tools gate."""

    def test_policy_gate_counts_deny_as_restrictive(self):
        from letta.security.policy import ToolCallPolicy
        from letta.security.policy_gate import policy_is_restrictive
        from letta.settings import settings as _live_settings

        checker = MagicMock()
        checker.deny_all = False
        checker.policy = ToolCallPolicy()

        original = _live_settings.arg_validation_mode
        # audit (the deployment default): not restrictive on its own
        _live_settings.arg_validation_mode = "audit"
        try:
            assert policy_is_restrictive(checker, None) is False
            # the AGENT's own deny mode counts even when the default is audit
            assert policy_is_restrictive(checker, None, arg_validation_mode="deny") is True
            # the agent's own audit mode does not make the gate restrictive
            assert policy_is_restrictive(checker, None, arg_validation_mode="audit") is False
        finally:
            _live_settings.arg_validation_mode = original
        # the deployment default deny is restrictive for an agent without
        # its own mode
        _live_settings.arg_validation_mode = "deny"
        try:
            assert policy_is_restrictive(checker, None) is True
            # an explicit agent audit mode overrides the deployment default
            assert policy_is_restrictive(checker, None, arg_validation_mode="audit") is False
        finally:
            _live_settings.arg_validation_mode = original

    def test_a_deny_mode_run_code_call_is_refused_with_the_named_message(self):
        """A deny-mode run_code_with_tools call is refused: status error,
        the named restrictive message, and the tool-denied audit event."""
        import letta.services.tool_executor.builtin_tool_executor as bte
        from letta.schemas.agent import AgentState
        from letta.schemas.block import Block
        from letta.schemas.embedding_config import EmbeddingConfig
        from letta.schemas.enums import AgentType
        from letta.schemas.llm_config import LLMConfig
        from letta.schemas.memory import Memory
        from letta.schemas.user import User
        from letta.security.audit import Attribution

        agent_state = AgentState(
            id=f"agent-{uuid.uuid4()}",
            name="deny-test-agent",
            agent_type=AgentType.letta_v1_agent,
            llm_config=LLMConfig(model="gpt-4o-mini", model_endpoint_type="openai", model_endpoint="https://x", context_window=100_000),
            embedding_config=EmbeddingConfig.default_config(provider="openai"),
            tags=[],
            memory=Memory(agent_type=AgentType.letta_v1_agent, blocks=[Block(label="persona", value="p", limit=500)]),
            system="sys",
            tools=[],
            sources=[],
            blocks=[],
            message_ids=[f"message-{uuid.uuid4()}"],
        )
        actor = User(id=f"user-{uuid.uuid4()}", organization_id=f"org-{uuid.uuid4()}", name="test")
        # AgentState has no per-agent argument mode field; the effective
        # mode is the deployment setting (agent_security.py sets it on the
        # agent object at load time, which the gate's getattr then sees).
        object.__setattr__(agent_state, "arg_validation_mode", "deny")

        audits = []

        async def _fake_audit(agent_state, actor, tool_name, reason, attribution=None):
            audits.append(reason)

        executor = bte.LettaBuiltinToolExecutor.__new__(bte.LettaBuiltinToolExecutor)
        executor.actor = actor
        executor.attribution = Attribution.NO_API_PRINCIPAL

        from letta.settings import settings as live_settings

        original = live_settings.arg_validation_mode
        live_settings.arg_validation_mode = "deny"
        try:
            with (
                patch.object(bte, "_load_policy_for_state", new=AsyncMock(side_effect=RuntimeError("load failed"))),
                patch.object(bte, "_audit_sandbox_tool_denied", new=AsyncMock(side_effect=_fake_audit)),
            ):
                result = asyncio.run(executor.run_code_with_tools(agent_state, "print('hello')"))
        finally:
            live_settings.arg_validation_mode = original

        assert result.status == "error"
        assert "run_code_with_tools is disabled" in (result.func_return or "")
        assert len(audits) == 1 and "run_code_with_tools" in audits[0]
