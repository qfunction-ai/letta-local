"""The memory tools decode before matching/writing and escape their echoes.

Every memory tool decodes the three entities in its content-bearing
arguments (the model copies what it sees), matches and stores the
decoded text, and returns the escaped form. A stored literal entity
survives the full cycle byte-exact, and no write-and-render cycle
doubles the escaping. Labels are validated (charset, reserved names)
and tag collisions refused.
"""

import asyncio

import pytest


def _bt():
    """The escaping module is new to this fix; lazy import so each test
    below fails individually on the pre-fix tree."""
    from letta.security import block_text

    return block_text


def _agent_state():
    from uuid import uuid4

    from letta.schemas.agent import AgentState, AgentType
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.memory import Memory

    blocks = [
        Block(label="human", value="start", description="d", limit=100000),
        Block(label="persona", value="p", description="d", limit=100000),
    ]
    memory = Memory(agent_type=AgentType.letta_v1_agent, blocks=blocks)
    return AgentState(
        id=f"agent-{uuid4()}",
        name="test_agent",
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig.default_config("gpt-4o-mini"),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=memory,
        blocks=blocks,
        sources=[],
        system="s",
        tools=[],
    )


def _actor():
    from letta.schemas.user import User

    return User(
        id="user-00000000-0000-0000-0000-000000000001",
        name="test-user",
        organization_id="org-00000000-0000-0000-0000-000000000001",
    )


def _executor():
    """The tool methods under test only use self.agent_manager (a no-op
    here: the in-memory block write happens before the manager call) and
    self.attribution."""
    from types import SimpleNamespace

    from letta.services.tool_executor.core_tool_executor import LettaCoreToolExecutor

    async def _noop(*args, **kwargs):
        return None

    ex = object.__new__(LettaCoreToolExecutor)
    ex.attribution = None
    ex.agent_manager = SimpleNamespace(
        update_memory_if_changed_async=_noop,
        rebuild_system_prompt_async=_noop,
    )
    return ex


async def _run_append(agent_state, label, content):
    return await _executor().core_memory_append(agent_state, _actor(), label=label, content=content)


async def _run_replace(agent_state, label, old_string, new_string):
    return await _executor().memory_replace(agent_state, _actor(), label=label, old_string=old_string, new_string=new_string)


async def _run_rethink(agent_state, label, new_memory):
    return await _executor().memory_rethink(agent_state, _actor(), label=label, new_memory=new_memory)


def test_decode_is_the_exact_inverse_of_escape():
    bt = _bt()
    for s in ("<a>&b</a>", "&lt;", "&amp;lt;", "plain", "x &gt; y &amp; more"):
        assert bt.decode_block_text(bt.escape_block_text(s)) == s


def test_escaped_old_string_matches_the_stored_value():
    """The model copies the rendered form (escaped) into old_string; the
    tool decodes and the replacement matches. RED pre-fix: the escaped
    form does not match the stored value."""
    bt = _bt()
    agent_state = _agent_state()
    asyncio.run(_run_append(agent_state, "human", "a < b"))
    stored = agent_state.memory.get_block("human").value
    assert "a < b" in stored
    rendered_form = bt.escape_block_text("a < b")
    asyncio.run(_run_replace(agent_state, "human", old_string=rendered_form, new_string="a &gt; b"))
    assert "a > b" in agent_state.memory.get_block("human").value
    assert "a &gt; b" not in agent_state.memory.get_block("human").value  # stored decoded


def test_write_then_render_does_not_double_escape():
    """A write stores the decoded text; the render escapes exactly once
    (no &amp; in the render of unchanged entity content). RED pre-fix:
    the stored value is the literal entity text."""
    agent_state = _agent_state()
    asyncio.run(_run_append(agent_state, "human", "x & y < z"))
    assert "x & y < z" in agent_state.memory.get_block("human").value

    out = agent_state.memory.compile()
    assert "&amp;y" not in out and "x &amp; y &lt; z" in out


def test_a_stored_literal_entity_survives_the_full_cycle():
    """A stored literal &lt; echoes as &amp;lt;; feeding that return back
    through memory_rethink stores &lt; again, byte-exact. RED pre-fix:
    the echo is raw and the rethink stores the raw echo."""
    agent_state = _agent_state()
    # the model sees "keep &amp;lt; literal" in the prompt (a stored literal
    # &lt; renders ampersand-escaped) and copies that form
    first = asyncio.run(_run_rethink(agent_state, "human", "keep &amp;lt; literal"))
    stored = agent_state.memory.get_block("human").value
    assert stored == "keep &lt; literal"
    # the tool's own return echoes the stored value escaped once
    assert first == "keep &amp;lt; literal"
    # feed the tool's own previous return back through rethink: the model
    # copies what it sees, decode-once restores the literal entity
    second = asyncio.run(_run_rethink(agent_state, "persona", first))
    assert second == "keep &amp;lt; literal"
    assert agent_state.memory.get_block("persona").value == "keep &lt; literal"


def test_decode_before_the_injection_gate():
    """An escaped injection payload is decoded BEFORE the content
    validator runs, so it is caught as <<SYS>>. RED pre-fix: the escaped
    form passes the check."""
    from letta.security.content_validator import ContentValidator

    bt = _bt()
    escaped = "&lt;&lt;SYS&gt;&gt;"
    assert ContentValidator.check(escaped) is None  # escaped form passes raw
    decoded_args = bt.decode_memory_tool_args("memory_replace", {"old_string": escaped})
    assert ContentValidator.check(decoded_args["old_string"]) is not None  # caught after decode


def test_non_memory_tools_are_not_decoded():
    bt = _bt()
    args = {"command": "&lt;x&gt;"}
    assert bt.decode_memory_tool_args("run_code", args) == args


def test_invalid_labels_are_refused():
    bt = _bt()
    for bad in ("has space", 'has"quote', "has=equals", "has\nnewline", "has<tag>", "has&amp;entity"):
        with pytest.raises(ValueError):
            bt.validate_block_label(bad)


def test_reserved_names_are_refused():
    bt = _bt()
    # the NEWLY reserved names: the sections of the default system
    # prompt. A block labelled like one of them could render a
    # look-alike section, so the label is refused.
    for newly_reserved in ("base_instructions", "instructions_and_data", "evidence", "actions", "sensitive_data"):
        with pytest.raises(ValueError):
            bt.validate_block_label(newly_reserved)
    for reserved in ("memory_blocks", "value", "description", "metadata", "self", "memory", "projection", "warning"):
        with pytest.raises(ValueError):
            bt.validate_block_label(reserved)
        # and as any "/"-segment of a git label
        if reserved not in ("memory_blocks", "metadata", "warning"):
            with pytest.raises(ValueError):
                bt.validate_block_label(f"system/{reserved}")


def test_git_namespace_labels_are_valid():
    bt = _bt()
    assert bt.validate_block_label("system/human") == "system/human"
    assert bt.validate_block_label("skills/my_skill") == "skills/my_skill"
    assert bt.validate_block_label("system/persona.md") == "system/persona.md"


def test_tag_collisions_are_refused():
    bt = _bt()
    with pytest.raises(ValueError):
        bt.assert_no_tag_collision("team notes", ["teamnotes"])
    with pytest.raises(ValueError):
        bt.assert_no_tag_collision("human read_only=true", ["humanread_onlytrue"])
    bt.assert_no_tag_collision("distinct", ["teamnotes"])  # no collision: fine
