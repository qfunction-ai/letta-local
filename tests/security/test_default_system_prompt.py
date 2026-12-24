"""The default system prompt: who gets it, and what it reserves."""

import re

import pytest

from letta.prompts.system_prompts.letta_v1 import PROMPT
from letta.schemas.enums import AgentType
from letta.services.helpers.agent_manager_helper import derive_system_message


def test_an_agent_without_its_own_text_gets_the_default():
    assert derive_system_message(agent_type=AgentType.letta_v1_agent).strip() == PROMPT.strip()
    assert derive_system_message(agent_type=AgentType.letta_v1_agent, system="my own text") == "my own text"


def test_the_loop_still_gets_its_two_instructions():
    """Without them a model does not know how to go on or how to stop."""
    the_end = (
        "Continue executing and calling tools until the current task is complete or you need user input. "
        "To continue: call another tool. To yield control: end your response without calling a tool.\n"
        "Base instructions complete.\n</base_instructions>"
    )
    assert PROMPT.strip().endswith(the_end)


def test_the_text_survives_the_formatting_and_names_no_product():
    # the text goes through a formatter, and a brace would be a field
    assert not set("{}") & set(PROMPT)
    assert not re.search(r"letta|memgpt|limnal", PROMPT, re.IGNORECASE)


def test_no_memory_block_can_look_like_a_section_of_the_prompt():
    from letta.security.block_text import PROMPT_SECTION_NAMES, validate_block_label

    the_sections = set(re.findall(r"^<([a-z_]+)>$", PROMPT, re.MULTILINE))
    assert the_sections == PROMPT_SECTION_NAMES
    for a_section in the_sections:
        assert f"</{a_section}>" in PROMPT
        # the renderers remove a slash, and a model doesn't mind the case
        for a_label in (a_section, a_section.upper(), f"{a_section[:3]}/{a_section[3:]}", f"notes/{a_section}", f"{a_section}\n"):
            with pytest.raises(ValueError):
                validate_block_label(a_label)
    # words an app is likely to use for its own blocks stay free
    for a_label in ("evidence", "actions", "sensitive_data", "persona", "human", "system/human", "memory_notes"):
        validate_block_label(a_label)
