"""What the README promises, checked against the code."""

import json
import re
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
README = (_REPO / "README.md").read_text()


def _the_block(the_heading, the_language):
    the_section = README.split(f"\n{the_heading}\n", 1)[1]
    return the_section.split(f"```{the_language}\n", 1)[1].split("```", 1)[0]


@pytest.mark.parametrize(
    "the_tool, the_arguments, the_action",
    [
        ("database_query", {"sql": "drop table users"}, "deny"),
        ("database_query", {"sql": "DELETE FROM users"}, "deny"),
        ("database_query", {"sql": "select * from users"}, "allow"),
        ("send_email", {"to": "a@example.com"}, "require_approval"),
        ("web_search", {"query": "our Confidential plans"}, "deny"),
        ("web_search", {"query": "the weather"}, "allow"),
    ],
)
def test_the_example_policy_does_what_the_readme_says(the_tool, the_arguments, the_action):
    from letta.security.policy import PolicyChecker
    from letta.server.rest_api.routers.v1.agent_policies import ToolCallPolicyRequest, _to_policy

    the_policy = _to_policy(ToolCallPolicyRequest(**json.loads(_the_block("## Policies", "json"))))
    the_decision = PolicyChecker(the_policy).check(the_tool, {"tool_name": the_tool, "tool_args": the_arguments, "tool_call_count": 0})
    assert the_decision.action.value == the_action, the_decision


def test_every_setting_in_the_readme_is_read_by_the_code():
    the_names = set(re.findall(r"`((?:LETTA|TOOL|MCP|OPENAI|OLLAMA|VLLM|SGLANG|LMSTUDIO|ACCEPTABLE|LOCAL)_[A-Z0-9_]+)(?:=[^`]*)?`", README))
    assert len(the_names) > 25
    the_code = "\n".join(a_file.read_text() for a_file in [*(_REPO / "letta").rglob("*.py"), *(_REPO / "letta").rglob("*.sh")]).lower()
    # the tests' own database
    the_names.discard("LETTA_TEST_PG" + "_URI")
    # Ollama reads this one itself
    the_names.discard("OLLAMA_HOST")
    # a setting is read under its own name, or as a field without the prefix
    the_unknown = [a_name for a_name in the_names if a_name.lower() not in the_code and not re.search(rf"\b{_the_field(a_name)}\s*:", the_code)]
    assert not the_unknown


def _the_field(the_name):
    the_name = the_name.lower().removeprefix("letta_")
    return the_name.removeprefix("telemetry_")


def _the_anchors(the_text):
    return {re.sub(r"[^a-z0-9 _-]", "", a_heading.lower()).replace(" ", "-") for a_heading in re.findall(r"^#+ (.+)$", the_text, re.MULTILINE)}


def test_every_link_inside_the_repository_leads_somewhere():
    the_anchors = _the_anchors(README)
    for a_target in re.findall(r"\]\(([^)]+)\)", README):
        if a_target.startswith("#"):
            assert a_target[1:] in the_anchors, a_target
        elif not a_target.startswith("http"):
            a_file, _, an_anchor = a_target.partition("#")
            assert (_REPO / a_file).exists(), a_target
            assert not an_anchor or an_anchor in _the_anchors((_REPO / a_file).read_text()), a_target
