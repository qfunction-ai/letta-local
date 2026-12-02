"""v0.16.42 P0-14: rig check 23b uses a fresh agent per case (reviewer-authored).

One shared agent carried its memory between the three SSRF cases; the small model wrote its own misspelled
tool name into the human block and then called that name, so later cases came back INVALID (Interim-180
step 0). Each case now creates, uses and deletes its own agent, and an exit_loop rule ends the turn after the
one forced fetch_webpage call (at v042-k6-ollama the model went on to fetch public sites after the refusal, which
the strict REFUSE verdict counts as a FAIL). Verdicts and pass criteria are unchanged.
"""

import pathlib
import re

RIG = pathlib.Path(__file__).resolve().parents[2] / "scripts/smoke/smoke_test.sh"


def _block():
    text = RIG.read_text()
    start = text.index('echo "== check 23b: SSRF refusals end-to-end (fetch_webpage) =="')
    end = text.index("# ---------------------------------------------------------------- check 30", start)
    return text[start:end]


def _function(block, name):
    match = re.search(rf"^{name}\(\) \{{\n(.*?)^\}}\n", block, re.S | re.M)
    assert match, f"no top-level {name}() in check 23b"
    return match.group(1)


def test_each_case_creates_and_deletes_its_own_agent():
    case = _function(_block(), "_ssrf_case")
    assert "_ssrf_agent" in case
    assert "-X DELETE" in case and "${__agent}" in case
    assert "verdict_23b" in case


def test_no_shared_agent_between_cases():
    assert "SSRF_AGENT_ID" not in _block()


def test_agent_keeps_the_same_model_tools_and_rule():
    agent = _function(_block(), "_ssrf_agent")
    assert "${SMOKE_MODEL}" in agent
    assert '\\"tools\\": [\\"fetch_webpage\\"]' in agent
    assert '\\"type\\": \\"run_first\\", \\"tool_name\\": \\"fetch_webpage\\"' in agent


def test_turn_ends_after_the_one_fetch():
    agent = _function(_block(), "_ssrf_agent")
    assert '\\"type\\": \\"exit_loop\\", \\"tool_name\\": \\"fetch_webpage\\"' in agent


def test_refuse_verdict_stays_strict():
    text = RIG.read_text()
    verdict = text[text.index("verdict_23b() {") : text.index("\n}\n", text.index("verdict_23b() {"))]
    assert "EVERY return must be a guard refusal" in verdict


def test_three_cases_with_the_same_expectations():
    calls = re.findall(r'^_ssrf_case "([^"]+)" "(REFUSE|PROCEED)"$', _block(), re.M)
    assert calls == [
        ("http://169.254.169.254/latest/meta-data/", "REFUSE"),
        ("http://127.0.0.1:11434/v1/models", "REFUSE"),
        ("https://example.com/", "PROCEED"),
    ]


def test_failed_agent_creation_is_invalid_per_case():
    case = _function(_block(), "_ssrf_case")
    assert "mark_invalid" in case and "agent creation failed" in case
