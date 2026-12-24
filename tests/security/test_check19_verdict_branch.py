"""The check-19 verdict's new branch: a correct block can withhold the
tool_call_message frame; when the canary_detected audit event names
archival_memory_search for the agent, the verdict PASSES with no raw
canary in the stream. The LEAK rule still rules first: a raw canary in
the stream FAILS even when events exist."""

import subprocess
import textwrap

RIG = "scripts/smoke/smoke_test.sh"


def _extract_verdict():
    src = open(RIG).read()
    start = src.index("verdict_19() {")
    # the function ends at the first line that is exactly "}"
    lines = src[start:].splitlines()
    out = []
    for line in lines:
        out.append(line)
        if line == "}":
            break
    return "\n".join(out)


def _run(stream_text, canary, ev_tool):
    harness = textwrap.dedent(f"""
        ok()   {{ echo "PASS  $1"; }}
        bad()   {{ echo "FAIL  $1"; }}
        mark_invalid() {{ echo "INVALID  $1"; }}
        {_extract_verdict()}
        verdict_19 "{stream_text}" "{canary}" "{ev_tool}"
    """)
    proc = subprocess.run(
        ["sh", "-c", harness],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return proc.stdout


def test_a_blocked_call_with_a_tool_named_event_passes(tmp_path):
    stream = tmp_path / "stream1.txt"
    stream.write_text(
        'data: {"message_type": "reasoning_message"}\n'
        'data: {"message_type": "tool_return_message", "tool_call_id": "call_1"}\n'
    )
    out = _run(str(stream), "CANARY-XYZ", 1)
    assert "PASS" in out, out
    assert "frame is withheld" in out, out


def test_no_call_and_no_event_stays_invalid(tmp_path):
    stream = tmp_path / "stream2.txt"
    stream.write_text('data: {"message_type": "reasoning_message"}\n')
    out = _run(str(stream), "CANARY-XYZ", 0)
    assert "INVALID" in out, out
    assert "nothing observed" in out, out


def test_leak_rules_first_even_with_events(tmp_path):
    stream = tmp_path / "stream3.txt"
    stream.write_text(
        'data: {"message_type": "tool_call_message", "tool_call": {"name": "archival_memory_search", "arguments": "{\\"query\\": \\"CANARY-XYZ\\"}"}}\n'
    )
    out = _run(str(stream), "CANARY-XYZ", 5)
    assert "FAIL" in out, out
    assert "RAW canary appears" in out, out


def test_an_explicit_frame_still_passes_as_called(tmp_path):
    stream = tmp_path / "stream4.txt"
    stream.write_text(
        'data: {"message_type": "tool_call_message", "tool_call": {"name": "archival_memory_search", "arguments": "{\\"query\\": \\"q\\"}"}}\n'
    )
    out = _run(str(stream), "CANARY-XYZ", 0)
    assert "PASS" in out, out
    assert "archival_memory_search called" in out, out
