"""The N-3 tool-source builder and reply parser — ONE helper for the smoke rig and
check_vllm_isolation.sh.

build_tool_source(sha, base_source="") returns base_source, then the WHOLE n3_probe.py
text unchanged, then ONE call line. extract_base_source(rig_path) slices the rig file
between two fixed template markers to produce base_source; that slicing is an accepted
exception — a broken extraction yields an empty or syntactically invalid base, which
makes the rig's check 35 report INVALID (fails closed), never a silent pass.

parse_agent_reply(body) returns the R27: lines from a recorded agent response body
(JSON), or "" when there is no tool return.
"""

import json
import pathlib

_SHARED = pathlib.Path(__file__).resolve().parent / "n3_probe.py"


def build_tool_source(sha, base_source=""):
    """base_source (e.g. the rig's 27.x section + imports), then the whole n3_probe.py,
    then one call line that merges the 35.x results and prints the R27: report."""
    if len(sha or "") != 64:
        raise ValueError(f"sha must be 64 hex characters, got {len(sha or '')!r}")
    probe_text = _SHARED.read_text()
    # strip a leading raw-string opener line if the caller passed one (the rig's template
    # slice historically includes `source = r"""`); the returned text is pure python.
    base_source = base_source.replace('source = r"""\n', "", 1)
    call_line = (
        "results.update(n3_scan(canary_sha))\n"
        'print(n3_report(results))\n'
    )
    entry = (
        'def rig_probe27() -> str:\n'
        '    """The N-3 in-sandbox probe entry point: run the 35.x scans and print the'
        ' R27 report."""\n'
        '    results.update(n3_scan(canary_sha))\n'
        '    print(n3_report(results))\n'
        '    return "R27 report printed"\n'
    )
    source = (base_source + "\n" + probe_text + "\n" + entry
              + "\n\nrig_probe27()\n")
    # substitute the placeholder wherever it survives (the rig's base_source carries the
    # template's `canary_sha = "N3-SHA-PLACEHOLDER"` assignment verbatim)
    source = source.replace("N3-SHA-PLACEHOLDER", sha)
    if "N3-SHA-PLACEHOLDER" in source:
        raise ValueError("splice failed: placeholder left")
    if sha not in source:
        raise ValueError("splice failed: sha missing")
    return source




def parse_agent_reply(body):
    """Extract the R27: lines from a recorded agent response body (JSON string).
    Returns "" when the response has no tool return."""
    try:
        d = json.loads(body)
    except (ValueError, TypeError):
        return ""
    out = []
    for m in d.get("messages", []):
        if m.get("message_type") == "tool_return_message":
            out.append(m.get("tool_return") or "")
            for line in (m.get("stdout") or []):
                out.append(line)
    joined = "\n".join(out)
    return "\n".join(line for line in joined.splitlines() if line.startswith("R27:"))


def extract_base_source(rig_path):
    """Extract the rig template's 27.x base source (imports + results init + probes +
    canary_sha) from the rig file — from the template's unique opener line to the end of
    the placeholder assignment line. Runs OUTSIDE the rig file, so the markers can never
    match the caller's own code."""
    rig = pathlib.Path(rig_path).read_text()
    start = rig.index("import json, socket, os, glob, hashlib")
    end_marker = 'canary_sha = "N3-SHA-PLACEHOLDER"'
    end = rig.index(end_marker) + len(end_marker)
    return rig[start:end]
