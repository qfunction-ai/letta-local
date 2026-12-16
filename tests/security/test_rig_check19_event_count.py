"""Rig check 19's event-count lines pass the agent id into the container.

The count queries run inside the container via `docker compose exec sh -c`.
The host's single-quoted segment hands the container the literal
${R19_AGENT_ID} unless it is passed explicitly, so the query would
silently count agent_id = '' and print 0 whatever happened (the same
class as the 36.4/36.5 header bug). Each counter line must carry `-e
R19_AGENT_ID=`. The three counters: the typed canary count, the untyped
count, and the tool-named count the verdict consumes.
"""

import pathlib

RIG = pathlib.Path(__file__).resolve().parents[2] / "scripts/smoke/smoke_test.sh"


def test_check19_event_query_passes_the_agent_id():
    text = RIG.read_text()
    start = text.index("R19_EVENTS_CANARY=")
    end = text.index("check 19 frames carrying the raw canary", start)
    block = text[start:end]
    assert "-e R19_AGENT_ID=\"${R19_AGENT_ID}\"" in block, (
        "check 19's event counts must pass the agent id explicitly with exec -e"
    )
    # all three counters (the typed canary count, the untyped count, and
    # the tool-named count the verdict consumes) carry it
    assert block.count("-e R19_AGENT_ID=") == 3, "each counter passes the id"
    # the counters run before the verdict consumes the tool-named count
    assert block.index("R19_EVENTS_TOOL=") < block.index("verdict_19 \"${R19_FILE}\"")
    # the untyped count exists and the UNREADABLE branch names the cause
    assert "SELECT count(*) FROM security_events WHERE agent_id" in block
    assert "UNREADABLE (id not substituted)" in block
    # the verdict receives the tool-named count as its third argument
    verdict_line = [l for l in block.splitlines() if l.strip().startswith("verdict_19 ")][0]
    assert '"${R19_EVENTS_TOOL}"' in verdict_line, verdict_line
