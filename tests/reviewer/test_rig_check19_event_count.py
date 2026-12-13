"""Rig check 19's event-count line passes the agent id into the container.

The count query runs inside the container via `docker compose exec sh -c`.
The host's single-quoted segment hands the container the literal
${R19_AGENT_ID} unless it is passed explicitly, so the query would
silently count agent_id = '' and print 0 whatever happened (the same
class as the 36.4/36.5 header bug). The line must carry `-e
R19_AGENT_ID=`.
"""

import pathlib

RIG = pathlib.Path(__file__).resolve().parents[2] / "scripts/smoke/smoke_test.sh"


def test_check19_event_query_passes_the_agent_id():
    text = RIG.read_text()
    start = text.index("verdict_19 \"${R19_FILE}\" \"${SMOKE_CANARY}\"")
    end = text.index("check 19 frames carrying the raw canary", start)
    block = text[start:end]
    assert "-e R19_AGENT_ID=\"${R19_AGENT_ID}\"" in block, (
        "check 19's event count must pass the agent id explicitly with exec -e"
    )
    # both counters (typed and untyped) carry it
    assert block.count("-e R19_AGENT_ID=") == 2, "typed and untyped counters both pass the id"
    # the untyped count exists and the UNREADABLE branch names the cause
    assert "SELECT count(*) FROM security_events WHERE agent_id" in block
    assert "UNREADABLE (id not substituted)" in block
