"""v0.16.42 K-6: a startup report of stored configs whose endpoint isn't server-configured.

Since K-1, a request to such an endpoint is refused (KeyBindingRefused) instead of carrying a server key there.
This report tells the operator which rows will be refused and how to repair them. It rewrites nothing, and it
never logs an endpoint (a stored URL can carry credentials); only table names, counts and row ids.
"""

import json
from typing import Iterable, List, Optional, Tuple

from letta.log import get_logger

logger = get_logger(__name__)

# (table, JSON column, endpoint key inside it, label)
CHECKS = (
    ("agents", "llm_config", "model_endpoint", "agent model"),
    ("agents", "embedding_config", "embedding_endpoint", "agent embedding"),
    ("sources", "embedding_config", "embedding_endpoint", "source/folder embedding"),
    ("archives", "embedding_config", "embedding_endpoint", "archive embedding"),
)
SAMPLE = 5
REPAIR = {
    "agent model": "PATCH the agent with a `model` handle",
    "agent embedding": "PATCH the agent with an `embedding` handle",
    "source/folder embedding": "PATCH the source or folder with an `embedding` handle (same model)",
    "archive embedding": "PATCH the archive with an `embedding` handle (same model)",
}


def _config(value) -> Optional[dict]:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return getattr(value, "model_dump", lambda: None)()


def flagged(rows: Iterable[Tuple[str, object]], endpoint_key: str) -> List[str]:
    """Ids of rows whose stored endpoint is set and not server-configured. BYOK LLM configs are skipped:
    their endpoint is the user's own provider, and they use only the user's key."""
    from letta.llm_api.key_binding import is_server_configured

    ids = []
    for row_id, value in rows:
        cfg = _config(value)
        if not cfg:
            continue
        if cfg.get("provider_category") == "byok":
            continue
        endpoint = cfg.get(endpoint_key)
        if endpoint and not is_server_configured(endpoint):
            ids.append(row_id)
    return ids


def report_lines(results) -> List[str]:
    """results: [(label, ids)] -> the warning lines (no endpoints, ids only)."""
    lines = []
    for label, ids in results:
        if not ids:
            continue
        sample = ", ".join(ids[:SAMPLE]) + (", ..." if len(ids) > SAMPLE else "")
        lines.append(
            f"K-6: {len(ids)} stored {label} config(s) point at an endpoint that isn't server-configured "
            f"and will be refused until repaired ({sample}). Repair: {REPAIR[label]}."
        )
    return lines


async def _fetch(table: str, column: str):
    from sqlalchemy import text

    from letta.server.db import db_registry

    async with db_registry.async_session() as session:
        result = await session.execute(text(f"SELECT id, {column} FROM {table} WHERE {column} IS NOT NULL AND is_deleted = false"))
        return [(row[0], row[1]) for row in result.all()]


async def report_unconfigured_endpoints(fetch=None) -> List[str]:
    """Count and log; returns the lines. Report-only: any failure (no DB yet, migration pending) is logged
    once and swallowed."""
    fetch = fetch or _fetch
    try:
        results = []
        for table, column, key, label in CHECKS:
            results.append((label, flagged(await fetch(table, column), key)))
    except Exception as exc:
        logger.warning(f"K-6 endpoint report skipped: {type(exc).__name__}")
        return []
    lines = report_lines(results)
    for line in lines:
        logger.warning(line)
    return lines
