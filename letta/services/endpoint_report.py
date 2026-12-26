""" v0.16.42: a startup report of stored configs whose endpoint isn't server-configured.

Since this change, a request to such an endpoint is refused (KeyBindingRefused) instead of carrying a server key there.
This report tells the operator which rows will be refused and how to repair them. It rewrites nothing, and it
never logs an endpoint (a stored URL can carry credentials); only table names, counts and row ids.

  (v0.16.43): the verdicts follow the ACTUAL load/call paths.
- Agent model rows: the run-path loader REBUILDS the config from its handle on every load
  (validate_llm_config_routing -> get_llm_config_from_handle), so a stored stale endpoint with a
  valid handle is inert and is NOT reported. A row with NO handle is resolved at load by model +
  endpoint type and refused when there is no unique match — reported INFORMATIONALLY.
- Embedding rows (agents/sources/archives): the sync builder binds the STORED endpoint and
  resolve_api_key refuses a non-server-configured URL at call time, so "will be refused until
  repaired" is accurate — EXCEPT for a row whose handle prefix names a BYOK provider in the
  row's own organization: the identity path (the SSRF hole) serves that row its own key+URL, so it is
  skipped in _fetch (Python), using one providers query and the row's own organization_id; a
  BYOK-looking handle naming a provider in ANOTHER org does NOT match and stays reported.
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


def flagged(rows: Iterable[Tuple[str, object]], endpoint_key: str, agent_model: bool = False) -> List[str]:
    """Ids of rows whose stored endpoint is not what the load/call path would use.

    agent_model=True (the agents.llm_config row): the loader rebuilds from the handle on every
    run-path load, so a row WITH a handle is inert (its stored endpoint is never used) and is NOT
    reported; a row with NO handle is resolved at load by model + endpoint type and refused when
    there is no unique match — reported INFORMATIONALLY (the repair is a PATCH to a model handle).

    agent_model=False (the embedding rows): the sync builder binds the stored endpoint and
    resolve_api_key refuses a non-server-configured URL at call time. BYOK LLM configs (the only
    configs that carry provider_category) are skipped — their endpoint is the user's own provider.
    BYOK-embedding handles are skipped in _fetch (Python), using one providers query and the
    row's own organization_id — not here, because this function has no org context.
    """
    from letta.llm_api.key_binding import is_server_configured

    ids = []
    for row_id, value in rows:
        cfg = _config(value)
        if not cfg:
            continue
        if cfg.get("provider_category") == "byok":
            continue
        endpoint = cfg.get(endpoint_key)
        if not endpoint or is_server_configured(endpoint):
            continue
        if agent_model:
            # the handle decides at load; a handle-bearing row is never refused for its stored
            # endpoint (the loader rebuilds it). No handle = resolved at load, refused if there
            # is no unique match: informational.
            if cfg.get("handle"):
                continue
        ids.append(row_id)
    return ids


def report_lines(results) -> List[str]:
    """results: [(label, ids)] -> the warning lines (no endpoints, ids only)."""
    lines = []
    for label, ids in results:
        if not ids:
            continue
        sample = ", ".join(ids[:SAMPLE]) + (", ..." if len(ids) > SAMPLE else "")
        if label == "agent model":
            lines.append(
                f"endpoint report: {len(ids)} stored agent model config(s) have no handle and an endpoint that isn't "
                f"server-configured; the endpoint is resolved at load by model and endpoint type, and "
                f"refused if there is no unique match ({sample}). Repair: {REPAIR[label]}."
            )
        else:
            lines.append(
                f"endpoint report: {len(ids)} stored {label} config(s) point at an endpoint that isn't server-configured "
                f"and will be refused until repaired ({sample}). Repair: {REPAIR[label]}."
            )
    return lines


# the embedding tables get the BYOK-handle skip: a row whose handle prefix names a BYOK provider
# IN THE ROW'S OWN ORGANIZATION is served by the identity path and is not refused for
# its stored endpoint. Skipped in PYTHON (works on Postgres and SQLite — a split_part NOT EXISTS
# would raise on SQLite, the Theta default backend, and the caught exception would silence
# the whole report). Org-scoped via each row's own organization_id (: a handle naming a
# provider in ANOTHER org is not in this row's set and stays reported).
_PROVIDERS_BYOK_SQL = "SELECT name, organization_id FROM providers WHERE provider_category = 'byok' AND is_deleted = false"


def _is_byok_served(row_org, cfg, byok_set):
    """True when the row's handle prefix names a BYOK provider in the row's own org."""
    handle = (cfg or {}).get("handle") or ""
    if "/" not in handle or row_org is None:
        return False
    return (row_org, handle.split("/", 1)[0]) in byok_set


async def _fetch(table: str, column: str):
    from sqlalchemy import text

    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    async with db_registry.async_session() as session:
        if column == "embedding_config":
            byok_rows = await session.execute(text(_PROVIDERS_BYOK_SQL))
            byok_set = {(row[1], row[0]) for row in byok_rows.all()}
            result = await session.execute(
                text(f"SELECT id, {column}, organization_id FROM {table} WHERE {column} IS NOT NULL AND is_deleted = false")
            )
            return [
                (row[0], row[1]) for row in result.all() if not _is_byok_served(row[2], _config(row[1]), byok_set)
            ]
        result = await session.execute(text(f"SELECT id, {column} FROM {table} WHERE {column} IS NOT NULL AND is_deleted = false"))
        return [(row[0], row[1]) for row in result.all()]


async def report_unconfigured_endpoints(fetch=None) -> List[str]:
    """Count and log; returns the lines. Report-only: any failure (no DB yet, migration pending) is logged
    once and swallowed."""
    fetch = fetch or _fetch
    try:
        results = []
        for table, column, key, label in CHECKS:
            results.append((label, flagged(await fetch(table, column), key, agent_model=(table == "agents" and column == "llm_config"))))
    except Exception as exc:
        logger.warning(f"endpoint report skipped: {type(exc).__name__}")
        return []
    lines = report_lines(results)
    for line in lines:
        logger.warning(line)
    return lines
