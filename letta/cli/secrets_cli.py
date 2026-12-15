"""v0.16.40 (E-1): `letta secrets reencrypt` — re-encrypt plaintext secrets.

One-off admin command for installs that ran without LETTA_ENCRYPTION_KEY and
later set one. Without it, legacy rows stay plaintext forever: the write path
reuses stored values, and nothing migrates the columns.

Classes (dry run):
  unmarked-encrypted  decrypts with the current key — to be MARKED
  plaintext           decrypt fails, not base64-looking — to be ENCRYPTED and marked
  ambiguous           decrypt fails, looks like base64 — legacy high-entropy
                      plaintext OR ciphertext from a different key; blocks
                      --apply unless --treat-ambiguous-as-plaintext + --yes

`--apply` rewrites plaintext AND unmarked-encrypted rows (one transaction per
table), re-reads each row to confirm round-trip before committing, and is
idempotent. Identifies rows by table, column, and row ID only — no value or
fragment is ever printed or logged.

Run inside the container: docker exec <container> letta secrets reencrypt
"""

import asyncio
from enum import Enum

import typer

from letta.helpers.crypto_utils import ENCRYPTION_MARKER, CryptoUtils
from letta.log import get_logger
from letta.server.db import db_registry

logger = get_logger(__name__)

secrets_app = typer.Typer(help="Admin commands for stored secrets (E-1).")

# Table -> encrypted columns. v0.16.40 E-1 inventory (verified against letta/orm).
SECRET_TABLES: dict[str, list[tuple[str, str]]] = {
    # table name -> [(ORM attribute, column name)]
    "agent_environment_variables": [("value_enc", "value_enc")],
    "sandbox_environment_variables": [("value_enc", "value_enc")],
    "providers": [("api_key_enc", "api_key_enc"), ("access_key_enc", "access_key_enc")],
    "mcp_server": [("token_enc", "token_enc"), ("custom_headers_enc", "custom_headers_enc")],
    "mcp_oauth": [
        ("authorization_code_enc", "authorization_code_enc"),
        ("access_token_enc", "access_token_enc"),
        ("refresh_token_enc", "refresh_token_enc"),
        ("client_secret_enc", "client_secret_enc"),
    ],
}


# v0.16.43 DS-1 (review A-3): legacy plaintext columns beside the encrypted ones.
# (table, legacy column, encrypted column, kind): "text" clears to NULL, "json" holds a dict (custom headers,
# encrypted as its JSON text) and clears to NULL, "notnull_text" is a NOT NULL column that clears to ''.
LEGACY_COLUMNS: list[tuple[str, str, str, str]] = [
    ("mcp_server", "token", "token_enc", "text"),
    ("mcp_server", "custom_headers", "custom_headers_enc", "json"),
    ("mcp_oauth", "authorization_code", "authorization_code_enc", "text"),
    ("mcp_oauth", "access_token", "access_token_enc", "text"),
    ("mcp_oauth", "refresh_token", "refresh_token_enc", "text"),
    ("mcp_oauth", "client_secret", "client_secret_enc", "text"),
    ("providers", "api_key", "api_key_enc", "text"),
    ("providers", "access_key", "access_key_enc", "text"),
    ("sandbox_environment_variables", "value", "value_enc", "notnull_text"),
    ("agent_environment_variables", "value", "value_enc", "notnull_text"),
]


def legacy_present_sql(table: str, legacy: str, kind: str) -> str:
    """The SQL predicate for "a legacy plaintext value is stored".

    One predicate for the scan, the counts and the startup report, so
    they always agree. For JSON columns the JSON value `null` is NOT
    plaintext (it decodes to SQL NULL semantics), but it is stored as a
    non-NULL value: exclude it explicitly (K). On Postgres a JSON-typed
    read can even hand back Python None for a JSON null, so the scan's
    Python-side check below must agree — hence the belt-and-braces in
    legacy_action."""
    if kind == "json":
        return f"{legacy} IS NOT NULL AND CAST({legacy} AS TEXT) <> 'null'"
    return f"{legacy} IS NOT NULL"


def legacy_action(kind: str, legacy_value, enc_value):
    """What reencrypt does with a legacy value: "clear" (the encrypted column has it AND it decrypts
    under the current key), "move" (encrypt it into the encrypted column, then clear), "kept" (an
    encrypted copy exists but does not verify — the legacy plaintext is the only readable copy, so
    both stay and the row is counted as kept), or None (nothing stored)."""
    if legacy_value is None or legacy_value == "":
        return None
    # K: a JSON null decodes to "no headers" — the same as SQL NULL, and
    # the SQL predicate already excludes such rows (belt and braces).
    if kind == "json" and legacy_value == "null":
        return None
    if enc_value is None:
        return "move"
    enc_text = enc_value if isinstance(enc_value, str) else legacy_plaintext(kind, enc_value)
    try:
        CryptoUtils.decrypt(enc_text)
    except Exception:
        # a corrupt value or one written under another key: destroying
        # the legacy copy would destroy the only readable one
        return "kept"
    return "clear"


def legacy_plaintext(kind: str, legacy_value) -> str:
    """The plaintext the readers expect in the encrypted column (custom headers: their JSON text)."""
    if kind == "json" and not isinstance(legacy_value, str):
        import json

        return json.dumps(legacy_value)
    return str(legacy_value)


def legacy_cleared(kind: str):
    return "" if kind == "notnull_text" else None


async def _legacy_rows():
    """Yield (table, legacy, enc, kind, row_id, legacy_value, enc_value, action) for each legacy value stored."""
    from sqlalchemy import text

    async with db_registry.async_session() as session:
        for table, legacy, enc, kind in LEGACY_COLUMNS:
            result = await session.execute(
                text(f"SELECT id, {legacy}, {enc} FROM {table} WHERE {legacy_present_sql(table, legacy, kind)}")
            )
            for row_id, legacy_value, enc_value in result.all():
                action = legacy_action(kind, legacy_value, enc_value)
                if action:
                    yield table, legacy, enc, kind, row_id, legacy_value, enc_value, action


async def _legacy_counts() -> dict:
    counts = {"clear": 0, "move": 0, "kept": 0}
    async for *_rest, action in _legacy_rows():
        counts[action] += 1
    return counts


async def _apply_legacy(skipped: list | None = None, progress=None) -> bool:
    """Move legacy-only plaintext into the encrypted column (encrypted, marked, round-trip checked) and clear
    every legacy copy. Batches of APPLY_BATCH per transaction; every touched row is re-read after the commit.
    Never prints values.

    A-8: each UPDATE also checks the row is still in the state the scan saw (encrypted column empty for a move,
    set for a clear; the same legacy text). A row the API changed meanwhile matches nothing, is left alone, and
    is reported in `skipped`."""
    from sqlalchemy import text

    skipped = skipped if skipped is not None else []
    work: dict[str, list] = {}
    async for table, legacy, enc, kind, row_id, legacy_value, enc_value, action in _legacy_rows():
        if action == "kept":
            # the encrypted copy does not verify: both values stay
            # untouched, and the row is reported as kept
            continue
        work.setdefault(table, []).append((legacy, enc, kind, row_id, legacy_value, action))
    changed = False
    # K: clear JSON-null residue without moving it — the JSON value
    # `null` is not plaintext; it is set to SQL NULL, nothing is
    # encrypted, `*_enc` is untouched. Idempotent, and it is not counted
    # as a warning (the shared predicate already excludes these rows
    # from the scan/counts).
    async with db_registry.async_session() as session:
        for table, legacy, enc, kind in LEGACY_COLUMNS:
            if kind != "json":
                continue
            result = await session.execute(
                text(
                    f"UPDATE {table} SET {legacy} = NULL "
                    f"WHERE {legacy} IS NOT NULL AND CAST({legacy} AS TEXT) = 'null'"
                )
            )
            if result.rowcount:
                changed = True
        await session.commit()
    for table, rows in work.items():
        done = []
        for batch in _batches(rows):
            async with db_registry.async_session() as session:
                async with session.begin():
                    for legacy, enc, kind, row_id, legacy_value, action in batch:
                        cleared = legacy_cleared(kind)
                        # JSON has no equality operator on Postgres: a JSON row is matched on its state only.
                        same = "" if kind == "json" else f" AND {legacy} = :old"
                        params = {"c": cleared, "id": row_id}
                        if kind != "json":
                            params["old"] = legacy_value
                        if action == "move":
                            plain = legacy_plaintext(kind, legacy_value)
                            new_value = CryptoUtils.encrypt(plain)
                            if not new_value.startswith(ENCRYPTION_MARKER) or CryptoUtils.decrypt(new_value) != plain:
                                typer.echo(f"::error::round-trip failed for {table}.{legacy} id={row_id}")
                                raise typer.Exit(1)
                            result = await session.execute(
                                text(f"UPDATE {table} SET {enc} = :v, {legacy} = :c WHERE id = :id AND {enc} IS NULL{same}"),
                                {**params, "v": new_value},
                            )
                        else:
                            result = await session.execute(
                                text(f"UPDATE {table} SET {legacy} = :c WHERE id = :id AND {enc} IS NOT NULL{same}"), params
                            )
                        if result.rowcount == 1:
                            done.append((legacy, enc, kind, row_id, legacy_value, action))
                            if progress is not None:
                                progress()
                        else:
                            skipped.append(f"{table}.{legacy} id={row_id}")
        async with db_registry.async_session() as session:
            for legacy, enc, kind, row_id, legacy_value, action in done:
                stored = (await session.execute(text(f"SELECT {legacy}, {enc} FROM {table} WHERE id = :id"), {"id": row_id})).one()
                if legacy_action(kind, stored[0], stored[1]) is not None:
                    typer.echo(f"::error::legacy copy still present for {table}.{legacy} id={row_id}")
                    raise typer.Exit(1)
                if action == "move" and CryptoUtils.decrypt(stored[1]) != legacy_plaintext(kind, legacy_value):
                    typer.echo(f"::error::post-commit round-trip mismatch for {table}.{enc} id={row_id}")
                    raise typer.Exit(1)
        if done:
            changed = True
    return changed


class _RowClass(str, Enum):
    UNMARKED_ENCRYPTED = "unmarked-encrypted"
    PLAINTEXT = "plaintext"
    AMBIGUOUS = "ambiguous"


def _classify(value: str) -> _RowClass:
    """Classify a stored _enc value WITHOUT printing it."""
    if value.startswith(ENCRYPTION_MARKER):
        # Already marked: not our problem (decrypt already succeeded at write
        # time; a marked value that no longer decrypts is a wrong-key error,
        # surfaced by reads, not by this command).
        return _RowClass.UNMARKED_ENCRYPTED  # marked rows are counted separately as done
    try:
        CryptoUtils.decrypt(value)
        return _RowClass.UNMARKED_ENCRYPTED
    except ValueError as e:
        if "No encryption key configured" in str(e):
            raise typer.BadParameter(
                "No encryption key configured (LETTA_ENCRYPTION_KEY). The command requires one."
            )
        # Decrypt failed: plaintext if it does not look like base64 ciphertext
        if not CryptoUtils.is_encrypted(value):
            return _RowClass.PLAINTEXT
        return _RowClass.AMBIGUOUS


async def _scan_tables():
    """Yield (table, column, row_id, value) for every non-null _enc value."""
    from sqlalchemy import text

    async with db_registry.async_session() as session:
        for table, cols in SECRET_TABLES.items():
            for attr, col in cols:
                result = await session.execute(
                    text(f"SELECT id, {col} FROM {table} WHERE {col} IS NOT NULL")
                )
                for row_id, value in result.all():
                    yield table, col, row_id, value


async def _dry_run() -> dict:
    """Classify all rows. Returns counts + ambiguous row identifiers (IDs only)."""
    counts = {c: 0 for c in _RowClass}
    marked = 0
    ambiguous_rows = []
    async for table, col, row_id, value in _scan_tables():
        if value.startswith(ENCRYPTION_MARKER):
            marked += 1
            continue
        cls = _classify(value)
        counts[cls] += 1
        if cls == _RowClass.AMBIGUOUS:
            ambiguous_rows.append(f"{table}.{col} id={row_id}")
    legacy = await _legacy_counts()  # DS-1: plaintext copies in the legacy columns
    return {"counts": counts, "marked": marked, "ambiguous_rows": ambiguous_rows, "legacy": legacy}


# v0.16.43 A-8: rows rewritten per transaction. Each row costs a PBKDF2 encrypt and a verify, so a whole table
# in one transaction held its row locks for the length of the pass.
APPLY_BATCH = 50


def _batches(rows, size=None):
    size = size or APPLY_BATCH
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


async def _apply(treat_ambiguous: bool, skipped: list | None = None, progress=None) -> bool:
    """Re-encrypt plaintext + unmarked-encrypted rows. Round-trip confirmation runs per row, INSIDE the
    transaction (a failure rolls that batch back), and every rewritten row is re-read post-commit and compared
    to its OWN expected plaintext (v0.16.40 review V-1).

    v0.16.43 A-8: safe against a live server. Every UPDATE is a compare-and-swap on the value the scan read
    (`AND col = :old`); a row changed meanwhile (a key rotated through the API) matches nothing, is left as the
    API wrote it, and is reported in `skipped` (table.column id=...) for a re-run. Rows are rewritten in
    batches of APPLY_BATCH per transaction. Returns True if any row changed."""
    from sqlalchemy import text

    skipped = skipped if skipped is not None else []
    changed_any = False
    # collect work per table first (classification is read-only)
    # (col, row_id, old stored value, expected_plain, row_class)
    work: dict[str, list] = {}
    async for table, col, row_id, value in _scan_tables():
        if value.startswith(ENCRYPTION_MARKER):
            continue
        cls = _classify(value)
        if cls == _RowClass.AMBIGUOUS and not treat_ambiguous:
            continue
        # expected plaintext: the stored value for plaintext/ambiguous rows;
        # the DECRYPTED value for unmarked-encrypted rows
        if cls == _RowClass.PLAINTEXT or (cls == _RowClass.AMBIGUOUS and treat_ambiguous):
            expected_plain = value
        else:
            expected_plain = CryptoUtils.decrypt(value)
        work.setdefault(table, []).append((col, row_id, value, expected_plain, cls))

    for table, rows in work.items():
        written = []
        for batch in _batches(rows):
            # Phase 1: verify + rewrite, one transaction per batch — a failed round-trip rolls the batch back.
            async with db_registry.async_session() as session:
                async with session.begin():
                    for col, row_id, old, expected_plain, cls in batch:
                        new_value = CryptoUtils.encrypt(expected_plain)
                        # pre-commit round-trip proof for THIS row
                        if not new_value.startswith(ENCRYPTION_MARKER):
                            typer.echo(f"::error::encryption produced unmarked output for {table}.{col} id={row_id}")
                            raise typer.Exit(1)
                        if CryptoUtils.decrypt(new_value) != expected_plain:
                            typer.echo(f"::error::round-trip mismatch for {table}.{col} id={row_id}")
                            raise typer.Exit(1)
                        result = await session.execute(
                            text(f"UPDATE {table} SET {col} = :v WHERE id = :id AND {col} = :old"),
                            {"v": new_value, "id": row_id, "old": old},
                        )
                        if result.rowcount == 1:
                            written.append((col, row_id, expected_plain))
                            if progress is not None:
                                progress()
                        else:
                            skipped.append(f"{table}.{col} id={row_id}")
        # Phase 2: post-commit re-read of EVERY rewritten row, compared to its own expected plaintext.
        async with db_registry.async_session() as session:
            for col, row_id, expected_plain in written:
                result = await session.execute(
                    text(f"SELECT {col} FROM {table} WHERE id = :id"), {"id": row_id}
                )
                stored = result.scalar_one_or_none()
                if stored is None or not stored.startswith(ENCRYPTION_MARKER):
                    typer.echo(f"::error::post-commit read failed for {table}.{col} id={row_id}")
                    raise typer.Exit(1)
                if CryptoUtils.decrypt(stored) != expected_plain:
                    typer.echo(f"::error::post-commit round-trip mismatch for {table}.{col} id={row_id}")
                    raise typer.Exit(1)
        if written:
            changed_any = True
    # DS-1: legacy plaintext copies, after the encrypted columns are done
    if await _apply_legacy(skipped, progress=progress):
        changed_any = True
    return changed_any


@secrets_app.command(name="reencrypt")
def reencrypt(
    apply: bool = typer.Option(False, "--apply", help="Apply changes (default: dry run)."),
    yes: bool = typer.Option(False, "--yes", help="Confirmation flag for --apply."),
    treat_ambiguous: bool = typer.Option(
        False,
        "--treat-ambiguous-as-plaintext",
        help="Declare that no other encryption key has EVER been used on this database: "
        "ambiguous rows are treated as legacy plaintext and encrypted.",
    ),
) -> None:
    """Re-encrypt plaintext secrets stored before an encryption key was set.

    Dry run by default: reports per-class counts and the row IDs (never
    values) of ambiguous rows. --apply re-encrypts; ambiguous rows block
    unless --treat-ambiguous-as-plaintext + --yes.

    This is step 1 and 2 of the recovery order when the deployment preflight
    refuses (maintenance mode, reason key_mismatch or ambiguous_secrets):
    (1) run reencrypt with the current key — rows that decrypt are marked;
    (2) only rows that still fail are treated as plaintext, with
    --treat-ambiguous-as-plaintext --yes; (3) restart, so the deployment
    preflight writes the key check row. reencrypt itself NEVER writes the
    key check row.
    """
    # requires a key — the same resolver the server and the deployment
    # preflight use: the environment, then LETTA_ENCRYPTION_KEY_FILE, then
    # the managed keys/encryption_key file startup.sh writes
    from letta.settings import settings

    if not settings.resolved_encryption_key()[0]:
        raise typer.BadParameter(
            "No encryption key configured (LETTA_ENCRYPTION_KEY, LETTA_ENCRYPTION_KEY_FILE, or the managed "
            "keys/encryption_key file). The command requires one — re-encrypting requires knowing the "
            "destination key."
        )

    if apply and not yes:
        raise typer.BadParameter("--apply requires --yes (the downgrade warning applies).")

    if apply:
        typer.echo(
            "WARNING: after --apply, stored secrets carry the enc:v1: marker. Do NOT "
            "downgrade below v0.16.40 without restoring a database backup taken before "
            "this run — older versions would read marked ciphertext as plaintext."
        )

    result = asyncio.run(_dry_run())
    counts = result["counts"]
    typer.echo(
        f"scan: {result['marked']} already-marked | "
        f"{counts[_RowClass.UNMARKED_ENCRYPTED]} unmarked-encrypted (to mark) | "
        f"{counts[_RowClass.PLAINTEXT]} plaintext (to encrypt) | "
        f"{counts[_RowClass.AMBIGUOUS]} ambiguous"
    )
    for ident in result["ambiguous_rows"]:
        typer.echo(f"  ambiguous: {ident}")
    legacy = result["legacy"]
    typer.echo(
        f"legacy plaintext columns: {legacy['move']} to encrypt and move | {legacy['clear']} copies to clear "
        "(the encrypted column already holds the value)"
    )

    if not apply:
        if counts[_RowClass.PLAINTEXT] or counts[_RowClass.UNMARKED_ENCRYPTED] or counts[_RowClass.AMBIGUOUS] or legacy["move"] or legacy["clear"]:
            typer.echo("dry run — re-run with --apply --yes to change anything")
        else:
            typer.echo("nothing to do")
        return

    if result["ambiguous_rows"] and not treat_ambiguous:
        typer.echo(
            "::error::ambiguous rows block --apply: re-enter those secrets through the API "
            "(the v0.16.40 write path encrypts them), or pass --treat-ambiguous-as-plaintext "
            "--yes if no other key has EVER been used on this database."
        )
        raise typer.Exit(1)

    if treat_ambiguous:
        typer.echo(
            "Statement required: --treat-ambiguous-as-plaintext declares NO OTHER encryption "
            "key has ever been used on this database. Ambiguous rows will be encrypted as "
            "legacy plaintext. If another key was ever used, those rows are that key's "
            "ciphertext and will be CORRUPTED by this run."
        )

    skipped: list[str] = []
    changed = asyncio.run(_apply(treat_ambiguous=treat_ambiguous, skipped=skipped))
    for ident in skipped:
        typer.echo(f"  changed while this ran, left as it is: {ident}")
    if skipped:
        typer.echo(f"{len(skipped)} row(s) changed while this ran (for example a key updated through the API); run the command again for them.")
    typer.echo("apply complete" + ("" if changed else " (no changes — idempotent)"))


def report_unmarked_secret_rows() -> None:
    """v0.16.40 (E-1): startup WARNING counting unmarked secret rows.

    Unmarked = legacy plaintext, ambiguous values, or pre-v0.16.40 ciphertext —
    anything not carrying the enc:v1: marker. Counted with plain SQL LIKE
    (NO decryption, no PBKDF2), gated on a configured key, report-only.
    Never logs values.
    """
    from letta.settings import settings

    if not settings.resolved_encryption_key()[0]:
        return
    import asyncio as _aio

    async def _count() -> tuple[int, int]:
        """(not yet re-encrypted, kept: the encrypted value does not
        verify). A legacy copy is kept when its row's encrypted copy
        exists but does not decrypt under the current key — the same
        judgment reencrypt applies before clearing. A kept row's
        encrypted value belongs to "kept" whichever form it takes, so
        the backlog scan excludes those rows by id (no arithmetic)."""
        from sqlalchemy import text

        total = 0
        kept = 0
        async with db_registry.async_session() as session:
            kept_ids: dict[tuple[str, str], set] = {}
            # DS-1: plaintext left in the legacy columns (K: JSON null is not plaintext)
            for table, legacy, enc, kind in LEGACY_COLUMNS:
                cond = f"{legacy} <> ''" if kind == "notnull_text" else legacy_present_sql(table, legacy, kind)
                r = await session.execute(text(f"SELECT id, {legacy}, {enc} FROM {table} WHERE {cond}"))
                for row_id, legacy_value, enc_value in r.all():
                    if legacy_action(kind, legacy_value, enc_value) == "kept":
                        kept += 1
                        kept_ids.setdefault((table, enc), set()).add(row_id)
                    else:
                        total += 1
            for table, cols in SECRET_TABLES.items():
                for _attr, col in cols:
                    # kept-ness is per (row, encrypted column): the other
                    # columns of a kept row still count towards the backlog
                    skip = kept_ids.get((table, col)) or set()
                    if skip:
                        rows = await session.execute(
                            text(f"SELECT id, {col} FROM {table} WHERE {col} IS NOT NULL AND {col} NOT LIKE :m"),
                            {"m": ENCRYPTION_MARKER + "%"},
                        )
                        total += sum(1 for row_id, _v in rows.all() if row_id not in skip)
                    else:
                        r = await session.execute(
                            text(f"SELECT COUNT(*) FROM {table} WHERE {col} IS NOT NULL AND {col} NOT LIKE :m"),
                            {"m": ENCRYPTION_MARKER + "%"},
                        )
                        total += r.scalar_one()
        return total, kept

    try:
        try:
            loop = _aio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            # Called from async context (lifespan): schedule on this loop
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                total, kept = ex.submit(_aio.run, _count()).result()
        else:
            total, kept = _aio.run(_count())
    except Exception:
        # Report-only: any failure (no DB yet, migration pending) is silent.
        return
    if kept > 0:
        logger.warning(
            "%d stored secret value(s) are kept: the encrypted value does not verify under the "
            "current key, so the legacy plaintext copy stays. Run `letta secrets reencrypt` "
            "(dry run) to inspect those rows.",
            kept,
        )
    if total > 0:
        logger.warning(
            "%d stored secret value(s) are not yet marked-ciphertext (legacy plaintext or "
            "pre-v0.16.40 format). Run `letta secrets reencrypt` (dry run) to inspect. "
            "See README: Turning on encryption on an existing install.",
            total,
        )
