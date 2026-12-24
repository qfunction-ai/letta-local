"""
Server credential handling — v0.16.38 closure.

The server password, the Postgres URI, and the encryption key must never
reach a sandboxed tool environment. The env allowlist (base.py) stops them
arriving through os.environ; this module scrubs them from EVERY channel
after layering (DB global/provided/agent/runtime vars), because an operator
who puts the server password into a sandbox env var reopens the hole through the
"sanctioned" path. Containment matching (v0.16.39): a value is dropped
if it CONTAINS any secret, raw or URL-encoded — URLs are the common hiding
place (http://u:<password>@host).

Never log the values. Log key names only.
"""

import asyncio
import logging
import os
import secrets as _secrets
import sys
import time
from pathlib import Path
from urllib.parse import quote

logger = logging.getLogger(__name__)

# Registered once at app startup (resolve_server_password). Empty until then
# (e.g. unit tests importing this module without a server) — scrub is a no-op.
_server_password: str | None = None


def get_registered_server_password() -> str:
    """The password resolve_server_password registered, or "" before that."""
    return _server_password or ""


def server_is_insecure() -> bool:
    """The operator's opt-out: LETTA_SERVER_SECURE=false and no --secure flag."""
    return os.getenv("LETTA_SERVER_SECURE", "true").lower() == "false" and "--secure" not in sys.argv


def resolve_server_password() -> str:
    """LETTA_SERVER_PASSWORD if set, else the persisted password file, else a
    fresh generation (persisted best-effort so it survives restarts — v0.16.39).

    Precedence: env var wins over the file; the file wins over generation; an
    empty/absent file triggers generation. The file is written mode 0600.
    Registered module-level.
    """
    global _server_password
    env_pw = os.getenv("LETTA_SERVER_PASSWORD")
    if env_pw:
        _server_password = env_pw
        return _server_password
    file_pw = _read_password_file()
    if file_pw:
        _server_password = file_pw
        return _server_password
    _server_password = _secrets.token_urlsafe(16)
    _write_password_file(_server_password)
    return _server_password


def db_password_is_legacy_default() -> bool:
    """v0.16.44: whether the database password the server resolves
    is the known compose default ('letta'). Used only for the startup
    warning and the posture boolean — the value and its length are never
    logged or reported. A constant-time compare, like every password
    comparison here."""
    import hmac as _hmac

    from letta.settings import settings

    resolved = getattr(settings, 'pg_password', None)
    if not resolved:
        try:
            from urllib.parse import urlparse, uses_netloc

            uri = settings.letta_pg_uri
            parsed = urlparse(str(uri))
            resolved = parsed.password or ''
        except Exception:
            resolved = ''
    if not resolved:
        return False
    return _hmac.compare_digest(resolved.encode('utf-8'), b'letta') and resolved == 'letta'


def _password_file_path() -> Path | None:
    try:
        from letta.settings import settings

        return Path(settings.letta_dir) / "server_password"
    except Exception:
        # Settings unavailable (early import, exotic test env): no file persistence.
        return None


def _read_password_file() -> str | None:
    """Read the persisted password, warning + tightening if the file's
    permissions are looser than 0600 (v0.16.40: a pre-existing loose file
    is not silently reused)."""
    path = _password_file_path()
    if path is None:
        return None
    try:
        mode = path.stat().st_mode & 0o777
        if mode != 0o600:
            logger.warning(
                "server_password file has loose permissions (%o); tightening to 0600. "
                "Check who created it.",
                mode,
            )
            try:
                path.chmod(0o600)
            except OSError:
                pass
        value = path.read_text().strip()
        return value or None
    except OSError:
        return None


def _write_password_file(value: str) -> None:
    """Best-effort persistence, mode 0600. Unwritable dir: password still works
    for this process (app.py's secure-mode block logs the guidance).

    v0.16.40: the file is created via a 0600 temp file + atomic rename —
    there is no window where the password exists on disk with umask-derived
    permissions (write_text-then-chmod had a 0644-shaped window). This is the
    SINGLE writer: app.py's secure-mode block delegates here rather than
    writing its own copy.
    """
    path = _password_file_path()
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, value.encode())
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except OSError:
        # Best-effort: password still works for this process.
        try:
            path.with_suffix(".tmp").unlink(missing_ok=True)
        except OSError:
            pass


def get_server_password() -> str | None:
    return _server_password


def _check_row_exists_sync() -> bool:
    """Whether the deployment_state row `encryption_key_check` exists — the
    database is encrypted and preflight-verified. Reads the CURRENT
    settings URI through a short-lived engine (the global db_registry's
    engine is created once and would answer for a stale database).
    Returns False (with one WARNING) when the row cannot be read: the
    check never crashes a startup on its own; preflight enforces the same
    refusal."""
    import asyncio

    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

    from letta.cli.deployment_cli import KEY_CHECK_STATE_KEY
    from letta.database_utils import get_database_uri_for_context
    from letta.settings import settings as _settings

    async def _read() -> bool:
        uri = get_database_uri_for_context(_settings.letta_pg_uri, "async")
        engine = create_async_engine(uri)
        try:
            session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
            async with session_factory() as session:
                row = (await session.execute(text("SELECT key FROM deployment_state WHERE key = :k"), {"k": KEY_CHECK_STATE_KEY})).first()
                return row is not None
        finally:
            await engine.dispose()

    try:
        return asyncio.run(_read())
    except Exception as e:
        logger.warning(f"Could not read the encryption key check row ({type(e).__name__}); the plaintext opt-out is not refused on its basis")
        return False


def check_encryption_at_startup(secure: bool) -> None:
    """v0.16.44: encryption is REQUIRED by default.

    - No key (LETTA_ENCRYPTION_KEY, LETTA_ENCRYPTION_KEY_FILE, or the managed
      keys/encryption_key file) and no opt-out: refuse to start
      (RuntimeError), secure or not. The message names the key settings and
      the opt-out. This part needs no database and runs at import.
    - A key-source resolution error (differing env/file keys, a bad key
      file) refuses to start too, naming the exception class — never a
      value.
    - An explicit LETTA_REQUIRE_ENCRYPTION=false without the opt-out no
      longer disables the requirement: one WARNING says so, then the refusal
      still happens.
    - LETTA_ALLOW_PLAINTEXT_SECRETS=true with no key: the database check
      (the preflight's encryption_key_check row) runs here when no event
      loop is active; under a running loop the check is deferred to the
      server lifespan (verify_key_check_async), which refuses the same way
      — the check must not fail open just because asyncio.run is not
      available. With no row (or outside Postgres), plaintext storage is
      accepted with one WARNING.
    - With a key configured: quiet.
    """
    try:
        from letta.settings import settings
    except Exception:
        # Settings unavailable (exotic import context): skip the startup check.
        return
    try:
        key, _source = settings.resolved_encryption_key()
        opt_out = settings.allow_plaintext_secrets
    except Exception as e:
        # A broken key source must never fall through to "no key": refuse,
        # naming the exception class — never any value.
        raise RuntimeError(
            f"Encryption key resolution failed ({type(e).__name__}): the server refuses to start "
            "rather than guess. Fix LETTA_ENCRYPTION_KEY / LETTA_ENCRYPTION_KEY_FILE."
        )
    if key:
        return
    legacy_false = os.environ.get("LETTA_REQUIRE_ENCRYPTION", "").strip().lower() in ("false", "0", "no")
    if opt_out:
        import asyncio

        under_loop = False
        try:
            asyncio.get_running_loop()
            under_loop = True
        except RuntimeError:
            pass
        if under_loop:
            logger.warning(
                "check_encryption_at_startup is running inside an event loop: the plaintext opt-out "
                "database check is deferred to the server lifespan (verify_key_check_async), which "
                "refuses the same way."
            )
        elif _check_row_exists_sync():
            raise RuntimeError(
                "This database is encrypted; the plaintext opt-out cannot be used on it. "
                "Remove LETTA_ALLOW_PLAINTEXT_SECRETS and set LETTA_ENCRYPTION_KEY."
            )
        logger.warning(
            "LETTA_ALLOW_PLAINTEXT_SECRETS is set and no encryption key is configured — secrets "
            "(API keys, credentials) will be stored in PLAINTEXT in the database. "
            "Set LETTA_ENCRYPTION_KEY to enable encryption."
        )
        return
    if legacy_false:
        logger.warning(
            "LETTA_REQUIRE_ENCRYPTION=false no longer disables the encryption requirement "
            "(encryption is required by default). Set LETTA_ENCRYPTION_KEY, or set "
            "LETTA_ALLOW_PLAINTEXT_SECRETS=true to accept plaintext storage."
        )
    raise RuntimeError(
        "No encryption key is configured (LETTA_ENCRYPTION_KEY, LETTA_ENCRYPTION_KEY_FILE, or the "
        "managed keys/encryption_key file). Encryption is required by default: the server refuses to "
        "start because secrets would be stored in plaintext. Set LETTA_ENCRYPTION_KEY, or set "
        "LETTA_ALLOW_PLAINTEXT_SECRETS=true to accept plaintext storage."
    )


# v0.16.40: containment (contains) matching only for secrets at least
# this long. Shorter secrets substring-match benign values (a 4-char operator
# password scrubs PATH via 'bin'; the compose-default DB password 'letta'
# matches 'letta' anywhere). Below the floor: exact match only + a startup
# WARNING that the password is short.
CONTAINMENT_MIN_SECRET_LENGTH = 12


# Environment variable NAMES that carry server credentials and are refused
# at write time and stripped at run time on every layer. A sandboxed tool
# must never see a key that lets it act as the server.
CREDENTIAL_ENV_NAMES = frozenset({"LETTA_API_KEY", "LETTA_SECRET_API_KEY"})


def refuse_credential_env_names(env_vars: dict) -> None:
    """Refuse the server-credential variable names at WRITE time: sandbox
    config env vars and agent env variables are validated before persist,
    so a credential key never lands in a stored environment."""
    offenders = sorted(set(env_vars or {}) & CREDENTIAL_ENV_NAMES)
    if offenders:
        raise ValueError(
            f"Environment variable name(s) {offenders} carry server credentials and are not allowed in tool environments"
        )


def strip_credential_env_names(env: dict) -> dict:
    """Strip the server-credential variable names at RUN time, on every
    layer of the gathered environment (defense in depth for values stored
    before the write-time refusal existed). Logs key names, never values."""
    stripped = {}
    for key, value in env.items():
        if key in CREDENTIAL_ENV_NAMES and value:
            logger.warning(f"Environment variable '{key}' carries a server credential — stripped from tool environment")
            continue
        stripped[key] = value
    return stripped


def get_sensitive_env_values() -> set[str]:
    """Values that must never appear in a sandboxed tool environment.

    v0.16.40: includes the Postgres PASSWORD COMPONENT of the URI (a
    value carrying just the DB password previously passed — only the whole
    URI matched). Secrets shorter than CONTAINMENT_MIN_SECRET_LENGTH are
    exact-match-only downstream.
    """
    values: set[str] = set()
    if _server_password:
        values.add(_server_password)
    try:
        from letta.settings import model_settings, settings

        if settings.pg_uri:
            values.add(settings.pg_uri)
            # the PG password component (password=... in the URI) is its
            # own secret — a value carrying ONLY it must not pass.
            try:
                from urllib.parse import unquote, urlparse

                pw = urlparse(settings.pg_uri).password
                if pw:
                    values.add(unquote(pw))
            except Exception:
                pass
        try:
            resolved_key = settings.resolved_encryption_key()[0]
            if resolved_key:
                values.add(str(resolved_key))
        except Exception as e:
            # Key resolution failed — differing sources, or a bad or unreadable
            # key file. The scrub must not shrink because of it: fall back to
            # the raw settings field (the env-configured key), log one WARNING
            # naming only the failure class, and keep adding later entries.
            logger.warning(f"Encryption key resolution failed ({type(e).__name__}); the sensitive-env scrub falls back to the settings field")
            fallback_key = getattr(settings, "encryption_key", None)
            if fallback_key:
                values.add(str(fallback_key))
        # the vLLM proxy key is a live server-held credential.
        # This scrub removes sandbox env vars whose VALUE carries it from the
        # tool's environment. (Keeping /proc and process memory out of reach is
        # the Landlock sandbox's job, not this function's — the smoke's check 35
        # witnesses both layers together.)
        vllm_key = getattr(model_settings, "vllm_api_key", None)
        if vllm_key:
            values.add(vllm_key.get_secret_value() if hasattr(vllm_key, "get_secret_value") else str(vllm_key))
    except Exception:
        # Settings unavailable (early import, exotic test env): password-only scrub.
        pass
    return values


def check_insecure_bind_host(host: str | None) -> None:
    """v0.16.40: insecure mode is only for loopback. Raises RuntimeError
    (naming the fix) when insecure mode would bind a non-loopback host."""
    effective = (host or os.getenv("HOST") or "localhost").strip()
    if effective not in ("localhost", "127.0.0.1", "::1"):
        raise RuntimeError(
            f"Insecure mode (LETTA_SERVER_SECURE=false) refuses to bind non-loopback host '{effective}'. "
            "Set LETTA_SERVER_PASSWORD (and remove LETTA_SERVER_SECURE=false), or bind to 127.0.0.1."
        )


def warn_on_short_secrets() -> None:
    """v0.16.40: one WARNING per start when a configured secret is too
    short for containment matching (exact-match-only protection)."""
    for s in get_sensitive_env_values():
        if len(s) < CONTAINMENT_MIN_SECRET_LENGTH:
            logger.warning(
                "A server secret is only %d characters — below the containment-match "
                "floor (%d). Protection for it is exact-match only. Use a longer secret "
                "(32+ recommended).",
                len(s),
                CONTAINMENT_MIN_SECRET_LENGTH,
            )
            # warn once per short secret, not once per call site
            break


def scrub_sensitive_env(env: dict[str, str | None]) -> dict[str, str | None]:
    """Drop variables whose VALUE carries a server credential (contains it, raw
    or URL-encoded) or an application token anywhere in the
    value (values stored before the write-time refusal never reach
    tool code). Logs key names, never values."""
    sensitive = get_sensitive_env_values()
    if not sensitive:
        # the token shape check needs no configured secret: keep scrubbing
        scrubbed = {}
        for key, value in env.items():
            if value is not None and _value_carries_app_token(str(value)):
                logger.warning(
                    f"Environment variable '{key}' carries an application token — scrubbed from tool environment. "
                    "Tokens are stored only as hashes and must never reach tool code."
                )
                continue
            scrubbed[key] = value
        return scrubbed
    scrubbed = {}
    for key, value in env.items():
        if value is not None and (_value_carries_secret(str(value), sensitive) or _value_carries_app_token(str(value))):
            logger.warning(
                f"Environment variable '{key}' matched a server credential or an application token — "
                "scrubbed from tool environment. "
                "The server password must never be given to tools (v0.16.38; "
                "containment matching, v0.16.39)."
            )
            continue
        scrubbed[key] = value
    return scrubbed


# Application tokens are stored ONLY as hashes, so the runtime
# scrub and the startup scan (which match values against live server
# secrets) cannot recognise a live `llapp_` token. The token SHAPE is
# matched instead, anywhere in a value: writes are refused, runtime env
# entries are dropped, and the startup scan flags stored values — the
# token value itself is never logged or echoed.
APP_TOKEN_MARKER = "llapp_"


def _value_carries_app_token(value: str) -> bool:
    """True if the value contains the app-token marker anywhere in it."""
    return APP_TOKEN_MARKER in value


def _value_carries_secret(value: str, sensitive: set[str]) -> bool:
    """True if value carries any secret.

    v0.16.40: secrets at least CONTAINMENT_MIN_SECRET_LENGTH long match
    by CONTAINMENT (raw or URL-encoded) — the v0.16.39 behavior. Shorter
    secrets match EXACT-ONLY: a 4-char password must not scrub PATH because
    it appears as a substring of 'bin'.
    """
    for s in sensitive:
        if len(s) >= CONTAINMENT_MIN_SECRET_LENGTH:
            if s in value:
                return True
            encoded = quote(s, safe="")
            if encoded != s and encoded in value:
                return True
        else:
            if value == s:
                return True
    return False


def validate_env_var_value(key: str, value) -> None:
    """Raise ValueError if an env-var write carries a server credential — the
    password, the Postgres URI, or the encryption key, contained raw or
    URL-encoded (parity with scrub_sensitive_env) — or an
    application token anywhere in the value (tokens are stored only
    as hashes, so value scrubbing cannot recognise a live token; the token
    SHAPE is refused instead). API layer wraps as 400. Never echoes the
    value."""
    if value is None:
        return
    value_str = str(value)
    sensitive = get_sensitive_env_values()
    if sensitive and _value_carries_secret(value_str, sensitive):
        raise ValueError(
            f"Environment variable '{key}' may not carry a server credential "
            "(server password, database URI, encryption key, or the vLLM proxy key). "
            "Tools that need API access need their own scoped credential (v0.16.39 design item)."
        )
    if _value_carries_app_token(value_str):
        raise ValueError(
            f"Environment variable '{key}' may not carry an application token. "
            "Application tokens are stored only as hashes, so a live token in tool "
            "configuration cannot be recognised or scrubbed by value — values "
            "containing the app-token marker are refused anywhere in the value."
        )


def reject_sensitive_env_vars(env_vars: dict | None) -> None:
    """Raise ValueError if any value in a dict of env vars carries a server
    password, or if the NAME itself is a server-credential variable
    (LETTA_API_KEY / LETTA_SECRET_API_KEY — the API layer wraps as 400)."""
    if not env_vars:
        return
    offenders = sorted(set(env_vars) & CREDENTIAL_ENV_NAMES)
    if offenders:
        raise ValueError(
            f"Environment variable name(s) {offenders} carry server credentials and are not allowed in tool environments"
        )
    for key, value in env_vars.items():
        validate_env_var_value(key, value)


# ---------------------------------------------------------------------------
# v0.16.43: startup scan of STORED values that carry a server secret.
#
# The runtime strip (scrub_sensitive_env, above) only protects tool
# environments at call time. Values ALREADY STORED in tool-facing
# configuration — sandbox-config env vars, agents'
# tool_exec_environment_variables (which are also exposed as the agents'
# "secrets"; both map to the same agent_environment_variables rows) — are
# stored server-side and read back into tool environments on every tool run.
# A stored value carrying a server secret silently re-opens the leak on every
# run. This scan warns about such rows once per worker start. It NEVER blocks
# or fails startup: it runs as a background task, is time-budgeted, and any
# error inside it is logged and swallowed.
#
# Multiple workers each run this scan (lifespan is per-worker), so each worker
# warns; that duplication is acceptable because the budget bounds the cost.
# ---------------------------------------------------------------------------

# Fixed page size for the keyset pagination (: paged reads, never a
# full-table fetch).
STORED_SECRET_SCAN_PAGE_SIZE = 200


class _ScanBudgetReached(Exception):
    """Internal: raised (never logged) when the scan's time budget expires."""


class _ScanIncomplete(Exception):
    """Internal: raised when a page fetch fails mid-scan; carries the reason
    string for the shared incomplete line. Never logged directly."""


async def scan_stored_values_for_secrets(seen_ids: list[str] | None = None) -> None:
    """Scan stored tool-facing configuration for values carrying a server
    secret, and warn once per flagged row. Never raises; never blocks startup.

    seen_ids is a test hook: when a list is passed, every visited row id is
    appended to it (so tests can prove every live row is checked exactly
    once). Production passes nothing — the scan keeps no per-row ids alive
    (a large deployment's full id list would sit in memory for the server's
    lifetime) and returns None.

    Sources: sandbox_environment_variables and agent_environment_variables
    (the latter covers both agents' tool_exec_environment_variables and the
    agents' "secrets" view — they are the same rows). Matching uses the
    runtime strip's own rule: get_sensitive_env_values() +
    _value_carries_secret(), plus the app-token shape check.
    Encrypted values (value_enc) are decrypted in memory only for the
    comparison and never logged.
    """
    started = time.monotonic()

    # The strip rule is the single source of truth for server secrets.
    # The app-token shape check runs regardless of configured
    # secrets — tokens are matched by shape, not by value.
    sensitive = get_sensitive_env_values()

    from letta.settings import settings

    budget = settings.secret_scan_budget_seconds
    if budget <= 0:
        logger.info("Stored-secret scan disabled (secret_scan_budget_seconds <= 0).")
        return None

    from letta.orm.sandbox_config import AgentEnvironmentVariable, SandboxEnvironmentVariable
    from letta.schemas.secret import Secret

    checked = 0
    flagged = 0
    undecryptable = 0

    async def _page_source(model) -> None:
        """Page one source with a DEDICATED read-only keyset query on the
        PRIMARY KEY. list_async is wrong twice: without an actor it
        logs a SECURITY warning on every page, and its `after` cursor
        re-fetches the previous page's last row (a hard-deleted row between
        pages raises NoResultFound and ends the scan). Ids are unique and the
        scan needs no particular order, so `WHERE id > :last_id ORDER BY id`
        is served by the primary-key index on both databases — no casts, no
        tie handling, no full-table sorts. Deliberately cross-organization:
        the system-wide scan intends to see every tenant's rows."""
        nonlocal checked, flagged, undecryptable
        from sqlalchemy import select

        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        owner_col = model.sandbox_config_id if model is SandboxEnvironmentVariable else model.agent_id
        last_id: str | None = None
        while True:
            remaining = budget - (time.monotonic() - started)
            if remaining <= 0:
                raise _ScanBudgetReached()
            try:
                async with db_registry.async_session() as session:
                    stmt = (
                        select(
                            model.id,
                            model.key,
                            model.value,
                            model.value_enc,
                            owner_col,
                            model.organization_id,
                        )
                        .where(model.is_deleted == False)
                        .limit(STORED_SECRET_SCAN_PAGE_SIZE)
                    )
                    if last_id is not None:
                        stmt = stmt.where(model.id > last_id)
                    stmt = stmt.order_by(model.id)
                    try:
                        rows = (await asyncio.wait_for(session.execute(stmt), timeout=remaining)).all()
                    except asyncio.TimeoutError:
                        raise _ScanBudgetReached()
            except _ScanBudgetReached:
                raise
            except _ScanIncomplete:
                raise
            except Exception as e:
                raise _ScanIncomplete(f"page fetch failed: {type(e).__name__}") from e

            if not rows:
                return
            is_sandbox = model is SandboxEnvironmentVariable
            for row_id, key, value, value_enc, owner_id, organization_id in rows:
                # Per-row budget check FIRST: a row that is never compared must
                # not be counted.
                if time.monotonic() - started > budget:
                    raise _ScanBudgetReached()
                checked += 1
                if seen_ids is not None:
                    seen_ids.append(row_id)
                plaintext = None
                try:
                    if value_enc:
                        secret = Secret.from_encrypted(value_enc)
                        plaintext = await secret.get_plaintext_async()
                    else:
                        plaintext = value
                except Exception:
                    # Count it; never log the row, its key name, or ciphertext.
                    undecryptable += 1
                    continue
                if plaintext is None:
                    continue
                if _value_carries_secret(plaintext, sensitive) or _value_carries_app_token(plaintext):
                    flagged += 1
                    logger.warning(
                        "A stored %s %r (owner: %s '%s', organization '%s') carries a server secret or an "
                        "application token — it is scrubbed from tool environments at runtime, but it should "
                        "not be stored in tool-facing configuration.",
                        "sandbox environment variable" if is_sandbox else "agent environment variable (also exposed as agent secrets)",
                        key,
                        "sandbox config" if is_sandbox else "agent",
                        owner_id,
                        organization_id,
                    )
            if len(rows) < STORED_SECRET_SCAN_PAGE_SIZE:
                return
            # keyset cursor on the primary key (index-served, unique).
            last_id = rows[-1][0]

    try:
        await _page_source(SandboxEnvironmentVariable)
        await _page_source(AgentEnvironmentVariable)
    except _ScanIncomplete as e:
        logger.warning(
            "Stored-secret scan incomplete (%s): %d flagged, %d checked",
            str(e),
            flagged,
            checked,
        )
        return None
    except _ScanBudgetReached:
        logger.warning(
            "Stored-secret scan incomplete (%s): %d flagged, %d checked",
            f"time budget {budget:.1f}s reached",
            flagged,
            checked,
        )
        return None
    except Exception as e:
        # Startup is never failed by this scan.
        logger.warning(
            "Stored-secret scan incomplete (%s): %d flagged, %d checked",
            f"scan error: {type(e).__name__}",
            flagged,
            checked,
        )
        return None

    if flagged or undecryptable:
        logger.warning(
            "Stored-secret scan complete: %d flagged, %d checked, %d undecryptable.",
            flagged,
            checked,
            undecryptable,
        )
    else:
        logger.debug(
            "Stored-secret scan complete: %d flagged, %d checked, %d undecryptable.",
            flagged,
            checked,
            undecryptable,
        )
    return None
