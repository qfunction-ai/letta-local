#!/bin/sh
set -e  # Exit on any error

# DNS-over-TCP is now handled by RES_OPTIONS=use-vc in the compose
# environment, which glibc reads at resolver init. No need to write
# to /etc/resolv.conf at runtime.

HOST="${HOST:-0.0.0.0}"
export HOST  # v0.16.40.1 (A-1): without the export, app.py reads os.getenv("HOST") -> None -> "localhost" -> the U-7 guard treats a 0.0.0.0 bind as loopback and 403s every service-name request
PORT="${PORT:-8283}"

# This script's own directory — assigned ONCE, at the top, before ANY use
# (the internal-Postgres branch sources encryption_key.sh from here; the
# maintenance branch execs maintenance.py from here). Resolving it later,
# after a branch that uses it, would source an empty-prefix path and die
# under set -e.
startup_dir="$(cd "$(dirname "$0")" && pwd)"

# v0.16.41 (S-2/F-5): LETTA_DIR lives under /data (volume-backed, mode
# 755 — traversable by the sandbox uid). The old /root/.letta layout made
# /root (mode 700) a hard traversal wall: uid 1000 could not reach the
# exec dirs at all (the F-5 spike's root cause). Pre-.41 volumes: a
# .40.1 volume mounted at /root/.letta is DETECTED (via its agent_files/
# layout) and served WITH A LOUD BANNER: the exact migration commands
# print, data loads on the old path this boot, but TOOL EXECUTION IS
# DISABLED (the sandbox uid cannot traverse /root). Nothing is refused —
# an empty or fresh /root/.letta is simply ignored and LETTA_DIR
# (/data/letta) is used. (I53-4 item 2: the comment now describes the
# code's actual behaviour.)
if [ -n "${LETTA_DIR:-}" ]; then
    echo "LETTA_DIR override detected: ${LETTA_DIR}"
else
    # a pre-.41 volume is detected only when /root/.letta is a mount
    # point (looked up in /proc/mounts) or carries the old agent_files/
    # layout. A directory that a `docker exec`-run CLI created (the
    # documented `letta secrets reencrypt` runs without the server's
    # LETTA_DIR, so letta's import creates /root/.letta/logs) must not
    # trip the banner: that directory is not a volume, and treating it
    # as one kept tool execution off after a documented exec + restart.
    _ROOT_LETTA_IS_VOLUME=0
    if grep -q ' /root/.letta ' /proc/mounts 2>/dev/null; then
        _ROOT_LETTA_IS_VOLUME=1
    fi
    if [ -d /root/.letta/agent_files ]; then
        _ROOT_LETTA_IS_VOLUME=1
    fi
    if [ "${_ROOT_LETTA_IS_VOLUME}" = "1" ]; then
        echo "WARNING: a populated /root/.letta was found (a pre-v0.16.41 volume mount)."
        echo "v0.16.41 moved LETTA_DIR to /data/letta (the sandbox uid cannot traverse /root)."
        echo "ACTION REQUIRED: change your volume mount from ':/root/.letta' to ':/data/letta'"
        echo "and move your existing data (agents, secrets, config) into it, e.g.:"
        echo "  docker compose down"
        echo "  docker run --rm -v <your-volume>:/from -v <your-new-volume>:/to alpine sh -c 'cp -a /from/. /to/'"
        echo "Then re-up. Continuing with the OLD path this boot: agents and data load,"
        echo "BUT TOOL EXECUTION IS DISABLED (the sandbox uid cannot traverse /root)."
        echo "Every tool call returns a named refusal until the volume is moved."
        LETTA_DIR_OVERRIDE_BANNER=1
    fi
    if [ "${LETTA_DIR_OVERRIDE_BANNER:-0}" != "1" ]; then
        export LETTA_DIR="/data/letta"
    fi
fi
if [ -n "${LETTA_DIR:-}" ]; then
    mkdir -p "${LETTA_DIR}" 2>/dev/null || true
fi

# v0.16.41 (I25-2/I25-3): the sandbox uid must be able to create its
# per-execution dirs under ${LETTA_DIR}/tool_execution_dir. The server
# creates the parent as root; chown it to the letta user so the sandbox's
# mkdtemp calls succeed. (The per-exec chown at runtime is still enforced
# in landlock_sandbox.py — this fixes the parent dir the sandbox writes
# into first.)
# I29-3: logs/ stays root:root 0755 — sandboxed tools NEVER write the
# server log (LETTA_SANDBOXED_TOOL_EXECUTION forces console-only logging;
# a letta-owned logs/ with root appending into it is the symlink-race
# pattern). agent_files/ IS letta-owned: file tools (running as the
# sandbox uid) are its only writers.
if [ -n "${LETTA_DIR:-}" ] && [ -d /data/letta ] && id letta >/dev/null 2>&1; then
    mkdir -p "${LETTA_DIR}/logs" 2>/dev/null || true
    mkdir -p "${LETTA_DIR}/agent_files" 2>/dev/null || true
    # I33-5: tool_execution_dir stays ROOT-owned 0755 — the ONLY creator of
    # entries in it is the server's mkdtemp (landlock_sandbox.py, running as
    # root); no letta-uid process creates entries there, so chowning it to
    # letta was pure attack surface (a letta-writable parent + root writing
    # entries into it = the symlink/hardlink race class). The server's
    # runtime chown of each exec-N dir to letta (after mkdtemp, before the
    # probe) is the only ownership change, and it happens on a dir root
    # just created.
    mkdir -p "${LETTA_DIR}/tool_execution_dir" 2>/dev/null || true
    chmod 755 "${LETTA_DIR}/tool_execution_dir" 2>/dev/null || true
    # I34-2: an earlier .41 build may have left it letta-owned — force root.
    chown root:root "${LETTA_DIR}/tool_execution_dir" 2>/dev/null || true
    # I33-6: no-follow, hardlink-aware chown — skip symlinks and multi-link
    # files (a planted hardlink to a root-owned file would be chowned at
    # boot otherwise; protected_hardlinks is not relied on).
    # I57-1: the \( -type d -o -links 1 \) form RESTORED — it chowns
    # directories and single-link FILES (a single-link file cannot be one
    # half of a hardlink pair, so chowning it cannot ride the I33-6
    # attack). Multi-link files stay untouched (the I33-6 vector); check
    # 28b reports anything left non-letta-owned for the operator.
    find "${LETTA_DIR}/agent_files" -xdev ! -type l \( -type d -o -links 1 \) -exec chown -h letta:letta {} + 2>/dev/null || true
    # logs/ deliberately NOT chowned (see I29-3 comment above)
    chmod 755 "${LETTA_DIR}/logs" 2>/dev/null || true
fi

# v0.16.40 (U-6, review P-2): the CONTAINER requires secure mode. A 0.0.0.0
# bind in a container is what makes the port reachable from outside it, so
# insecure mode in a container is exactly the case U-6 exists to prevent.
# Loopback binds still work (docker run --network host with HOST=127.0.0.1
# for local development). The error names the fix.
if [ "${LETTA_SERVER_SECURE:-}" = "false" ] || [ "${SECURE:-}" = "false" ]; then
    case "$HOST" in
        localhost|127.0.0.1|::1)
            echo "WARNING: insecure mode on loopback ($HOST) — local development only."
            ;;
        *)
            echo "ERROR: insecure mode (LETTA_SERVER_SECURE=false) refuses to bind $HOST in the container."
            echo "Set LETTA_SERVER_PASSWORD, or run with --network host and HOST=127.0.0.1."
            exit 1
            ;;
    esac
fi


# Function to wait for PostgreSQL to be ready
wait_for_postgres() {
    until pg_isready -U "${POSTGRES_USER:-letta}" -h localhost; do
        echo "Waiting for PostgreSQL to be ready..."
        sleep 2
    done
}

# Function to wait for Redis to be ready
wait_for_redis() {
    until redis-cli ping 2>/dev/null | grep -q PONG; do
        echo "Waiting for Redis to be ready..."
        sleep 1
    done
}

# Check if we're configured for external Redis
if [ -n "$LETTA_REDIS_HOST" ]; then
    echo "External Redis configuration detected, using env var LETTA_REDIS_HOST=$LETTA_REDIS_HOST"
else
    echo "No external Redis configuration detected, starting internal Redis..."
    # v0.16.41 (S-2 + U-3): internal Redis binds LOOPBACK with a generated
    # password. The password is written to a 0600 config file — NEVER argv
    # (/proc/<pid>/cmdline is world-readable; a --requirepass argument would
    # hand it to the sandbox uid). It rides the server's environment
    # (LETTA_REDIS_PASSWORD), protected by the sandbox uid split.
    REDIS_PASSWORD="$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"
    REDIS_CONF="${LETTA_DIR:-/data/letta}/redis.conf"
    mkdir -p "$(dirname "$REDIS_CONF")"
    # v0.16.42 (P0-8 P4): created 0600 from the start (umask), not chmod'ed after the write.
    ( umask 077; cat > "$REDIS_CONF" <<REDISCONF
bind 127.0.0.1
requirepass ${REDIS_PASSWORD}
REDISCONF
    )
    chmod 600 "$REDIS_CONF"
    redis-server "$REDIS_CONF" --daemonize yes

    # Wait for Redis to be ready (authenticated ping). v0.16.42: the
    # password goes in REDISCLI_AUTH, not argv (-a would put it in
    # /proc/<pid>/cmdline, which every uid can read).
    until REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli ping 2>/dev/null | grep -q PONG; do
        echo "Waiting for Redis to be ready..."
        sleep 1
    done

    # Set default Redis host + password for the server (env — the uid
    # split keeps it away from tool code)
    export LETTA_REDIS_HOST="localhost"
    export LETTA_REDIS_PASSWORD="$REDIS_PASSWORD"
    echo "Using internal Redis at: $LETTA_REDIS_HOST (loopback, generated password)"
fi

# Check if we're configured for external Postgres
if [ -n "$LETTA_PG_URI" ]; then
    echo "External Postgres configuration detected, using env var LETTA_PG_URI"
else
    echo "No external Postgres configuration detected, starting internal PostgreSQL..."
    # v0.16.41 (S-2): internal Postgres uses SCRAM auth + a GENERATED
    # password. initdb only honors POSTGRES_PASSWORD on FIRST init, so the
    # generated value is persisted (0600, under LETTA_DIR) and reused on
    # restarted volumes. The password rides the server's ENV
    # (LETTA_PG_URI) — protected from tool code by the sandbox uid split.
    # U-3: never argv (cmdline is world-readable).
    # C-1 (v0.16.41 adversarial review): the generated password must travel
    # WITH the database. A copy lives inside PGDATA (.letta_pg_password,
    # 0600) and wins over the LETTA_DIR copy: when /data/letta is not on a
    # volume (or a pre-.41 install booted once on the old mount) but PGDATA
    # is, a recreated container would otherwise generate a NEW password
    # while the marker below skips convergence, and every boot would fail
    # scram auth. The PGDATA copy is written only after Postgres is up
    # (initdb needs an empty data dir).
    PGDATA_DIR="${PGDATA:-/var/lib/postgresql/data}"
    PG_PW_FILE="$PGDATA_DIR/.letta_pg_password"
    PG_PW_MANAGED=0
    if [ -z "${POSTGRES_PASSWORD:-}" ] || [ "${POSTGRES_PASSWORD:-}" = "letta" ]; then
        PG_PW_MANAGED=1
        if [ -f "$PG_PW_FILE" ]; then
            POSTGRES_PASSWORD="$(cat "$PG_PW_FILE")"
        elif [ -f "${LETTA_DIR:-/data/letta}/pg_password" ]; then
            POSTGRES_PASSWORD="$(cat "${LETTA_DIR:-/data/letta}/pg_password")"
        else
            POSTGRES_PASSWORD="$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"
            mkdir -p "${LETTA_DIR:-/data/letta}"
            ( umask 077; printf '%s' "$POSTGRES_PASSWORD" > "${LETTA_DIR:-/data/letta}/pg_password" )  # P0-8 P4
            chmod 600 "${LETTA_DIR:-/data/letta}/pg_password"
        fi
        export POSTGRES_PASSWORD
    fi
    export POSTGRES_HOST_AUTH_METHOD="${POSTGRES_HOST_AUTH_METHOD:-scram-sha-256}"
    export POSTGRES_INITDB_ARGS="${POSTGRES_INITDB_ARGS:---auth-local=scram-sha-256 --auth-host=scram-sha-256}"

    # v0.16.41 (interim-5 V-1): record whether the DATABASE predates this
    # boot BEFORE starting Postgres — initdb runs only when PGDATA is
    # absent, so PG_EXISTED=1 means the db user's password and pg_hba.conf
    # are whatever the volume was created with. (The previous gate — the
    # LETTA_DIR password file — was always written a few lines above, so
    # the convergence never ran. The marker below lives IN PGDATA, so it
    # also handles a pre-.41 database volume paired with a fresh LETTA_DIR,
    # which is exactly the old-mount migration case.)
    PG_EXISTED=0
    if [ -f "$PGDATA_DIR/PG_VERSION" ]; then
        PG_EXISTED=1
    fi

    # C-1: keep the password copy that lives with the database in sync.
    write_pg_pw_copy() {
        if [ "${PG_PW_MANAGED}" = "1" ]; then
            ( umask 077; printf '%s' "$POSTGRES_PASSWORD" > "$PG_PW_FILE" )
            chmod 600 "$PG_PW_FILE"
        fi
    }

    # Start PostgreSQL using the base image's entrypoint script.
    # v0.16.41 (interim-4 G-3.1): loopback only — the image default is '*'.
    # listen_addresses is not a secret; the command line is fine (U-3).
    /usr/local/bin/docker-entrypoint.sh postgres -c listen_addresses=127.0.0.1 &

    # Wait for PostgreSQL to be ready
    wait_for_postgres

    # v0.16.41 (interim-6 W-2): a FRESH volume just initdb'd under .41 —
    # the auth is already scram + the generated password. Write the marker
    # NOW, or every later boot of this healthy install would take the
    # convergence branch and warn about a legacy password that never
    # existed (misleading operators to set LEGACY_PG_PASSWORD).
    if [ "${PG_EXISTED}" = "0" ]; then
        touch "$PGDATA_DIR/.letta_v041_scram"
        write_pg_pw_copy
    fi

    # v0.16.41 (interim-4 G-2, interim-5 V-1): on a pre-.41 DATABASE, initdb
    # never re-runs — converge auth to the .41 posture: ALTER USER to the
    # generated password (statement via STDIN — V-2: never argv; PGPASSWORD
    # env carries the old one), and scram-sha-256 in pg_hba. The marker
    # (.letta_v041_scram) lives in PGDATA so the database's own state
    # decides, and idempotent re-runs skip.
    if [ "${PG_EXISTED}" = "1" ] && [ ! -f "$PGDATA_DIR/.letta_v041_scram" ]; then
        echo "Pre-v0.16.41 Postgres volume detected: converging auth to scram + generated password"
        # C-2: the probe and the ALTER are if-conditions. Under `set -e` a
        # bare failing psql exited the boot silently before the
        # LEGACY_PG_PASSWORD guidance below could print.
        if PGPASSWORD="${LEGACY_PG_PASSWORD:-letta}" psql -h localhost -U "${POSTGRES_USER:-letta}" -d postgres >/dev/null 2>&1 <<'PSQLPROBE'
SELECT 1;
PSQLPROBE
        then
            # V-2: the ALTER statement goes through stdin — the new password
            # never appears in /proc/<pid>/cmdline.
            if PGPASSWORD="${LEGACY_PG_PASSWORD:-letta}" psql -h localhost -U "${POSTGRES_USER:-letta}" -d postgres >/dev/null 2>&1 <<PSQLALTER
ALTER USER ${POSTGRES_USER:-letta} WITH PASSWORD '${POSTGRES_PASSWORD}';
PSQLALTER
            then
                echo "  ALTER USER applied"
                # Rewrite pg_hba.conf: scram for local + host lines (the
                # method column only — comments mentioning 'trust' are left
                # alone).
                HBA="$PGDATA_DIR/pg_hba.conf"
                if [ -f "$HBA" ]; then
                    sed -i -E 's/^(local[[:space:]]+all[[:space:]]+all[[:space:]]+)(peer|trust|md5|password|scram-sha-256)\b/\1scram-sha-256/' "$HBA"
                    sed -i -E 's/^(host[[:space:]]+all[[:space:]]+all[[:space:]]+[^[:space:]]+[[:space:]]+)(trust|md5|password|scram-sha-256)\b/\1scram-sha-256/' "$HBA"
                    # Residual 'trust' anywhere on a RULE line (non-comment) is
                    # the real risk — force scram on lines that look like rules.
                    sed -i -E '/^[[:space:]]*(local|host)/ s/\btrust\b/scram-sha-256/g' "$HBA"
                    # Reload via SQL (pg_reload_conf) — pg_ctl as root
                    # cannot touch the postgres-owned data dir; the SQL
                    # path runs as the connected user and actually takes
                    # effect. Verified by the V-1 witness: without an
                    # effective reload the running server kept the OLD
                    # (trust) hba in memory and the old password still
                    # authenticated.
                    # X-3 (interim-7): a failed reload means the RUNNING
                    # postgres still honors the old TRUST hba — every local
                    # connection gets in without a password for the whole
                    # boot, defeating the SCRAM change. FAIL CLOSED:
                    # restart postgres so the new hba is loaded from disk,
                    # then re-wait. A failed restart aborts the boot with a
                    # named error (better than running on trust auth).
                    _reloaded=0
                    if PGPASSWORD="${POSTGRES_PASSWORD}" psql -h localhost -U "${POSTGRES_USER:-letta}" -d postgres -tAc "SELECT pg_reload_conf();" >/dev/null 2>&1; then
                        echo "  pg_hba.conf converged to scram-sha-256 (reloaded)"
                        _reloaded=1
                    else
                        echo "  pg_reload_conf() failed — restarting postgres to load the new hba (fail closed)"
                        # Z-1 (interim-9): NO output redirect — without -l the
                        # restarted postmaster inherits pg_ctl's stdout/stderr;
                        # redirecting them to /dev/null would discard every
                        # Postgres log line for the rest of the boot.
                        if gosu postgres pg_ctl -D "$PGDATA_DIR" restart -w -t 60; then
                            wait_for_postgres
                            _reloaded=1
                        else
                            echo "  ERROR: postgres restart after hba convergence failed."
                            echo "  The running server still honors the OLD (trust) pg_hba. Refusing to start"
                            echo "  the Letta server on trust auth (S-2). Fix pg_hba.conf manually and re-run."
                            exit 1
                        fi
                    fi
                fi
                # Marker IN the database dir: the db's own auth state now
                # matches .41 AND the running server loaded it. Idempotent
                # for every later boot. (X-3: only after _reloaded=1.)
                if [ "${_reloaded:-0}" = "1" ]; then
                    touch "$PGDATA_DIR/.letta_v041_scram"
                    write_pg_pw_copy
                fi
                # Keep the LETTA_DIR password file in sync (a fresh LETTA_DIR
                # paired with an old db volume needs it for later boots).
                if [ ! -f "${LETTA_DIR:-/data/letta}/pg_password" ]; then
                    mkdir -p "${LETTA_DIR:-/data/letta}"
                    ( umask 077; printf '%s' "$POSTGRES_PASSWORD" > "${LETTA_DIR:-/data/letta}/pg_password" )  # P0-8 P4
                    chmod 600 "${LETTA_DIR:-/data/letta}/pg_password"
                fi
            else
                echo "  ERROR: could not ALTER USER (old password not 'letta'?)."
                echo "  Set LEGACY_PG_PASSWORD to the volume's actual password and re-run."
                exit 1
            fi
        else
            echo "  ERROR: cannot connect to the pre-v0.16.41 database with the legacy password."
            echo "  Set LEGACY_PG_PASSWORD to the volume's actual password and re-run."
            exit 1
        fi
    fi

    # C-1: a converged database (marker present) without the copy that
    # lives with it: an install from before this fix, or one whose
    # LETTA_DIR copy was lost. Prove the password works before recording
    # it; otherwise recover with LEGACY_PG_PASSWORD, or stop with a named
    # error (fail closed: never guess and never fall back to trust).
    if [ "${PG_PW_MANAGED}" = "1" ] && [ -f "$PGDATA_DIR/.letta_v041_scram" ] && [ ! -f "$PG_PW_FILE" ]; then
        if PGPASSWORD="${POSTGRES_PASSWORD}" psql -h localhost -U "${POSTGRES_USER:-letta}" -d postgres -tAc "SELECT 1;" >/dev/null 2>&1; then
            write_pg_pw_copy
        elif [ -n "${LEGACY_PG_PASSWORD:-}" ] && PGPASSWORD="${LEGACY_PG_PASSWORD}" psql -h localhost -U "${POSTGRES_USER:-letta}" -d postgres >/dev/null 2>&1 <<PSQLRECOVER
ALTER USER ${POSTGRES_USER:-letta} WITH PASSWORD '${POSTGRES_PASSWORD}';
PSQLRECOVER
        then
            echo "Recovered the Postgres password with LEGACY_PG_PASSWORD; it now lives with the database."
            write_pg_pw_copy
        else
            echo "ERROR: the Postgres password for this database volume is unknown."
            echo "The generated password file (${LETTA_DIR:-/data/letta}/pg_password) is missing and the"
            echo "database has no copy of its own (C-1). Restore that file, or set LEGACY_PG_PASSWORD to the"
            echo "database's current password and re-run. Refusing to start without database authentication."
            exit 1
        fi
    fi

    # Set default connection URI for internal postgres
    export LETTA_PG_URI="postgresql://${POSTGRES_USER:-letta}:${POSTGRES_PASSWORD}@localhost:5432/${POSTGRES_DB:-letta}"
    echo "Using internal PostgreSQL at: localhost:5432 (scram-sha-256, generated password)"

    # v0.16.44: generate the encryption key file on first boot (only in
    # this internal-Postgres branch, after Postgres is ready and before the
    # migration). The helper exports nothing and never prints the key or
    # its length: the server reads the key from the file itself
    # (letta/settings.py). keys/ stays root:root 0700 — the ownership
    # handling earlier in this file deliberately leaves it alone.
    # shellcheck disable=SC1091
    # (the helper sits next to this script at runtime)
    . "${startup_dir}/encryption_key.sh"
    letta_ensure_key_file "${LETTA_DIR:-/data/letta}"
fi

# Attempt database migration
echo "Attempting to migrate database..."
if ! alembic upgrade head; then
    echo "ERROR: Database migration failed!"
    echo "Please check your database connection and try again."
    echo "If the problem persists, check the logs for more details."
    exit 1
fi
echo "Database migration completed successfully."

# v0.16.44: deployment preflight — converge stored secrets to the current
# encryption key and record the key check (Postgres only; skips elsewhere
# or without a key). Runs after the migration and before the collector and
# the server. Exit 2 (key mismatch) or 3 (ambiguous secrets) do NOT stop
# the container: Postgres stays up, the collector and the server do not
# start, and a maintenance responder serves 503 on $HOST:$PORT in the
# foreground so `docker exec … letta …` works for recovery. A restart
# re-runs the preflight; the key file is reused, never replaced.
# Exits 1 and 4 still stop the container with the same code.
echo "Running deployment preflight..."
if letta deployment preflight; then
    echo "Deployment preflight completed successfully."
else
    preflight_rc=$?
    case "$preflight_rc" in
        2|3)
            if [ "$preflight_rc" = "2" ]; then
                maintenance_reason="key_mismatch"
                echo "ERROR: deployment preflight: the configured encryption key is not the key the database was encrypted with (exit 2)."
            else
                maintenance_reason="ambiguous_secrets"
                echo "ERROR: deployment preflight: ambiguous stored secrets need a manual decision — see the preflight log (exit 3)."
            fi
            echo "Entering maintenance mode: Postgres stays up; the collector and the server do not start; a maintenance responder serves 503 on $HOST:$PORT."
            echo "Recovery: (1) run 'letta secrets reencrypt --apply --yes' with the current key (rows that decrypt are marked); (2) only rows that still fail: 'letta secrets reencrypt --apply --treat-ambiguous-as-plaintext --yes'; (3) restart, so the preflight writes the key check. Or 'letta deployment key-reset --discard-secrets --yes' to discard stored secrets."
            # exec the stdlib responder DIRECTLY (python3 + the file next to
            # this script): loading the letta CLI would import settings and
            # the DB module — exactly what maintenance mode must survive
            exec python3 "${startup_dir}/maintenance.py" --reason "$maintenance_reason" --host "$HOST" --port "$PORT"
            ;;
        4) echo "ERROR: deployment preflight: timed out waiting for the deployment advisory lock (exit 4)." ;;
        *) echo "ERROR: deployment preflight failed (exit $preflight_rc)." ;;
    esac
    exit "$preflight_rc"
fi

# Set permissions for tool execution directory if configured
if [ -n "$LETTA_SANDBOX_MOUNT_PATH" ]; then
    if ! chmod 777 "$LETTA_SANDBOX_MOUNT_PATH"; then
        echo "ERROR: Failed to set permissions for tool execution directory at: $LETTA_SANDBOX_MOUNT_PATH"
        echo "Please check that the directory exists and is accessible"
        exit 1
    fi
fi

# If ADE is enabled, add the --ade flag to the command
CMD="letta server --host $HOST --port $PORT"
if [ "${SECURE:-false}" = "true" ]; then
    CMD="$CMD --secure"
fi

# v0.16.42 (Phase 4): the collector's configs read LETTA_LOG_DIR. They named
# /root/.letta/logs, which v0.16.41 stopped using (LETTA_DIR is /data/letta),
# so the file exporter's directory did not exist and the filelog receiver
# tailed a file the server no longer writes. The app logs to
# ${LETTA_DIR:-~/.letta}/logs (letta/log.py); the collector now uses the same.
export LETTA_LOG_DIR="${LETTA_DIR:-${HOME:-/root}/.letta}/logs"
mkdir -p "${LETTA_LOG_DIR}" 2>/dev/null || true

# Start OpenTelemetry Collector in the background
if [ -n "$CLICKHOUSE_ENDPOINT" ] && [ -n "$CLICKHOUSE_PASSWORD" ]; then
    echo "Starting OpenTelemetry Collector with Clickhouse export..."
    CONFIG_FILE="/etc/otel/config-clickhouse.yaml"
elif [ -n "$SIGNOZ_ENDPOINT" ] && [ -n "$SIGNOZ_INGESTION_KEY" ]; then
    echo "Starting OpenTelemetry Collector with Signoz export..."
    CONFIG_FILE="/etc/otel/config-signoz.yaml"
else
    echo "Starting OpenTelemetry Collector with file export only..."
    CONFIG_FILE="/etc/otel/config-file.yaml"
fi

/usr/local/bin/otelcol-contrib --config "$CONFIG_FILE" &
OTEL_PID=$!

# Function to cleanup processes on exit
cleanup() {
    echo "Shutting down..."
    kill $OTEL_PID
    wait $OTEL_PID
}
trap cleanup EXIT

echo "Starting Letta Server at http://$HOST:$PORT..."
echo "Executing: $CMD"
exec $CMD
