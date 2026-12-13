#!/bin/sh
# The letta image entrypoint: a fail-closed check on the embedded
# postgres data directory major, then the pgvector base entrypoint.
#
# Scope: this check runs ONLY when the container manages its own
# embedded postgres — the single-container mode where the data
# directory lives inside the image's volume. When the app is pointed at
# an external database (a full LETTA_PG_URI, or the LETTA_PG_* fields),
# the check inspects and touches nothing: the data directory belongs to
# another image matched to its own major.
#
# An empty or missing data directory initialises as before.
#
# A data directory initialised by a DIFFERENT postgres major — older or
# newer — is refused before initdb, pg_ctl or the base entrypoint can
# touch it: postgres cannot read a foreign-major directory, and this
# image will not initialise over it or delete it. The refusal prints
# the supported path (dump from the old major, restore into a fresh
# one) and exits nonzero. Compose deployments and external databases
# are unaffected.
set -e

# An external database owns the data: this image's entrypoint must not
# even look at the local data directory.
if [ -n "${LETTA_PG_URI:-}" ] || [ -n "${LETTA_PG_HOST:-}" ]; then
    exec docker-entrypoint.sh "$@"
fi

PGDATA_DIR="${PGDATA:-/var/lib/postgresql/data}"
if [ -f "$PGDATA_DIR/PG_VERSION" ] && [ -s "$PGDATA_DIR/PG_VERSION" ]; then
    DATA_MAJOR="$(tr -d '[:space:]' < "$PGDATA_DIR/PG_VERSION")"
    BIN_MAJOR="$(pg_config --version | sed -E 's/^PostgreSQL ([0-9]+).*/\1/')"
    if [ -n "$DATA_MAJOR" ] && [ "$DATA_MAJOR" != "$BIN_MAJOR" ]; then
        cat >&2 <<EOF

This image ships postgres ${BIN_MAJOR}, but the data directory at
${PGDATA_DIR} was initialised by postgres ${DATA_MAJOR}
(PG_VERSION=${DATA_MAJOR}). Refusing to start: postgres cannot read a
foreign-major data directory, and this image will not initialise over
it or remove it.

To move the data to this major, from the old image:

  pg_dumpall -U <superuser> > letta-dump.sql

strip the old client's restriction markers (the new client refuses a
marker it did not mint and would restore the later sections into the
wrong database):

  grep -vE '^\\\\(un)?restrict ' letta-dump.sql > letta-dump.clean.sql

then start this image against an EMPTY data directory with the command
overridden so no server, migrations or seed run
(docker run -d ... <image> postgres -c listen_addresses=''), restore
into it:

  psql -U <superuser> -d postgres -f letta-dump.clean.sql

stop that container, and start the image normally on the same volume.

The data directory was left untouched.

EOF
        exit 1
    fi
fi

exec docker-entrypoint.sh "$@"
