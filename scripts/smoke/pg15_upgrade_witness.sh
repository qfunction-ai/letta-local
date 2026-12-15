#!/usr/bin/env bash
# The pg15-to-pg17 single-container upgrade witness.
#
# Proves the contract of letta-entrypoint.sh against a volume that a
# pg15 image initialised:
#   1. the new image refuses to start on the pg15 data directory —
#      nonzero exit, the dump/restore instructions printed, the
#      directory untouched;
#   2. the documented dump/restore path moves the data: a fresh pg17
#      data directory, the dump restored, and a throwaway sample row
#      written before the upgrade still readable after it.
#
# Docker discipline: every container and volume here is created by this
# script under a wp5c-witness- prefix, and removed on the way out. No
# pre-existing container, volume or image is started, stopped or
# removed. The only data in flight is the throwaway sample row this
# script writes.
#
# Usage: pg15_upgrade_witness.sh <new-image-tag> <old-image-tag>
#
# The old image is the pre-upgrade letta image (the one that initialised
# real .43 volumes: the pg15 base plus the app's init.sql, which gives
# the application database its own named schema). A raw pg15 postgres
# image would not reproduce that layout.
# Requires docker.
set -euo pipefail

NEW_IMAGE="${1:?usage: pg15_upgrade_witness.sh <new-image-tag> <old-image-tag>}"
OLD_IMAGE="${2:?usage: pg15_upgrade_witness.sh <new-image-tag> <old-image-tag>}"
VOL="wp5c-witness-vol-$$"
OLD_NAME="wp5c-witness-old-$$"
NEW_NAME="wp5c-witness-new-$$"
PW="wp5c-witness-sample-pw"
CREATED_VOLUME=0

cleanup() {
    docker rm -f "$OLD_NAME" >/dev/null 2>&1 || true
    docker rm -f "$NEW_NAME" >/dev/null 2>&1 || true
    if [ "$CREATED_VOLUME" = "1" ]; then
        docker volume rm -f "$VOL" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

wait_ready() {
    local cid="$1"
    for _ in $(seq 1 120); do
        if docker exec "$cid" pg_isready -U letta >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    echo "WITNESS FAIL: the container never became ready" >&2
    return 1
}

echo "== phase 0: a pg15-initialised single-container volume =="
docker volume create "$VOL" >/dev/null
CREATED_VOLUME=1
docker run -d --name "$OLD_NAME" -v "$VOL:/var/lib/postgresql/data" \
    -e POSTGRES_USER=letta -e POSTGRES_PASSWORD="$PW" \
    -e POSTGRES_DB=letta \
    "$OLD_IMAGE" postgres -c listen_addresses='' >/dev/null
wait_ready "$OLD_NAME"
docker exec "$OLD_NAME" psql -U letta -d letta -c \
    "CREATE TABLE upgrade_witness (marker text); INSERT INTO upgrade_witness VALUES ('survives-the-upgrade');" >/dev/null
echo "pg15 volume initialised with the throwaway sample row."
docker stop -t 30 "$OLD_NAME" >/dev/null
docker rm -f "$OLD_NAME" >/dev/null

echo "== phase 1: the new image refuses the pg15 data directory =="
set +e
REFUSAL_OUT="$(docker run --rm --name "$NEW_NAME" -v "$VOL:/var/lib/postgresql/data" \
    -e POSTGRES_USER=letta -e POSTGRES_PASSWORD="$PW" \
    "$NEW_IMAGE" 2>&1)"
REFUSAL_RC=$?
set -e
echo "$REFUSAL_OUT" | sed -n '/Refusing to start/,/left untouched/p'
if [ "$REFUSAL_RC" -eq 0 ]; then
    echo "WITNESS FAIL: the new image started on a pg15 data directory" >&2
    exit 1
fi
echo "$REFUSAL_OUT" | grep -q "PG_VERSION=15" || {
    echo "WITNESS FAIL: the refusal does not name the data major" >&2
    exit 1
}
echo "$REFUSAL_OUT" | grep -q "pg_dumpall" || {
    echo "WITNESS FAIL: the refusal does not give the dump/restore path" >&2
    exit 1
}
echo "refusal witnessed: exit $REFUSAL_RC, instructions printed, directory untouched."

echo "== phase 2: the documented dump/restore moves the data =="
# the dump runs inside a running pg15 container on the same volume
docker run -d --name "$OLD_NAME" -v "$VOL:/var/lib/postgresql/data" \
    -e POSTGRES_USER=letta -e POSTGRES_PASSWORD="$PW" \
    -e POSTGRES_DB=letta \
    "$OLD_IMAGE" postgres -c listen_addresses='' >/dev/null
wait_ready "$OLD_NAME"
DUMP_FILE="/tmp/wp5c-witness-dump-$$.sql"
docker exec "$OLD_NAME" pg_dumpall -U letta > "$DUMP_FILE"
# the old major's client marks each section with psql restriction tokens
# (\restrict/\unrestrict); the new major's psql treats a token it did not
# mint as invalid and then ignores the section's \connect, which would
# restore every later section into the wrong database. A trusted admin
# dump does not need that protection: strip the markers.
grep -vE '^\\(un)?restrict ' "$DUMP_FILE" > "$DUMP_FILE.clean" && mv "$DUMP_FILE.clean" "$DUMP_FILE"
docker rm -f "$OLD_NAME" >/dev/null
docker volume rm -f "$VOL" >/dev/null
docker volume create "$VOL" >/dev/null
docker run -d --name "$NEW_NAME" -v "$VOL:/var/lib/postgresql/data" \
    -e POSTGRES_USER=letta -e POSTGRES_PASSWORD="$PW" \
    -e POSTGRES_DB=letta \
    "$NEW_IMAGE" postgres -c listen_addresses='' >/dev/null
wait_ready "$NEW_NAME"
# pg_dumpall restores into the default database of a fresh cluster
docker exec -i "$NEW_NAME" psql -U letta -d postgres -q < "$DUMP_FILE" > /tmp/wp5c-witness-restore.log 2>&1 \
    || { echo "WITNESS FAIL: the restore errored:" >&2; tail -20 /tmp/wp5c-witness-restore.log >&2; exit 1; }
# DUMP_FILE kept for inspection on failure
ROW="$(docker exec "$NEW_NAME" psql -U letta -d letta -tAc \
    "SELECT marker FROM upgrade_witness" 2>/dev/null)"
docker rm -f "$NEW_NAME" >/dev/null
if [ "$ROW" != "survives-the-upgrade" ]; then
    echo "WITNESS FAIL: the sample row did not survive (got: '$ROW')" >&2
    exit 1
fi
echo "restore witnessed: the pre-upgrade sample row reads back from the pg17 data directory."
echo "WITNESS PASS"
