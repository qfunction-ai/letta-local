#!/usr/bin/env bash
# C-1 / C-2 witness v2 (reviewer-authored, Protocol v1.1; commit unchanged as
# scripts/smoke/pg_password_witness.sh). v2: boot() pins the environment
# (v1 inherited the image's PGDATA and failed inside the image).
#
# Runs letta/server/startup.sh (or $STARTUP) against a simulated Postgres
# (stub entrypoint / psql / pg_isready / alembic that keep the database's
# password and pg_hba in a temp PGDATA) through the volume layouts an
# operator can actually have, and checks that the server either reaches its
# start line or stops with a NAMED error, never a silent exit and never a
# lock-out.
#   A  .40.1 volume at /root/.letta + named pgdata: boot .41 once on the old
#      mount, migrate (same volume at /data/letta), recreate      -> all start
#   B  fresh .41 with ONLY pgdata on a volume, recreated twice    -> all start
#   C  pre-.41 db, password not 'letta', scram hba: no LEGACY     -> named ERROR
#                                              with LEGACY_PG_PASSWORD -> start
#   D  fresh .41 with both volumes, recreated                     -> start
#   E  pre-.41 db (trust/'letta') with /data/letta from the start -> start
#   F  converged .41 install from before C-1 (marker + LETTA_DIR copy only),
#      then /data/letta lost                                      -> start
#   G  converged db, no copy anywhere: no LEGACY -> named ERROR; LEGACY -> start
# Verdicts: PASS / FAIL. Exit 0 only when every verdict PASSes.
# Usage (Linux userland; run it inside the image as in the kickoff):
#   docker run --rm -v "$PWD":/w -w /w --entrypoint bash letta-local:v041-dev scripts/smoke/pg_password_witness.sh
#   STARTUP=/path/to/other/startup.sh ...   (e.g. the pre-fix file for the red run)
set -uo pipefail
SRC="${STARTUP:-letta/server/startup.sh}"
[ -f "$SRC" ] || { echo "FAIL  startup script not found: $SRC"; exit 1; }
echo "== pg_password witness: $SRC sha256 $(sha256sum "$SRC" | cut -c1-64)"
ROOT="$(mktemp -d)"; trap 'rm -rf "$ROOT"' EXIT
PASS=0; FAIL=0
ok()  { echo "  PASS  $1"; PASS=$((PASS + 1)); }
bad() { echo "  FAIL  $1"; FAIL=$((FAIL + 1)); }

new_world() {  # $1 = name -> sets T, builds the parametrized startup.sh + stubs
  T="$ROOT/$1"; mkdir -p "$T/bin"
  sed -e "s#/root/.letta#$T/root_letta#g" -e "s#/data/letta#$T/data_letta#g" \
      -e "s#/usr/local/bin/docker-entrypoint.sh#$T/bin/pg-entrypoint#g" \
      -e "s#/var/lib/postgresql/data#$T/pgdata#g" \
      -e "s#/usr/local/bin/otelcol-contrib#true#g" \
      -e 's#^exec \$CMD#echo "REACHED SERVER START"; exit 0#' "$SRC" > "$T/startup.sh"
  cat > "$T/bin/pg-entrypoint" <<'S'
#!/bin/bash
D="$PGDATA_SIM"
if [ ! -f "$D/PG_VERSION" ]; then mkdir -p "$D"; echo 15 > "$D/PG_VERSION"; printf '%s' "$POSTGRES_PASSWORD" > "$D/.pw"; printf 'local all all scram-sha-256\nhost all all 127.0.0.1/32 scram-sha-256\n' > "$D/pg_hba.conf"; echo "[sim] initdb"; fi
S
  cat > "$T/bin/psql" <<'S'
#!/bin/bash
D="$PGDATA_SIM"; in=""; [ -t 0 ] || case " $* " in *" -tAc "*) ;; *) in="$(timeout 2 cat 2>/dev/null)";; esac
for a in "$@"; do case "$a" in SELECT*) in="$a";; esac; done
if grep -qE '^host .* trust' "$D/pg_hba.conf"; then :; elif [ "${PGPASSWORD:-}" != "$(cat "$D/.pw")" ]; then echo "psql: FATAL: password authentication failed" >&2; exit 2; fi
if echo "$in" | grep -q "ALTER USER"; then p="$(echo "$in" | sed -E "s/.*PASSWORD '([^']*)'.*/\1/")"; printf '%s' "$p" > "$D/.pw"; fi
exit 0
S
  cat > "$T/bin/alembic" <<'S'
#!/bin/bash
D="$PGDATA_SIM"; pw="$(echo "$LETTA_PG_URI" | sed -E 's#postgresql://[^:]*:([^@]*)@.*#\1#')"
if grep -qE '^host .* trust' "$D/pg_hba.conf" || [ "$pw" = "$(cat "$D/.pw")" ]; then echo "[sim] alembic ok"; exit 0; fi
echo "[sim] alembic: FATAL password authentication failed"; exit 1
S
  printf '#!/bin/sh\nsleep 0.2; [ -f "$PGDATA_SIM/pg_hba.conf" ]\n' > "$T/bin/pg_isready"
  for s in gosu letta redis-server redis-cli; do printf '#!/bin/sh\nexit 0\n' > "$T/bin/$s"; done
  chmod +x "$T/bin/"*
}
legacy_db() {  # $1 = db password, $2 = hba (trust|scram)
  mkdir -p "$T/pgdata"; echo 15 > "$T/pgdata/PG_VERSION"; printf '%s' "$1" > "$T/pgdata/.pw"
  if [ "$2" = trust ]; then printf 'local all all trust\nhost all all 127.0.0.1/32 trust\nhost all all all scram-sha-256\n' > "$T/pgdata/pg_hba.conf"
  else printf 'local all all scram-sha-256\nhost all all 127.0.0.1/32 scram-sha-256\n' > "$T/pgdata/pg_hba.conf"; fi
}
boot() {  # extra env as args; prints the boot's key lines; sets OUT
  # v2: pin every variable startup.sh reads from the environment. The image
  # sets PGDATA, POSTGRES_USER and POSTGRES_PASSWORD (ENV); v1 left PGDATA
  # pointing at the container's real data dir, so scenarios shared one
  # password file. -u first, then the scenario's own assignments ("$@").
  OUT="$(timeout 30 env -u LETTA_PG_URI -u LETTA_DIR -u LEGACY_PG_PASSWORD -u PGPASSWORD \
      -u POSTGRES_HOST_AUTH_METHOD -u POSTGRES_INITDB_ARGS \
      PGDATA="$T/pgdata" POSTGRES_USER=letta POSTGRES_PASSWORD=letta POSTGRES_DB=letta \
      "$@" PATH="$T/bin:$PATH" PGDATA_SIM="$T/pgdata" LETTA_REDIS_HOST=ext HOME="$T" sh "$T/startup.sh" </dev/null 2>&1)"
  OUT="$OUT
[rc=$?]"
}
expect_start() {  # $1 = label
  if grep -q "REACHED SERVER START" <<< "$OUT"; then ok "$1 (server starts)"
  else bad "$1 (no server start: $(grep -E 'ERROR|FATAL|rc=' <<< "$OUT" | tr '\n' ' ' | head -c 220))"; fi
}
expect_named_error() {  # $1 = label, $2 = regex the error must match
  if grep -q "REACHED SERVER START" <<< "$OUT"; then bad "$1 (started; expected a named refusal)"
  elif grep -qE "$2" <<< "$OUT"; then ok "$1 (named refusal: $(grep -m1 -E "$2" <<< "$OUT" | head -c 120))"
  else bad "$1 (stopped without a named error: $(tail -2 <<< "$OUT" | tr '\n' ' ' | head -c 200))"; fi
}

new_world A; mkdir -p "$T/root_letta/agent_files/agent-1"; legacy_db letta trust
boot; expect_start "A1 .41 on the old mount"
rm -rf "$T/data_letta"; mv "$T/root_letta" "$T/data_letta"
boot; expect_start "A2 after the migration (same volume at /data/letta)"
boot; expect_start "A3 recreated again"

new_world B
boot; expect_start "B1 fresh, only pgdata on a volume"
rm -rf "$T/data_letta"; boot; expect_start "B2 recreated (no /data/letta volume)"
rm -rf "$T/data_letta"; boot; expect_start "B3 recreated again"

new_world C; legacy_db custompw scram
boot; expect_named_error "C1 pre-.41 db, unknown password, no LEGACY_PG_PASSWORD" "ERROR:.*(LEGACY_PG_PASSWORD|legacy password)"
boot LEGACY_PG_PASSWORD=custompw; expect_start "C2 with LEGACY_PG_PASSWORD"

new_world D
boot; expect_start "D1 fresh, both volumes"
boot; expect_start "D2 recreated"

new_world E; legacy_db letta trust
boot; expect_start "E1 pre-.41 db with /data/letta from the start"
boot; expect_start "E2 recreated"

new_world F; legacy_db existingpw scram; touch "$T/pgdata/.letta_v041_scram"; mkdir -p "$T/data_letta"; printf existingpw > "$T/data_letta/pg_password"
boot; expect_start "F1 converged install from before C-1"
rm -rf "$T/data_letta"; boot; expect_start "F2 then /data/letta lost"

new_world G; legacy_db lostpw scram; touch "$T/pgdata/.letta_v041_scram"
boot; expect_named_error "G1 converged db, password lost, no LEGACY_PG_PASSWORD" "ERROR:.*password.*unknown"
boot LEGACY_PG_PASSWORD=lostpw; expect_start "G2 recovered with LEGACY_PG_PASSWORD"
rm -rf "$T/data_letta"; boot; expect_start "G3 recreated after the recovery"

echo "== pg_password witness: PASS=${PASS} FAIL=${FAIL} (expected 17 PASS) =="
[ "${FAIL}" -eq 0 ] && [ "${PASS}" -eq 17 ] && exit 0
exit 1
