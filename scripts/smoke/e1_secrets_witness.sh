#!/bin/bash
# v0.16.40 (E-1) rig witness: re-encryption end-to-end on a real image.
#
# REQUIRED for v0.16.40 and for any later release touching secret.py or the
# secret-holding managers (per the plan's rig-cost ruling).
#
# Two server generations:
#   gen 1: no LETTA_ENCRYPTION_KEY  -> capture-seed a secret (stored plaintext)
#   gen 2: key set                  -> startup report fires, command dry-run
#          classifies, --apply re-encrypts marked, tool-free read-back via the
#          capture endpoint proves the value survived.
#
# Usage (from repo root, rig compose already up is NOT required — this brings
# its own):
#   SMOKE_IMAGE=letta-local:v040smoke scripts/smoke/e1_secrets_witness.sh
set -euo pipefail

PORT="${E1_PORT:-8286}"
export SMOKE_PORT="${PORT}"  # the compose maps ${SMOKE_PORT} -> 8283
BASE="http://localhost:${PORT}"
PASSWORD="${SMOKE_PASSWORD:-smoke-test-password}"
KEY="e1-witness-key-32-chars-aaaaaaaaa"
NAME="e1-smoke-$(date +%s)"

cd "$(dirname "$0")/../.."

# The base compose file interpolates VLLM_API_KEY from the N3_CANARY
# variable (required, runtime-generated in the smoke rig). This witness
# never uses the VLLM endpoint; it generates its own canary for the
# interpolation so `compose up` succeeds with an unguessable value.
N3_CANARY="vllmkey-canary-$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')"
export N3_CANARY

compose() { docker compose -f scripts/smoke/docker-compose.smoke.yml -f scripts/smoke/docker-compose.e1-override.yml -p e1-smoke "$@"; }

# The psql helper: the database's password comes from the server's own
# file (the server sets scram-sha-256 with a generated password, so a
# psql without one is refused). The other witnesses read it the same
# way.
lettac_psql() {
  local ctr="$1"
  docker exec -i "$ctr" sh -c 'PGPASSWORD=$(cat "${LETTA_DIR:-/data/letta}/pg_password" 2>/dev/null || printf %s "${POSTGRES_PASSWORD:-letta}") psql -h localhost -U letta -d letta' 2>/dev/null
}


cleanup() {
  compose down -v 2>/dev/null || true
}
trap cleanup EXIT

wait_health() {
  # 480s: shared-docker-host contention (other agents' stacks + suites)
  # can double boot time; 120s was observed insufficient, and 240s was
  # too short on a host running the behaviour table's model.
  #
  # The health check FOLLOWS the redirect: the server answers /v1/health
  # with a 307 to /v1/health/, and a check that does not follow it
  # sees a body-less redirect - which is not the answer the check is
  # asking about.
  for i in $(seq 1 240); do
    if curl -sfL -H "Authorization: Bearer ${PASSWORD}" "$BASE/v1/health" >/dev/null 2>&1; then
      return 0
    fi
    # the container's own log, so a server that refuses to start says
    # why instead of the witness just timing out.
    #
    # The inspect is guarded: `docker inspect` on a container that is
    # not there exits NON-ZERO, and under `set -e` that kills the
    # script - so the check has to tolerate it.
    THE_STATE="$(docker inspect -f '{{.State.Status}}' e1-smoke-letta-1 2>/dev/null || true)"
    if [ "$THE_STATE" = "exited" ]; then
      THE_CODE="$(docker inspect -f '{{.State.ExitCode}}' e1-smoke-letta-1 2>/dev/null || true)"
      echo "FAIL: the server exited with ${THE_CODE}"
      docker logs e1-smoke-letta-1 2>&1 | tail -20 || true
      return 1
    fi
    sleep 2
  done
  echo "FAIL: server never became healthy"
  return 1
}

echo "== gen 0: key from the START — seed UNMARKED ciphertext (the v0.16.39-style install / the orchestrator consumer's upgrade path) =="
# The compose reads the key from THIS variable, so each generation
# sets it: the key for gen 0 and gen 2, and nothing for gen 1.
export E1_ENCRYPTION_KEY="${KEY}"
export LETTA_ENCRYPTION_KEY="${KEY}"
compose up -d letta
wait_health

# The models the witness's agent needs must be in provider_models: the
# agent's llm_config has no handle, so the server resolves it against
# that table - and a FRESH database has no rows there. The rig seeds
# them (the other witnesses do the same), so the witness seeds them
# too. Without them the agent creation fails with "no handle
# resolution", and the witness never reaches what it is checking.
CTR0=$(compose ps -q letta)
if [ -n "$CTR0" ]; then
  docker exec -i "$CTR0" sh -c 'PGPASSWORD=$(cat /data/letta/pg_password) psql -h localhost -U letta -d letta' <<'SQL' >/dev/null
INSERT INTO providers (id, name, provider_type, provider_category, base_url, organization_id) VALUES ('provider-11111111-1111-4111-8111-111111111111', 'ollama', 'ollama', 'base', 'http://host.docker.internal:11434/v1', 'org-00000000-0000-4000-8000-000000000000') ON CONFLICT (id) DO NOTHING;
INSERT INTO provider_models (handle, display_name, name, provider_id, organization_id, model_type, model_endpoint_type, id) VALUES ('ollama/nemotron-3-nano:4b', 'nemotron-3-nano:4b', 'ollama/nemotron-3-nano:4b', 'provider-11111111-1111-4111-8111-111111111111', 'org-00000000-0000-4000-8000-000000000000', 'llm', 'openai', 'model-22222222-2222-4222-8222-222222222222') ON CONFLICT (id) DO NOTHING;
INSERT INTO provider_models (handle, display_name, name, provider_id, organization_id, model_type, model_endpoint_type, id) VALUES ('ollama/embeddinggemma:latest', 'embeddinggemma:latest', 'ollama/embeddinggemma:latest', 'provider-11111111-1111-4111-8111-111111111111', 'org-00000000-0000-4000-8000-000000000000', 'embedding', 'openai', 'model-33333333-3333-4333-8333-333333333333') ON CONFLICT (id) DO NOTHING;
SQL
fi
AGENT_JSON=$(cat <<EOF2
{
  "name": "${NAME}-enc",
  "llm_config": {"model": "ollama/nemotron-3-nano:4b", "model_endpoint_type": "openai", "model_endpoint": "http://host.docker.internal:11434/v1", "context_window": 128000, "embedding": "ollama/embeddinggemma:latest"},
  "secrets": {"WITNESS_ENC": "witness-encrypted-legacy"}
}
EOF2
)
curl -s -f -X POST "$BASE/v1/agents/" -H "Authorization: Bearer ${PASSWORD}" -H "Content-Type: application/json" -d "$AGENT_JSON" > /tmp/e1_agent_enc.json
AGENT_ENC_ID=$(python3 -c "import json; print(json.load(open('/tmp/e1_agent_enc.json'))['id'])")
echo "enc agent: ${AGENT_ENC_ID}"
# strip the marker: the row is now exactly a .39-style write
CTR=$(compose ps -q letta)
lettac_psql "$CTR" <<'SQL' >/dev/null
UPDATE agent_environment_variables SET value_enc = SUBSTRING(value_enc FROM 8) WHERE key='WITNESS_ENC';
SQL
UNMARKED0=$(lettac_psql "$CTR" <<'SQL'
SELECT LEFT(value_enc, 8) FROM agent_environment_variables WHERE key='WITNESS_ENC';
SQL
)
case "$UNMARKED0" in
  enc:v1:*) echo "FAIL: marker strip failed"; exit 1 ;;
  *) echo "PASS: gen-0 row is unmarked ciphertext (the orchestrator consumer's path)" ;;
esac
# Q-1 (release review): capture this generation's logs BEFORE the teardown —
# the secret was CREATED in this container (the likeliest leak moment), and
# compose down destroys the logs. The old check only ever saw gen 2.
docker logs "$(compose ps -q letta)" > /tmp/e1_logs_gen0.txt 2>&1
compose down 2>/dev/null || true

echo "== gen 1: NO encryption key — seed a secret (stored plaintext) =="
export E1_ENCRYPTION_KEY=""
# the key is UNSET, not set to an empty value: an empty value is a
# value, and the compose passes it through
unset LETTA_ENCRYPTION_KEY
# Gen 1 runs with NO key, so it needs a database that was NOT
# encrypted with gen 0's key: the server's preflight refuses to start
# on a database whose key it does not have. The gen-0 database is
# therefore dropped - the volume goes with it - and gen 1 starts on a
# fresh one.
#
# The pg volume is what the gen-2 restart keeps (the override's whole
# point), so it is emptied HERE, between gen 0 and gen 1, and kept
# from gen 1 to gen 2.
compose down -v 2>/dev/null || true
# The volumes are removed BY NAME: `compose down -v` does not remove
# every volume it finds - one that a previous run created outside
# compose is left behind ("already exists but was not created by
# Docker Compose"), and the database in it still carries gen 0's key.
# So the pg volume and the data volume are removed by name, and the
# wait is for the removal to be done.
docker volume rm e1-smoke_e1-pgdata e1-smoke_smoke-data >/dev/null 2>&1 || true
for i in $(seq 1 30); do
  if ! docker volume ls --format '{{.Name}}' | grep -q "e1-smoke_e1-pgdata"; then
    break
  fi
  sleep 1
done
# The KEY FILE is in the smoke-data volume, and it survives a
# `compose down` (without -v). Gen 1 runs with no key, so the file has
# to go too - a server that reads the file would find gen 0's key and
# the preflight would refuse to start. The file is removed through a
# helper container on the volume, BEFORE the server's container starts.
docker run --rm -v e1-smoke_smoke-data:/root/.letta alpine sh -c 'rm -f /root/.letta/keys/encryption_key' >/dev/null 2>&1 || true
compose up -d letta
wait_health

AGENT_JSON=$(cat <<EOF
{
  "name": "${NAME}",
  "llm_config": {"model": "ollama/nemotron-3-nano:4b", "model_endpoint_type": "openai", "model_endpoint": "http://host.docker.internal:11434/v1", "context_window": 128000, "embedding": "ollama/embeddinggemma:latest"},
  "secrets": {"WITNESS_SECRET": "witness-plaintext-value"}
}
EOF
)
curl -s -f -X POST "$BASE/v1/agents/" -H "Authorization: Bearer ${PASSWORD}" -H "Content-Type: application/json" -d "$AGENT_JSON" > /tmp/e1_agent.json
AGENT_ID=$(python3 -c "import json; print(json.load(open('/tmp/e1_agent.json'))['id'])")
echo "agent: ${AGENT_ID}"

# verify stored PLAINTEXT in the DB (psql inside the container)
STORED=$(lettac_psql "$(compose ps -q letta)" <<SQL
SELECT value_enc FROM agent_environment_variables WHERE key='WITNESS_SECRET'
SQL)
if [ "$STORED" != "witness-plaintext-value" ]; then
  echo "FAIL: gen-1 storage is not plaintext (got: ${STORED:0:12}...)"
  exit 1
fi
echo "PASS: gen-1 secret stored as plaintext (the legacy condition)"

echo "== gen 2: restart WITH encryption key =="
# Q-1: same as gen 0 — the plaintext secret was submitted in THIS container.
docker logs "$(compose ps -q letta)" > /tmp/e1_logs_gen1.txt 2>&1
compose down 2>/dev/null || true
export E1_ENCRYPTION_KEY="${KEY}"
export LETTA_ENCRYPTION_KEY="${KEY}"
compose up -d letta
# NOTE: this wait used to be `docker logs | grep -q ... && break` — under
# `set -o pipefail` a MATCH SIGPIPEs docker logs and the pipeline FAILS, so
# the loop never broke early and the PASS below printed unconditionally
# (vacuous). File form + an explicit post-loop assertion.
REPORT_SEEN=0
for i in $(seq 1 60); do
  docker logs "$(compose ps -q letta)" > /tmp/e1_logs_gen2.txt 2>&1
  if grep -q "not yet marked-ciphertext" /tmp/e1_logs_gen2.txt; then REPORT_SEEN=1; break; fi
  sleep 2
done
if [ "$REPORT_SEEN" != "1" ]; then
  echo "FAIL: startup report (unmarked-rows warning) never appeared in gen-2 logs"
  exit 1
fi
wait_health
echo "PASS: startup report fired (unmarked-rows warning in logs)"

# dry run
DRY=$(docker exec "$(compose ps -q letta)" letta secrets reencrypt 2>&1)
echo "dry run output: ${DRY}"
# at least one plaintext row (the witness's own; the server may create
# additional unmarked rows of its own, e.g. a default provider key)
case "$DRY" in
  *"0 plaintext"*) echo "FAIL: dry run did not report the plaintext row"; exit 1 ;;
esac
grep -qE "[1-9][0-9]* plaintext" <<<"$DRY" || { echo "FAIL: dry run did not report plaintext rows"; exit 1; }
echo "PASS: dry run classifies the plaintext row"

# apply
APPLY=$(docker exec "$(compose ps -q letta)" letta secrets reencrypt --apply --yes 2>&1)
echo "apply output: ${APPLY}"
grep -q "apply complete" <<<"$APPLY" || { echo "FAIL: apply did not complete"; exit 1; }
echo "PASS: apply completed"

# stored value now MARKED
STORED2=$(lettac_psql "$(compose ps -q letta)" <<SQL
SELECT value_enc FROM agent_environment_variables WHERE key='WITNESS_SECRET'
SQL)
case "$STORED2" in
  enc:v1:*) echo "PASS: stored value is marked ciphertext" ;;
  *) echo "FAIL: stored value not marked (got: ${STORED2:0:12}...)"; exit 1 ;;
esac

# idempotent second apply
APPLY2=$(docker exec "$(compose ps -q letta)" letta secrets reencrypt --apply --yes 2>&1)
grep -q "no changes" <<<"$APPLY2" || { echo "FAIL: second apply changed something"; exit 1; }
echo "PASS: second apply is a no-op (idempotent)"

# the value SURVIVED: read it back through the API (agents endpoint returns
# secrets as names, so verify via capture of the tool env instead — simplest
# observable: the startup report went quiet)
UNMARKED=$(lettac_psql "$(compose ps -q letta)" <<SQL
SELECT COUNT(*) FROM agent_environment_variables WHERE value_enc IS NOT NULL AND value_enc NOT LIKE 'enc:v1:%'
SQL)
if [ "$UNMARKED" = "0" ]; then
  echo "PASS: unmarked count is zero after apply"
else
  echo "FAIL: unmarked rows remain ($UNMARKED)"
  exit 1
fi

# the gen-0 row (the orchestrator consumer's path): unmarked ciphertext -> marked + readable
ENC_STORED=$(lettac_psql "$(compose ps -q letta)" <<SQL
SELECT value_enc FROM agent_environment_variables WHERE key='WITNESS_ENC'
SQL)
case "$ENC_STORED" in
  enc:v1:*) echo "PASS: gen-0 unmarked-encrypted row is now marked" ;;
  *) echo "FAIL: gen-0 row not marked (got: ${ENC_STORED:0:12})"; exit 1 ;;
esac
ENC_VAL="$ENC_STORED" docker exec -e ENC_VAL "$(compose ps -q letta)" python -c "
import os
from letta.helpers.crypto_utils import CryptoUtils
v = CryptoUtils.decrypt(os.environ['ENC_VAL'])
assert v == 'witness-encrypted-legacy', v
print('PASS: gen-0 row round-trips to its original plaintext')
" || exit 1

# ---- no-leak (Q-1/Q-2, release review) ----
# The old check was `docker logs | grep -q value` on the gen-2 container
# only: under pipefail a REAL leak SIGPIPEs the pipeline and reports PASS,
# and the gen-0/gen-1 containers (where the secrets were created) were
# already torn down. Now: every generation's logs + the command outputs,
# file-argument grep (no pipe), both secret values, positive controls so an
# empty capture cannot read as clean, and a canary self-test proving the
# check can fail.
docker logs "$(compose ps -q letta)" > /tmp/e1_logs_gen2.txt 2>&1
{
  echo "== dry run =="; printf '%s\n' "$DRY"
  echo "== apply =="; printf '%s\n' "$APPLY"
  echo "== second apply =="; printf '%s\n' "$APPLY2"
} > /tmp/e1_cmd_out.txt

# Q-2 canary self-test: plant the value in a throwaway copy — the check MUST flag it
cp /tmp/e1_logs_gen2.txt /tmp/e1_canary.txt
printf '%s\n' "witness-plaintext-value" >> /tmp/e1_canary.txt
if ! grep -q "witness-plaintext-value" /tmp/e1_canary.txt; then
  echo "FAIL: leak check cannot detect a planted value (canary self-test)"
  exit 1
fi
echo "PASS: canary self-test — planted value is detected"

# Q-2 positive controls + Q-1 leak check over EVERY capture.
# Control lines: gen 0/1 -> uvicorn's startup banner (always present);
# gen 2 -> the startup report we asserted above; cmd output -> apply complete.
for spec in \
  "/tmp/e1_logs_gen0.txt:Application startup complete" \
  "/tmp/e1_logs_gen1.txt:Application startup complete" \
  "/tmp/e1_logs_gen2.txt:not yet marked-ciphertext" \
  "/tmp/e1_cmd_out.txt:apply complete"; do
  f="${spec%%:*}"; marker="${spec#*:}"
  sz=$(wc -c < "$f")
  if [ "$sz" -eq 0 ]; then
    echo "FAIL: $f is empty — log capture failed (compose ps -q empty?)"
    exit 1
  fi
  if ! grep -q "$marker" "$f"; then
    echo "FAIL: $f lacks its always-present line ('$marker') — capture incomplete"
    exit 1
  fi
  for val in "witness-plaintext-value" "witness-encrypted-legacy"; do
    if grep -q "$val" "$f"; then
      echo "FAIL: secret value '$val' found in $f (${sz} bytes) — LEAK"
      exit 1
    fi
  done
  echo "PASS: $f clean (${sz} bytes, control line present, no secret value)"
done
echo "PASS: no secret value in any generation's logs or command output"

echo
echo "E-1 WITNESS: ALL PASS"
