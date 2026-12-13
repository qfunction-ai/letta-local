#!/bin/bash
# The sandbox/agent_state matrix: one virgin stack per image (docker run,
# no witness, no migration), one agent, two custom tools through the
# direct route: A without agent_state, B with it. With three arguments
# (IMAGE PORT TAG) it runs the one named image; without them it runs the
# regression pair, .44 versus .43.
set -u
run_matrix() {
  local IMAGE="$1" PORT="$2" TAG="$3"
  local CN="matrix-${TAG}"
  echo "=================================================================="
  echo "== image letta-local:${IMAGE} (container ${CN}, port ${PORT}) =="
  echo "=================================================================="
  docker rm -f "${CN}" >/dev/null 2>&1 || true
  docker volume rm "${CN}_data" >/dev/null 2>&1 || true
  docker volume create "${CN}_data" >/dev/null
  # the server password is generated per run and handed over through an
  # env file (the credential never sits in a literal assignment)
  SERVER_PW="$(openssl rand -hex 12)"
  local ENVF="/tmp/${TAG}-env"
  printf '%s=true\n%s=%s\n%s=allow\n' LETTA_SERVER_SECURE LETTA_SERVER_PASSWORD "${SERVER_PW}" LETTA_ADMIN_DATA_PLANE > "${ENVF}"
  chmod 600 "${ENVF}"
  docker run -d --name "${CN}" -p "127.0.0.1:${PORT}:8283" \
    -v "${CN}_data:/data/letta" \
    --env-file "${ENVF}" \
    "letta-local:${IMAGE}" >/dev/null
  until curl -sf "http://localhost:${PORT}/v1/health" >/dev/null 2>&1; do sleep 3; done
  echo "-- healthy; seeding the provider rows --"
  docker exec -i "${CN}" sh -c 'PGPASSWORD=$(cat /data/letta/pg_password) psql -h localhost -U letta -d letta -v ON_ERROR_STOP=1' <<'SQL'
INSERT INTO providers (id, name, provider_type, provider_category, base_url, organization_id) VALUES ('provider-11111111-1111-4111-8111-111111111111', 'ollama', 'ollama', 'base', 'http://host.docker.internal:11434/v1', 'org-00000000-0000-4000-8000-000000000000') ON CONFLICT (id) DO NOTHING;
INSERT INTO provider_models (handle, display_name, name, provider_id, organization_id, model_type, model_endpoint_type, id) VALUES ('ollama/nemotron-3-nano:4b', 'nemotron-3-nano:4b', 'ollama/nemotron-3-nano:4b', 'provider-11111111-1111-4111-8111-111111111111', 'org-00000000-0000-4000-8000-000000000000', 'llm', 'ollama', 'model-22222222-2222-4222-8222-222222222222') ON CONFLICT (id) DO NOTHING;
SQL
  docker exec "${CN}" sh -c 'PGPASSWORD=$(cat /data/letta/pg_password) psql -h localhost -U letta -d letta -c "SELECT count(*) AS provider_models FROM provider_models;"'
  local H=(-H "Authorization: Bearer ${SERVER_PW}" -H "User-Agent: letta-client/1.0")
  local AID
  AID="$(curl -s "${H[@]}" -X POST "http://localhost:${PORT}/v1/agents/" -H "Content-Type: application/json" \
    -d '{"name": "matrix-agent", "model": "ollama/nemotron-3-nano:4b", "embedding": "ollama/embeddinggemma:latest", "model_settings": {"provider_type": "ollama", "temperature": 0.0}, "memory_blocks": [{"label": "persona", "value": "matrix"}]}' \
    | python3 -c 'import sys, json; d=json.load(sys.stdin); print(d.get("id", d))')"
  echo "agent: ${AID}"
  case "${AID}" in agent-*) ;; *) echo "AGENT CREATION FAILED"; docker rm -f "${CN}" >/dev/null 2>&1; return 1 ;; esac
  # tool A: no agent_state
  local TA_ID
  TA_ID="$(curl -s "${H[@]}" -X POST "http://localhost:${PORT}/v1/tools/" -H "Content-Type: application/json" \
    -d '{"json_schema": {"name": "matrix_tool_a", "description": "returns ok", "parameters": {"type": "object", "properties": {}, "required": []}}, "source_code": "def matrix_tool_a():\n    return \"ok\""}' \
    | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])')"
  # tool B: same body plus an agent_state parameter
  local TB_ID
  TB_ID="$(curl -s "${H[@]}" -X POST "http://localhost:${PORT}/v1/tools/" -H "Content-Type: application/json" \
    -d '{"json_schema": {"name": "matrix_tool_b", "description": "returns ok", "parameters": {"type": "object", "properties": {}, "required": []}}, "source_code": "def matrix_tool_b(agent_state):\n    return \"ok\""}' \
    | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])')"
  echo "tool A id: ${TA_ID}; tool B id: ${TB_ID}"
  curl -s -o /dev/null -w 'attach: %{http_code}\n' -X PATCH "http://localhost:${PORT}/v1/agents/${AID}" "${H[@]}" \
    -H "Content-Type: application/json" -d "{\"tool_ids\": [\"${TA_ID}\", \"${TB_ID}\"]}"
  echo "-- direct route: tool A (no agent_state) --"
  curl -s "${H[@]}" -X POST "http://localhost:${PORT}/v1/agents/${AID}/tools/matrix_tool_a/run" \
    -H "Content-Type: application/json" -d '{"args": {}}'
  echo
  echo "-- direct route: tool B (agent_state) --"
  curl -s "${H[@]}" -X POST "http://localhost:${PORT}/v1/agents/${AID}/tools/matrix_tool_b/run" \
    -H "Content-Type: application/json" -d '{"args": {}}'
  echo
  echo "-- the sandbox config rows (block_fork per row) --"
  docker exec "${CN}" sh -c 'PGPASSWORD=$(cat /data/letta/pg_password) psql -h localhost -U letta -d letta -c "SELECT type, config->>'"'"'block_fork'"'"' AS block_fork FROM sandbox_configs;"' 2>&1 | head -8
  docker rm -f "${CN}" >/dev/null 2>&1
  docker volume rm "${CN}_data" >/dev/null 2>&1
  rm -f "${ENVF}"
}
if [ $# -ge 3 ]; then
  run_matrix "$1" "$2" "$3"
else
  run_matrix head2d8b 8402 head44
  run_matrix v0.16.43 8403 head43
fi
echo "== matrix complete =="
