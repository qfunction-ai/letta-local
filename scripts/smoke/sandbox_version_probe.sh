#!/bin/bash
# The version-dependence proof, inside the existing head2d8b image:
# the sandbox subprocess imports letta from the server's venv, so
# downgrading the installed opentelemetry to the .43 pins (1.30.0) in
# that venv must heal tool B if the pin bump is the regression.
set -u
CN="vercheck"
docker rm -f "${CN}" >/dev/null 2>&1 || true
docker volume rm "${CN}_data" >/dev/null 2>&1 || true
docker volume create "${CN}_data" >/dev/null
# the server password is generated per run and handed over through an
# env file (the credential never sits in a literal assignment)
SERVER_PW="$(openssl rand -hex 12)"
ENVF="/tmp/vercheck-env"
printf '%s=true\n%s=%s\n%s=allow\n' LETTA_SERVER_SECURE LETTA_SERVER_PASSWORD "${SERVER_PW}" LETTA_ADMIN_DATA_PLANE > "${ENVF}"
chmod 600 "${ENVF}"
docker run -d --name "${CN}" -p "127.0.0.1:8422:8283" \
  -v "${CN}_data:/data/letta" \
  --env-file "${ENVF}" \
  letta-local:head2d8b >/dev/null
until curl -sf "http://localhost:8422/v1/health" >/dev/null 2>&1; do sleep 3; done
docker exec -i "${CN}" sh -c 'PGPASSWORD=$(cat /data/letta/pg_password) psql -h localhost -U letta -d letta -v ON_ERROR_STOP=1' <<'SQL'
INSERT INTO providers (id, name, provider_type, provider_category, base_url, organization_id) VALUES ('provider-11111111-1111-4111-8111-111111111111', 'ollama', 'ollama', 'base', 'http://host.docker.internal:11434/v1', 'org-00000000-0000-4000-8000-000000000000') ON CONFLICT (id) DO NOTHING;
INSERT INTO provider_models (handle, display_name, name, provider_id, organization_id, model_type, model_endpoint_type, id) VALUES ('ollama/nemotron-3-nano:4b', 'nemotron-3-nano:4b', 'ollama/nemotron-3-nano:4b', 'provider-11111111-1111-4111-8111-111111111111', 'org-00000000-0000-4000-8000-000000000000', 'llm', 'ollama', 'model-22222222-2222-4222-8222-222222222222') ON CONFLICT (id) DO NOTHING;
SQL
H=(-H "Authorization: Bearer ${SERVER_PW}" -H "User-Agent: letta-client/1.0")
AID="$(curl -s "${H[@]}" -X POST http://localhost:8422/v1/agents/ -H "Content-Type: application/json" \
  -d '{"name": "vercheck-agent", "model": "ollama/nemotron-3-nano:4b", "embedding": "ollama/embeddinggemma:latest", "model_settings": {"provider_type": "ollama", "temperature": 0.0}, "memory_blocks": [{"label": "persona", "value": "vercheck"}]}' \
  | python3 -c 'import sys, json; d=json.load(sys.stdin); print(d.get("id", d))')"
echo "agent: ${AID}"
TB_ID="$(curl -s "${H[@]}" -X POST http://localhost:8422/v1/tools/ -H "Content-Type: application/json" \
  -d '{"json_schema": {"name": "matrix_tool_b", "description": "returns ok", "parameters": {"type": "object", "properties": {}, "required": []}}, "source_code": "def matrix_tool_b(agent_state):\n    return \"ok\""}' \
  | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])')"
curl -s -o /dev/null -X PATCH "http://localhost:8422/v1/agents/${AID}" "${H[@]}" \
  -H "Content-Type: application/json" -d "{\"tool_ids\": [\"${TB_ID}\"]}"
echo "-- the installed otel versions BEFORE (the .44 pins) --"
docker exec "${CN}" sh -c '/app/.venv/bin/python -c "import importlib.metadata as m; [print(p, m.version(p)) for p in [\"opentelemetry-sdk\", \"opentelemetry-api\", \"opentelemetry-exporter-otlp-proto-grpc\"]]"'
echo "-- tool B BEFORE the downgrade --"
curl -s "${H[@]}" -X POST "http://localhost:8422/v1/agents/${AID}/tools/matrix_tool_b/run" \
  -H "Content-Type: application/json" -d '{"args": {}}' | python3 -c 'import sys, json; d = json.load(sys.stdin); print("STATUS:", d["status"]); print("FUNC_RETURN:", d["func_return"])'
echo "-- downgrading the server venv's opentelemetry to the .43 pins (1.30.0) --"
docker exec "${CN}" sh -c '/app/.venv/bin/python -m ensurepip --upgrade >/dev/null 2>&1; /app/.venv/bin/python -m pip install --no-input --root-user-action=ignore "opentelemetry-api==1.30.0" "opentelemetry-sdk==1.30.0" "opentelemetry-exporter-otlp==1.30.0" 2>&1 | tail -3'
echo "-- the installed otel versions AFTER --"
docker exec "${CN}" sh -c '/app/.venv/bin/python -c "import importlib.metadata as m; [print(p, m.version(p)) for p in [\"opentelemetry-sdk\", \"opentelemetry-api\", \"opentelemetry-exporter-otlp-proto-grpc\"]]"'
echo "-- tool B AFTER the downgrade (full response) --"
curl -s "${H[@]}" -X POST "http://localhost:8422/v1/agents/${AID}/tools/matrix_tool_b/run" \
  -H "Content-Type: application/json" -d '{"args": {}}'
echo
echo "-- the instrumentation versions after the partial downgrade --"
docker exec "${CN}" sh -c '/app/.venv/bin/python -c "import importlib.metadata as m; [print(p, m.version(p)) for p in ["opentelemetry-instrumentation-requests", "opentelemetry-instrumentation-sqlalchemy"]]"'
echo "-- also downgrading the instrumentation to the .43 pins for a consistent set --"
docker exec "${CN}" sh -c '/app/.venv/bin/python -m pip install --no-input --root-user-action=ignore "opentelemetry-instrumentation-requests==0.51b0" "opentelemetry-instrumentation-sqlalchemy==0.51b0" 2>&1 | tail -2'
echo "-- tool B with the fully consistent .43 otel set (full response) --"
curl -s "${H[@]}" -X POST "http://localhost:8422/v1/agents/${AID}/tools/matrix_tool_b/run" \
  -H "Content-Type: application/json" -d '{"args": {}}'
echo
docker rm -f "${CN}" >/dev/null 2>&1
docker volume rm "${CN}_data" >/dev/null 2>&1
rm -f "${ENVF}"
echo "== version-dependence proof complete =="
