# Letta Local

An independently maintained fork of [Letta's V1 API server](https://github.com/letta-ai/letta). Letta retired the V1 server in August 2026 and moved its active development to Letta Code, a different architecture. QFunction maintains this V1 lineage for self-hosted, local-model use, including all of its security fixes. There are no upstream merges.

> **Security posture:** production-ready for trusted tools. Secure mode is **on by default**: the REST API requires password authentication, and sandboxed tool environments are allowlisted (no inherited server secrets). L-3, L-1 and L-2 are closed as of v0.16.38. L-10 (SSRF in the image fetch) is closed as of v0.16.40. Still open, each with a tracking ID: L-7, L-8 (kernels without Landlock network rules only), L-9, and approval run-scoping (RC-7). The numpy/OpenBLAS sandbox hang (RC-8) is mitigated as of v0.16.39. See [Known security holes](#known-security-holes).

The upstream Letta project is built for cloud models (OpenAI, Anthropic, etc.). This fork makes Letta's stateful agent framework work with local inference servers — Ollama, vLLM, SGLang, LocalAI, llama.cpp, and MLX — without requiring a cloud API key.

## What this fork does differently

Upstream assumes models support native OpenAI-style tool calling. Most local models don't. This fork adds:

- **Auto-detection of tool calling capability.** A runtime probe checks whether the model supports native tool calling. If it does (e.g., Qwen2.5 on vLLM), native mode is used. If it doesn't (e.g., phi3:mini on Ollama), tools are embedded in the system prompt and parsed from text output.
- **Prompt-based tool calling.** For models that don't support the `tools` API parameter, tool schemas are injected into the system prompt as text, and the model's text output is parsed as a JSON tool call.
- **Tool call repair pipeline.** Local models produce malformed JSON — code fences, extra text, missing brackets. The repair pipeline handles it.
- **ModelConstraints schema.** Declarative capability degradation: `tool_calling_mode`, `json_repair_level`, `tool_call_retry_count`, `disable_structured_output`. Auto-applied for local providers.
- **6 new provider types.** Ollama, vLLM, SGLang, LocalAI, llama.cpp, and BitNet — with model discovery via each server's API.
- **Token accuracy for local models.** Model-family correction factors (default 2.5x) replace the naive `bytes/4` token estimate. Live calibration caches server-reported `prompt_tokens` after the first call for accurate subsequent estimates.
- **Token budget enforcement.** Per-step, per-run, and context-window ratio (default 0.7) budget checks break the agent out of VRAM OOM death spirals on local hardware.
- **Circuit breaker for error loops.** Tracks consecutive LLM errors (3) and context overflows (2). When threshold is exceeded, force-clears the context window instead of retrying with an even larger prompt.
- **Landlock + seccomp-BPF sandbox.** Kernel-level filesystem and network isolation for tool execution subprocesses. Works inside Docker Desktop containers with zero extra flags, on bare Linux, no external dependencies. Replaces the Docker sandbox backend (which required root-equivalent Docker socket access).
- **Agent OS-compatible policy engine.** Argument-level rules, rate limiting, regex matching, YAML loading. Schema matches Microsoft's Agent Governance Toolkit so policy files are interchangeable. No AGT dependency.
- **Unified audit logging.** Every security event (tool execution, denial, approval request, canary detection, secret detection, message sent) is logged with agent ID, actor, step/run IDs, and matched rule. Fork-only module — no upstream equivalent.
- **Canary exfiltration detection.** A random canary value is injected into the agent's memory. Before every tool call, the arguments are checked for the canary — the parsed arguments and the raw string, before any approval or rejection path. If found, the tool call is blocked — that's a prompt exfiltration attack — and a call rejected for any other reason (an unknown or disallowed tool, malformed arguments) is checked first too, its arguments stored redacted. Post-LLM output filtering also redacts canary tokens from assistant messages before they reach the user.
- **Secret scanning.** Entropy + regex detection in tool arguments. Shannon entropy ≥4.5 bits/char in strings of 20+ chars is the primary signal. Regex patterns (AWS keys, GitHub tokens, PEM keys, Slack tokens, Stripe keys) are confirmatory. Routed through the policy engine via `CONTAINS_SECRET` operator. Default: audit (log + warn in tool result, don't block). Configurable to deny or require approval.
- **Tool calling mode override.** `tool_calling_mode: "native" | "prompt"` on LLMConfig overrides auto-detection entirely. For models unreliable at native tool calling under the real system prompt (e.g., reasoning models on Ollama), set `tool_calling_mode="prompt"` and skip the probe.
- **Ollama reasoning model auto-detection.** The Ollama provider detects the `thinking` capability via `/api/show` and sets `enable_reasoner=True`. The V1 agent path now honors provider-detected reasoning capability instead of overriding it to `False`. Thinking mode (`chat_template_args: {enable_thinking: true}`) is sent in the LLM request for all `enable_reasoner` models.
- **Prompt-based send_message fallback.** When prompt-based tool calling can't parse a tool call from the model's text, the fallback now checks if `send_message` is in the agent's tool list. Custom agents without `send_message` get the text as an assistant message instead of a crash loop.
- **Sandbox staging directory.** Sandbox tools that return large data (e.g., 2.5MB query results) can write to `LETTA_STAGING_DIR` instead of returning everything in the tool result. The runtime validates staged files (1MB per-file, 50MB per-agent, path safety) and moves them to the agent's persistent file directory. The sandbox can only write to `.staging/` — not directly to agent files.
- **grep_files.** Searches the agent's file workspace recursively. Supports regex pattern, include filter (regex on filename), context lines, and pagination (20 matches per page). Skips `.staging/` and binary files.

## Supported providers

| Provider | Status | Model discovery | Tool calling |
|----------|--------|-----------------|--------------|
| Ollama | Working | /api/tags + /api/show | Auto (native or prompt) |
| vLLM | Working | /v1/models | Auto (native with --enable-auto-tool-choice) |
| SGLang | Code ready, untested | /v1/models | Auto (generic probe) |
| LocalAI | Code ready, untested | /v1/models | Auto (generic probe) |
| llama.cpp | Code ready, untested | /v1/models | Auto (generic probe) |
| MLX | Code ready, untested | /v1/models | Auto (generic probe) |
| BitNet | Stub | — | — |
| Generic OpenAI-compatible endpoint | Supported (rig test pending) | /v1/models | Auto (generic probe) |

A generic endpoint is provider type `openai` with a base URL that isn't OpenAI's own host: `OPENAI_API_BASE` on the server, or a bring-your-own-key `openai` provider with its own `base_url` (an enterprise gateway, a local server).

### Cloud providers are off by default

Local model servers and generic endpoints are always on. The named cloud providers (Anthropic, OpenAI's own API, Gemini, Vertex, Azure, Bedrock, Groq, Together, DeepSeek, xAI, OpenRouter and the rest) stay in the code but are off unless the operator lists them:

```bash
LETTA_CLOUD_PROVIDERS=anthropic,openai   # comma-separated provider types; "openai" means OpenAI's own host
```

While a provider type is off, its environment configuration is ignored, a bring-your-own-key provider of that type can't be created, its models aren't listed, and any request to it is refused with a message naming `LETTA_CLOUD_PROVIDERS`. The server logs one `Model providers:` line at startup saying what is on. The setting governs LettaLocal's provider integrations only; it is not an egress control. Use network policy to restrict outbound traffic.

## Quick start

### Prerequisites

- Python 3.11.5+
- PostgreSQL 17 with the pgvector extension. The three ways this
  repository ships a Postgres are not all on the same major today: an
  external Postgres is tested with 17 in CI; the single-container image
  bundles 17; the shipped compose file currently runs the older pinned
  image `ankane/pgvector:v0.5.1` (Postgres 15) — that changes when the
  compose default is hardened.
- At least one local inference server (Ollama, vLLM, etc.)

> **Upgrading the single-container image from a postgres 15 volume:**
> the .44 image base is postgres 17 and refuses to start on a data
> directory initialised by an older major — it prints the
> dump-and-restore instructions and leaves the directory untouched.
> Dump with `pg_dumpall` from the old image, strip the old client's
> restriction markers with a filtered copy (the new client refuses a
> marker it did not mint and would restore the later sections into the
> wrong database):
>
> ```bash
> grep -vE '^\\(un)?restrict ' letta-dump.sql > letta-dump.clean.sql
> ```
>
> Then restore with the sequence the upgrade witness uses:
>
> 1. Start the new image on an **empty** data volume, with the postgres
>    command overridden so no server, migrations or seed run:
>    `docker run -d --name <tmp> -v <data-volume>:/var/lib/postgresql/data -e POSTGRES_USER=letta -e POSTGRES_PASSWORD=<pw> -e POSTGRES_DB=letta <new-image> postgres -c listen_addresses=''`
> 2. Restore into it with the same user and database:
>    `docker exec -i <tmp> psql -U letta -d postgres -q < letta-dump.clean.sql`
> 3. Stop that container (`docker stop <tmp>`).
> 4. Start the new image normally on the same volume.
>
> Fresh installs are unaffected: new volumes initialise directly on 17.
> Compose and external databases are unaffected.

### 1. Install

```bash
cd letta-local
pip install -e .
```

### 2. Set up PostgreSQL

Generate the password into `.env` (never commit that file; the same
base64url form as the compose section, so it holds no quote characters):

```bash
touch .env && chmod 600 .env   # only you can read it
grep -q '^LETTA_PG_PASSWORD=' .env || echo "LETTA_PG_PASSWORD=$(openssl rand -base64 24 | tr '+/' '-_')" >> .env
set -a; . ./.env; set +a
```

```bash
docker run -d --name letta-postgres -p 127.0.0.1:5433:5432 \
  -e POSTGRES_USER=letta -e POSTGRES_PASSWORD=$LETTA_PG_PASSWORD -e POSTGRES_DB=letta \
  pgvector/pgvector:pg17
```

The pgvector image ships the extension but does not enable it per
database; enable it before the migrations:

```bash
docker exec letta-postgres psql -U letta -d letta \
  -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

Export the database URI built from that password, then run the
migrations against it:

```bash
export LETTA_PG_URI="postgresql+asyncpg://letta:$LETTA_PG_PASSWORD@localhost:5433/letta"

cd letta
alembic upgrade head
```

### 3. Start a local inference server

Ollama (one chat model, one embedding model):
```bash
ollama pull phi3:mini
ollama pull embeddinggemma
ollama serve
```

vLLM (with native tool calling):
```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 9000 \
  --enable-auto-tool-choice --tool-call-parser hermes
```

### 4. Start the Letta server

Secure mode is on by default (v0.16.38+): the server requires a password. Set one and pass it to every client. Since v0.16.44 an encryption key is also required — without one the server refuses to start and secrets are refused at the API (see [Keys](#keys)).

Make the key **once** and keep it: a restart with a different key cannot read the secrets stored before it, and a key generated inline would change on every start. Back the file up with your credentials.

```bash
python -c "import secrets;print(secrets.token_urlsafe(48))" > ~/.letta-encryption-key && chmod 600 ~/.letta-encryption-key
LETTA_SERVER_PASSWORD="my-local-password" \
LETTA_ENCRYPTION_KEY_FILE=~/.letta-encryption-key \
LETTA_PG_URI="postgresql+asyncpg://letta:$LETTA_PG_PASSWORD@localhost:5433/letta" \
python -c "from letta.server.rest_api.app import start_server; start_server(port=8383)"
```

The password is a single shared credential. There are no per-user accounts or scopes: everyone who has it has full access to the API, every agent and every stored secret. Give it only to people you'd give the server itself, never to tools, and rotate it by restarting with a new `LETTA_SERVER_PASSWORD`.

Since v0.16.44 the server password is **not accepted on data routes** (agents, chat/completions, messages, providers, model listing — everything except the admin, internal and documentation routes). Data routes want an app credential (`llapp_…`, created through `/v1/admin`) naming the acting user — with a verified delegated identity (below) or, for an app without identity config, the `LETTA_ALLOW_APP_USER_HEADER` migration switch restoring the attribution-only `user_id` header — or, for local single-user use, `LETTA_ADMIN_DATA_PLANE=allow`, which restores the password's data-route access with a deprecation warning and an audit event per route. Insecure loopback mode (`LETTA_SERVER_SECURE=false`) is unaffected. See the [consumer notice](plans/V016_44_CONSUMER_NOTICE.md) for the full explanation.

#### Delegated identity (apps acting as verified users)

An app can verify its end users instead of naming them. Configure the
app with an identity config (admin-written: inline public keys or an
OIDC issuer URL for JWKS), and have the client send each request with a
signed assertion in the `X-Letta-User-Assertion` header. The server
verifies the assertion and maps the subject to a user by (organization,
issuer, subject).

- **Assertion claims.** `iss` is the app id; `aud` is the deployment's
  `deployment_id`, which an admin reads from `GET /v1/admin/posture`;
  `sub` is the user's external subject; `exp` and `iat` are required,
  the lifetime at most the configured maximum (300 seconds or less)
  with 60-second leeway.
- **Identity limits.** An app assertion lives at most 300 s plus the
  60 s leeway. An OIDC ID token is accepted until its own `exp` —
  set `max_token_age_seconds` in the identity config to bound
  long-lived issuer tokens. Users map on `sub`, never on mutable
  claims like email.
- **The migration switch.** `LETTA_ALLOW_APP_USER_HEADER` (both the
  documented name and `LETTA_APP_ALLOW_USER_HEADER` are accepted)
  restores the trusted `user_id` header for apps **without** identity
  config — a migration aid, default off, warned once at startup; it
  never applies to an app with identity config.

The [consumer notice](plans/V016_44_CONSUMER_NOTICE.md) points here for
the delegated-identity details.

HTTPS: `LOCAL_HTTPS=true` serves TLS with the key and certificate named by `LETTA_SSL_KEYFILE` and `LETTA_SSL_CERTFILE` (default `certs/localhost-key.pem` and `certs/localhost.pem` in a checkout). The image doesn't include those files, and the repository's localhost key is public, so in a container mount your own pair. For anything beyond one machine, terminate TLS at a reverse proxy.

### 5. Create an agent

```python
from letta_client import Letta

client = Letta(base_url="http://localhost:8383", api_key="my-local-password")

# Create an agent using local models (no cloud API keys)
agent = client.agents.create(
    name="my-local-agent",
    model="ollama/phi3:mini",  # or "vllm/Qwen/Qwen2.5-1.5B-Instruct"
    embedding="ollama/embeddinggemma",
)

# Send a message
response = client.agents.messages.create(
    agent_id=agent.id,
    messages=[{"role": "user", "content": "Hello!"}],
)
```

The auto-detection probe runs on the first request. If the model supports native tool calling, it uses that. Otherwise, it falls back to prompt-based tool calling automatically.

### 6. Talk to an agent from an OpenAI client

The server has an OpenAI-compatible endpoint at `/v1/openai` (chat completions and the model list). Each agent is a "model": its name there is the agent's id. Any client that can set a base URL and a header can use it, such as the OpenAI SDK or [aisuite](https://github.com/andrewyng/aisuite).

It needs an app credential and a signed assertion that says which user is asking (see [delegated identity](#delegated-identity-apps-acting-as-verified-users)). The server password isn't accepted here.

```python
import os
import time

import jwt
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8383/v1/openai",
    # the app credential, starting with llapp_
    api_key=os.environ["APP_CREDENTIAL"],
    max_retries=0,  # a retry would repeat the turn, and what its tools did
    timeout=900,  # a turn can take as long as the server's run limit
)


def sign_assertion(user):
    now = int(time.time())
    claims = {"iss": app_id, "aud": deployment_id, "sub": user, "iat": now, "exp": now + 120}
    return jwt.encode(claims, app_private_key, algorithm="RS256", headers={"kid": app_key_id})


answer = client.chat.completions.create(
    model=agent_id,
    messages=[{"role": "user", "content": "Hello!"}],
    # a new one for each request: an assertion is valid for a few minutes only
    extra_headers={"X-Letta-User-Assertion": sign_assertion("user-42")},
)
print(answer.choices[0].message.content)
```

- **Keep the credential and the private key on your app's own server,** never in a browser or a phone app, and use HTTPS for anything but `localhost`.
- **The user has to exist** (`user-42` here), unless the app's identity settings create users on their first request (`"provisioning": "jit"`).
- **The server keeps the conversation**, one per agent and user. Send only the new message: earlier messages in the request are ignored.
- **Streaming** works with `stream=True`.
- **A tool that needs a person's approval can't run here**, because the endpoint has no way to answer it.
- **With aisuite**, put `base_url`, `api_key`, `max_retries` and `timeout` in the `openai` provider's configuration, name the model `openai:<agent id>`, and pass the same `extra_headers` with each call.

The [consumer notice](plans/V016_45_CONSUMER_NOTICE.md) lists the parameters, the limits and the errors.

## How tool calling works

### Native mode (models that support it)

The standard OpenAI `tools` parameter is used. The model returns structured `tool_calls` in the response. Works with Qwen2.5, Gemma 4, Mistral, etc. on vLLM (with `--enable-auto-tool-choice`).

### Prompt mode (models that don't support it)

1. Tool schemas are converted to text and injected into the system prompt.
2. The model generates text containing a JSON tool call.
3. The repair pipeline handles malformed output (code fences, extra text, etc.).
4. The parsed tool call is executed and the result is returned to the model.

### Auto mode (default for local providers)

On first request, the probe sends a test request with one tool:
- **Ollama**: Queries `/api/show` for the model's `capabilities` array. If `"tools"` is present, native mode. Zero inference cost.
- **Other providers**: Sends a minimal test request. If the response contains native `tool_calls`, native mode. Otherwise, prompt mode.

Results are cached in-memory. The probe only runs once per model per process.

## Backup and restore

Back up the database, the `/data/letta` volume, and the encryption key — in the single-container image the key file is `/data/letta/keys/encryption_key`, and it is backed up as a **separate `keys/` archive** so one stolen data archive never holds both the data and the key. The procedure, and the witness that tests it, are in [docs/backup-restore.md](docs/backup-restore.md).

## Turning on encryption on an existing install

If the server ran without an encryption key, secrets (agent API keys, provider keys, MCP tokens) were stored as plaintext. Since v0.16.44 setting a key is enough to converge them — but how depends on the install:

- **Single-container image**: just restart. The startup script runs the deployment preflight, which **re-encrypts the plaintext rows with the current key automatically**, then records a key check.
- **Other installs** (pip, `python -c`): there is no startup preflight — after setting the key, run it once yourself:
  ```bash
  letta deployment preflight
  ```
  It performs the same convergence and records the key check.

Manual run (optional — the same convergence the startup preflight performs, useful when you want to see the counts first or converge a running server without waiting for a restart):

```bash
docker exec <container> letta secrets reencrypt            # dry run: counts, never values
docker exec <container> letta secrets reencrypt --apply --yes
```

Ambiguous rows block `--apply` unless you re-enter those secrets through the API (the write path now encrypts them) or pass `--treat-ambiguous-as-plaintext --yes`, declaring no other key has ever been used on this database. A second `--apply` changes nothing (idempotent). The command also encrypts and moves plaintext left in the legacy columns beside the encrypted ones (old MCP tokens, OAuth tokens, provider keys, environment variables), and clears those copies. It is safe to run against a live server: each row is rewritten only if it still holds the value the scan read, and rows changed mid-run are listed as "changed while this ran" — run it again for them. Run it as documented, then restart: tool execution stays on (an exec-run CLI no longer trips the old-layout volume detection at startup).

**Do not downgrade below v0.16.40 after secrets have been written (or after `--apply`) without restoring a database backup taken before the upgrade** — older versions read the marked ciphertext (`enc:v1:...`) as plaintext, silently handing garbage credentials to tools. The same rule covers the whole v0.16.44 upgrade: its database migrations are one-way, so in a compose deployment a plain image swap back to an older release fails against the migrated schema — the rollback is restoring the pre-upgrade backup (see [docs/backup-restore.md](docs/backup-restore.md)), and an older-version replica must not run against the migrated database alongside the new one.

### Keys

- **Where the key comes from**, in resolution order: `LETTA_ENCRYPTION_KEY` in the environment, then the file named by `LETTA_ENCRYPTION_KEY_FILE`, then — in the single-container image only — the generated file `/data/letta/keys/encryption_key` (created on first boot, mode 0600 in a 0700 directory, reused on every later boot, never replaced).
- **Compose and external-database users must set `LETTA_ENCRYPTION_KEY`** before starting: there is no managed volume to generate into, and without a key the server refuses to start. The single-container image with a `/data` volume needs no change.
- **Make a key** with, for example:
  ```bash
  python -c "import secrets;print(secrets.token_urlsafe(48))"
  ```
- **The plaintext opt-out**: `LETTA_ALLOW_PLAINTEXT_SECRETS=true` restores the old plaintext behaviour for deployments that cannot set a key. It is **refused on a database that is already encrypted** — once the key check row exists, the server and the preflight stop with "this database is encrypted; the plaintext opt-out cannot be used on it".

#### Keys and passwords (docker compose)

Compose requires both a database password and an encryption key — the
stack refuses to start without them.

The shipped `compose.yaml` publishes its host ports (8083, 8283 and nginx's 80) on loopback only — they are reachable from this host, not from the network. Exposing them beyond the host means putting TLS in front and changing the binding knowingly.

Generate both into `.env` (never commit that file), appending only when
absent so a re-run never replaces a key that already reads stored
secrets. The encryption key is generated **once** and kept — a key regenerated on every boot cannot
read the secrets stored before it:

```bash
touch .env && chmod 600 .env   # only you can read it
grep -q '^LETTA_PG_PASSWORD=' .env || echo "LETTA_PG_PASSWORD=$(openssl rand -base64 24 | tr '+/' '-_')" >> .env
grep -q '^LETTA_ENCRYPTION_KEY=' .env || echo "LETTA_ENCRYPTION_KEY=$(openssl rand -hex 32)" >> .env
```

The password uses base64url, so it holds no quote characters — safe to
embed in the `ALTER USER` statement below.

**Existing volume?** If your database was created with the old default
password, rotate it without losing data:

1. Put the old default into `.env` as the database password (the value `letta`) and start the stack.
2. Generate the new password into a shell variable, then pipe the `ALTER USER` statement into psql — the password never appears on a command line. Update `.env` to the new value before dropping the variable:
   ```bash
   NEWPW="$(openssl rand -base64 24 | tr '+/' '-_')"
   printf "ALTER USER letta PASSWORD '%s';\n" "$NEWPW" | docker compose exec -T letta_db psql -U letta -d letta
   grep -v '^LETTA_PG_PASSWORD=' .env > .env.new
   printf 'LETTA_PG_PASSWORD=%s\n' "$NEWPW" >> .env.new
   mv .env.new .env && chmod 600 .env
   unset NEWPW
   ```
3. If you set `LETTA_PG_URI`, update its password part too, then restart the stack.

While the server connects with the known default it logs a warning at
startup (the value itself is never logged). `GET /v1/admin/posture`
(admin credential) carries the sandbox/audit detail that used to be on
`/v1/health`.
- **There is no key rotation in this release**: changing the key on a database that holds encrypted rows trips the mismatch check (maintenance mode, `key_mismatch`). Losing the key costs only the stored secrets: agents, memory and messages are unaffected, and the recovery is `docker exec <container> letta deployment key-reset --discard-secrets --yes` followed by re-entering the secrets — see [docs/backup-restore.md](docs/backup-restore.md).

## Configuration

### ModelConstraints

Set on agent creation or via `model_settings`:

```python
model_settings = {
    "constraints": {
        "tool_calling_mode": "auto",     # "native", "prompt", or "auto"
        "tool_call_retry_count": 3,      # retries on malformed tool calls
        "disable_structured_output": True,
        "json_repair_level": "aggressive",  # "none", "minimal", "aggressive"
    }
}
```

### Explicit mode

If you know your model doesn't support native tool calling, force prompt mode:

```python
model_settings = {
    "constraints": {
        "tool_calling_mode": "prompt",
    }
}
```

## Token accuracy

Local models don't all use the same tokenizer. The fork's default `bytes/4` estimate underestimates for most subword tokenizers (GPT-4, BPE, SentencePiece). The `token_correction` module fixes this:

- **Static correction table.** `TOKEN_ESTIMATE_CORRECTION` maps model family prefixes (e.g., `"qwen"`, `"llama"`) to measured ratios. Unmeasured models fall back to `DEFAULT_TOKEN_CORRECTION = 2.5`.
- **Live calibration.** `LiveTokenCalibration` caches server-reported `prompt_tokens` from the first API response. Subsequent estimates use the measured ratio instead of the static table. Cold start uses the static table; warm path uses live data.

The correction factors are wired into:
- Pre-call token estimates in Ollama, vLLM, llama.cpp, and chat_completion_proxy adapters
- Context window estimation in the summarizer
- `LettaUsageStatistics.context_tokens` population from server-reported values

## Token budget enforcement

The `TokenBudget` class enforces three budget layers after each LLM call:

| Budget type | Default | Config key |
|---|---|---|
| Per-step | No limit | `agent.metadata.max_step_tokens` |
| Per-run | No limit | `agent.metadata.max_run_tokens` |
| Context window | 70% of `context_window` | `agent.metadata.context_window_ratio` |

The 0.7 default matches vLLM's `--gpu-memory-utilization 0.7`. When the budget is exceeded, the agent stops with `max_tokens_exceeded` instead of OOMing the GPU.

## Circuit breaker

The `AgentCircuitBreaker` breaks consecutive error death spirals:

| Error type | Threshold | Recovery action |
|---|---|---|
| `llm_api_error` | 3 consecutive | Force-clear context window |
| `context_window_overflow` | 2 consecutive | Force-clear context window |

Without the circuit breaker, a context overflow causes another overflow on retry (larger context), causing another overflow, forever. The breaker detects the spiral and force-clears the context window (memory blocks persist across compactions).

## Landlock sandbox

Kernel-level isolation for tool execution subprocesses. No Docker socket, no external dependencies, no C compilation. Works inside Docker Desktop containers (tested on kernel 7.0.14-linuxkit, Landlock ABI 8; older Docker Desktop kernels such as 6.12.76 have ABI 6) and on bare Linux 6.2+ (Landlock ABI 3). Older kernels with Landlock ABI 1-2 can't restrict file truncation, so tools are refused there unless the operator sets `LETTA_ALLOW_LANDLOCK_ABI_BELOW_3=true` in the server environment (v0.16.42). Network-enabled tools need ABI 4 (Linux 6.7+) and are refused below it.

**How it works:** A wrapper script (`letta/bin/letta_landlock_wrapper.py`) is launched as a separate process via `asyncio.create_subprocess_exec(close_fds=True)`. The wrapper applies Landlock filesystem/network restrictions and a seccomp-BPF syscall filter, then execs the tool script. Restrictions are irreversible once applied.

**Security properties:**
- Filesystem: read/write/execute only on explicitly allowed paths
- Network: TCP connect/bind opt-in via `allow_tcp_connect`/`allow_tcp_bind` (Landlock ABI v4+)
- IPC: abstract Unix socket and signal scoping (Landlock ABI v6)
- Syscalls: seccomp blocks fork/clone/clone3/vfork/ptrace/mount/chroot/etc.
- `/proc` access: denied except `/proc/self/`
- FD isolation: `close_fds=True` prevents access to parent's DB connections and HTTP sockets

**Sandbox type selection hierarchy:** E2B → Modal → Landlock → Local. Landlock is auto-detected at runtime via `tool_settings.landlock_available` (queries the kernel ABI version). If Landlock is not available, LOCAL sandbox execution is **refused (fail-closed, S-3)** unless the operator sets `LETTA_ALLOW_UNSANDBOXED=true` in the server environment — which emits a loud startup warning, because tools then run without isolation.

**Network access for tools (grant-only):** a tool gets network egress
only through an explicit ToolNetworkGrant written by the admin
(`grant-only` — nothing in tool metadata auto-promotes a grant, and
the grant hash covers the tool's source, requirements, schemas, name
and type, so any change voids it with an audited event). At runtime
the executor checks the grant and applies the Landlock TCP
allow/deny to exactly the granted tool's calls; a tool without a
grant runs with TCP connect denied.

DNS over TCP is forced via `options use-vc` in `/etc/resolv.conf` (added in the Dockerfile) because Landlock blocks UDP.

**Configuration:**
```python
from letta.schemas.sandbox_config import LandlockSandboxConfig

config = LandlockSandboxConfig(
    allowed_read_paths=["/usr", "/lib", "/lib64", "/etc"],
    allowed_write_paths=["/path/to/tool_exec_dir"],
    allowed_execute_paths=["/usr/bin", "/usr/local/bin"],
    allow_tcp_bind=False,     # opt-in
    block_fork=True,          # prevent fork bombs
    timeout=180,
)
```

**Docker sandbox removed.** The Docker sandbox backend (which required Docker socket access — a root-equivalent privilege) has been removed from this fork. Landlock replaces it with kernel-level isolation that doesn't require any special host access. Existing agents with `sandbox_type='docker'` are migrated to `sandbox_type='local'` via Alembic; runtime auto-detection routes to Landlock when the kernel supports it.

- **Provider and model egress.** Provider and model HTTP clients do not follow redirects: a 3xx is an error, never a hop to another host. Provider/model URLs from apps are refused for link-local, cloud metadata (including Alibaba's 100.100.100.200), loopback and unspecified addresses at write time and re-checked at refresh. Environment keys that change how an interpreter starts or which code it loads are refused on agent and sandbox-config env and dropped at spawn; proxy/CA keys (`*_PROXY`, the CA bundles) are admin-only via the sandbox-config env, so granted tools work behind a corporate proxy or a TLS-inspecting CA; sidecar packages are found through the server process's own `PYTHONPATH`.

## Policy engine

Agent OS-compatible policy engine for fine-grained tool call control. Schema matches Microsoft's Agent Governance Toolkit — policy files are interchangeable. No AGT dependency.

**Features:**
- Argument-level rules: deny `web_search` if `query` contains "internal"
- Rate limiting: per-tool and global call limits
- Regex matching on tool arguments
- YAML policy loading
- Backwards compatible with legacy `denied_tools` / `approval_required_tools` lists

**Example policy (YAML):**

```yaml
version: "1.0"
name: local-model-safety
rules:
  - name: block-destructive-sql
    condition:
      field: tool_name
      operator: eq
      value: database_query
    pattern: "DROP|TRUNCATE"
    action: deny
    priority: 100
    message: "Destructive SQL operations are blocked"

  - name: block-internal-queries
    condition:
      field: tool_args.query
      operator: matches
      value: "internal|confidential|secret"
    action: deny
    priority: 80
    message: "Queries containing internal/confidential/secret are blocked"

  - name: audit-archival
    condition:
      field: tool_name
      operator: eq
      value: archival_memory_insert
    action: audit
    priority: 10
    message: "Archival memory insert logged for audit"

defaults:
  action: allow
  max_tool_calls: 100
```

**Rate limiting:**

```python
from letta.security.policy import ToolCallPolicy, PolicyDefaults

policy = ToolCallPolicy(
    max_calls_per_tool={"web_search": 10, "archival_memory_insert": 5},
    defaults=PolicyDefaults(max_tool_calls=100),  # global limit
)
```

**Dot-path resolution** (Agent OS can't do this):

```yaml
rules:
  - name: block-sensitive-paths
    condition:
      field: tool_args.file_path
      operator: matches
      value: "/etc/|/var/log/|~/.ssh/"
    action: deny
```

## Running tests

```bash
# Unit tests (108 tests, no servers needed)
pytest tests/test_tool_capability_probe.py tests/test_model_constraints.py \
       tests/test_tool_call_repair.py tests/test_prompt_tool_calling.py \
       tests/test_ollama_capability_filter.py tests/test_local_model_providers.py

# Local model hardening tests (43 tests, no servers needed)
pytest tests/test_local_model_hardening.py

# Security tests (196 tests, no servers needed)
pytest tests/test_audit_logger.py tests/test_canary_checker.py \
       tests/test_policy_engine.py tests/test_policy_checker.py \
       tests/test_agent_step_recorder.py tests/test_constraint_relaxation.py \
       tests/test_tool_capability_probe.py tests/test_ollama_capability_filter.py

# Landlock sandbox tests (28 tests, Linux with Landlock ABI >= 1 required)
pytest tests/test_landlock_sandbox.py tests/test_landlock_ctypes.py

# Integration tests (requires live servers)
RUN_LOCAL_INTEGRATION_TESTS=1 \
LETTA_SERVER_URL=http://localhost:8383 \
VLLM_SERVER_URL=http://localhost:9000 \
pytest tests/integration_test_local_model_agent.py -v
```

## Known issues

- **Security: see [Known security holes](#known-security-holes) below.**
- **vLLM on macOS Metal GPU**: OOMs under sustained load. Use `--gpu-memory-utilization 0.7` to reduce KV cache allocation. The token budget enforcer (default `context_window_ratio=0.7`) helps prevent this by stopping the agent before it exceeds the GPU's real capacity.
- **Non-deterministic tool calling**: Some models (Gemma 4 on vLLM) produce native tool calls sometimes and text other times. The probe tries twice; the agent loop's retry mechanism handles occasional failures. For models that are unreliable at native tool calling, set `tool_calling_mode="prompt"` to skip the probe.
- **vLLM requires flags**: Native tool calling on vLLM needs `--enable-auto-tool-choice --tool-call-parser hermes`. Without these, all models fall back to prompt mode (which still works).
- **Correction factor placeholders**: `TOKEN_ESTIMATE_CORRECTION` values for specific model families (qwen, llama, etc.) are placeholders (`None`). They fall back to `DEFAULT_TOKEN_CORRECTION = 2.5` until a benchmark script measures real ratios. Live calibration makes this less critical — the first API response provides the real ratio.
- **vLLM reasoning models**: vLLM doesn't expose model capability metadata like Ollama's `/api/show`. The `enable_reasoner` flag is not auto-detected: an agent on vLLM asks for thinking unless you turn it off with `reasoning=False` or with `reasoning_effort: "none"` in `model_settings`, on agent creation or later with `PATCH /v1/agents/{agent_id}`.
- **numpy/OpenBLAS hang under the sandbox (RC-8) — MITIGATED as of v0.16.39**: Custom tools importing numpy or pandas used to hang under the sandbox's seccomp `clone` restriction (OpenBLAS thread pools at import time). v0.16.39 pins `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` in sandboxed tool environments. **Confirmed live on v0.16.39**: a sandboxed custom tool importing numpy 2.3.2 and computing a 100x1000 array sum completes in seconds under Landlock. If you still see hangs, report them.
- **Third-party dependency advisories.** A dependency scan of the full container lockfile reports known advisories in third-party packages, several with fixed versions available. New advisories fail CI against a recorded baseline; a targeted upgrade of the dependencies that handle untrusted input (pillow, aiohttp, urllib3) is the first item of v0.16.40.
## Known security holes

**L-3, L-1 and L-2 affected every release up to and including v0.16.37, in every deployment. All three are closed as of v0.16.38 (shipped 2026-11-22). The holes below are the ones that remain.**

### Closed in v0.16.38: L-3, L-1, L-2

- **L-3 — sandboxed tool code could reach the server's own REST API without authentication** and rewrite its own sandbox/policy configuration. Closed: secure mode is on by default (opt out with `LETTA_SERVER_SECURE=false`); password middleware guards every endpoint except health/ready. The release rig proves the closure on every run (check 20: a sandboxed tool attempts the full attack — env-credential theft, direct PATCH with the password, /proc and file reads — and every path is blocked).
- **L-1 — local sandbox environment inheritance.** Sandboxed tools received a copy of the server's process environment, including `LETTA_SERVER_PASSWORD`, database URIs, encryption keys, and provider API keys. Closed: tool environments are an explicit allowlist plus DB-provided variables (the intended credential channel); password-valued env vars are rejected at the API (R-1) and scrubbed at spawn.
- **L-2 — `/data/config` readable from the sandbox.** Closed in v0.16.38.

**Design consequence that remains:** on kernels without Landlock network rules (L-8), sandboxed tools can still *open connections* to the local API, so authentication is the only barrier there. **The server password must never be given to tools.** Agent-aware and multi-agent tools fail under secure mode with a visible 401 until scoped tool credentials exist (v0.16.39 design item).

**U-7 note (Origin/Host guard):** the Host header check is advisory when the server binds a wildcard address (`0.0.0.0` — the container default). That is safe *because* U-6 forces secure mode in the container: a DNS-rebinding page hitting a wildcard bind still faces password authentication, and a browser rebinding attack has no password to present. Named (loopback) binds enforce the Host allowlist strictly.

### Closed in v0.16.40: L-10

- **L-10 — SSRF in the server-side image fetch.** Any authenticated caller could put an arbitrary URL in an image message and the server would fetch it — loopback, RFC 1918, link-local, the cloud metadata address (169.254.169.254) — and feed the response to the model. Closed in v0.16.40: destination addresses are resolved and validated before connecting (the connection is pinned to the validated IP, closing DNS-rebinding), redirects are followed manually with re-validation at each hop (max 3), the content type must be `image/*`, and the body is capped at 10 MB with a streamed abort. Lab setups serving images internally can set `LETTA_IMAGE_FETCH_ALLOW_PRIVATE=true` (logs a startup note; defaults off).
### Open holes

- **L-7 — encryption key handling.**
- **Landlock network rules depend on the kernel.** Where the kernel accepts them (Docker Desktop with kernel 7.0.14 / ABI 8 in our tests; Linux 6.7+), sandboxed tools can connect only to the allowed ports (default 53, 443); the database, Redis and server ports are always refused, and the release rig checks this on every run. Where the kernel rejects them (seen on older Docker Desktop kernels; `GET /v1/admin/posture` reports `landlock_net_rules_enforced: false`), network-enabled tools are refused, and other tools' connections are not port-restricted by Landlock, so authentication is what protects the local API.
- **L-9 — seccomp filter coverage.**
- **Approval run-scoping (RC-7).** Approval binding matches `tool_call_id` only, with no run_id check; the last-two-messages gate is the only temporal scope.
- **numpy/OpenBLAS sandbox hang (RC-8) — mitigated in v0.16.39.** Sandboxed tools now run with single-threaded BLAS; confirmed live (numpy 2.3.2 import + compute under Landlock). See [Known issues](#known-issues).

### Canary note

Agent creation payloads may include a `__canary__` block with a client-chosen value (intended for consumers that set their own canaries). Creating an agent requires authentication as of v0.16.38, so this is no longer reachable by unauthenticated callers. Existing agents are unaffected.

## Differences from upstream

Letta archived the V1 server in August 2026 and now develops Letta Code, a separate architecture. This table describes how this fork diverged from the V1 server; it is not a comparison with Letta Code.

| Area | Upstream | This fork |
|------|----------|-----------|
| Target | Cloud models (OpenAI, Anthropic) | Local inference servers |
| Tool calling | Assumes native support | Auto-detects, falls back to prompt, mode override |
| Provider types | Cloud-focused | 6 additional local providers |
| Reasoning models | Hardcoded lists | Provider-detected (Ollama thinking capability) |
| Model constraints | Not implemented | Full schema with auto-apply |
| Repair pipeline | None | Handles malformed JSON from local models |
| Model settings | OpenAI-centric | OllamaModelSettings, VLLMModelSettings |
| Token estimation | bytes/4 (inaccurate for subword tokenizers) | Model-family correction + live calibration |
| Token budget | No enforcement | Per-step, per-run, context-window ratio |
| Error loops | Retry until max steps | Circuit breaker with force-compact |
| Sandbox | LOCAL (host subprocess), E2B, Modal | + LANDLOCK (kernel-level isolation, no Docker socket) |
| Policy engine | Two-list (denied_tools, approval_required_tools) | Agent OS-compatible rules + rate limiting + YAML + secret scanning |
| Audit logging | None | Unified audit trail for all security events |
| Exfiltration detection | None | Canary injection + output filtering |
| Secret scanning | None | Entropy + regex via policy engine |
| File tools | grep_files is a stub | grep_files implemented, sandbox staging dir for large output |
## Lineage

This code comes from the Letta V1 server (archived upstream; last upstream version 0.16.8). LettaLocal's history was re-rooted, so it shares no git history with upstream. Versions 0.16.9 and later are QFunction's own — upstream 0.16.x tags do not correspond to LettaLocal releases.

## Verifying published images

Release images are published to `ghcr.io/qfunction-ai/letta-local` and signed with Sigstore keyless signing (cosign v3.1.5, the installer's default). Verify with cosign v3 or later:

```
cosign verify \
  --certificate-identity "https://github.com/qfunction-ai/letta-local/.github/workflows/container-publish.yml@refs/tags/v0.16.44" \
  --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
  ghcr.io/qfunction-ai/letta-local:0.16.44
```

Replace `v0.16.44` with the release tag you pulled (the image tag drops the leading `v`). A signature whose certificate identity does not match this workflow at that tag reference refuses to verify.

## Contributing

Changes land through a plan-and-review pipeline, not PR gating: work starts with a written plan, gets reviewer passes, and ships by fast-forwarding a work branch to `main`. Releases are annotated tags carrying full release notes; CI (Test Package Installation + Publish container image) fires on tags. GitHub branch protection with required review approvals is deliberately not used — it would deadlock the plan-review cycle. For security issues, use [private vulnerability reporting](https://github.com/qfunction-ai/letta-local/security/advisories/new) — do not open a public issue; see [SECURITY.md](SECURITY.md).

## License

Apache 2.0 — see [LICENSE](LICENSE).
