# Theta

Theta is an independently maintained fork of [Letta's V1 API server](https://github.com/letta-ai/letta). Letta retired the V1 server in August 2026 and moved its active development to Letta Code, a different architecture. QFunction maintains this V1 lineage for self-hosted use with local models, including its security fixes. There are no upstream merges.

> **Theta was called Letta Local until version 0.16.44.** Your settings (`LETTA_…`), the volume `/data/letta`, the database and the `letta` command keep their names, so an existing installation doesn't have to be changed for the new name. The image has a new address: `ghcr.io/qfunction-ai/theta`.

Theta gives agents memory, tools and conversations that last, and runs them on model servers of your own: Ollama, vLLM, SGLang, LocalAI, llama.cpp, MLX, or any server with an OpenAI-compatible API. It needs no cloud API key.

> **Security in short:** the API needs a credential by default, and custom tools don't receive the server's own secrets. Some limits remain. Read [Known security limits](#known-security-limits) and [The OWASP Top 10 lists](#the-owasp-top-10-lists) before you give the server to other people or connect it to a network.

**Contents:** [What it adds](#what-it-adds) · [Model servers](#model-servers) · [Quick start](#quick-start) · [Run the published image](#run-the-published-image) · [Who may do what](#who-may-do-what) · [Use an agent from an OpenAI client](#use-an-agent-from-an-openai-client) · [Tools and the sandbox](#tools-and-the-sandbox) · [Policies](#policies) · [Limits on a run](#limits-on-a-run) · [Settings](#settings) · [Encryption keys](#encryption-keys) · [Backup and restore](#backup-and-restore) · [The OWASP Top 10 lists](#the-owasp-top-10-lists) · [Known issues](#known-issues) · [Known security limits](#known-security-limits)

## What it adds

**For local models**
- **Two ways to call tools.** Models that support native tool calls use them. For the others, the tools are described in the system prompt and the model answers with a JSON tool call. The server finds out which way works, or you set it. See [How tool calls work](#how-tool-calls-work).
- **No guessing.** A tool call that the model didn't finish, or whose arguments can't be read, never runs and is never repaired.
- **Model lists from the server itself** for Ollama, vLLM and SGLang, and provider types for LocalAI, llama.cpp, llamafile, MLX and any OpenAI-compatible server.
- **An OpenAI-compatible endpoint**, so that an agent can be used like a model.
- **Better context estimates.** Most local tokenizers need more tokens than the usual guess of four bytes for each token. The server corrects the guess (by 2.5 for most models) and uses the model server's own count after every call.
- **`grep_files`**, which searches an agent's files by pattern, and a staging folder for tools with large results: up to 10 MB for a file and 50 MB for an agent.

**For control**
- **A sandbox for custom tools**, made with the Linux features Landlock and seccomp. It needs no Docker socket.
- **Policies** that allow, deny, log or ask a person before a tool call, by tool name and by argument.
- **Security events** in one database table: tool runs, refusals, approval requests, sent messages, refused requests, and the findings below. For the default agent type, the answer to an approval is recorded too, with the user who gave it. If the database write fails, the event is lost and the server goes on; `audit_write_failures` in `GET /v1/admin/posture` counts most of these losses, not all. After ten refused requests in a minute, the rest become one summary.
- **A canary value** in each agent's memory. If this value appears in a tool call, the call is blocked and logged. If it appears in an answer, it is removed; for older agent types this works only in answers that are not streamed. It is an alarm for simple leaks, not a protection against all of them.
- **A search for secrets** in tool arguments, by known patterns and by randomness. By default a finding is logged and the call goes on. Only tools that write memory also get a warning in their result. A policy can deny the call or ask a person.
- **Limits** on tokens, time and steps for every run.

## Model servers

| Server | How to connect it | State |
|---|---|---|
| Ollama | `OLLAMA_BASE_URL` | in use |
| vLLM | `VLLM_API_BASE` (and `VLLM_API_KEY`) | in use |
| SGLang | `SGLANG_API_BASE` | not tested |
| LM Studio | `LMSTUDIO_BASE_URL` | not tested |
| LocalAI, llama.cpp, llamafile, MLX and others | `POST /v1/providers` with the type `openai_compatible` | not tested |
| Any OpenAI-compatible server | `OPENAI_BASE_URL` and `OPENAI_API_KEY`, or `POST /v1/providers` | not tested |

If your server needs no key, set `OPENAI_API_KEY` to any text: without it, `OPENAI_BASE_URL` is ignored. An app can't add a provider with a `localhost` address; an operator sets those with the variables.

### Cloud providers are off by default

Local model servers and generic endpoints are always on. The named cloud providers (Anthropic, OpenAI's own API, Gemini, Vertex, Azure, Bedrock, Groq, Together, DeepSeek, xAI, OpenRouter and the rest) stay in the code but are off unless the operator lists them:

```bash
LETTA_CLOUD_PROVIDERS=anthropic,openai   # comma-separated provider types; "openai" means OpenAI's own host
```

While a provider type is off, its environment configuration is ignored, a bring-your-own-key provider of that type can't be created, its models aren't listed, and any request to it is refused with a message naming `LETTA_CLOUD_PROVIDERS`. The server logs one `Model providers:` line at startup saying what is on. The setting is about these integrations only; it doesn't stop other outbound traffic. Use a network policy for that.

## Quick start

This runs the server from the source on your own machine. For anything else, [run the published image](#run-the-published-image).

### Prerequisites

- Python 3.11.5 or newer, below 3.14
- PostgreSQL 17 with the pgvector extension (step 2 starts one in Docker)
- A model server, such as Ollama

Without `LETTA_PG_URI` the server uses SQLite. Don't: a new SQLite database can't be set up completely in this release.

### 1. Install

```bash
git clone https://github.com/qfunction-ai/theta.git
cd theta
pip install -e '.[postgres,server]'
```

One of the database drivers is built from source, so you need a C compiler and the Postgres client headers (`libpq-dev` on Debian, `libpq` with Homebrew).

### 2. Set up PostgreSQL

Make a password for the database and one for the server, and keep them in `.env`. Never commit that file.

```bash
touch .env && chmod 600 .env   # only you can read it
grep -q '^LETTA_PG_PASSWORD=' .env || echo "LETTA_PG_PASSWORD=$(openssl rand -base64 24 | tr '+/' '-_')" >> .env
grep -q '^LETTA_SERVER_PASSWORD=' .env || echo "LETTA_SERVER_PASSWORD=$(openssl rand -base64 24 | tr '+/' '-_')" >> .env
set -a; . ./.env; set +a
```

```bash
docker run -d --name letta-postgres -p 127.0.0.1:5433:5432 \
  -e POSTGRES_USER=letta -e POSTGRES_PASSWORD=$LETTA_PG_PASSWORD -e POSTGRES_DB=letta \
  pgvector/pgvector:pg17
```

Turn the extension on, and create the tables. Run this in the folder that holds `alembic.ini`:

```bash
docker exec letta-postgres psql -U letta -d letta \
  -c "CREATE EXTENSION IF NOT EXISTS vector;"

export LETTA_PG_URI="postgresql+asyncpg://letta:$LETTA_PG_PASSWORD@localhost:5433/letta"
alembic upgrade head
```

### 3. Start a model server

Ollama needs a chat model that supports tools, and an embedding model:

```bash
ollama serve &
ollama pull qwen2.5:1.5b
ollama pull embeddinggemma
```

Ollama models that don't declare tool support are not offered by the server. vLLM needs two options for native tool calls:

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 9000 \
  --enable-auto-tool-choice --tool-call-parser hermes
```

### 4. Start the server

The server needs a password and an encryption key. Make the key **once** and keep it: without this key, the secrets in the database can't be read. Back the file up, in a safe place.

```bash
[ -s ~/.letta-encryption-key ] || (umask 077; python -c "import secrets;print(secrets.token_urlsafe(48))" > ~/.letta-encryption-key)

export LETTA_ENCRYPTION_KEY_FILE="$HOME/.letta-encryption-key"
theta deployment preflight        # once: writes a check value for this key into the database
```

Then start it. The password `LETTA_SERVER_PASSWORD` comes from `.env` (step 2):

```bash
LETTA_ADMIN_DATA_PLANE=allow \
OLLAMA_BASE_URL=http://localhost:11434 \
python -c "from letta.server.rest_api.app import start_server; start_server(port=8383)"
```

- For vLLM, use `VLLM_API_BASE=http://localhost:9000` in place of `OLLAMA_BASE_URL`.
- `LETTA_ADMIN_DATA_PLANE=allow` lets the password work with agents and messages. It is meant for one person on one machine. For everything else leave it out, and create an app credential: see [Who may do what](#who-may-do-what).
- If you set no password, the server makes one and writes it to `server_password` in its data folder.
- Warnings that start with `SECURITY: Listing` or `SECURITY: Reading` are normal at the start.

### 5. Create an agent

```python
import os

from letta_client import Letta

client = Letta(base_url="http://localhost:8383", api_key=os.environ["LETTA_SERVER_PASSWORD"])

agent = client.agents.create(
    name="my-local-agent",
    model="ollama/qwen2.5:1.5b",  # or "vllm/Qwen/Qwen2.5-1.5B-Instruct"
    embedding="ollama/embeddinggemma:latest",
)

response = client.agents.messages.create(
    agent_id=agent.id,
    messages=[{"role": "user", "content": "Hello!"}],
)
```

Give the full model name with its tag. A new agent starts with a system prompt for security operations; pass your own text as `system` if your agent does something else.

To start again later: `docker start letta-postgres`, load `.env` (step 2), set `LETTA_PG_URI` and `LETTA_ENCRYPTION_KEY_FILE` again, and run the start command.

**Custom tools don't work after an install like this one. If you need them, use the published image.** To make them work here, run the server as root on Linux, create a user named `letta`, install `libseccomp2`, set `LETTA_DIR` to a folder outside `/root`, and use a Python under `/usr`.

## Run the published image

The image holds the server and a Postgres 17. It needs two volumes: one for the database, and one for the encryption key, the passwords and the agents' files. **Without them you lose all of it when the container is replaced.**

**Upgrading?** Keep your `letta.env`, stop and remove the old
container, and use the names of your own volumes in place of
`letta-db` and `letta-data`. New names start empty.

```bash
# outside the repository; never commit letta.env
[ -s letta.env ] || (umask 077; echo "LETTA_SERVER_PASSWORD=$(openssl rand -base64 24 | tr '+/' '-_')" > letta.env)

docker run -d --name theta -p 127.0.0.1:8283:8283 \
  -v letta-db:/var/lib/postgresql/data -v letta-data:/data/letta \
  --env-file letta.env \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  ghcr.io/qfunction-ai/theta:0.16.45
```

On the first start the image makes a database password and an encryption key, and keeps both in the second volume. Volumes from before 0.16.41 were mounted at `/root/.letta`: the server still starts with such a volume, tells you how to move it, and refuses to run tools until you do.

On Linux add `--add-host host.docker.internal:host-gateway`, or give the address of your model server. Ollama must then listen on more than `127.0.0.1`: set `OLLAMA_HOST=0.0.0.0` for it, and close port 11434 to other machines.

**Next:** create an app credential, see [Who may do what](#who-may-do-what). If you are the only user, add `-e LETTA_ADMIN_DATA_PLANE=allow` instead, and go on with [step 5](#5-create-an-agent) on port 8283.

Moving from an image with Postgres 15? See [docs/backup-restore.md](docs/backup-restore.md#moving-from-postgres-15-to-17).

### With Docker Compose

`compose.yaml` runs the server with a separate database (Postgres 15) and nginx. The database is kept in `.persist/pgdata`, and the agents' files in the volume `letta_data`.

#### Keys and passwords

The stack refuses to start without a database password and an encryption key. Make them once, in `.env`:

```bash
touch .env && chmod 600 .env   # only you can read it
grep -q '^LETTA_PG_PASSWORD=' .env || echo "LETTA_PG_PASSWORD=$(openssl rand -base64 24 | tr '+/' '-_')" >> .env
grep -q '^LETTA_ENCRYPTION_KEY=' .env || echo "LETTA_ENCRYPTION_KEY=$(openssl rand -hex 32)" >> .env
grep -q '^LETTA_SERVER_PASSWORD=' .env || echo "LETTA_SERVER_PASSWORD=$(openssl rand -base64 24 | tr '+/' '-_')" >> .env
docker compose up -d
```

Put your model server into `.env` too, for example `OLLAMA_BASE_URL=http://host.docker.internal:11434`. Do this in a new shell: a `LETTA_PG_URI` that is left from the quick start would point the server at the wrong database.

The ports 8283, 8083, 80 and 5432 are open on this machine only. To reach the server from other machines, put a proxy with TLS in front of it.

**Existing volume?** If your database was created with the old default
password, rotate it without losing data:

1. Put the old default into `.env` as the database password (the value `letta`) and start the stack.
2. Generate the new password into a shell variable, then pipe the `ALTER USER` statement into psql — the password never appears on a command line. Update `.env` to the new value before dropping the variable:
   ```bash
   NEWPW="$(openssl rand -base64 24 | tr '+/' '-_')"
   printf "ALTER USER letta PASSWORD '%s';\n" "$NEWPW" | docker compose exec -T letta_db psql -U letta -d letta
   grep -v '^LETTA_PG_PASSWORD=' .env > .env.new
   printf '%s=%s\n' LETTA_PG_PASSWORD "$NEWPW" >> .env.new
   mv .env.new .env && chmod 600 .env
   unset NEWPW
   ```
3. If you set `LETTA_PG_URI`, update its password part too, then restart the stack.

While the server connects with the old default password, it logs a warning at every start.

### TLS

`LOCAL_HTTPS=true` serves TLS with the key and certificate named by `LETTA_SSL_KEYFILE` and `LETTA_SSL_CERTFILE` (default `certs/localhost-key.pem` and `certs/localhost.pem` in a checkout). The image doesn't include those files, and the repository's localhost key is public, so in a container mount your own pair. For anything beyond one machine, terminate TLS at a reverse proxy.

## Who may do what

**The server password** is for the operator. It is a single shared credential, and whoever has it controls the server: they can create app credentials for every organization. Give it only to people you would give the server itself, and never to a tool. Change it by restarting with a new `LETTA_SERVER_PASSWORD`. It works on the operator's routes: `/v1/admin`, sandbox settings, security events, traces, direct tool runs, and the API documentation. It is refused on the routes that apps use, unless you set `LETTA_ADMIN_DATA_PLANE=allow`.

**An app credential** (`llapp_…`) is for each application that uses the server. An app works in its own organization, or in others that the operator attaches. **Whoever has the credential, and can name a user, controls everything in that organization:** agents, conversations, custom tools, policies and approvals. They can also read the secrets of its agents. Keep it on your app's own server.

1. Create the app with `POST /v1/admin/apps`.
2. Create its credential with `POST /v1/admin/apps/{app_id}/credentials`. It is shown once.
3. Tell the server how to recognise the app's users with `PUT /v1/admin/apps/{app_id}/identity`, as described below.
4. Create the users with `POST /v1/admin/apps/{app_id}/users`.

For an app that signs with its own key, the four steps look like this. Put the server's password in `LETTA_SERVER_PASSWORD` first, and use your server's port:

```bash
B=http://localhost:8283
A="Authorization: Bearer $LETTA_SERVER_PASSWORD"
J="Content-Type: application/json"
(umask 077; openssl genrsa -out app-key.pem 2048)     # the app's private key: keep it secret

APP=$(curl -s -X POST $B/v1/admin/apps -H "$A" -H "$J" -d '{"name": "my-app"}' \
  | python -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl -s -X POST $B/v1/admin/apps/$APP/credentials -H "$A"     # shows the credential, once

python - > identity.json <<'PY'
import json
from jwt.algorithms import RSAAlgorithm
key = RSAAlgorithm(RSAAlgorithm.SHA256).prepare_key(open("app-key.pem").read()).public_key()
jwk = {**json.loads(RSAAlgorithm.to_jwk(key)), "kid": "key-1"}
print(json.dumps({"app_assertion": {"public_keys": [jwk], "algorithms": ["RS256"]}}))
PY
curl -s -X PUT $B/v1/admin/apps/$APP/identity -H "$A" -H "$J" -d @identity.json
curl -s -X POST $B/v1/admin/apps/$APP/users -H "$A" -H "$J" \
  -d "{\"name\": \"Ann\", \"external_issuer\": \"$APP\", \"external_subject\": \"user-42\"}"
curl -s $B/v1/admin/posture -H "$A"           # holds the deployment_id
echo $APP                                     # the app's id
```

The Python part needs the package `pyjwt[crypto]`. In the [example for the OpenAI SDK](#use-an-agent-from-an-openai-client), `app_id` is the app's id, `app_private_key` is the text of `app-key.pem`, and `app_key_id` is `key-1`.

Every request needs a credential, except the health and ready checks and the return address of an MCP sign-in. `LETTA_SERVER_SECURE=false` switches this off: the server then starts only on `localhost`, every program on that machine has full access, and `/v1/admin` is closed.

### Delegated identity (apps acting as verified users)

An app says who its user is with a signed statement, and the server checks the signature. If the app signs with its own key, the server trusts the app to name the right user. Give the app an identity setting with either its own public keys, or an OIDC issuer with its `jwks_uri` (https), audiences and algorithms. The app then sends a signed assertion with every request, in the header `X-Letta-User-Assertion`. The server checks it and finds the user by organization, issuer and subject.

- **What an assertion holds.** `iss` is the app's id. `aud` is the server's `deployment_id`, which the operator reads from `GET /v1/admin/posture`. `sub` is the user. `iat` and `exp` are required.
- **How long it is valid.** 300 seconds at most, plus 60 seconds for clocks that differ. It can be used more than once in that time. An OIDC token is valid until its own `exp`; set `max_token_age_seconds` to shorten that.
- **New users.** By default a user must exist first (`POST /v1/admin/apps/{app_id}/users`), and an unknown one gets a 401. With `"provisioning": "jit"` the first request creates the user.
- **Which claim is the user.** `sub`, unless you set `subject_claim`. Don't choose a claim that can change, such as an email address.
- **Older apps.** `LETTA_ALLOW_APP_USER_HEADER=true` brings back the unchecked `user_id` header for apps without an identity setting. It is off by default and only there to give you time to change such an app.

## Use an agent from an OpenAI client

The server has an OpenAI-compatible endpoint at `/v1/openai` (chat completions and the model list). Each agent is a "model": its name there is the agent's id. Any client that can set a base URL and a header can use it, such as the OpenAI SDK or [aisuite](https://github.com/andrewyng/aisuite). It needs an app credential and an assertion, as described above; the server password isn't accepted.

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
- **Streaming** works with `stream=True`. With a vLLM server the answer arrives in one piece at the end of each step: the server doesn't pass on its words one by one yet.
- **A tool that needs a person's approval can't run here**, because the endpoint has no way to answer it.
- **With aisuite**, put `base_url`, `api_key`, `max_retries` and `timeout` in the `openai` provider's configuration, name the model `openai:<agent id>`, and pass the same `extra_headers` with each call.

The [consumer notice](plans/V016_45_CONSUMER_NOTICE.md) lists the parameters, the limits and the errors.

## How tool calls work

**Native.** The tools go to the model in the `tools` parameter, and the model answers with structured calls. A call runs only if the model finished it and its arguments are one readable JSON object. The server never repairs one: it tells the model, which can send the call again.

**Prompt.** The tools are described in the system prompt. The model must answer with one JSON object and nothing else; a code fence around it is allowed. A reply that mixes text and a call is treated as text, and nothing runs.

**Auto** is the default for local models. With the first request the server sends one or two small test requests with one tool, and remembers the result until it restarts. A model that is unreliable with native calls can be set to one way, when you create the agent or later:

```python
config = agent.llm_config.model_dump()
client.agents.update(agent.id, llm_config={**config, "tool_calling_mode": "prompt"})   # or "native"
```

The server chooses the other settings for local models itself (`constraints` in the agent's `llm_config`), and doesn't take them from a request.

**Thinking.** An agent asks its model to think first, whatever the model is. Turn it off with `reasoning=False`, when you create the agent or later with `PATCH /v1/agents/{agent_id}`. For vLLM, `model_settings` can say the same:

```python
model_settings={"provider_type": "vllm", "reasoning": {"reasoning_effort": "none"}}
```

## Tools and the sandbox

**What is in it.** Custom tools and the file tools (`file_write`, `file_read`, `file_list`) run in the sandbox: a separate process that can write only to its own folders. It can read the system folders, such as `/etc`, and the server's program folder `/app`, so keep no secrets there. It can't read the server's data, start other programs or see other processes, and it has no network unless you allow it. All custom tools use the same system user and share the kernel with the server. If you set an E2B or Modal key, custom tools can run in that cloud service instead, and the network rules below do not apply there. **What is not in it:** the other built-in tools and the connections to MCP servers run in the server's own process. `run_code` is different: it needs E2B and runs there. An MCP server that is started as a program (stdio) runs with all the rights of the server, which is why stdio is off by default (`MCP_DISABLE_STDIO`). The image doesn't include `npx`.

**What it needs.** Linux 6.2 or newer (Landlock version 3). On older kernels tools are refused, unless you set `LETTA_ALLOW_LANDLOCK_ABI_BELOW_3=true`. Tools with network access need Linux 6.7 (Landlock version 4). Docker Desktop works. If the sandbox isn't available at all, custom tools are refused; `LETTA_ALLOW_UNSANDBOXED=true` runs them without it, with the rights of the server. `GET /v1/admin/posture` shows what is active.

**Network access.** A tool gets it only when the operator grants it, for this one tool:

```bash
curl -X POST http://localhost:8283/v1/admin/tools/<tool_id>/network-grant \
  -H "Authorization: Bearer $LETTA_SERVER_PASSWORD"
```

Use your server's port, and put the password in `LETTA_SERVER_PASSWORD` first. The answer `null` means it worked. The grant ends when the tool's name, code, schema or requirements change. A tool with a grant can connect to ports 53 and 443 on **any** address, internal ones included. `LETTA_LANDLOCK_TCP_CONNECT_PORTS` changes the list. Ports 5432, 6379, 8283, 4317, 4318 and 8888 can't be opened, nor the port in the variable `PORT`. If your database or your server uses another port, don't put it on the list.

**What a tool receives.** All variables of its agent and of the sandbox settings, not only the ones it needs. It does not receive the server's own variables. Give an agent only the secrets that all of its tools may see. The server puts no credential for its API into a tool, so a call to a protected route is refused.

**Settings.** The defaults in the image are right for most uses. A tool is stopped after 180 seconds. To change that, send `{"config": {"block_fork": true, "timeout": 60}}` to `POST /v1/sandbox-config/` with the server password. If you change the paths, keep the default ones in the list, or no tool can start.

**Packages for tools.** Extra Python packages go into `/extra-packages`, with `PYTHONPATH=/extra-packages` set for the server. Packages that a tool lists in its own requirements are not installed.

**Connections to providers.** Provider and model HTTP clients do not follow redirects: a redirect is an error. A provider address from an app may not be a loopback, link-local, unspecified or cloud metadata address (Alibaba's 100.100.100.200 included), and is checked again when the model list is refreshed. Other addresses in your own network are allowed, because model servers are often there. Protect your internal services with network rules. Variables that change how an interpreter starts are refused in tool environments; proxy and certificate variables can be set by the operator only.

## Policies

A policy decides about each tool call of one agent: allow, deny, log (`audit`), or ask a person (`require_approval`). **Without a policy every tool of the agent is allowed.** Set it with `PUT /v1/agents/{agent_id}/policy`, in JSON:

```json
{
  "rules": [
    {
      "name": "no-destructive-sql",
      "condition": {"field": "tool_name", "operator": "eq", "value": "database_query"},
      "pattern": "(?i)\\b(drop|truncate|delete)\\b",
      "action": "deny",
      "priority": 100,
      "message": "This query is not allowed."
    },
    {
      "name": "ask-before-mail",
      "condition": {"field": "tool_name", "operator": "eq", "value": "send_email"},
      "action": "require_approval",
      "priority": 80
    },
    {
      "name": "no-internal-words-in-searches",
      "condition": {"field": "tool_args.query", "operator": "matches", "value": "(?i)internal|confidential|secret"},
      "action": "deny",
      "priority": 60
    }
  ],
  "defaults": {"action": "allow", "max_tool_calls": 100},
  "max_calls_per_tool": {"web_search": 10}
}
```

- Upper and lower case count, unless the pattern starts with `(?i)`.
- **A text pattern is a help, not a wall.** The same action can be written in another way. To protect a database, give the tool a database user that may only read.
- The shorter lists `denied_tools` and `approval_required_tools` also work.
- Every app of the organization can change the policies of its agents.

The rule format follows Microsoft's Agent Governance Toolkit and adds some features of its own: dot paths such as `tool_args.path`, `require_approval`, and the search for secrets.

## Limits on a run

| Limit | Default | How to change it |
|---|---|---|
| Tokens for one run | 500,000 | `LETTA_DEFAULT_TOKEN_BUDGET_RUN` (`0` turns it off). An agent can lower it with `token_budget_run` in its `metadata` |
| Tokens for one step | none | `token_budget_step` in the agent's `metadata` |
| Size of the conversation | it is summarised at 90% of the context window. Older agent types stop at 70% instead | `token_budget_context_ratio` in the agent's `metadata`, below 0.7: the run stops there |
| Time for one run | 900 seconds | `LETTA_RUN_WALL_CLOCK_SECONDS` |
| One request to a local model | 600 seconds | `LETTA_LOCAL_LLM_REQUEST_TIMEOUT_SECONDS`, or a lower `llm_timeout_seconds` in a message |
| Reading one uploaded file | 300 seconds, 2048 MB | `LETTA_FILE_PARSER_SECONDS`, `LETTA_FILE_PARSER_MEMORY_MB` |
| Steps for one run | 50 | `max_steps` in the request, up to `LETTA_MAX_STEPS_CEILING` |
| The same tool call again and again | the fourth equal call among the last 8 is refused | `LETTA_DEFAULT_LOOP_DETECTION`, or a policy |

Tokens and steps are checked between the steps: they stop the next step, not the one that is running. The time limits also end a request to a local model that is running. None of them can prevent an out-of-memory error on your graphics card. A model error ends the run. If the conversation is too large for the model, the server summarises it and tries again, three times at most.

## Settings

All settings are environment variables. These matter most, next to the ones above:

| Setting | Default | What it does |
|---|---|---|
| `LETTA_REDIS_HOST` | not set | Needed as soon as more than one server process or container uses the same database. A source install also needs the extra `redis` |
| `LETTA_ALLOWED_HOSTS`, `ACCEPTABLE_ORIGINS` | local names only | Web pages from other origins get a 403 until you add them to `ACCEPTABLE_ORIGINS`. Other host names get a 403 only if the server listens on one named address; if it listens on all, as the image does, they are logged and allowed |
| `LETTA_ARG_VALIDATION_MODE` | `audit` | Suspicious tool arguments are logged; `deny` refuses them |
| `LETTA_CONTENT_VALIDATION_DEFAULT` | `true` | For the default agent type, text in a tool result that looks like an injected instruction gets a warning. `false` turns this off, and the check of tool arguments too, also when `LETTA_ARG_VALIDATION_MODE` is `deny` |
| `LETTA_TRACK_PROVIDER_TRACE` | `false` | Stores every prompt and answer in the database. An older `conf.yaml` may still turn it on |
| `LETTA_TELEMETRY_PROVIDER_TRACE_RETENTION_DAYS` | `7` | Older traces are deleted |
| `LETTA_TELEMETRY_SECURITY_EVENT_RETENTION_DAYS` | `365` | Older security events are deleted, 90 days at the earliest. It goes slowly, so that a wrong clock deletes little |
| `LETTA_IMAGE_FETCH_ALLOW_PRIVATE` | `false` | Lets image links in messages point to internal addresses |

## Encryption keys

The secrets in the database (agent variables, provider keys, MCP tokens) are encrypted with one key. The server doesn't start without it. Nothing else is encrypted: messages, memory, files and tool results are stored as plain text. Encrypt the disk and the backups.

- **Where the key comes from:** `LETTA_ENCRYPTION_KEY`, or the file named by `LETTA_ENCRYPTION_KEY_FILE`. If both are set they must hold the same key. The published image makes its own key on the first start, in `/data/letta/keys/encryption_key`, and never replaces it.
- **The key can't be changed** in this release. With a different key a source install doesn't start, and the image answers every request with a 503 and the reason `key_mismatch`. This check needs the value that `theta deployment preflight` writes; the image does that by itself.
- **If you lose it,** you lose the stored secrets and nothing else. `docker exec <container> theta deployment key-reset --discard-secrets --yes` removes them. Then restart the container, and enter them again.
- **Without a key:** `LETTA_ALLOW_PLAINTEXT_SECRETS`, set to `true`, stores secrets as plain text. It is refused on a database that is encrypted already.

### Turning on encryption on an existing install

Older versions could store secrets as plain text. Back up the database, set a key and restart. The image and the compose stack then encrypt the old secrets by themselves. After a source install, run `theta deployment preflight` once. If it reports secrets that it can't judge, enter those again. You can't go back to an older version afterwards, except by restoring the backup. The details are in [docs/backup-restore.md](docs/backup-restore.md#turning-on-encryption-on-an-existing-install).

## Backup and restore

Back up three things: the database, the volume `/data/letta`, and the encryption key. In the published image the key is the file `/data/letta/keys/encryption_key`; leave the folder `keys/` out of the archive of the volume, and keep it in a **separate** place, so that one stolen archive never holds the data and the key. The steps are in [docs/backup-restore.md](docs/backup-restore.md), and a script in `scripts/smoke/` tests them.

## The OWASP Top 10 lists

Theta is built for security teams, so it's measured against both current OWASP lists: the [Top 10 for LLM Applications 2026](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/) and the [Top 10 for Agentic Applications 2026](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/). **It has built-in protection for 17 of the 20 risks, switched on by default or ready for you to set.**

The strongest parts:
- **A kernel sandbox for custom tools.** They run as a separate user, without network access until an admin allows it. If the kernel can't enforce the sandbox, the tool is refused, unless you switch that off.
- **Policies and approvals before a tool runs,** by tool name and by argument. If the policy can't be loaded, every tool is denied.
- **Data stays data.** Tool results and files are marked as data for the model, and memory text can't pose as a part of the prompt.
- **An identity for every app,** with a credential of its own that you can revoke, and signed statements that name the user.
- **Limits for every run** on tokens, time and steps, checked between the steps.
- **A release you can verify:** locked packages, a scanned and signed image, and an SBOM.

We grade strictly: a verdict is never better than its weakest part, so "partly covered" means that real protection is there and something is left to plan for. The tables name both. This is our own assessment, not a certification. [docs/owasp.md](docs/owasp.md) has the details.

**LLM applications**

| Risk | Verdict | What Theta does | What to plan for |
|---|---|---|---|
| LLM01 Prompt Injection | Partly covered | Marks tool results and files as data and, for the default agent type, warns about known injection phrases | A model can still be fooled: give agents few tools, and approve what matters |
| LLM02 Sensitive Information Disclosure | Partly covered | Encrypts stored keys and tokens, and keeps the server's own secrets out of tools | Messages, memory and files aren't encrypted: encrypt disks and backups |
| LLM03 Excessive Agency | Partly covered | Policies and approvals for each agent, and no network for sandboxed tools by default | Attached tools are allowed until you write a rule |
| LLM04 Supply Chain | Partly covered | Locked packages, a scanned and signed image, an SBOM | Model files aren't checked: use sources you trust |
| LLM05 Data and Model Poisoning | Not covered | Removes hidden characters from files and memory | Decide who may upload files and write to memory |
| LLM06 Unbounded Consumption | Partly covered | Limits on tokens, time and steps for each run | There is no limit per user or app: put a proxy with rate limits in front |
| LLM07 Misinformation | For your app to handle | Asks the model to name its sources | Show the sources, and have a person check what matters |
| LLM08 Hidden Context Exposure | Partly covered | Puts a marker in the hidden context: a tool call that holds it is blocked, and an answer that holds it is cleaned and recorded | It finds copies only: keep secrets out of prompts and memory |
| LLM09 Vector and Embedding Weaknesses | Partly covered | Keeps each organization's memory and searches apart | Users of one agent share its memory: use separate agents where data must not mix |
| LLM10 Improper Output Handling | Partly covered | Treats model output as data when the server itself uses it | The answer reaches your app unchecked: escape it before you use it |

**Agentic applications**

| Risk | Verdict | What Theta does | What to plan for |
|---|---|---|---|
| ASI01 Agent Goal Hijack | Partly covered | Marks data as data, and protects read-only memory from the agent | Nothing checks that an agent stays on its task: keep its rules in read-only blocks |
| ASI02 Tool Misuse & Exploitation | Partly covered | Checks each tool call against the policy, and stops repeated identical calls | Unusual arguments are recorded, not refused, until you switch that on |
| ASI03 Identity & Privilege Abuse | Partly covered | A credential for each app, and signed statements that name the user | There are no rights per user inside one organization: use one for each group |
| ASI04 Agentic Supply Chain Vulnerabilities | Partly covered | Local MCP programs are off, and a network grant belongs to the exact tool code | A remote MCP server can change its tools: connect only to those you trust |
| ASI05 Unexpected Code Execution (RCE) | Partly covered | Runs custom tools in a kernel sandbox, and refuses them if it can't | The sandbox shares the kernel with the server: add network rules outside |
| ASI06 Memory & Context Poisoning | Partly covered | Escapes memory text, so it can't pose as a part of the prompt | An agent can still save something false that it read: review its memory |
| ASI07 Insecure Inter-Agent Communication | Partly covered | Messages between agents are switched off in this release | Agents can influence each other through shared memory |
| ASI08 Cascading Failures | Partly covered | Limits each run, and refuses the background work of a revoked app | The limits count for one run, not for all together: set up alerts |
| ASI09 Human-Agent Trust Exploitation | For your app to handle | Can hold a tool call until a person answers | Your app decides who may answer, and shows them the real arguments |
| ASI10 Rogue Agents | Partly covered | Records tool runs, refusals and approvals; you can abort a run or revoke an app | It doesn't raise alerts: read the events from the API |

## Known issues

- **vLLM on macOS (Metal)** runs out of memory under load. `--gpu-memory-utilization 0.7` helps.
- **Some models are not steady.** They make native tool calls in one turn and write text in the next. Set `tool_calling_mode` to `prompt` for them.
- **Prompt mode can stop after a tool result.** With some models, seen with Gemma 4 on Ollama, the turn then ends without an answer, although the tool call itself has run. A task that needs several calls isn't finished. Use native tool calls for every model that makes them reliably. A fix is planned for the next release.
- **Prompt mode needs the thinking apart.** A model that writes `<think>…</think>` into its answer can't call a tool in prompt mode. Start the model server with a reasoning parser. With vLLM you can also set `reasoning` to `false` for the agent.
- **vLLM without `--enable-auto-tool-choice` and a `--tool-call-parser`** makes no native tool calls, and the server uses the prompt way.
- **Known advisories in packages.** The dependency scan accepts a list of known advisories in `security/dependency-baseline.txt`. A new advisory that has a fix fails the build; one without a fix gives a warning.

## Known security limits

These are open in this release:

- **People in one organization are not separated from each other.** On the native routes another user can read conversations, memory and the secrets of agents, answer an approval, change policies, and stop or delete runs. The OpenAI-compatible endpoint keeps a conversation for each user, but the agent's memory and search are shared there too.
- **An app credential is powerful.** An app can add its own tool code and change the policies and approvals of its agents. No admin has to agree.
- **Built-in tools and MCP connections are not sandboxed.** They use the server's process and network, and need no network grant. A remote MCP server can change its tools at any time.
- **All custom tools share one system user, and the kernel of the server.** The sandbox is not a virtual machine. Each tool gets all secrets of its agent.
- **The server can read everything:** the database, the encryption key and all secrets. The published image starts as root.
- **Messages, memory and files are not encrypted by the server.** Only secrets are.
- **There is no limit on requests, on runs at the same time, or on the size of a file upload.** Use a proxy that limits them.
- **A signed assertion can be used again until it expires.** Use TLS, and keep the time short.
- **Error texts can contain content.** Some log lines, the record of failed steps, and Sentry if you use it, can hold text from a model or a tool.
- **Older agent types have fewer checks.** Their tool results are not searched for injected instructions, blocked calls can be visible in a stream, and answers to approvals are not recorded. Use the default type.
- **Answers are not checked.** Treat the text of a model as untrusted before you show or run it. Small models can also repeat a password or a link that they read in a file, although the system prompt tells them not to. Keep secrets out of what an agent may read.
- **A model can be fooled.** Text in a document or a tool result can change what an agent does. The warnings, the canary and the system prompt make this harder; they don't prevent it. What protects you is what the agent's tools can do. Some models also try another tool when a call is denied, so deny every tool that can do the same thing.
- **The sandbox's filter for system calls** blocks a list of known calls and allows all others.
- **A granted tool reaches internal addresses** on the allowed ports.
- **An approval belongs to one tool call,** and is not tied to a run.
- **There is no key rotation.**
- **In a container the server accepts any host name** and only logs unknown ones. A web page that misuses this still has no credential.
- **Security events stay in the database.** There is no export to a monitoring system yet, and someone who controls the database can change them.

The [consumer notice](plans/V016_45_CONSUMER_NOTICE.md) has more details.

**Fixed earlier:** until 0.16.37 a tool could read the server's environment and `/data/config`, and could call the server's API without a password (fixed in 0.16.38). Image links could make the server fetch internal addresses (fixed in 0.16.40). Update older installations.

## How it differs from Letta's V1 server

| Area | V1 server | Theta |
|---|---|---|
| Models | cloud providers first | local servers first, cloud providers off |
| Tool calls | native | native or through the prompt |
| Sandbox | a plain subprocess, or a cloud service | Landlock and seccomp |
| Policies | two lists of tool names | rules on names and arguments, limits, search for secrets |
| Security events | none | one table |
| Credentials | one password | a password for the operator, credentials for apps, verified users |

The V1 server's last version was 0.16.8. This repository starts a new history, and its versions from 0.16.9 on are QFunction's own: upstream tags with the same numbers are something else.

## Verify a published image

Images are published to `ghcr.io/qfunction-ai/theta` and signed with Sigstore. Check one with cosign 3 or newer:

```
cosign verify \
  --certificate-identity "https://github.com/qfunction-ai/theta/.github/workflows/container-publish.yml@refs/tags/v0.16.45" \
  --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
  ghcr.io/qfunction-ai/theta:0.16.45
```

Replace `v0.16.45` with the release tag you pulled (the image tag drops the leading `v`). A signature whose certificate identity does not match this workflow at that tag reference refuses to verify.

**Checking the signature of an older image:** images up to 0.16.44 are at the old address and were signed under the old repository name. For those, use `letta-local` in place of `theta` in both the certificate identity and the image address.

## Run the tests

```bash
pip install -e '.[postgres,server,dev]'
pytest tests/security                       # takes about 20 minutes; most of it needs no other server
pytest tests/test_landlock_sandbox.py       # Linux only
```

Tests that need Postgres are skipped until `LETTA_TEST_PG_URI` names an empty database. Its user must be allowed to create databases, and `template1` needs the extension: `psql -d template1 -c 'CREATE EXTENSION vector'`.

## Contributing

Work starts with a written plan and is reviewed before it reaches `main`. Tests run on pull requests and on pushes to `main`. A release is a tag, and the image is built from it. For security problems use [private vulnerability reporting](https://github.com/qfunction-ai/theta/security/advisories/new), not a public issue; see [SECURITY.md](SECURITY.md).

## License

Apache 2.0. See [LICENSE](LICENSE).
